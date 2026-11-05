"""Headless pipeline of the dataset cluster analysis.

The pipeline is a plain function: it imports no Qt and can therefore be
driven by the Qt worker, by the command line entry point or by the test
suite.  Stages:

1. scan the dataset (fixed rule: targets -> per target samples, no
   target -> one whole image background sample);
2. make the ONNX model ready (download/verify) and build the embedder;
3. extract one CLS feature per sample, reusing the SQLite cache;
4. analyze every scope (duplicates, class outliers, clustering);
5. build the summary.

The analysis can be re-run on the cached features without touching the
model: :func:`reanalyze`.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from . import config as config_module
from . import geometry, indexing, model_store, preprocessing, types
from .analysis import clustering, duplicates, outliers, summary, vectors
from .embedder import DinoV2Embedder
from .feature_store import FeatureStore, feature_key

__all__ = ["reanalyze", "run_analysis"]

EmbedderFactory = Callable[[], Any]


def _noop_progress(stage: str, done: int, total: int, message: str) -> None:
    """Default progress sink."""


def run_analysis(
    config: config_module.ClusterConfig,
    embedder_factory: Optional[EmbedderFactory] = None,
    progress: Optional[types.ProgressFn] = None,
    cancel: Optional[types.CancelToken] = None,
    store: Optional[FeatureStore] = None,
) -> types.ClusterResult:
    """Run the complete analysis and return its result.

    Args:
        config: The validated run configuration.
        embedder_factory: Optional callable returning an embedder with a
            `embed_batch` method (tests inject a deterministic fake).
        progress: Optional progress callback.
        cancel: Optional cooperative cancellation token.
        store: Optional feature store; a normal run opens the one below
            the application data directory itself.

    Returns:
        The complete :class:`types.ClusterResult`.

    Raises:
        types.AnalysisCancelled: when the cancel token fires.
        types.ClusterError: when there is nothing to analyze or the
            model cannot be prepared.
    """

    report = progress or _noop_progress
    token = cancel or types.CancelToken()
    started = time.perf_counter()

    # ------------------------------------------------------------- scan
    report("scan", 0, 1, "扫描数据集…")
    scan_started = time.perf_counter()
    index = indexing.scan_dataset(
        config.dataset.dataset_dir,
        config.dataset,
        cancel=token,
        progress=report,
    )
    report(
        "scan",
        1,
        1,
        "扫描完成：{} 张图片 / {} 个样本".format(
            index.stats.images, index.stats.total_samples
        ),
    )
    scan_s = time.perf_counter() - scan_started
    if index.stats.total_samples <= 0:
        raise types.ClusterError(
            "没有可分析的数据：目录中没有图片，或所有标注都无法解析"
        )
    token.check()

    # ------------------------------------------------------------ model
    model_started = time.perf_counter()
    variant = config_module.get_variant(config.model.variant)
    if embedder_factory is not None:
        embedder = embedder_factory()
        model_info = types.ModelInfo(
            variant=variant.key,
            display_name=variant.display_name,
            onnx_path="",
            sha256="",
            dim=variant.dim,
            device=config.model.device,
            input_size=int(config.model.input_size),
            num_registers=variant.num_registers,
            precision=variant.precision,
            size_bytes=0,
        )
    else:
        report("model", 0, 1, "准备 DINOv2 模型…")
        model_path = model_store.ensure_model(
            variant,
            override_path=config.model.model_path_override,
            mirror=config.model.mirror,
            progress=report,
            cancel=token,
        )
        embedder = DinoV2Embedder(
            model_path, variant, device=config.model.device
        )
        embedder.validate()
        model_info = types.ModelInfo(
            variant=variant.key,
            display_name=variant.display_name,
            onnx_path=str(model_path),
            sha256=variant.sha256,
            dim=variant.dim,
            device=getattr(embedder, "device", config.model.device),
            input_size=int(config.model.input_size),
            num_registers=variant.num_registers,
            precision=variant.precision,
            size_bytes=variant.size_bytes,
        )
    report("model", 1, 1, "模型就绪：{}".format(variant.display_name))
    model_s = time.perf_counter() - model_started
    token.check()

    # ---------------------------------------------------------- extract
    extract_started = time.perf_counter()
    owns_store = False
    active_store = store
    if active_store is None and embedder_factory is None:
        try:
            active_store = FeatureStore(
                config_module.features_db_path()
            )
            owns_store = True
        except Exception as error:  # noqa: BLE001 - cache is optional
            active_store = None
            index.warnings.append(
                "特征缓存不可用，本次全部重新计算：{}".format(error)
            )
    if embedder_factory is not None:
        model_key = "fake:{}:{}".format(
            variant.key, int(config.model.input_size)
        )
    else:
        model_key = config_module.model_id(
            variant, int(config.model.input_size)
        )

    try:
        embedding_set, sha_map = _extract_features(
            index,
            config,
            embedder,
            model_key,
            active_store,
            report,
            token,
        )
    finally:
        if owns_store and active_store is not None:
            active_store.close()
    extract_s = time.perf_counter() - extract_started
    token.check()

    # ---------------------------------------------------------- analyze
    analyze_started = time.perf_counter()
    result = types.ClusterResult(
        config=config,
        model=model_info,
        dataset=index,
        embeddings=embedding_set,
        image_sha1_by_relpath=sha_map,
        warnings=list(index.warnings),
    )
    scopes = [
        scope
        for scope in types.SCOPES
        if embedding_set.subset(scope).matrix.shape[0] > 0
    ]
    total_scopes = max(1, len(scopes))
    for position, scope in enumerate(scopes):
        token.check()
        report(
            "analyze",
            position,
            total_scopes,
            "分析 {}（{} 个样本）".format(scope, len(scopes)),
        )
        analysis = _analyze_scope(
            scope,
            embedding_set,
            config.analysis,
            sha_map,
            progress=report,
            cancel=token,
        )
        if scope == types.SCOPE_OBJECT:
            result.object_analysis = analysis
        else:
            result.background_analysis = analysis
        result.warnings.extend(analysis.warnings)
    report("analyze", total_scopes, total_scopes, "分析完成")
    analyze_s = time.perf_counter() - analyze_started

    # ---------------------------------------------------------- summary
    result.summary = summary.build_summary(result)
    total_s = time.perf_counter() - started
    inferred = max(1, embedding_set.cache_misses)
    result.timings = types.RunTimings(
        scan_s=scan_s,
        model_s=model_s,
        extract_s=extract_s,
        analyze_s=analyze_s,
        total_s=total_s,
        cache_hits=embedding_set.cache_hits,
        cache_misses=embedding_set.cache_misses,
        samples=len(embedding_set.samples),
        ms_per_sample=extract_s * 1000.0 / inferred,
    )
    result.summary.setdefault("timings", result.timings.to_dict())
    report("finish", 1, 1, "完成：{} 个样本".format(len(embedding_set.samples)))
    return result


def reanalyze(
    result: types.ClusterResult,
    analysis_options: config_module.AnalysisOptions,
    progress: Optional[types.ProgressFn] = None,
) -> types.ClusterResult:
    """Re-run only the analysis stage on the features of one result."""

    if result.embeddings is None or not result.embeddings.samples:
        raise types.ClusterError("没有可复用的特征，请重新运行分析")
    report = progress or _noop_progress
    config = dataclasses.replace(
        result.config, analysis=analysis_options
    )
    reanalyzed = types.ClusterResult(
        config=config,
        model=result.model,
        dataset=result.dataset,
        embeddings=result.embeddings,
        image_sha1_by_relpath=dict(result.image_sha1_by_relpath or {}),
        warnings=list(result.warnings),
        timings=result.timings,
    )
    scopes = [
        scope
        for scope in types.SCOPES
        if result.embeddings.subset(scope).matrix.shape[0] > 0
    ]
    total = max(1, len(scopes))
    for position, scope in enumerate(scopes):
        report("analyze", position, total, "重新分析 {}".format(scope))
        analysis = _analyze_scope(
            scope,
            result.embeddings,
            analysis_options,
            reanalyzed.image_sha1_by_relpath,
            progress=report,
        )
        if scope == types.SCOPE_OBJECT:
            reanalyzed.object_analysis = analysis
        else:
            reanalyzed.background_analysis = analysis
    report("analyze", total, total, "重新分析完成")
    reanalyzed.summary = summary.build_summary(reanalyzed)
    return reanalyzed


# ---------------------------------------------------------------- helpers


def _extract_features(
    index: types.DatasetIndex,
    config: config_module.ClusterConfig,
    embedder: Any,
    model_key: str,
    store: Optional[FeatureStore],
    progress: types.ProgressFn,
    cancel: types.CancelToken,
) -> Tuple[types.EmbeddingSet, Dict[str, str]]:
    """Extract one embedding per sample, reusing the feature cache."""

    samples = list(index.samples)
    total = len(samples)
    batch_size = max(1, int(config.model.batch_size))
    input_size = int(config.model.input_size)
    pad_ratio = float(config.dataset.pad_ratio)
    min_object_px = float(config.dataset.min_object_px)

    by_image: Dict[str, List[int]] = {}
    for position, sample in enumerate(samples):
        by_image.setdefault(sample.image_relpath, []).append(position)

    vectors_by_position: Dict[int, np.ndarray] = {}
    sha_map: Dict[str, str] = {}
    warnings: List[str] = []
    pending: List[Tuple[int, str, np.ndarray, str]] = []
    embedded = 0
    hits = 0
    skipped = 0
    done = 0
    progress("extract", 0, total, "提取特征 0/{}".format(total))

    def flush(force: bool = False) -> None:
        nonlocal embedded, done
        while len(pending) >= batch_size or (force and pending):
            chunk = pending[:batch_size]
            del pending[:batch_size]
            cancel.check()
            patches = preprocessing.make_batch(
                [item[2] for item in chunk]
            )
            output = embedder.embed_batch(patches)
            put_items: Dict[str, Tuple[np.ndarray, str]] = {}
            for (position, key, _patch, sha1), vector in zip(
                chunk, output
            ):
                value = np.asarray(vector, dtype=np.float32)
                vectors_by_position[position] = value
                if store is not None:
                    put_items[key] = (value, sha1)
                embedded += 1
            if store is not None and put_items:
                store.put_many(put_items)
            done += len(chunk)
            progress(
                "extract",
                min(done, total),
                total,
                "提取特征 {}/{}（新算 {}）".format(
                    min(done, total), total, embedded
                ),
            )

    for relpath, positions in by_image.items():
        cancel.check()
        sample = samples[positions[0]]
        try:
            image, sha1 = preprocessing.read_image(sample.image_path)
        except (OSError, ValueError) as error:
            skipped += len(positions)
            done += len(positions)
            warnings.append(
                "{}：图片读取失败，跳过 {} 个样本（{}）".format(
                    relpath, len(positions), error
                )
            )
            continue
        sha_map[relpath] = sha1
        keys: List[Tuple[int, str]] = []
        for position in positions:
            item = samples[position]
            key = feature_key(
                model_key,
                sha1,
                item.scope,
                item.kind,
                item.shape_type,
                item.bbox,
                pad_ratio,
                min_object_px,
                input_size,
            )
            keys.append((position, key))
        cached: Dict[str, np.ndarray] = {}
        if store is not None:
            cached = store.get_many([key for _pos, key in keys])
        for position, key in keys:
            item = samples[position]
            if key in cached:
                vectors_by_position[position] = np.asarray(
                    cached[key], dtype=np.float32
                )
                hits += 1
                done += 1
                continue
            patch = _build_patch(
                item, image, config.dataset, input_size
            )
            if patch is None:
                skipped += 1
                done += 1
                warnings.append(
                    "{}：目标 bbox 无效，跳过 1 个样本".format(relpath)
                )
                continue
            pending.append((position, key, patch, sha1))
        if len(pending) >= batch_size:
            flush()
        if done and done % 25 == 0:
            progress(
                "extract",
                min(done, total),
                total,
                "提取特征 {}/{}".format(min(done, total), total),
            )
    flush(force=True)

    kept_positions = [
        position
        for position in range(total)
        if position in vectors_by_position
    ]
    if not kept_positions:
        raise types.ClusterError(
            "所有样本都读取失败，无法分析：{}".format(
                "；".join(warnings[:3]) if warnings else "未知原因"
            )
        )
    matrix = np.stack(
        [vectors_by_position[position] for position in kept_positions],
        axis=0,
    ).astype(np.float32)
    kept_samples = [samples[position] for position in kept_positions]
    index.warnings.extend(warnings)
    progress("extract", total, total, "特征提取完成（新算 {}）".format(embedded))
    return (
        types.EmbeddingSet(
            samples=kept_samples,
            matrix=matrix,
            cache_hits=hits,
            cache_misses=embedded,
        ),
        sha_map,
    )


def _build_patch(
    sample: types.SampleSpec,
    image: np.ndarray,
    dataset_options: config_module.DatasetOptions,
    input_size: int,
) -> Optional[np.ndarray]:
    """Build the normalized patch of one sample, or None when invalid."""

    if sample.scope == types.SCOPE_BACKGROUND:
        return preprocessing.image_patch(image, input_size)
    height, width = image.shape[0], image.shape[1]
    rect = geometry.expand_bbox(
        sample.bbox,
        width,
        height,
        float(dataset_options.pad_ratio),
        float(dataset_options.min_object_px),
    )
    if rect is None:
        return None
    return preprocessing.object_patch(image, rect, input_size)


def _analyze_scope(
    scope: str,
    embeddings: types.EmbeddingSet,
    options: config_module.AnalysisOptions,
    sha_map: Dict[str, str],
    progress: Optional[types.ProgressFn] = None,
    cancel: Optional[types.CancelToken] = None,
) -> types.AnalysisResult:
    """Run duplicates, outliers and clustering on one scope."""

    subset = embeddings.subset(scope)
    count = subset.matrix.shape[0]
    if count == 0:
        return types.AnalysisResult(scope=scope)
    token = cancel or types.CancelToken()
    report = progress or _noop_progress
    token.check()
    raw = vectors.l2_normalize(subset.matrix)
    if options.pca_dim > 0 and count > 2000:
        space = vectors.pca_whiten(raw, int(options.pca_dim))
    else:
        space = raw
    rng = np.random.default_rng(int(options.seed))

    # identical files are a whole image concept: an image that carries
    # several targets contributes several samples, grouping those by the
    # file hash would flag two different targets as duplicates
    exact_sha_map = sha_map if scope == types.SCOPE_BACKGROUND else None
    duplicate_groups = duplicates.find_duplicates(
        subset.samples,
        raw,
        options,
        image_sha1_by_relpath=exact_sha_map,
    )
    labels = [sample.label for sample in subset.samples]
    if scope == types.SCOPE_OBJECT or len(set(labels)) > 1:
        outlier_hits = outliers.find_outliers(
            subset.samples, raw, options
        )
    else:
        outlier_hits = []

    token.check()
    cluster_list, cluster_of, scatter_xy, metrics, warns = (
        clustering.run_clustering(
            subset.samples,
            raw,
            space,
            options,
            rng,
            progress=report,
        )
    )
    duplicate_samples = sum(len(group.members) for group in duplicate_groups)
    mislabel_count = sum(
        1
        for hit in outlier_hits
        if "mislabel_suspect" in hit.flags
    )
    metrics = dict(metrics)
    metrics.update(
        {
            "sample_count": int(count),
            "duplicate_groups": len(duplicate_groups),
            "duplicate_samples": int(duplicate_samples),
            "dup_rate": (
                float(duplicate_samples) / float(count) if count else 0.0
            ),
            "outlier_count": len(outlier_hits),
            "mislabel_count": int(mislabel_count),
        }
    )
    return types.AnalysisResult(
        scope=scope,
        duplicates=duplicate_groups,
        outliers=outlier_hits,
        clusters=cluster_list,
        cluster_of=cluster_of,
        metrics=metrics,
        warnings=list(warns),
        scatter_xy=scatter_xy,
    )
