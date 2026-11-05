"""End to end tests of the headless pipeline with a fake embedder."""

import dataclasses
import os

import pytest

from anylabeling.custom.cluster_analysis import config as config_module
from anylabeling.custom.cluster_analysis import pipeline, types
from anylabeling.custom.cluster_analysis.feature_store import FeatureStore


def _add_image(fakes, root, relpath, shapes, tags=None, color=(120, 80, 40)):
    image_path = fakes.write_image(
        os.path.join(root, relpath), size=(64, 48), color=color
    )
    stem = os.path.splitext(os.path.join(root, relpath))[0]
    fakes.write_labelme(
        stem + ".json",
        os.path.basename(relpath),
        64,
        48,
        shapes,
        tags=tags,
    )
    return image_path


def _make_dataset(fakes, root):
    _add_image(
        fakes,
        root,
        "obj/cat_a.jpg",
        [
            fakes.rect_shape("cat", 4, 4, 40, 40),
            fakes.rect_shape("dog", 10, 10, 50, 40),
        ],
    )
    _add_image(
        fakes,
        root,
        "obj/cat_b.jpg",
        [fakes.rect_shape("cat", 4, 4, 40, 40)],
    )
    _add_image(
        fakes,
        root,
        "obj/cat_c.jpg",
        [fakes.rect_shape("cat", 6, 6, 44, 44)],
        color=(40, 160, 90),
    )
    fakes.make_image_only(root, "bg/empty.jpg")
    _add_image(
        fakes, root, "bg/tags.jpg", [], tags=["normal"],
        color=(90, 90, 160),
    )


def _make_config(root):
    return config_module.ClusterConfig(
        dataset=config_module.DatasetOptions(dataset_dir=root),
        model=config_module.ModelOptions(variant="dinov2-small"),
        analysis=config_module.AnalysisOptions(
            knn_k=3, min_class_samples=2, min_cluster_size=2
        ),
    )


def test_fixed_scope_rule_and_result_shape(ca_work, ca_fakes):
    _make_dataset(ca_fakes, ca_work)
    result = pipeline.run_analysis(
        _make_config(ca_work),
        embedder_factory=lambda: ca_fakes.FakeEmbedder(dim=384),
    )
    stats = result.dataset.stats
    assert stats.object_samples == 4
    assert stats.background_samples == 2
    assert stats.images == 5
    object_samples = [
        item
        for item in result.embeddings.samples
        if item.scope == types.SCOPE_OBJECT
    ]
    background_samples = [
        item
        for item in result.embeddings.samples
        if item.scope == types.SCOPE_BACKGROUND
    ]
    assert len(object_samples) == 4
    assert len(background_samples) == 2
    # the image with targets never produces a whole image sample
    assert all(
        item.shape_index >= 0 for item in object_samples
    )
    assert all(item.shape_index == -1 for item in background_samples)
    labels = {item.label for item in background_samples}
    assert "normal" in labels
    assert "背景" in labels
    assert result.object_analysis is not None
    assert result.background_analysis is not None
    assert result.object_analysis.sample_count == 4
    assert result.background_analysis.sample_count == 2
    assert result.model.variant == "dinov2-small"
    assert result.timings.samples == 6
    assert result.timings.cache_misses == 6
    assert result.timings.ms_per_sample > 0
    summary = result.summary
    for key in ("health_score", "object", "background", "dataset"):
        assert key in summary
    assert summary["dataset"]["object_samples"] == 4
    assert summary["dataset"]["background_samples"] == 2


def test_exact_file_groups_stay_on_the_background_scope(
    ca_work, ca_fakes
):
    _make_dataset(ca_fakes, ca_work)
    result = pipeline.run_analysis(
        _make_config(ca_work),
        embedder_factory=lambda: ca_fakes.FakeEmbedder(dim=384),
    )
    for group in result.object_analysis.duplicates:
        assert group.kind != "exact-file"
    for group in result.background_analysis.duplicates:
        assert group.kind in ("embedding", "exact-file")


def test_duplicates_and_health_score(ca_work, ca_fakes):
    _make_dataset(ca_fakes, ca_work)
    result = pipeline.run_analysis(
        _make_config(ca_work),
        embedder_factory=lambda: ca_fakes.FakeEmbedder(dim=384),
    )
    assert result.object_analysis.duplicates
    for group in result.object_analysis.duplicates:
        assert group.size >= 2 if hasattr(group, "size") else True
    assert 0.0 <= result.summary["health_score"] <= 100.0


def test_feature_cache_is_reused(ca_work, ca_fakes):
    _make_dataset(ca_fakes, ca_work)
    db_path = os.path.join(ca_work, "features.sqlite3")
    config = _make_config(ca_work)
    store = FeatureStore(db_path)
    try:
        first_embedder = ca_fakes.FakeEmbedder(dim=384)
        first = pipeline.run_analysis(
            config,
            embedder_factory=lambda: first_embedder,
            store=store,
        )
        assert first_embedder.calls == 6
        assert first.timings.cache_misses == 6
        second_embedder = ca_fakes.FakeEmbedder(dim=384)
        second = pipeline.run_analysis(
            config,
            embedder_factory=lambda: second_embedder,
            store=store,
        )
        assert second_embedder.calls == 0
        assert second.timings.cache_hits == 6
        assert second_embedder.batches == 0
    finally:
        store.close()


def test_cancel_token_stops_the_run(ca_work, ca_fakes):
    _make_dataset(ca_fakes, ca_work)
    token = types.CancelToken()
    token.set()
    with pytest.raises(types.AnalysisCancelled):
        pipeline.run_analysis(
            _make_config(ca_work),
            embedder_factory=lambda: ca_fakes.FakeEmbedder(dim=384),
            cancel=token,
        )


def test_empty_directory_raises(ca_work):
    config = _make_config(ca_work)
    with pytest.raises(types.ClusterError):
        pipeline.run_analysis(
            config,
            embedder_factory=lambda: None,
        )


def test_reanalyze_uses_cached_features(ca_work, ca_fakes):
    _make_dataset(ca_fakes, ca_work)
    result = pipeline.run_analysis(
        _make_config(ca_work),
        embedder_factory=lambda: ca_fakes.FakeEmbedder(dim=384),
    )
    new_options = dataclasses.replace(
        result.config.analysis,
        cluster_algo="kmeans-manual",
        cluster_k=2,
    )
    reanalyzed = pipeline.reanalyze(result, new_options)
    assert reanalyzed.embeddings is result.embeddings
    assert reanalyzed.object_analysis is not None
    assert reanalyzed.summary["health_score"] >= 0.0
    clusters = reanalyzed.object_analysis.clusters
    assert all(cluster.cluster_id < 2 for cluster in clusters)


def test_progress_records_scan_and_extract(ca_work, ca_fakes):
    _make_dataset(ca_fakes, ca_work)
    recorder = ca_fakes.ProgressRecorder()
    pipeline.run_analysis(
        _make_config(ca_work),
        embedder_factory=lambda: ca_fakes.FakeEmbedder(dim=384),
        progress=recorder,
    )
    stages = set(recorder.stages())
    assert "scan" in stages
    assert "extract" in stages
    assert "analyze" in stages
