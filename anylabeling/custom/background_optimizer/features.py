"""DINOv2 feature extraction for false-positive crops."""

from __future__ import annotations

import os
from typing import Any, List, Optional, Sequence

from . import config
from .types import FpSample


def _padded_bbox(bbox, width, height, pad_ratio=config.CROP_PAD_RATIO):
    x0, y0, x1, y1 = [float(value) for value in bbox]
    pad_x = (x1 - x0) * float(pad_ratio)
    pad_y = (y1 - y0) * float(pad_ratio)
    x0 = max(0.0, x0 - pad_x)
    y0 = max(0.0, y0 - pad_y)
    x1 = min(float(width), x1 + pad_x)
    y1 = min(float(height), y1 + pad_y)
    if x1 <= x0 or y1 <= y0:
        return None
    return (int(x0), int(y0), int(x1), int(y1))


def ensure_embedder(project, progress=None, cancel=None):
    """Resolve the DINOv2 ONNX model and build an embedder."""

    from anylabeling.custom.cluster_analysis import config as ca_config
    from anylabeling.custom.cluster_analysis import model_store
    from anylabeling.custom.cluster_analysis.embedder import DinoV2Embedder

    settings = project.settings
    key = str(settings.get("dino_variant") or config.DINO_VARIANT)
    try:
        variant = ca_config.get_variant(key)
    except Exception as error:  # noqa: BLE001
        raise config.ProjectError("DINO 模型变体无效：%s" % error)
    model_path = model_store.ensure_model(
        variant,
        override_path=str(settings.get("dino_model_path") or ""),
        progress=progress,
        cancel=cancel,
    )
    embedder = DinoV2Embedder(
        model_path,
        variant,
        device=str(settings.get("dino_device") or config.DINO_DEVICE),
    )
    info = embedder.validate()
    return embedder, info


def extract_features(
    project,
    samples: Sequence[FpSample],
    progress=None,
    cancel=None,
    embedder=None,
):
    """Fill sample.vector for every crop that can be decoded."""

    if not samples:
        return [], {}
    if embedder is None:
        embedder, info = ensure_embedder(project, progress, cancel)
    else:
        info = {}
    from anylabeling.custom.cluster_analysis import preprocessing
    from anylabeling.custom.model_validation.inference import load_image_rgb

    settings = project.settings
    input_size = int(settings.get("dino_input_size") or config.DINO_INPUT_SIZE)
    batch_size = max(1, int(settings.get("dino_batch_size") or 8))
    by_image = {}
    for sample in samples:
        by_image.setdefault(sample.relpath, []).append(sample)
    done = 0
    total = len(samples)
    pending = []
    warnings = []

    def flush(force=False):
        nonlocal done
        while len(pending) >= batch_size or (force and pending):
            chunk = pending[:batch_size]
            del pending[:batch_size]
            if cancel is not None and cancel.is_set():
                raise config.ExportCancelled("已取消")
            patches = preprocessing.make_batch([item[1] for item in chunk])
            vectors = embedder.embed_batch(patches)
            for (sample, _patch), vector in zip(chunk, vectors):
                sample.vector = vector
                done += 1
            if progress is not None:
                progress(
                    "extract", min(done, total), total,
                    "提取特征 %d/%d" % (min(done, total), total),
                )

    for relpath, group in by_image.items():
        if cancel is not None and cancel.is_set():
            raise config.ExportCancelled("已取消")
        try:
            rgb = load_image_rgb(group[0].image_path)
        except Exception as error:  # noqa: BLE001
            warnings.append("%s：图片解码失败（%s）" % (relpath, error))
            done += len(group)
            continue
        height, width = rgb.shape[0], rgb.shape[1]
        for sample in group:
            sample.width = width
            sample.height = height
            bbox = _padded_bbox(sample.bbox, width, height)
            if bbox is None:
                warnings.append("%s：裁剪框无效" % sample.pred_id)
                done += 1
                continue
            try:
                patch = preprocessing.object_patch(rgb, bbox, input_size)
            except Exception as error:  # noqa: BLE001
                warnings.append(
                    "%s：裁剪失败（%s）" % (sample.pred_id, error)
                )
                done += 1
                continue
            pending.append((sample, patch))
        if len(pending) >= batch_size:
            flush()
    flush(force=True)
    return list(samples), {"dino": info, "warnings": warnings}
