"""Fake helpers shared by the cluster analysis tests.

Everything in this module writes only below the caller provided
directory: the tests never touch the repository and never delete
anything (scratch directories are moved to the temp trash by the
conftest fixtures).
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
from PIL import Image

__all__ = [
    "FakeEmbedder",
    "FakeOnnxSession",
    "ProgressRecorder",
    "make_dataset",
    "make_embeddings",
    "make_image",
    "make_image_only",
    "make_labelme",
    "make_pair",
    "polygon_shape",
    "rect_shape",
    "write_image",
    "write_labelme",
]

IMAGE_SIZE = (64, 48)


def write_image(path, size=IMAGE_SIZE, color=(120, 80, 40)):
    """Write a small RGB image and return its path."""

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    image = Image.new("RGB", tuple(size), tuple(color))
    image.save(path)
    return str(path)


def write_labelme(
    json_path,
    image_relpath,
    width,
    height,
    shapes,
    tags=None,
    image_data=None,
):
    """Write one xlabel/labelme json file and return its path."""

    parent = os.path.dirname(os.path.abspath(json_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    document = {
        "version": "4.2.0",
        "flags": {},
        "checked": False,
        "shapes": list(shapes or []),
        "imagePath": str(image_relpath),
        "imageData": image_data,
        "imageHeight": int(height),
        "imageWidth": int(width),
    }
    if tags is not None:
        document["tags"] = list(tags)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, ensure_ascii=False)
    return str(json_path)


def make_image_only(root, relpath, size=IMAGE_SIZE):
    """Write one image without a label file and return its path."""

    return write_image(os.path.join(root, relpath), size=size)


def make_pair(root, relpath, shapes, tags=None, size=IMAGE_SIZE):
    """Write one image plus its sibling json and return both paths."""

    image_path = write_image(os.path.join(root, relpath), size=size)
    stem = os.path.splitext(os.path.join(root, relpath))[0]
    label_path = write_labelme(
        stem + ".json",
        os.path.basename(relpath),
        size[0],
        size[1],
        shapes,
        tags=tags,
    )
    return image_path, label_path


def make_dataset(root, specs):
    """Build a tiny dataset from a list of spec dictionaries.

    Each spec accepts the keys `relpath`, `shapes`, `tags` and
    `size`; a spec without `shapes` writes only the image.
    """

    pairs = []
    for spec in specs:
        relpath = spec["relpath"]
        if spec.get("no_label") or "shapes" not in spec:
            pairs.append((make_image_only(root, relpath), ""))
            continue
        pairs.append(
            make_pair(
                root,
                relpath,
                spec.get("shapes") or [],
                tags=spec.get("tags"),
                size=spec.get("size", IMAGE_SIZE),
            )
        )
    return pairs


def rect_shape(label, x0, y0, x1, y1, group_id=None):
    """Return one rectangle shape in json form."""

    return {
        "label": label,
        "points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "group_id": group_id,
        "description": "",
        "shape_type": "rectangle",
        "flags": {},
        "attributes": {},
    }


def polygon_shape(label, points, group_id=None):
    """Return one polygon shape in json form."""

    return {
        "label": label,
        "points": [[float(x), float(y)] for x, y in points],
        "group_id": group_id,
        "description": "",
        "shape_type": "polygon",
        "flags": {},
        "attributes": {},
    }


def make_embeddings(
    n_per_cluster=30,
    n_clusters=3,
    dim=16,
    seed=7,
    spread=0.05,
):
    """Return (matrix, labels) of well separated normalized blobs."""

    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    rows = []
    labels = []
    for index in range(n_clusters):
        noise = rng.standard_normal((n_per_cluster, dim)).astype(np.float32)
        noise *= spread
        block = centers[index] + noise
        block /= np.linalg.norm(block, axis=1, keepdims=True)
        rows.append(block)
        labels.extend([index] * n_per_cluster)
    return np.concatenate(rows, axis=0), labels


class FakeOnnxSession:
    """Deterministic stand-in for OnnxBaseModel."""

    def __init__(self, dim=384, num_registers=0, token_count=257):
        self.dim = dim
        self.num_registers = num_registers
        self.token_count = token_count
        self.calls = 0

    def get_input_name(self):
        return "pixel_values"

    def get_input_shape(self):
        return [None, 3, None, None]

    def get_output_name(self):
        return ["last_hidden_state"]

    @staticmethod
    def vector_for(sample, dim):
        array = np.ascontiguousarray(sample, dtype=np.float32)
        digest = hashlib.sha1(array.tobytes()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        vector = rng.standard_normal(dim).astype(np.float32)
        norm = float(np.linalg.norm(vector)) or 1.0
        return vector / norm

    def get_ort_inference(
        self, blob=None, inputs=None, extract=True, squeeze=False
    ):
        data = blob
        if data is None and inputs:
            data = next(iter(inputs.values()))
        batch = np.asarray(data, dtype=np.float32)
        if batch.ndim == 3:
            batch = batch[None, ...]
        tokens = self.token_count + self.num_registers
        out = np.zeros((batch.shape[0], tokens, self.dim), np.float32)
        for index in range(batch.shape[0]):
            out[index, 0, :] = self.vector_for(batch[index], self.dim)
        self.calls += 1
        return out if extract else [out]


class FakeEmbedder:
    """Deterministic stand-in for the DINOv2 embedder."""

    def __init__(self, dim=384):
        self.dim = dim
        self.calls = 0
        self.batches = 0

    def embed_batch(self, patches):
        array = np.asarray(patches, dtype=np.float32)
        if array.ndim == 3:
            array = array[None, ...]
        vectors = np.zeros((array.shape[0], self.dim), np.float32)
        for index in range(array.shape[0]):
            vectors[index] = FakeOnnxSession.vector_for(
                array[index], self.dim
            )
        self.calls += array.shape[0]
        self.batches += 1
        return vectors


class ProgressRecorder:
    """Callable progress reporter that keeps every update."""

    def __init__(self):
        self.updates = []

    def __call__(self, stage, done, total, message):
        self.updates.append((stage, int(done), int(total), str(message)))

    def stages(self):
        return [item[0] for item in self.updates]
