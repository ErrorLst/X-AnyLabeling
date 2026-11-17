"""Synthetic LabelMe datasets and fake model objects."""

import json
import os
import os.path as osp
from types import SimpleNamespace

from PIL import Image


class FakePoint:
    def __init__(self, x, y):
        self._x = float(x)
        self._y = float(y)

    def x(self):
        return self._x

    def y(self):
        return self._y


class FakeShape:
    def __init__(self, label, score, points, shape_type="rectangle"):
        self.label = label
        self.score = float(score)
        self.points = [FakePoint(x, y) for x, y in points]
        self.shape_type = shape_type


class FakeRunner:
    def __init__(self, predictions=None, info=None):
        self.predictions = predictions or {}
        self.info = info or {"task": "detect"}

    def predict(self, image_path):
        return list(self.predictions.get(osp.basename(image_path), []))

    def model_info(self):
        return dict(self.info)


class FakeEmbedder:
    def embed_batch(self, patches):
        import numpy as np

        count = len(patches)
        matrix = np.zeros((count, 4), dtype=np.float32)
        matrix[:, 0] = 1.0
        return matrix


def _doc(name, shapes, width=80, height=60):
    return {
        "version": "5.2.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": name,
        "imageData": None,
        "imageWidth": width,
        "imageHeight": height,
    }


def _shape(label, points, shape_type="rectangle"):
    return {
        "label": label,
        "points": [[float(x), float(y)] for x, y in points],
        "shape_type": shape_type,
        "group_id": None,
        "description": "",
        "flags": {},
    }


def make_dataset(root, task="hbb"):
    """Create a four-image complete LabelMe dataset."""

    os.makedirs(root, exist_ok=True)
    Image.new("RGB", (80, 60), (255, 0, 0)).save(osp.join(root, "a.jpg"))
    Image.new("RGB", (80, 60), (0, 255, 0)).save(osp.join(root, "b.jpg"))
    Image.new("RGB", (80, 60), (0, 0, 255)).save(osp.join(root, "c.jpg"))
    Image.new("RGB", (80, 60), (20, 20, 20)).save(osp.join(root, "d.jpg"))
    with open(osp.join(root, "a.json"), "w", encoding="utf-8") as handle:
        json.dump(
            _doc("a.jpg", [_shape("scratch", [(5, 5), (30, 25)])]),
            handle,
        )
    with open(osp.join(root, "b.json"), "w", encoding="utf-8") as handle:
        json.dump(
            _doc(
                "b.jpg",
                [
                    _shape(
                        "scratch",
                        [(8, 8), (40, 20), (30, 35)],
                        "polygon",
                    )
                ],
            ),
            handle,
        )
    with open(osp.join(root, "c.json"), "w", encoding="utf-8") as handle:
        json.dump(_doc("c.jpg", []), handle)
    # d.jpg has no json -> background
    return root


def write_classes(path, names=("scratch",)):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(names) + "\n")
    return path
