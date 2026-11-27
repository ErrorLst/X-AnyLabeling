"""Synthetic data directories and fake model objects."""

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
        self.model = SimpleNamespace(conf_thres=0.25)

    def predict(self, image_path):
        return list(self.predictions.get(osp.basename(image_path), []))

    def model_info(self):
        return dict(self.info)


def write_image(path):
    os.makedirs(osp.dirname(path), exist_ok=True)
    Image.new("RGB", (80, 60), (255, 0, 0)).save(path)
    return path


def write_json(path, shapes):
    os.makedirs(osp.dirname(path), exist_ok=True)
    doc = {
        "version": "5.2.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": osp.basename(path),
        "imageData": None,
        "imageHeight": 60,
        "imageWidth": 80,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle)
    return path


def make_dataset(root):
    "Create three images, including a labeled and an empty-json one."

    os.makedirs(root, exist_ok=True)
    write_image(osp.join(root, "a.jpg"))
    write_json(
        osp.join(root, "a.json"),
        [{"label": "scratch", "points": [[5, 5], [30, 25]],
          "shape_type": "rectangle"}],
    )
    write_image(osp.join(root, "b.jpg"))
    write_json(osp.join(root, "b.json"), [])
    write_image(osp.join(root, "sub", "c.jpg"))
    return root


def write_classes(path, names=("scratch", "dent")):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(names) + "\n")
    return path
