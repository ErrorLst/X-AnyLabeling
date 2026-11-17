"""LabelMe/YOLO conversion and staging marker tests."""

import os
import os.path as osp

from anylabeling.custom.background_optimizer import config, labels
from anylabeling.custom.background_optimizer.types import Prediction


def _doc(shapes):
    return {"shapes": shapes, "imageWidth": 100, "imageHeight": 50}


def _shape(label, points, shape_type="rectangle"):
    return {
        "label": label,
        "points": points,
        "shape_type": shape_type,
        "description": "",
        "flags": {},
    }


def test_hbb_conversion_normalizes_bbox():
    doc = _doc([_shape("scratch", [[10, 5], [30, 25]])])
    lines, warnings = labels.doc_to_yolo_lines(
        doc, ["scratch"], config.TASK_HBB, 100, 50
    )
    assert warnings == []
    assert lines == ["0 0.200000 0.300000 0.200000 0.400000"]


def test_seg_conversion_uses_polygon_points():
    doc = _doc(
        [
            _shape(
                "scratch", [[10, 5], [30, 5], [30, 25]], "polygon"
            )
        ]
    )
    lines, _warnings = labels.doc_to_yolo_lines(
        doc, ["scratch"], config.TASK_SEG, 100, 50
    )
    assert lines[0].startswith("0 ")
    assert len(lines[0].split()) == 7


def test_non_region_shape_is_skipped():
    doc = _doc([_shape("scratch", [[1, 1]], "point")])
    lines, warnings = labels.doc_to_yolo_lines(
        doc, ["scratch"], config.TASK_HBB, 100, 50
    )
    assert lines == []
    assert warnings


def test_unknown_class_is_skipped_with_warning():
    doc = _doc([_shape("other", [[1, 1], [5, 5]])])
    lines, warnings = labels.doc_to_yolo_lines(
        doc, ["scratch"], config.TASK_HBB, 100, 50
    )
    assert lines == []
    assert warnings


def test_prediction_marker_round_trip():
    prediction = Prediction(
        pred_id="a.jpg#p0",
        label="scratch",
        score=0.9,
        points=[(1.0, 2.0), (3.0, 4.0)],
        bbox=(1.0, 2.0, 3.0, 4.0),
    )
    shape = labels.prediction_shape(prediction)
    assert labels.marker_pred_id(shape) == "a.jpg#p0"
    missed = labels.missed_shape(shape)
    assert missed["label"] == "scratch"
    assert missed["description"] == config.MISSED_DESCRIPTION
