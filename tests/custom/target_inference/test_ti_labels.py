"""LabelMe output tests."""

from anylabeling.custom.target_inference import labels
from anylabeling.custom.target_inference.types import Prediction


def _rectangle():
    return Prediction(
        label="scratch",
        score=0.87654321,
        points=[(5, 5), (25, 20)],
        bbox=(5, 5, 25, 20),
    )


def test_rectangle_uses_two_points_and_keeps_score():
    shape = labels.prediction_shape(_rectangle())
    assert shape["label"] == "scratch"
    assert shape["score"] == 0.876543
    assert shape["points"] == [[5.0, 5.0], [25.0, 20.0]]
    assert shape["shape_type"] == "rectangle"
    assert shape["description"] == ""


def test_polygon_uses_all_points():
    shape = labels.prediction_shape(
        Prediction(
            label="dent",
            score=0.9,
            points=[(1, 1), (5, 1), (5, 6)],
            bbox=(1, 1, 5, 6),
            shape_type="polygon",
        )
    )
    assert shape["shape_type"] == "polygon"
    assert len(shape["points"]) == 3


def test_build_doc_has_labelme_fields():
    doc = labels.build_doc(
        [_rectangle()], "C:/data/a.jpg", 80, 60
    )
    assert doc["version"] == "5.2.1"
    assert doc["flags"] == {}
    assert doc["imagePath"] == "a.jpg"
    assert doc["imageData"] is None
    assert doc["imageHeight"] == 60
    assert doc["imageWidth"] == 80
    assert len(doc["shapes"]) == 1


def test_dump_doc_is_utf8_with_newline():
    text = labels.dump_doc({"label": "缺陷"})
    assert "缺陷" in text
    assert text.endswith("\n")
