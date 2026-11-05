"""Tests of the pure geometry helpers."""

import pytest

from anylabeling.custom.cluster_analysis import geometry


def test_bbox_area_of_a_normal_box():
    assert geometry.bbox_area((1.0, 2.0, 5.0, 8.0)) == pytest.approx(24.0)


def test_bbox_area_of_invalid_boxes():
    assert geometry.bbox_area(None) == 0.0
    assert geometry.bbox_area((1.0, 2.0)) == 0.0
    assert geometry.bbox_area((5.0, 2.0, 1.0, 8.0)) == 0.0
    assert geometry.bbox_area((1.0, float("nan"), 5.0, 8.0)) == 0.0


@pytest.mark.parametrize(
    "shape_type",
    [
        "rectangle",
        "rotation",
        "quadrilateral",
        "polygon",
        "linestrip",
        "line",
        "cuboid",
    ],
)
def test_point_based_shape_types_use_min_max(shape_type):
    points = [[10, 20], [30, 5], [12, 40]]
    assert geometry.shape_bbox(shape_type, points) == (10.0, 5.0, 30.0, 40.0)


def test_circle_uses_center_and_radius_edge():
    points = [[30.0, 20.0], [40.0, 20.0]]
    assert geometry.shape_bbox("circle", points) == (20.0, 10.0, 40.0, 30.0)


def test_circle_of_a_diagonal_radius():
    points = [[10.0, 10.0], [13.0, 14.0]]
    bbox = geometry.shape_bbox("circle", points)
    assert bbox == pytest.approx((5.0, 5.0, 15.0, 15.0))


def test_circle_with_one_point_is_invalid():
    assert geometry.shape_bbox("circle", [[10.0, 10.0]]) is None
    assert geometry.shape_bbox(
        "circle", [[10.0, 10.0], [10.0, 10.0]]
    ) is None


def test_point_becomes_a_square_around_the_annotation():
    bbox = geometry.shape_bbox("point", [[100.0, 50.0]])
    assert bbox == (68.0, 18.0, 132.0, 82.0)
    small = geometry.shape_bbox("point", [[100.0, 50.0]], 5.0)
    assert small == (95.0, 45.0, 105.0, 55.0)


def test_point_with_zero_half_size_is_invalid():
    assert geometry.shape_bbox("point", [[1.0, 1.0]], 0.0) is None


@pytest.mark.parametrize(
    "shape_type, points",
    [
        ("rectangle", []),
        ("rectangle", None),
        ("polygon", [[1.0, 2.0]]),
        ("rectangle", [[0.0, 0.0], [5.0, 0.0]]),
        ("polygon", [[float("nan"), 0.0], [5.0, 5.0]]),
        ("rectangle", [[0.0, 0.0], [float("inf"), 5.0]]),
        ("polygon", [["a", "b"], [1.0, 2.0]]),
        ("polygon", [[0.0, 0.0], 7]),
    ],
)
def test_invalid_or_degenerate_shapes_return_none(shape_type, points):
    assert geometry.shape_bbox(shape_type, points) is None


def test_unknown_shape_type_falls_back_to_min_max():
    assert geometry.shape_bbox("whatever", [[1, 2], [3, 4]]) == (
        1.0,
        2.0,
        3.0,
        4.0,
    )


def test_expand_bbox_grows_every_side_by_the_ratio():
    expanded = geometry.expand_bbox(
        (20.0, 10.0, 60.0, 30.0), 100, 100, 0.5, 0
    )
    assert expanded == (0, 0, 80, 40)


def test_expand_bbox_clamps_to_the_image():
    expanded = geometry.expand_bbox((2.0, 2.0, 8.0, 8.0), 10, 10, 0.5, 0)
    assert expanded == (0, 0, 10, 10)


def test_expand_bbox_grows_small_boxes_to_the_minimum_side():
    expanded = geometry.expand_bbox(
        (40.0, 40.0, 44.0, 44.0), 200, 200, 0.0, 20
    )
    assert expanded == (32, 32, 52, 52)


def test_expand_bbox_rounds_outwards():
    expanded = geometry.expand_bbox(
        (10.2, 10.8, 20.4, 21.1), 100, 100, 0.0, 0
    )
    assert expanded == (10, 10, 21, 22)


@pytest.mark.parametrize(
    "bbox, width, height",
    [
        (None, 10, 10),
        ((5.0, 5.0, 5.0, 9.0), 10, 10),
        ((5.0, 5.0, 1.0, 9.0), 10, 10),
        ((float("nan"), 1.0, 5.0, 6.0), 10, 10),
        ((1.0, 1.0, 5.0, 6.0), 0, 10),
        ((100.0, 100.0, 120.0, 120.0), 50, 50),
    ],
)
def test_expand_bbox_invalid_input_returns_none(bbox, width, height):
    assert geometry.expand_bbox(bbox, width, height, 0.1, 8) is None


def test_expand_bbox_scales_with_the_long_side():
    expanded = geometry.expand_bbox(
        (10.0, 10.0, 30.0, 20.0), 200, 200, 0.1, 8
    )
    assert expanded == (8, 9, 32, 21)


def test_merge_bboxes_returns_the_enclosing_box():
    merged = geometry.merge_bboxes(
        [(1.0, 2.0, 3.0, 4.0), (0.0, 5.0, 2.0, 9.0)]
    )
    assert merged == (0.0, 2.0, 3.0, 9.0)


def test_merge_bboxes_skips_invalid_members():
    merged = geometry.merge_bboxes([None, (1.0, 2.0, 3.0, 4.0), ()])
    assert merged == (1.0, 2.0, 3.0, 4.0)


def test_merge_bboxes_of_nothing_is_none():
    assert geometry.merge_bboxes([]) is None
    assert geometry.merge_bboxes([None, ()]) is None
