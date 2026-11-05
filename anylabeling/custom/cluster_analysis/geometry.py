"""Pure geometry helpers of the dataset cluster analysis.

The module turns LabelMe shape descriptions into pixel bounding boxes
and pads or merges them before cropping.  It imports only the standard
library: no Qt, no numpy and no onnxruntime, so it stays cheap to call
from any thread.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

__all__ = [
    "BBox",
    "bbox_area",
    "expand_bbox",
    "merge_bboxes",
    "shape_bbox",
]

#: Axis aligned box as (x0, y0, x1, y1).
BBox = Tuple[float, float, float, float]

#: Smallest usable side of a box, in pixels.
_MIN_SIDE = 1e-6

#: Shape types whose two first points describe a circle.
_CIRCLE_TYPES = frozenset({"circle"})

#: Shape types whose first point is a point annotation.
_POINT_TYPES = frozenset({"point"})


def _as_float(value) -> Optional[float]:
    """Return a finite float, or None when value is not a number."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _as_point(point) -> Optional[Tuple[float, float]]:
    """Return one finite (x, y) pair, or None when it is invalid."""

    if point is None:
        return None
    try:
        x = float(point[0])
        y = float(point[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


def _validated(bbox: Optional[BBox]) -> Optional[BBox]:
    """Return the box when its width and height are usable, else None."""

    if bbox is None:
        return None
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    if width < _MIN_SIDE or height < _MIN_SIDE:
        return None
    return bbox


def _points_bbox(points) -> Optional[BBox]:
    """Return the axis aligned box of a point list, or None."""

    if points is None:
        return None
    try:
        rows = list(points)
    except TypeError:
        return None
    if not rows:
        return None
    xs = []
    ys = []
    for row in rows:
        point = _as_point(row)
        if point is None:
            return None
        xs.append(point[0])
        ys.append(point[1])
    return (min(xs), min(ys), max(xs), max(ys))


def _circle_bbox(points) -> Optional[BBox]:
    """Return the box of a circle described by centre and edge point."""

    if points is None:
        return None
    try:
        rows = list(points)
    except TypeError:
        return None
    if len(rows) < 2:
        return None
    center = _as_point(rows[0])
    edge = _as_point(rows[1])
    if center is None or edge is None:
        return None
    radius = math.hypot(edge[0] - center[0], edge[1] - center[1])
    if not math.isfinite(radius) or radius <= 0.0:
        return None
    return (
        center[0] - radius,
        center[1] - radius,
        center[0] + radius,
        center[1] + radius,
    )


def _point_bbox(points, half_size: float) -> Optional[BBox]:
    """Return the square box of a point annotation."""

    if points is None or half_size <= 0.0:
        return None
    try:
        rows = list(points)
    except TypeError:
        return None
    if not rows:
        return None
    center = _as_point(rows[0])
    if center is None:
        return None
    return (
        center[0] - half_size,
        center[1] - half_size,
        center[0] + half_size,
        center[1] + half_size,
    )


def bbox_area(bbox) -> float:
    """Return the area of a box, or 0.0 when it is invalid.

    Args:
        bbox: Sequence of four numbers (x0, y0, x1, y1).

    Returns:
        The non negative area as a float.
    """

    if not bbox:
        return 0.0
    try:
        values = [float(bbox[index]) for index in range(4)]
    except (TypeError, ValueError, IndexError, KeyError):
        return 0.0
    if not all(math.isfinite(value) for value in values):
        return 0.0
    width = max(0.0, values[2] - values[0])
    height = max(0.0, values[3] - values[1])
    return float(width * height)


def shape_bbox(
    shape_type: str,
    points,
    point_half_size_px: float = 32.0,
) -> Optional[BBox]:
    """Return the pixel bounding box of one LabelMe shape.

    Circle shapes take the first point as the centre and the second one
    as a point on the edge.  Point shapes become a square centred on the
    annotation.  Every other known shape type (rectangle, rotation,
    quadrilateral, polygon, linestrip, line, cuboid) uses the min/max of
    all its points.

    Args:
        shape_type: LabelMe shape type, e.g. "rectangle".
        points: List of [x, y] pairs.
        point_half_size_px: Half size of the square made of a point.

    Returns:
        The box as (x0, y0, x1, y1) floats, or None when the shape is
        invalid, degenerate or carries non finite coordinates.
    """

    name = str(shape_type or "polygon").strip().lower()
    half_size = _as_float(point_half_size_px)
    if half_size is None:
        half_size = 0.0
    if name in _CIRCLE_TYPES:
        return _validated(_circle_bbox(points))
    if name in _POINT_TYPES:
        return _validated(_point_bbox(points, half_size))
    return _validated(_points_bbox(points))


def expand_bbox(
    bbox,
    image_width,
    image_height,
    pad_ratio: float,
    min_size_px: float,
) -> Optional[Tuple[int, int, int, int]]:
    """Expand a box and clamp it to the image, in integer pixels.

    Every side grows by ``pad_ratio`` times the box width (or height);
    a box smaller than ``min_size_px`` is grown around its centre until
    it reaches that side.  The result is clamped to the image rectangle,
    the left/top edge is rounded down and the right/bottom edge up.

    Args:
        bbox: Sequence of four numbers (x0, y0, x1, y1) in pixels.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        pad_ratio: Per side padding as a ratio of the box size.
        min_size_px: Smallest accepted side length in pixels.

    Returns:
        The integer box (x0, y0, x1, y1), or None when the input is
        invalid or the clamped box has no pixel.
    """

    try:
        x0 = float(bbox[0])
        y0 = float(bbox[1])
        x1 = float(bbox[2])
        y1 = float(bbox[3])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    try:
        width = int(image_width)
        height = int(image_height)
    except (TypeError, ValueError):
        return None
    if width < 1 or height < 1:
        return None

    ratio = _as_float(pad_ratio)
    if ratio is None or ratio < 0.0:
        ratio = 0.0
    min_side = _as_float(min_size_px)
    if min_side is None or min_side < 0.0:
        min_side = 0.0

    box_width = x1 - x0
    box_height = y1 - y0
    x0 -= box_width * ratio
    x1 += box_width * ratio
    y0 -= box_height * ratio
    y1 += box_height * ratio

    current_width = x1 - x0
    if current_width < min_side:
        grow = (min_side - current_width) / 2.0
        x0 -= grow
        x1 += grow
    current_height = y1 - y0
    if current_height < min_side:
        grow = (min_side - current_height) / 2.0
        y0 -= grow
        y1 += grow

    limit_w = float(width)
    limit_h = float(height)
    x0 = min(max(x0, 0.0), limit_w)
    y0 = min(max(y0, 0.0), limit_h)
    x1 = min(max(x1, 0.0), limit_w)
    y1 = min(max(y1, 0.0), limit_h)

    left = max(0, int(math.floor(x0)))
    top = max(0, int(math.floor(y0)))
    right = min(width, int(math.ceil(x1)))
    bottom = min(height, int(math.ceil(y1)))
    if right - left < 1 or bottom - top < 1:
        return None
    return (left, top, right, bottom)


def merge_bboxes(bboxes) -> Optional[BBox]:
    """Return the smallest box that contains every valid input box.

    Args:
        bboxes: Iterable of boxes (x0, y0, x1, y1).

    Returns:
        The merged box as floats, or None when no box is valid.
    """

    if not bboxes:
        return None
    boxes = []
    for bbox in bboxes:
        if not bbox:
            continue
        try:
            values = tuple(float(bbox[index]) for index in range(4))
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if not all(math.isfinite(value) for value in values):
            continue
        boxes.append(values)
    if not boxes:
        return None
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )
