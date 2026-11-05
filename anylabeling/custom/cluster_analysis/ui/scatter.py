"""Self painted PCA 2D scatter plot of the cluster analysis result.

The widget paints its own axes frame and points; the legend belongs to
the result page.  Up to MAX_POINTS_DRAWN points are painted, but every
coordinate is kept for the hit test, so a 50k sample scope still reacts
to the mouse.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

__all__ = [
    "HIT_RADIUS",
    "MARGIN",
    "MAX_POINTS_DRAWN",
    "POINT_RADIUS",
    "ScatterWidget",
]

MAX_POINTS_DRAWN = 20000
MARGIN = 30
POINT_RADIUS = 3
HIT_RADIUS = 8
EMPTY_TEXT = "暂无可视化的散点数据（样本过少或未做 PCA 降维）"
DEFAULT_POINT_COLOR = "#4a7bd0"
BACKGROUND_COLOR = "#ffffff"
AXIS_COLOR = "#b3b9c2"
TEXT_COLOR = "#60656d"
SELECTED_COLOR = "#d64541"


def _as_color(value: Any) -> QtGui.QColor:
    """Return one QColor from a QColor, a tuple or a color name."""

    if isinstance(value, QtGui.QColor):
        return QtGui.QColor(value)
    if isinstance(value, (tuple, list)) and len(value) >= 3:
        try:
            return QtGui.QColor(
                int(value[0]), int(value[1]), int(value[2])
            )
        except (TypeError, ValueError):
            return QtGui.QColor(DEFAULT_POINT_COLOR)
    color = QtGui.QColor(str(value or ""))
    if not color.isValid():
        return QtGui.QColor(DEFAULT_POINT_COLOR)
    return color


def _id_color(value: int) -> QtGui.QColor:
    """Return a stable color for one numeric cluster or class id."""

    hue = (int(value) * 47) % 360
    return QtGui.QColor.fromHsv(hue, 170, 210)


class ScatterWidget(QtWidgets.QWidget):
    """Paint a 2D point cloud and report the clicked point index."""

    point_clicked = QtCore.pyqtSignal(int)

    def __init__(
        self, parent: Optional[QtWidgets.QWidget] = None
    ) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)
        self._points = np.zeros((0, 2), np.float64)
        self._colors: List[QtGui.QColor] = []
        self._color_ids: Optional[np.ndarray] = None
        self._tooltips: List[str] = []
        self._display = np.zeros((0, 2), np.float64)
        self._geometry: Tuple[int, int] = (0, 0)
        self._draw_indices = np.zeros((0,), np.int64)
        self._selected = -1
        self._mode = "cluster"
        self._palette: Dict[Any, Any] = {}

    def set_data(
        self,
        points: Any,
        colors: Any = None,
        tooltips: Optional[Sequence[str]] = None,
    ) -> None:
        """Replace the point cloud.

        Args:
            points: (N, 2) array of PCA coordinates (None/empty clears).
            colors: One color per point, or one integer id per point
                resolved through the palette of set_color_mode.
            tooltips: One tooltip text per point; missing entries are
                filled with an empty string.
        """

        matrix = self._as_matrix(points)
        self._points = matrix
        count = int(matrix.shape[0])
        self._tooltips = [
            str(item) for item in (tooltips or [])
        ][:count]
        if len(self._tooltips) < count:
            self._tooltips.extend([""] * (count - len(self._tooltips)))
        self._colors = []
        self._color_ids = None
        self._resolve_colors(colors, count)
        self._selected = -1
        self._geometry = (-1, -1)
        self._update_projection(force=True)
        self.update()

    def set_color_mode(
        self, mode: str, palette: Optional[Dict[Any, Any]] = None
    ) -> None:
        """Remember the color mode and recolor numeric point ids.

        Args:
            mode: A free form label of the current color mode.
            palette: Mapping of a numeric point id to a color.
        """

        self._mode = str(mode or "")
        self._palette = dict(palette or {})
        if self._color_ids is not None:
            self._colors = [
                self._color_for_id(int(self._color_ids[index]))
                for index in range(int(self._color_ids.shape[0]))
            ]
            self.update()

    def point_count(self) -> int:
        """Return the amount of points of the current cloud."""

        return int(self._points.shape[0])

    def drawn_count(self) -> int:
        """Return the amount of points the paint event draws."""

        return int(self._draw_indices.shape[0])

    def tooltip(self, index: int) -> str:
        """Return the tooltip text of one point, or an empty string."""

        if 0 <= int(index) < len(self._tooltips):
            return self._tooltips[int(index)]
        return ""

    def point_position(self, index: int) -> QtCore.QPoint:
        """Return the widget position of one point, or (-1, -1)."""

        self._update_projection()
        position = int(index)
        if position < 0 or position >= int(self._display.shape[0]):
            return QtCore.QPoint(-1, -1)
        x_value, y_value = self._display[position]
        return QtCore.QPoint(
            int(round(float(x_value))), int(round(float(y_value)))
        )

    def nearest_index(self, position: QtCore.QPoint) -> int:
        """Return the point index within HIT_RADIUS of a widget position.

        Args:
            position: A position in widget coordinates.

        Returns:
            The nearest point index, or -1 when no point is close enough.
        """

        if self._points.shape[0] == 0:
            return -1
        self._update_projection()
        if self._display.shape[0] == 0:
            return -1
        deltas = self._display - np.array(
            [float(position.x()), float(position.y())], np.float64
        )
        distances = (deltas * deltas).sum(axis=1)
        index = int(np.argmin(distances))
        if float(distances[index]) > HIT_RADIUS * HIT_RADIUS:
            return -1
        return index

    def _as_matrix(self, points: Any) -> np.ndarray:
        """Coerce any point input into a finite (N, 2) float matrix."""

        if points is None:
            return np.zeros((0, 2), np.float64)
        matrix = np.asarray(points, dtype=np.float64)
        if matrix.size == 0:
            return np.zeros((0, 2), np.float64)
        matrix = matrix.reshape(-1, 2)
        finite = np.isfinite(matrix).all(axis=1)
        return matrix[finite]

    def _resolve_colors(self, colors: Any, count: int) -> None:
        """Build one QColor per point from ids, names or tuples."""

        if count <= 0:
            return
        values: List[Any] = []
        if colors is not None:
            try:
                array: Any = np.asarray(colors)
            except (TypeError, ValueError):
                array = None
            if (
                array is not None
                and array.dtype.kind in "iub"
                and array.size
            ):
                ids = array.reshape(-1)
                self._color_ids = ids[:count]
                self._colors = [
                    self._color_for_id(int(ids[index]))
                    for index in range(count)
                ]
                return
            values = list(colors)
        self._colors = [
            _as_color(
                values[index] if index < len(values) else None
            )
            for index in range(count)
        ]

    def _color_for_id(self, value: int) -> QtGui.QColor:
        """Resolve one numeric id through the palette or a stable hue."""

        for key in (value, str(value)):
            if key in self._palette:
                return _as_color(self._palette[key])
        return _id_color(value)

    def _content_rect(self) -> QtCore.QRectF:
        """Return the inner plotting rectangle of the current size."""

        width = max(int(self.width()), 1)
        height = max(int(self.height()), 1)
        inner_width = max(1, width - 2 * MARGIN)
        inner_height = max(1, height - 2 * MARGIN)
        return QtCore.QRectF(
            float(MARGIN),
            float(MARGIN),
            float(inner_width),
            float(inner_height),
        )

    def _bounds(
        self,
    ) -> Tuple[float, float, float, float]:
        """Return (min_x, max_x, min_y, max_y) with a safe span."""

        if self._points.shape[0] == 0:
            return (0.0, 1.0, 0.0, 1.0)
        minimum = self._points.min(axis=0)
        maximum = self._points.max(axis=0)
        min_x, min_y = float(minimum[0]), float(minimum[1])
        max_x, max_y = float(maximum[0]), float(maximum[1])
        if not np.isfinite([min_x, max_x, min_y, max_y]).all():
            return (0.0, 1.0, 0.0, 1.0)
        if max_x - min_x < 1e-9:
            min_x -= 0.5
            max_x += 0.5
        if max_y - min_y < 1e-9:
            min_y -= 0.5
            max_y += 0.5
        return (min_x, max_x, min_y, max_y)

    def _update_projection(self, force: bool = False) -> None:
        """Project the point cloud into widget coordinates, cached."""

        geometry = (int(self.width()), int(self.height()))
        if (
            not force
            and geometry == self._geometry
            and self._display.shape[0] == self._points.shape[0]
        ):
            return
        self._geometry = geometry
        count = int(self._points.shape[0])
        if count == 0:
            self._display = np.zeros((0, 2), np.float64)
            self._draw_indices = np.zeros((0,), np.int64)
            return
        min_x, max_x, min_y, max_y = self._bounds()
        rect = self._content_rect()
        span_x = max_x - min_x
        span_y = max_y - min_y
        xs = rect.left() + (
            (self._points[:, 0] - min_x) / span_x
        ) * rect.width()
        ys = rect.bottom() - (
            (self._points[:, 1] - min_y) / span_y
        ) * rect.height()
        self._display = np.column_stack([xs, ys])
        stride = max(
            1, int(np.ceil(count / float(MAX_POINTS_DRAWN)))
        )
        self._draw_indices = np.arange(0, count, stride)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Paint the axes frame, the points and the empty hint."""

        self._update_projection()
        painter = QtGui.QPainter(self)
        try:
            painter.setRenderHint(
                QtGui.QPainter.RenderHint.Antialiasing, True
            )
            painter.fillRect(
                self.rect(), QtGui.QColor(BACKGROUND_COLOR)
            )
            rect = self._content_rect()
            painter.setPen(QtGui.QPen(QtGui.QColor(AXIS_COLOR), 1))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
            if self._points.shape[0] == 0:
                painter.setPen(QtGui.QColor(TEXT_COLOR))
                painter.drawText(
                    self.rect(),
                    QtCore.Qt.AlignmentFlag.AlignCenter,
                    EMPTY_TEXT,
                )
                return
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            for index in self._draw_indices:
                point = int(index)
                color = (
                    self._colors[point]
                    if point < len(self._colors)
                    else QtGui.QColor(DEFAULT_POINT_COLOR)
                )
                painter.setBrush(color)
                center = QtCore.QPointF(
                    float(self._display[point, 0]),
                    float(self._display[point, 1]),
                )
                painter.drawEllipse(center, POINT_RADIUS, POINT_RADIUS)
            if 0 <= self._selected < int(self._display.shape[0]):
                self._paint_selected(painter)
        finally:
            painter.end()

    def _paint_selected(self, painter: QtGui.QPainter) -> None:
        """Draw the ring of the selected point."""

        center = QtCore.QPointF(
            float(self._display[self._selected, 0]),
            float(self._display[self._selected, 1]),
        )
        pen = QtGui.QPen(QtGui.QColor(SELECTED_COLOR), 2)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        radius = float(POINT_RADIUS + 3)
        painter.drawEllipse(center, radius, radius)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Show the tooltip of the nearest point under the mouse."""

        try:
            index = self.nearest_index(event.position().toPoint())
        except RuntimeError:
            index = -1
        if index >= 0:
            text = self.tooltip(index) or "样本 {}".format(index)
            QtWidgets.QToolTip.showText(
                event.globalPosition().toPoint(), text, self
            )
        else:
            QtWidgets.QToolTip.hideText()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Select and report the point under a left click."""

        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        try:
            index = self.nearest_index(event.position().toPoint())
        except RuntimeError:
            index = -1
        if index < 0:
            super().mousePressEvent(event)
            return
        self._selected = index
        self.update()
        self.point_clicked.emit(index)
        event.accept()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Recompute the projection after a size change."""

        super().resizeEvent(event)
        self._update_projection(force=True)
