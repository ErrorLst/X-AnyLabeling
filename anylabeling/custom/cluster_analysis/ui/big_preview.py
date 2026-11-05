"""Large asynchronous image preview with annotation box overlays.

The widget asks the shared ThumbnailLoader for the whole picture (the
loader is called with crop=None).  A target sample is drawn with a green
box; the other annotated targets of the same picture are drawn in blue.
When a target is available the view zooms automatically so the target
covers about one third of the picture area and stays centred; the wheel
zooms in uniform steps (clamped at 1x and MAX_ZOOM), dragging pans a
zoomed picture and a double click or a right click restores the centred
1x view.  Only the newest request token is accepted, therefore a stale
answer can never replace a newer sample.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

from PyQt6 import QtCore, QtGui, QtWidgets

from .thumbnails import READ_FAILED_TEXT, ThumbnailLoader

__all__ = [
    "BACKGROUND_COLOR",
    "BBOX_COLOR",
    "BBOX_WIDTH",
    "BIG_CACHE_LIMIT",
    "BIG_THUMB_SIZE",
    "BORDER_COLOR",
    "BigPreviewWidget",
    "FOCUS_TARGET_RATIO",
    "MARK_BADGE_COLOR",
    "MARK_BADGE_PADDING",
    "MARK_BADGE_TEXT",
    "MARK_BADGE_TEXT_COLOR",
    "MAX_OTHER_BOXES",
    "MAX_ZOOM",
    "MINIMUM_SIZE",
    "OTHER_BOX_COLOR",
    "OTHER_BOX_WIDTH",
    "PLACEHOLDER_TEXT",
    "PREVIEW_MARGIN",
    "READ_FAILED_TEXT",
    "TEXT_COLOR",
    "ZOOM_HINT",
    "ZOOM_STEP",
]

BIG_THUMB_SIZE = (1024, 1024)
BIG_CACHE_LIMIT = 24
PLACEHOLDER_TEXT = "选中缩略图后在此查看大图（双击复位到 1×）"
BACKGROUND_COLOR = "#f5f6f8"
BORDER_COLOR = "#d5d8dd"
BBOX_COLOR = (0, 200, 80)
BBOX_WIDTH = 3
OTHER_BOX_COLOR = (60, 140, 255)
OTHER_BOX_WIDTH = 2
PREVIEW_MARGIN = 8
TEXT_COLOR = "#9aa0a6"
MINIMUM_SIZE = (200, 160)
#: Wheel zoom limits and step of the large preview.
MAX_ZOOM = 6.0
ZOOM_STEP = 1.25
ZOOM_HINT = "滚轮缩放 / 拖动平移 / 双击或右键复位到 1×"
#: Share of the preview area a focused target should cover per axis.
FOCUS_TARGET_RATIO = 1.0 / 3.0
#: Empty margin a zoomed picture may leave on one side of the view,
#: which lets a target near a picture border stay centred.
FOCUS_EDGE_SLACK = 0.35
#: Upper bound of the blue boxes drawn per picture.
MAX_OTHER_BOXES = 200
#: Red badge of a picture marked as deleted on export.
MARK_BADGE_COLOR = (176, 24, 32)
MARK_BADGE_TEXT = "已标记删除 · 导出到 deleted/"
MARK_BADGE_TEXT_COLOR = "#ffffff"
MARK_BADGE_PADDING = 6

BBox = Tuple[float, float, float, float]


def _bbox_values(bbox: Any) -> Optional[BBox]:
    """Return four finite floats from a pixel box, or None.

    A box without a positive area, with non numeric members or with a
    non finite member is reported as unusable (None).
    """

    if bbox is None:
        return None
    try:
        values = tuple(float(item) for item in bbox)
    except (TypeError, ValueError):
        return None
    if len(values) != 4:
        return None
    if not all(math.isfinite(item) for item in values):
        return None
    x0, y0, x1, y1 = values
    if x1 - x0 <= 0.0 or y1 - y0 <= 0.0:
        return None
    return (x0, y0, x1, y1)


def _bbox_list(values: Any) -> List[BBox]:
    """Return the usable boxes of one optional sequence, capped."""

    boxes: List[BBox] = []
    if not values:
        return boxes
    for value in values:
        bbox = _bbox_values(value)
        if bbox is None:
            continue
        boxes.append(bbox)
        if len(boxes) >= MAX_OTHER_BOXES:
            break
    return boxes


def _source_size(width: Any, height: Any) -> Tuple[int, int]:
    """Return one valid source size, or (0, 0) when it is unusable."""

    try:
        source_width = int(width)
        source_height = int(height)
    except (TypeError, ValueError):
        return (0, 0)
    if source_width <= 0 or source_height <= 0:
        return (0, 0)
    return (source_width, source_height)


class BigPreviewWidget(QtWidgets.QWidget):
    """Show one whole image with its annotation boxes.

    The target box is green and the other annotated targets are blue.
    A target sample is focused automatically: the view is zoomed (within
    MAX_ZOOM) so the target covers about one third of the preview area
    and is centred.  The wheel zooms, dragging pans a zoomed picture and
    a double click or a right click restores the centred 1x view.
    """

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        loader: Optional[ThumbnailLoader] = None,
        thumb_size: Tuple[int, int] = BIG_THUMB_SIZE,
    ) -> None:
        """Build the preview widget.

        Args:
            parent: Optional parent widget.
            loader: Optional shared thumbnail loader; when this is None
                the widget creates (and then owns) its own loader.
            thumb_size: Maximum decoded size of the whole picture; only
                used when the widget creates its own loader.
        """

        super().__init__(parent)
        self._own_loader = loader is None
        if loader is None:
            loader = ThumbnailLoader(
                self,
                cache_limit=BIG_CACHE_LIMIT,
                thumb_size=thumb_size,
            )
        self._loader = loader
        self._loader.image_ready.connect(self._on_image_ready)
        self._token = 0
        self._sample_id: Optional[str] = None
        self._path = ""
        self._bbox: Optional[BBox] = None
        self._other_boxes: List[BBox] = []
        self._source_size = (0, 0)
        self._pixmap: Optional[QtGui.QPixmap] = None
        self._failed = False
        self._marked = False
        self._zoom = 1.0
        self._pan = QtCore.QPointF(0.0, 0.0)
        self._base_zoom = 1.0
        self._base_pan = QtCore.QPointF(0.0, 0.0)
        self._view_mode = "focus"
        self._focus_on_load = True
        self._drag_origin: Optional[QtCore.QPointF] = None
        self._drag_pan = QtCore.QPointF(0.0, 0.0)
        self.setMinimumSize(*MINIMUM_SIZE)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
        self.setToolTip(PLACEHOLDER_TEXT)
        self.update()

    def set_sample(
        self,
        sample_id: str,
        path: str,
        bbox: Any = None,
        width: Any = 0,
        height: Any = 0,
        other_boxes: Any = None,
    ) -> int:
        """Start loading the whole picture of one sample.

        The previous picture is dropped immediately; a late answer of an
        older request is ignored by the token check.  As soon as the
        picture arrives the target box is focused automatically.

        Args:
            sample_id: Identifier of the sample (empty clears it).
            path: Absolute path of the source image.
            bbox: Optional source pixel box (x0, y0, x1, y1) of the
                annotated target; it is drawn green and focused.
            width: Source image width used to map the boxes; values <= 0
                disable the box overlays.
            height: Source image height used to map the boxes.
            other_boxes: Optional sequence of source pixel boxes of the
                other annotated targets; they are drawn blue.

        Returns:
            The loader token of this request.
        """

        self._sample_id = str(sample_id) if sample_id else None
        self._path = str(path or "")
        self._bbox = _bbox_values(bbox)
        self._other_boxes = _bbox_list(other_boxes)
        self._source_size = _source_size(width, height)
        self._pixmap = None
        self._failed = False
        self._reset_view_state()
        self._refresh_tooltip()
        self.update()
        token = self._loader.request(self._path, None)
        self._token = int(token)
        if not self._path:
            self._failed = True
            self._refresh_tooltip()
            self.update()
            return token
        cached = self._loader.cached_image(self._path, None)
        if cached is not None and not cached.isNull():
            # a cache hit was emitted synchronously before the token was
            # stored, so the answer of the new token is applied here
            self._on_image_ready(self._token, self._path, cached)
        return token

    def clear(self) -> None:
        """Drop the picture and go back to the placeholder text."""

        self._token = 0
        self._sample_id = None
        self._path = ""
        self._bbox = None
        self._other_boxes = []
        self._source_size = (0, 0)
        self._pixmap = None
        self._failed = False
        self._marked = False
        self._reset_view_state()
        self.setToolTip(PLACEHOLDER_TEXT)
        self.update()

    def current_sample_id(self) -> Optional[str]:
        """Return the sample id currently shown, or None."""

        return self._sample_id

    def has_image(self) -> bool:
        """Return True when a valid picture has been loaded."""

        return self._pixmap is not None and not self._pixmap.isNull()

    def failed(self) -> bool:
        """Return True when the last load failed or was empty."""

        return bool(self._failed)

    def marked(self) -> bool:
        """Return True when the sample is marked as deleted."""

        return bool(self._marked)

    def set_marked(self, marked: bool) -> None:
        """Show or hide the deletion badge of the current sample."""

        self._marked = bool(marked)
        self.update()

    def zoom(self) -> float:
        """Return the current zoom factor (1.0 fits the picture)."""

        return float(self._zoom)

    def focus_zoom(self) -> float:
        """Return the zoom of the automatic target focus view."""

        return float(self._base_zoom)

    def other_boxes(self) -> List[BBox]:
        """Return the other annotated boxes drawn in blue."""

        return list(self._other_boxes)

    def focus_on_load(self) -> bool:
        """Return True when a new sample is focused automatically."""

        return bool(self._focus_on_load)

    def set_focus_on_load(self, enabled: bool) -> None:
        """Enable or disable the automatic target focus on load."""

        self._focus_on_load = bool(enabled)
        if not self.has_image():
            return
        if self._focus_on_load:
            self.refocus()
        elif self._view_mode == "focus":
            self.reset_zoom()

    def refocus(self) -> None:
        """Apply the automatic focus view to the current sample."""

        self._view_mode = "focus"
        self._apply_focus()
        self._update_cursor()
        self.update()

    def reset_zoom(self) -> None:
        """Restore the centred 1x view (the whole picture fits)."""

        self._view_mode = "manual"
        self._zoom = 1.0
        self._pan = QtCore.QPointF(0.0, 0.0)
        self._update_cursor()
        self.update()

    def image_rect(self) -> QtCore.QRectF:
        """Return the display rectangle of the picture, or an empty one."""

        return self._rect_at(self._zoom, self._pan)

    def bbox_rect(self) -> Optional[QtCore.QRectF]:
        """Return the target box mapped to the widget, or None."""

        return self._clipped_box(self._bbox)

    def other_box_rects(self) -> List[QtCore.QRectF]:
        """Return the mapped other target boxes, clipped to the picture."""

        rects: List[QtCore.QRectF] = []
        for bbox in self._other_boxes:
            rect = self._clipped_box(bbox)
            if rect is not None and not rect.isEmpty():
                rects.append(rect)
        return rects

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Paint the background, the picture and its annotation boxes."""

        painter = QtGui.QPainter(self)
        try:
            painter.fillRect(
                self.rect(), QtGui.QColor(BACKGROUND_COLOR)
            )
            picture_rect = self.image_rect()
            if (
                self._pixmap is not None
                and not picture_rect.isEmpty()
            ):
                painter.setRenderHint(
                    QtGui.QPainter.RenderHint.SmoothPixmapTransform,
                    True,
                )
                painter.drawPixmap(
                    picture_rect,
                    self._pixmap,
                    QtCore.QRectF(self._pixmap.rect()),
                )
                painter.setPen(
                    QtGui.QPen(QtGui.QColor(BORDER_COLOR), 1)
                )
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.drawRect(picture_rect)
                other_pen = QtGui.QPen(
                    QtGui.QColor(*OTHER_BOX_COLOR), OTHER_BOX_WIDTH
                )
                painter.setPen(other_pen)
                for rect in self.other_box_rects():
                    painter.drawRect(rect)
                target = self.bbox_rect()
                if target is not None:
                    painter.setPen(
                        QtGui.QPen(
                            QtGui.QColor(*BBOX_COLOR), BBOX_WIDTH
                        )
                    )
                    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                    painter.drawRect(target)
                if self._marked:
                    self._draw_mark_badge(painter)
                if self._zoom > 1.0:
                    painter.setPen(QtGui.QColor(TEXT_COLOR))
                    painter.drawText(
                        self.rect().adjusted(0, 6, -10, 0),
                        QtCore.Qt.AlignmentFlag.AlignRight
                        | QtCore.Qt.AlignmentFlag.AlignTop,
                        "×{:.2f}".format(self._zoom),
                    )
                return
            painter.setPen(QtGui.QColor(TEXT_COLOR))
            message = (
                READ_FAILED_TEXT if self._failed else PLACEHOLDER_TEXT
            )
            text_rect = self.rect().adjusted(
                PREVIEW_MARGIN,
                PREVIEW_MARGIN,
                -PREVIEW_MARGIN,
                -PREVIEW_MARGIN,
            )
            painter.drawText(
                text_rect,
                QtCore.Qt.AlignmentFlag.AlignCenter
                | QtCore.Qt.TextFlag.TextWordWrap,
                message,
            )
        finally:
            painter.end()

    def mouseDoubleClickEvent(
        self, event: QtGui.QMouseEvent
    ) -> None:
        """Double click restores the centred 1x view."""

        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.reset_zoom()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Zoom the picture around the mouse cursor."""

        if not self.has_image():
            super().wheelEvent(event)
            return
        delta = int(event.angleDelta().y())
        if delta == 0:
            delta = int(event.pixelDelta().y())
        if delta == 0:
            super().wheelEvent(event)
            return
        old_rect = self.image_rect()
        if old_rect.isEmpty():
            super().wheelEvent(event)
            return
        position = QtCore.QPointF(event.position())
        relative_x = (
            position.x() - old_rect.left()
        ) / old_rect.width()
        relative_y = (
            position.y() - old_rect.top()
        ) / old_rect.height()
        factor = ZOOM_STEP ** (float(delta) / 120.0)
        new_zoom = min(max(self._zoom * factor, 1.0), MAX_ZOOM)
        if abs(new_zoom - self._zoom) < 1e-9:
            event.accept()
            return
        self._view_mode = "manual"
        self._zoom = new_zoom
        self._pan = QtCore.QPointF(0.0, 0.0)
        if new_zoom > 1.0:
            base = self.image_rect()
            target_left = position.x() - relative_x * base.width()
            target_top = position.y() - relative_y * base.height()
            self._pan = QtCore.QPointF(
                target_left - base.left(),
                target_top - base.top(),
            )
        self._update_cursor()
        self.update()
        event.accept()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Start a pan drag or restore the 1x view on the right button."""

        if event.button() == QtCore.Qt.MouseButton.RightButton:
            self.reset_zoom()
            event.accept()
            return
        if (
            event.button() == QtCore.Qt.MouseButton.LeftButton
            and self._zoom > 1.0
            and self.has_image()
        ):
            self._view_mode = "manual"
            self._drag_origin = QtCore.QPointF(event.position())
            self._drag_pan = QtCore.QPointF(self._pan)
            self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Pan the zoomed picture while dragging."""

        if self._drag_origin is not None:
            delta = event.position() - self._drag_origin
            self._pan = self._drag_pan + delta
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """Finish a pan drag."""

        if (
            self._drag_origin is not None
            and event.button() == QtCore.Qt.MouseButton.LeftButton
        ):
            self._drag_origin = None
            self._update_cursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Escape restores the centred 1x view."""

        if event.key() == QtCore.Qt.Key.Key_Escape:
            self.reset_zoom()
            event.accept()
            return
        super().keyPressEvent(event)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Keep the automatic focus while the view is still focused."""

        super().resizeEvent(event)
        if self._view_mode == "focus":
            self._apply_focus()
        self.update()

    def release_loader(self) -> None:
        """Shut down the loader when this widget created it."""

        if not self._own_loader or self._loader is None:
            return
        try:
            self._loader.shutdown()
        except RuntimeError:
            return

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Release an internally owned loader when the widget closes."""

        self.release_loader()
        super().closeEvent(event)

    # ------------------------------------------------------ internals
    def _reset_view_state(self) -> None:
        """Forget any zoom, pan and focus baseline."""

        self._base_zoom = 1.0
        self._base_pan = QtCore.QPointF(0.0, 0.0)
        self._view_mode = "focus"
        self._zoom = 1.0
        self._pan = QtCore.QPointF(0.0, 0.0)
        self._drag_origin = None
        self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)

    def _available_rect(self) -> QtCore.QRectF:
        """Return the inner area the picture may use."""

        rect = QtCore.QRectF(self.rect()).adjusted(
            PREVIEW_MARGIN,
            PREVIEW_MARGIN,
            -PREVIEW_MARGIN,
            -PREVIEW_MARGIN,
        )
        if rect.width() <= 0.0 or rect.height() <= 0.0:
            return QtCore.QRectF()
        return rect

    def _draw_mark_badge(self, painter: QtGui.QPainter) -> None:
        """Draw the deletion badge in the top left of the preview area.

        Args:
            painter: Active painter of the widget.
        """

        available = self._available_rect()
        if available.isEmpty():
            return
        previous_font = painter.font()
        font = QtGui.QFont(previous_font)
        font.setBold(True)
        metrics = QtGui.QFontMetrics(font)
        padding = float(MARK_BADGE_PADDING)
        width = float(metrics.horizontalAdvance(MARK_BADGE_TEXT))
        width += 2.0 * padding
        height = float(metrics.height()) + 2.0 * padding
        badge = QtCore.QRectF(
            available.left(),
            available.top(),
            min(width, available.width()),
            min(height, available.height()),
        )
        painter.setRenderHint(
            QtGui.QPainter.RenderHint.Antialiasing, True
        )
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(*MARK_BADGE_COLOR))
        painter.drawRoundedRect(badge, 3.0, 3.0)
        painter.setFont(font)
        painter.setPen(QtGui.QColor(MARK_BADGE_TEXT_COLOR))
        painter.drawText(
            badge.adjusted(padding, 0.0, -padding, 0.0),
            QtCore.Qt.AlignmentFlag.AlignLeft
            | QtCore.Qt.AlignmentFlag.AlignVCenter,
            MARK_BADGE_TEXT,
        )
        painter.setFont(previous_font)

    def _fit_scale(self) -> float:
        """Return the display pixels per source pixel of the fit view."""

        if self._pixmap is None or self._pixmap.isNull():
            return 0.0
        available = self._available_rect()
        if available.isEmpty():
            return 0.0
        picture_width = float(self._pixmap.width())
        picture_height = float(self._pixmap.height())
        if picture_width <= 0.0 or picture_height <= 0.0:
            return 0.0
        return min(
            available.width() / picture_width,
            available.height() / picture_height,
        )

    def _rect_at(
        self, zoom: float, pan: QtCore.QPointF
    ) -> QtCore.QRectF:
        """Return the picture rectangle at one zoom and pan."""

        if self._pixmap is None or self._pixmap.isNull():
            return QtCore.QRectF()
        available = self._available_rect()
        if available.isEmpty():
            return QtCore.QRectF()
        picture_width = float(self._pixmap.width())
        picture_height = float(self._pixmap.height())
        if picture_width <= 0.0 or picture_height <= 0.0:
            return QtCore.QRectF()
        scale = (
            min(
                available.width() / picture_width,
                available.height() / picture_height,
            )
            * float(zoom)
        )
        draw_width = picture_width * scale
        draw_height = picture_height * scale
        if zoom <= 1.0:
            left = available.left() + (
                available.width() - draw_width
            ) / 2.0
            top = available.top() + (
                available.height() - draw_height
            ) / 2.0
        else:
            slack_x = available.width() * FOCUS_EDGE_SLACK
            slack_y = available.height() * FOCUS_EDGE_SLACK
            left = min(
                max(
                    available.center().x()
                    - draw_width / 2.0
                    + pan.x(),
                    available.right() - draw_width - slack_x,
                ),
                available.left() + slack_x,
            )
            top = min(
                max(
                    available.center().y()
                    - draw_height / 2.0
                    + pan.y(),
                    available.bottom() - draw_height - slack_y,
                ),
                available.top() + slack_y,
            )
        return QtCore.QRectF(left, top, draw_width, draw_height)

    def _clipped_box(self, bbox: Any) -> Optional[QtCore.QRectF]:
        """Return one source box mapped and clipped to the picture."""

        values = _bbox_values(bbox)
        if values is None:
            return None
        source_width, source_height = self._source_size
        if source_width <= 0 or source_height <= 0:
            return None
        picture_rect = self.image_rect()
        if picture_rect.isEmpty():
            return None
        x0, y0, x1, y1 = values
        scale_x = picture_rect.width() / float(source_width)
        scale_y = picture_rect.height() / float(source_height)
        mapped = QtCore.QRectF(
            picture_rect.left() + x0 * scale_x,
            picture_rect.top() + y0 * scale_y,
            (x1 - x0) * scale_x,
            (y1 - y0) * scale_y,
        )
        clipped = mapped.intersected(picture_rect)
        if clipped.isEmpty():
            return None
        return clipped

    def _apply_focus(self) -> None:
        """Centre the target and zoom it to about a third per axis."""

        self._view_mode = "focus"
        self._base_zoom = 1.0
        self._base_pan = QtCore.QPointF(0.0, 0.0)
        self._zoom = 1.0
        self._pan = QtCore.QPointF(0.0, 0.0)
        if not self.has_image() or self._bbox is None:
            return
        source_width, source_height = self._source_size
        if source_width <= 0 or source_height <= 0:
            return
        available = self._available_rect()
        fit_scale = self._fit_scale()
        if available.isEmpty() or fit_scale <= 0.0:
            return
        x0, y0, x1, y1 = self._bbox
        box_width = x1 - x0
        box_height = y1 - y0
        if box_width <= 0.0 or box_height <= 0.0:
            return
        needed = min(
            available.width() * FOCUS_TARGET_RATIO / box_width,
            available.height() * FOCUS_TARGET_RATIO / box_height,
        )
        zoom = needed / fit_scale
        if zoom <= 1.0:
            return
        zoom = min(zoom, MAX_ZOOM)
        centered = self._rect_at(zoom, QtCore.QPointF(0.0, 0.0))
        if centered.isEmpty():
            return
        scale_x = centered.width() / float(source_width)
        scale_y = centered.height() / float(source_height)
        box_center_x = centered.left() + (x0 + x1) / 2.0 * scale_x
        box_center_y = centered.top() + (y0 + y1) / 2.0 * scale_y
        pan = QtCore.QPointF(
            available.center().x() - box_center_x,
            available.center().y() - box_center_y,
        )
        self._base_zoom = zoom
        self._base_pan = pan
        self._zoom = zoom
        self._pan = pan

    def _on_image_ready(
        self, token: int, path: str, image: Any
    ) -> None:
        """Accept the answer of the newest request only."""

        if int(token) != int(self._token):
            return
        if isinstance(image, QtGui.QImage) and not image.isNull():
            pixmap = QtGui.QPixmap.fromImage(image)
            if not pixmap.isNull():
                self._pixmap = pixmap
                self._failed = False
                if self._focus_on_load:
                    self._apply_focus()
                else:
                    self._view_mode = "manual"
                    self._zoom = 1.0
                    self._pan = QtCore.QPointF(0.0, 0.0)
                self._refresh_tooltip()
                self.update()
                return
        self._pixmap = None
        self._failed = True
        self._refresh_tooltip()
        self.update()

    def _update_cursor(self) -> None:
        """Use the hand cursors only while the picture is zoomed."""

        if self._zoom > 1.0:
            self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)

    def _refresh_tooltip(self) -> None:
        """Show the source path, the failure hint or the placeholder."""

        if self._failed and self._path:
            self.setToolTip(
                "{}\n{}".format(self._path, READ_FAILED_TEXT)
            )
        elif self._path:
            self.setToolTip(self._path)
        else:
            self.setToolTip(PLACEHOLDER_TEXT)
