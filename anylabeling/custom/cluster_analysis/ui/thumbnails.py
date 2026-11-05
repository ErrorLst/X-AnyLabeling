"""Thumbnail loader and thumbnail grid of the cluster analysis result.

PIL decodes the pictures on a small thread pool.  A target thumbnail
crops a square context around the annotated box (so a thin defect still
fills the cell) and draws the annotated box back on the picture with a
small margin, while a background sample shows the whole image.  The grid
uses a self written flow layout of fixed size cells inside a scroll
area: the picture area and the caption line are two independent widgets,
so a refresh (switching cluster or duplicate group) can never overlap
them or drop one of them.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PyQt6 import QtCore, QtGui, QtWidgets

__all__ = [
    "BBOX_COLOR",
    "BBOX_MARGIN_PX",
    "BBOX_WIDTH",
    "CACHE_LIMIT",
    "CELL_HEIGHT",
    "CELL_WIDTH",
    "EMPTY_TEXT",
    "FlowLayout",
    "ICON_SIZE",
    "LOAD_MORE_TEXT",
    "MARK_CAPTION_COLOR",
    "MARK_OVERLAY_STYLE",
    "MARK_TEXT",
    "MARK_TOOLTIP",
    "MIN_CONTEXT_PX",
    "PAGE_SIZE",
    "PREVIEW_CONTEXT_SCALE",
    "READ_FAILED_TEXT",
    "THUMB_SIZE",
    "ThumbnailCell",
    "ThumbnailGrid",
    "ThumbnailItem",
    "ThumbnailLoader",
]

THUMB_SIZE = (160, 160)
CACHE_LIMIT = 200
PAGE_SIZE = 500
ICON_SIZE = (160, 160)
CELL_WIDTH = 170
CELL_HEIGHT = 190
#: Square context side of a target preview, relative to the longer
#: side of its annotated box; 2.0 leaves half of the picture to the
#: background, which keeps a thin defect from filling a tiny sliver.
PREVIEW_CONTEXT_SCALE = 2.0
#: Smallest context side in source pixels, so tiny targets still get
#: a usable amount of neighbourhood around them.
MIN_CONTEXT_PX = 48
#: Margin of the drawn target box, in thumbnail pixels.
BBOX_MARGIN_PX = 5
#: Pen width and colour of the drawn target box (RGB).
BBOX_WIDTH = 2
BBOX_COLOR = (0, 230, 60)
EMPTY_TEXT = "暂无缩略图"
READ_FAILED_TEXT = "（图片读取失败）"
LOAD_MORE_TEXT = "加载更多（已显示 {shown} / {total}）"
#: Overlay and caption of a sample marked as deleted on export.
MARK_TEXT = "已标记删除"
MARK_CAPTION_COLOR = "#b03030"
MARK_OVERLAY_STYLE = (
    "background-color: rgba(20, 20, 20, 165);"
    " border: 2px solid #c62828;"
    " color: #ffd6d6;"
    " font-size: 12px;"
    " font-weight: bold;"
)
#: Hover hint of a marked cell in place of the picture path.
MARK_TOOLTIP = (
    "已标记删除：导出数据时放入 deleted/ 目录（右键可取消）"
)

Crop = Tuple[float, float, float, float]
PIXEL_BOX = Tuple[int, int, int, int]

CELL_MARGIN = 4
CAPTION_HEIGHT = 20
PLACEHOLDER_COLOR = "#f2f3f5"
CAPTION_COLOR = "#4a4f57"
BORDER_COLOR = "#d5d8dd"
SELECTED_BORDER_COLOR = "#2f7bff"
READ_FAILED_COLOR = "#9aa0a6"


@dataclass(frozen=True)
class ThumbnailItem:
    """One thumbnail of the grid.

    Attributes:
        sample_id: Stable identifier of the sample.
        path: Absolute path of the source image.
        caption: One line caption shown below the picture.
        crop: Optional source pixel box (x0, y0, x1, y1) of the
            annotated target; None shows the whole image.
        marked: True when the sample is marked as deleted on export.
    """

    sample_id: str
    path: str = ""
    caption: str = ""
    crop: Optional[Crop] = None
    marked: bool = False


class FlowLayout(QtWidgets.QLayout):
    """Flow layout that wraps fixed size widgets into rows."""

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        margin: int = 0,
        spacing: int = 6,
    ) -> None:
        super().__init__(parent)
        self._items: List[QtWidgets.QLayoutItem] = []
        self.setContentsMargins(margin, margin, margin, margin)
        self.setSpacing(int(spacing))

    def addItem(self, item: QtWidgets.QLayoutItem) -> None:
        """Append one layout item (required by QLayout)."""

        self._items.append(item)

    def addWidget(self, widget: QtWidgets.QWidget) -> None:
        """Append one widget to the flow."""

        self.addChildWidget(widget)
        self.addItem(QtWidgets.QWidgetItem(widget))

    def count(self) -> int:
        """Return the amount of layout items."""

        return len(self._items)

    def itemAt(
        self, index: int
    ) -> Optional[QtWidgets.QLayoutItem]:
        """Return one layout item by index, or None."""

        if 0 <= int(index) < len(self._items):
            return self._items[int(index)]
        return None

    def takeAt(
        self, index: int
    ) -> Optional[QtWidgets.QLayoutItem]:
        """Remove and return one layout item by index."""

        if 0 <= int(index) < len(self._items):
            return self._items.pop(int(index))
        return None

    def expandingDirections(self) -> QtCore.Qt.Orientation:
        """Return no expanding direction (required by QLayout)."""

        return QtCore.Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        """Return True: the height of the flow depends on its width."""

        return True

    def heightForWidth(self, width: int) -> int:
        """Return the height needed by the flow at one width."""

        return self._do_layout(
            QtCore.QRect(0, 0, int(width), 0), True
        )

    def setGeometry(self, rect: QtCore.QRect) -> None:
        """Position every item of the flow inside one rectangle."""

        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self) -> QtCore.QSize:
        """Return the preferred size of the flow."""

        return self.minimumSize()

    def minimumSize(self) -> QtCore.QSize:
        """Return the size of one item plus the layout margins."""

        size = QtCore.QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QtCore.QSize(
            margins.left() + margins.right(),
            margins.top() + margins.bottom(),
        )
        return size

    def _do_layout(
        self, rect: QtCore.QRect, test_only: bool
    ) -> int:
        """Lay the items out in rows and return the used height."""

        margins = self.contentsMargins()
        effective = rect.adjusted(
            margins.left(),
            margins.top(),
            -margins.right(),
            -margins.bottom(),
        )
        x_pos = effective.x()
        y_pos = effective.y()
        line_height = 0
        spacing = int(self.spacing())
        if spacing < 0:
            spacing = 6
        space_x = max(0, spacing)
        space_y = space_x
        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            hint = item.sizeHint()
            next_x = x_pos + hint.width() + space_x
            if (
                next_x - space_x > effective.right() + 1
                and line_height > 0
            ):
                x_pos = effective.x()
                y_pos = y_pos + line_height + space_y
                next_x = x_pos + hint.width() + space_x
                line_height = 0
            if not test_only:
                item.setGeometry(
                    QtCore.QRect(
                        QtCore.QPoint(x_pos, y_pos), hint
                    )
                )
            x_pos = next_x
            line_height = max(line_height, hint.height())
        return y_pos + line_height - rect.y() + margins.bottom()


def _crop_values(crop: Any) -> Optional[Crop]:
    """Return four finite floats from a pixel box, or None."""

    if crop is None:
        return None
    try:
        values = tuple(float(item) for item in crop)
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


def _cache_key(path: str, crop: Any) -> str:
    """Return the cache identity of one path and one crop box."""

    values = _crop_values(crop)
    if values is None:
        return "{}|full".format(path)
    return "{}|{:.3f},{:.3f},{:.3f},{:.3f}".format(
        path, values[0], values[1], values[2], values[3]
    )


def _context_box(
    crop: Any, width: int, height: int
) -> Optional[PIXEL_BOX]:
    """Return the square context box around one target, or None.

    The context is a square of PREVIEW_CONTEXT_SCALE times the longer
    side of the annotated box, centred on the box and clamped to the
    image.  A box that does not intersect the picture returns None so
    the caller shows the whole image instead.

    Args:
        crop: Annotated source pixel box (x0, y0, x1, y1).
        width: Source image width in pixels.
        height: Source image height in pixels.

    Returns:
        The integer context box (x0, y0, x1, y1), or None when the
        box is invalid or outside the picture.
    """

    values = _crop_values(crop)
    if values is None:
        return None
    x0, y0, x1, y1 = values
    side = max(x1 - x0, y1 - y0) * PREVIEW_CONTEXT_SCALE
    side = max(side, MIN_CONTEXT_PX)
    center_x = (x0 + x1) / 2.0
    center_y = (y0 + y1) / 2.0
    left = int(math.floor(center_x - side / 2.0))
    top = int(math.floor(center_y - side / 2.0))
    right = int(math.ceil(center_x + side / 2.0))
    bottom = int(math.ceil(center_y + side / 2.0))
    left = max(0, left)
    top = max(0, top)
    right = min(int(width), right)
    bottom = min(int(height), bottom)
    if right - left < 1 or bottom - top < 1:
        return None
    return (left, top, right, bottom)


def _fit_picture(picture, size: Tuple[int, int]):
    """Scale one PIL picture to fit a box, up or down."""

    from PIL import Image

    width, height = picture.size
    if width < 1 or height < 1:
        return picture
    scale = min(
        float(size[0]) / float(width),
        float(size[1]) / float(height),
    )
    if scale <= 0.0:
        return picture
    target = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )
    if target == picture.size:
        return picture
    try:
        resample = Image.Resampling.LANCZOS
    except AttributeError:  # Pillow < 9.1
        resample = Image.LANCZOS
    return picture.resize(target, resample)


def _draw_bbox(picture, crop: Crop, box: PIXEL_BOX) -> None:
    """Draw the annotated box on the thumbnail, plus a margin."""

    from PIL import ImageDraw

    source_width = float(box[2] - box[0])
    source_height = float(box[3] - box[1])
    if source_width < 1.0 or source_height < 1.0:
        return
    width, height = picture.size
    scale_x = float(width) / source_width
    scale_y = float(height) / source_height
    left = (crop[0] - box[0]) * scale_x - BBOX_MARGIN_PX
    top = (crop[1] - box[1]) * scale_y - BBOX_MARGIN_PX
    right = (crop[2] - box[0]) * scale_x + BBOX_MARGIN_PX
    bottom = (crop[3] - box[1]) * scale_y + BBOX_MARGIN_PX
    if right < 0.0 or bottom < 0.0:
        return
    if left > float(width - 1) or top > float(height - 1):
        return
    left = max(0.0, left)
    top = max(0.0, top)
    right = min(float(width - 1), right)
    bottom = min(float(height - 1), bottom)
    if right - left < 1.0 or bottom - top < 1.0:
        return
    draw = ImageDraw.Draw(picture)
    draw.rectangle(
        [left, top, right, bottom],
        outline=BBOX_COLOR,
        width=BBOX_WIDTH,
    )


def _load_thumbnail(
    path: str, size: Tuple[int, int], crop: Any = None
) -> QtGui.QImage:
    """Decode one image and build its thumbnail.

    A target sample is cropped to a square context around its box,
    scaled to fill the thumbnail box and gets the annotated box drawn
    back with a BBOX_MARGIN_PX margin.  A background sample (no crop
    or a box outside the picture) is shrunk as a whole.

    Args:
        path: Absolute path of one image file.
        size: Maximum width and height of the thumbnail box.
        crop: Optional source pixel box of the target; an invalid or
            empty box falls back to the whole image.

    Returns:
        The decoded RGB thumbnail, detached from the read buffer.

    Raises:
        Exception: Whatever the file open or the PIL decode raises; the
            worker turns it into a failed result.
    """

    with open(path, "rb") as handle:
        payload = handle.read()
    import io

    from PIL import Image

    with Image.open(io.BytesIO(payload)) as picture:
        picture = picture.convert("RGB")
        values = _crop_values(crop)
        box = _context_box(crop, picture.width, picture.height)
        if box is not None and values is not None:
            picture = picture.crop(box)
            picture = _fit_picture(picture, size)
            _draw_bbox(picture, values, box)
        else:
            picture.thumbnail((int(size[0]), int(size[1])))
        width, height = picture.size
        buffer = picture.tobytes("raw", "RGB")
    image = QtGui.QImage(
        buffer,
        width,
        height,
        3 * width,
        QtGui.QImage.Format.Format_RGB888,
    )
    return image.copy()


class _ThumbnailSignals(QtCore.QObject):
    """Queued channel between one loader and its worker tasks."""

    finished = QtCore.pyqtSignal(int, str, object)


class _ThumbnailTask(QtCore.QRunnable):
    """Read, crop and shrink one image on a worker thread."""

    def __init__(
        self,
        token: int,
        path: str,
        crop: Any,
        signals: _ThumbnailSignals,
        size: Tuple[int, int],
    ) -> None:
        super().__init__()
        self.token = int(token)
        self.path = str(path)
        self._crop = crop
        self._signals = signals
        self._size = (int(size[0]), int(size[1]))
        self.setAutoDelete(True)

    def run(self) -> None:
        """Load the thumbnail; no exception may escape the pool."""

        image = None
        try:
            image = _load_thumbnail(
                self.path, self._size, self._crop
            )
        except Exception:  # noqa: BLE001 - a thumbnail is best effort
            image = None
        try:
            self._signals.finished.emit(
                self.token, self.path, image
            )
        except RuntimeError:
            # the loader went away while the worker was running
            return


class ThumbnailLoader(QtCore.QObject):
    """Load image thumbnails off the GUI thread with a small LRU cache.

    Tokens identify one request: a caller asks for a path (and an
    optional crop box), gets a token and recognizes the answer in the
    image_ready signal.  A cached answer is emitted synchronously from
    request; a fresh decode is emitted later from the GUI thread.  The
    cache key contains both the path and the crop box.
    """

    image_ready = QtCore.pyqtSignal(int, str, object)

    def __init__(
        self,
        parent: Optional[QtCore.QObject] = None,
        cache_limit: int = CACHE_LIMIT,
        thumb_size: Tuple[int, int] = THUMB_SIZE,
        max_threads: int = 2,
    ) -> None:
        super().__init__(parent)
        self._cache: "OrderedDict[str, QtGui.QImage]" = OrderedDict()
        self._cache_limit = max(1, int(cache_limit))
        self._thumb_size = (
            max(1, int(thumb_size[0])),
            max(1, int(thumb_size[1])),
        )
        self._pending: Dict[int, str] = {}
        self._token = 0
        self._shutdown = False
        self._signals = _ThumbnailSignals()
        self._signals.finished.connect(self._on_task_finished)
        self._pool: Optional[QtCore.QThreadPool] = (
            QtCore.QThreadPool(self)
        )
        self._pool.setMaxThreadCount(max(1, int(max_threads)))

    def request(self, path: str, crop: Any = None) -> int:
        """Ask for the thumbnail of one image and return its token.

        A cached answer is emitted synchronously from this call; a new
        image is decoded on the pool and emitted later.  An empty path
        answers with a failed result, a shutdown loader only returns a
        token.

        Args:
            path: Absolute path of the source image (may be empty).
            crop: Optional source pixel box (x0, y0, x1, y1) of the
                annotated target.

        Returns:
            The request token carried by the image_ready signal.
        """

        self._token += 1
        token = self._token
        path = "" if path is None else str(path)
        if self._shutdown:
            return token
        key = _cache_key(path, crop)
        cached = self._cache.get(key) if path else None
        if cached is not None:
            self._cache.move_to_end(key)
            self.image_ready.emit(token, path, cached)
            return token
        if not path:
            self.image_ready.emit(token, path, None)
            return token
        self._pending[token] = key
        pool = self._pool
        if pool is None:
            self._pending.pop(token, None)
            self.image_ready.emit(token, path, None)
            return token
        try:
            pool.start(
                _ThumbnailTask(
                    token,
                    path,
                    _crop_values(crop),
                    self._signals,
                    self._thumb_size,
                )
            )
        except RuntimeError:
            self._pending.pop(token, None)
            self.image_ready.emit(token, path, None)
        return token

    def cached_image(
        self, path: str, crop: Any = None
    ) -> Optional[QtGui.QImage]:
        """Return the cached thumbnail of one path and crop, or None."""

        key = _cache_key(str(path or ""), crop)
        image = self._cache.get(key)
        if image is None:
            return None
        self._cache.move_to_end(key)
        return image

    def cache_size(self) -> int:
        """Return the amount of cached thumbnails."""

        return len(self._cache)

    def clear_cache(self) -> None:
        """Drop every cached thumbnail."""

        self._cache.clear()

    def shutdown(self) -> None:
        """Stop taking answers and drop the queued work, never block."""

        if self._shutdown:
            return
        self._shutdown = True
        self._pending.clear()
        try:
            self._signals.finished.disconnect(
                self._on_task_finished
            )
        except (TypeError, RuntimeError):
            pass
        pool = self._pool
        self._pool = None
        if pool is None:
            return
        try:
            pool.clear()
        except RuntimeError:
            pass

    def _on_task_finished(
        self, token: int, path: str, image: Any
    ) -> None:
        """Deliver one decoded thumbnail on the GUI thread."""

        key = self._pending.pop(token, None)
        if (
            key is not None
            and isinstance(image, QtGui.QImage)
            and not image.isNull()
        ):
            self._remember(key, image)
        self._deliver(token, path, image)

    def _deliver(self, token: int, path: str, image: Any) -> None:
        """Emit one answer, guarded against a destroyed receiver."""

        if self._shutdown:
            return
        try:
            self.image_ready.emit(token, path, image)
        except RuntimeError:
            return

    def _remember(self, key: str, image: QtGui.QImage) -> None:
        """Store one thumbnail in the bounded LRU cache."""

        if not key:
            return
        self._cache[key] = image
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_limit:
            self._cache.popitem(last=False)


class ThumbnailCell(QtWidgets.QFrame):
    """One fixed size thumbnail cell: picture area above, caption below.

    The picture and the caption are independent QLabel widgets inside a
    vertical layout, therefore they can never overlap, whatever the text
    length or the loaded image is.
    """

    clicked = QtCore.pyqtSignal(str)
    double_clicked = QtCore.pyqtSignal(str)
    context_menu_requested = QtCore.pyqtSignal(str, QtCore.QPoint)

    def __init__(
        self,
        item: ThumbnailItem,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.sample_id = str(item.sample_id)
        self._item = item
        self._caption = str(item.caption or "")
        self._image_pixmap: Optional[QtGui.QPixmap] = None
        self._selected = False
        self._failed = False
        self._marked = False
        self.setObjectName("thumbnailCell")
        self.setFixedSize(CELL_WIDTH, CELL_HEIGHT)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        palette = self.palette()
        palette.setColor(
            QtGui.QPalette.ColorRole.Window,
            QtGui.QColor("#ffffff"),
        )
        self.setPalette(palette)
        self.setAutoFillBackground(True)
        self._build_ui()
        self.set_caption(self._caption)
        self._apply_style()
        self.set_marked(bool(item.marked))

    def _build_ui(self) -> None:
        """Create the picture area and the caption line."""

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(
            CELL_MARGIN, CELL_MARGIN, CELL_MARGIN, CELL_MARGIN
        )
        layout.setSpacing(2)
        self.image_label = QtWidgets.QLabel(self)
        self.image_label.setFixedSize(QtCore.QSize(*ICON_SIZE))
        self.image_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignCenter
        )
        self.image_label.setAttribute(
            QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents,
            True,
        )
        self.image_label.setStyleSheet(
            "background-color: {}; color: {}; font-size: 11px;".format(
                PLACEHOLDER_COLOR, READ_FAILED_COLOR
            )
        )
        self.mark_label = QtWidgets.QLabel(self.image_label)
        self.mark_label.setGeometry(
            0, 0, ICON_SIZE[0], ICON_SIZE[1]
        )
        self.mark_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignCenter
        )
        self.mark_label.setAttribute(
            QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents,
            True,
        )
        self.mark_label.setStyleSheet(MARK_OVERLAY_STYLE)
        self.mark_label.setText(MARK_TEXT)
        self.mark_label.setVisible(False)
        layout.addWidget(self.image_label)
        self.caption_label = QtWidgets.QLabel(self)
        self.caption_label.setFixedWidth(ICON_SIZE[0])
        self.caption_label.setFixedHeight(CAPTION_HEIGHT)
        self.caption_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignCenter
            | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        self.caption_label.setAttribute(
            QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents,
            True,
        )
        self.caption_label.setStyleSheet(
            "color: {};".format(CAPTION_COLOR)
        )
        layout.addWidget(self.caption_label)

    def set_caption(self, caption: str) -> None:
        """Set the single line caption, elided to the cell width."""

        self._caption = str(caption or "")
        metrics = self.caption_label.fontMetrics()
        elided = metrics.elidedText(
            self._caption,
            QtCore.Qt.TextElideMode.ElideRight,
            ICON_SIZE[0],
        )
        self.caption_label.setText(elided)
        self.caption_label.setToolTip(self._caption)

    def caption_text(self) -> str:
        """Return the full caption of the cell."""

        return self._caption

    def set_image(self, image: Any) -> None:
        """Show one decoded image, or the read failed placeholder.

        Args:
            image: A QImage to display; None (or a null image) switches
                the picture area to the read failed text.
        """

        if isinstance(image, QtGui.QImage) and not image.isNull():
            pixmap = QtGui.QPixmap.fromImage(image)
            if not pixmap.isNull():
                self._image_pixmap = pixmap
                self._failed = False
                self.image_label.setText("")
                self.image_label.setPixmap(pixmap)
                self._refresh_mark_tooltip()
                return
        self._show_failure()

    def image_pixmap(self) -> Optional[QtGui.QPixmap]:
        """Return the loaded picture, or None when it failed."""

        return self._image_pixmap

    def set_selected(self, selected: bool) -> None:
        """Toggle the selection border of the cell."""

        self._selected = bool(selected)
        self._apply_style()

    def is_selected(self) -> bool:
        """Return True when the cell carries the selection border."""

        return self._selected

    def set_marked(self, marked: bool) -> None:
        """Toggle the marked as deleted overlay of the cell."""

        self._marked = bool(marked)
        self.mark_label.setVisible(self._marked)
        self.caption_label.setStyleSheet(
            "color: {};".format(
                MARK_CAPTION_COLOR if self._marked else CAPTION_COLOR
            )
        )
        self._refresh_mark_tooltip()

    def is_marked(self) -> bool:
        """Return True when the cell is marked as deleted."""

        return self._marked

    def _show_failure(self) -> None:
        """Switch the picture area to the read failed text."""

        self._image_pixmap = None
        self._failed = True
        self.image_label.setPixmap(QtGui.QPixmap())
        self.image_label.setText(READ_FAILED_TEXT)
        self._refresh_mark_tooltip()

    def _refresh_mark_tooltip(self) -> None:
        """Show the deletion hint or the picture path in the tooltip."""

        if self._marked:
            self.image_label.setToolTip(MARK_TOOLTIP)
            return
        path = str(self._item.path or "")
        if self._failed:
            self.image_label.setToolTip(
                "{}\n{}".format(path, READ_FAILED_TEXT)
            )
        else:
            self.image_label.setToolTip(path)

    def _apply_style(self) -> None:
        """Request a repaint after the selection state changed."""

        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Paint the background and the normal/selected border."""

        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        try:
            painter.setRenderHint(
                QtGui.QPainter.RenderHint.Antialiasing, True
            )
            color = QtGui.QColor(
                SELECTED_BORDER_COLOR
                if self._selected
                else BORDER_COLOR
            )
            painter.setPen(QtGui.QPen(color, 2))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            rect = QtCore.QRectF(self.rect()).adjusted(
                1.0, 1.0, -1.0, -1.0
            )
            painter.drawRoundedRect(rect, 3.0, 3.0)
        finally:
            painter.end()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Select the cell on a left click and report it to the grid."""

        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.setFocus()
            self.clicked.emit(self.sample_id)
        super().mousePressEvent(event)

    def contextMenuEvent(
        self, event: QtGui.QContextMenuEvent
    ) -> None:
        """Ask the grid for the context menu of this sample."""

        self.context_menu_requested.emit(
            self.sample_id, event.globalPos()
        )
        event.accept()

    def mouseDoubleClickEvent(
        self, event: QtGui.QMouseEvent
    ) -> None:
        """Report a double click to the grid (activation)."""

        self.double_clicked.emit(self.sample_id)
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Treat Return/Enter as an activation of the cell."""

        if event.key() in (
            QtCore.Qt.Key.Key_Return,
            QtCore.Qt.Key.Key_Enter,
        ):
            self.double_clicked.emit(self.sample_id)
            event.accept()
            return
        super().keyPressEvent(event)


class ThumbnailGrid(QtWidgets.QWidget):
    """Grid of fixed size thumbnail cells inside a scroll area.

    The first PAGE_SIZE items are shown at once and a load more button
    reveals the rest, so a huge duplicate group never freezes the page.
    The grid only owns the token to cell mapping of its own requests: a
    ThumbnailLoader may be shared by several grids.
    """

    activated = QtCore.pyqtSignal(str)
    selection_changed = QtCore.pyqtSignal(str)
    context_menu_requested = QtCore.pyqtSignal(str, QtCore.QPoint)

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        loader: Optional[ThumbnailLoader] = None,
    ) -> None:
        """Build the grid.

        Args:
            parent: Optional parent widget.
            loader: Optional shared loader; the grid creates (and then
                owns) its own loader when this is None.
        """

        super().__init__(parent)
        self._own_loader = loader is None
        if loader is None:
            loader = ThumbnailLoader(self)
        self._loader = loader
        self._loader.image_ready.connect(self._on_image_ready)
        self._items: List[ThumbnailItem] = []
        self._shown = 0
        self._cells: List[ThumbnailCell] = []
        self._cell_by_sample: Dict[str, ThumbnailCell] = {}
        self._sample_by_token: Dict[int, str] = {}
        self._current_sample_id: Optional[str] = None
        self._updating_height = False
        self._build_ui()
        self._sync_state()

    def _build_ui(self) -> None:
        """Create the empty hint, the scroll area and the button."""

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.empty_label = QtWidgets.QLabel(EMPTY_TEXT, self)
        self.empty_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignCenter
        )
        self.empty_label.setWordWrap(True)
        layout.addWidget(self.empty_label, 1)
        self.scroll_area = QtWidgets.QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(
            QtWidgets.QFrame.Shape.NoFrame
        )
        self.scroll_area.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._container = QtWidgets.QWidget(self.scroll_area)
        self._flow = FlowLayout(
            self._container, margin=6, spacing=6
        )
        self.scroll_area.setWidget(self._container)
        self.scroll_area.viewport().installEventFilter(self)
        layout.addWidget(self.scroll_area, 1)
        self.load_more_button = QtWidgets.QPushButton(self)
        self.load_more_button.setVisible(False)
        self.load_more_button.clicked.connect(self.show_more)
        layout.addWidget(self.load_more_button)

    def set_items(self, items: Sequence[Any]) -> None:
        """Replace every item of the grid.

        Args:
            items: Elements may be ThumbnailItem instances, 3-tuples
                (sample_id, path, caption) or 4-tuples with a crop box
                as last element.  Only the first PAGE_SIZE items are
                shown at once.
        """

        normalized = [
            self._normalize_item(raw) for raw in (items or [])
        ]
        self._reset_cells()
        self._items = normalized
        self._shown = 0
        self._append_page()

    def show_more(self) -> None:
        """Append the next page of items."""

        self._append_page()

    def clear(self) -> None:
        """Drop every cell and show the empty state."""

        self._reset_cells()
        self._items = []
        self._shown = 0
        self._sync_state()
        self._update_scroll_height()

    def total_count(self) -> int:
        """Return the amount of items the last set_items call received."""

        return len(self._items)

    def shown_count(self) -> int:
        """Return the amount of items currently displayed."""

        return self._shown

    def sample_ids(self) -> List[str]:
        """Return the sample ids of every item, in order."""

        return [item.sample_id for item in self._items]

    def current_sample_id(self) -> Optional[str]:
        """Return the sample id selected in the grid, or None."""

        if self._current_sample_id is None:
            return None
        if self._current_sample_id not in self._cell_by_sample:
            return None
        return self._current_sample_id

    def current_image_path(self) -> str:
        """Return the image path of the selected sample, or empty."""

        sample_id = self.current_sample_id()
        if sample_id is None:
            return ""
        for item in self._items:
            if item.sample_id == sample_id:
                return str(item.path or "")
        return ""

    def select_sample(self, sample_id: str) -> bool:
        """Select one sample programmatically.

        Args:
            sample_id: The sample to select.

        Returns:
            True when the sample is displayed and was selected.
        """

        cell = self._cell_by_sample.get(str(sample_id))
        if cell is None:
            return False
        self._select_cell(cell, emit=True)
        return True

    def thumbnail_cells(self) -> List[ThumbnailCell]:
        """Return the displayed cells, in item order."""

        return list(self._cells)

    def refresh_marks(self, resolver: Callable[[str], bool]) -> int:
        """Recompute the deletion marks of the items and shown cells.

        Args:
            resolver: Callable returning True when the sample with the
                given id is marked as deleted on export.

        Returns:
            The amount of items marked as deleted.
        """

        marked_count = 0
        refreshed: List[ThumbnailItem] = []
        for item in self._items:
            marked = bool(resolver(item.sample_id))
            if marked:
                marked_count += 1
            refreshed.append(replace(item, marked=marked))
        self._items = refreshed
        marked_by_id = {
            item.sample_id: item.marked for item in refreshed
        }
        for cell in self._cells:
            cell.set_marked(marked_by_id.get(cell.sample_id, False))
        return marked_count

    def release_loader(self) -> None:
        """Shut down the loader when this grid created it."""

        if not self._own_loader or self._loader is None:
            return
        try:
            self._loader.shutdown()
        except RuntimeError:
            return

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Release an internally owned loader when the grid closes."""

        self.release_loader()
        super().closeEvent(event)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Relayout the flow after a resize of the grid."""

        super().resizeEvent(event)
        self._update_scroll_height()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """Refresh the flow geometry once the viewport has a size."""

        super().showEvent(event)
        self._update_scroll_height()

    def eventFilter(
        self, watched: QtCore.QObject, event: QtCore.QEvent
    ) -> bool:
        """Refresh the flow when the viewport width changes."""

        if (
            watched is self.scroll_area.viewport()
            and event.type() == QtCore.QEvent.Type.Resize
        ):
            self._update_scroll_height()
        return super().eventFilter(watched, event)

    def _normalize_item(self, raw: Any) -> ThumbnailItem:
        """Build one ThumbnailItem from a tuple or an item instance."""

        if isinstance(raw, ThumbnailItem):
            return raw
        try:
            values = list(raw)
        except TypeError:
            return ThumbnailItem(sample_id=str(raw))
        sample_id = str(values[0]) if values else ""
        path = ""
        if len(values) > 1 and values[1] is not None:
            path = str(values[1])
        caption = ""
        if len(values) > 2 and values[2] is not None:
            caption = str(values[2])
        crop = values[3] if len(values) > 3 else None
        return ThumbnailItem(
            sample_id=sample_id,
            path=path,
            caption=caption,
            crop=_crop_values(crop),
        )

    def _reset_cells(self) -> None:
        """Remove every cell and forget the token mapping."""

        self._sample_by_token.clear()
        self._cell_by_sample.clear()
        self._current_sample_id = None
        while self._flow.count():
            layout_item = self._flow.takeAt(0)
            if layout_item is None:
                continue
            widget = layout_item.widget()
            if widget is None:
                continue
            widget.hide()
            widget.setParent(None)
            widget.deleteLater()
        self._cells = []

    def _append_page(self) -> None:
        """Append up to one page of cells and request the pictures."""

        start = self._shown
        stop = min(len(self._items), start + PAGE_SIZE)
        for index in range(start, stop):
            item = self._items[index]
            cell = ThumbnailCell(item, self._container)
            cell.clicked.connect(self._on_cell_clicked)
            cell.double_clicked.connect(self._on_cell_activated)
            cell.context_menu_requested.connect(
                self._on_cell_context_menu
            )
            self._flow.addWidget(cell)
            self._cells.append(cell)
            self._cell_by_sample.setdefault(item.sample_id, cell)
            token = self._loader.request(item.path, item.crop)
            self._sample_by_token[token] = item.sample_id
            cached = self._loader.cached_image(
                item.path, item.crop
            )
            if cached is not None:
                cell.set_image(cached)
            elif not item.path:
                cell.set_image(None)
        self._shown = stop
        self._sync_state()
        self._update_scroll_height()

    def _sync_state(self) -> None:
        """Show the empty hint, the scroll area or the load more button."""

        empty = not self._items
        self.empty_label.setVisible(empty)
        self.scroll_area.setVisible(not empty)
        remaining = len(self._items) - self._shown
        self.load_more_button.setVisible(remaining > 0)
        if remaining > 0:
            self.load_more_button.setText(
                LOAD_MORE_TEXT.format(
                    shown=self._shown, total=len(self._items)
                )
            )

    def _update_scroll_height(self) -> None:
        """Give the flow its width and grow the scroll content."""

        if not hasattr(self, "_flow") or self._updating_height:
            return
        self._updating_height = True
        try:
            viewport = self.scroll_area.viewport()
            width = int(viewport.width())
            if width < CELL_WIDTH:
                width = max(
                    int(self.width()) - 2 * CELL_MARGIN, CELL_WIDTH
                )
            height = max(1, int(self._flow.heightForWidth(width)))
            self._container.setMinimumHeight(height)
            self._flow.setGeometry(
                QtCore.QRect(0, 0, width, height)
            )
        finally:
            self._updating_height = False

    def _select_cell(
        self, cell: ThumbnailCell, emit: bool
    ) -> None:
        """Mark one cell as selected and unmark the previous one."""

        previous = None
        if self._current_sample_id is not None:
            previous = self._cell_by_sample.get(
                self._current_sample_id
            )
        if previous is not None and previous is not cell:
            previous.set_selected(False)
        cell.set_selected(True)
        self._current_sample_id = cell.sample_id
        if emit:
            self.selection_changed.emit(cell.sample_id)

    def _on_cell_context_menu(
        self, sample_id: str, position: QtCore.QPoint
    ) -> None:
        """Forward the context menu request of one cell."""

        self.context_menu_requested.emit(str(sample_id), position)

    def _on_cell_clicked(self, sample_id: str) -> None:
        """Select the clicked cell."""

        cell = self._cell_by_sample.get(str(sample_id))
        if cell is None:
            return
        self._select_cell(cell, emit=True)

    def _on_cell_activated(self, sample_id: str) -> None:
        """Select and activate one cell (double click or Enter)."""

        cell = self._cell_by_sample.get(str(sample_id))
        if cell is not None:
            self._select_cell(cell, emit=True)
        self.activated.emit(str(sample_id))

    def _on_image_ready(
        self, token: int, path: str, image: Any
    ) -> None:
        """Show one decoded image in the cell of its token."""

        sample_id = self._sample_by_token.pop(token, None)
        if sample_id is None:
            return
        cell = self._cell_by_sample.get(sample_id)
        if cell is None:
            return
        try:
            if isinstance(image, QtGui.QImage):
                cell.set_image(image)
            else:
                cell.set_image(None)
        except RuntimeError:
            return
