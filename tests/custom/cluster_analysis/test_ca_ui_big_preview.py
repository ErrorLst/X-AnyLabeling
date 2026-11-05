"""Tests of the large image preview widget of the result page.

Every widget is built offscreen; the ca_work fixture is the only
directory the tests write to.
"""

import os
import time

from PIL import Image
from PyQt6 import QtCore, QtGui, QtTest, QtWidgets

from anylabeling.custom.cluster_analysis.ui import big_preview
from anylabeling.custom.cluster_analysis.ui import thumbnails as th


def wait_until(condition, timeout_ms=5000):
    """Process events until a condition holds or the timeout expires."""

    deadline = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < deadline:
        if condition():
            return True
        QtTest.QTest.qWait(10)
    return condition()


def write_picture(
    path,
    size=(400, 300),
    patch=(180, 130, 220, 170),
    background=(128, 128, 128),
    foreground=(255, 255, 255),
    patches=None,
):
    """Write one flat picture with bright patches and return its path."""

    picture = Image.new("RGB", tuple(size), background)
    for box in patches or [patch]:
        x0, y0, x1, y1 = box
        for x_pos in range(x0, x1):
            for y_pos in range(y0, y1):
                picture.putpixel((x_pos, y_pos), foreground)
    picture.save(path)
    return path


def has_green_border(image, box):
    """Return True when the box border carries the BBOX_COLOR pixels."""

    if box is None:
        return False
    target = QtGui.QColor(*big_preview.BBOX_COLOR)
    x_center = int(round(box.center().x()))
    y_values = (
        int(round(box.top())),
        int(round(box.top())) + 1,
        int(round(box.bottom())),
    )
    for y_pos in y_values:
        for delta in (-2, -1, 0, 1, 2):
            x_pos = x_center + delta
            if not (0 <= x_pos < image.width()):
                continue
            if not (0 <= y_pos < image.height()):
                continue
            color = image.pixelColor(x_pos, y_pos)
            if (
                color.green() > target.green() - 60
                and color.green() > color.red() + 60
                and color.green() > color.blue() + 60
            ):
                return True
    return False


def has_blue_border(image, box):
    """Return True when the box border carries OTHER_BOX_COLOR pixels."""

    if box is None:
        return False
    x_center = int(round(box.center().x()))
    y_values = (
        int(round(box.top())),
        int(round(box.top())) + 1,
        int(round(box.bottom())),
    )
    for y_pos in y_values:
        for delta in (-2, -1, 0, 1, 2):
            x_pos = x_center + delta
            if not (0 <= x_pos < image.width()):
                continue
            if not (0 <= y_pos < image.height()):
                continue
            color = image.pixelColor(x_pos, y_pos)
            if (
                color.blue() > 200
                and color.blue() > color.red() + 40
                and color.blue() > color.green() + 40
            ):
                return True
    return False


def test_initial_placeholder(qapp):
    widget = big_preview.BigPreviewWidget()
    try:
        assert widget.current_sample_id() is None
        assert widget.has_image() is False
        assert widget.failed() is False
        assert widget.image_rect().isEmpty()
        assert widget.bbox_rect() is None
        assert widget.toolTip() == big_preview.PLACEHOLDER_TEXT
        assert widget.minimumWidth() == big_preview.MINIMUM_SIZE[0]
        assert widget.minimumHeight() == big_preview.MINIMUM_SIZE[1]
        assert widget.grab().isNull() is False
    finally:
        widget.deleteLater()


def test_loads_a_picture_and_maps_the_bbox(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "picture.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        token = widget.set_sample(
            "s1", path, (180.0, 130.0, 220.0, 170.0), 400, 300
        )
        assert token > 0
        assert wait_until(widget.has_image)
        assert widget.current_sample_id() == "s1"
        assert widget.has_image() is True
        assert widget.failed() is False
        assert widget.toolTip() == path
        picture_rect = widget.image_rect()
        assert picture_rect.isEmpty() is False
        ratio = picture_rect.width() / picture_rect.height()
        assert abs(ratio - 400.0 / 300.0) < 0.01
        assert widget.zoom() == widget.focus_zoom()
        assert widget.zoom() > 1.0
        box = widget.bbox_rect()
        assert box is not None
        assert picture_rect.contains(box)
        expected_x = picture_rect.left() + (
            200.0 / 400.0
        ) * picture_rect.width()
        expected_y = picture_rect.top() + (
            150.0 / 300.0
        ) * picture_rect.height()
        assert abs(box.center().x() - expected_x) < 1.0
        assert abs(box.center().y() - expected_y) < 1.0
        expected_width = 40.0 / 400.0 * picture_rect.width()
        assert abs(box.width() - expected_width) < 1.0
        canvas = widget.grab().toImage()
        assert has_green_border(canvas, box) is True
    finally:
        widget.deleteLater()


def test_background_sample_has_no_box(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "picture.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.set_sample("bg", path, None, 400, 300)
        assert wait_until(widget.has_image)
        assert widget.bbox_rect() is None
        assert widget.zoom() == 1.0
        assert widget.current_sample_id() == "bg"
    finally:
        widget.deleteLater()


def test_invalid_bbox_is_ignored(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "picture.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        invalid_boxes = (
            (0.0, 0.0, 0.0, 0.0),
            (50.0, 50.0, 40.0, 40.0),
            (1000.0, 1000.0, 2000.0, 2000.0),
            "not-a-box",
            (float("nan"), 0.0, 10.0, 10.0),
            (1.0, 2.0, 3.0),
            None,
        )
        for bbox in invalid_boxes:
            widget.set_sample("s", path, bbox, 400, 300)
            assert wait_until(widget.has_image), bbox
            assert widget.bbox_rect() is None, bbox
    finally:
        widget.deleteLater()


def test_missing_source_size_disables_the_box(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "picture.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        box = (180.0, 130.0, 220.0, 170.0)
        for width, height in ((0, 0), (0, 300), (400, 0), (-5, 300)):
            widget.set_sample("s", path, box, width, height)
            assert wait_until(widget.has_image), (width, height)
            assert widget.bbox_rect() is None, (width, height)
    finally:
        widget.deleteLater()


def test_stale_token_is_ignored(qapp, ca_work):
    wide_path = write_picture(
        os.path.join(ca_work, "wide.png"), size=(400, 300)
    )
    square_path = write_picture(
        os.path.join(ca_work, "square.png"),
        size=(200, 200),
        patch=(80, 80, 120, 120),
    )
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        stale_token = widget.set_sample(
            "A", wide_path, (100.0, 100.0, 200.0, 200.0), 400, 300
        )
        fresh_token = widget.set_sample("B", square_path)
        assert wait_until(widget.has_image)
        assert widget.current_sample_id() == "B"
        picture_rect = widget.image_rect()
        assert abs(
            picture_rect.width() / picture_rect.height() - 1.0
        ) < 0.01
        stale_image = QtGui.QImage(
            8, 8, QtGui.QImage.Format.Format_RGB32
        )
        stale_image.fill(QtGui.QColor("#ff0000"))
        widget._on_image_ready(stale_token, wide_path, stale_image)
        assert widget.current_sample_id() == "B"
        assert widget.image_rect() == picture_rect
        widget.clear()
        widget._on_image_ready(fresh_token, square_path, stale_image)
        assert widget.has_image() is False
        assert widget.image_rect().isEmpty()
    finally:
        widget.deleteLater()


def test_clear_returns_to_the_placeholder(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "picture.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.set_sample("s1", path, (10.0, 10.0, 80.0, 80.0), 400, 300)
        assert wait_until(widget.has_image)
        widget.clear()
        assert widget.current_sample_id() is None
        assert widget.has_image() is False
        assert widget.failed() is False
        assert widget.image_rect().isEmpty()
        assert widget.bbox_rect() is None
        assert widget.toolTip() == big_preview.PLACEHOLDER_TEXT
        assert widget.grab().isNull() is False
    finally:
        widget.deleteLater()


def test_double_click_resets_the_zoom(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "picture.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(320, 240)
        widget.show()
        qapp.processEvents()
        widget.set_sample("s1", path, None, 400, 300)
        assert wait_until(widget.has_image)
        widget.wheelEvent(_wheel_event(widget, 240))
        qapp.processEvents()
        assert widget.zoom() > 1.0
        QtTest.QTest.mouseDClick(
            widget, QtCore.Qt.MouseButton.LeftButton
        )
        qapp.processEvents()
        assert widget.zoom() == 1.0
        assert widget.has_image() is True
        assert widget.grab().isNull() is False
    finally:
        widget.deleteLater()


def test_missing_file_shows_the_failure_text(qapp, ca_work):
    missing = os.path.join(ca_work, "missing.png")
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.set_sample(
            "bad", missing, (1.0, 2.0, 3.0, 4.0), 10, 10
        )
        assert wait_until(widget.failed)
        assert widget.has_image() is False
        assert widget.current_sample_id() == "bad"
        assert widget.image_rect().isEmpty()
        assert widget.bbox_rect() is None
        assert missing in widget.toolTip()
        assert widget.grab().isNull() is False
        widget.set_sample("", "")
        assert widget.current_sample_id() is None
        assert widget.has_image() is False
        assert widget.failed() is True
        assert widget.toolTip() == big_preview.PLACEHOLDER_TEXT
        assert widget.grab().isNull() is False
    finally:
        widget.deleteLater()


def test_shared_loader_between_two_widgets(qapp, ca_work):
    wide_path = write_picture(
        os.path.join(ca_work, "wide.png"), size=(400, 300)
    )
    square_path = write_picture(
        os.path.join(ca_work, "square.png"),
        size=(200, 200),
        patch=(80, 80, 120, 120),
    )
    loader = th.ThumbnailLoader()
    first = big_preview.BigPreviewWidget(loader=loader)
    second = big_preview.BigPreviewWidget(loader=loader)
    try:
        first.resize(400, 300)
        second.resize(300, 300)
        first.set_sample("wide", wide_path)
        second.set_sample("square", square_path)
        assert wait_until(
            lambda: first.has_image() and second.has_image()
        )
        wide_ratio = (
            first.image_rect().width()
            / first.image_rect().height()
        )
        square_ratio = (
            second.image_rect().width()
            / second.image_rect().height()
        )
        assert abs(wide_ratio - 400.0 / 300.0) < 0.01
        assert abs(square_ratio - 1.0) < 0.01
        first.clear()
        assert first.has_image() is False
        assert second.has_image() is True
        first.release_loader()
        second.release_loader()
        assert loader._shutdown is False
    finally:
        first.deleteLater()
        second.deleteLater()
        loader.shutdown()
        loader.deleteLater()


def test_own_loader_is_released(qapp):
    widget = big_preview.BigPreviewWidget()
    try:
        inner = widget._loader
        assert inner._shutdown is False
        widget.release_loader()
        assert inner._shutdown is True
    finally:
        widget.deleteLater()


def test_resize_keeps_the_aspect_ratio(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "picture.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.set_sample("s", path)
        assert wait_until(widget.has_image)
        first = widget.image_rect()
        widget.resize(800, 600)
        qapp.processEvents()
        second = widget.image_rect()
        assert second.width() > first.width()
        assert abs(
            second.width() / second.height()
            - first.width() / first.height()
        ) < 0.01
        assert QtCore.QRectF(widget.rect()).contains(second)
        assert widget.grab().isNull() is False
    finally:
        widget.deleteLater()


def test_shutdown_loader_still_returns_a_token(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "picture.png"))
    loader = th.ThumbnailLoader()
    widget = big_preview.BigPreviewWidget(loader=loader)
    try:
        loader.shutdown()
        token = widget.set_sample("s", path)
        assert token > 0
        QtTest.QTest.qWait(50)
        qapp.processEvents()
        assert widget.has_image() is False
        assert widget.grab().isNull() is False
    finally:
        widget.deleteLater()
        loader.deleteLater()

def _wheel_event(widget, delta):
    """Build one wheel event in the center of the widget."""

    point = QtCore.QPointF(widget.width() / 2.0, widget.height() / 2.0)
    return QtGui.QWheelEvent(
        point,
        QtCore.QPointF(widget.mapToGlobal(point.toPoint())),
        QtCore.QPoint(),
        QtCore.QPoint(0, int(delta)),
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        QtCore.Qt.ScrollPhase.NoScrollPhase,
        False,
    )


def _mouse_event(widget, event_type, x_pos, y_pos, button, buttons):
    """Build one mouse event of the widget."""

    point = QtCore.QPointF(x_pos, y_pos)
    return QtGui.QMouseEvent(
        event_type,
        point,
        QtCore.QPointF(widget.mapToGlobal(point.toPoint())),
        button,
        buttons,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )


def test_wheel_zooms_the_picture(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "picture.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.show()
        qapp.processEvents()
        widget.set_sample(
            "s1", path, (180.0, 130.0, 220.0, 170.0), 400, 300
        )
        assert wait_until(widget.has_image)
        focused = widget.image_rect()
        baseline = widget.focus_zoom()
        assert baseline > 1.0
        assert widget.zoom() == baseline
        widget.wheelEvent(_wheel_event(widget, 120))
        qapp.processEvents()
        assert widget.zoom() > baseline
        zoomed = widget.image_rect()
        assert zoomed.width() > focused.width()
        assert zoomed.height() > focused.height()
        box = widget.bbox_rect()
        assert box is not None and box.isEmpty() is False
        assert widget.grab().isNull() is False
        for _step in range(30):
            widget.wheelEvent(_wheel_event(widget, 120))
        assert widget.zoom() == big_preview.MAX_ZOOM
        widget.reset_zoom()
        assert widget.zoom() == 1.0
        assert widget.image_rect().width() < focused.width()
        centered = widget.image_rect().center()
        assert abs(centered.x() - widget.rect().center().x()) < 1.5
        assert abs(centered.y() - widget.rect().center().y()) < 1.5
    finally:
        widget.deleteLater()


def test_drag_pans_and_right_click_resets(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "picture.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.show()
        qapp.processEvents()
        widget.set_sample(
            "s1", path, (180.0, 130.0, 220.0, 170.0), 400, 300
        )
        assert wait_until(widget.has_image)
        baseline = widget.focus_zoom()
        widget.wheelEvent(_wheel_event(widget, 240))
        qapp.processEvents()
        assert widget.zoom() > baseline
        before = widget.image_rect().topLeft()
        widget.mousePressEvent(
            _mouse_event(
                widget,
                QtCore.QEvent.Type.MouseButtonPress,
                200.0,
                150.0,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
            )
        )
        widget.mouseMoveEvent(
            _mouse_event(
                widget,
                QtCore.QEvent.Type.MouseMove,
                150.0,
                110.0,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
            )
        )
        widget.mouseReleaseEvent(
            _mouse_event(
                widget,
                QtCore.QEvent.Type.MouseButtonRelease,
                150.0,
                110.0,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
            )
        )
        qapp.processEvents()
        assert widget.image_rect().topLeft() != before
        widget.mousePressEvent(
            _mouse_event(
                widget,
                QtCore.QEvent.Type.MouseButtonPress,
                200.0,
                150.0,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.MouseButton.RightButton,
            )
        )
        assert widget.zoom() == 1.0
        widget.mousePressEvent(
            _mouse_event(
                widget,
                QtCore.QEvent.Type.MouseButtonPress,
                200.0,
                150.0,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.MouseButton.RightButton,
            )
        )
        key = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_Escape,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        widget.wheelEvent(_wheel_event(widget, 240))
        assert widget.zoom() > 1.0
        widget.keyPressEvent(key)
        assert widget.zoom() == 1.0
    finally:
        widget.deleteLater()


def test_new_sample_resets_the_zoom(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "picture.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.set_sample("s1", path, None, 400, 300)
        assert wait_until(widget.has_image)
        widget.wheelEvent(_wheel_event(widget, 240))
        assert widget.zoom() > 1.0
        widget.set_sample("s2", path, None, 400, 300)
        assert widget.zoom() == 1.0
        assert wait_until(widget.has_image)
        assert widget.current_sample_id() == "s2"
    finally:
        widget.deleteLater()


def test_focus_centers_the_target_and_sizes_it_to_a_third(
    qapp, ca_work
):
    path = write_picture(os.path.join(ca_work, "focus.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.show()
        qapp.processEvents()
        widget.set_sample(
            "s1", path, (180.0, 130.0, 220.0, 170.0), 400, 300
        )
        assert wait_until(widget.has_image)
        available = QtCore.QRectF(widget.rect()).adjusted(
            big_preview.PREVIEW_MARGIN,
            big_preview.PREVIEW_MARGIN,
            -big_preview.PREVIEW_MARGIN,
            -big_preview.PREVIEW_MARGIN,
        )
        box = widget.bbox_rect()
        assert box is not None
        assert abs(box.center().x() - available.center().x()) < 2.0
        assert abs(box.center().y() - available.center().y()) < 2.0
        assert abs(box.height() - available.height() / 3.0) < 1.5
        assert box.width() <= available.width() / 3.0 + 1.5
        assert widget.zoom() == widget.focus_zoom()
        assert widget.zoom() > 1.0
        assert widget.grab().isNull() is False
    finally:
        widget.deleteLater()


def test_large_target_keeps_the_fit_view(qapp, ca_work):
    path = write_picture(
        os.path.join(ca_work, "large.png"),
        size=(400, 300),
        patch=(20, 15, 380, 285),
    )
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.set_sample(
            "s1", path, (20.0, 15.0, 380.0, 285.0), 400, 300
        )
        assert wait_until(widget.has_image)
        assert widget.zoom() == 1.0
        assert widget.focus_zoom() == 1.0
        assert widget.bbox_rect() is not None
    finally:
        widget.deleteLater()


def test_tiny_target_zooms_to_the_limit(qapp, ca_work):
    path = write_picture(
        os.path.join(ca_work, "tiny.png"),
        size=(400, 300),
        patch=(200, 150, 202, 152),
    )
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.set_sample(
            "s1", path, (200.0, 150.0, 202.0, 152.0), 400, 300
        )
        assert wait_until(widget.has_image)
        assert widget.zoom() == big_preview.MAX_ZOOM
        assert widget.bbox_rect() is not None
    finally:
        widget.deleteLater()


def test_corner_target_is_centered_with_a_margin(qapp, ca_work):
    path = write_picture(
        os.path.join(ca_work, "corner.png"),
        size=(400, 300),
        patch=(10, 10, 50, 50),
    )
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.set_sample(
            "s1", path, (10.0, 10.0, 50.0, 50.0), 400, 300
        )
        assert wait_until(widget.has_image)
        box = widget.bbox_rect()
        assert box is not None
        center = widget.rect().center()
        assert abs(box.center().x() - center.x()) < 2.0
        assert abs(box.center().y() - center.y()) < 2.0
        available = QtCore.QRectF(widget.rect()).adjusted(
            big_preview.PREVIEW_MARGIN,
            big_preview.PREVIEW_MARGIN,
            -big_preview.PREVIEW_MARGIN,
            -big_preview.PREVIEW_MARGIN,
        )
        assert abs(box.height() - available.height() / 3.0) < 1.5
        assert widget.grab().isNull() is False
    finally:
        widget.deleteLater()


def test_focus_on_load_can_be_disabled(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "toggle.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.show()
        qapp.processEvents()
        widget.set_focus_on_load(False)
        widget.set_sample(
            "s1", path, (180.0, 130.0, 220.0, 170.0), 400, 300
        )
        assert wait_until(widget.has_image)
        assert widget.focus_on_load() is False
        assert widget.zoom() == 1.0
        assert widget.bbox_rect() is not None
        widget.set_focus_on_load(True)
        qapp.processEvents()
        assert widget.zoom() == widget.focus_zoom()
        assert widget.zoom() > 1.0
        widget.set_focus_on_load(False)
        qapp.processEvents()
        assert widget.zoom() == 1.0
    finally:
        widget.deleteLater()


def test_other_annotated_boxes_are_drawn_blue(qapp, ca_work):
    first = (100.0, 100.0, 140.0, 140.0)
    second = (260.0, 170.0, 300.0, 210.0)
    path = write_picture(
        os.path.join(ca_work, "two.png"),
        patches=[(100, 100, 140, 140), (260, 170, 300, 210)],
    )
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.set_sample(
            "s1", path, first, 400, 300, other_boxes=[second]
        )
        assert wait_until(widget.has_image)
        assert widget.other_boxes() == [second]
        for _step in range(20):
            widget.wheelEvent(_wheel_event(widget, -120))
        assert widget.zoom() == 1.0
        rects = widget.other_box_rects()
        assert len(rects) == 1
        canvas = widget.grab().toImage()
        assert has_blue_border(canvas, rects[0]) is True
        assert has_green_border(canvas, widget.bbox_rect()) is True
    finally:
        widget.deleteLater()


def test_invalid_other_boxes_are_ignored(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "single.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.set_sample(
            "s1",
            path,
            (180.0, 130.0, 220.0, 170.0),
            400,
            300,
            other_boxes=[
                None,
                (0.0, 0.0, 0.0, 0.0),
                "bad",
                (10.0, 10.0, 30.0, 30.0),
            ],
        )
        assert wait_until(widget.has_image)
        assert widget.other_boxes() == [
            (10.0, 10.0, 30.0, 30.0)
        ]
    finally:
        widget.deleteLater()


def test_wheel_zoom_is_uniform_and_double_click_fits(qapp, ca_work):
    path = write_picture(
        os.path.join(ca_work, "uniform.png"),
        size=(400, 300),
        patch=(10, 10, 50, 50),
    )
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        widget.show()
        qapp.processEvents()
        widget.set_sample(
            "s1", path, (10.0, 10.0, 50.0, 50.0), 400, 300
        )
        assert wait_until(widget.has_image)
        previous = widget.zoom()
        assert previous > 1.0
        while previous > 1.0:
            widget.wheelEvent(_wheel_event(widget, -120))
            current = widget.zoom()
            if current > 1.0:
                assert (
                    abs(current - previous / big_preview.ZOOM_STEP)
                    < 1e-6
                )
            else:
                assert current == 1.0
            previous = current
        assert widget.zoom() == 1.0
        widget.wheelEvent(_wheel_event(widget, 240))
        assert widget.zoom() > 1.0
        QtTest.QTest.mouseDClick(
            widget, QtCore.Qt.MouseButton.LeftButton
        )
        qapp.processEvents()
        assert widget.zoom() == 1.0
        centered = widget.image_rect()
        available = QtCore.QRectF(widget.rect()).adjusted(
            big_preview.PREVIEW_MARGIN,
            big_preview.PREVIEW_MARGIN,
            -big_preview.PREVIEW_MARGIN,
            -big_preview.PREVIEW_MARGIN,
        )
        assert abs(centered.center().x() - available.center().x()) < 1.5
        assert abs(centered.center().y() - available.center().y()) < 1.5
    finally:
        widget.deleteLater()

def has_badge_color(image):
    """Return True when the image carries the red deletion badge."""

    expected = big_preview.MARK_BADGE_COLOR
    start = max(0, int(big_preview.PREVIEW_MARGIN))
    for x_pos in range(start, min(image.width(), start + 260)):
        for y_pos in range(start, min(image.height(), start + 40)):
            color = image.pixelColor(x_pos, y_pos)
            if (
                abs(color.red() - expected[0]) < 40
                and abs(color.green() - expected[1]) < 40
                and abs(color.blue() - expected[2]) < 40
            ):
                return True
    return False


def test_marked_badge_is_painted_and_reset(qapp, ca_work):
    path = write_picture(os.path.join(ca_work, "marked.png"))
    widget = big_preview.BigPreviewWidget()
    try:
        widget.resize(400, 300)
        assert widget.marked() is False
        widget.set_sample("s1", path, None, 400, 300)
        assert wait_until(widget.has_image)
        assert has_badge_color(widget.grab().toImage()) is False
        widget.set_marked(True)
        assert widget.marked() is True
        assert has_badge_color(widget.grab().toImage()) is True
        widget.set_marked(False)
        assert widget.marked() is False
        assert has_badge_color(widget.grab().toImage()) is False
        widget.set_marked(True)
        widget.set_sample("s2", path, None, 400, 300)
        assert wait_until(widget.has_image)
        assert widget.marked() is True
        assert has_badge_color(widget.grab().toImage()) is True
        widget.clear()
        assert widget.marked() is False
        assert widget.has_image() is False
        assert has_badge_color(widget.grab().toImage()) is False
        for name in (
            "MARK_BADGE_COLOR",
            "MARK_BADGE_TEXT",
            "MARK_BADGE_TEXT_COLOR",
            "MARK_BADGE_PADDING",
        ):
            assert name in big_preview.__all__
    finally:
        widget.deleteLater()

