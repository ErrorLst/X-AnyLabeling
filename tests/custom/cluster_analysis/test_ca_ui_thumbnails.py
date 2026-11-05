"""Tests of the thumbnail loader, the thumbnail cells and the grid.

Every widget is built offscreen; the scratch directory of the ca_work
fixture is the only directory the tests write to.
"""

import os
import time

from PIL import Image, ImageDraw
from PyQt6 import QtCore, QtGui, QtTest, QtWidgets

from anylabeling.custom.cluster_analysis.ui import thumbnails as th


def wait_until(condition, timeout_ms=5000):
    """Process events until a condition holds or the timeout expires."""

    deadline = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < deadline:
        if condition():
            return True
        QtTest.QTest.qWait(10)
    return condition()


def write_split_image(path, size=(80, 60), split=50):
    """Write one left red / right blue RGB picture and return its path."""

    width, height = size
    picture = Image.new("RGB", (width, height), (220, 30, 30))
    for x_pos in range(split, width):
        for y_pos in range(height):
            picture.putpixel((x_pos, y_pos), (30, 30, 220))
    picture.save(path)
    return path


def write_solid_image(path, color, size=(64, 48)):
    """Write one solid RGB picture and return its path."""

    Image.new("RGB", size, color).save(path)
    return path


def write_patch_image(path, size=(400, 300), patches=None):
    """Write one gray picture with bright patches and return its path."""

    picture = Image.new("RGB", tuple(size), (110, 110, 110))
    draw = ImageDraw.Draw(picture)
    for box, color in patches or [DEFAULT_PATCH]:
        draw.rectangle(
            [box[0], box[1], box[2], box[3]], fill=color
        )
    picture.save(path)
    return path


DEFAULT_PATCH = ((180, 130, 220, 170), (235, 235, 235))


def pixel_color(image, x_pos, y_pos):
    """Return one pixel of a QImage as a QColor."""

    return image.pixelColor(int(x_pos), int(y_pos))


def center_color(image):
    """Return the center pixel of a QImage as a QColor."""

    return pixel_color(
        image, image.width() // 2, image.height() // 2
    )


def collect_ready(loader):
    """Connect one collector to the image_ready signal of a loader."""

    seen = []
    loader.image_ready.connect(
        lambda token, path, image: seen.append(
            (token, path, image)
        )
    )
    return seen


def test_loader_decodes_and_caches(qapp, ca_work):
    path = write_solid_image(
        os.path.join(ca_work, "solid.png"), (200, 40, 40)
    )
    loader = th.ThumbnailLoader(cache_limit=4)
    try:
        seen = collect_ready(loader)
        token = loader.request(path)
        assert token > 0
        assert wait_until(lambda: len(seen) == 1)
        assert seen[0][0] == token
        assert seen[0][1] == path
        image = seen[0][2]
        assert isinstance(image, QtGui.QImage)
        assert image.isNull() is False
        assert image.width() <= th.THUMB_SIZE[0]
        assert image.height() <= th.THUMB_SIZE[1]
        assert loader.cached_image(path) is not None
        before = len(seen)
        loader.request(path)
        assert len(seen) == before + 1
        assert loader.cache_size() == 1
        loader.clear_cache()
        assert loader.cache_size() == 0
    finally:
        loader.shutdown()
        loader.deleteLater()


def test_loader_missing_file_returns_none(qapp, ca_work):
    path = os.path.join(ca_work, "missing.png")
    loader = th.ThumbnailLoader()
    try:
        seen = collect_ready(loader)
        token = loader.request(path)
        assert wait_until(lambda: len(seen) == 1)
        assert seen[0] == (token, path, None)
        loader.shutdown()
        second = loader.request(path)
        assert second > token
        QtTest.QTest.qWait(50)
        assert len(seen) == 1
    finally:
        loader.deleteLater()


def test_loader_crops_context_around_the_target_box(qapp, ca_work):
    path = write_patch_image(
        os.path.join(ca_work, "patch.png"), size=(400, 300)
    )
    loader = th.ThumbnailLoader()
    try:
        seen = collect_ready(loader)
        crop = (180.0, 130.0, 220.0, 170.0)
        loader.request(path)
        assert wait_until(lambda: len(seen) == 1)
        whole = seen[0][2]
        assert whole.isNull() is False
        assert (whole.width(), whole.height()) == (160, 120)
        whole_center = center_color(whole)
        assert whole_center.red() > 180
        before = len(seen)
        loader.request(path, crop)
        assert wait_until(lambda: len(seen) == before + 1)
        context = seen[-1][2]
        assert context.isNull() is False
        # a 2x80 px square context is scaled up to fill the box
        assert (context.width(), context.height()) == (160, 160)
        target = center_color(context)
        assert target.red() > 180 and target.green() > 180
        corner = pixel_color(context, 1, 1)
        assert corner.red() < 170 and corner.green() < 170
        assert loader.cached_image(path, crop) is not None
        assert loader.cached_image(path) is not None
        assert loader.cache_size() == 2
    finally:
        loader.shutdown()
        loader.deleteLater()


def test_loader_draws_the_target_box_with_a_margin(qapp, ca_work):
    path = write_patch_image(
        os.path.join(ca_work, "draw.png"), size=(400, 300)
    )
    loader = th.ThumbnailLoader()
    try:
        seen = collect_ready(loader)
        loader.request(path, (180.0, 130.0, 220.0, 170.0))
        assert wait_until(lambda: len(seen) == 1)
        image = seen[-1][2]
        assert (image.width(), image.height()) == (160, 160)
        expected = th.BBOX_COLOR
        found = False
        # the annotated box edge maps to x=40, minus the 5 px margin
        for x_pos in range(30, 44):
            for y_pos in range(70, 92):
                color = pixel_color(image, x_pos, y_pos)
                close = (
                    abs(color.red() - expected[0]) < 40
                    and abs(color.green() - expected[1]) < 40
                    and abs(color.blue() - expected[2]) < 40
                )
                if close:
                    found = True
        assert found
        assert th.BBOX_MARGIN_PX == 5
        assert th.PREVIEW_CONTEXT_SCALE == 2.0
    finally:
        loader.shutdown()
        loader.deleteLater()


def test_loader_caches_different_crops_separately(qapp, ca_work):
    path = write_patch_image(
        os.path.join(ca_work, "two.png"),
        size=(600, 300),
        patches=[
            ((60, 120, 100, 180), (230, 30, 30)),
            ((500, 120, 540, 180), (30, 30, 230)),
        ],
    )
    left = (60.0, 120.0, 100.0, 180.0)
    right = (500.0, 120.0, 540.0, 180.0)
    loader = th.ThumbnailLoader()
    try:
        seen = collect_ready(loader)
        loader.request(path, left)
        assert wait_until(lambda: len(seen) == 1)
        loader.request(path, right)
        assert wait_until(lambda: len(seen) == 2)
        assert loader.cache_size() == 2
        left_image = loader.cached_image(path, left)
        right_image = loader.cached_image(path, right)
        assert left_image is not None
        assert right_image is not None
        assert center_color(left_image).red() > 150
        assert center_color(right_image).blue() > 150
        assert loader.cached_image(path, (0.0, 0.0, 600.0, 300.0)) is (
            None
        )
    finally:
        loader.shutdown()
        loader.deleteLater()


def test_loader_invalid_crops_fall_back_to_the_whole_image(
    qapp, ca_work
):
    path = write_split_image(
        os.path.join(ca_work, "split.png"), size=(80, 60), split=50
    )
    invalid_crops = (
        None,
        (0.0, 0.0, 0.0, 0.0),
        (50.0, 0.0, 40.0, 60.0),
        "not-a-box",
        (float("nan"), 0.0, 10.0, 10.0),
    )
    loader = th.ThumbnailLoader()
    try:
        seen = collect_ready(loader)
        for crop in invalid_crops:
            before = len(seen)
            loader.request(path, crop)
            assert wait_until(lambda: len(seen) > before), crop
            image = seen[-1][2]
            assert image is not None, crop
            assert image.isNull() is False, crop
            assert (image.width(), image.height()) == (80, 60), crop
        # every unusable box normalizes to the whole image cache entry
        assert loader.cache_size() == 1
        # a well formed box outside the picture is decoded as the whole
        # picture but stays its own cache entry (the size is not known
        # before the decode)
        outside = (1000.0, 1000.0, 2000.0, 2000.0)
        before = len(seen)
        loader.request(path, outside)
        assert wait_until(lambda: len(seen) > before)
        image = seen[-1][2]
        assert image is not None
        assert (image.width(), image.height()) == (80, 60)
        assert loader.cache_size() == 2
        assert loader.cached_image(path, outside) is not None
    finally:
        loader.shutdown()
        loader.deleteLater()


def test_loader_shutdown_keeps_tokens_increasing(qapp, ca_work):
    path = write_solid_image(
        os.path.join(ca_work, "solid.png"), (10, 120, 10)
    )
    loader = th.ThumbnailLoader()
    try:
        seen = collect_ready(loader)
        loader.shutdown()
        first = loader.request(path)
        second = loader.request(path, (0.0, 0.0, 5.0, 5.0))
        assert first > 0
        assert second > first
        QtTest.QTest.qWait(100)
        assert seen == []
    finally:
        loader.deleteLater()


def test_grid_pagination_and_load_more(qapp):
    grid = th.ThumbnailGrid()
    try:
        items = [
            th.ThumbnailItem(
                "sample-{}".format(index),
                "",
                "caption {}".format(index),
            )
            for index in range(520)
        ]
        grid.set_items(items)
        assert grid.total_count() == 520
        assert grid.shown_count() == th.PAGE_SIZE
        assert len(grid.thumbnail_cells()) == th.PAGE_SIZE
        assert grid.load_more_button.isHidden() is False
        assert grid.load_more_button.text() == (
            th.LOAD_MORE_TEXT.format(shown=500, total=520)
        )
        assert grid.empty_label.isHidden() is True
        assert grid.scroll_area.isHidden() is False
        grid.load_more_button.click()
        assert grid.shown_count() == 520
        assert len(grid.thumbnail_cells()) == 520
        assert grid.load_more_button.isHidden() is True
        assert grid.sample_ids()[:2] == ["sample-0", "sample-1"]
    finally:
        grid.deleteLater()


def test_grid_short_list_has_no_load_more_button(qapp):
    grid = th.ThumbnailGrid()
    try:
        grid.set_items(
            [
                th.ThumbnailItem("a", "", "cap a"),
                th.ThumbnailItem("b", "", "cap b"),
            ]
        )
        assert grid.total_count() == 2
        assert grid.shown_count() == 2
        assert grid.load_more_button.isHidden() is True
        assert len(grid.thumbnail_cells()) == 2
    finally:
        grid.deleteLater()


def test_grid_accepts_items_and_tuples(qapp):
    grid = th.ThumbnailGrid()
    try:
        grid.set_items(
            [
                ("a", "", "cap a"),
                ("b", "", "cap b", None),
                ("c", "", "cap c", (1.0, 2.0, 30.0, 40.0)),
                th.ThumbnailItem("d", "", "cap d"),
                ("e", "", "cap e", "not-a-box"),
            ]
        )
        assert grid.sample_ids() == ["a", "b", "c", "d", "e"]
        assert len(grid.thumbnail_cells()) == 5
        captions = [
            cell.caption_text() for cell in grid.thumbnail_cells()
        ]
        assert captions == [
            "cap a",
            "cap b",
            "cap c",
            "cap d",
            "cap e",
        ]
        items = grid._items
        assert items[2].crop == (1.0, 2.0, 30.0, 40.0)
        assert items[1].crop is None
        assert items[4].crop is None
    finally:
        grid.deleteLater()


def test_grid_empty_state_and_clear(qapp):
    grid = th.ThumbnailGrid()
    try:
        assert grid.total_count() == 0
        assert grid.shown_count() == 0
        assert grid.empty_label.isHidden() is False
        assert grid.scroll_area.isHidden() is True
        assert grid.load_more_button.isHidden() is True
        assert grid.current_sample_id() is None
        assert grid.current_image_path() == ""
        grid.set_items([])
        assert grid.empty_label.isHidden() is False
        assert grid.scroll_area.isHidden() is True
        grid.set_items(
            [
                th.ThumbnailItem("a", "", "cap a"),
                th.ThumbnailItem("b", "", "cap b"),
            ]
        )
        assert grid.empty_label.isHidden() is True
        assert grid.scroll_area.isHidden() is False
        grid.clear()
        assert grid.total_count() == 0
        assert grid.shown_count() == 0
        assert len(grid.thumbnail_cells()) == 0
        assert grid.empty_label.isHidden() is False
        assert grid.scroll_area.isHidden() is True
        assert grid.current_sample_id() is None
    finally:
        grid.deleteLater()


def test_cell_caption_is_elided_to_one_line(qapp):
    long_caption = (
        "一个非常非常长的样本标题" * 8
    )
    grid = th.ThumbnailGrid()
    try:
        grid.set_items(
            [th.ThumbnailItem("a", "", long_caption)]
        )
        cell = grid.thumbnail_cells()[0]
        assert cell.caption_text() == long_caption
        shown = cell.caption_label.text()
        assert shown != long_caption
        assert shown.endswith("…")
        assert cell.caption_label.height() == (
            th.CAPTION_HEIGHT
        )
        assert cell.caption_label.wordWrap() is False
    finally:
        grid.deleteLater()


def test_grid_single_click_selects(qapp):
    grid = th.ThumbnailGrid()
    try:
        grid.resize(760, 520)
        grid.show()
        qapp.processEvents()
        grid.set_items(
            [
                th.ThumbnailItem("a", "", "cap a"),
                th.ThumbnailItem("b", "", "cap b"),
                th.ThumbnailItem("c", "", "cap c"),
            ]
        )
        qapp.processEvents()
        cells = grid.thumbnail_cells()
        selected = []
        grid.selection_changed.connect(selected.append)
        QtTest.QTest.mouseClick(
            cells[1], QtCore.Qt.MouseButton.LeftButton
        )
        qapp.processEvents()
        assert selected == ["b"]
        assert grid.current_sample_id() == "b"
        assert grid.current_image_path() == ""
        assert cells[1].is_selected() is True
        assert cells[0].is_selected() is False
        assert grid.select_sample("c") is True
        assert grid.current_sample_id() == "c"
        assert cells[2].is_selected() is True
        assert cells[1].is_selected() is False
        assert grid.select_sample("missing") is False
        assert grid.current_sample_id() == "c"
    finally:
        grid.deleteLater()


def test_grid_double_click_and_enter_activate(qapp):
    grid = th.ThumbnailGrid()
    try:
        grid.resize(760, 520)
        grid.show()
        qapp.processEvents()
        grid.set_items(
            [
                th.ThumbnailItem("a", "", "cap a"),
                th.ThumbnailItem("b", "", "cap b"),
                th.ThumbnailItem("c", "", "cap c"),
            ]
        )
        qapp.processEvents()
        cells = grid.thumbnail_cells()
        activated = []
        grid.activated.connect(activated.append)
        QtTest.QTest.mouseDClick(
            cells[0], QtCore.Qt.MouseButton.LeftButton
        )
        qapp.processEvents()
        assert activated == ["a"]
        assert grid.current_sample_id() == "a"
        cells[2].setFocus()
        qapp.processEvents()
        QtTest.QTest.keyClick(
            cells[2], QtCore.Qt.Key.Key_Return
        )
        qapp.processEvents()
        assert activated == ["a", "c"]
        assert grid.current_sample_id() == "c"
    finally:
        grid.deleteLater()


def test_grid_layout_cells_do_not_overlap(qapp):
    grid = th.ThumbnailGrid()
    try:
        grid.resize(760, 520)
        grid.show()
        qapp.processEvents()
        grid.set_items(
            [
                th.ThumbnailItem(
                    str(index), "", "caption {}".format(index)
                )
                for index in range(20)
            ]
        )
        qapp.processEvents()
        cells = grid.thumbnail_cells()
        assert len(cells) == 20
        expected = QtCore.QSize(th.CELL_WIDTH, th.CELL_HEIGHT)
        for cell in cells:
            assert cell.size() == expected
            assert cell.image_label.size() == (
                QtCore.QSize(*th.ICON_SIZE)
            )
            assert cell.image_label.geometry().intersects(
                cell.caption_label.geometry()
            ) is False
            assert (
                cell.image_label.geometry().bottom()
                < cell.caption_label.geometry().top()
            )
        geometries = [cell.geometry() for cell in cells]
        for index, first in enumerate(geometries):
            for second in geometries[index + 1:]:
                assert first.intersects(second) is False
        grid.resize(1200, 640)
        qapp.processEvents()
        geometries = [
            cell.geometry() for cell in grid.thumbnail_cells()
        ]
        for index, first in enumerate(geometries):
            for second in geometries[index + 1:]:
                assert first.intersects(second) is False
        grid.resize(420, 300)
        qapp.processEvents()
        widths = set()
        geometries = [
            cell.geometry() for cell in grid.thumbnail_cells()
        ]
        for index, first in enumerate(geometries):
            widths.add(first.width())
            assert first.right() <= grid._container.width()
            for second in geometries[index + 1:]:
                assert first.intersects(second) is False
        assert widths == {th.CELL_WIDTH}
    finally:
        grid.deleteLater()


def test_grid_refresh_ignores_stale_tokens(qapp):
    grid = th.ThumbnailGrid()
    try:
        grid.resize(760, 520)
        grid.show()
        qapp.processEvents()
        grid.set_items(
            [
                th.ThumbnailItem("a1", "", "old 1"),
                th.ThumbnailItem("a2", "", "old 2"),
            ]
        )
        qapp.processEvents()
        assert grid.select_sample("a1") is True
        old_tokens = list(grid._sample_by_token.keys())
        old_cells = list(grid.thumbnail_cells())
        assert len(old_tokens) == 2
        grid.set_items(
            [
                th.ThumbnailItem("b1", "", "new 1"),
                th.ThumbnailItem("b2", "", "new 2"),
                th.ThumbnailItem("b3", "", "new 3"),
            ]
        )
        qapp.processEvents()
        assert grid.total_count() == 3
        new_cells = grid.thumbnail_cells()
        assert len(new_cells) == 3
        assert grid.current_sample_id() is None
        assert old_tokens[0] not in grid._sample_by_token
        assert old_tokens[1] not in grid._sample_by_token
        for cell in old_cells:
            assert cell not in new_cells
        stale = QtGui.QImage(
            4, 4, QtGui.QImage.Format.Format_RGB32
        )
        stale.fill(QtGui.QColor("#ff0000"))
        grid._on_image_ready(old_tokens[0], "/stale.png", stale)
        grid._on_image_ready(old_tokens[1], "/stale.png", None)
        qapp.processEvents()
        for cell in new_cells:
            assert cell.image_pixmap() is None
        geometries = [cell.geometry() for cell in new_cells]
        for index, first in enumerate(geometries):
            for second in geometries[index + 1:]:
                assert first.intersects(second) is False
    finally:
        grid.deleteLater()


def test_shared_loader_between_two_grids(qapp, ca_work):
    red_path = write_solid_image(
        os.path.join(ca_work, "red.png"), (230, 20, 20)
    )
    blue_path = write_solid_image(
        os.path.join(ca_work, "blue.png"), (20, 20, 230)
    )
    loader = th.ThumbnailLoader()
    first = th.ThumbnailGrid(loader=loader)
    second = th.ThumbnailGrid(loader=loader)
    try:
        first.resize(400, 300)
        second.resize(400, 300)
        first.show()
        second.show()
        qapp.processEvents()
        first.set_items(
            [th.ThumbnailItem("red", red_path, "red")]
        )
        second.set_items(
            [th.ThumbnailItem("blue", blue_path, "blue")]
        )
        assert wait_until(
            lambda: first.thumbnail_cells()[0].image_pixmap()
            is not None
            and second.thumbnail_cells()[0].image_pixmap() is not None
        )
        first_image = first.thumbnail_cells()[0].image_pixmap()
        second_image = second.thumbnail_cells()[0].image_pixmap()
        red_color = center_color(first_image.toImage())
        blue_color = center_color(second_image.toImage())
        assert red_color.red() > 150
        assert blue_color.blue() > 150
        assert loader.cache_size() >= 2
        first.clear()
        qapp.processEvents()
        assert first.total_count() == 0
        assert len(first.thumbnail_cells()) == 0
        assert len(second.thumbnail_cells()) == 1
        assert (
            second.thumbnail_cells()[0].image_pixmap() is not None
        )
        first.release_loader()
        second.release_loader()
        assert loader._shutdown is False
    finally:
        first.deleteLater()
        second.deleteLater()
        loader.shutdown()
        loader.deleteLater()


def test_own_loader_is_released_by_the_grid(qapp):
    grid = th.ThumbnailGrid()
    try:
        inner = grid._loader
        assert inner._shutdown is False
        grid.release_loader()
        assert inner._shutdown is True
    finally:
        grid.deleteLater()


def test_grid_read_failure_shows_the_placeholder(qapp, ca_work):
    path = os.path.join(ca_work, "missing.png")
    grid = th.ThumbnailGrid()
    try:
        grid.resize(760, 520)
        grid.show()
        qapp.processEvents()
        grid.set_items(
            [th.ThumbnailItem("bad", path, "bad")]
        )
        cell = grid.thumbnail_cells()[0]
        assert wait_until(
            lambda: th.READ_FAILED_TEXT
            in cell.image_label.text()
        )
        assert cell.image_pixmap() is None
        assert path in cell.image_label.toolTip()
        assert wait_until(
            lambda: grid.thumbnail_cells()[0] is cell
        )
    finally:
        grid.deleteLater()

def test_marked_item_builds_the_overlay_at_once(qapp):
    cell = th.ThumbnailCell(
        th.ThumbnailItem(
            "marked", "/tmp/marked.png", "cap", None, True
        )
    )
    try:
        assert cell.is_marked() is True
        assert cell.mark_label.parent() is cell.image_label
        assert cell.mark_label.isHidden() is False
        assert cell.mark_label.text() == th.MARK_TEXT
        assert cell.mark_label.geometry() == QtCore.QRect(
            0, 0, th.ICON_SIZE[0], th.ICON_SIZE[1]
        )
        assert cell.caption_label.styleSheet() == "color: {};".format(
            th.MARK_CAPTION_COLOR
        )
        assert cell.image_label.toolTip() == th.MARK_TOOLTIP
        for name in (
            "MARK_TEXT",
            "MARK_CAPTION_COLOR",
            "MARK_OVERLAY_STYLE",
            "MARK_TOOLTIP",
        ):
            assert name in th.__all__
    finally:
        cell.deleteLater()


def test_set_marked_toggles_and_restores_the_cell(qapp):
    cell = th.ThumbnailCell(
        th.ThumbnailItem("plain", "/tmp/plain.png", "cap")
    )
    try:
        assert cell.is_marked() is False
        assert cell.mark_label.isHidden() is True
        assert cell.image_label.toolTip() == "/tmp/plain.png"
        assert cell.caption_label.styleSheet() == "color: {};".format(
            th.CAPTION_COLOR
        )
        cell.set_marked(True)
        assert cell.is_marked() is True
        assert cell.mark_label.isHidden() is False
        assert cell.caption_label.styleSheet() == "color: {};".format(
            th.MARK_CAPTION_COLOR
        )
        assert cell.image_label.toolTip() == th.MARK_TOOLTIP
        cell.set_marked(False)
        assert cell.is_marked() is False
        assert cell.mark_label.isHidden() is True
        assert cell.caption_label.styleSheet() == "color: {};".format(
            th.CAPTION_COLOR
        )
        assert cell.image_label.toolTip() == "/tmp/plain.png"
    finally:
        cell.deleteLater()


def test_grid_refresh_marks_updates_cells_and_items(qapp):
    grid = th.ThumbnailGrid()
    try:
        items = [
            th.ThumbnailItem(str(index), "", "cap")
            for index in range(th.PAGE_SIZE + 1)
        ]
        grid.set_items(items)
        assert grid.shown_count() == th.PAGE_SIZE
        assert grid.refresh_marks(lambda sid: sid in {"0", "1"}) == 2
        cells = grid.thumbnail_cells()
        assert cells[0].is_marked() is True
        assert cells[1].is_marked() is True
        assert cells[2].is_marked() is False
        assert grid._items[0].marked is True
        assert grid._items[2].marked is False
        last = str(th.PAGE_SIZE)
        assert grid.refresh_marks(lambda sid: sid == last) == 1
        assert cells[0].is_marked() is False
        assert cells[0].caption_label.styleSheet() == (
            "color: {};".format(th.CAPTION_COLOR)
        )
        assert grid._items[0].marked is False
        grid.show_more()
        assert grid.shown_count() == th.PAGE_SIZE + 1
        new_cells = grid.thumbnail_cells()
        assert len(new_cells) == th.PAGE_SIZE + 1
        assert new_cells[-1].is_marked() is True
        assert grid._items[-1].marked is True
    finally:
        grid.deleteLater()


def test_cell_context_menu_is_forwarded_to_the_grid(qapp):
    grid = th.ThumbnailGrid()
    try:
        grid.set_items([th.ThumbnailItem("a", "", "cap a")])
        received = []
        grid.context_menu_requested.connect(
            lambda sample_id, position: received.append(
                (sample_id, position)
            )
        )
        cell = grid.thumbnail_cells()[0]
        native = QtCore.QPoint(50, 60)
        event = QtGui.QContextMenuEvent(
            QtGui.QContextMenuEvent.Reason.Mouse,
            QtCore.QPoint(5, 5),
            native,
        )
        cell.contextMenuEvent(event)
        assert received == [("a", native)]
        assert event.isAccepted() is True
    finally:
        grid.deleteLater()


def test_left_click_selects_but_right_click_does_not(qapp):
    grid = th.ThumbnailGrid()
    try:
        grid.set_items(
            [
                th.ThumbnailItem("a", "", "cap a"),
                th.ThumbnailItem("b", "", "cap b"),
            ]
        )
        cells = grid.thumbnail_cells()
        clicks = []
        cells[0].clicked.connect(clicks.append)
        cells[0].mousePressEvent(
            mouse_press_event(cells[0], QtCore.Qt.MouseButton.LeftButton)
        )
        assert clicks == ["a"]
        assert grid.current_sample_id() == "a"
        cells[0].mousePressEvent(
            mouse_press_event(
                cells[0], QtCore.Qt.MouseButton.RightButton
            )
        )
        assert clicks == ["a"]
        assert grid.current_sample_id() == "a"
    finally:
        grid.deleteLater()


def mouse_press_event(widget, button):
    """Build one mouse press event in the top left of the widget."""

    position = QtCore.QPointF(5.0, 5.0)
    return QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseButtonPress,
        position,
        QtCore.QPointF(widget.mapToGlobal(position.toPoint())),
        button,
        button,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )

