"""Tests of the open-in-main-window bridge."""

from types import SimpleNamespace

from anylabeling.custom.cluster_analysis import bridge


def test_opens_image_when_clean():
    opened = []
    widget = SimpleNamespace(
        output_dir="",
        dirty=False,
        load_file=lambda path: opened.append(path),
    )
    assert bridge.open_in_main_window(widget, "D:/data/a.jpg") is True
    assert opened == ["D:/data/a.jpg"]


def test_skips_when_dirty():
    messages = []
    widget = SimpleNamespace(
        output_dir="",
        dirty=True,
        load_file=lambda path: messages.append("loaded"),
    )
    assert (
        bridge.open_in_main_window(widget, "D:/a.jpg", messages.append)
        is False
    )
    assert "loaded" not in messages
    assert messages and "未保存" in messages[-1]


def test_skips_when_output_dir_is_set():
    messages = []
    widget = SimpleNamespace(
        output_dir="D:/out",
        dirty=False,
        load_file=lambda path: messages.append("loaded"),
    )
    assert (
        bridge.open_in_main_window(widget, "D:/a.jpg", messages.append)
        is False
    )
    assert "输出目录" in messages[-1]


def test_missing_widget_and_path_are_reported():
    messages = []
    assert (
        bridge.open_in_main_window(None, "D:/a.jpg", messages.append)
        is False
    )
    widget = SimpleNamespace()
    assert bridge.open_in_main_window(widget, "", messages.append) is False


def test_loader_exception_is_reported():
    messages = []

    def boom(_path):
        raise RuntimeError("no such image")

    widget = SimpleNamespace(output_dir="", dirty=False, load_file=boom)
    assert (
        bridge.open_in_main_window(widget, "D:/a.jpg", messages.append)
        is False
    )
    assert "打开图片失败" in messages[-1]
