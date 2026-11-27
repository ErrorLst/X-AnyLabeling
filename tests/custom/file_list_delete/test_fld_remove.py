"""Moving one file list row and keeping the widget in sync."""

from __future__ import annotations

import os
import os.path as osp
import shutil

import pytest

from conftest import FakeWidget, write_image, write_label

from anylabeling.custom.file_list_delete import core, installer


@pytest.fixture
def shown_warnings(monkeypatch):
    """Collect the warnings the controller pops up."""

    calls = []
    monkeypatch.setattr(
        installer.QtWidgets.QMessageBox,
        "warning",
        lambda parent, title, text: calls.append((title, text)),
    )
    return calls


def _widget(work_dir, names, current_index=None, output_dir=None):
    paths = [write_image(work_dir, name) for name in names]
    current = None if current_index is None else paths[current_index]
    return FakeWidget(paths, current=current, output_dir=output_dir), paths


def test_removing_another_row_keeps_the_file_on_the_canvas(work_dir):
    widget, paths = _widget(work_dir, ["a.jpg", "b.jpg", "c.jpg"], 1)
    controller = installer.install_file_list_delete(widget)

    assert controller.remove(paths[2]) is True

    assert widget.paths() == paths[:2]
    assert widget.filename == paths[1]
    assert widget.loaded == []
    assert widget.reset_calls == 0
    assert widget.browse_updates == 1


def test_removing_the_current_row_loads_the_next_one(work_dir):
    widget, paths = _widget(work_dir, ["a.jpg", "b.jpg", "c.jpg"], 1)
    controller = installer.install_file_list_delete(widget)

    assert controller.remove(paths[1]) is True

    assert widget.paths() == [paths[0], paths[2]]
    assert widget.reset_calls == 1
    assert widget.loaded == [paths[2]]
    assert widget.filename == paths[2]


def test_removing_the_last_row_loads_the_previous_one(work_dir):
    widget, paths = _widget(work_dir, ["a.jpg", "b.jpg"], 1)
    controller = installer.install_file_list_delete(widget)

    assert controller.remove(paths[1]) is True

    assert widget.loaded == [paths[0]]
    assert widget.filename == paths[0]


def test_removing_the_only_row_resets_the_widget(work_dir):
    widget, paths = _widget(work_dir, ["a.jpg"], 0)
    controller = installer.install_file_list_delete(widget)

    assert controller.remove(paths[0]) is True

    assert widget.paths() == []
    assert widget.loaded == []
    assert widget.reset_calls == 1
    assert widget.toggled == [False]
    assert widget.fn_to_index == {}


def test_the_row_map_is_rebuilt_after_the_removal(work_dir):
    widget, paths = _widget(work_dir, ["a.jpg", "b.jpg", "c.jpg"], 0)
    controller = installer.install_file_list_delete(widget)

    controller.remove(paths[1])

    assert widget.fn_to_index == {paths[0]: 0, paths[2]: 1}


def test_a_cancelled_unsaved_question_moves_nothing(work_dir):
    widget, paths = _widget(work_dir, ["a.jpg", "b.jpg"], 0)
    widget.dirty = True
    widget.answer = False
    controller = installer.install_file_list_delete(widget)

    assert controller.remove(paths[0]) is False

    assert osp.isfile(paths[0])
    assert widget.paths() == paths
    assert widget.loaded == []
    assert widget.reset_calls == 0


def test_the_keep_previous_mode_refuses_to_move(work_dir, shown_warnings):
    widget, paths = _widget(work_dir, ["a.jpg", "b.jpg"], 0)
    widget._config["keep_prev"] = True
    controller = installer.install_file_list_delete(widget)

    assert controller.remove(paths[0]) is False

    assert osp.isfile(paths[0])
    assert widget.paths() == paths
    assert len(shown_warnings) == 1
    assert "保留上一张标注" in shown_warnings[0][1]


def test_a_missing_image_is_reported_and_the_list_is_kept(
    work_dir, shown_warnings
):
    image = osp.join(work_dir, "gone.jpg")
    widget = FakeWidget([image])
    controller = installer.install_file_list_delete(widget)

    assert controller.remove(image) is False

    assert widget.paths() == [image]
    assert len(shown_warnings) == 1
    assert "已不存在" in shown_warnings[0][1]


def test_the_status_bar_shows_the_trash_folder(work_dir):
    widget, paths = _widget(work_dir, ["a.jpg", "b.jpg"], 0)
    controller = installer.install_file_list_delete(widget)

    controller.remove(paths[0])

    assert len(widget.messages) == 1
    message, delay = widget.messages[0]
    assert message.startswith("已移入临时目录：")
    assert osp.isdir(message.split("：", 1)[1])
    assert delay == installer.STATUS_DELAY


def test_a_label_file_of_the_annotation_folder_moves(work_dir):
    labels = osp.join(work_dir, "labels")
    os.makedirs(labels)
    widget, paths = _widget(work_dir, ["a.jpg"], 0, output_dir=labels)
    label = write_label(osp.join(labels, "a.jpg"))
    sibling = write_label(paths[0])
    controller = installer.install_file_list_delete(widget)

    controller.remove(paths[0])

    assert not osp.exists(label)
    assert osp.isfile(sibling)


def test_the_label_file_of_the_open_json_wins(work_dir):
    widget, paths = _widget(work_dir, ["a.jpg"], 0)
    alias = osp.join(work_dir, "renamed.json")
    with open(alias, "w", encoding="utf-8") as handle:
        handle.write("{}")
    widget.label_override = alias
    controller = installer.install_file_list_delete(widget)

    controller.remove(paths[0])

    assert not osp.exists(alias)
    assert not osp.isfile(osp.splitext(paths[0])[0] + ".json")


def test_a_half_moved_pair_is_reported(work_dir, shown_warnings, monkeypatch):
    widget, paths = _widget(work_dir, ["a.jpg"], 0)
    label = write_label(paths[0])

    original_move = shutil.move

    def _broken_move(source, target):
        if str(source).lower().endswith(".json"):
            raise OSError("locked")
        return original_move(source, target)

    monkeypatch.setattr(core.shutil, "move", _broken_move)
    controller = installer.install_file_list_delete(widget)

    assert controller.remove(paths[0]) is True

    assert not osp.exists(paths[0])
    assert osp.isfile(label)
    assert len(shown_warnings) == 1
    assert "标签文件移动失败" in shown_warnings[0][1]
    assert widget.messages[0][0].startswith("已移入临时目录（部分失败）")


def test_a_row_that_is_not_in_the_list_still_moves(work_dir):
    widget, _paths = _widget(work_dir, ["b.jpg"])
    image = write_image(work_dir, "a.jpg")
    widget.filename = image
    controller = installer.install_file_list_delete(widget)

    assert controller.remove(image) is True

    assert not osp.exists(image)
    assert widget.paths() == [osp.join(work_dir, "b.jpg")]
    assert widget.reset_calls == 1
    assert widget.loaded == [osp.join(work_dir, "b.jpg")]

