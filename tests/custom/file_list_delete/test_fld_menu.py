"""The context menu entry of the file list delete feature."""

from __future__ import annotations

import os.path as osp

from PyQt6 import QtWidgets

from conftest import FakeWidget, write_image, write_label

from anylabeling.custom.file_list_delete import installer


def test_install_is_idempotent():
    widget = FakeWidget()

    first = installer.install_file_list_delete(widget)
    second = installer.install_file_list_delete(widget)

    assert first is second
    assert widget._file_list_delete_controller is first


def test_append_puts_the_entry_behind_a_separator():
    image = osp.join("C:", "data", "front.jpg")
    widget = FakeWidget(files=[image])
    menu = QtWidgets.QMenu()
    copy_name = menu.addAction("Copy File Name")
    copy_path = menu.addAction("Copy File Path")

    action = installer.append_delete_action(widget, menu, image)

    actions = menu.actions()
    assert actions[:2] == [copy_name, copy_path]
    assert actions[2].isSeparator()
    assert actions[3] is action
    assert action.text() == installer.ACTION_TEXT
    assert action.toolTip() == installer.ACTION_TIP


def test_click_queues_the_removal_and_runs_it_later(work_dir):
    image = write_image(work_dir, "front.jpg")
    write_label(image)
    widget = FakeWidget(files=[image], current=image)
    menu = QtWidgets.QMenu()
    action = installer.append_delete_action(widget, menu, image)

    action.trigger()

    assert len(widget.queued) == 1
    assert widget.paths() == [image]
    widget.queued[0]()

    assert not osp.exists(image)
    assert widget.paths() == []
    assert widget.reset_calls == 1


def test_removal_falls_back_to_the_event_loop(monkeypatch):
    image = osp.join("C:", "data", "front.jpg")
    widget = FakeWidget(files=[image])
    widget.queue_event = None
    fired = []
    monkeypatch.setattr(
        installer.QtCore.QTimer,
        "singleShot",
        lambda _ms, callback: fired.append(callback),
    )
    controller = installer.install_file_list_delete(widget)

    controller.request(image)

    assert len(fired) == 1
