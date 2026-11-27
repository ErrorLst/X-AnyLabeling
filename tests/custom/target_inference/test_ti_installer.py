"""Tool menu installer tests."""

from types import SimpleNamespace

from PyQt6 import QtWidgets

from anylabeling.custom.target_inference import installer


def _widget():
    menu = QtWidgets.QMenu()
    return SimpleNamespace(menus=SimpleNamespace(tool=menu))


def test_action_is_appended_and_idempotent(qapp):
    widget = _widget()
    first = installer.install_target_inference(widget)
    second = installer.install_target_inference(widget)
    assert first is second
    assert first in widget.menus.tool.actions()
    assert first.text() == installer.ACTION_TEXT
    assert installer.ACTION_TEXT == "目标推理筛选"


def test_missing_menu_returns_none():
    assert installer.install_target_inference(SimpleNamespace()) is None
