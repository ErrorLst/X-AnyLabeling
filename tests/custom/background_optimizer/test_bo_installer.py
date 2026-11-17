"""Tool menu installer tests."""

from types import SimpleNamespace

from PyQt6 import QtWidgets

from anylabeling.custom.background_optimizer import installer


def _widget():
    menu = QtWidgets.QMenu()
    return SimpleNamespace(menus=SimpleNamespace(tool=menu))


def test_action_is_appended_and_idempotent(qapp):
    widget = _widget()
    first = installer.install_background_optimizer(widget)
    second = installer.install_background_optimizer(widget)
    assert first is second
    assert first in widget.menus.tool.actions()
    assert first.text() == installer.ACTION_TEXT


def test_missing_menu_returns_none():
    assert installer.install_background_optimizer(SimpleNamespace()) is None
