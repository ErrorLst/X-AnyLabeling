"""Tests of the Tool menu installer."""

from types import SimpleNamespace

from anylabeling.custom.cluster_analysis import installer


def test_action_is_appended_to_the_tool_menu(fake_widget):
    action = installer.install_cluster_analysis(fake_widget)
    assert action is not None
    assert action.text() == installer.ACTION_TEXT
    assert action in fake_widget.menus.tool.actions()
    assert fake_widget._cluster_analysis_action is action


def test_install_is_idempotent(fake_widget):
    first = installer.install_cluster_analysis(fake_widget)
    second = installer.install_cluster_analysis(fake_widget)
    assert first is second
    texts = [
        item.text() for item in fake_widget.menus.tool.actions()
    ]
    assert texts.count(installer.ACTION_TEXT) == 1


def test_missing_tool_menu_returns_none():
    assert installer.install_cluster_analysis(SimpleNamespace()) is None


def test_trigger_calls_the_launcher(fake_widget, monkeypatch):
    calls = []

    def fake_launch(widget):
        calls.append(widget)

    monkeypatch.setattr(installer, "launch_cluster_analysis", fake_launch)
    action = installer.install_cluster_analysis(fake_widget)
    action.trigger()
    assert calls == [fake_widget]
