"""Tests of the single instance window launcher."""

from anylabeling.custom.cluster_analysis import launcher


def test_window_is_reused(qapp):
    from PyQt6 import QtWidgets

    parent = QtWidgets.QWidget()
    first = launcher.launch_cluster_analysis(parent)
    second = launcher.launch_cluster_analysis(parent)
    assert first is second
    assert parent._cluster_analysis_dialog is first
    first.close()
    first.deleteLater()
    qapp.processEvents()
    assert getattr(parent, "_cluster_analysis_dialog", None) is None
    parent.deleteLater()


def test_launcher_without_parent_returns_a_window(qapp):
    dialog = launcher.launch_cluster_analysis(None)
    assert dialog is not None
    assert dialog.isModal() is False
    assert "聚类分析" in dialog.windowTitle()
    dialog.close()
    dialog.deleteLater()
    qapp.processEvents()
