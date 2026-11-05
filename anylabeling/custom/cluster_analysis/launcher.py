"""Lazy launcher for the dataset cluster analysis window.

The heavy imports (Qt dialogs, numpy, onnxruntime) happen inside the
function body, so importing the package during application start-up is
free.  One window is reused per labeling widget; the window clears the
private reference when it is destroyed.
"""

from __future__ import annotations

from typing import Any

__all__ = ["launch_cluster_analysis"]


def launch_cluster_analysis(parent: Any = None):
    """Open the cluster analysis window, reusing the existing instance."""

    from .ui.dialog import ClusterAnalysisDialog

    dialog = getattr(parent, "_cluster_analysis_dialog", None)
    if dialog is None:
        dialog = ClusterAnalysisDialog(parent)
        if parent is not None:
            parent._cluster_analysis_dialog = dialog

            def _forget(_dialog=None, parent=parent):
                parent._cluster_analysis_dialog = None

            dialog.destroyed.connect(_forget)
    dialog.showNormal()
    dialog.raise_()
    dialog.activateWindow()
    return dialog
