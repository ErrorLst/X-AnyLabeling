"""Lazy launcher of the background data project window."""

from __future__ import annotations

from typing import Any

__all__ = ["launch_background_optimizer"]


def launch_background_optimizer(parent: Any = None):
    """Open or reuse the project window."""

    from .ui.dialog import BackgroundOptimizerDialog

    dialog = getattr(parent, "_background_optimizer_dialog", None)
    if dialog is None:
        dialog = BackgroundOptimizerDialog(parent)
        if parent is not None:
            parent._background_optimizer_dialog = dialog

        def _forget(_dialog=None, parent=parent):
            if parent is not None:
                parent._background_optimizer_dialog = None

        dialog.destroyed.connect(_forget)
    dialog.showNormal()
    dialog.raise_()
    dialog.activateWindow()
    return dialog
