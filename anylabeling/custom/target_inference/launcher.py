"""Lazy launcher of the target inference window."""

from __future__ import annotations

from typing import Any

__all__ = ["launch_target_inference"]


def launch_target_inference(parent: Any = None):
    """Open or reuse the inference window."""

    from .ui.dialog import TargetInferenceDialog

    dialog = getattr(parent, "_target_inference_dialog", None)
    if dialog is None:
        dialog = TargetInferenceDialog(parent)
        if parent is not None:
            parent._target_inference_dialog = dialog

        def _forget(_dialog=None, parent=parent):
            if parent is not None:
                parent._target_inference_dialog = None

        dialog.destroyed.connect(_forget)
    dialog.showNormal()
    dialog.raise_()
    dialog.activateWindow()
    return dialog
