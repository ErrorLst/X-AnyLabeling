"""Generic target inference: ONNX + regex + class filters.

The feature is attached to the labeling widget from two mount lines in
LabelingWidget.__init__: one import and one call to
install_target_inference.  Heavy modules (Qt dialog, onnxruntime, numpy)
are imported lazily so application start-up stays cheap.
"""

from __future__ import annotations

__all__ = [
    "TargetInferenceDialog",
    "install_target_inference",
    "launch_target_inference",
]


def install_target_inference(widget):
    """Append the inference entry to the Tool menu (idempotent)."""

    from .installer import install_target_inference as _install

    return _install(widget)


def launch_target_inference(widget=None):
    """Open or reuse the inference window."""

    from .launcher import launch_target_inference as _launch

    return _launch(widget)


def __getattr__(name):
    if name == "TargetInferenceDialog":
        from .ui.dialog import TargetInferenceDialog

        return TargetInferenceDialog
    raise AttributeError(name)
