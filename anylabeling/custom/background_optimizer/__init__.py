"""Background data optimization project workspace.

The feature is attached to the labeling widget from two mount lines in
LabelingWidget.__init__: one import and one call to
install_background_optimizer.  Heavy modules (Qt dialogs, onnxruntime,
numpy) are imported lazily so application start-up stays cheap.
"""

from __future__ import annotations

__all__ = [
    "BackgroundOptimizerDialog",
    "install_background_optimizer",
    "launch_background_optimizer",
]


def install_background_optimizer(widget):
    """Append the project entry to the Tool menu (idempotent)."""

    from .installer import install_background_optimizer as _install

    return _install(widget)


def launch_background_optimizer(widget=None):
    """Open or reuse the project window."""

    from .launcher import launch_background_optimizer as _launch

    return _launch(widget)


def __getattr__(name):
    if name == "BackgroundOptimizerDialog":
        from .ui.dialog import BackgroundOptimizerDialog

        return BackgroundOptimizerDialog
    raise AttributeError(name)
