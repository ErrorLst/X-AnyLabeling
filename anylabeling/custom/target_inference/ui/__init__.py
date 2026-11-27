"""Qt window of the target inference tool."""

from __future__ import annotations

__all__ = [
    "TargetInferenceDialog",
]


def __getattr__(name):
    if name == "TargetInferenceDialog":
        from .dialog import TargetInferenceDialog

        return TargetInferenceDialog
    raise AttributeError(name)
