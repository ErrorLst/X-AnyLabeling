"""Qt pages of the background optimizer project."""

from __future__ import annotations

__all__ = [
    "BackgroundOptimizerDialog",
]


def __getattr__(name):
    if name == "BackgroundOptimizerDialog":
        from .dialog import BackgroundOptimizerDialog

        return BackgroundOptimizerDialog
    raise AttributeError(name)
