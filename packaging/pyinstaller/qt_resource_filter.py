"""PyInstaller TOC filters for optional Qt WebEngine resources."""

from __future__ import annotations

import os

DEBUG_SUFFIX = ".debug.pak"


def _name(entry) -> str:
    """Return a normalized destination name of one TOC entry."""

    return str(entry[0]).replace("/", "\\").lower()


def _removed(name: str) -> bool:
    """Return True when a Qt option is not needed by this application."""

    if name.endswith(DEBUG_SUFFIX):
        return True
    if "webengine" in name:
        return True
    if "\\qml\\" in name:
        return True
    if "\\qt6quick" in name:
        return True
    if "\\qt6qml" in name:
        return True
    if "\\qt6shadertools" in name:
        return True
    return False


def filter_qt_toc(toc, label: str):
    """Drop debug/devtools resources and non en-US/zh-CN WebEngine locales."""

    kept = []
    removed = 0
    for entry in toc:
        if _removed(_name(entry)):
            removed += 1
            continue
        kept.append(entry)
    if removed:
        print(
            "PyInstaller spec: removed %d optional Qt %s entries"
            % (removed, label)
        )
    return kept
