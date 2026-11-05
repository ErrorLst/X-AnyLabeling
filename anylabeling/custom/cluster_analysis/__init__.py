"""DINOv2 dataset cluster analysis (data health check).

The package is attached to the labeling widget from two mount lines in
`LabelingWidget.__init__`: one import and one call to
:func:`install_cluster_analysis`.  Everything heavy - the Qt dialog,
onnxruntime, numpy - is imported from inside the functions, so importing
this package during application start-up stays cheap.

Modules are added incrementally; the public surface is the pair of
lazy entry points below and the shared types in :mod:`.types`.
"""

from __future__ import annotations

__all__ = [
    "install_cluster_analysis",
    "launch_cluster_analysis",
]


def install_cluster_analysis(widget):
    """Append the cluster analysis entry to the Tool menu (idempotent)."""

    from .installer import install_cluster_analysis as _install

    return _install(widget)


def launch_cluster_analysis(widget=None):
    """Open (or reuse) the cluster analysis window."""

    from .launcher import launch_cluster_analysis as _launch

    return _launch(widget)
