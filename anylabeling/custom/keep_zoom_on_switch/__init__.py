"""Keep the zoom of the previous image when another image loads.

Upstream load_file remembers the zoom and the scroll of every image it
has shown, so a later visit restores the old view (zoom_values), and it
fits an image it has never shown unless the configuration keeps the
scale of the previous image. This project specific feature instead
keeps the zoom of the image that was on screen when another image is
loaded: the new image is shown at the same zoom, the scroll bars go back
to the origin, and the zoom mode becomes manual, so a switch never
scales the view by itself. The per file memory of the target is dropped
before the load so the upstream cannot flash the remembered view, and
the entry of the loaded file is left describing the view that was set.

The behaviour is attached to the labeling widget by wrapping its
load_file method from a single mount point in the constructor of
LabelingWidget; no upstream method body is touched. The instance level
wrapper is the outermost one on purpose: it is installed after the
wrapper of ensure_label_file, so the pre and post steps below see the
final value of widget.filename, whatever the other wrappers do. A later
feature that wraps load_file as well must append its mount point after
the call of install_keep_zoom_on_switch to stay inside that window.

Neither module imports `label_widget`, the widget is passed in and used
at runtime, which keeps the mount point in that module acyclic and the
module unit testable.

The kept zoom deliberately ignores the keep_prev_scale setting of the
configuration; see keep_zoom_on_switch below and the known pitfalls of
docs/custom/FEATURES.md.
"""

from .view import install_keep_zoom_on_switch, keep_zoom_on_switch

__all__ = [
    "install_keep_zoom_on_switch",
    "keep_zoom_on_switch",
]
