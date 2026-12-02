"""Keep the zoom of the previous image when another image loads.

Upstream load_file remembers the zoom and the scroll of every image it
has shown, and it fits an image it has never shown unless the
configuration keeps the scale of the previous image. This project
specific feature makes a switch keep the zoom of the image that was on
screen: the new image is shown at the same zoom, the scroll bars are put
back to the origin, and the zoom mode becomes manual, so a switch never
scales the view by itself. The per file memory of the target is dropped
before the load (upstream cannot flash the remembered view) and the
entry upstream writes afterwards describes the view this module sets.

The behaviour is attached to the labeling widget by wrapping its
load_file method from a single mount point in the constructor of
LabelingWidget; no upstream method body is touched. The instance level
wrapper is the outermost one on purpose: it is installed after the
wrapper of ensure_label_file, so the pre and post steps below see the
final value of widget.filename, whatever the other wrappers do. A later
feature that wraps load_file as well must append its mount point after
the call of install_keep_zoom_on_switch to stay inside that window.

The zoom of the previous image is captured before the upstream call
because the upstream call has already replaced the view once it returns.
The wrapper tracks the file it last loaded, so it can tell a switch from
a reload even when a caller assigned widget.filename before calling
load_file (upstream open_next_image does that); a widget that was loaded
outside the wrapper (the first image of a session) is seeded from the
recent files of the widget.

The feature deliberately ignores the keep_prev_scale setting of the
configuration: a switch keeps the zoom of the previous image whatever
that setting says; see keep_zoom_on_switch below and the known pitfalls
of docs/custom/FEATURES.md.

Nothing here imports the labeling widget or its canvas: the widget is
passed in and every step is guarded, so a widget without the expected
attributes is reported and never turns a load into an error.
"""

import logging

LOGGER = logging.getLogger(__name__)

#: Value of LabelingWidget.MANUAL_ZOOM, used when the widget does not
#: offer the constant.
MANUAL_ZOOM = 2


def install_keep_zoom_on_switch(widget):
    """Wrap the load_file of the widget to keep the zoom after a switch.

    The installation is idempotent: the wrapper is created once and
    reused, so a repeated call cannot wrap the wrapper and make the
    original load_file run twice per load. The wrapping happens on the
    instance, which leaves the upstream class untouched. A widget
    without a callable load_file gets no wrapper and no flag, so a later
    call can still install the wrapper.
    """
    if getattr(widget, "_keep_zoom_on_switch_installed", False):
        return getattr(widget, "_keep_zoom_on_switch_wrapper", None)
    original = getattr(widget, "load_file", None)
    if not callable(original):
        return None
    state = {"shown": None}
    wrapper = _load_file_wrapper(widget, original, state)
    widget.load_file = wrapper
    widget._keep_zoom_on_switch_wrapper = wrapper
    widget._keep_zoom_on_switch_state = state
    widget._keep_zoom_on_switch_installed = True
    return wrapper


def _load_file_wrapper(widget, original, state):
    """Return the load_file replacement around the original method."""

    def load_file(filename=None):
        shown = _shown_file(widget, state)
        target = _resolved_target(widget, filename)
        saved = _drop_entries(widget, target, shown)
        zoom = _current_zoom(widget) if shown is not None else None
        try:
            loaded = original(filename)
        except BaseException:
            _restore_entries(widget, saved)
            raise
        if loaded is True:
            loaded_name = getattr(widget, "filename", None)
            if isinstance(loaded_name, str):
                if shown is not None and loaded_name != shown:
                    keep_zoom_on_switch(widget, zoom)
                state["shown"] = loaded_name
        else:
            _restore_entries(widget, saved)
        return loaded

    return load_file


def keep_zoom_on_switch(widget, zoom):
    """Show the loaded image at the zoom of the previous one.

    The zoom is applied through set_zoom, which also sets the manual zoom
    mode, unchecks both fit actions and writes the per file memory entry
    of the loaded file, so a later reload of that file restores the same
    view. The scroll bars are put back to the origin afterwards: the
    view is reset, the scale is not.

    The zoom may be None when the widget offers no canvas and no zoom
    widget (the reset then only touches the scroll). The function never
    raises: every step is guarded and reported, so a widget that does
    not offer the expected attributes still loads, and a failure of the
    step cannot turn a successful load into an error. Returns True, also
    when a step had to be skipped.
    """
    _apply_zoom(widget, zoom)
    _reset_scroll(widget)
    return True


def _apply_zoom(widget, zoom):
    """Apply the zoom of the previous image and switch to manual mode."""
    if zoom is None:
        LOGGER.warning("The zoom of the previous image is unknown")
        return
    set_zoom = getattr(widget, "set_zoom", None)
    if not callable(set_zoom):
        LOGGER.warning("The widget offers no set_zoom to keep the zoom")
        return
    try:
        # set_zoom also unchecks the fit actions and sets the manual zoom
        # mode of the upstream; the corrections below only guard a widget
        # whose set_zoom does less than the upstream one.
        set_zoom(zoom)
    except Exception as error:  # noqa: BLE001
        LOGGER.warning("Could not keep the zoom: %s", error)
        return
    _force_manual_mode(widget)


def _force_manual_mode(widget):
    """Make the zoom mode manual and keep both fit actions unchecked."""
    try:
        widget.zoom_mode = getattr(widget, "MANUAL_ZOOM", MANUAL_ZOOM)
    except Exception as error:  # noqa: BLE001
        LOGGER.warning("Could not set the zoom mode: %s", error)
    actions = getattr(widget, "actions", None)
    for name in ("fit_window", "fit_width"):
        action = getattr(actions, name, None)
        set_checked = getattr(action, "setChecked", None)
        if action is None or not callable(set_checked):
            LOGGER.warning("The widget offers no %s action to reset", name)
            continue
        try:
            set_checked(False)
        except Exception as error:  # noqa: BLE001
            LOGGER.warning("Could not reset the %s action: %s", name, error)


def _shown_file(widget, state):
    """Return the file the widget showed before the load.

    The state of the wrapper is used first. A widget that was loaded
    outside the wrapper (the first image of a session, loaded by the
    queued call of the constructor before the wrapper existed) is seeded
    from the recent files of the widget, which the upstream load_file
    updates at the end of a successful load. That seed is what lets a
    switch whose caller assigned widget.filename before calling
    load_file (open_next_image) still be recognized as a switch.
    """
    shown = state.get("shown")
    if isinstance(shown, str):
        return shown
    recent = getattr(widget, "recent_files", None)
    if isinstance(recent, (list, tuple)) and recent:
        first = recent[0]
        if isinstance(first, str) and first:
            return first
    return None


def _current_zoom(widget):
    """Return the zoom of the image on screen, in percent, or None.

    The canvas scale is the exact value the view uses; the zoom widget is
    the rounded one. The canvas is read first so the kept zoom does not
    drift by a rounding step on every switch, and the zoom widget is the
    fallback for a widget that has no canvas.
    """
    canvas = getattr(widget, "canvas", None)
    scale = getattr(canvas, "scale", None)
    if isinstance(scale, (int, float)) and scale > 0:
        return float(scale) * 100.0
    zoom_widget = getattr(widget, "zoom_widget", None)
    value = getattr(zoom_widget, "value", None)
    if callable(value):
        try:
            current = float(value())
        except Exception as error:  # noqa: BLE001
            LOGGER.warning("Could not read the zoom: %s", error)
            return None
        if current > 0:
            return current
    return None


def _resolved_target(widget, filename):
    """Return the file the wrapper may expect to be loaded, or None.

    The name is resolved the way the upstream load_file resolves it
    (an argument of None falls back to the filename of the settings)
    without asking whether the file exists, so the per file memory of
    the file that is about to be loaded can be dropped beforehand. The
    comparison with a resolved name is enough: a target that differs
    from the shown one makes the guard of the caller a no-op.
    """
    if filename is None:
        settings = getattr(widget, "settings", None)
        filename = getattr(settings, "value", None)
        if not callable(filename):
            return None
        try:
            filename = filename("filename", "")
        except Exception as error:  # noqa: BLE001
            LOGGER.warning("Could not read the target file: %s", error)
            return None
    if filename is None:
        return None
    try:
        return str(filename)
    except Exception:  # noqa: BLE001
        return None


def _drop_entries(widget, target, previous):
    """Forget the memory the widget holds for one file.

    The zoom entry and the scroll entries of the file are removed, not
    rewritten: the restore branches of the upstream load_file then find
    nothing, so the load starts from the state of an image that was
    never shown, and the zoom applied by keep_zoom_on_switch is the one
    the user sees. The removed entries and the name they belong to are
    returned, so _restore_entries can put them back when the load does
    not happen. A target that is already the file the widget shows is
    left alone, which is what keeps a reload of the same file
    untouched. Every failure is logged and treated as a memory that was
    never dropped.
    """
    saved = {}
    if target is None or target == previous:
        return saved
    saved["target"] = target
    zoom_values = getattr(widget, "zoom_values", None)
    if isinstance(zoom_values, dict):
        try:
            if target in zoom_values:
                saved["zoom"] = zoom_values.pop(target)
        except (KeyError, TypeError) as error:  # noqa: BLE001
            LOGGER.warning("Could not drop the zoom of %s: %s", target, error)
    scroll_values = getattr(widget, "scroll_values", None)
    if isinstance(scroll_values, dict):
        entries = {}
        for orientation, values in scroll_values.items():
            if not isinstance(values, dict):
                continue
            try:
                if target in values:
                    entries[orientation] = values.pop(target)
            except (KeyError, TypeError) as error:  # noqa: BLE001
                LOGGER.warning(
                    "Could not drop the scroll of %s: %s", target, error
                )
        if entries:
            saved["scroll"] = entries
    return saved


def _restore_entries(widget, saved):
    """Put back the memory entries _drop_entries removed.

    A failed load leaves the per file memory as it was found. Every
    failure is logged and swallowed, because a load that is already
    failing must not be replaced by another error.
    """
    if not saved:
        return
    saved_target = saved.get("target")
    if saved_target is None:
        return
    zoom_values = getattr(widget, "zoom_values", None)
    if isinstance(zoom_values, dict) and "zoom" in saved:
        try:
            zoom_values[saved_target] = saved["zoom"]
        except Exception as error:  # noqa: BLE001
            LOGGER.warning("Could not restore the zoom: %s", error)
    scroll_values = getattr(widget, "scroll_values", None)
    if not isinstance(scroll_values, dict):
        return
    for orientation, value in saved.get("scroll", {}).items():
        values = scroll_values.get(orientation)
        if not isinstance(values, dict):
            continue
        try:
            values[saved_target] = value
        except Exception as error:  # noqa: BLE001
            LOGGER.warning("Could not restore the scroll: %s", error)


def _reset_scroll(widget):
    """Move both scroll bars of the loaded image back to the origin.

    The scroll of the image is an upstream state the reset has to
    address through the setter, which also refreshes the navigator
    viewport; the memory entry the setter writes is the view of the
    file, so a reload of the file keeps the view.
    """
    set_scroll = getattr(widget, "set_scroll", None)
    scroll_values = getattr(widget, "scroll_values", None)
    if not callable(set_scroll):
        LOGGER.warning("The widget offers no set_scroll to reset the scroll")
        return
    if isinstance(scroll_values, dict):
        orientations = list(scroll_values)
    else:
        orientations = _scroll_orientations(widget)
    if not orientations:
        LOGGER.warning("The widget offers no scroll bars to reset")
    for orientation in orientations:
        try:
            set_scroll(orientation, 0.0)
        except Exception as error:  # noqa: BLE001
            LOGGER.warning("Could not reset the scroll: %s", error)


def _scroll_orientations(widget):
    """Return the orientations of the scroll bars of the widget."""
    scroll_bars = getattr(widget, "scroll_bars", None)
    if not isinstance(scroll_bars, dict):
        return []
    return list(scroll_bars)
