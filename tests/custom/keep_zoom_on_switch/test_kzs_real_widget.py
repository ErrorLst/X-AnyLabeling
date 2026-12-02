"""Tests of the keep zoom on switch mount point on a real widget.

The widget is the real offscreen LabelingWidget built on the shipped
configuration, so these tests cover the two mount point lines of
label_widget together with the wrapper. The offscreen layout is not the
layout of a shown window, so the expected zoom values are read from the
widget at run time, never from literals measured on that layout.
"""

from PyQt6 import QtCore

from anylabeling.custom.keep_zoom_on_switch import (
    install_keep_zoom_on_switch,
)


def _load_first_image(real):
    "Run the first load the constructor queued and return the widget."

    widget = real.widget
    assert len(real.queued) == 1
    assert real.queued[0]() is True
    return widget


def _entry_zoom(widget, name):
    "Return the remembered zoom value of one file, or None."

    entry = widget.zoom_values.get(name)
    if entry is None:
        return None
    return entry[1]


def test_real_widget_mount_and_switch(kzs_images, make_real_widget):
    "The mounted wrapper keeps the zoom when the widget switches file."

    first, second = kzs_images[0], kzs_images[1]
    real = make_real_widget(first)
    widget = _load_first_image(real)

    assert getattr(
        widget, "_keep_zoom_on_switch_installed", False
    ) is True
    assert callable(widget.load_file)
    assert widget.filename == first
    assert widget.zoom_mode == widget.FIT_WINDOW
    assert widget.actions.fit_window.isChecked() is True

    widget.set_zoom(300)
    assert widget.zoom_widget.value() == 300
    assert widget.zoom_mode == widget.MANUAL_ZOOM

    assert widget.load_file(second) is True

    assert widget.filename == second
    # The switch kept the zoom of the image that was on screen instead
    # of fitting the new one; the fit state is gone with it.
    assert widget.zoom_widget.value() == 300
    assert widget.zoom_mode == widget.MANUAL_ZOOM
    assert widget.actions.fit_window.isChecked() is False
    assert widget.actions.fit_width.isChecked() is False
    for bar in widget.scroll_bars.values():
        assert bar.value() == 0
    # The entry of the loaded file describes the view the wrapper set,
    # so a reload of that file restores the same view.
    assert _entry_zoom(widget, second) == 300
    assert widget.zoom_mode != widget.FIT_WINDOW
    # The file that was left keeps its own memory.
    assert _entry_zoom(widget, first) == 300


def test_real_widget_navigator_synced(kzs_images, make_real_widget):
    "The navigator of the widget shows the zoom the switch kept."

    first, second = kzs_images[0], kzs_images[1]
    real = make_real_widget(first)
    widget = _load_first_image(real)
    widget.set_zoom(300)

    assert widget.load_file(second) is True

    navigator = widget.navigator_dialog
    assert navigator.current_zoom == widget.zoom_widget.value()
    assert navigator.zoom_input.text() == str(widget.zoom_widget.value())
    assert navigator.zoom_slider.value() == widget.zoom_widget.value()


def test_real_widget_preassigned_switch_keeps_zoom(
    kzs_images, make_real_widget
):
    "A caller that assigns filename before loading still keeps the zoom."

    first, second = kzs_images[0], kzs_images[1]
    real = make_real_widget(first)
    widget = _load_first_image(real)
    widget.set_zoom(300)

    # open_next_image of the upstream sets the name before load_file.
    widget.filename = second
    assert widget.load_file(second) is True

    assert widget.filename == second
    assert widget.zoom_widget.value() == 300
    assert widget.zoom_mode == widget.MANUAL_ZOOM


def test_real_widget_switch_back_and_reload(kzs_images, make_real_widget):
    "Coming back keeps the zoom just left and a reload keeps the view."

    first, second = kzs_images[0], kzs_images[1]
    real = make_real_widget(first)
    widget = _load_first_image(real)

    widget.set_zoom(300)
    assert widget.load_file(second) is True
    widget.set_zoom(250)
    assert widget.load_file(first) is True

    # The zoom of the previous image (250) is kept; the remembered 300 of
    # the file is not restored.
    assert widget.zoom_widget.value() == 250
    assert widget.zoom_widget.value() != 300
    assert widget.zoom_mode == widget.MANUAL_ZOOM

    before = {
        "zoom": widget.zoom_widget.value(),
        "mode": widget.zoom_mode,
        "fit_window": widget.actions.fit_window.isChecked(),
        "fit_width": widget.actions.fit_width.isChecked(),
        "scroll": (
            widget.scroll_bars[QtCore.Qt.Orientation.Horizontal].value(),
            widget.scroll_bars[QtCore.Qt.Orientation.Vertical].value(),
        ),
    }
    assert widget.load_file(widget.filename) is True
    after = {
        "zoom": widget.zoom_widget.value(),
        "mode": widget.zoom_mode,
        "fit_window": widget.actions.fit_window.isChecked(),
        "fit_width": widget.actions.fit_width.isChecked(),
        "scroll": (
            widget.scroll_bars[QtCore.Qt.Orientation.Horizontal].value(),
            widget.scroll_bars[QtCore.Qt.Orientation.Vertical].value(),
        ),
    }
    assert after == before


def test_real_widget_install_import(kzs_images, make_real_widget):
    "The installed wrapper is the one the package exports."

    first = kzs_images[0]
    real = make_real_widget(first)
    widget = _load_first_image(real)

    assert callable(install_keep_zoom_on_switch(widget))
    assert callable(widget.load_file)
