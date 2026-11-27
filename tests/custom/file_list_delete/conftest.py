"""Shared fixtures for the file list delete tests.

Every scratch directory lives in the system temporary folder: the suite
never creates anything inside the repository, and it never deletes
anything either. A finished scratch directory is moved into the temp
trash folder (<temp>/dsh-trash/<timestamp>-<name>) so that it stays
recoverable.

The widget stand-in is a plain object around a real QListWidget: the
code under test only touches the file list, the row map, the navigation
hooks and the configuration, so that is all the stand-in carries.
Upstream methods are replaced by recording stubs, which is what lets a
test assert which file the feature decided to show.
"""

from __future__ import annotations

import datetime
import os
import os.path as osp
import shutil
import tempfile
import uuid

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets  # noqa: E402

from anylabeling.custom.file_list_delete import core  # noqa: E402

SCRATCH_PREFIX = "xal_fld_test_"
TRASH_DIRNAME = "dsh-trash"
PROBE_NAME = "write_probe.tmp"

SANDBOX_SKIP_REASON = (
    "the sandbox denies file writes inside a freshly created scratch "
    "folder; run these tests outside the restricted sandbox"
)


def _stamp():
    """Return a unique, sortable timestamp."""

    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def trash_root():
    """Return the temp trash folder of the suite."""

    return osp.join(tempfile.gettempdir(), TRASH_DIRNAME)


def _make_scratch():
    """Create a writable scratch directory in the temp folder."""

    for _attempt in range(16):
        path = osp.join(
            tempfile.gettempdir(),
            SCRATCH_PREFIX + _stamp() + "-" + uuid.uuid4().hex[:6],
        )
        try:
            os.makedirs(path, exist_ok=False)
        except FileExistsError:
            continue
        return path
    raise RuntimeError("could not allocate a scratch directory")


def _release_scratch(path):
    """Move a finished scratch directory into the temp trash."""

    if not path or not osp.isdir(path):
        return
    trash = trash_root()
    try:
        os.makedirs(trash, exist_ok=True)
    except OSError:
        return
    target = osp.join(trash, _stamp() + "-" + osp.basename(path))
    counter = 0
    while osp.exists(target):
        counter += 1
        target = osp.join(
            trash,
            _stamp() + "-" + str(counter) + "-" + osp.basename(path),
        )
    try:
        shutil.move(path, target)
    except OSError:
        pass


def _probe_writable(directory):
    """Skip a test whose scratch directory cannot be written to."""

    probe = osp.join(directory, PROBE_NAME)
    try:
        with open(probe, "w", encoding="utf-8") as handle:
            handle.write("probe")
    except OSError:
        pytest.skip(SANDBOX_SKIP_REASON)
    try:
        trash = trash_root()
        os.makedirs(trash, exist_ok=True)
        shutil.move(probe, osp.join(trash, _stamp() + "-" + PROBE_NAME))
    except OSError:
        pass


@pytest.fixture
def work_dir():
    """Return a scratch directory that is trashed afterwards."""

    path = _make_scratch()
    try:
        _probe_writable(path)
    except BaseException:
        _release_scratch(path)
        raise
    try:
        yield path
    finally:
        _release_scratch(path)


@pytest.fixture
def qapp():
    """Return the shared offscreen QApplication."""

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


@pytest.fixture(autouse=True)
def _qt_application(qapp):
    """Give every test of this package a QApplication."""

    return qapp


def write_image(directory, name):
    """Write a tiny stand-in image and return its path."""

    path = osp.join(directory, name)
    with open(path, "wb") as handle:
        handle.write(("image:" + name).encode())
    return path


def write_label(image_path):
    """Write the label file next to an image and return its path."""

    path = osp.splitext(image_path)[0] + core.LABEL_SUFFIX
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("{}")
    return path


def trash_listing(folder):
    """Return the names inside one trash folder, sorted."""

    try:
        return sorted(os.listdir(folder))
    except OSError:
        return []


class FakeWidget:
    """Minimal stand-in for the labeling widget of the application."""

    def __init__(self, files=(), current=None, output_dir=None):
        self.file_list_widget = QtWidgets.QListWidget()
        for name in files:
            self.file_list_widget.addItem(str(name))
        self.fn_to_index = {
            self.file_list_widget.item(i).text(): i
            for i in range(self.file_list_widget.count())
        }
        self.filename = current
        self.output_dir = output_dir
        self.dirty = False
        self._config = {"keep_prev": False}
        self.loaded = []
        self.messages = []
        self.queued = []
        self.reset_calls = 0
        self.toggled = []
        self.browse_updates = 0
        self.answer = True
        self.label_override = ""

    # -- upstream shape ---------------------------------------------

    def get_image_file(self):
        return self.filename

    def get_label_file(self):
        if self.label_override:
            return self.label_override
        image = self.get_image_file()
        if not image:
            return ""
        return core.label_path_for(image, self.output_dir)

    def reset_state(self):
        self.reset_calls += 1
        self.filename = None

    def load_file(self, filename):
        self.loaded.append(filename)

    def may_continue(self):
        return self.answer

    def toggle_actions(self, value=True):
        self.toggled.append(value)

    def update_browse_actions(self):
        self.browse_updates += 1

    def status(self, message, delay=5000):
        self.messages.append((message, delay))

    def queue_event(self, callback):
        self.queued.append(callback)

    # -- helpers ----------------------------------------------------

    def paths(self):
        """Return the paths of the list, in row order."""

        return [
            self.file_list_widget.item(i).text()
            for i in range(self.file_list_widget.count())
        ]
