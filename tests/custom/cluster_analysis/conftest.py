"""Shared fixtures of the cluster analysis tests.

The scratch directories live in the system temporary folder and are
moved into `<TEMP>/dsh-trash/<timestamp>-<name>` when a test ends: the
suite never creates anything inside the repository and never deletes
anything.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import datetime
import importlib.util
import pathlib
import shutil
import tempfile
import uuid

import pytest

TRASH_DIRNAME = "dsh-trash"
SCRATCH_PREFIX = "xal_ca_test_"


def _stamp():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def make_scratch():
    """Create a writable scratch directory in the system temp folder."""

    path = os.path.join(
        tempfile.gettempdir(),
        SCRATCH_PREFIX + _stamp() + "-" + uuid.uuid4().hex[:6],
    )
    os.makedirs(path, exist_ok=False)
    return path


def release_scratch(path):
    """Move a finished scratch directory into the temp trash folder."""

    if not path or not os.path.isdir(path):
        return
    trash = os.path.join(tempfile.gettempdir(), TRASH_DIRNAME)
    try:
        os.makedirs(trash, exist_ok=True)
        target = os.path.join(trash, _stamp() + "-" + os.path.basename(path))
        shutil.move(path, target)
    except OSError:
        # never delete anything: leaving the directory in place is fine
        pass


@pytest.fixture
def ca_work():
    """Return an empty writable directory that is trashed afterwards."""

    path = make_scratch()
    try:
        yield path
    finally:
        release_scratch(path)


@pytest.fixture
def ca_fakes():
    """Load the shared fake helpers module."""

    path = pathlib.Path(__file__).with_name("_fakes.py")
    spec = importlib.util.spec_from_file_location("ca_test_fakes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ca_settings_store(ca_work):
    """Return (QSettings store backed by an INI file, ini path)."""

    from PyQt6 import QtCore

    ini_path = os.path.join(ca_work, "settings.ini")
    store = QtCore.QSettings(ini_path, QtCore.QSettings.Format.IniFormat)
    yield store, ini_path
    store.sync()


@pytest.fixture(scope="session")
def qapp():
    """Return the one QApplication of the test session."""

    from PyQt6 import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    yield app


@pytest.fixture
def fake_widget(qapp):
    """Return a minimal labeling widget stand-in with a Tool menu."""

    from types import SimpleNamespace

    from PyQt6 import QtWidgets

    menu = QtWidgets.QMenu()
    widget = SimpleNamespace(menus=SimpleNamespace(tool=menu))
    widget._alive = [menu]
    return widget
