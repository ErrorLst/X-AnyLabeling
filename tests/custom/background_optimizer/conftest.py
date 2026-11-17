"""Shared fixtures of the background optimizer tests."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import datetime
import shutil
import tempfile
import uuid

import pytest

TRASH_DIRNAME = "dsh-trash"
SCRATCH_PREFIX = "xal_bo_test_"


def _stamp():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def make_scratch():
    path = os.path.join(
        tempfile.gettempdir(),
        SCRATCH_PREFIX + _stamp() + "-" + uuid.uuid4().hex[:6],
    )
    os.makedirs(path, exist_ok=False)
    return path


def release_scratch(path):
    if not path or not os.path.isdir(path):
        return
    trash = os.path.join(tempfile.gettempdir(), TRASH_DIRNAME)
    try:
        os.makedirs(trash, exist_ok=True)
        target = os.path.join(
            trash, _stamp() + "-" + os.path.basename(path)
        )
        shutil.move(path, target)
    except OSError:
        pass


@pytest.fixture
def bo_work():
    path = make_scratch()
    try:
        yield path
    finally:
        release_scratch(path)


@pytest.fixture(scope="session")
def qapp():
    from PyQt6 import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    yield app
