"""Drag-and-drop path edit tests."""

import os.path as osp

from PyQt6 import QtCore, QtGui

from anylabeling.custom.target_inference.ui.path_edit import (
    PathDropLineEdit,
)


def _drop(edit, path):
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(str(path))])
    event = QtGui.QDropEvent(
        QtCore.QPointF(2, 2),
        QtCore.Qt.DropAction.CopyAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        QtCore.QEvent.Type.Drop,
    )
    edit.dropEvent(event)
    return event


def test_dir_edit_accepts_a_directory(qapp, tmp_path):
    edit = PathDropLineEdit("dir")
    received = []
    edit.pathDropped.connect(received.append)
    _drop(edit, tmp_path)
    assert edit.text() == str(tmp_path)
    assert received == [str(tmp_path)]


def test_file_edit_accepts_a_file(qapp, tmp_path):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"fake")
    edit = PathDropLineEdit("file")
    _drop(edit, path)
    assert edit.text() == str(path)


def test_wrong_kind_is_ignored(qapp, tmp_path):
    directory = PathDropLineEdit("dir")
    _drop(directory, tmp_path / "missing.txt")
    assert directory.text() == ""
    file_edit = PathDropLineEdit("file")
    _drop(file_edit, tmp_path)
    assert file_edit.text() == ""


def test_first_matching_url_wins(qapp, tmp_path):
    directory = tmp_path / "data"
    directory.mkdir()
    file_path = tmp_path / "a.txt"
    file_path.write_text("x", encoding="utf-8")
    edit = PathDropLineEdit("dir")
    mime = QtCore.QMimeData()
    mime.setUrls(
        [
            QtCore.QUrl.fromLocalFile(str(file_path)),
            QtCore.QUrl.fromLocalFile(str(directory)),
        ]
    )
    event = QtGui.QDropEvent(
        QtCore.QPointF(2, 2),
        QtCore.Qt.DropAction.CopyAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        QtCore.QEvent.Type.Drop,
    )
    edit.dropEvent(event)
    assert edit.text() == str(directory)
