"""Offscreen UI tests of the target inference window."""

import os.path as osp

from PyQt6 import QtCore, QtGui, QtWidgets

from anylabeling.custom.target_inference import launcher
from anylabeling.custom.target_inference import ui
from anylabeling.custom.target_inference.ui import dialog as dialog_module

from _fakes import make_dataset, write_classes


class FakeSettings:
    def __init__(self, *args, **kwargs):
        self.values = {}

    def value(self, key, default=""):
        return self.values.get(key, default)

    def setValue(self, key, value):
        self.values[key] = value


class FakeWorker(QtCore.QObject):
    progress = QtCore.pyqtSignal(str, int, int, str)
    finished_ok = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    cancelled = QtCore.pyqtSignal()
    finished = QtCore.pyqtSignal()

    def __init__(self, *args, **kwargs):
        super().__init__(kwargs.get("parent"))
        self.args = args
        self.kwargs = kwargs
        self.started = False
        self.cancel_called = False

    def isRunning(self):
        return False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancel_called = True

    def deleteLater(self):
        pass


def _dialog(monkeypatch):
    monkeypatch.setattr(
        dialog_module.QtCore, "QSettings", FakeSettings
    )
    return dialog_module.TargetInferenceDialog(None)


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


def _valid_paths(ti_work):
    root = make_dataset(osp.join(ti_work, "data"))
    model = osp.join(ti_work, "model.onnx")
    with open(model, "wb") as handle:
        handle.write(b"fake")
    classes = write_classes(
        osp.join(ti_work, "classes.txt"), ("scratch", "dent")
    )
    return root, model, classes


def test_defaults_and_collect(ti_work, qapp, monkeypatch):
    dialog = _dialog(monkeypatch)
    root, model, classes = _valid_paths(ti_work)
    assert dialog.threshold_spin.value() == 0.25
    dialog.dataset_edit.setText(root)
    dialog.model_edit.setText(model)
    dialog.class_edit.setText(classes)
    assert dialog._reload_classes()
    assert dialog.class_list.count() == 2
    assert dialog.selected_classes() == ["scratch", "dent"]
    values = dialog._collect_values()
    assert values["output_dir"].endswith("_targets")
    assert values["selected_classes"] == ["scratch", "dent"]
    assert dialog._validate(values) == ""
    dialog.close()


def test_drop_populates_paths_and_classes(
    ti_work, qapp, monkeypatch
):
    dialog = _dialog(monkeypatch)
    root, model, classes = _valid_paths(ti_work)
    _drop(dialog.dataset_edit, root)
    assert dialog.dataset_edit.text() == root
    assert dialog.output_edit.text().endswith("_targets")
    _drop(dialog.model_edit, model)
    assert dialog.model_edit.text() == model
    _drop(dialog.class_edit, classes)
    assert dialog.class_list.count() == 2
    dialog.close()


def test_missing_regex_and_empty_selection_are_reported(
    ti_work, qapp, monkeypatch
):
    dialog = _dialog(monkeypatch)
    root, model, classes = _valid_paths(ti_work)
    values = dialog._collect_values()
    assert "数据目录" in dialog._validate(values)
    dialog.dataset_edit.setText(root)
    dialog.model_edit.setText(model)
    dialog.class_edit.setText(classes)
    dialog._reload_classes()
    dialog.pattern_edit.setText("[")
    assert "正则" in dialog._validate(dialog._collect_values())
    dialog.pattern_edit.setText("")
    dialog._set_all_classes(False)
    assert "至少勾选" in dialog._validate(dialog._collect_values())
    dialog.close()


def test_output_inside_input_is_reported(ti_work, qapp, monkeypatch):
    dialog = _dialog(monkeypatch)
    root, model, classes = _valid_paths(ti_work)
    dialog.dataset_edit.setText(root)
    dialog.model_edit.setText(model)
    dialog.class_edit.setText(classes)
    dialog._reload_classes()
    dialog.output_edit.setText(osp.join(root, "out"))
    assert "子目录" in dialog._validate(dialog._collect_values())
    dialog.close()


def test_start_passes_filters_to_worker(ti_work, qapp, monkeypatch):
    dialog = _dialog(monkeypatch)
    root, model, classes = _valid_paths(ti_work)
    dialog.dataset_edit.setText(root)
    dialog.model_edit.setText(model)
    dialog.class_edit.setText(classes)
    dialog._reload_classes()
    dialog.pattern_edit.setText("^sub/")
    dialog._set_all_classes(False)
    dialog.class_list.item(0).setCheckState(
        QtCore.Qt.CheckState.Checked
    )
    dialog.output_edit.setText(osp.join(ti_work, "out"))
    monkeypatch.setattr(dialog_module, "RunWorker", FakeWorker)
    dialog._start()
    worker = dialog._worker
    assert isinstance(worker, FakeWorker)
    assert worker.started
    assert worker.args[4] == ["scratch"]
    assert worker.kwargs["file_pattern"] == "^sub/"
    assert worker.args[5] == osp.join(ti_work, "out")
    dialog._on_finished(
        {
            "output_dir": osp.join(ti_work, "out"),
            "counts": {
                "total": 3, "skipped": 0, "inferred": 3,
                "hit_images": 1, "targets": 1,
                "exported_images": 1, "errors": 0,
            },
            "warnings": [],
            "errors": {},
        }
    )
    assert dialog._worker is None
    assert dialog.open_button.isEnabled()
    assert "输出" in dialog.status_label.text()
    dialog.close()


def test_no_hit_says_no_output(qapp, monkeypatch):
    dialog = _dialog(monkeypatch)
    dialog._worker = FakeWorker()
    dialog._on_finished(
        {
            "output_dir": "",
            "counts": {
                "total": 2, "skipped": 0, "inferred": 2,
                "hit_images": 0, "targets": 0,
                "exported_images": 0, "errors": 0,
            },
            "warnings": [],
            "errors": {},
        }
    )
    assert "未创建输出目录" in dialog.status_label.text()
    assert not dialog.open_button.isEnabled()
    dialog.close()


def test_failure_is_reported(monkeypatch, qapp):
    dialog = _dialog(monkeypatch)
    dialog._worker = FakeWorker()
    messages = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "critical",
        lambda *args, **kwargs: messages.append(args),
    )
    dialog._on_failed("boom")
    assert messages
    assert "失败" in dialog.status_label.text()
    dialog.close()


def test_launcher_reuses_the_window(qapp, monkeypatch):
    monkeypatch.setattr(
        dialog_module.QtCore, "QSettings", FakeSettings
    )
    parent = QtWidgets.QWidget()
    first = launcher.launch_target_inference(parent)
    second = launcher.launch_target_inference(parent)
    assert first is second
    first.close()


def test_package_exposes_dialog():
    assert (
        ui.TargetInferenceDialog
        is dialog_module.TargetInferenceDialog
    )
