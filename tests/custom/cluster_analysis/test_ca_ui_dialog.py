"""Integration tests of the cluster analysis dialog window."""

import dataclasses
import os
import zipfile
from types import SimpleNamespace

import pytest
from PyQt6 import QtCore, QtGui, QtWidgets

from anylabeling.custom.cluster_analysis import config as config_module
from anylabeling.custom.cluster_analysis.ui import dialog as dialog_module
from anylabeling.custom.cluster_analysis.ui.dialog import ClusterAnalysisDialog


class _ParentWidget(QtWidgets.QWidget):
    """Minimal stand-in for the labeling widget."""

    def __init__(self):
        super().__init__()
        self.filename = ""
        self.output_dir = ""
        self.dirty = False
        self.loaded = []

    def load_file(self, path):
        self.loaded.append(path)

    def status(self, message, delay=5000):
        self.loaded.append(("status", message))


def _add_image(fakes, root, relpath, shapes, tags=None, color=(120, 80, 40)):
    image_path = fakes.write_image(
        os.path.join(root, relpath), size=(64, 48), color=color
    )
    stem = os.path.splitext(os.path.join(root, relpath))[0]
    fakes.write_labelme(
        stem + ".json",
        os.path.basename(relpath),
        64,
        48,
        shapes,
        tags=tags,
    )
    return image_path


def _make_dataset(fakes, root):
    _add_image(
        fakes,
        root,
        "a.jpg",
        [fakes.rect_shape("cat", 4, 4, 40, 40)],
    )
    _add_image(
        fakes,
        root,
        "b.jpg",
        [fakes.rect_shape("dog", 8, 8, 44, 44)],
        color=(40, 160, 90),
    )
    fakes.make_image_only(root, "bg.jpg")


def _wait_for(qapp, predicate, timeout_ms=30000):
    from PyQt6 import QtTest

    waited = 0
    while not predicate() and waited < timeout_ms:
        qapp.processEvents()
        QtTest.QTest.qWait(20)
        waited += 20
    qapp.processEvents()
    return predicate()


def test_dialog_has_the_three_pages(qapp):
    dialog = ClusterAnalysisDialog(None)
    try:
        assert dialog.stack.count() == 3
        assert dialog.stack.currentWidget() is dialog._config_page
        assert dialog._result is None
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_invalid_configuration_is_reported_in_the_page(qapp, ca_work):
    dialog = ClusterAnalysisDialog(None)
    try:
        config = config_module.ClusterConfig(
            dataset=config_module.DatasetOptions(
                dataset_dir=os.path.join(ca_work, "missing")
            )
        )
        dialog.start_run(config)
        labels = dialog._config_page.findChildren(QtWidgets.QLabel)
        assert any("不存在" in label.text() for label in labels)
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_end_to_end_with_fake_embedder(qapp, ca_work, ca_fakes):
    dataset_dir = os.path.join(ca_work, "dataset")
    _make_dataset(ca_fakes, dataset_dir)
    parent = _ParentWidget()
    dialog = ClusterAnalysisDialog(
        parent, embedder_factory=lambda: ca_fakes.FakeEmbedder(dim=384)
    )
    try:
        config = config_module.ClusterConfig(
            dataset=config_module.DatasetOptions(dataset_dir=dataset_dir),
            model=config_module.ModelOptions(variant="dinov2-small"),
            analysis=config_module.AnalysisOptions(
                knn_k=2, min_class_samples=2, min_cluster_size=2
            ),
        )
        dialog.start_run(config)
        assert _wait_for(
            qapp,
            lambda: dialog._result is not None and dialog._worker is None,
        )
        assert dialog.stack.currentWidget() is dialog._results_page
        assert dialog._result.dataset.stats.object_samples == 2
        assert dialog._result.dataset.stats.background_samples == 1

        # export writes the report files
        exported = dialog._export_to(os.path.join(ca_work, "report"))
        assert exported is not None
        assert os.path.isfile(
            os.path.join(exported.out_dir, "report.json")
        )

        # re-analysis keeps the features and updates the clusters
        new_options = dataclasses.replace(
            dialog._result.config.analysis,
            cluster_algo="kmeans-manual",
            cluster_k=1,
        )
        dialog._on_reanalyze(new_options)
        assert len(dialog._result.object_analysis.clusters) == 1

        # opening a result in the main window goes through the bridge
        image_path = dialog._result.embeddings.samples[0].image_path
        dialog._open_in_main_window(image_path)
        assert image_path in parent.loaded
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()
        parent.deleteLater()
        qapp.processEvents()


def test_cancel_without_run_is_a_no_op(qapp):
    dialog = ClusterAnalysisDialog(None)
    try:
        dialog.cancel_run()
        dialog.show_status("空闲")
        assert dialog._worker is None
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_clear_cache_deletes_the_database_directly(
    qapp, ca_work, monkeypatch
):
    from anylabeling.custom.cluster_analysis.feature_store import (
        FeatureStore,
    )

    db_path = os.path.join(ca_work, "features.sqlite3")
    store = FeatureStore(db_path)
    store.close()
    assert os.path.isfile(db_path)
    monkeypatch.setattr(
        config_module, "features_db_path", lambda: db_path
    )
    dialog = ClusterAnalysisDialog(None)
    try:
        dialog._on_cache_clear_requested()
        assert not os.path.exists(db_path)
        assert "已删除" in dialog.status_label.text()
        assert "不可恢复" in dialog.status_label.text()
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


# --------------------------------------------------------------- drag/drop


def _mime_for(paths):
    mime = QtCore.QMimeData()
    mime.setUrls(
        [QtCore.QUrl.fromLocalFile(str(path)) for path in paths]
    )
    return mime


def _drag_enter(widget, mime):
    event = QtGui.QDragEnterEvent(
        QtCore.QPoint(10, 10),
        QtCore.Qt.DropAction.CopyAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    widget.dragEnterEvent(event)
    return event


def _drop(widget, mime):
    event = QtGui.QDropEvent(
        QtCore.QPointF(10.0, 10.0),
        QtCore.Qt.DropAction.CopyAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    widget.dropEvent(event)
    return event


def test_config_page_accepts_a_dropped_directory(qapp, ca_work):
    from anylabeling.custom.cluster_analysis.ui.config_page import (
        ConfigPage,
    )

    page = ConfigPage()
    try:
        mime = _mime_for([ca_work])
        assert _drag_enter(page, mime).isAccepted()
        drop = _drop(page, mime)
        assert drop.isAccepted()
        assert os.path.normcase(page.dataset_dir()) == os.path.normcase(
            ca_work
        )
    finally:
        page.deleteLater()
        qapp.processEvents()


def test_dropped_image_file_uses_its_parent_directory(
    qapp, ca_work, ca_fakes
):
    from anylabeling.custom.cluster_analysis.ui.config_page import (
        ConfigPage,
    )

    image_path = ca_fakes.write_image(os.path.join(ca_work, "x.jpg"))
    page = ConfigPage()
    try:
        drop = _drop(page, _mime_for([image_path]))
        assert drop.isAccepted()
        assert os.path.normcase(page.dataset_dir()) == os.path.normcase(
            ca_work
        )
    finally:
        page.deleteLater()
        qapp.processEvents()


def test_drop_without_a_directory_is_rejected(qapp, ca_work):
    from anylabeling.custom.cluster_analysis.ui.config_page import (
        ConfigPage,
    )

    other_path = os.path.join(ca_work, "notes.txt")
    with open(other_path, "w", encoding="utf-8") as handle:
        handle.write("not a dataset")
    page = ConfigPage()
    try:
        mime = _mime_for([other_path])
        assert not _drag_enter(page, mime).isAccepted()
        drop = _drop(page, mime)
        assert not drop.isAccepted()
        assert page.dataset_dir() == ""
    finally:
        page.deleteLater()
        qapp.processEvents()


def test_dialog_accepts_a_dropped_directory_anywhere(qapp, ca_work):
    dialog = ClusterAnalysisDialog(None)
    try:
        dialog.stack.setCurrentWidget(dialog._results_page)
        drop = _drop(dialog, _mime_for([ca_work]))
        assert drop.isAccepted()
        assert os.path.normcase(
            dialog._config_page.dataset_dir()
        ) == os.path.normcase(ca_work)
        assert dialog.stack.currentWidget() is dialog._config_page
        assert "已载入数据目录" in dialog.status_label.text()
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_dialog_refuses_a_drop_while_the_worker_runs(qapp, ca_work):
    dialog = ClusterAnalysisDialog(None)
    dialog._worker = object()
    try:
        drop = _drop(dialog, _mime_for([ca_work]))
        assert not drop.isAccepted()
        assert dialog._config_page.dataset_dir() == ""
        assert "进行中" in dialog.status_label.text()
    finally:
        dialog._worker = None
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


# --------------------------------------------------------- valid zip export


def _run_analysis(qapp, ca_work, ca_fakes):
    """Open a dialog on a tiny dataset and wait for the result."""

    dataset_dir = os.path.join(ca_work, "dataset")
    _make_dataset(ca_fakes, dataset_dir)
    dialog = ClusterAnalysisDialog(
        None, embedder_factory=lambda: ca_fakes.FakeEmbedder(dim=384)
    )
    config = config_module.ClusterConfig(
        dataset=config_module.DatasetOptions(dataset_dir=dataset_dir),
        model=config_module.ModelOptions(variant="dinov2-small"),
        analysis=config_module.AnalysisOptions(
            knn_k=2, min_class_samples=2, min_cluster_size=2
        ),
    )
    dialog.start_run(config)
    assert _wait_for(
        qapp,
        lambda: dialog._result is not None and dialog._worker is None,
    )
    return dialog


def _record_progress_dialogs(monkeypatch):
    """Patch QProgressDialog and return every instance the dialog builds."""

    created = []

    class Recorder(QtWidgets.QProgressDialog):
        """A progress dialog that remembers the modality it was asked for."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.modality_requests = []
            created.append(self)

        def setWindowModality(self, modality):  # noqa: N802
            self.modality_requests.append(modality)
            super().setWindowModality(modality)

    monkeypatch.setattr(QtWidgets, "QProgressDialog", Recorder)
    return created


def _close(dialog):
    """Close and release one dialog."""

    dialog.close()
    dialog.deleteLater()


def test_export_zip_splits_valid_and_deleted_folders(
    qapp, ca_work, ca_fakes
):
    dialog = _run_analysis(qapp, ca_work, ca_fakes)
    try:
        page = dialog._results_page
        assert page.mark_sample("object:a.jpg#0") is True
        target = os.path.join(ca_work, "data.zip")
        summary = dialog.export_zip(target)
        assert summary["valid_images"] == 2
        assert summary["valid_labels"] == 1
        assert summary["deleted_images"] == 1
        assert summary["deleted_labels"] == 1
        assert summary["images"] == 3
        assert dialog.last_export_path == target
        with zipfile.ZipFile(target) as archive:
            names = archive.namelist()
        assert sorted(names) == [
            "deleted/a.jpg",
            "deleted/a.json",
            "valid/b.jpg",
            "valid/b.json",
            "valid/bg.jpg",
        ]
        assert "已导出数据" in dialog.status_label.text()
        assert "有效 2" in dialog.status_label.text()
        assert dialog._exporting is False
    finally:
        _close(dialog)


def test_export_zip_refuses_paths_inside_the_dataset(
    qapp, ca_work, ca_fakes
):
    dialog = _run_analysis(qapp, ca_work, ca_fakes)
    try:
        dataset_dir = dialog._result.dataset.dataset_dir
        target = os.path.join(dataset_dir, "inside.zip")
        summary = dialog.export_zip(target)
        assert summary == {}
        assert not os.path.exists(target)
        assert "数据目录内部" in dialog.status_label.text()
    finally:
        _close(dialog)


def test_export_zip_without_data_reports(
    qapp, ca_work, ca_fakes, monkeypatch
):
    dialog = _run_analysis(qapp, ca_work, ca_fakes)
    monkeypatch.setattr(
        dialog_module.zip_export,
        "build_export_plan",
        lambda *args, **kwargs: dialog_module.zip_export.ExportPlan(),
    )
    try:
        target = os.path.join(ca_work, "empty.zip")
        summary = dialog.export_zip(target)
        assert summary == {}
        assert not os.path.exists(target)
        assert "没有可导出的数据" in dialog.status_label.text()
    finally:
        _close(dialog)


def test_default_export_name_uses_the_dataset_name(qapp, ca_work, ca_fakes):
    dialog = _run_analysis(qapp, ca_work, ca_fakes)
    try:
        name = dialog.default_export_name()
        assert name.startswith("dataset_export_")
        assert name.endswith(".zip")
    finally:
        _close(dialog)


def test_export_zip_never_overwrites_an_existing_file(
    qapp, ca_work, ca_fakes
):
    dialog = _run_analysis(qapp, ca_work, ca_fakes)
    try:
        target = os.path.join(ca_work, "data.zip")
        with open(target, "wb") as handle:
            handle.write(b"old archive")
        summary = dialog.export_zip(target)
        assert summary["images"] == 3
        assert dialog.last_export_path != target
        assert dialog.last_export_path.endswith("_2.zip")
        with open(target, "rb") as handle:
            assert handle.read() == b"old archive"
    finally:
        _close(dialog)


def test_export_zip_dialog_asks_for_a_zip_path(
    qapp, ca_work, ca_fakes, monkeypatch
):
    dialog = _run_analysis(qapp, ca_work, ca_fakes)
    target = os.path.join(ca_work, "chosen")
    seen = {}

    def fake_save(parent, title, start, filters, options=None):
        seen["title"] = title
        seen["start"] = start
        seen["filters"] = filters
        seen["options"] = options
        return (target, filters)

    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        staticmethod(fake_save),
    )
    try:
        dialog._on_export_zip_requested()
        assert os.path.isfile(target + ".zip")
        assert seen["start"].endswith(".zip")
        assert seen["options"] == (
            QtWidgets.QFileDialog.Option.DontConfirmOverwrite
        )
        assert "已导出数据" in dialog.status_label.text()
    finally:
        _close(dialog)


def test_export_zip_without_a_result_reports(qapp):
    dialog = ClusterAnalysisDialog(None)
    try:
        dialog._on_export_zip_requested()
        assert "没有可导出的结果" in dialog.status_label.text()
        assert dialog.default_export_name().endswith(".zip")
    finally:
        _close(dialog)
        qapp.processEvents()


def test_export_zip_runs_non_modal_and_refuses_reentry(
    qapp, ca_work, ca_fakes, monkeypatch
):
    dialog = _run_analysis(qapp, ca_work, ca_fakes)
    created = _record_progress_dialogs(monkeypatch)
    button = dialog._results_page.export_zip_button
    seen = {}

    def fake_export(path, plan, progress=None, is_cancelled=None):
        seen["enabled"] = button.isEnabled()
        seen["exporting"] = dialog._exporting
        seen["second"] = dialog.export_zip(
            os.path.join(ca_work, "second.zip")
        )
        if progress is not None:
            progress(1, plan.total, "打包 1/{}".format(plan.total))
        return SimpleNamespace(
            valid_images=2,
            valid_labels=1,
            deleted_images=1,
            deleted_labels=1,
            images=3,
            labels=2,
            bytes=1,
            missing_images=0,
            missing_labels=0,
        )

    monkeypatch.setattr(
        dialog_module.zip_export, "export_zip", fake_export
    )
    try:
        summary = dialog.export_zip(
            os.path.join(ca_work, "out.zip")
        )
        assert summary["images"] == 3
        assert summary["valid_images"] == 2
        assert seen["enabled"] is False
        assert seen["exporting"] is True
        assert seen["second"] == {}
        assert created[0].modality_requests == [
            QtCore.Qt.WindowModality.NonModal
        ]
        assert dialog._exporting is False
        assert button.isEnabled() is True
        assert "已导出数据" in dialog.status_label.text()
    finally:
        _close(dialog)


def test_export_zip_cancel_moves_the_partial_file_to_the_trash(
    qapp, ca_work, ca_fakes, monkeypatch
):
    dialog = _run_analysis(qapp, ca_work, ca_fakes)
    target = os.path.join(ca_work, "cancelled.zip")
    _record_progress_dialogs(monkeypatch)

    def fake_export(path, plan, progress=None, is_cancelled=None):
        with open(str(path) + ".part", "wb") as handle:
            handle.write(b"half written")
        raise dialog_module.zip_export.ExportCancelled("已取消")

    monkeypatch.setattr(
        dialog_module.zip_export, "export_zip", fake_export
    )
    try:
        summary = dialog.export_zip(target)
        assert summary == {}
        assert not os.path.exists(target)
        assert not os.path.exists(target + ".part")
        assert "已取消导出" in dialog.status_label.text()
        assert "回收站" in dialog.status_label.text()
        assert dialog._exporting is False
    finally:
        _close(dialog)


# ------------------------------------------------------- split export


def _split_options(ca_work):
    path = os.path.join(ca_work, "classes.txt")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("cat" + chr(10) + "dog" + chr(10))
    return dialog_module.split_export.SplitOptions(
        val_ratio=0.5,
        min_ratio=0.3,
        max_ratio=0.7,
        seed=5,
        classes_file=path,
    )


def test_split_export_writes_a_yolo_zip(qapp, ca_work, ca_fakes):
    dialog = _run_analysis(qapp, ca_work, ca_fakes)
    try:
        target = os.path.join(ca_work, "split.zip")
        summary = dialog.export_split(target, _split_options(ca_work))
        assert summary["images"] == 3
        assert summary["zip_path"] == target
        assert dialog.last_split_path == target
        assert dialog._exporting is False
        assert "已导出 YOLO 数据集" in dialog.status_label.text()
        with zipfile.ZipFile(target) as archive:
            names = archive.namelist()
            assert "data.yaml" in names
            assert any(name.startswith("images/train/") for name in names)
            assert any(name.startswith("images/val/") for name in names)
            assert any(name.startswith("labels/train/") for name in names)
            assert any(name.startswith("labels/val/") for name in names)
    finally:
        _close(dialog)


def test_split_export_refuses_paths_inside_the_dataset(
    qapp, ca_work, ca_fakes
):
    dialog = _run_analysis(qapp, ca_work, ca_fakes)
    try:
        dataset_dir = dialog._result.dataset.dataset_dir
        target = os.path.join(dataset_dir, "inside_split.zip")
        summary = dialog.export_split(target, _split_options(ca_work))
        assert summary == {}
        assert not os.path.exists(target)
        assert "数据目录内部" in dialog.status_label.text()
    finally:
        _close(dialog)


def test_split_export_reports_a_refused_split(
    qapp, ca_work, ca_fakes, monkeypatch
):
    dialog = _run_analysis(qapp, ca_work, ca_fakes)

    def refuse(*args, **kwargs):
        raise dialog_module.split_export.SplitRefused(
            "只有 1 个重复组"
        )

    monkeypatch.setattr(
        dialog_module.split_export, "build_split_plan", refuse
    )
    try:
        target = os.path.join(ca_work, "refused.zip")
        summary = dialog.export_split(target, _split_options(ca_work))
        assert summary == {}
        assert not os.path.exists(target)
        assert "拆分被拒绝" in dialog.status_label.text()
        assert "只有 1 个重复组" in dialog.status_label.text()
        assert dialog.last_split_path == ""
    finally:
        _close(dialog)


def test_split_export_cancel_moves_the_part_to_the_trash(
    qapp, ca_work, ca_fakes, monkeypatch
):
    dialog = _run_analysis(qapp, ca_work, ca_fakes)
    target = os.path.join(ca_work, "cancelled_split.zip")
    _record_progress_dialogs(monkeypatch)

    def fake_export(path, plan, progress=None, is_cancelled=None):
        with open(str(path) + ".part", "wb") as handle:
            handle.write(b"half written")
        raise dialog_module.split_export.SplitCancelled("已取消")

    monkeypatch.setattr(
        dialog_module.split_export, "export_split_zip", fake_export
    )
    try:
        summary = dialog.export_split(target, _split_options(ca_work))
        assert summary == {}
        assert not os.path.exists(target)
        assert not os.path.exists(target + ".part")
        assert "已取消拆分导出" in dialog.status_label.text()
        assert "回收站" in dialog.status_label.text()
        assert dialog._exporting is False
    finally:
        _close(dialog)


def test_split_export_dialog_asks_for_a_path(
    qapp, ca_work, ca_fakes, monkeypatch
):
    dialog = _run_analysis(qapp, ca_work, ca_fakes)
    target = os.path.join(ca_work, "chosen")
    calls = {}

    class FakeDialog:
        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return QtWidgets.QDialog.DialogCode.Accepted

        def options(self):
            return _split_options(ca_work)

        def deleteLater(self):  # noqa: N802
            calls["deleted"] = True

    def fake_save(parent, title, start, filters, options=None):
        calls["start"] = start
        calls["filters"] = filters
        return (target, filters)

    monkeypatch.setattr(
        dialog_module, "SplitDialog", FakeDialog
    )
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        staticmethod(fake_save),
    )
    monkeypatch.setattr(
        dialog,
        "export_split",
        lambda path, options: calls.update(
            {"path": path, "options": options}
        ),
    )
    try:
        dialog._on_split_export_requested()
        assert calls["path"] == target + ".zip"
        assert calls["options"].val_ratio == 0.5
        assert calls["deleted"] is True
        assert calls["start"].endswith(".zip")
    finally:
        _close(dialog)
