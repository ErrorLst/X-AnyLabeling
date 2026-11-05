"""Tests of the train/val split dialog."""

import dataclasses
import os

from PyQt6 import QtCore, QtGui

from anylabeling.custom.cluster_analysis import (
    config,
    indexing,
    split_export,
    types,
)
from anylabeling.custom.cluster_analysis.ui import split_dialog


def _add_image(fakes, root, relpath, label, color=(120, 80, 40)):
    image_path = fakes.write_image(
        os.path.join(root, relpath), size=(64, 48), color=color
    )
    stem = os.path.splitext(os.path.join(root, relpath))[0]
    fakes.write_labelme(
        stem + ".json",
        os.path.basename(relpath),
        64,
        48,
        [fakes.rect_shape(label, 4, 4, 40, 40)],
    )
    return image_path


def _make_result(fakes, root, relpaths, clusters):
    for position, relpath in enumerate(relpaths):
        _add_image(
            fakes,
            root,
            relpath,
            "c{}".format(clusters[relpath]),
            color=(40 + position * 20, 80, 120),
        )
    index = indexing.scan_dataset(
        root, config.DatasetOptions(dataset_dir=str(root))
    )
    analysis = types.AnalysisResult(scope=types.SCOPE_OBJECT)
    cluster_of = {}
    for sample in index.samples:
        if sample.scope != types.SCOPE_OBJECT:
            continue
        cluster = clusters.get(sample.image_relpath)
        if cluster is not None:
            cluster_of[sample.sample_id] = int(cluster)
    analysis.cluster_of = cluster_of
    return types.ClusterResult(
        config=config.ClusterConfig(
            dataset=config.DatasetOptions(dataset_dir=str(root)),
            analysis=config.AnalysisOptions(seed=11),
        ),
        dataset=index,
        object_analysis=analysis,
    )


def _valid_result(ca_work, ca_fakes):
    root = os.path.join(ca_work, "dataset")
    relpaths = ["c0/a.jpg", "c0/b.jpg", "c1/c.jpg", "c1/d.jpg"]
    clusters = {
        "c0/a.jpg": 0,
        "c0/b.jpg": 0,
        "c1/c.jpg": 1,
        "c1/d.jpg": 1,
    }
    return _make_result(ca_fakes, root, relpaths, clusters)


def _write_classes(ca_work, names):
    path = os.path.join(ca_work, "classes.txt")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(chr(10).join(names) + chr(10))
    return path


def _valid_classes(ca_work):
    return _write_classes(ca_work, ["c0", "c1"])


def _file_mime(*paths):
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(path) for path in paths])
    return mime


def _drag_enter(widget, mime):
    event = QtGui.QDragEnterEvent(
        QtCore.QPoint(1, 1),
        QtCore.Qt.DropAction.CopyAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    widget.dragEnterEvent(event)
    return event


def _drop(widget, mime):
    event = QtGui.QDropEvent(
        QtCore.QPointF(1.0, 1.0),
        QtCore.Qt.DropAction.CopyAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    widget.dropEvent(event)
    return event


def test_split_dialog_preview_options_and_enabled(qapp, ca_work, ca_fakes):
    result = _valid_result(ca_work, ca_fakes)
    dialog = split_dialog.SplitDialog(result)
    try:
        dialog.target_spin.setValue(50.0)
        dialog.min_spin.setValue(30.0)
        dialog.max_spin.setValue(70.0)
        dialog.classes_edit.setText(_valid_classes(ca_work))
        dialog._refresh_preview()
        assert dialog.export_button.isEnabled() is True
        assert dialog.plan() is not None
        assert dialog.error_label.text() == ""
        preview = dialog.preview_label.text()
        assert "候选图片：4 张" in preview
        assert "最终：训练" in preview
        assert "随机种子：11" in preview
        options = dialog.options()
        assert options.val_ratio == 0.5
        assert options.min_ratio == 0.3
        assert options.max_ratio == 0.7
        assert options.seed == 11
    finally:
        dialog.close()
        dialog.deleteLater()


def test_split_dialog_invalid_ratios_disable_export(
    qapp, ca_work, ca_fakes
):
    result = _valid_result(ca_work, ca_fakes)
    dialog = split_dialog.SplitDialog(result)
    try:
        dialog.target_spin.setValue(5.0)
        dialog.min_spin.setValue(10.0)
        dialog.classes_edit.setText(_valid_classes(ca_work))
        dialog._refresh_preview()
        assert dialog.export_button.isEnabled() is False
        assert dialog.plan() is None
        assert "不能低于下限" in dialog.error_label.text()
    finally:
        dialog.close()
        dialog.deleteLater()


def test_split_dialog_refusal_is_visible(qapp, ca_work, ca_fakes):
    root = os.path.join(ca_work, "dataset")
    relpaths = [
        "c{}/{}.jpg".format(cluster, item)
        for cluster in range(6)
        for item in range(2)
    ]
    clusters = {
        relpath: int(relpath[1]) for relpath in relpaths
    }
    result = _make_result(ca_fakes, root, relpaths, clusters)
    dialog = split_dialog.SplitDialog(result)
    try:
        dialog.classes_edit.setText(
            _write_classes(
                ca_work,
                ["c{}".format(index) for index in range(6)],
            )
        )
        dialog._refresh_preview()
        assert dialog.export_button.isEnabled() is False
        assert dialog.plan() is None
        assert "无法在验证集比例" in dialog.error_label.text()
    finally:
        dialog.close()
        dialog.deleteLater()


def test_split_dialog_requires_a_classes_file(qapp, ca_work, ca_fakes):
    result = _valid_result(ca_work, ca_fakes)
    dialog = split_dialog.SplitDialog(result)
    try:
        dialog._refresh_preview()
        assert dialog.export_button.isEnabled() is False
        assert dialog.plan() is None
        assert "请选择类别文件" in dialog.error_label.text()
    finally:
        dialog.close()
        dialog.deleteLater()


def test_split_dialog_uses_a_classes_file(
    qapp, ca_work, ca_fakes
):
    result = _valid_result(ca_work, ca_fakes)
    path = os.path.join(ca_work, "classes.txt")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("c1" + chr(10) + "c0" + chr(10) + "extra" + chr(10))
    dialog = split_dialog.SplitDialog(result)
    try:
        dialog.target_spin.setValue(50.0)
        dialog.min_spin.setValue(30.0)
        dialog.max_spin.setValue(70.0)
        dialog.classes_edit.setText(path)
        dialog._refresh_preview()
        assert dialog.export_button.isEnabled() is True
        plan = dialog.plan()
        assert plan is not None
        assert plan.classes == ("c1", "c0", "extra")
        assert "来自类别文件" in dialog.preview_label.text()
        assert dialog.options().classes_file == path
    finally:
        dialog.close()
        dialog.deleteLater()


def test_split_dialog_without_result(qapp):
    dialog = split_dialog.SplitDialog(None)
    try:
        dialog._refresh_preview()
        assert dialog.export_button.isEnabled() is False
        assert dialog.plan() is None
        assert "没有可拆分" in dialog.error_label.text()
    finally:
        dialog.close()
        dialog.deleteLater()


def test_split_dialog_warning_and_marked_count(
    qapp, ca_work, ca_fakes
):
    result = _valid_result(ca_work, ca_fakes)
    result.config = dataclasses.replace(
        result.config,
        dataset=config.DatasetOptions(
            dataset_dir=result.dataset.dataset_dir,
            max_objects_per_image=2,
        ),
    )
    marked = {"c0/a.jpg"}
    dialog = split_dialog.SplitDialog(result, marked)
    try:
        dialog.target_spin.setValue(50.0)
        dialog.min_spin.setValue(30.0)
        dialog.max_spin.setValue(70.0)
        dialog.classes_edit.setText(_valid_classes(ca_work))
        dialog._refresh_preview()
        assert dialog.export_button.isEnabled() is True
        assert "每图最大目标数" in dialog.warning_label.text()
        assert "已标记删除：1 张" in dialog.preview_label.text()
    finally:
        dialog.close()
        dialog.deleteLater()


def test_options_rounding(qapp, ca_work, ca_fakes):
    result = _valid_result(ca_work, ca_fakes)
    dialog = split_dialog.SplitDialog(result)
    try:
        dialog.target_spin.setValue(25.5)
        dialog.min_spin.setValue(15.5)
        dialog.max_spin.setValue(45.5)
        options = dialog.options()
        assert options.val_ratio == 0.255
        assert options.min_ratio == 0.155
        assert options.max_ratio == 0.455
    finally:
        dialog.close()
        dialog.deleteLater()


def test_split_dialog_accepts_a_dropped_classes_file(
    qapp, ca_work, ca_fakes
):
    result = _valid_result(ca_work, ca_fakes)
    path = _valid_classes(ca_work)
    dialog = split_dialog.SplitDialog(result)
    try:
        dialog.target_spin.setValue(50.0)
        dialog.min_spin.setValue(30.0)
        dialog.max_spin.setValue(70.0)
        mime = _file_mime(path)
        entered = _drag_enter(dialog.classes_edit, mime)
        assert entered.isAccepted() is True
        dropped = _drop(dialog.classes_edit, mime)
        assert dropped.isAccepted() is True
        assert dialog.classes_edit.text() == path
        dialog._refresh_preview()
        assert dialog.export_button.isEnabled() is True
        assert dialog.plan() is not None
        assert dialog.options().classes_file == path
    finally:
        dialog.close()
        dialog.deleteLater()


def test_split_dialog_rejects_non_file_drops(qapp, ca_work, ca_fakes):
    result = _valid_result(ca_work, ca_fakes)
    dialog = split_dialog.SplitDialog(result)
    try:
        second = _write_classes(ca_work, ["c1"])
        text_mime = QtCore.QMimeData()
        text_mime.setText("not a file")
        for mime in (
            _file_mime(_valid_classes(ca_work), second),
            _file_mime(ca_work),
            text_mime,
        ):
            entered = _drag_enter(dialog.classes_edit, mime)
            dropped = _drop(dialog.classes_edit, mime)
            assert entered.isAccepted() is False
            assert dropped.isAccepted() is False
        assert dialog.classes_edit.text() == ""
    finally:
        dialog.close()
        dialog.deleteLater()
