"""Tests of the result page, the thumbnails and the scatter widget.

The fake result is built from the frozen types only, so the tests do not
need the pipeline, a model or a real image (the thumbnail test writes
one tiny picture below the scratch directory only).
"""

import json
import os
import time

import numpy as np

from PyQt6 import QtCore, QtGui, QtTest, QtWidgets

from anylabeling.custom.cluster_analysis import config
from anylabeling.custom.cluster_analysis import types
from anylabeling.custom.cluster_analysis.ui import results_page
from anylabeling.custom.cluster_analysis.ui import scatter
from anylabeling.custom.cluster_analysis.ui import thumbnails

DATASET_DIR = "/dataset"
OBJECT_SAMPLES = (
    ("object:a.jpg#0", "car", "a.jpg"),
    ("object:b.jpg#0", "car", "b.jpg"),
    ("object:c.jpg#0", "dog", "c.jpg"),
)
BACKGROUND_SAMPLES = (
    ("background:d.jpg#-1", "background", "d.jpg"),
)
OBJECT_BBOX = (4.0, 2.0, 40.0, 30.0)
IMAGE_SIZE = (64, 48)
CROP_IMAGE_SIZE = (400, 300)
CROP_BBOX = (180.0, 130.0, 220.0, 170.0)


def wait_until(condition, timeout_ms=4000):
    """Process events until a condition holds or the timeout expires."""

    deadline = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < deadline:
        if condition():
            return True
        QtTest.QTest.qWait(10)
    return condition()


def make_sample(sample_id, scope, label, relpath):
    """Build one SampleSpec of the fake result."""

    kind = (
        types.KIND_TARGET
        if scope == types.SCOPE_OBJECT
        else types.KIND_BACKGROUND
    )
    bbox = (
        OBJECT_BBOX
        if scope == types.SCOPE_OBJECT
        else (0.0, 0.0, float(IMAGE_SIZE[0]), float(IMAGE_SIZE[1]))
    )
    return types.SampleSpec(
        sample_id=sample_id,
        scope=scope,
        kind=kind,
        image_path=os.path.join(DATASET_DIR, relpath),
        image_relpath=relpath,
        label=label,
        bbox=bbox,
        width=IMAGE_SIZE[0],
        height=IMAGE_SIZE[1],
    )


def make_dataset():
    """Build the dataset index of the fake result."""

    samples = [
        make_sample(sample_id, types.SCOPE_OBJECT, label, relpath)
        for sample_id, label, relpath in OBJECT_SAMPLES
    ]
    samples.extend(
        make_sample(
            sample_id, types.SCOPE_BACKGROUND, label, relpath
        )
        for sample_id, label, relpath in BACKGROUND_SAMPLES
    )
    return types.DatasetIndex(
        dataset_dir=DATASET_DIR,
        samples=samples,
        classes={"car": 2, "dog": 1},
        stats=types.ScanStats(
            images=4,
            images_with_targets=3,
            images_without_targets=1,
            object_samples=3,
            background_samples=1,
        ),
    )


def make_object_analysis():
    """Build the target scope analysis of the fake result."""

    clusters = [
        types.ClusterInfo(
            cluster_id=0,
            scope=types.SCOPE_OBJECT,
            size=2,
            label_distribution={"car": 2},
            purity=1.0,
            entropy=0.0,
            dominant_label="car",
            mean_intra_cos=0.91,
            nearest_cluster_cos=0.31,
            representatives=("object:a.jpg#0",),
        ),
        types.ClusterInfo(
            cluster_id=1,
            scope=types.SCOPE_OBJECT,
            size=1,
            label_distribution={"dog": 1},
            purity=1.0,
            entropy=0.0,
            dominant_label="dog",
            mean_intra_cos=0.88,
            nearest_cluster_cos=0.29,
            representatives=("object:c.jpg#0",),
            flags=("mixed_labels",),
        ),
    ]
    duplicates = [
        types.DuplicateGroup(
            group_id=1,
            scope=types.SCOPE_OBJECT,
            kind="duplicate",
            members=("object:a.jpg#0", "object:b.jpg#0"),
            min_sim=0.97,
            max_sim=0.99,
            labels={"car": 2},
            cross_class=False,
            representative="object:a.jpg#0",
        )
    ]
    outliers = [
        types.OutlierHit(
            sample_id="object:b.jpg#0",
            label="car",
            centroid_dist=0.42,
            robust_z=3.8,
            knn_agreement=0.2,
            knn_majority_label="dog",
            flags=("centroid_outlier", "knn_disagree",
                   "mislabel_suspect"),
            priority=0.9,
            nearest=("object:a.jpg#0", "object:c.jpg#0"),
            nearest_sims=(0.71, 0.55),
        ),
        types.OutlierHit(
            sample_id="object:c.jpg#0",
            label="dog",
            centroid_dist=0.51,
            robust_z=4.1,
            knn_agreement=0.3,
            knn_majority_label="dog",
            flags=("centroid_outlier",),
            priority=0.5,
            nearest=("object:a.jpg#0",),
            nearest_sims=(0.62,),
        ),
        types.OutlierHit(
            sample_id="object:a.jpg#0",
            label="car",
            centroid_dist=0.2,
            robust_z=2.6,
            knn_agreement=0.8,
            knn_majority_label="car",
            flags=("knn_disagree",),
            priority=0.2,
        ),
    ]
    return types.AnalysisResult(
        scope=types.SCOPE_OBJECT,
        duplicates=duplicates,
        outliers=outliers,
        clusters=clusters,
        cluster_of={
            "object:a.jpg#0": 0,
            "object:b.jpg#0": 0,
            "object:c.jpg#0": 1,
        },
        metrics={},
        warnings=["类内样本不足，离群判定仅供参考"],
        scatter_xy=np.array(
            [[0.1, 0.2], [0.0, 0.3], [0.9, 0.8]], np.float32
        ),
    )


def make_background_analysis():
    """Build the background scope analysis of the fake result."""

    cluster = types.ClusterInfo(
        cluster_id=0,
        scope=types.SCOPE_BACKGROUND,
        size=1,
        label_distribution={"background": 1},
        purity=1.0,
        entropy=0.0,
        dominant_label="background",
        mean_intra_cos=1.0,
        nearest_cluster_cos=0.0,
        representatives=("background:d.jpg#-1",),
    )
    return types.AnalysisResult(
        scope=types.SCOPE_BACKGROUND,
        duplicates=[],
        outliers=[],
        clusters=[cluster],
        cluster_of={"background:d.jpg#-1": 0},
        metrics={},
        warnings=[],
        scatter_xy=np.array([[0.0, 0.0]], np.float32),
    )


def make_summary():
    """Build the frozen summary schema of the fake result."""

    return {
        "health_score": 86.5,
        "breakdown": {
            "dup_rate": 0.16,
            "outlier_rate": 0.0,
            "mislabel_rate": 0.0,
            "purity_mean": 0.9,
        },
        "object": {
            "scope": "object",
            "sample_count": 3,
            "dup_groups": 1,
            "dup_rate": 0.33,
            "outlier_count": 1,
            "mislabel_count": 1,
            "mixed_clusters": 0,
            "new_category_candidates": 1,
            "cluster_count": 2,
            "purity_mean": 0.9,
        },
        "background": {
            "scope": "background",
            "sample_count": 1,
            "dup_groups": 0,
            "dup_rate": 0.0,
            "outlier_count": 0,
            "mislabel_count": 0,
            "mixed_clusters": 0,
            "new_category_candidates": 0,
            "cluster_count": 1,
            "purity_mean": 1.0,
        },
        "dataset": {
            "images": 4,
            "images_with_targets": 3,
            "images_without_targets": 1,
            "object_samples": 3,
            "background_samples": 1,
            "num_classes": 2,
            "classes": {"car": 2, "dog": 1},
        },
        "warnings": ["数据集警告"],
    }


def make_result(summary=None, background=True):
    """Build one complete fake ClusterResult."""

    return types.ClusterResult(
        config=config.ClusterConfig(
            analysis=config.AnalysisOptions(
                dup_threshold=0.9, knn_k=7
            )
        ),
        model=None,
        dataset=make_dataset(),
        embeddings=None,
        object_analysis=make_object_analysis(),
        background_analysis=(
            make_background_analysis() if background else None
        ),
        summary=make_summary() if summary is None else summary,
    )


def table_texts(table, row):
    """Return every cell text of one table row."""

    values = []
    for column in range(table.columnCount()):
        item = table.item(row, column)
        values.append(item.text() if item is not None else "")
    return values


def test_empty_page_is_safe(qapp):
    page = results_page.ResultsPage()
    try:
        assert page.tabs.count() == 4
        assert page.current_scope() == types.SCOPE_OBJECT
        assert page.scope_combo.isHidden() is True
        assert page.selected_sample_id() is None
        for key, _title in results_page.SUMMARY_FIELDS:
            assert page.summary_text(key) == results_page.DASH
        assert page.class_table.rowCount() == 0
        assert page.cluster_list.count() == 0
        assert page.duplicate_table.rowCount() == 0
        assert page.issue_table.rowCount() == 0
        assert page.overview_scatter.point_count() == 0
        assert page.issue_preview_label.text() == (
            results_page.PREVIEW_EMPTY_HINT
        )
        assert page.issue_preview_grid.thumbnail_cells() == []
        assert page.cluster_preview.current_sample_id() is None
        assert page.duplicate_preview.current_sample_id() is None
        assert page.issue_detail_preview.current_sample_id() is None
        page.set_result(None)
        assert page.cluster_list.count() == 0
        page.set_scope("not-a-scope")
        assert page.current_scope() == types.SCOPE_OBJECT
        page.copy_selected_path()
        assert page.status_text()
        back = []
        exported = []
        page.back_requested.connect(lambda: back.append(1))
        page.export_requested.connect(lambda: exported.append(1))
        page.back_button.click()
        page.export_button.click()
        assert back == [1]
        assert exported == [1]
    finally:
        page.deleteLater()


def test_summary_card_reads_the_frozen_schema(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        assert page.summary_text("target_samples") == "3"
        assert page.summary_text("background_samples") == "1"
        assert page.summary_text("classes") == "2"
        assert page.summary_text("clusters") == "2"
        assert page.summary_text("duplicate_rate") == "33.0%"
        assert page.summary_text("mislabel") == "1"
        assert page.summary_text("health") == "86.5"
        page.set_result(make_result(summary={}))
        for key, _title in results_page.SUMMARY_FIELDS:
            assert page.summary_text(key) == results_page.DASH
        page.set_result(make_result())
        page.clear()
        assert page.summary_text("target_samples") == (
            results_page.DASH
        )
        assert page.overview_scatter.point_count() == 0
    finally:
        page.deleteLater()


def test_cluster_count_falls_back_to_the_background_scope(qapp):
    page = results_page.ResultsPage()
    try:
        summary = make_summary()
        del summary["object"]["cluster_count"]
        page.set_result(make_result(summary=summary))
        assert page.summary_text("clusters") == "1"
    finally:
        page.deleteLater()


def test_scope_switch_rebuilds_the_tabs(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        assert page.scope_combo.isVisibleTo(page) is True
        assert page.scope_combo.count() == len(types.SCOPES)
        assert page.current_scope() == types.SCOPE_OBJECT
        assert page.cluster_list.count() == 2
        assert page.tabs.count() == 4
        page.set_scope(types.SCOPE_BACKGROUND)
        assert page.current_scope() == types.SCOPE_BACKGROUND
        assert page.scope_combo.currentData() == (
            types.SCOPE_BACKGROUND
        )
        assert page.cluster_list.count() == 1
        page.set_scope(types.SCOPE_OBJECT)
        assert page.cluster_list.count() == 2
    finally:
        page.deleteLater()


def test_overview_scatter_follows_the_scope(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        assert page.overview_scatter.point_count() == 3
        assert "PCA 散点" in page.scatter_hint.text()
        opened = []
        page.open_in_main_requested.connect(opened.append)
        page.overview_scatter.point_clicked.emit(0)
        assert opened[-1] == os.path.join(DATASET_DIR, "a.jpg")
        page.overview_scatter.point_clicked.emit(99)
        assert opened[-1] == ""
        page.set_scope(types.SCOPE_BACKGROUND)
        assert page.overview_scatter.point_count() == 1
        page.set_result(None)
        assert page.overview_scatter.point_count() == 0
    finally:
        page.deleteLater()


def test_cluster_selection_refreshes_the_member_grid(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        assert page.cluster_list.count() == 2
        page.cluster_list.setCurrentRow(0)
        assert page.cluster_grid.total_count() == 2
        assert page.cluster_grid.shown_count() == 2
        cells = page.cluster_grid.thumbnail_cells()
        assert [cell.sample_id for cell in cells] == [
            "object:a.jpg#0",
            "object:b.jpg#0",
        ]
        assert all("car" in cell.caption_text() for cell in cells)
        assert "主类 car" in page.cluster_detail_label.text()
        assert "张图片" not in page.cluster_detail_label.text()
        assert page.cluster_class_table.rowCount() == 1
        page.cluster_list.setCurrentRow(1)
        assert page.cluster_grid.total_count() == 1
        assert [
            cell.sample_id
            for cell in page.cluster_grid.thumbnail_cells()
        ] == ["object:c.jpg#0"]
        assert "dog" in (
            page.cluster_grid.thumbnail_cells()[0].caption_text()
        )
        assert "主类 dog" in page.cluster_detail_label.text()
    finally:
        page.deleteLater()


def test_duplicate_selection_fills_the_member_grid(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        assert page.duplicate_table.rowCount() == 1
        values = table_texts(page.duplicate_table, 0)
        assert values[1] == "2"
        assert values[2] == "否"
        assert "1 个重复组" in page.duplicate_hint.text()
        page.duplicate_table.setCurrentCell(0, 0)
        assert page.duplicate_grid.total_count() == 2
        assert [
            cell.sample_id
            for cell in page.duplicate_grid.thumbnail_cells()
        ] == ["object:a.jpg#0", "object:b.jpg#0"]
        assert page.duplicate_grid.select_sample("object:b.jpg#0")
        assert page.selected_sample_id() is None
    finally:
        page.deleteLater()




def test_duplicate_group_shows_one_card_per_image(qapp, ca_work):
    relpath = "pair.png"
    _path, first, second = _write_two_target_image(ca_work, relpath)
    result = _make_two_target_result(ca_work, relpath, first, second)
    other = types.SampleSpec(
        sample_id="object:other.png#0",
        scope=types.SCOPE_OBJECT,
        kind=types.KIND_TARGET,
        image_path=os.path.join(ca_work, "other.png"),
        image_relpath="other.png",
        label="dog",
        shape_index=0,
        bbox=(1.0, 1.0, 9.0, 9.0),
    )
    result.dataset.samples.append(other)
    result.object_analysis.duplicates = [
        types.DuplicateGroup(
            group_id=0,
            scope=types.SCOPE_OBJECT,
            kind="embedding",
            members=(
                "object:pair.png#0",
                "object:pair.png#1",
                "object:other.png#0",
            ),
            min_sim=0.97,
            max_sim=0.99,
            labels={"car": 2, "dog": 1},
            cross_class=True,
            representative="object:pair.png#0",
        )
    ]
    page = results_page.ResultsPage()
    try:
        page.set_result(result)
        header = page.duplicate_table.horizontalHeaderItem(1)
        assert header is not None
        assert header.text() == "图片数"
        values = table_texts(page.duplicate_table, 0)
        assert values[1] == "2"
        assert values[2] == "是"
        assert values[4] == "car 1 / dog 1"
        assert "按图片合并" in page.duplicate_hint.text()
        page.duplicate_table.setCurrentCell(0, 0)
        assert page.duplicate_grid.total_count() == 2
        assert [
            cell.sample_id
            for cell in page.duplicate_grid.thumbnail_cells()
        ] == ["object:pair.png#0", "object:other.png#0"]
        assert page.duplicate_grid.current_sample_id() == (
            "object:pair.png#0"
        )
    finally:
        page.deleteLater()


def test_issue_table_is_sorted_by_descending_score(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        assert page.issue_table.rowCount() == 3
        scores = [
            float(table_texts(page.issue_table, row)[3])
            for row in range(3)
        ]
        assert scores == [0.9, 0.5, 0.2]
        assert scores == sorted(scores, reverse=True)
        first = table_texts(page.issue_table, 0)
        assert first[0] == "疑似错标"
        assert first[2] == "car"
        assert "b.jpg" in first[1]
        second = table_texts(page.issue_table, 1)
        assert second[0] == "离群（远离类中心）"
        third = table_texts(page.issue_table, 2)
        assert third[0] == "近邻标签不一致"
        assert "3 个疑似问题" in page.issue_hint.text()
    finally:
        page.deleteLater()


def test_double_clicks_emit_the_image_path(qapp):
    page = results_page.ResultsPage()
    try:
        opened = []
        page.open_in_main_requested.connect(opened.append)
        page.set_result(make_result())
        page.issue_table.cellDoubleClicked.emit(0, 0)
        assert opened[-1] == os.path.join(
            DATASET_DIR, "b.jpg"
        )
        page.issue_table.cellDoubleClicked.emit(2, 0)
        assert opened[-1] == os.path.join(
            DATASET_DIR, "a.jpg"
        )
        page.duplicate_table.cellDoubleClicked.emit(0, 0)
        assert opened[-1] == os.path.join(
            DATASET_DIR, "a.jpg"
        )
        page.cluster_grid.activated.emit("object:c.jpg#0")
        assert opened[-1] == os.path.join(
            DATASET_DIR, "c.jpg"
        )
        page.cluster_grid.activated.emit("unknown#sample")
        assert opened[-1] == ""
        page.issue_table.cellDoubleClicked.emit(99, 0)
        assert opened[-1] == ""
    finally:
        page.deleteLater()


class AcceptedDialog:
    """Stand in for the modal re-analysis dialog that accepts."""

    def __init__(self, analysis, parent=None):
        self._analysis = analysis

    def exec(self):
        return QtWidgets.QDialog.DialogCode.Accepted

    def analysis_options(self):
        from dataclasses import replace

        return replace(self._analysis, knn_k=11)

    def deleteLater(self):
        pass


class RejectedDialog(AcceptedDialog):
    """Stand in for the modal re-analysis dialog that cancels."""

    def exec(self):
        return QtWidgets.QDialog.DialogCode.Rejected


def test_reanalyze_emits_the_accepted_options(qapp, monkeypatch):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        seen = []
        page.reanalyze_requested.connect(seen.append)
        monkeypatch.setattr(
            results_page, "ReanalysisDialog", AcceptedDialog
        )
        page.reanalyze_button.click()
        assert len(seen) == 1
        options = seen[0]
        assert isinstance(options, config.AnalysisOptions)
        assert options.knn_k == 11
        assert options.min_class_samples == (
            config.AnalysisOptions().min_class_samples
        )
        monkeypatch.setattr(
            results_page, "ReanalysisDialog", RejectedDialog
        )
        page.reanalyze_button.click()
        assert len(seen) == 1
    finally:
        page.deleteLater()


def test_busy_disables_the_actions(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_busy(True)
        assert page.is_busy() is True
        assert page.reanalyze_button.isEnabled() is False
        assert page.export_button.isEnabled() is False
        page.set_busy(False)
        assert page.is_busy() is False
        assert page.reanalyze_button.isEnabled() is True
        assert page.export_button.isEnabled() is True
    finally:
        page.deleteLater()


def test_copy_selected_path_uses_the_clipboard(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        page.tabs.setCurrentIndex(results_page.TAB_CLUSTER)
        page.cluster_list.setCurrentRow(0)
        assert page.cluster_grid.select_sample("object:a.jpg#0")
        assert page.selected_sample_id() == "object:a.jpg#0"
        page.copy_selected_path()
        clipboard = QtWidgets.QApplication.clipboard()
        assert clipboard.text() == os.path.join(
            DATASET_DIR, "a.jpg"
        )
        assert "已复制路径" in page.status_text()
        page.cluster_grid.clear()
        page.cluster_list.setCurrentRow(-1)
        page.copy_selected_path()
        assert "请先选择一个样本" in page.status_text()
    finally:
        page.deleteLater()


def test_scope_combo_is_hidden_with_one_scope(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result(background=False))
        assert page.scope_combo.isHidden() is True
        assert page.current_scope() == types.SCOPE_OBJECT
        assert page.cluster_list.count() == 2
    finally:
        page.deleteLater()


def _write_patch_image(path):
    """Write a gray image with one bright target patch and return it."""

    from PIL import Image, ImageDraw

    picture = Image.new("RGB", CROP_IMAGE_SIZE, (110, 110, 110))
    draw = ImageDraw.Draw(picture)
    draw.rectangle(
        [CROP_BBOX[0], CROP_BBOX[1], CROP_BBOX[2], CROP_BBOX[3]],
        fill=(235, 235, 235),
    )
    picture.save(path)
    return str(path)


def _rect_shape(label, box):
    """Return one LabelMe rectangle shape."""

    return {
        "label": label,
        "points": [
            [box[0], box[1]],
            [box[2], box[1]],
            [box[2], box[3]],
            [box[0], box[3]],
        ],
        "group_id": None,
        "description": "",
        "shape_type": "rectangle",
        "flags": {},
        "attributes": {},
    }


def _write_two_target_image(root, relpath, boxes=None):
    """Write one image with two targets plus its LabelMe json."""

    from PIL import Image, ImageDraw

    if boxes is None:
        first = (100, 100, 140, 140)
        second = (260, 170, 300, 210)
    else:
        first, second = boxes
    picture = Image.new("RGB", CROP_IMAGE_SIZE, (110, 110, 110))
    draw = ImageDraw.Draw(picture)
    for box in (first, second):
        draw.rectangle(
            [box[0], box[1], box[2], box[3]],
            fill=(235, 235, 235),
        )
    path = os.path.join(root, relpath)
    picture.save(path)
    document = {
        "version": "4.2.0",
        "flags": {},
        "shapes": [
            _rect_shape("car", first),
            _rect_shape("car", second),
        ],
        "imagePath": relpath,
        "imageData": None,
        "imageHeight": CROP_IMAGE_SIZE[1],
        "imageWidth": CROP_IMAGE_SIZE[0],
    }
    label_path = os.path.splitext(path)[0] + ".json"
    with open(label_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, ensure_ascii=False)
    return str(path), first, second


def _make_two_target_result(dataset_dir, relpath, first, second):
    """Build a result whose cluster has the two samples of one image."""

    samples = []
    for shape_index, bbox in enumerate((first, second)):
        samples.append(
            types.SampleSpec(
                sample_id="object:{}#{}".format(relpath, shape_index),
                scope=types.SCOPE_OBJECT,
                kind=types.KIND_TARGET,
                image_path=os.path.join(dataset_dir, relpath),
                image_relpath=relpath,
                label="car",
                shape_index=shape_index,
                bbox=tuple(float(value) for value in bbox),
                width=CROP_IMAGE_SIZE[0],
                height=CROP_IMAGE_SIZE[1],
            )
        )
    cluster = types.ClusterInfo(
        cluster_id=0,
        scope=types.SCOPE_OBJECT,
        size=len(samples),
        label_distribution={"car": len(samples)},
        purity=1.0,
        entropy=0.0,
        dominant_label="car",
        mean_intra_cos=1.0,
        nearest_cluster_cos=0.0,
        representatives=(samples[0].sample_id,),
    )
    analysis = types.AnalysisResult(
        scope=types.SCOPE_OBJECT,
        clusters=[cluster],
        cluster_of={
            sample.sample_id: 0 for sample in samples
        },
        scatter_xy=np.array([[0.0, 0.0]], np.float32),
    )
    return types.ClusterResult(
        dataset=types.DatasetIndex(
            dataset_dir=dataset_dir,
            samples=samples,
            classes={"car": len(samples)},
        ),
        object_analysis=analysis,
        summary={},
    )


def _make_crop_result(dataset_dir, relpath):
    """Build a one target result whose sample points at a real image."""

    sample = types.SampleSpec(
        sample_id="object:{}#0".format(relpath),
        scope=types.SCOPE_OBJECT,
        kind=types.KIND_TARGET,
        image_path=os.path.join(dataset_dir, relpath),
        image_relpath=relpath,
        label="car",
        bbox=CROP_BBOX,
        width=CROP_IMAGE_SIZE[0],
        height=CROP_IMAGE_SIZE[1],
    )
    cluster = types.ClusterInfo(
        cluster_id=0,
        scope=types.SCOPE_OBJECT,
        size=1,
        label_distribution={"car": 1},
        purity=1.0,
        entropy=0.0,
        dominant_label="car",
        mean_intra_cos=1.0,
        nearest_cluster_cos=0.0,
        representatives=(sample.sample_id,),
    )
    analysis = types.AnalysisResult(
        scope=types.SCOPE_OBJECT,
        clusters=[cluster],
        cluster_of={sample.sample_id: 0},
        scatter_xy=np.array([[0.0, 0.0]], np.float32),
    )
    return types.ClusterResult(
        dataset=types.DatasetIndex(
            dataset_dir=dataset_dir,
            samples=[sample],
            classes={"car": 1},
        ),
        object_analysis=analysis,
        summary={},
    )


def test_target_samples_carry_a_crop_box(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        item = page._grid_item("object:a.jpg#0")
        assert isinstance(item, thumbnails.ThumbnailItem)
        assert item.crop == OBJECT_BBOX
        assert item.path == os.path.join(DATASET_DIR, "a.jpg")
        assert "car" in item.caption
        background = page._grid_item("background:d.jpg#-1")
        assert background.crop is None
        assert page._crop_for("unknown#sample") is None
    finally:
        page.deleteLater()


def test_thumbnail_of_a_target_shows_context_and_the_box(
    qapp, ca_work
):
    path = _write_patch_image(os.path.join(ca_work, "patch.png"))
    page = results_page.ResultsPage()
    try:
        page.set_result(_make_crop_result(ca_work, "patch.png"))
        item = page._grid_item("object:patch.png#0")
        assert item.path == path
        assert item.crop == CROP_BBOX
        page.cluster_list.setCurrentRow(0)
        cell = page.cluster_grid.thumbnail_cells()[0]
        assert wait_until(lambda: cell.image_pixmap() is not None)
        image = cell.image_pixmap().toImage()
        assert (image.width(), image.height()) == (160, 160)
        target = image.pixelColor(
            image.width() // 2, image.height() // 2
        )
        assert target.red() > 180 and target.green() > 180
        corner = image.pixelColor(1, 1)
        assert corner.red() < 170 and corner.green() < 170
    finally:
        page.deleteLater()


def test_cluster_tab_tracks_the_large_preview(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        page.cluster_list.setCurrentRow(0)
        assert page.cluster_preview.current_sample_id() == (
            "object:a.jpg#0"
        )
        assert "a.jpg" in page.cluster_preview_label.text()
        assert page.cluster_grid.select_sample("object:b.jpg#0")
        assert page.cluster_preview.current_sample_id() == (
            "object:b.jpg#0"
        )
        page.cluster_list.setCurrentRow(1)
        assert page.cluster_preview.current_sample_id() == (
            "object:c.jpg#0"
        )
        page.set_scope(types.SCOPE_BACKGROUND)
        assert page.cluster_preview.current_sample_id() == (
            "background:d.jpg#-1"
        )
        page.set_result(None)
        assert page.cluster_preview.current_sample_id() is None
    finally:
        page.deleteLater()


def test_cluster_preview_shows_the_whole_image(qapp, ca_work):
    _write_patch_image(os.path.join(ca_work, "big.png"))
    page = results_page.ResultsPage()
    try:
        page.set_result(_make_crop_result(ca_work, "big.png"))
        assert page.cluster_grid.select_sample("object:big.png#0")
        assert wait_until(page.cluster_preview.has_image)
        assert page.cluster_preview.current_sample_id() == (
            "object:big.png#0"
        )
        text = page.cluster_preview_label.text()
        assert "big.png" in text
        assert "400×300" in text
        rect = page.cluster_preview.image_rect()
        assert rect.width() > 0 and rect.height() > 0
        ratio = rect.width() / rect.height()
        assert abs(ratio - 4.0 / 3.0) < 0.05
        assert page.cluster_preview.bbox_rect() is not None
    finally:
        page.deleteLater()


def test_preview_marks_the_other_annotations_and_focuses(
    qapp, ca_work
):
    relpath = "pair.png"
    _path, first, second = _write_two_target_image(ca_work, relpath)
    page = results_page.ResultsPage()
    try:
        page.resize(1200, 900)
        page.show()
        qapp.processEvents()
        page.set_result(
            _make_two_target_result(ca_work, relpath, first, second)
        )
        page.cluster_list.setCurrentRow(0)
        assert page.cluster_grid.select_sample("object:pair.png#0")
        assert wait_until(page.cluster_preview.has_image)
        preview = page.cluster_preview
        assert preview.current_sample_id() == "object:pair.png#0"
        expected = tuple(float(value) for value in second)
        assert preview.other_boxes() == [expected]
        assert len(preview.other_box_rects()) == 1
        assert preview.zoom() == preview.focus_zoom()
        assert preview.zoom() > 1.0
        box = preview.bbox_rect()
        assert box is not None
        center = preview.rect().center()
        assert abs(box.center().x() - center.x()) < 4.0
        assert abs(box.center().y() - center.y()) < 4.0
        assert page.cluster_grid.total_count() == 1
        assert page.cluster_grid.select_sample("object:pair.png#1") is False
        assert preview.current_sample_id() == "object:pair.png#0"
    finally:
        page.deleteLater()


def test_cluster_grid_shows_one_card_per_image(qapp, ca_work):
    relpath = "pair.png"
    _path, first, second = _write_two_target_image(ca_work, relpath)
    page = results_page.ResultsPage()
    try:
        page.set_result(
            _make_two_target_result(ca_work, relpath, first, second)
        )
        assert page.cluster_grid.total_count() == 1
        assert page.cluster_grid.sample_ids() == ["object:pair.png#0"]
        assert page.cluster_preview.current_sample_id() == (
            "object:pair.png#0"
        )
        detail = page.cluster_detail_label.text()
        assert "2 个成员" in detail
        assert "1 张图片" in detail
        members = page.cluster_members_label.text()
        assert "成员 2 个" in members
        assert "1 张图片" in members
        assert page.cluster_grid.select_sample("object:pair.png#1") is False
    finally:
        page.deleteLater()


def test_cluster_grid_keeps_the_largest_target(qapp, ca_work):
    relpath = "pair.png"
    small = (100, 100, 130, 130)
    large = (220, 140, 320, 240)
    _path, first, second = _write_two_target_image(
        ca_work, relpath, boxes=(small, large)
    )
    page = results_page.ResultsPage()
    try:
        page.set_result(
            _make_two_target_result(ca_work, relpath, first, second)
        )
        assert page.cluster_grid.sample_ids() == ["object:pair.png#1"]
        cluster = page._scope_clusters[0]
        assert page._cluster_members(cluster) == [
            "object:pair.png#0",
            "object:pair.png#1",
        ]
        assert page._cluster_cards(cluster) == ["object:pair.png#1"]
        assert page.cluster_preview.current_sample_id() == (
            "object:pair.png#1"
        )
        item = page._grid_item("object:pair.png#1")
        assert item.crop == tuple(
            float(value) for value in second
        )
    finally:
        page.deleteLater()


def test_auto_focus_button_controls_the_large_preview(qapp, ca_work):
    relpath = "pair.png"
    _path, first, second = _write_two_target_image(ca_work, relpath)
    page = results_page.ResultsPage()
    try:
        page.resize(1200, 900)
        page.show()
        qapp.processEvents()
        page.set_result(
            _make_two_target_result(ca_work, relpath, first, second)
        )
        assert page.focus_button.isChecked() is True
        page.cluster_list.setCurrentRow(0)
        assert page.cluster_grid.select_sample("object:pair.png#0")
        assert wait_until(page.cluster_preview.has_image)
        assert page.cluster_preview.zoom() > 1.0
        page.focus_button.setChecked(False)
        qapp.processEvents()
        assert page.cluster_preview.focus_on_load() is False
        assert page.duplicate_preview.focus_on_load() is False
        assert page.issue_detail_preview.focus_on_load() is False
        assert page.cluster_preview.zoom() == 1.0
        assert page.cluster_grid.select_sample("object:pair.png#0")
        assert wait_until(
            lambda: page.cluster_preview.current_sample_id()
            == "object:pair.png#0"
            and page.cluster_preview.has_image()
        )
        assert page.cluster_preview.zoom() == 1.0
        page.focus_button.setChecked(True)
        qapp.processEvents()
        assert page.cluster_preview.zoom() > 1.0
    finally:
        page.deleteLater()


def test_duplicate_tab_tracks_the_large_preview(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        page.tabs.setCurrentIndex(results_page.TAB_DUPLICATES)
        page.duplicate_table.setCurrentCell(0, 0)
        assert page.duplicate_preview.current_sample_id() == (
            "object:a.jpg#0"
        )
        assert "a.jpg" in page.duplicate_preview_label.text()
        assert page.duplicate_grid.select_sample("object:b.jpg#0")
        assert page.duplicate_preview.current_sample_id() == (
            "object:b.jpg#0"
        )
    finally:
        page.deleteLater()


def test_issue_tab_tracks_the_large_preview(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        page.tabs.setCurrentIndex(results_page.TAB_ISSUES)
        assert page.issue_detail_preview.current_sample_id() == (
            "object:b.jpg#0"
        )
        assert "b.jpg" in page.issue_detail_preview_label.text()
        assert page.issue_preview_grid.select_sample("object:c.jpg#0")
        assert page.issue_detail_preview.current_sample_id() == (
            "object:c.jpg#0"
        )
    finally:
        page.deleteLater()


def test_selecting_a_thumbnail_opens_the_main_window(qapp):
    page = results_page.ResultsPage()
    try:
        opened = []
        page.open_in_main_requested.connect(opened.append)
        page.set_result(make_result())
        assert opened == []
        page.cluster_list.setCurrentRow(1)
        assert page.cluster_preview.current_sample_id() == (
            "object:c.jpg#0"
        )
        assert opened[-1] == os.path.join(DATASET_DIR, "c.jpg")
        page.cluster_list.setCurrentRow(0)
        assert page.cluster_preview.current_sample_id() == (
            "object:a.jpg#0"
        )
        assert opened[-1] == os.path.join(DATASET_DIR, "a.jpg")
        assert page.cluster_grid.select_sample("object:b.jpg#0")
        assert opened[-1] == os.path.join(DATASET_DIR, "b.jpg")
    finally:
        page.deleteLater()


def test_issue_selection_opens_the_main_window(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        opened = []
        page.open_in_main_requested.connect(opened.append)
        page.tabs.setCurrentIndex(results_page.TAB_ISSUES)
        page.issue_table.setCurrentCell(1, 0)
        assert page.issue_detail_preview.current_sample_id() == (
            "object:c.jpg#0"
        )
        assert opened[-1] == os.path.join(DATASET_DIR, "c.jpg")
        assert page.issue_preview_grid.select_sample("object:a.jpg#0")
        assert opened[-1] == os.path.join(DATASET_DIR, "a.jpg")
    finally:
        page.deleteLater()


def test_duplicate_selection_opens_the_main_window(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        opened = []
        page.open_in_main_requested.connect(opened.append)
        page.tabs.setCurrentIndex(results_page.TAB_DUPLICATES)
        page.duplicate_table.setCurrentCell(0, 0)
        assert opened[-1] == os.path.join(DATASET_DIR, "a.jpg")
        assert page.duplicate_grid.select_sample("object:b.jpg#0")
        assert opened[-1] == os.path.join(DATASET_DIR, "b.jpg")
    finally:
        page.deleteLater()


def test_issue_preview_lists_the_nearest_neighbours(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        assert page.issue_table.currentRow() == 0
        cells = page.issue_preview_grid.thumbnail_cells()
        assert [cell.sample_id for cell in cells] == [
            "object:b.jpg#0",
            "object:a.jpg#0",
            "object:c.jpg#0",
        ]
        captions = [cell.caption_text() for cell in cells]
        assert "本样本" in captions[0]
        assert "近邻1" in captions[1]
        assert "近邻2" in captions[2]
        text = page.issue_preview_label.text()
        assert "疑似错标" in text
        assert "最近 2 个近邻" in text
        assert "0.71" in text
        page.issue_table.setCurrentCell(1, 0)
        assert [
            cell.sample_id
            for cell in page.issue_preview_grid.thumbnail_cells()
        ] == ["object:c.jpg#0", "object:a.jpg#0"]
        assert "最近 1 个近邻" in page.issue_preview_label.text()
    finally:
        page.deleteLater()


def test_issue_preview_without_nearest_data(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        page.issue_table.setCurrentCell(2, 0)
        assert [
            cell.sample_id
            for cell in page.issue_preview_grid.thumbnail_cells()
        ] == ["object:a.jpg#0"]
        assert results_page.PREVIEW_NO_NEAREST in (
            page.issue_preview_label.text()
        )
    finally:
        page.deleteLater()


def test_issue_preview_clears_with_an_empty_scope(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        page.set_scope(types.SCOPE_BACKGROUND)
        assert page.issue_table.rowCount() == 0
        assert page.issue_preview_grid.thumbnail_cells() == []
        assert page.issue_preview_label.text() == (
            results_page.PREVIEW_EMPTY_HINT
        )
    finally:
        page.deleteLater()


def test_scatter_hit_testing_and_clicks(qapp):
    widget = scatter.ScatterWidget()
    try:
        widget.resize(400, 300)
        points = np.array(
            [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]], np.float32
        )
        widget.set_data(
            points,
            ["#ff0000", (0, 255, 0), "#0000ff"],
            ["first", "second", "third"],
        )
        assert widget.point_count() == 3
        assert widget.drawn_count() == 3
        position = widget.point_position(1)
        assert position != QtCore.QPoint(-1, -1)
        assert widget.nearest_index(position) == 1
        assert widget.nearest_index(QtCore.QPoint(0, 0)) == -1
        assert widget.tooltip(1) == "second"
        clicked = []
        widget.point_clicked.connect(clicked.append)
        event = _mouse_event(position)
        widget.mousePressEvent(event)
        assert clicked == [1]
        pixmap = widget.grab()
        assert pixmap.isNull() is False
    finally:
        widget.deleteLater()


def _mouse_event(position):
    """Build a left button press event for the scatter widget."""

    point = QtCore.QPointF(position)
    return QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseButtonPress,
        point,
        point,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )


def test_scatter_downsampling_and_empty_state(qapp):
    widget = scatter.ScatterWidget()
    try:
        widget.resize(320, 240)
        rng = np.random.default_rng(3)
        points = rng.standard_normal((25000, 2)).astype(np.float32)
        widget.set_data(points, None, None)
        assert widget.point_count() == 25000
        assert 0 < widget.drawn_count() <= (
            scatter.MAX_POINTS_DRAWN
        )
        assert widget.grab().isNull() is False
        widget.set_data(None, None, None)
        assert widget.point_count() == 0
        assert widget.drawn_count() == 0
        assert widget.grab().isNull() is False
        clicked = []
        widget.point_clicked.connect(clicked.append)
        widget.mousePressEvent(
            _mouse_event(QtCore.QPoint(20, 20))
        )
        assert clicked == []
    finally:
        widget.deleteLater()


def test_scatter_numeric_colors_use_the_palette(qapp):
    widget = scatter.ScatterWidget()
    try:
        widget.resize(320, 240)
        points = np.array(
            [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]], np.float32
        )
        widget.set_data(
            points, np.array([0, 1, 1]), ["a", "b", "c"]
        )
        assert widget.point_count() == 3
        widget.set_color_mode("cluster", {0: "#ff0000"})
        assert widget.point_count() == 3
        assert widget.tooltip(2) == "c"
        assert widget.grab().isNull() is False
    finally:
        widget.deleteLater()


def _grid_cell(grid, sample_id):
    """Return the cell of one sample in a thumbnail grid, or None."""

    for cell in grid.thumbnail_cells():
        if cell.sample_id == sample_id:
            return cell
    return None


def test_mark_menu_toggles_the_delete_mark(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        assert page.mark_count() == 0
        assert page.mark_label.text() == "已标记删除 0 张"
        menu = page.mark_menu("object:a.jpg#0")
        assert menu is not None
        actions = menu.actions()
        assert [action.text() for action in actions] == [
            results_page.MARK_ACTION_TEXT
        ]
        actions[0].trigger()
        assert page.mark_count() == 1
        assert page.is_marked_sample("object:a.jpg#0") is True
        assert page.mark_label.text() == "已标记删除 1 张"
        assert "已标记删除" in page.status_text()
        menu = page.mark_menu("object:a.jpg#0")
        assert [action.text() for action in menu.actions()] == [
            results_page.UNMARK_ACTION_TEXT
        ]
        menu.actions()[0].trigger()
        assert page.mark_count() == 0
        assert page.is_marked_sample("object:a.jpg#0") is False
        assert "已取消标记" in page.status_text()
        assert page.mark_sample("unknown#sample") is False
        assert page.mark_menu("unknown#sample") is None
    finally:
        page.deleteLater()


def test_marks_are_shown_on_every_thumbnail_and_preview(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        assert page.mark_sample("object:b.jpg#0") is True
        cluster_cell = _grid_cell(page.cluster_grid, "object:b.jpg#0")
        assert cluster_cell is not None
        assert cluster_cell.is_marked() is True
        page.duplicate_table.setCurrentCell(0, 0)
        duplicate_cell = _grid_cell(
            page.duplicate_grid, "object:b.jpg#0"
        )
        assert duplicate_cell is not None
        assert duplicate_cell.is_marked() is True
        issue_cell = _grid_cell(
            page.issue_preview_grid, "object:b.jpg#0"
        )
        assert issue_cell is not None
        assert issue_cell.is_marked() is True
        assert page.cluster_preview.marked() is False
        assert page.issue_detail_preview.current_sample_id() == (
            "object:b.jpg#0"
        )
        assert page.issue_detail_preview.marked() is True
        assert page.mark_sample("object:b.jpg#0", False) is True
        assert issue_cell.is_marked() is False
        assert page.issue_detail_preview.marked() is False
    finally:
        page.deleteLater()


def test_marked_note_is_added_to_the_preview_line(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        page.cluster_list.setCurrentRow(0)
        assert page.cluster_preview.current_sample_id() == (
            "object:a.jpg#0"
        )
        page.mark_sample("object:a.jpg#0")
        assert page.cluster_preview.marked() is True
        assert results_page.PREVIEW_MARKED_NOTE in (
            page.cluster_preview_label.text()
        )
        page.mark_sample("object:a.jpg#0", False)
        assert page.cluster_preview.marked() is False
        assert results_page.PREVIEW_MARKED_NOTE not in (
            page.cluster_preview_label.text()
        )
    finally:
        page.deleteLater()


def test_marks_follow_the_dataset_but_not_a_new_one(qapp):
    page = results_page.ResultsPage()
    try:
        page.set_result(make_result())
        assert page.mark_sample("object:a.jpg#0") is True
        page.set_scope(types.SCOPE_BACKGROUND)
        assert page.mark_count() == 1
        page.set_scope(types.SCOPE_OBJECT)
        assert page.is_marked_sample("object:a.jpg#0") is True
        page.set_result(make_result())
        assert page.is_marked_sample("object:a.jpg#0") is True
        other = make_result()
        other.dataset.dataset_dir = "/other-dataset"
        page.set_result(other)
        assert page.mark_count() == 0
        page.mark_sample("object:a.jpg#0")
        page.clear()
        assert page.mark_count() == 0
        assert page.mark_label.text() == "已标记删除 0 张"
        assert page.marked_relpaths() == set()
    finally:
        page.deleteLater()


def test_export_zip_button_and_busy_state(qapp):
    page = results_page.ResultsPage()
    try:
        requested = []
        split_requested = []
        page.export_zip_requested.connect(lambda: requested.append(1))
        page.split_export_requested.connect(
            lambda: split_requested.append(1)
        )
        page.export_zip_button.click()
        page.split_export_button.click()
        assert requested == [1]
        assert split_requested == [1]
        assert page.export_zip_button.isEnabled() is True
        assert page.split_export_button.isEnabled() is True
        page.set_busy(True)
        assert page.export_zip_button.isEnabled() is False
        assert page.split_export_button.isEnabled() is False
        assert page.export_button.isEnabled() is False
        page.set_busy(False)
        assert page.export_zip_button.isEnabled() is True
        assert page.split_export_button.isEnabled() is True
        assert page.export_button.isEnabled() is True
    finally:
        page.deleteLater()
