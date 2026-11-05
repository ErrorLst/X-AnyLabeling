"""Tests of the configuration page and the re-analysis dialog.

Every widget is built offscreen; the scratch directory of the conftest
fixture is the only directory the tests touch, so the repository stays
clean.
"""

import os
from dataclasses import replace

from PyQt6 import QtTest, QtWidgets

from anylabeling.custom.cluster_analysis import config
from anylabeling.custom.cluster_analysis import settings as settings_module
from anylabeling.custom.cluster_analysis import types
from anylabeling.custom.cluster_analysis.ui import config_page
from anylabeling.custom.cluster_analysis.ui.reanalysis_dialog import (
    ReanalysisDialog,
)


def make_settings(store):
    """Wrap one QSettings store in the feature settings wrapper."""

    return settings_module.ClusterSettings(store)


def write_settings(store, **values):
    """Write raw values below the feature prefix of one store."""

    for key, value in values.items():
        store.setValue("custom/cluster_analysis/" + key, value)


def test_default_page_builds_every_control(qapp):
    page = config_page.ConfigPage()
    try:
        assert page.dataset_dir() == ""
        assert page.config() == config.ClusterConfig()
        assert page.status_text() == ""
        assert "尚未扫描" in page.scan_summary_label.text()
        assert "未检查" in page.model_status_text()
        assert page.start_button.isEnabled() is True
        assert page.close_button.isEnabled() is True
        assert page.cluster_k_spin.isEnabled() is False
        assert page.variant_combo.count() == len(
            config.MODEL_VARIANTS
        )
        assert page.input_size_combo.count() == len(
            config.INPUT_SIZES
        )
        assert page.device_combo.count() == len(config.DEVICES)
        assert page.cluster_algo_combo.count() == len(
            config.CLUSTER_ALGOS
        )
        for index in range(page.cluster_algo_combo.count()):
            assert page.cluster_algo_combo.itemData(index) == (
                config.CLUSTER_ALGOS[index]
            )
    finally:
        page.deleteLater()


def test_settings_are_loaded_into_the_controls(qapp, ca_settings_store):
    store, _ini = ca_settings_store
    write_settings(
        store,
        pad_ratio=0.25,
        min_object_px=12,
        low_res_px=48,
        point_half_size_px=16,
        merge_group_shapes=False,
        max_images=100,
        max_objects_per_image=50,
        variant="dinov2-base",
        input_size=336,
        batch_size=4,
        device="gpu",
        model_path_override="/tmp/local.onnx",
        dup_threshold=0.9,
        knn_k=7,
        min_class_samples=20,
        outlier_z=4.5,
        outlier_pct=0.1,
        cluster_algo="kmeans-manual",
        cluster_k=8,
        pca_dim=64,
        purity_threshold=0.8,
        min_cluster_size=6,
        seed=7,
    )
    page = config_page.ConfigPage(settings=make_settings(store))
    try:
        options = page.config()
        assert options.dataset.dataset_dir == ""
        assert options.dataset.pad_ratio == 0.25
        assert options.dataset.min_object_px == 12.0
        assert options.dataset.low_res_px == 48.0
        assert options.dataset.point_half_size_px == 16.0
        assert options.dataset.merge_group_shapes is False
        assert options.dataset.max_images == 100
        assert options.dataset.max_objects_per_image == 50
        assert options.model.variant == "dinov2-base"
        assert options.model.input_size == 336
        assert options.model.batch_size == 4
        assert options.model.device == "gpu"
        assert options.model.model_path_override == "/tmp/local.onnx"
        assert options.analysis.dup_threshold == 0.9
        assert options.analysis.knn_k == 7
        assert options.analysis.min_class_samples == 20
        assert options.analysis.outlier_z == 4.5
        assert options.analysis.outlier_pct == 0.1
        assert options.analysis.cluster_algo == "kmeans-manual"
        assert options.analysis.cluster_k == 8
        assert options.analysis.pca_dim == 64
        assert options.analysis.purity_threshold == 0.8
        assert options.analysis.min_cluster_size == 6
        assert options.analysis.seed == 7
        assert page.cluster_k_spin.isEnabled() is True
        assert "local" in page.model_status_text()
        assert "/tmp/local.onnx" in page.model_status_text()
    finally:
        page.deleteLater()


def test_config_round_trips_through_apply_config(qapp, ca_work):
    page = config_page.ConfigPage()
    try:
        original = config.ClusterConfig(
            dataset=config.DatasetOptions(
                dataset_dir=ca_work,
                pad_ratio=0.2,
                min_object_px=10.0,
                low_res_px=40.0,
                point_half_size_px=20.0,
                merge_group_shapes=False,
                max_images=10,
                max_objects_per_image=5,
            ),
            model=config.ModelOptions(
                variant="dinov2-with-registers-small",
                input_size=448,
                batch_size=2,
                device="gpu",
                mirror="https://mirror.invalid",
            ),
            analysis=config.AnalysisOptions(
                dup_threshold=0.9,
                knn_k=3,
                min_class_samples=4,
                outlier_z=2.5,
                outlier_pct=0.05,
                cluster_algo="agglomerative",
                cluster_k=7,
                pca_dim=32,
                purity_threshold=0.6,
                min_cluster_size=3,
                seed=99,
            ),
        )
        page.apply_config(original)
        assert page.dataset_dir() == ca_work
        assert page.config() == original
    finally:
        page.deleteLater()


def test_validate_reports_the_problems(qapp, ca_work):
    page = config_page.ConfigPage()
    try:
        assert page.validate() == ["请选择数据目录"]
        page.set_dataset_dir(os.path.join(ca_work, "missing"))
        problems = page.validate()
        assert any("数据目录不存在" in item for item in problems)
    finally:
        page.deleteLater()


def test_start_button_shows_errors_and_does_not_emit(qapp):
    page = config_page.ConfigPage()
    try:
        seen = []
        page.start_requested.connect(seen.append)
        page.start_button.click()
        assert seen == []
        assert "请选择数据目录" in page.status_text()
        assert "#c62828" in page.status_label.styleSheet()
    finally:
        page.deleteLater()


def test_start_emits_the_config_and_saves_the_settings(
    qapp, ca_work, ca_settings_store
):
    store, _ini = ca_settings_store
    page = config_page.ConfigPage(settings=make_settings(store))
    try:
        page.set_dataset_dir(ca_work)
        page.batch_size_spin.setValue(4)
        page.knn_k_spin.setValue(9)
        seen = []
        page.start_requested.connect(seen.append)
        page.start_button.click()
        assert len(seen) == 1
        payload = seen[0]
        assert isinstance(payload, config.ClusterConfig)
        assert payload.dataset.dataset_dir == ca_work
        assert payload.model.batch_size == 4
        assert payload.analysis.knn_k == 9
        reloaded = make_settings(store)
        assert reloaded.load_model().batch_size == 4
        assert reloaded.load_analysis().knn_k == 9
        assert page.status_text() == ""
    finally:
        page.deleteLater()


def test_directory_edits_are_debounced_into_one_scan(
    qapp, ca_work
):
    page = config_page.ConfigPage()
    try:
        seen = []
        page.scan_requested.connect(seen.append)
        page.set_dataset_dir("first-directory")
        QtTest.QTest.qWait(150)
        assert seen == []
        page.set_dataset_dir("second-directory")
        QtTest.QTest.qWait(150)
        assert seen == []
        assert page.scan_summary_label.text() == config_page.SCAN_TEXT
        QtTest.QTest.qWait(400)
        assert seen == ["second-directory"]
    finally:
        page.deleteLater()


def test_flush_pending_scan_emits_once(qapp, ca_work):
    page = config_page.ConfigPage()
    try:
        seen = []
        page.scan_requested.connect(seen.append)
        page.set_dataset_dir(ca_work)
        page.flush_pending_scan()
        assert seen == [ca_work]
        page.flush_pending_scan()
        assert seen == [ca_work]
    finally:
        page.deleteLater()


def test_use_current_directory_fills_the_field(qapp, ca_work):
    page = config_page.ConfigPage(
        current_dir_provider=lambda: ca_work
    )
    try:
        page.use_current_directory()
        assert page.dataset_dir() == ca_work
        assert ca_work in page.status_text()
        assert page.status_label.styleSheet() == ""
    finally:
        page.deleteLater()

    def failing_provider():
        raise RuntimeError("主窗口还没准备好")

    broken = config_page.ConfigPage(
        current_dir_provider=failing_provider
    )
    try:
        broken.use_current_directory()
        assert "读取主窗口当前目录失败" in broken.status_text()
        assert "#c62828" in broken.status_label.styleSheet()
    finally:
        broken.deleteLater()

    empty = config_page.ConfigPage(
        current_dir_provider=lambda: ""
    )
    try:
        empty.use_current_directory()
        assert "没有打开图片目录" in empty.status_text()
    finally:
        empty.deleteLater()

    missing = config_page.ConfigPage()
    try:
        missing.use_current_directory()
        assert "未连接主窗口" in missing.status_text()
    finally:
        missing.deleteLater()


def test_scan_summary_format_and_scanning_states(qapp):
    page = config_page.ConfigPage()
    try:
        stats = types.ScanStats(
            images=10,
            images_with_targets=6,
            object_samples=15,
            images_without_targets=4,
            orphan_json=2,
            bad_json=1,
        )
        page.set_scan_summary(stats, {"car": 10, "dog": 5})
        assert page.scan_summary_label.text() == (
            "10 张图片 / 有目标 6 张·目标样本 15 / 无目标 4 张 / "
            "2 个类别 / 孤儿 json 2 / 坏 json 1"
        )
        page.set_scan_summary(None)
        assert page.scan_summary_label.text() == (
            config_page.SCAN_TEXT
        )
        page.set_scan_summary(stats, {})
        page.set_scanning()
        assert page.scan_summary_label.text() == (
            config_page.SCAN_TEXT
        )
    finally:
        page.deleteLater()


def test_scan_error_is_red(qapp):
    page = config_page.ConfigPage()
    try:
        page.set_scan_error("扫描数据目录失败：权限不足")
        assert "权限不足" in page.scan_summary_label.text()
        assert "#c62828" in page.scan_summary_label.styleSheet()
    finally:
        page.deleteLater()


def test_model_variant_and_download_requests(qapp):
    page = config_page.ConfigPage()
    try:
        seen = []
        page.model_download_requested.connect(seen.append)
        assert page.selected_variant() == config.DEFAULT_VARIANT
        page.download_button.click()
        assert seen == [config.DEFAULT_VARIANT]
        second = config.variant_choices()[1][0]
        page.set_selected_variant(second)
        assert page.selected_variant() == second
        page.download_button.click()
        assert seen[-1] == second
    finally:
        page.deleteLater()


def test_local_model_selection_sets_the_override(
    qapp, ca_work, monkeypatch
):
    path = os.path.join(ca_work, "local.onnx")
    page = config_page.ConfigPage()
    try:
        seen = []
        page.model_download_requested.connect(seen.append)
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getOpenFileName",
            lambda *args, **kwargs: (path, "ONNX 模型 (*.onnx)"),
        )
        page.browse_local_model()
        assert seen == ["local"]
        assert page.model_path_override() == path
        assert "local" in page.model_status_text()
        assert path in page.model_status_text()
        assert page.config().model.model_path_override == path
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getOpenFileName",
            lambda *args, **kwargs: ("", ""),
        )
        page.browse_local_model()
        assert page.model_path_override() == path
    finally:
        page.deleteLater()


def test_open_cache_directory_reports_a_missing_folder(
    qapp, ca_work, monkeypatch
):
    page = config_page.ConfigPage()
    try:
        models_dir = os.path.join(ca_work, "models")
        monkeypatch.setattr(
            config_page.config_module,
            "models_dir",
            lambda: models_dir,
        )
        page.open_cache_directory()
        assert "尚未创建" in page.status_text()
        assert models_dir in page.status_text()
    finally:
        page.deleteLater()


def test_model_status_error_style(qapp):
    page = config_page.ConfigPage()
    try:
        page.set_model_status("下载失败：网络不可达", error=True)
        assert page.model_status_text() == "下载失败：网络不可达"
        assert "#c62828" in page.model_status_label.styleSheet()
        page.set_model_status("模型已就绪")
        assert page.model_status_label.styleSheet() == ""
    finally:
        page.deleteLater()


def test_cache_info_and_clear_confirmation(
    qapp, ca_work, monkeypatch
):
    page = config_page.ConfigPage()
    try:
        page.set_cache_info(12, 3 * 1024 * 1024, ca_work)
        text = page.cache_label.text()
        assert "12 条" in text
        assert "3.0 MB" in text
        assert ca_work in text
        seen = []
        page.cache_clear_requested.connect(lambda: seen.append(1))
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "question",
            lambda *args, **kwargs: (
                QtWidgets.QMessageBox.StandardButton.No
            ),
        )
        page.clear_cache_button.click()
        assert seen == []
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "question",
            lambda *args, **kwargs: (
                QtWidgets.QMessageBox.StandardButton.Yes
            ),
        )
        page.clear_cache_button.click()
        assert seen == [1]
    finally:
        page.deleteLater()


def test_busy_locks_the_form_but_keeps_close(qapp):
    page = config_page.ConfigPage()
    try:
        page.set_busy(True)
        assert page.is_busy() is True
        assert page.start_button.isEnabled() is False
        assert page.dataset_edit.isEnabled() is False
        assert page.variant_combo.isEnabled() is False
        assert page.close_button.isEnabled() is True
        page.set_busy(False)
        assert page.is_busy() is False
        assert page.start_button.isEnabled() is True
        assert page.dataset_edit.isEnabled() is True
    finally:
        page.deleteLater()


def test_save_settings_persists_without_a_run(
    qapp, ca_settings_store
):
    store, _ini = ca_settings_store
    page = config_page.ConfigPage(settings=make_settings(store))
    try:
        page.batch_size_spin.setValue(3)
        page.purity_threshold_spin.setValue(0.65)
        page.save_settings()
        reloaded = make_settings(store)
        assert reloaded.load_model().batch_size == 3
        assert reloaded.load_analysis().purity_threshold == 0.65
    finally:
        page.deleteLater()


def test_close_button_emits_close_requested(qapp):
    page = config_page.ConfigPage()
    try:
        seen = []
        page.close_requested.connect(lambda: seen.append(1))
        page.close_button.click()
        assert seen == [1]
    finally:
        page.deleteLater()


def test_reanalysis_dialog_round_trips_and_preserves_the_base(qapp):
    base = config.AnalysisOptions()
    dialog = ReanalysisDialog(base)
    try:
        assert dialog.dup_threshold_spin.minimum() == 0.5
        assert abs(
            dialog.dup_threshold_spin.maximum() - 0.999
        ) < 1e-9
        assert dialog.dup_threshold_spin.decimals() == 3
        assert dialog.knn_k_spin.minimum() == 1
        assert dialog.knn_k_spin.maximum() == 100
        assert dialog.outlier_z_spin.minimum() == 1.0
        assert dialog.outlier_z_spin.maximum() == 10.0
        assert dialog.outlier_pct_spin.maximum() == 50.0
        assert dialog.cluster_k_spin.minimum() == 0
        assert dialog.cluster_k_spin.maximum() == 100
        assert dialog.pca_dim_spin.maximum() == 1024
        assert dialog.purity_threshold_spin.maximum() == 1.0
        assert dialog.min_cluster_size_spin.minimum() == 2
        assert dialog.min_cluster_size_spin.maximum() == 10000
        assert dialog.cluster_k_spin.isEnabled() is False
        dialog.set_analysis_options(
            replace(
                base,
                dup_threshold=0.9,
                knn_k=9,
                outlier_z=5.0,
                outlier_pct=0.1,
                cluster_algo="kmeans-manual",
                cluster_k=6,
                pca_dim=64,
                purity_threshold=0.85,
                min_cluster_size=4,
            )
        )
        assert dialog.selected_algo() == "kmeans-manual"
        assert dialog.cluster_k_spin.isEnabled() is True
        options = dialog.analysis_options()
        assert options.dup_threshold == 0.9
        assert options.knn_k == 9
        assert options.outlier_z == 5.0
        assert options.outlier_pct == 0.1
        assert options.cluster_algo == "kmeans-manual"
        assert options.cluster_k == 6
        assert options.pca_dim == 64
        assert options.purity_threshold == 0.85
        assert options.min_cluster_size == 4
        assert options.min_class_samples == base.min_class_samples
        assert options.seed == base.seed
        dialog.dup_threshold_spin.setValue(10.0)
        assert dialog.analysis_options().dup_threshold == 0.999
        dialog.accept()
        assert (
            dialog.result()
            == QtWidgets.QDialog.DialogCode.Accepted
        )
    finally:
        dialog.deleteLater()


def test_reanalysis_dialog_rejects_unknown_algorithms(qapp):
    dialog = ReanalysisDialog(
        config.AnalysisOptions(cluster_algo="not-an-algorithm")
    )
    try:
        assert dialog.selected_algo() == config.CLUSTER_ALGOS[0]
        assert dialog.cluster_k_spin.isEnabled() is False
    finally:
        dialog.deleteLater()


def test_every_parameter_has_a_tooltip(qapp):
    page = config_page.ConfigPage()
    try:
        parameters = (
            page.dataset_edit,
            page.variant_combo,
            page.pad_ratio_spin,
            page.min_object_px_spin,
            page.low_res_px_spin,
            page.point_half_size_spin,
            page.merge_group_check,
            page.max_images_spin,
            page.max_objects_spin,
            page.input_size_combo,
            page.batch_size_spin,
            page.device_combo,
            page.seed_spin,
            page.dup_threshold_spin,
            page.knn_k_spin,
            page.min_class_samples_spin,
            page.outlier_z_spin,
            page.outlier_pct_spin,
            page.cluster_algo_combo,
            page.cluster_k_spin,
            page.pca_dim_spin,
            page.purity_threshold_spin,
            page.min_cluster_size_spin,
            page.clear_cache_button,
        )
        for widget in parameters:
            assert widget.toolTip().strip(), "missing tooltip: {}".format(
                type(widget).__name__
            )
        assert "悬停" in page.hint_label.text()
        assert "永久删除" in page.hint_label.text()
        assert "永久删除" in config_page.CACHE_CLEAR_QUESTION
    finally:
        page.deleteLater()


def test_config_page_uses_a_compact_two_column_grid(qapp):
    page = config_page.ConfigPage()
    try:
        assert isinstance(
            page.advanced_grid, QtWidgets.QGridLayout
        )
        assert isinstance(
            page.analysis_grid, QtWidgets.QGridLayout
        )
        assert page.advanced_grid.rowCount() <= 6
        assert page.analysis_grid.rowCount() <= 5
        # the dense layout must fit in the default window without a
        # tall scrolling form (the old one row per parameter form was
        # more than 1000 px high)
        assert page.content.sizeHint().height() <= 720
        for widget in (
            page.pad_ratio_spin,
            page.min_object_px_spin,
            page.batch_size_spin,
            page.dup_threshold_spin,
            page.knn_k_spin,
        ):
            assert widget.maximumWidth() <= 320
    finally:
        page.deleteLater()
