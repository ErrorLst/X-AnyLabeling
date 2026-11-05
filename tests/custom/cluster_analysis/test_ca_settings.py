"""Tests of the QSettings backed parameter store."""

import pytest

from anylabeling.custom.cluster_analysis import config
from anylabeling.custom.cluster_analysis.settings import KEY_PREFIX
from anylabeling.custom.cluster_analysis.settings import ClusterSettings


def test_empty_store_returns_defaults(ca_settings_store):
    store, _path = ca_settings_store
    settings = ClusterSettings(store)
    assert settings.load_model() == config.ModelOptions()
    assert settings.load_analysis() == config.AnalysisOptions()
    assert settings.load_dataset_fields() == {
        "pad_ratio": 0.10,
        "min_object_px": 8.0,
        "low_res_px": 32.0,
        "point_half_size_px": 32.0,
        "merge_group_shapes": True,
        "max_images": 0,
        "max_objects_per_image": 0,
    }


def test_save_and_load_roundtrip(ca_settings_store):
    store, _path = ca_settings_store
    settings = ClusterSettings(store)
    dataset = config.DatasetOptions(
        dataset_dir="ignored",
        pad_ratio=0.2,
        min_object_px=12.0,
        merge_group_shapes=False,
        max_images=3,
    )
    model = config.ModelOptions(
        variant="dinov2-base",
        input_size=336,
        batch_size=4,
        device="cpu",
        model_path_override="C:/models/dino.onnx",
        mirror="https://mirror.example",
    )
    analysis = config.AnalysisOptions(
        dup_threshold=0.97,
        knn_k=8,
        pca_dim=64,
        cluster_algo="kmeans-manual",
        cluster_k=6,
        seed=11,
    )
    settings.save(dataset, model, analysis)

    reloaded = ClusterSettings(store)
    assert reloaded.load_model() == model
    assert reloaded.load_analysis() == analysis
    fields = reloaded.load_dataset_fields()
    assert fields["pad_ratio"] == pytest.approx(0.2)
    assert fields["min_object_px"] == pytest.approx(12.0)
    assert fields["merge_group_shapes"] is False
    assert fields["max_images"] == 3


def test_bad_values_fall_back_and_are_clamped(ca_settings_store):
    store, _path = ca_settings_store
    store.setValue(KEY_PREFIX + "dup_threshold", 2.0)
    store.setValue(KEY_PREFIX + "batch_size", "-5")
    store.setValue(KEY_PREFIX + "variant", "does-not-exist")
    store.setValue(KEY_PREFIX + "cluster_algo", "dbscan")
    store.setValue(KEY_PREFIX + "pca_dim", 99999)
    store.setValue(KEY_PREFIX + "input_size", 300)
    settings = ClusterSettings(store)
    model = settings.load_model()
    analysis = settings.load_analysis()
    assert analysis.dup_threshold == pytest.approx(0.999)
    assert model.batch_size == 1
    assert model.variant == config.DEFAULT_VARIANT
    assert analysis.cluster_algo == "kmeans-auto"
    assert analysis.pca_dim == 1024
    assert model.input_size == 224


def test_bool_string_values_are_normalised(ca_settings_store):
    store, _path = ca_settings_store
    store.setValue(KEY_PREFIX + "merge_group_shapes", "false")
    assert ClusterSettings(store).load_dataset_fields()[
        "merge_group_shapes"
    ] is False
    store.setValue(KEY_PREFIX + "merge_group_shapes", "1")
    assert ClusterSettings(store).load_dataset_fields()[
        "merge_group_shapes"
    ] is True
    store.setValue(KEY_PREFIX + "merge_group_shapes", "garbage")
    assert ClusterSettings(store).load_dataset_fields()[
        "merge_group_shapes"
    ] is True


def test_every_key_is_prefixed_and_directories_are_not_persisted(
    ca_settings_store,
):
    store, _path = ca_settings_store
    settings = ClusterSettings(store)
    settings.save(
        config.DatasetOptions(dataset_dir="D:/dataset"),
        config.ModelOptions(),
        config.AnalysisOptions(),
    )
    keys = [key for key in store.allKeys()]
    assert keys
    assert all(key.startswith(KEY_PREFIX) for key in keys)
    assert KEY_PREFIX + "dataset_dir" not in keys
    assert KEY_PREFIX + "export_dir" not in keys
