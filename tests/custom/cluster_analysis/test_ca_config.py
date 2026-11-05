"""Tests of the configuration defaults, validation and model registry."""

import dataclasses
import os

import pytest

from anylabeling.custom.cluster_analysis import config


def test_defaults_are_empty_and_valid_but_need_a_directory():
    conf = config.ClusterConfig()
    assert conf.dataset.dataset_dir == ""
    assert conf.model.variant == config.DEFAULT_VARIANT
    assert conf.model.input_size == 224
    assert conf.analysis.dup_threshold == pytest.approx(0.95)
    problems = config.validate_config(conf)
    assert problems == ["请选择数据目录"]


def test_valid_config_has_no_problems(ca_work):
    conf = config.ClusterConfig(
        dataset=config.DatasetOptions(dataset_dir=ca_work)
    )
    assert config.validate_config(conf) == []


def test_missing_directory_is_reported(ca_work):
    missing = os.path.join(ca_work, "nope")
    conf = config.ClusterConfig(
        dataset=config.DatasetOptions(dataset_dir=missing)
    )
    problems = config.validate_config(conf)
    assert any("不存在" in item for item in problems)


@pytest.mark.parametrize(
    "section, field, value",
    [
        ("dataset", "pad_ratio", 2.0),
        ("dataset", "min_object_px", 0.0),
        ("dataset", "max_images", -1),
        ("model", "variant", "not-a-model"),
        ("model", "input_size", 300),
        ("model", "batch_size", 0),
        ("model", "device", "tpu"),
        ("analysis", "dup_threshold", 0.1),
        ("analysis", "knn_k", 0),
        ("analysis", "min_class_samples", 1),
        ("analysis", "outlier_z", 0.5),
        ("analysis", "outlier_pct", 2.0),
        ("analysis", "cluster_algo", "dbscan"),
        ("analysis", "cluster_k", 101),
        ("analysis", "pca_dim", -1),
        ("analysis", "purity_threshold", 2.0),
        ("analysis", "min_cluster_size", 1),
        ("analysis", "seed", -1),
    ],
)
def test_invalid_values_are_reported(ca_work, section, field, value):
    base = config.ClusterConfig(
        dataset=config.DatasetOptions(dataset_dir=ca_work)
    )
    part = getattr(base, section)
    changed = dataclasses.replace(part, **{field: value})
    conf = dataclasses.replace(base, **{section: changed})
    assert config.validate_config(conf)


def test_local_model_override_must_exist(ca_work):
    base = config.ClusterConfig(
        dataset=config.DatasetOptions(dataset_dir=ca_work),
        model=config.ModelOptions(
            model_path_override=os.path.join(ca_work, "missing.onnx")
        ),
    )
    problems = config.validate_config(base)
    assert any("本地模型文件不存在" in item for item in problems)


def test_registry_entries_are_consistent():
    assert config.DEFAULT_VARIANT in config.MODEL_VARIANTS
    for key, variant in config.MODEL_VARIANTS.items():
        assert variant.key == key
        assert variant.size_bytes > 0
        assert len(variant.sha256) == 64
        assert all(char in "0123456789abcdef" for char in variant.sha256)
        assert len(variant.revision) == 40
        assert variant.dim in (384, 768)
        assert variant.filename.endswith(".onnx")


def test_registry_url_builder():
    variant = config.MODEL_VARIANTS["dinov2-small"]
    url = variant.build_url("https://hf-mirror.com/")
    assert url == (
        "https://hf-mirror.com/onnx-community/dinov2-small/resolve/"
        + variant.revision
        + "/onnx/model.onnx"
    )
    aux = variant.build_aux_url("https://hf-mirror.com", "config.json")
    assert aux.endswith("/config.json")


def test_mirror_resolution(monkeypatch):
    monkeypatch.delenv(config.ENV_MIRROR, raising=False)
    assert config.resolve_mirrors() == config.DEFAULT_MIRRORS
    assert config.resolve_mirrors("https://mirror.example/") == (
        "https://mirror.example",
    )
    monkeypatch.setenv(config.ENV_MIRROR, "https://env.example")
    assert config.resolve_mirrors() == ("https://env.example",)
    assert config.resolve_mirrors("https://arg.example") == (
        "https://arg.example",
    )


def test_config_roundtrip_through_dict(ca_work):
    conf = config.ClusterConfig(
        dataset=config.DatasetOptions(
            dataset_dir=ca_work, pad_ratio=0.2, max_images=5
        ),
        model=config.ModelOptions(
            variant="dinov2-base", input_size=336, batch_size=4
        ),
        analysis=config.AnalysisOptions(
            dup_threshold=0.97, pca_dim=64, cluster_k=7
        ),
    )
    restored = config.ClusterConfig.from_dict(conf.to_dict())
    assert restored == conf


def test_health_weights_sum_to_one_hundred():
    assert sum(config.HEALTH_WEIGHTS.values()) == pytest.approx(100.0)


def test_paths_live_below_the_work_directory(ca_work, monkeypatch):
    from anylabeling import config as app_config

    monkeypatch.setattr(
        app_config, "get_work_directory", lambda: str(ca_work)
    )
    root = config.data_root()
    assert root == os.path.join(str(ca_work), config.DATA_DIRNAME)
    assert config.cache_dir().startswith(root)
    variant = config.MODEL_VARIANTS["dinov2-small"]
    assert config.model_cache_path(variant).endswith("model.onnx")
    assert config.variant_dir(variant).endswith("dinov2-small")


def test_variant_choices_match_registry():
    choices = config.variant_choices()
    assert [key for key, _ in choices] == list(config.MODEL_VARIANTS)
    assert all(display for _, display in choices)


def test_describe_config_contains_versions(ca_work):
    conf = config.ClusterConfig(
        dataset=config.DatasetOptions(dataset_dir=ca_work)
    )
    described = config.describe_config(conf)
    assert described["feature_version"] == config.FEATURE_VERSION
    assert described["dataset"]["dataset_dir"] == ca_work
