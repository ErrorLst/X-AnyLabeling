"""Tests of the DINOv2 feature extractor wrapper."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from anylabeling.custom.cluster_analysis import config, embedder, types

VARIANT = config.MODEL_VARIANTS["dinov2-small"]


def _patches(count=4, size=224, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((count, 3, size, size)).astype(np.float32)


def _embedder(ca_fakes, variant=None, dim=None, device="cpu", factory=None):
    variant = variant or VARIANT
    if factory is None:
        target_dim = variant.dim if dim is None else dim

        def factory(model_path, device_name):
            return ca_fakes.FakeOnnxSession(dim=target_dim)

    return embedder.DinoV2Embedder(
        "fake.onnx", variant, device=device, session_factory=factory
    )


def test_embed_batch_returns_normalized_features(ca_fakes):
    model = _embedder(ca_fakes)
    patches = _patches(4)
    vectors = model.embed_batch(patches)
    assert vectors.shape == (4, VARIANT.dim)
    assert vectors.dtype == np.float32
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_embed_batch_is_deterministic(ca_fakes):
    model = _embedder(ca_fakes)
    patches = _patches(4)
    first = model.embed_batch(patches)
    second = model.embed_batch(patches)
    assert np.array_equal(first, second)


def test_embed_batch_uses_the_cls_token(ca_fakes):
    model = _embedder(ca_fakes)
    patches = _patches(2)
    vectors = model.embed_batch(patches)
    expected = ca_fakes.FakeOnnxSession.vector_for(
        patches[0], VARIANT.dim
    )
    assert np.allclose(vectors[0], expected, atol=1e-6)
    assert not np.allclose(vectors[0], vectors[1])


def test_embed_batch_rejects_bad_shapes(ca_fakes):
    model = _embedder(ca_fakes)
    with pytest.raises(types.ClusterError):
        model.embed_batch(np.zeros((3, 224, 224), np.float32))
    with pytest.raises(types.ClusterError):
        model.embed_batch(np.zeros((2, 1, 224, 224), np.float32))


def test_embed_batch_of_an_empty_batch(ca_fakes):
    model = _embedder(ca_fakes)
    vectors = model.embed_batch(np.zeros((0, 3, 224, 224), np.float32))
    assert vectors.shape == (0, VARIANT.dim)
    assert vectors.dtype == np.float32


def test_embed_batch_reports_a_dimension_mismatch(ca_fakes):
    model = _embedder(ca_fakes, dim=128)
    with pytest.raises(types.ModelMismatchError):
        model.embed_batch(_patches(2))


def test_validate_accepts_a_matching_model(ca_fakes):
    model = _embedder(ca_fakes)
    description = model.validate()
    assert description["dim"] == VARIANT.dim
    assert description["input_name"] == "pixel_values"


def test_validate_rejects_a_wrong_feature_dimension(ca_fakes):
    model = _embedder(ca_fakes, dim=128)
    with pytest.raises(types.ModelMismatchError) as info:
        model.validate()
    assert "维度" in str(info.value)


def test_validate_rejects_a_non_rank_four_input(ca_fakes):
    class _FlatInput(ca_fakes.FakeOnnxSession):
        def get_input_shape(self):
            return [None, 3, 224]

    model = embedder.DinoV2Embedder(
        "fake.onnx",
        VARIANT,
        session_factory=lambda path, device: _FlatInput(),
    )
    with pytest.raises(types.ModelMismatchError):
        model.validate()


def test_validate_rejects_a_wrong_channel_count(ca_fakes):
    class _OneChannel(ca_fakes.FakeOnnxSession):
        def get_input_shape(self):
            return [None, 1, None, None]

    model = embedder.DinoV2Embedder(
        "fake.onnx",
        VARIANT,
        session_factory=lambda path, device: _OneChannel(),
    )
    with pytest.raises(types.ModelMismatchError):
        model.validate()


def test_validate_rejects_a_non_float_input(ca_fakes):
    class _OrtInputs:
        def get_inputs(self):
            return [SimpleNamespace(type="tensor(uint8)")]

    class _Uint8Session(ca_fakes.FakeOnnxSession):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.ort_session = _OrtInputs()

    model = embedder.DinoV2Embedder(
        "fake.onnx",
        VARIANT,
        session_factory=lambda path, device: _Uint8Session(),
    )
    with pytest.raises(types.ModelMismatchError):
        model.validate()


def test_gpu_failure_falls_back_to_cpu(ca_fakes):
    attempts = []

    def factory(model_path, device_name):
        attempts.append(device_name)
        if device_name == "gpu":
            raise RuntimeError("CUDA 不可用")
        return ca_fakes.FakeOnnxSession(dim=VARIANT.dim)

    model = embedder.DinoV2Embedder(
        "fake.onnx", VARIANT, device="gpu", session_factory=factory
    )
    assert model.device == "cpu"
    assert attempts == ["gpu", "cpu"]
    assert model.warnings
    assert model.describe()["device"] == "cpu"
    assert model.embed_batch(_patches(2)).shape == (2, VARIANT.dim)


def test_gpu_and_cpu_failure_raise(ca_fakes):
    def factory(model_path, device_name):
        raise RuntimeError("没有可用设备")

    with pytest.raises(types.ClusterError):
        embedder.DinoV2Embedder(
            "fake.onnx", VARIANT, device="gpu", session_factory=factory
        )


def test_cpu_failure_raises(ca_fakes):
    def factory(model_path, device_name):
        raise RuntimeError("文件损坏")

    with pytest.raises(types.ClusterError) as info:
        embedder.DinoV2Embedder(
            "fake.onnx", VARIANT, device="cpu", session_factory=factory
        )
    assert "文件损坏" in str(info.value)


def test_describe_contains_the_public_fields(ca_fakes):
    model = _embedder(ca_fakes)
    assert model.describe() == {
        "variant": VARIANT.key,
        "dim": VARIANT.dim,
        "registers": VARIANT.num_registers,
        "device": "cpu",
        "input_name": "pixel_values",
        "output_names": ["last_hidden_state"],
    }


def test_registers_variant_is_described(ca_fakes):
    variant = config.MODEL_VARIANTS["dinov2-with-registers-small"]
    model = _embedder(ca_fakes, variant=variant)
    assert model.describe()["registers"] == 4
    model.validate()
    assert model.embed_batch(_patches(2)).shape == (2, variant.dim)


def test_an_output_list_is_accepted(ca_fakes):
    class _ListSession(ca_fakes.FakeOnnxSession):
        def get_ort_inference(
            self, blob=None, inputs=None, extract=True, squeeze=False
        ):
            return [super().get_ort_inference(blob=blob)]

    model = embedder.DinoV2Embedder(
        "fake.onnx",
        VARIANT,
        session_factory=lambda path, device: _ListSession(),
    )
    assert model.embed_batch(_patches(2)).shape == (2, VARIANT.dim)


def test_inference_errors_are_wrapped(ca_fakes):
    class _BrokenSession(ca_fakes.FakeOnnxSession):
        def get_ort_inference(self, *args, **kwargs):
            raise RuntimeError("推理炸了")

    model = embedder.DinoV2Embedder(
        "fake.onnx",
        VARIANT,
        session_factory=lambda path, device: _BrokenSession(),
    )
    with pytest.raises(types.ClusterError):
        model.embed_batch(_patches(2))


def test_default_factory_reports_a_missing_model(ca_work):
    with pytest.raises(types.ClusterError):
        embedder.DinoV2Embedder(
            os.path.join(ca_work, "missing.onnx"), VARIANT
        )
