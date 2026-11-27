"""CPU/GPU provider selection tests for the shared ONNX session."""

from anylabeling.custom.model_validation import inference


class _FakeSession:
    calls = []

    def __init__(self, path, providers=None, sess_options=None):
        self.path = path
        self.providers = list(providers or [])
        type(self).calls.append(self.providers)


def test_cuda_provider_is_used_when_available(monkeypatch):
    import onnxruntime as ort

    _FakeSession.calls = []
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(ort, "InferenceSession", _FakeSession)
    session = inference.ThreadedOnnxSession(
        "model.onnx", "gpu", intra_op_threads=1
    )
    assert session.device_type == "gpu"
    assert "CUDAExecutionProvider" in session.providers


def test_cpu_is_used_without_cuda(monkeypatch):
    import onnxruntime as ort

    _FakeSession.calls = []
    monkeypatch.setattr(
        ort, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    monkeypatch.setattr(ort, "InferenceSession", _FakeSession)
    session = inference.ThreadedOnnxSession(
        "model.onnx", "gpu", intra_op_threads=1
    )
    assert session.device_type == "cpu"
    assert session.providers == ["CPUExecutionProvider"]


def test_cuda_failure_falls_back_to_cpu(monkeypatch):
    import onnxruntime as ort

    calls = []

    class _RaisingSession:
        def __init__(self, path, providers=None, sess_options=None):
            calls.append(list(providers or []))
            if providers and "CUDAExecutionProvider" in providers:
                raise RuntimeError("cuda unavailable")
            self.providers = list(providers or [])

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(ort, "InferenceSession", _RaisingSession)
    session = inference.ThreadedOnnxSession(
        "model.onnx", "gpu", intra_op_threads=1
    )
    assert session.device_type == "cpu"
    assert session.providers == ["CPUExecutionProvider"]
    assert len(calls) == 2
