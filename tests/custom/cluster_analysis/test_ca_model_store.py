"""Tests of the model cache, download and integrity helpers."""

import hashlib
import os
import tempfile

import pytest

from anylabeling.custom.cluster_analysis import config, model_store, types

PAYLOAD = bytes(range(256)) * 4


def _variant(payload=PAYLOAD):
    return config.ModelVariant(
        key="tiny",
        display_name="Tiny test model",
        repo="example/tiny",
        revision="0" * 40,
        filename="onnx/model.onnx",
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        dim=8,
    )


@pytest.fixture
def work_dir(ca_work, monkeypatch):
    from anylabeling import config as app_config

    monkeypatch.setattr(
        app_config, "get_work_directory", lambda: str(ca_work)
    )
    return ca_work


def _cache_path(variant):
    return config.model_cache_path(variant)


def _write(path, data):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)
    return path


def _read(path):
    with open(path, "rb") as handle:
        return handle.read()


def _fake_download(data, calls=None):
    def _download(url, part_path, progress, cancel):
        if calls is not None:
            calls.append(url)
        _write(part_path, data)
        if progress is not None:
            progress("model", len(data), len(data), "下载完成")

    return _download


def _trash_files(prefix):
    root = os.path.join(
        tempfile.gettempdir(), model_store.TRASH_DIRNAME
    )
    found = []
    for current, _dirs, files in os.walk(root):
        for name in files:
            if name.startswith(prefix):
                found.append(os.path.join(current, name))
    return found


class _Response:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status
        self.headers = {"Content-Length": str(len(payload))}
        self._offset = 0

    def read(self, size=-1):
        if size is None or size < 0:
            size = len(self.payload)
        chunk = self.payload[self._offset:self._offset + size]
        self._offset += len(chunk)
        return chunk

    def close(self):
        pass


def test_sha256_file_reads_the_whole_file(ca_work):
    path = _write(os.path.join(ca_work, "payload.bin"), PAYLOAD)
    assert model_store.sha256_file(path) == hashlib.sha256(
        PAYLOAD
    ).hexdigest()
    empty = _write(os.path.join(ca_work, "empty.bin"), b"")
    assert model_store.sha256_file(empty) == hashlib.sha256(b"").hexdigest()


def test_model_file_status_reports_the_three_states(work_dir):
    variant = _variant()
    assert model_store.model_file_status(variant) == (
        "missing",
        _cache_path(variant),
    )
    _write(_cache_path(variant), PAYLOAD)
    assert model_store.model_file_status(variant) == (
        "ready",
        _cache_path(variant),
    )
    _write(_cache_path(variant), PAYLOAD[:-5])
    assert model_store.model_file_status(variant)[0] == "missing"
    override = _write(os.path.join(work_dir, "mine.onnx"), PAYLOAD)
    assert model_store.model_file_status(variant, override) == (
        "local",
        override,
    )
    missing_override = os.path.join(work_dir, "gone.onnx")
    assert model_store.model_file_status(
        variant, missing_override
    )[0] == "missing"


def test_ensure_model_returns_an_existing_override(work_dir):
    variant = _variant()
    override = _write(os.path.join(work_dir, "mine.onnx"), PAYLOAD)
    path = model_store.ensure_model(
        variant, override_path=override, verify=False
    )
    assert path == override


def test_ensure_model_reports_a_missing_override(work_dir):
    variant = _variant()
    missing = os.path.join(work_dir, "gone.onnx")
    with pytest.raises(types.ModelIntegrityError):
        model_store.ensure_model(variant, override_path=missing)


def test_override_sha_mismatch_only_warns(work_dir):
    variant = _variant()
    override = _write(os.path.join(work_dir, "mine.onnx"), b"x" * 1024)
    with pytest.warns(UserWarning, match="sha256"):
        path = model_store.ensure_model(
            variant, override_path=override, verify=True
        )
    assert path == override


def test_ensure_model_uses_the_cache_without_downloading(work_dir):
    variant = _variant()
    _write(_cache_path(variant), PAYLOAD)

    def exploding(url, part_path, progress, cancel):
        raise AssertionError("缓存命中时不应下载")

    path = model_store.ensure_model(
        variant, download_fn=exploding, verify=False
    )
    assert path == _cache_path(variant)


def test_ensure_model_rejects_a_corrupt_cache(work_dir):
    variant = _variant()
    _write(_cache_path(variant), b"z" * len(PAYLOAD))
    with pytest.raises(types.ModelIntegrityError):
        model_store.ensure_model(variant)
    assert not os.path.exists(_cache_path(variant))
    assert _trash_files("model.onnx")


def test_ensure_model_downloads_and_verifies(work_dir):
    variant = _variant()
    calls = []
    path = model_store.ensure_model(
        variant,
        mirror="https://mirror.example",
        download_fn=_fake_download(PAYLOAD, calls),
    )
    assert path == _cache_path(variant)
    assert _read(path) == PAYLOAD
    assert calls[0] == variant.build_url("https://mirror.example")
    assert all("mirror.example" in url for url in calls)
    assert model_store.model_file_status(variant) == (
        "ready",
        _cache_path(variant),
    )


def test_ensure_model_redownloads_a_wrong_size_cache(work_dir):
    variant = _variant()
    _write(_cache_path(variant), b"junk")
    path = model_store.ensure_model(
        variant,
        mirror="https://mirror.example",
        download_fn=_fake_download(PAYLOAD),
        verify=False,
    )
    assert _read(path) == PAYLOAD


def test_ensure_model_rejects_a_bad_download_size(work_dir):
    variant = _variant()

    def bad_download(url, part_path, progress, cancel):
        _write(part_path, PAYLOAD + b"extra")

    with pytest.raises(types.ModelIntegrityError):
        model_store.ensure_model(
            variant,
            mirror="https://mirror.example",
            download_fn=bad_download,
            verify=False,
        )
    assert not os.path.exists(_cache_path(variant))
    assert not os.path.exists(_cache_path(variant) + ".part")


def test_ensure_model_tries_the_mirrors_in_order(work_dir, monkeypatch):
    monkeypatch.delenv(config.ENV_MIRROR, raising=False)
    variant = _variant()
    calls = []

    def download(url, part_path, progress, cancel):
        calls.append(url)
        if "hf-mirror.com" in url:
            raise OSError("镜像不可用")
        if url.endswith("model.onnx"):
            _write(part_path, PAYLOAD)
        else:
            raise OSError("no aux")

    path = model_store.ensure_model(
        variant, download_fn=download, verify=False
    )
    assert path == _cache_path(variant)
    assert "hf-mirror.com" in calls[0]
    assert "huggingface.co" in calls[1]
    assert calls[0].endswith("model.onnx")
    assert calls[1].endswith("model.onnx")


def test_ensure_model_failure_lists_the_manual_instructions(
    work_dir, monkeypatch
):
    monkeypatch.delenv(config.ENV_MIRROR, raising=False)
    variant = _variant()

    def download(url, part_path, progress, cancel):
        raise OSError("没有网络")

    with pytest.raises(types.ClusterError) as info:
        model_store.ensure_model(variant, download_fn=download)
    message = str(info.value)
    assert _cache_path(variant) in message
    assert variant.sha256 in message
    assert "手动下载" in message
    assert "没有网络" in message


def test_ensure_model_reports_progress(ca_fakes, work_dir):
    variant = _variant()
    recorder = ca_fakes.ProgressRecorder()
    model_store.ensure_model(
        variant,
        mirror="https://mirror.example",
        download_fn=_fake_download(PAYLOAD),
        progress=recorder,
        verify=False,
    )
    assert recorder.updates
    assert set(recorder.stages()) == {"model"}
    assert any("模型就绪" in item[3] for item in recorder.updates)


def test_ensure_model_honours_cancel(work_dir):
    variant = _variant()
    token = types.CancelToken()
    token.set()
    with pytest.raises(types.DownloadCancelled):
        model_store.ensure_model(
            variant,
            download_fn=_fake_download(PAYLOAD),
            cancel=token,
        )


def test_ensure_model_downloads_the_auxiliary_files(work_dir):
    variant = _variant()

    def download(url, part_path, progress, cancel):
        if url.endswith("model.onnx"):
            _write(part_path, PAYLOAD)
        else:
            _write(part_path, b"{}")

    path = model_store.ensure_model(
        variant,
        mirror="https://mirror.example",
        download_fn=download,
        verify=False,
    )
    directory = os.path.dirname(path)
    for name in config.AUX_FILENAMES:
        assert os.path.isfile(os.path.join(directory, name))


def test_download_model_writes_the_final_file(work_dir):
    variant = _variant()
    dest = os.path.join(work_dir, "direct", "model.onnx")
    path = model_store.download_model(
        variant,
        "https://mirror.example",
        dest,
        download_fn=_fake_download(PAYLOAD),
    )
    assert path == dest
    assert _read(dest) == PAYLOAD
    assert not os.path.exists(dest + ".part")


def test_download_model_rejects_a_bad_size(work_dir):
    variant = _variant()
    dest = os.path.join(work_dir, "direct", "model.onnx")

    def bad_download(url, part_path, progress, cancel):
        _write(part_path, b"short")

    with pytest.raises(types.ModelIntegrityError):
        model_store.download_model(
            variant, "https://mirror.example", dest,
            download_fn=bad_download,
        )
    assert not os.path.exists(dest)
    assert not os.path.exists(dest + ".part")


def test_download_model_wraps_transfer_errors(work_dir):
    variant = _variant()
    dest = os.path.join(work_dir, "direct", "model.onnx")

    def broken(url, part_path, progress, cancel):
        raise OSError("连接被重置")

    with pytest.raises(types.ClusterError) as info:
        model_store.download_model(
            variant, "https://mirror.example", dest,
            download_fn=broken,
        )
    assert "连接被重置" in str(info.value)


def test_download_model_converts_cancel(work_dir):
    variant = _variant()
    dest = os.path.join(work_dir, "direct", "model.onnx")
    token = types.CancelToken()

    def stopping(url, part_path, progress, cancel):
        cancel.set()
        cancel.check()

    with pytest.raises(types.DownloadCancelled):
        model_store.download_model(
            variant,
            "https://mirror.example",
            dest,
            cancel=token,
            download_fn=stopping,
        )


def test_http_download_resumes_a_partial_file(work_dir, monkeypatch):
    variant = _variant()
    dest = os.path.join(work_dir, "resume", "model.onnx")
    part_path = dest + ".part"
    _write(part_path, PAYLOAD[:400])
    seen = []

    def fake_urlopen(request, timeout=None):
        range_header = request.get_header("Range")
        seen.append(range_header)
        if range_header:
            start = int(range_header.split("=")[1].split("-")[0])
            return _Response(PAYLOAD[start:], status=206)
        return _Response(PAYLOAD)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    path = model_store.download_model(
        variant, "https://mirror.example", dest
    )
    assert path == dest
    assert _read(dest) == PAYLOAD
    assert seen[0] == "bytes=400-"
    assert not os.path.exists(part_path)


def test_http_download_restarts_when_the_server_ignores_range(
    work_dir, monkeypatch
):
    variant = _variant()
    dest = os.path.join(work_dir, "restart", "model.onnx")
    part_path = dest + ".part"
    _write(part_path, PAYLOAD[:400])
    seen = []

    def fake_urlopen(request, timeout=None):
        seen.append(request.get_header("Range"))
        return _Response(PAYLOAD, status=200)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    path = model_store.download_model(
        variant, "https://mirror.example", dest
    )
    assert _read(path) == PAYLOAD
    assert seen[0] == "bytes=400-"
    assert seen[1] is None
    assert not os.path.exists(part_path)
    assert _trash_files("model.onnx.part")


def test_move_to_trash_keeps_the_file_in_the_temp_folder(work_dir):
    source = _write(os.path.join(work_dir, "junk.bin"), b"data")
    moved = model_store.move_to_trash(source)
    assert moved is not None
    assert not os.path.exists(source)
    assert os.path.isfile(moved)
    assert model_store.TRASH_DIRNAME in moved
    assert model_store.move_to_trash(source) is None
