"""Download, cache and integrity check the pinned DINOv2 ONNX model.

The cache lives below the application work directory.  Downloads are
resumable, every failure is retried and any file that leaves the cache
is moved into the system temp trash folder instead of being deleted.
The module speaks plain urllib: onnxruntime is only loaded by the
embedder, never here.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import warnings
from typing import Callable, List, Optional, Tuple

from . import config, types

__all__ = [
    "DEFAULT_TIMEOUT",
    "TRASH_DIRNAME",
    "download_model",
    "ensure_model",
    "model_file_status",
    "move_to_trash",
    "sha256_file",
]

#: Timeout of one HTTP request, in seconds.
DEFAULT_TIMEOUT = 60.0
#: Download/upload block size, in bytes.
CHUNK_SIZE = 1024 * 1024
#: Amount of attempts of one HTTP download.
RETRIES = 3
#: Folder below the system temp directory that receives moved files.
TRASH_DIRNAME = "dsh-trash"

#: Injected downloader signature: (url, part_path, progress, cancel).
DownloadFn = Callable[..., None]


def _stamp() -> str:
    """Return a unique-ish timestamp used to name a trash folder."""

    return time.strftime("%Y%m%d-%H%M%S")


def move_to_trash(path: str) -> Optional[str]:
    """Move one file into the system temp trash folder.

    Nothing is ever deleted: when the target name already exists a
    numeric suffix is appended.

    Args:
        path: Absolute path of the file to move.

    Returns:
        The new absolute path, or None when the source does not exist.
    """

    if not path or not os.path.isfile(path):
        return None
    trash_dir = os.path.join(
        tempfile.gettempdir(), TRASH_DIRNAME, _stamp()
    )
    os.makedirs(trash_dir, exist_ok=True)
    name = os.path.basename(path)
    target = os.path.join(trash_dir, name)
    stem, extension = os.path.splitext(name)
    index = 1
    while os.path.exists(target):
        target = os.path.join(
            trash_dir, "{}-{}{}".format(stem, index, extension)
        )
        index += 1
    shutil.move(path, target)
    return target


def sha256_file(path) -> str:
    """Return the sha256 hex digest of a file, read in 1 MiB chunks.

    Args:
        path: File path.

    Returns:
        The lower case hex digest.
    """

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def model_file_status(
    variant: config.ModelVariant,
    override_path: str = "",
) -> Tuple[str, str]:
    """Return the availability of the model without touching the disk.

    Args:
        variant: Registry entry of the selected model.
        override_path: Optional user selected local ONNX file.

    Returns:
        A pair (state, path): "local" when the override file exists,
        "ready" when the registry cache exists with the expected size,
        "missing" otherwise (path is then the expected cache path).
    """

    override = str(override_path or "").strip()
    if override and os.path.isfile(override):
        return ("local", override)
    cache_path = config.model_cache_path(variant)
    if os.path.isfile(cache_path):
        try:
            size = os.path.getsize(cache_path)
        except OSError:
            size = -1
        if size == int(variant.size_bytes):
            return ("ready", cache_path)
    return ("missing", cache_path)


def _check_cancel(cancel) -> None:
    """Raise types.DownloadCancelled when a cancel was requested."""

    if cancel is None:
        return
    try:
        cancel.check()
    except types.AnalysisCancelled as error:
        raise types.DownloadCancelled(
            str(error) or "已取消模型下载"
        ) from error


def _report(progress, done, total, message: str) -> None:
    """Report one model stage update; progress must never break a run."""

    if progress is None:
        return
    try:
        progress("model", int(done), int(total), str(message))
    except Exception:
        pass


def _file_size(path: str) -> int:
    """Return the size of a file, or 0 when it does not exist."""

    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _open_stream(url: str, existing: int):
    """Open one download stream, resuming from existing bytes."""

    request = urllib.request.Request(url)
    if existing > 0:
        request.add_header("Range", "bytes={}-".format(int(existing)))
    try:
        return urllib.request.urlopen(request, timeout=DEFAULT_TIMEOUT)
    except urllib.error.HTTPError as error:
        if error.code == 416 and existing > 0:
            return None
        raise


def _http_download_once(
    url: str,
    part_path: str,
    progress=None,
    cancel=None,
) -> None:
    """Download url into part_path once, resuming and reporting bytes."""

    directory = os.path.dirname(os.path.abspath(part_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    existing = _file_size(part_path)
    response = _open_stream(url, existing)
    if response is None:
        move_to_trash(part_path)
        existing = 0
        response = _open_stream(url, 0)
    try:
        status = int(getattr(response, "status", 200) or 200)
        if existing > 0 and status != 206:
            response.close()
            response = None
            move_to_trash(part_path)
            existing = 0
            response = _open_stream(url, 0)
        headers = getattr(response, "headers", None)
        length = headers.get("Content-Length") if headers else None
        total = existing + int(length) if length else 0
        done = existing
        mode = "ab" if existing > 0 else "wb"
        with open(part_path, mode) as handle:
            while True:
                _check_cancel(cancel)
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                total = max(total, done)
                _report(
                    progress,
                    done,
                    total,
                    "下载模型 {:.1f}/{:.1f} MB".format(
                        done / 1048576.0, total / 1048576.0
                    ),
                )
    finally:
        if response is not None:
            try:
                response.close()
            except Exception:
                pass


def _http_download(url, part_path, progress=None, cancel=None) -> None:
    """Download url into part_path with resume support and retries."""

    last_error = None
    for attempt in range(1, RETRIES + 1):
        _check_cancel(cancel)
        try:
            _http_download_once(url, part_path, progress, cancel)
            return
        except types.DownloadCancelled:
            raise
        except Exception as error:
            last_error = error
            if attempt < RETRIES:
                time.sleep(0.2 * attempt)
    raise types.ClusterError(
        "下载失败（已尝试 {} 次）：{}".format(RETRIES, last_error)
    )


def download_model(
    variant: config.ModelVariant,
    mirror: str,
    dest_path: str,
    progress=None,
    cancel=None,
    download_fn: Optional[DownloadFn] = None,
) -> str:
    """Download the ONNX weights of one variant into dest_path.

    The payload is written to dest_path + ".part" first, resumed when a
    partial file already exists, checked against the registry size and
    only then moved to dest_path.

    Args:
        variant: Registry entry of the model.
        mirror: Mirror prefix, e.g. "https://hf-mirror.com".
        dest_path: Final ONNX path.
        progress: Optional types.ProgressFn with the "model" stage.
        cancel: Optional types.CancelToken.
        download_fn: Optional injected downloader; its signature is
            (url, part_path, progress, cancel).

    Returns:
        The final ONNX path.

    Raises:
        types.DownloadCancelled: when the user cancelled.
        types.ModelIntegrityError: when the payload size is wrong.
        types.ClusterError: when the transfer itself failed.
    """

    _check_cancel(cancel)
    dest_path = str(dest_path)
    directory = os.path.dirname(os.path.abspath(dest_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    mirror = str(mirror).rstrip("/")
    url = variant.build_url(mirror)
    part_path = dest_path + ".part"
    downloader = download_fn or _http_download
    try:
        downloader(url, part_path, progress, cancel)
    except types.DownloadCancelled:
        raise
    except types.AnalysisCancelled as error:
        raise types.DownloadCancelled(
            str(error) or "已取消模型下载"
        ) from error
    except types.ClusterError:
        raise
    except Exception as error:
        raise types.ClusterError(
            "下载模型失败：{}（{}）".format(url, error)
        ) from error
    if not os.path.isfile(part_path):
        raise types.ClusterError("下载后未找到临时文件：{}".format(part_path))
    size = os.path.getsize(part_path)
    if size != int(variant.size_bytes):
        trashed = move_to_trash(part_path)
        raise types.ModelIntegrityError(
            "模型文件大小不符：期望 {} 字节，实际 {} 字节。"
            "临时文件已移到回收站：{}。请重试或手动下载。".format(
                variant.size_bytes, size, trashed or "（移动失败）"
            )
        )
    os.replace(part_path, dest_path)
    return dest_path


def _warn(message: str) -> None:
    """Emit one user facing warning without stopping the run."""

    warnings.warn(message, UserWarning, stacklevel=3)


def _verify_override(path: str, variant, progress=None) -> bool:
    """Check an override file but only warn when its sha256 differs."""

    try:
        actual = sha256_file(path)
    except OSError as error:
        _warn("无法校验本地模型 {}：{}".format(path, error))
        return False
    if actual == variant.sha256:
        return True
    message = (
        "本地模型 {} 的 sha256 与登记不符（期望 {}，实际 {}）；"
        "仍按你的选择使用，结果可信度可能受影响".format(
            path, variant.sha256, actual
        )
    )
    _warn(message)
    _report(progress, 1, 1, "警告：" + message)
    return False


def _download_aux_files(
    variant: config.ModelVariant,
    mirror: str,
    cancel=None,
    download_fn: Optional[DownloadFn] = None,
) -> List[str]:
    """Best effort download of the auxiliary config files."""

    notes: List[str] = []
    directory = config.variant_dir(variant)
    downloader = download_fn or _http_download
    for name in config.AUX_FILENAMES:
        _check_cancel(cancel)
        target = os.path.join(directory, name)
        if os.path.isfile(target):
            continue
        part_path = target + ".part"
        try:
            os.makedirs(directory, exist_ok=True)
            downloader(
                variant.build_aux_url(mirror, name),
                part_path,
                None,
                cancel,
            )
            if os.path.isfile(part_path):
                os.replace(part_path, target)
        except types.DownloadCancelled:
            raise
        except Exception as error:
            notes.append("附加文件 {} 下载失败：{}".format(name, error))
    return notes


def ensure_model(
    variant: config.ModelVariant,
    override_path: str = "",
    mirror: str = "",
    progress=None,
    cancel=None,
    download_fn: Optional[DownloadFn] = None,
    verify: bool = True,
) -> str:
    """Return a local, size/sha256 verified ONNX path of one variant.

    Resolution order: the user selected override file, the registry
    cache, then every mirror of config.resolve_mirrors in order.

    Args:
        variant: Registry entry of the model.
        override_path: Optional local ONNX file selected by the user.
        mirror: Optional mirror override; empty uses the defaults.
        progress: Optional types.ProgressFn with the "model" stage.
        cancel: Optional types.CancelToken.
        download_fn: Optional injected downloader.
        verify: When True the sha256 is checked; an override mismatch is
            only a warning, a cache/download mismatch is fatal.

    Returns:
        The absolute ONNX path.

    Raises:
        types.DownloadCancelled: when the user cancelled.
        types.ModelIntegrityError: when a file is corrupt.
        types.ClusterError: when every mirror failed.
    """

    _check_cancel(cancel)
    override = str(override_path or "").strip()
    if override:
        if not os.path.isfile(override):
            raise types.ModelIntegrityError(
                "指定的本地模型文件不存在：{}；请在设置里重新选择 "
                "ONNX 模型，或清空该路径改用自动下载".format(override)
            )
        _report(progress, 1, 1, "使用本地模型：{}".format(override))
        if verify:
            _verify_override(override, variant, progress)
        return override

    cache_path = config.model_cache_path(variant)
    if os.path.isfile(cache_path):
        size = os.path.getsize(cache_path)
        if size == int(variant.size_bytes):
            if not verify:
                _report(progress, 1, 1, "模型已缓存：{}".format(cache_path))
                return cache_path
            actual = sha256_file(cache_path)
            if actual == variant.sha256:
                _report(progress, 1, 1, "模型已缓存：{}".format(cache_path))
                return cache_path
            trashed = move_to_trash(cache_path)
            raise types.ModelIntegrityError(
                "模型缓存校验失败（sha256 不符）：{}\n"
                "期望：{}\n实际：{}\n"
                "缓存文件已移到回收站：{}\n请重新运行以重新下载。".format(
                    cache_path,
                    variant.sha256,
                    actual,
                    trashed or "（移动失败）",
                )
            )
        trashed = move_to_trash(cache_path)
        _report(
            progress,
            0,
            int(variant.size_bytes),
            "缓存大小不符，重新下载（旧文件已移到 {}）".format(
                trashed or "回收站"
            ),
        )

    mirrors = config.resolve_mirrors(mirror)
    errors: List[str] = []
    for position, base in enumerate(mirrors, 1):
        _check_cancel(cancel)
        _report(
            progress,
            0,
            int(variant.size_bytes),
            "从 {} 下载模型（镜像 {}/{}）".format(
                base, position, len(mirrors)
            ),
        )
        try:
            path = download_model(
                variant,
                base,
                cache_path,
                progress=progress,
                cancel=cancel,
                download_fn=download_fn,
            )
        except types.DownloadCancelled:
            raise
        except types.AnalysisCancelled as error:
            raise types.DownloadCancelled(
                str(error) or "已取消模型下载"
            ) from error
        except types.ModelIntegrityError:
            raise
        except (types.ClusterError, OSError) as error:
            errors.append("{}：{}".format(base, error))
            continue
        if verify:
            actual = sha256_file(path)
            if actual != variant.sha256:
                trashed = move_to_trash(path)
                raise types.ModelIntegrityError(
                    "模型 sha256 校验失败：{}\n"
                    "期望：{}\n实际：{}\n"
                    "文件已移到回收站：{}".format(
                        path,
                        variant.sha256,
                        actual,
                        trashed or "（移动失败）",
                    )
                )
        notes = _download_aux_files(
            variant, base, cancel=cancel, download_fn=download_fn
        )
        for note in notes:
            _report(progress, int(variant.size_bytes),
                    int(variant.size_bytes), note)
        _report(
            progress,
            int(variant.size_bytes),
            int(variant.size_bytes),
            "模型就绪：{}".format(path),
        )
        return path

    expected_url = variant.build_url(config.DEFAULT_MIRRORS[0])
    raise types.ClusterError(
        "模型下载失败：已尝试所有镜像。\n"
        "手动下载地址：{}\n"
        "下载后保存为：{}\n"
        "文件 sha256 必须是：{}\n"
        "放置后重新运行即可自动校验。\n失败详情：{}".format(
            expected_url,
            cache_path,
            variant.sha256,
            "；".join(errors) if errors else "（无）",
        )
    )
