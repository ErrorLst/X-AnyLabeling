"""Image decoding and DINOv2 input preprocessing.

Every patch is returned as a normalized CHW float32 tensor using the
ImageNet statistics expected by the pinned DINOv2 ONNX exports.  The
module needs numpy and Pillow only: no Qt and no onnxruntime.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
from PIL import Image

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "decode_image",
    "image_patch",
    "make_batch",
    "object_patch",
    "read_image",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

#: DINOv2 evaluation recipe: the shorter edge is resized to 256 before
#: a 224 centre crop, and bigger crop sizes keep the same ratio.
_REFERENCE_SIZE = 224
_REFERENCE_SHORT_EDGE = 256

try:
    _RESAMPLE = Image.Resampling.BICUBIC
except AttributeError:  # Pillow < 9.1
    _RESAMPLE = Image.BICUBIC


def _rgb_array(rgb) -> np.ndarray:
    """Validate an RGB image array and return it as uint8 HWC."""

    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            "图片数组必须是 (H, W, 3)，实际 {}".format(array.shape)
        )
    if array.dtype != np.uint8:
        array = np.clip(array, 0.0, 255.0).astype(np.uint8)
    return array


def _input_size(value) -> int:
    """Return the patch size as a positive integer or raise ValueError."""

    try:
        size = int(value)
    except (TypeError, ValueError):
        raise ValueError("输入尺寸无效：{}".format(value)) from None
    if size < 1:
        raise ValueError("输入尺寸必须是正整数：{}".format(value))
    return size


def _normalize(image) -> np.ndarray:
    """Convert a PIL RGB image into a normalized CHW float32 tensor."""

    array = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    array = (array - mean) / std
    return np.ascontiguousarray(
        array.transpose(2, 0, 1), dtype=np.float32
    )


def decode_image(data: bytes) -> np.ndarray:
    """Decode image bytes into an RGB uint8 HWC array.

    Args:
        data: Raw bytes of one image file.

    Returns:
        The decoded RGB image as a (H, W, 3) uint8 array.

    Raises:
        ValueError: when the bytes are empty or cannot be decoded.
    """

    if not data:
        raise ValueError("图片内容为空")
    try:
        with Image.open(io.BytesIO(bytes(data))) as image:
            array = np.array(image.convert("RGB"), dtype=np.uint8)
    except Exception as error:
        raise ValueError("无法解码图片：{}".format(error)) from error
    return np.ascontiguousarray(array)


def read_image(path) -> Tuple[np.ndarray, str]:
    """Read an image file once and return its array and sha1 digest.

    The file is read through bytes and decoded with Pillow, which keeps
    non ASCII paths and unusual file names safe on Windows.

    Args:
        path: Image file path.

    Returns:
        A pair (rgb, sha1_hex): the RGB uint8 HWC array and the sha1 of
        the raw file bytes.

    Raises:
        ValueError: when the file cannot be read or decoded.
    """

    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise ValueError("图片无法读取：{}".format(error)) from error
    digest = hashlib.sha1(data).hexdigest()
    return (decode_image(data), digest)


def object_patch(rgb, bbox_px, input_size: int) -> np.ndarray:
    """Crop one target and turn it into a normalized square patch.

    The crop is clamped to the image, padded to a square with edge
    pixels (centre aligned) and resized with bicubic interpolation.

    Args:
        rgb: RGB uint8 HWC image array.
        bbox_px: Integer crop box (x0, y0, x1, y1) in pixels.
        input_size: Side of the model input in pixels.

    Returns:
        The normalized (3, input_size, input_size) float32 tensor.

    Raises:
        ValueError: when the image or the crop box is invalid.
    """

    array = _rgb_array(rgb)
    size = _input_size(input_size)
    height, width = int(array.shape[0]), int(array.shape[1])
    try:
        x0 = int(bbox_px[0])
        y0 = int(bbox_px[1])
        x1 = int(bbox_px[2])
        y1 = int(bbox_px[3])
    except (TypeError, ValueError, IndexError) as error:
        raise ValueError("裁剪框无效：{}".format(bbox_px)) from error
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise ValueError("裁剪框与图片没有交集：{}".format(bbox_px))
    crop = array[y0:y1, x0:x1]
    side = max(int(crop.shape[0]), int(crop.shape[1]))
    pad_y = side - int(crop.shape[0])
    pad_x = side - int(crop.shape[1])
    top = pad_y // 2
    bottom = pad_y - top
    left = pad_x // 2
    right = pad_x - left
    padded = np.pad(
        crop,
        ((top, bottom), (left, right), (0, 0)),
        mode="edge",
    )
    resized = Image.fromarray(padded).resize((size, size), _RESAMPLE)
    return _normalize(resized)


def image_patch(rgb, input_size: int) -> np.ndarray:
    """Turn a whole image into a normalized centre crop patch.

    The shorter edge is resized to 256 pixels for a 224 crop; larger
    input sizes keep the same ratio, so 336 uses 384 and 448 uses 512.
    Small images are upscaled.  The centre crop is then normalized.

    Args:
        rgb: RGB uint8 HWC image array.
        input_size: Side of the model input in pixels.

    Returns:
        The normalized (3, input_size, input_size) float32 tensor.

    Raises:
        ValueError: when the image or the input size is invalid.
    """

    array = _rgb_array(rgb)
    size = _input_size(input_size)
    height, width = int(array.shape[0]), int(array.shape[1])
    if height < 1 or width < 1:
        raise ValueError("图片尺寸无效：{}x{}".format(width, height))
    short_edge = max(
        _REFERENCE_SHORT_EDGE,
        int(round(size * _REFERENCE_SHORT_EDGE / _REFERENCE_SIZE)),
    )
    scale = short_edge / float(min(height, width))
    new_width = max(size, int(round(width * scale)))
    new_height = max(size, int(round(height * scale)))
    resized = Image.fromarray(array).resize(
        (new_width, new_height), _RESAMPLE
    )
    left = (new_width - size) // 2
    top = (new_height - size) // 2
    cropped = resized.crop((left, top, left + size, top + size))
    return _normalize(cropped)


def make_batch(patches: Sequence[np.ndarray]) -> np.ndarray:
    """Stack normalized CHW patches into one NCHW float32 batch.

    Args:
        patches: List of (3, H, W) float32 tensors with equal shapes.

    Returns:
        The (N, 3, H, W) float32 batch.

    Raises:
        ValueError: when the list is empty or the shapes differ.
    """

    rows = [np.asarray(patch, dtype=np.float32) for patch in patches]
    if not rows:
        raise ValueError("特征批次为空")
    expected = rows[0].shape
    if len(expected) != 3:
        raise ValueError(
            "单个特征张量必须是 (3, H, W)，实际 {}".format(expected)
        )
    for index, row in enumerate(rows):
        if row.shape != expected:
            raise ValueError(
                "第 {} 个特征张量形状 {} 与首个 {} 不一致".format(
                    index, row.shape, expected
                )
            )
    return np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.float32)
