"""Tests of image decoding and DINOv2 preprocessing."""

import hashlib
import io
import os

import numpy as np
import pytest
from PIL import Image

from anylabeling.custom.cluster_analysis import preprocessing


def _png_bytes(size=(64, 48), color=(120, 80, 40)):
    buffer = io.BytesIO()
    Image.new("RGB", tuple(size), tuple(color)).save(buffer, "PNG")
    return buffer.getvalue()


def _write_image(ca_work, name="test.png", size=(64, 48), color=(120, 80, 40)):
    path = os.path.join(ca_work, name)
    with open(path, "wb") as handle:
        handle.write(_png_bytes(size, color))
    return path


def test_decode_image_returns_rgb_uint8_hwc():
    array = preprocessing.decode_image(_png_bytes())
    assert array.shape == (48, 64, 3)
    assert array.dtype == np.uint8
    assert array[0, 0].tolist() == [120, 80, 40]


def test_decode_image_rejects_garbage_and_empty_bytes():
    with pytest.raises(ValueError):
        preprocessing.decode_image(b"")
    with pytest.raises(ValueError):
        preprocessing.decode_image(b"not an image at all")


def test_read_image_returns_the_bytes_sha1(ca_work):
    path = _write_image(ca_work)
    array, digest = preprocessing.read_image(path)
    with open(path, "rb") as handle:
        expected = hashlib.sha1(handle.read()).hexdigest()
    assert digest == expected
    assert len(digest) == 40
    assert array.shape == (48, 64, 3)


def test_read_image_is_stable(ca_work):
    path = _write_image(ca_work)
    first = preprocessing.read_image(path)
    second = preprocessing.read_image(path)
    assert first[1] == second[1]
    assert np.array_equal(first[0], second[0])


def test_read_image_reports_missing_and_corrupt_files(ca_work):
    with pytest.raises(ValueError):
        preprocessing.read_image(os.path.join(ca_work, "missing.png"))
    broken = os.path.join(ca_work, "broken.jpg")
    with open(broken, "wb") as handle:
        handle.write(b"broken")
    with pytest.raises(ValueError):
        preprocessing.read_image(broken)


def test_object_patch_shape_for_224_336_448(ca_work):
    rgb, _digest = preprocessing.read_image(_write_image(ca_work))
    bbox = (8, 8, 40, 32)
    for size in (224, 336, 448):
        patch = preprocessing.object_patch(rgb, bbox, size)
        assert patch.shape == (3, size, size)
        assert patch.dtype == np.float32
        assert np.isfinite(patch).all()


def test_object_patch_uses_imagenet_normalization(ca_work):
    color = (120, 80, 40)
    rgb, _digest = preprocessing.read_image(
        _write_image(ca_work, color=color)
    )
    patch = preprocessing.object_patch(rgb, (5, 5, 35, 25), 224)
    for channel, value in enumerate(color):
        expected = (
            value / 255.0 - preprocessing.IMAGENET_MEAN[channel]
        ) / preprocessing.IMAGENET_STD[channel]
        assert patch[channel].min() == pytest.approx(expected, abs=1e-4)
        assert patch[channel].max() == pytest.approx(expected, abs=1e-4)


def test_object_patch_clamps_the_crop_to_the_image(ca_work):
    rgb, _digest = preprocessing.read_image(_write_image(ca_work))
    patch = preprocessing.object_patch(rgb, (-20, -20, 200, 200), 224)
    assert patch.shape == (3, 224, 224)


def test_object_patch_rejects_degenerate_crops(ca_work):
    rgb, _digest = preprocessing.read_image(_write_image(ca_work))
    with pytest.raises(ValueError):
        preprocessing.object_patch(rgb, (5, 5, 5, 9), 224)
    with pytest.raises(ValueError):
        preprocessing.object_patch(rgb, (500, 500, 600, 600), 224)


def test_object_patch_rejects_a_bad_array():
    with pytest.raises(ValueError):
        preprocessing.object_patch(
            np.zeros((10, 10), np.uint8), (0, 0, 5, 5), 224
        )


def test_image_patch_shape_and_normalization(ca_work):
    rgb, _digest = preprocessing.read_image(_write_image(ca_work))
    for size in (224, 336, 448):
        patch = preprocessing.image_patch(rgb, size)
        assert patch.shape == (3, size, size)
        assert patch.dtype == np.float32
        low = (0.0 - max(preprocessing.IMAGENET_MEAN)) / min(
            preprocessing.IMAGENET_STD
        )
        high = (1.0 - min(preprocessing.IMAGENET_MEAN)) / min(
            preprocessing.IMAGENET_STD
        )
        assert patch.min() > low - 0.5
        assert patch.max() < high + 0.5


def test_image_patch_of_a_uniform_image_is_constant(ca_work):
    rgb, _digest = preprocessing.read_image(_write_image(ca_work))
    patch = preprocessing.image_patch(rgb, 224)
    assert patch[0].std() == pytest.approx(0.0, abs=1e-5)
    assert patch[1].std() == pytest.approx(0.0, abs=1e-5)
    assert patch[2].std() == pytest.approx(0.0, abs=1e-5)


def test_image_patch_upscales_a_small_image(ca_work):
    rgb, _digest = preprocessing.read_image(
        _write_image(ca_work, size=(20, 10))
    )
    patch = preprocessing.image_patch(rgb, 224)
    assert patch.shape == (3, 224, 224)


def test_image_patch_is_deterministic(ca_work):
    rgb, _digest = preprocessing.read_image(_write_image(ca_work))
    first = preprocessing.image_patch(rgb, 336)
    second = preprocessing.image_patch(rgb, 336)
    assert np.array_equal(first, second)


def test_make_batch_stacks_patches(ca_work):
    rgb, _digest = preprocessing.read_image(_write_image(ca_work))
    patch = preprocessing.image_patch(rgb, 224)
    batch = preprocessing.make_batch([patch, patch])
    assert batch.shape == (2, 3, 224, 224)
    assert batch.dtype == np.float32
    assert np.array_equal(batch[0], patch)


def test_make_batch_rejects_bad_input():
    with pytest.raises(ValueError):
        preprocessing.make_batch([])
    with pytest.raises(ValueError):
        preprocessing.make_batch([np.zeros((10, 10), np.float32)])
    with pytest.raises(ValueError):
        preprocessing.make_batch(
            [
                np.zeros((3, 10, 10), np.float32),
                np.zeros((3, 11, 11), np.float32),
            ]
        )
