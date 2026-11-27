"""Dataset scan and file regex tests."""

import os.path as osp
import threading
import time

import pytest
from PIL import Image

from anylabeling.custom.target_inference import config, dataset

from _fakes import make_dataset, write_image


def test_scan_includes_labeled_and_unlabeled(ti_work):
    root = make_dataset(osp.join(ti_work, "data"))
    scan = dataset.scan_images(root)
    assert [item.relpath for item in scan.items] == [
        "a.jpg",
        "b.jpg",
        "sub/c.jpg",
    ]
    assert scan.total == 3
    assert scan.skipped == 0
    assert scan.items[0].width == 80
    assert scan.items[0].height == 60


def test_regex_filters_relative_path(ti_work):
    root = make_dataset(osp.join(ti_work, "data"))
    scan = dataset.scan_images(root, file_pattern="^sub/")
    assert [item.relpath for item in scan.items] == ["sub/c.jpg"]
    scan = dataset.scan_images(root, file_pattern="a[.]jpg$")
    assert [item.relpath for item in scan.items] == ["a.jpg"]


def test_empty_regex_keeps_everything(ti_work):
    root = make_dataset(osp.join(ti_work, "data"))
    assert len(dataset.scan_images(root, file_pattern="").items) == 3


def test_scan_probes_images_concurrently(ti_work, monkeypatch):
    root = make_dataset(osp.join(ti_work, "data"))
    lock = threading.Lock()
    active = 0
    peak = 0

    def fake_probe(_path):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return 80, 60, None, ""

    monkeypatch.setattr(dataset, "probe_image", fake_probe)
    scan = dataset.scan_images(root, workers=3)
    assert len(scan.items) == 3
    assert peak >= 2


def test_invalid_regex_is_reported(ti_work):
    root = make_dataset(osp.join(ti_work, "data"))
    with pytest.raises(config.TargetInferenceError):
        dataset.scan_images(root, file_pattern="[")


def test_zero_match_is_reported(ti_work):
    root = make_dataset(osp.join(ti_work, "data"))
    with pytest.raises(config.TargetInferenceError):
        dataset.scan_images(root, file_pattern="zzz")


def test_unreadable_image_is_skipped(ti_work):
    root = make_dataset(osp.join(ti_work, "data"))
    bad = osp.join(root, "bad.jpg")
    with open(bad, "wb") as handle:
        handle.write(b"not an image")
    scan = dataset.scan_images(root)
    assert "bad.jpg" not in [item.relpath for item in scan.items]
    assert scan.skipped == 1
    assert any("bad.jpg" in warning for warning in scan.warnings)


def test_rotated_image_is_skipped(ti_work):
    root = make_dataset(osp.join(ti_work, "data"))
    path = osp.join(root, "rot.jpg")
    image = Image.new("RGB", (80, 60), (1, 2, 3))
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif)
    scan = dataset.scan_images(root)
    assert "rot.jpg" not in [item.relpath for item in scan.items]
    assert any("rot.jpg" in warning for warning in scan.warnings)


def test_duplicate_stem_is_rejected(ti_work):
    root = make_dataset(osp.join(ti_work, "data"))
    write_image(osp.join(root, "a.png"))
    with pytest.raises(config.TargetInferenceError):
        dataset.scan_images(root)


def test_empty_or_missing_directory_is_rejected(ti_work):
    with pytest.raises(config.TargetInferenceError):
        dataset.scan_images(osp.join(ti_work, "missing"))
    empty = osp.join(ti_work, "empty")
    import os

    os.makedirs(empty)
    with pytest.raises(config.TargetInferenceError):
        dataset.scan_images(empty)
