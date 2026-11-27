"""Path rules and the move of the file list delete feature."""

from __future__ import annotations

import os
import os.path as osp
import shutil
import tempfile

from conftest import (
    TRASH_DIRNAME,
    trash_listing,
    write_image,
    write_label,
)

from anylabeling.custom.file_list_delete import core


# --------------------------------------------------------------- paths


def test_label_path_is_the_json_next_to_the_image():
    image = osp.join("C:", "data", "front.jpg")

    assert core.label_path_for(image) == osp.join("C:", "data", "front.json")


def test_label_path_follows_the_annotation_directory():
    image = osp.join("C:", "data", "front.jpg")
    labels = osp.join("C:", "data", "labels")

    assert core.label_path_for(image, labels) == osp.join(
        "C:", "data", "labels", "front.json"
    )


def test_label_path_of_a_dotted_name_keeps_only_the_last_suffix():
    image = osp.join("C:", "data", "front.defect.jpg")

    assert core.label_path_for(image) == osp.join(
        "C:", "data", "front.defect.json"
    )


# --------------------------------------------------------------- trash


def test_trash_root_is_the_temp_dsh_trash_folder():
    assert core.trash_root() == osp.join(
        tempfile.gettempdir(), TRASH_DIRNAME
    )


def test_trash_dir_is_created_once_per_operation():
    stamp = "20260101-000000-000000"

    first = core.trash_dir_for(stamp)
    second = core.trash_dir_for(stamp)

    assert osp.isdir(first)
    assert osp.isdir(second)
    assert first != second
    assert osp.dirname(first) == core.trash_root()
    assert osp.dirname(second) == core.trash_root()


def test_unique_inside_keeps_the_plain_name_when_it_is_free():
    target = core.unique_inside("folder", "front.json", exists=lambda p: False)

    assert target == osp.join("folder", "front.json")


def test_unique_inside_steps_forward_without_overwriting():
    taken = {osp.join("folder", "front.json")}

    target = core.unique_inside(
        "folder", "front.json", exists=lambda p: p in taken
    )

    assert target == osp.join("folder", "front-1.json")


def test_unique_inside_rejects_an_empty_name():
    assert core.unique_inside("folder", "", exists=lambda p: False) == ""


# ---------------------------------------------------------------- move


def test_move_takes_the_image_and_its_label_file(work_dir):
    image = write_image(work_dir, "front.jpg")
    label = write_label(image)

    outcome = core.move_to_trash(image, label)

    assert outcome.status == "ok"
    assert not osp.exists(image)
    assert not osp.exists(label)
    assert trash_listing(outcome.trash_dir) == ["front.jpg", "front.json"]
    assert set(outcome.moved) == {
        osp.join(outcome.trash_dir, "front.jpg"),
        osp.join(outcome.trash_dir, "front.json"),
    }


def test_move_of_an_image_without_label_is_not_an_error(work_dir):
    image = write_image(work_dir, "front.jpg")

    outcome = core.move_to_trash(image)

    assert outcome.status == "ok"
    assert outcome.label == ""
    assert trash_listing(outcome.trash_dir) == ["front.jpg"]


def test_move_uses_the_label_file_of_the_annotation_folder(work_dir):
    images = osp.join(work_dir, "images")
    labels = osp.join(work_dir, "labels")
    os.makedirs(images)
    os.makedirs(labels)
    image = write_image(images, "front.jpg")
    label = write_label(osp.join(labels, "front.jpg"))

    outcome = core.move_to_trash(
        image, core.label_path_for(image, labels)
    )

    assert outcome.status == "ok"
    assert not osp.exists(image)
    assert not osp.exists(label)
    assert trash_listing(outcome.trash_dir) == ["front.jpg", "front.json"]


def test_move_of_a_missing_image_touches_nothing(work_dir):
    image = osp.join(work_dir, "gone.jpg")
    label = write_label(osp.join(work_dir, "gone.jpg"))

    outcome = core.move_to_trash(image, label)

    assert outcome.status == "missing"
    assert outcome.trash_dir == ""
    assert osp.isfile(label)


def test_move_reports_an_image_that_could_not_move(work_dir, monkeypatch):
    image = write_image(work_dir, "front.jpg")
    label = write_label(image)

    original_move = shutil.move

    def _broken_move(source, target):
        if str(source).lower().endswith(".jpg"):
            raise OSError("locked")
        return original_move(source, target)

    monkeypatch.setattr(core.shutil, "move", _broken_move)

    outcome = core.move_to_trash(image, label)

    assert outcome.status == "error"
    assert outcome.moved == ()
    assert "locked" in outcome.message
    assert osp.isfile(image)
    assert osp.isfile(label)


def test_move_reports_a_label_file_that_could_not_move(
    work_dir, monkeypatch
):
    image = write_image(work_dir, "front.jpg")
    label = write_label(image)

    original_move = shutil.move

    def _broken_move(source, target):
        if str(source).lower().endswith(".json"):
            raise OSError("locked")
        return original_move(source, target)

    monkeypatch.setattr(core.shutil, "move", _broken_move)

    outcome = core.move_to_trash(image, label)

    assert outcome.status == "partial"
    assert not osp.exists(image)
    assert osp.isfile(label)
    assert len(outcome.moved) == 1
    assert osp.isfile(outcome.moved[0])
    assert "locked" in outcome.message


def test_move_never_moves_the_same_file_twice(work_dir):
    image = write_image(work_dir, "front.jpg")
    label = write_label(image)

    outcome = core.move_to_trash(image, image)

    assert outcome.status == "ok"
    assert len(outcome.moved) == 1
    assert trash_listing(outcome.trash_dir) == ["front.jpg"]
    assert osp.isfile(label)
