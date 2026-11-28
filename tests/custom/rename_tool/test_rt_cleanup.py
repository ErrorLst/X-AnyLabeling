"""Tests of the orphan json cleanup of the rename run.

The cleanup is part of the main run: the backup is written first, the
cleanable orphan json files are then deleted from the source folder and
only after that the planned pairs are renamed. The tests pin the
conservative candidate rule, the per file re checks and the dialog
reporting.
"""

import os

import pytest
from PyQt6 import QtWidgets

from anylabeling.custom.rename_tool import dialog as rt_dialog
from anylabeling.custom.rename_tool import rename_core as core

from conftest import (
    make_pair,
    read_zip,
    write_image,
    write_json,
)


def _read(path):
    """Return the bytes of a file."""

    with open(path, "rb") as handle:
        return handle.read()


def _plan(root):
    """Return a fully resolved plan of root."""

    plan = core.plan_directory(root)
    if not plan.blocked():
        core.resolve_targets(plan)
    return plan


def _capture(monkeypatch, name):
    """Collect the calls of a QMessageBox static method."""

    seen = []

    def _slot(*args, **kwargs):
        seen.append(args)
        return QtWidgets.QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QtWidgets.QMessageBox, name, staticmethod(_slot))
    return seen


def _dialog(source=None):
    """Build a dialog pointed at a source folder."""

    dialog = rt_dialog.RenameDialog()
    if source is not None:
        dialog.set_source_dir(source)
    return dialog


class TestCleanablePlan:
    """plan.cleanable is the conservative subset of plan.ignored."""

    def test_paired_json_is_not_cleanable(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        plan = _plan(rt_dataset)
        assert plan.ignored == []
        assert plan.cleanable == []

    def test_orphan_json_is_cleanable(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        write_json(rt_dataset, "c.json", shapes=[])
        plan = _plan(rt_dataset)
        assert plan.ignored == ["c.json"]
        assert plan.cleanable == ["c.json"]

    def test_same_stem_image_is_protected(self, rt_dataset):
        write_json(rt_dataset, "c.json", shapes=[])
        write_image(rt_dataset, "c.tif")
        plan = _plan(rt_dataset)
        assert plan.ignored == ["c.json"]
        assert plan.cleanable == []

    def test_same_stem_text_is_protected(self, rt_dataset):
        write_json(rt_dataset, "c.json", shapes=[])
        write_image(rt_dataset, "c.txt")
        plan = _plan(rt_dataset)
        assert plan.cleanable == []

    def test_case_variant_sibling_is_protected(self, rt_dataset):
        write_json(rt_dataset, "c.json", shapes=[])
        write_image(rt_dataset, "C.PNG")
        plan = _plan(rt_dataset)
        assert plan.cleanable == []

    def test_same_stem_directory_is_protected(self, rt_dataset):
        write_json(rt_dataset, "c.json", shapes=[])
        os.makedirs(os.path.join(rt_dataset, "c"))
        plan = _plan(rt_dataset)
        assert plan.ignored == ["c.json"]
        assert plan.cleanable == []

    def test_protected_json_does_not_hide_cleanable_ones(
        self, rt_dataset
    ):
        write_json(rt_dataset, "c.json", shapes=[])
        write_image(rt_dataset, "c.tif")
        write_json(rt_dataset, "d.json", shapes=[])
        plan = _plan(rt_dataset)
        assert plan.ignored == ["c.json", "d.json"]
        assert plan.cleanable == ["d.json"]


class TestDeleteOrphanJsons:
    """delete_orphan_jsons removes only the re verified candidates."""

    def test_only_the_cleanable_json_is_deleted(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        write_json(rt_dataset, "c.json", shapes=[])
        plan = _plan(rt_dataset)
        result = core.delete_orphan_jsons(plan)
        assert result == {
            "deleted": 1,
            "deleted_names": ["c.json"],
            "skipped": [],
        }
        assert sorted(os.listdir(rt_dataset)) == ["a.jpg", "a.json"]

    def test_protected_json_is_not_deleted(self, rt_dataset):
        write_json(rt_dataset, "c.json", shapes=[])
        write_image(rt_dataset, "c.tif")
        plan = _plan(rt_dataset)
        assert plan.cleanable == []
        result = core.delete_orphan_jsons(plan)
        assert result["deleted"] == 0
        assert os.path.isfile(os.path.join(rt_dataset, "c.json"))

    def test_image_added_after_the_scan_is_skipped(self, rt_dataset):
        write_json(rt_dataset, "c.json", shapes=[])
        plan = _plan(rt_dataset)
        write_image(rt_dataset, "c.jpg")
        result = core.delete_orphan_jsons(plan)
        assert result["deleted"] == 0
        assert result["skipped"] == [
            ("c.json", "已有同 stem 的其他文件")
        ]
        assert os.path.isfile(os.path.join(rt_dataset, "c.json"))

    def test_json_removed_after_the_scan_is_skipped(self, rt_dataset):
        write_json(rt_dataset, "c.json", shapes=[])
        plan = _plan(rt_dataset)
        os.rename(
            os.path.join(rt_dataset, "c.json"),
            os.path.join(rt_dataset, "moved.json"),
        )
        result = core.delete_orphan_jsons(plan)
        assert result["deleted"] == 0
        assert result["skipped"] == [("c.json", "文件已不存在")]
        assert os.path.isfile(os.path.join(rt_dataset, "moved.json"))

    def test_tampered_candidate_is_skipped(self, rt_dataset, rt_make):
        outside = rt_make()
        write_json(outside, "evil.json", shapes=[])
        plan = _plan(rt_dataset)
        plan.cleanable = ["../evil.json", "sub/x.json", ""]
        result = core.delete_orphan_jsons(plan)
        assert result["deleted"] == 0
        assert result["skipped"] == [
            ("../evil.json", "非法文件名"),
            ("sub/x.json", "非法文件名"),
            ("", "非法文件名"),
        ]
        assert os.path.isfile(os.path.join(outside, "evil.json"))

    def test_directory_candidate_is_skipped(self, rt_dataset):
        plan = _plan(rt_dataset)
        os.makedirs(os.path.join(rt_dataset, "sub"))
        plan.cleanable = ["sub"]
        result = core.delete_orphan_jsons(plan)
        assert result["skipped"] == [("sub", "不是普通文件")]

    def test_symlink_candidate_is_skipped(self, rt_dataset, monkeypatch):
        write_json(rt_dataset, "c.json", shapes=[])
        plan = _plan(rt_dataset)
        monkeypatch.setattr(core.osp, "islink", lambda _path: True)
        result = core.delete_orphan_jsons(plan)
        assert result["deleted"] == 0
        assert result["skipped"] == [("c.json", "符号链接")]
        assert os.path.isfile(os.path.join(rt_dataset, "c.json"))

    def test_blocked_plan_is_refused(self, rt_dataset):
        write_image(rt_dataset, "b.png")
        write_json(rt_dataset, "c.json", shapes=[])
        plan = _plan(rt_dataset)
        assert plan.blocked() is True
        with pytest.raises(core.RenameError) as caught:
            core.delete_orphan_jsons(plan)
        assert "阻塞" in str(caught.value)
        assert os.path.isfile(os.path.join(rt_dataset, "c.json"))

    def test_empty_cleanable_returns_zeroes(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        plan = _plan(rt_dataset)
        assert core.delete_orphan_jsons(plan) == {
            "deleted": 0,
            "deleted_names": [],
            "skipped": [],
        }

    def test_missing_directory_raises(self, rt_dataset):
        plan = core.RenamePlan(
            directory=os.path.join(rt_dataset, "gone")
        )
        with pytest.raises(core.RenameError) as caught:
            core.delete_orphan_jsons(plan)
        assert "无法读取目录" in str(caught.value)

    def test_progress_calls_each_candidate_then_done(self, rt_dataset):
        write_json(rt_dataset, "c.json", shapes=[])
        write_json(rt_dataset, "d.json", shapes=[])
        plan = _plan(rt_dataset)
        seen = []

        def _progress(done, total, name):
            seen.append((done, total, name))

        core.delete_orphan_jsons(plan, progress=_progress)
        assert seen == [
            (1, 2, "c.json"),
            (2, 2, "d.json"),
            (2, 2, "Done"),
        ]

    def test_remove_failure_is_skipped_and_others_continue(
        self, rt_dataset, monkeypatch
    ):
        write_json(rt_dataset, "c.json", shapes=[])
        write_json(rt_dataset, "d.json", shapes=[])
        plan = _plan(rt_dataset)
        real_remove = core.os.remove

        def _remove(path):
            if os.path.basename(path) == "c.json":
                raise OSError("locked")
            real_remove(path)

        monkeypatch.setattr(core.os, "remove", _remove)
        result = core.delete_orphan_jsons(plan)
        assert result["deleted"] == 1
        assert result["deleted_names"] == ["d.json"]
        assert result["skipped"] == [
            ("c.json", "删除失败：locked")
        ]
        assert os.path.isfile(os.path.join(rt_dataset, "c.json"))


class TestCleanupDialog:
    """The rename run deletes the orphan json after the backup."""

    def test_pending_delete_block_lists_the_names(self, rt_parent):
        _parent, data = rt_parent
        make_pair(data, "a", "person")
        write_json(data, "c.json", shapes=[])
        dialog = _dialog(data)
        assert (
            "待删除 1 个无图 json（备份 zip 中留有存档，可恢复）："
            in dialog.log_lines()
        )
        assert "c.json" in dialog.log_lines()

    def test_pending_block_needs_a_rename(self, rt_parent):
        _parent, data = rt_parent
        make_pair(data, "person_1", "person")
        write_json(data, "c.json", shapes=[])
        dialog = _dialog(data)
        assert dialog.execute_button.isEnabled() is False
        assert "待删除" not in dialog.plain_text()

    def test_pending_block_is_hidden_for_a_blocked_folder(self, rt_parent):
        _parent, data = rt_parent
        write_image(data, "b.png")
        write_json(data, "c.json", shapes=[])
        dialog = _dialog(data)
        assert dialog._plan.blocked() is True
        assert "待删除" not in dialog.plain_text()

    def test_execute_deletes_after_the_backup(
        self, rt_parent, monkeypatch
    ):
        _parent, data = rt_parent
        make_pair(data, "a", "person")
        write_json(data, "c.json", shapes=[])
        payload = _read(os.path.join(data, "c.json"))
        _capture(monkeypatch, "information")
        dialog = _dialog(data)
        result = dialog.execute()
        assert result is not None
        assert result["deleted"] == 1
        assert result["deleted_names"] == ["c.json"]
        assert "c.json" not in os.listdir(data)
        entries = read_zip(result["backup_path"])
        assert entries["c.json"] == payload
        lines = dialog.log_lines()
        assert (
            "已删除 1 个无图 json（备份 zip 中留有存档，可恢复）"
            in lines
        )
        assert "已重命名：2 个文件（源目录内直接改名）" in lines

    def test_backup_then_delete_then_rename(self, rt_parent, monkeypatch):
        _parent, data = rt_parent
        make_pair(data, "a", "person")
        write_json(data, "c.json", shapes=[])
        _capture(monkeypatch, "information")
        order = []
        real_backup = rt_dialog.rename_core.write_backup
        real_delete = rt_dialog.rename_core.delete_orphan_jsons
        real_rename = rt_dialog.rename_core.apply_renames

        def _backup(*args, **kwargs):
            order.append("backup")
            return real_backup(*args, **kwargs)

        def _delete(*args, **kwargs):
            order.append("delete")
            return real_delete(*args, **kwargs)

        def _rename(*args, **kwargs):
            order.append("rename")
            return real_rename(*args, **kwargs)

        monkeypatch.setattr(
            rt_dialog.rename_core, "write_backup", _backup
        )
        monkeypatch.setattr(
            rt_dialog.rename_core, "delete_orphan_jsons", _delete
        )
        monkeypatch.setattr(
            rt_dialog.rename_core, "apply_renames", _rename
        )
        dialog = _dialog(data)
        assert dialog.execute() is not None
        assert order == ["backup", "delete", "rename"]

    def test_protected_json_survives_the_run(self, rt_parent, monkeypatch):
        _parent, data = rt_parent
        make_pair(data, "a", "person")
        write_json(data, "c.json", shapes=[])
        write_image(data, "c.tif")
        _capture(monkeypatch, "information")
        dialog = _dialog(data)
        result = dialog.execute()
        assert result is not None
        assert result["deleted"] == 0
        assert os.path.isfile(os.path.join(data, "c.json"))

    def test_skipped_candidate_is_reported(self, rt_parent, monkeypatch):
        _parent, data = rt_parent
        make_pair(data, "a", "person")
        write_json(data, "c.json", shapes=[])
        _capture(monkeypatch, "information")
        dialog = _dialog(data)
        dialog._plan.cleanable.append("a.json")
        result = dialog.execute()
        assert result is not None
        assert result["deleted"] == 1
        assert result["delete_skipped"] == [
            ("a.json", "已有同 stem 的其他文件")
        ]
        assert any(
            line.startswith("跳过 1 个无图 json：")
            and "a.json" in line
            for line in dialog.log_lines()
        )

    def test_delete_failure_does_not_stop_the_rename(
        self, rt_parent, monkeypatch
    ):
        _parent, data = rt_parent
        make_pair(data, "a", "person")
        write_json(data, "c.json", shapes=[])
        _capture(monkeypatch, "information")
        real_remove = rt_dialog.rename_core.os.remove

        def _remove(path):
            if os.path.basename(path) == "c.json":
                raise OSError("locked")
            real_remove(path)

        monkeypatch.setattr(
            rt_dialog.rename_core.os, "remove", _remove
        )
        dialog = _dialog(data)
        result = dialog.execute()
        assert result is not None
        assert result["deleted"] == 0
        assert result["delete_skipped"] == [
            ("c.json", "删除失败：locked")
        ]
        assert os.path.isfile(os.path.join(data, "c.json"))
        assert os.path.isfile(os.path.join(data, "person_1.jpg"))

    def test_delete_error_fails_before_the_rename(
        self, rt_parent, monkeypatch
    ):
        _parent, data = rt_parent
        make_pair(data, "a", "person")
        write_json(data, "c.json", shapes=[])
        seen = _capture(monkeypatch, "warning")
        dialog = _dialog(data)

        def _boom(_plan, progress=None):
            raise core.RenameError("坏了")

        monkeypatch.setattr(
            rt_dialog.rename_core, "delete_orphan_jsons", _boom
        )
        assert dialog.execute() is None
        assert seen
        lines = dialog.log_lines()
        assert "重命名失败：坏了" in lines
        assert any(line.startswith("已备份：") for line in lines)
        assert not any(line.startswith("已重命名：") for line in lines)
        assert os.path.isfile(os.path.join(data, "a.jpg"))
        assert not os.path.isfile(os.path.join(data, "person_1.jpg"))

    def test_rename_failure_names_the_deletion(
        self, rt_parent, monkeypatch
    ):
        _parent, data = rt_parent
        make_pair(data, "a", "person")
        write_json(data, "c.json", shapes=[])
        _capture(monkeypatch, "warning")
        dialog = _dialog(data)

        def _boom(_plan, progress=None, stage_progress=None):
            raise core.RenameError("坏了")

        monkeypatch.setattr(
            rt_dialog.rename_core, "apply_renames", _boom
        )
        assert dialog.execute() is None
        lines = dialog.log_lines()
        assert "重命名失败：坏了" in lines
        assert (
            "已删除 1 个无图 json（备份 zip 中留有存档，可恢复）"
            in lines
        )
        assert any(line.startswith("已备份：") for line in lines)
        assert "c.json" not in os.listdir(data)

    def test_folder_without_orphans_keeps_the_old_report(
        self, rt_parent, monkeypatch
    ):
        _parent, data = rt_parent
        make_pair(data, "a", "person")
        _capture(monkeypatch, "information")
        dialog = _dialog(data)
        assert "待删除" not in dialog.plain_text()
        result = dialog.execute()
        assert result["deleted"] == 0
        assert result["deleted_names"] == []
        assert result["delete_skipped"] == []
        assert not any(
            line.startswith("已删除") for line in dialog.log_lines()
        )
