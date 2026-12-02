"""Tests of the suffix marker: naming, parsing and preservation."""

import datetime
import os

import pytest

from anylabeling.custom.rename_tool import rename_core as core

from conftest import (
    make_pair,
    read_json_file,
    write_image,
    write_json,
)

STAMP = "202611291827"
SUFFIX = "春勤"


def _plan(root, suffix="", time_stamp=STAMP, force_suffix=False):
    """Scan root and resolve the targets with one minute stamp."""

    return core.resolve_targets(
        core.plan_directory(root),
        suffix=suffix,
        time_stamp=time_stamp,
        force_suffix=force_suffix,
    )


def _item(root, name, suffix="", time_stamp=STAMP, force_suffix=False):
    """Return the item whose image is name."""

    plan = _plan(
        root,
        suffix=suffix,
        time_stamp=time_stamp,
        force_suffix=force_suffix,
    )
    for item in plan.items:
        if item.image_name == name:
            return item
    raise AssertionError("%s not planned: %r" % (name, plan.items))


class TestNormalizeSuffix:
    """The suffix must stay parseable and legal in a file name."""

    def test_blank_is_no_suffix(self):
        assert core.normalize_suffix("") == ("", "")
        assert core.normalize_suffix("   ") == ("", "")
        assert core.normalize_suffix(None) == ("", "")

    def test_text_is_trimmed(self):
        assert core.normalize_suffix(" 春勤 ") == (SUFFIX, "")

    def test_space_inside_is_kept(self):
        assert core.normalize_suffix("春 勤") == ("春 勤", "")

    @pytest.mark.parametrize(
        "raw",
        [
            "春_勤",
            "a/b",
            "a\\b",
            "a:b",
            "a*b",
            "a?b",
            "a<b",
            "a>b",
            "a|b",
            'a"b',
        ],
    )
    def test_rejected_characters(self, raw):
        suffix, error = core.normalize_suffix(raw)
        assert suffix == ""
        assert "后缀不能包含这些字符" in error

    def test_double_dot_is_rejected(self):
        suffix, error = core.normalize_suffix("a..b")
        assert suffix == ""
        assert ".." in error


class TestNowStamp:
    """The stamp is the local minute of the run."""

    def test_shape(self):
        stamp = core.now_stamp()
        assert len(stamp) == 12
        assert stamp.isdigit()

    def test_matches_now(self):
        before = datetime.datetime.now().strftime("%Y%m%d%H%M")
        stamp = core.now_stamp()
        after = datetime.datetime.now().strftime("%Y%m%d%H%M")
        assert stamp in (before, after)


class TestSplitSuffixedStem:
    """Only a complete, parseable block counts as a suffix."""

    def test_full_block(self):
        assert core.split_suffixed_stem(
            "person_1_春勤_202611291827sf"
        ) == ("person_1", SUFFIX, STAMP)

    def test_plain_stem(self):
        assert core.split_suffixed_stem("person_1") is None

    def test_short_time(self):
        assert core.split_suffixed_stem(
            "person_1_春勤_20261129182sf"
        ) is None

    def test_legacy_date_block_is_still_parsed(self):
        assert core.split_suffixed_stem(
            "person_1_春勤_20251231sf"
        ) == ("person_1", SUFFIX, "20251231")

    def test_base_must_be_numbered(self):
        assert core.split_suffixed_stem("春勤_202611291827sf") is None
        assert core.split_suffixed_stem(
            "person_春勤_202611291827sf"
        ) is None

    def test_digits_in_label(self):
        assert core.split_suffixed_stem(
            "car2_3_春勤_202611291827sf"
        ) == ("car2_3", SUFFIX, STAMP)

    def test_underscore_in_suffix_is_not_parsed(self):
        assert core.split_suffixed_stem(
            "person_1_春_勤_202611291827sf"
        ) is None

    def test_numeric_suffix(self):
        assert core.split_suffixed_stem(
            "person_1_123_202611291827sf"
        ) == ("person_1", "123", STAMP)


class TestSuffixTargets:
    """The computed target names and their numbering."""

    def test_empty_suffix_keeps_the_old_rule(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        item = _item(rt_dataset, "a.jpg")
        assert item.action == core.ACTION_RENAME
        assert item.target_stem == "person_1"
        assert item.suffix == ""
        assert item.suffix_time == ""

    def test_suffix_is_appended(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        item = _item(rt_dataset, "a.jpg", suffix=SUFFIX)
        assert item.action == core.ACTION_RENAME
        assert item.target_stem == "person_1_春勤_202611291827sf"
        assert item.target_image_name() == (
            "person_1_春勤_202611291827sf.jpg"
        )
        assert item.target_json_name() == (
            "person_1_春勤_202611291827sf.json"
        )
        assert item.suffix == SUFFIX
        assert item.suffix_time == STAMP

    def test_glued_number_is_normalized(self, rt_dataset):
        make_pair(rt_dataset, "a0_zangwu1", "a0_zangwu")
        item = _item(rt_dataset, "a0_zangwu1.jpg", suffix=SUFFIX)
        assert item.target_stem == "a0_zangwu_1_春勤_202611291827sf"

    def test_compliant_name_still_takes_the_suffix(self, rt_dataset):
        make_pair(rt_dataset, "person_5", "person")
        item = _item(rt_dataset, "person_5.jpg", suffix=SUFFIX)
        assert item.action == core.ACTION_RENAME
        assert item.target_stem == "person_5_春勤_202611291827sf"

    def test_suffixed_file_is_already(self, rt_dataset):
        make_pair(rt_dataset, "person_1_春勤_202611291827sf", "person")
        item = _item(
            rt_dataset, "person_1_春勤_202611291827sf.jpg", suffix=SUFFIX
        )
        assert item.action == core.ACTION_ALREADY
        assert item.target_stem == "person_1_春勤_202611291827sf"

    def test_existing_suffix_beats_the_input(self, rt_dataset):
        make_pair(rt_dataset, "person_1_春勤_202611291827sf", "person")
        item = _item(
            rt_dataset, "person_1_春勤_202611291827sf.jpg", suffix="冬勤"
        )
        assert item.action == core.ACTION_ALREADY
        assert item.suffix == SUFFIX
        assert item.suffix_time == STAMP

    def test_existing_suffix_survives_an_empty_input(self, rt_dataset):
        make_pair(rt_dataset, "person_1_春勤_202611291827sf", "person")
        item = _item(
            rt_dataset, "person_1_春勤_202611291827sf.jpg", suffix=""
        )
        assert item.action == core.ACTION_ALREADY
        assert item.suffix == SUFFIX

    def test_relabel_keeps_the_block(self, rt_dataset):
        make_pair(rt_dataset, "a_5_春勤_20200101sf", "dog")
        item = _item(
            rt_dataset, "a_5_春勤_20200101sf.jpg", suffix=SUFFIX
        )
        assert item.target_stem == "dog_1_春勤_20200101sf"
        assert item.suffix == SUFFIX
        assert item.suffix_time == "20200101"

    def test_relabel_takes_the_smallest_free_number(self, rt_dataset):
        make_pair(rt_dataset, "dog_1_冬勤_202611291827sf", "dog")
        make_pair(rt_dataset, "a_5_春勤_202611291827sf", "dog")
        plan = _plan(rt_dataset, suffix=SUFFIX)
        by_name = {item.image_name: item for item in plan.items}
        assert by_name["dog_1_冬勤_202611291827sf.jpg"].action == (
            core.ACTION_ALREADY
        )
        assert by_name["a_5_春勤_202611291827sf.jpg"].target_stem == (
            "dog_2_春勤_202611291827sf"
        )

    def test_suffixed_file_reserves_its_number(self, rt_dataset):
        make_pair(rt_dataset, "person_1_春勤_202611291827sf", "person")
        make_pair(rt_dataset, "a", "person")
        plan = _plan(rt_dataset, suffix=SUFFIX)
        by_name = {item.image_name: item for item in plan.items}
        assert by_name["a.jpg"].target_stem == (
            "person_2_春勤_202611291827sf"
        )

    def test_plain_number_is_kept(self, rt_dataset):
        make_pair(rt_dataset, "person_3", "person")
        make_pair(rt_dataset, "a", "person")
        plan = _plan(rt_dataset, suffix=SUFFIX)
        by_name = {item.image_name: item for item in plan.items}
        assert by_name["person_3.jpg"].target_stem == (
            "person_3_春勤_202611291827sf"
        )
        assert by_name["a.jpg"].target_stem == (
            "person_1_春勤_202611291827sf"
        )

    def test_numeric_suffix_round_trips(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        item = _item(rt_dataset, "a.jpg", suffix="123")
        assert item.target_stem == "person_1_123_202611291827sf"
        assert core.split_suffixed_stem(item.target_stem) == (
            "person_1", "123", STAMP
        )

    def test_invalid_suffix_raises(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        with pytest.raises(core.RenameError):
            core.resolve_targets(
                core.plan_directory(rt_dataset), suffix="春_勤"
            )

    def test_invalid_time_raises(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        with pytest.raises(core.RenameError):
            core.resolve_targets(
                core.plan_directory(rt_dataset),
                suffix=SUFFIX,
                time_stamp="2026",
            )

    def test_repeated_resolve_is_stable(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        plan = core.plan_directory(rt_dataset)
        core.resolve_targets(plan, suffix=SUFFIX, time_stamp=STAMP)
        first = [
            (item.stem, item.target_stem, item.action)
            for item in plan.items
        ]
        core.resolve_targets(plan, suffix="", time_stamp=STAMP)
        core.resolve_targets(plan, suffix=SUFFIX, time_stamp=STAMP)
        again = [
            (item.stem, item.target_stem, item.action)
            for item in plan.items
        ]
        assert again == first


class TestSuffixApply:
    """The in place rename and the idempotent second run."""

    def test_entry_names_are_legal(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        plan = _plan(rt_dataset, suffix=SUFFIX)
        assert plan.blocked() is False
        assert core.check_entry_names(plan) == []

    def test_image_and_json_are_renamed(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        result = core.apply_renames(_plan(rt_dataset, suffix=SUFFIX))
        assert result["renamed"] == 2
        assert sorted(os.listdir(rt_dataset)) == [
            "person_1_春勤_202611291827sf.jpg",
            "person_1_春勤_202611291827sf.json",
        ]
        document = read_json_file(
            rt_dataset, "person_1_春勤_202611291827sf.json"
        )
        assert document["imagePath"] == (
            "person_1_春勤_202611291827sf.jpg"
        )

    def test_second_run_is_already(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        core.apply_renames(_plan(rt_dataset, suffix=SUFFIX))
        again = _plan(rt_dataset, suffix=SUFFIX)
        assert again.valid_items() == []
        assert core.check_entry_names(again) == []

    def test_second_run_with_another_suffix_is_already(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        core.apply_renames(_plan(rt_dataset, suffix=SUFFIX))
        again = _plan(rt_dataset, suffix="冬勤", time_stamp="202611292000")
        assert again.valid_items() == []

    def test_raw_label_is_kept_without_a_suffix(self, rt_dataset):
        make_pair(rt_dataset, "person__1", "person")
        item = _item(rt_dataset, "person__1.jpg", suffix="")
        assert item.action == core.ACTION_ALREADY
        assert item.target_stem == "person__1"
        suffixed = _item(rt_dataset, "person__1.jpg", suffix=SUFFIX)
        assert suffixed.target_stem == "person_1_春勤_202611291827sf"

    def test_legacy_date_block_is_preserved(self, rt_dataset):
        make_pair(rt_dataset, "person_1_春勤_20251231sf", "person")
        item = _item(
            rt_dataset, "person_1_春勤_20251231sf.jpg", suffix=SUFFIX
        )
        assert item.action == core.ACTION_ALREADY
        assert item.suffix == SUFFIX
        assert item.suffix_time == "20251231"

    def test_foreign_underscore_suffix_is_plain(self, rt_dataset):
        make_pair(rt_dataset, "a_1_春_勤_202611291827sf", "person")
        item = _item(
            rt_dataset, "a_1_春_勤_202611291827sf.jpg", suffix=""
        )
        assert item.target_stem == "person_1"


class TestResultPlan:
    """The post-run plan reuses the labels instead of re-reading json."""

    def test_after_a_suffixed_run(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        plan = _plan(rt_dataset, suffix=SUFFIX)
        result = core.apply_renames(plan)
        fresh = core.result_plan(plan, result)
        assert core.check_entry_names(fresh) == []
        core.resolve_targets(
            fresh, suffix=SUFFIX, time_stamp=STAMP
        )
        assert fresh.valid_items() == []
        assert [item.stem for item in fresh.items] == [
            "person_1_春勤_202611291827sf"
        ]
        assert fresh.items[0].label == "person"

    def test_deleted_orphan_leaves_the_plan(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        write_json(rt_dataset, "c.json", shapes=[])
        plan = core.resolve_targets(core.plan_directory(rt_dataset))
        result = core.delete_orphan_jsons(plan)
        fresh = core.result_plan(plan, result)
        assert fresh.ignored == []
        assert fresh.cleanable == []
        assert fresh.items[0].label == "person"

    def test_mirrored_and_kept_items_survive(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        make_pair(rt_dataset, "person_1", "person")
        write_image(rt_dataset, "classes.txt", b"person\n")
        plan = _plan(rt_dataset, suffix=SUFFIX)
        result = core.apply_renames(plan)
        fresh = core.result_plan(plan, result)
        assert fresh.mirrored == ["classes.txt"]
        assert sorted(item.image_name for item in fresh.items) == [
            "person_1_春勤_202611291827sf.jpg",
            "person_2_春勤_202611291827sf.jpg",
        ]
        assert core.check_entry_names(fresh) == []

class TestForceSuffix:
    """force_suffix rewrites or removes an existing suffix block."""

    def test_existing_block_is_rewritten(self, rt_dataset):
        make_pair(rt_dataset, "person_1_春勤_20251231sf", "person")
        item = _item(
            rt_dataset,
            "person_1_春勤_20251231sf.jpg",
            suffix="冬勤",
            force_suffix=True,
        )
        assert item.action == core.ACTION_RENAME
        assert item.target_stem == "person_1_冬勤_202611291827sf"
        assert item.suffix == "冬勤"
        assert item.suffix_time == STAMP

    def test_same_suffix_updates_the_minute(self, rt_dataset):
        make_pair(rt_dataset, "person_1_春勤_20251231sf", "person")
        item = _item(
            rt_dataset,
            "person_1_春勤_20251231sf.jpg",
            suffix=SUFFIX,
            force_suffix=True,
        )
        assert item.target_stem == "person_1_春勤_202611291827sf"

    def test_blank_suffix_removes_the_block(self, rt_dataset):
        make_pair(rt_dataset, "person_1_春勤_202611291827sf", "person")
        item = _item(
            rt_dataset,
            "person_1_春勤_202611291827sf.jpg",
            suffix="",
            force_suffix=True,
        )
        assert item.action == core.ACTION_RENAME
        assert item.target_stem == "person_1"
        assert item.suffix == ""
        assert item.suffix_time == ""

    def test_blank_suffix_keeps_a_plain_name(self, rt_dataset):
        make_pair(rt_dataset, "person_1", "person")
        item = _item(
            rt_dataset, "person_1.jpg", suffix="", force_suffix=True
        )
        assert item.action == core.ACTION_ALREADY
        assert item.target_stem == "person_1"

    def test_force_relabels_with_the_new_label(self, rt_dataset):
        make_pair(rt_dataset, "a_5_春勤_202611291827sf", "dog")
        item = _item(
            rt_dataset,
            "a_5_春勤_202611291827sf.jpg",
            suffix="冬勤",
            force_suffix=True,
        )
        assert item.target_stem == "dog_1_冬勤_202611291827sf"

    def test_force_adds_a_block_to_a_plain_pair(self, rt_dataset):
        make_pair(rt_dataset, "a", "person")
        item = _item(
            rt_dataset, "a.jpg", suffix=SUFFIX, force_suffix=True
        )
        assert item.target_stem == "person_1_春勤_202611291827sf"

    def test_force_keeps_the_same_minute_still(self, rt_dataset):
        make_pair(rt_dataset, "person_1_春勤_202611291827sf", "person")
        item = _item(
            rt_dataset,
            "person_1_春勤_202611291827sf.jpg",
            suffix=SUFFIX,
            force_suffix=True,
        )
        assert item.action == core.ACTION_ALREADY

    def test_force_next_minute_rewrites_again(self, rt_dataset):
        make_pair(rt_dataset, "person_1_春勤_202611291827sf", "person")
        item = _item(
            rt_dataset,
            "person_1_春勤_202611291827sf.jpg",
            suffix=SUFFIX,
            time_stamp="202611291828",
            force_suffix=True,
        )
        assert item.action == core.ACTION_RENAME
        assert item.target_stem == "person_1_春勤_202611291828sf"

    def test_force_blank_normalizes_the_raw_label(self, rt_dataset):
        make_pair(rt_dataset, "person__1", "person")
        item = _item(
            rt_dataset, "person__1.jpg", suffix="", force_suffix=True
        )
        assert item.action == core.ACTION_RENAME
        assert item.target_stem == "person_1"


