"""Rename a flat dataset folder by dominant label, in place after a backup.

The tool works on the top level of one folder. It pairs every image with
the json of the same stem, derives the dominant label of that json and
computes the name each pair should carry. Execution is three steps:

1. write_backup: every top level file of the folder is written into one
   zip under its current name. Images are stored, everything else is
   deflated; the archive is built as <backup>.part and moved over the
   final name with os.replace once it is closed, so a failure never
   leaves a half written archive under the final name.
2. delete_orphan_jsons: the ignored json files whose stem carries no
   other top level item are removed permanently. The caller runs it
   after write_backup, so the archive keeps every deleted file under
   its current name; the function itself never writes anything.
3. apply_renames: the image/json pairs whose target name differs are
   renamed inside the folder itself. A renamed json is rewritten as well
   so its imagePath names the new image file. Every source file is first
   moved to a private staging name, then to its target, which keeps a
   target free even when it equals the source name of another item. A
   write protected json is made writable before it is rewritten and
   stays writable afterwards; the run reports those files. A failure
   triggers a best effort rollback of the moves made so far; the backup
   from step 1 stays the final safety net.

Naming rules:

* the target stem of an item is <label>_<n>, or
  <label>_<n>_<suffix>_<YYYYMMDDHHMM>sf when the run carries a suffix
  or when the item already carries that block; n is a canonical
  decimal number starting at 1 (no leading zero); the time stamp is
  the local minute the run is started in;

* the number of a <label>_<n> prefix is kept - with or without a
  suffix block - as long as the prefix label still matches;
* an item whose computed target equals its current file name is
  compliant already: it is left alone and merely reserves its number;
* a suffix block is never edited: an item that already ends in
  _<suffix>_<time>sf keeps its suffix and its time, whatever suffix
  the run asks for; only an item without a block takes the run
  suffix, and that suffix is appended even to a name that is
  compliant already. A legacy block that carries an 8 digit date
  instead of the 12 digit minute stamp is preserved the same way;
* a suffix may not contain an underscore, a character a file name
  cannot carry, or two dots: such a block would be ambiguous to parse
  or its target name illegal, so the caller gets a Chinese reason
  instead of a plan;
* labels are sanitized (file name illegal characters collapse into a
  single underscore) before the occurrence count is taken;
* a json without the image of the same stem is ignored: it is not part
  of the plan at all - not an item, not a renamed file, not counted by
  total_files() - and it never blocks. It is only reported as a number
  by RenamePlan.stats() and RenamePlan.ignored; the subset that may be
  deleted is RenamePlan.cleanable, a json whose stem (folded to lower
  case) carries no other top level non-json item, whatever extension
  that item has, a directory included. A json paired with an image the
  rename tool does not recognize (.tif, .gif, .heic ...) is therefore
  never a delete candidate. The backup still keeps every ignored json,
  because the backup mirrors the folder as it is.

Blocking conditions - any of them disables execution, no backup is
written and no file is renamed:

* an image without the json of the same stem;
* a json that cannot be parsed, or whose top level is not an object;
* a sub directory (only top level files are handled);
* one stem carrying several images or several json files;
* a computed target name that collides with a mirrored entry name;
* a file name that is not a legal target name;
* a plan that does not carry every top level file exactly once.

Target names are validated before anything is opened and by the preview
too: a name must be non empty, must not contain a slash or two dots and
must not be an absolute path, and every source file appears exactly
once.
"""

from __future__ import annotations

import datetime
import json
import os
import os.path as osp
import posixpath
import re
import stat
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

__all__ = [
    "ACTION_ALREADY",
    "ACTION_RENAME",
    "BACKUP_DEFAULT_SUFFIX",
    "BACKUP_FALLBACK_FORMAT",
    "COMPLIANT",
    "IMAGE_EXTS",
    "METHOD_IMAGE",
    "METHOD_OTHER",
    "PART_SUFFIX",
    "STAGING_PREFIX",
    "SUFFIX_MARKER",
    "SUFFIX_TIME_FORMAT",
    "RenameError",
    "RenameItem",
    "RenamePlan",
    "apply_renames",
    "compose_stem",
    "delete_orphan_jsons",
    "dominant_label",
    "json_with_image_path",
    "natural_key",
    "normalize_suffix",
    "plan_directory",
    "resolve_output_path",
    "resolve_targets",
    "result_plan",
    "sanitize_label",
    "now_stamp",
    "split_suffixed_stem",
    "write_backup",
]

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
PART_SUFFIX = ".part"
BACKUP_DEFAULT_SUFFIX = "_backup"
BACKUP_FALLBACK_FORMAT = "{stem}_{index}{suffix}"
STAGING_PREFIX = ".xal-rename-"
_STAGE_PROGRESS_EVERY = 64
METHOD_IMAGE = zipfile.ZIP_STORED
METHOD_OTHER = zipfile.ZIP_DEFLATED

COMPLIANT = re.compile(r"^(?P<label>.+)_(?P<n>[1-9][0-9]*)$")

SUFFIX_MARKER = "sf"
SUFFIX_TIME_FORMAT = "%Y%m%d%H%M"
SUFFIXED_STEM = re.compile(
    r"^(?P<base>.+)_(?P<suffix>[^_]+)_(?P<time>\d{8}(?:\d{4})?)sf$"
)
SUFFIX_REJECTED = "_\\/:*?\"<>|"

ACTION_RENAME = "rename"
ACTION_ALREADY = "already"

_WINDOWS_SEP = chr(92)


class RenameError(Exception):
    """Raised when a rename plan cannot be backed up or applied."""


@dataclass
class RenameItem:
    """One image/json pair of the source folder and its target name.

    action is one of ACTION_RENAME or ACTION_ALREADY; error carries
    the scan problem of a blocked item and is empty for a healthy one.
    """

    stem: str
    image_name: str
    json_name: str
    label: str = ""
    target_stem: str = ""
    action: str = ""
    error: str = ""
    suffix: str = ""
    suffix_time: str = ""

    def target_image_name(self) -> str:
        """Return the target file name of the image."""

        return self.target_stem + osp.splitext(self.image_name)[1]

    def target_json_name(self) -> str:
        """Return the target file name of the json."""

        return self.target_stem + ".json"

    def image_entry_name(self) -> str:
        """Return the planned file name of the image.

        A plan that was never resolved (a blocked folder) has no target
        stem yet: the file then keeps its source name.
        """

        if not self.target_stem:
            return self.image_name
        return self.target_image_name()

    def json_entry_name(self) -> str:
        """Return the planned file name of the json, source name if none."""

        if not self.target_stem:
            return self.json_name
        return self.target_json_name()

    def is_renamed(self) -> bool:
        """Return True when this item carries a new name."""

        return self.action == ACTION_RENAME


@dataclass
class RenamePlan:
    """Scan result of one source folder plus the computed targets.

    items holds every image/json pair of the folder in natural order,
    mirrored holds every top level file that no item refers to: a
    classes.txt, a hidden file, the second image of a stem collision
    (B5), any binary file. Those files are what entries() mirrors
    verbatim, under their current name.
    ignored holds the json files of the top level whose stem carries no
    image: such a file is not an item and not a mirrored entry either,
    it is simply left out of the plan and never blocks. Only stats()
    and the dialog report it as a number.
    cleanable is the subset of ignored a caller may delete: a json
    whose stem (folded to lower case) carries no other top level item
    that is not a json, whatever its extension, a directory included.
    A json paired with an image the rename tool does not recognize
    (.tif, .gif, .heic ...) is therefore protected.
    blockers lists the Chinese reasons that forbid execution;
    plan_directory fills it for a malformed folder, resolve_targets and
    check_entry_names may append more.
    """

    directory: str
    items: List[RenameItem] = field(default_factory=list)
    mirrored: List[str] = field(default_factory=list)
    ignored: List[str] = field(default_factory=list)
    cleanable: List[str] = field(default_factory=list)
    blockers: List[str] = field(default_factory=list)

    def blocked(self) -> bool:
        """Return True when execution has to stay disabled."""

        return bool(self.blockers)

    def valid_items(self) -> List[RenameItem]:
        """Return the items that carry a new name."""

        return [item for item in self.items if item.is_renamed()]

    def unchanged_items(self) -> List[RenameItem]:
        """Return the items that keep their current name."""

        return [item for item in self.items if not item.is_renamed()]

    def entries(self) -> List[Tuple[str, str]]:
        """Return (source name, target name) pairs in natural order.

        An item whose json is missing from the folder (the B1 blocker)
        contributes its image only: the phantom json name is never part
        of the plan, and never counted either. The missing json is
        recognized by the item error, not by one isfile call per item:
        the scan already established which pairs are complete, and a
        json that vanishes later makes check_entry_names report a
        ghost instead of a silent omission.
        """

        pairs: List[Tuple[str, str]] = []
        for name in self.mirrored:
            pairs.append((name, name))
        for item in self.items:
            pairs.append((item.image_name, item.image_entry_name()))
            if item.error != "缺少同名 json":
                pairs.append((item.json_name, item.json_entry_name()))
        return pairs

    def total_files(self) -> int:
        """Return the number of plan entries, ignored json excluded."""

        return len(self.entries())

    def stats(self) -> Dict[str, int]:
        """Return the file counters of the source folder.

        total counts every top level file, that is every entry plus
        every ignored json; the four other keys are mutually exclusive
        and always add up to total, and total - ignored is the entry
        count of the plan. The buckets are filled from the listing
        itself - images, json paired with an image, json without one
        (ignored) and everything else - so no file can escape them even
        when a stem carries variant json spellings. A folder that
        cannot be listed at all yields all zeroes instead of raising:
        the scan already refuses such a folder, but stats() may be
        asked for a plan that was built by hand.
        """

        names = _top_level_files(self.directory)
        if names is None:
            return {
                "total": 0,
                "images": 0,
                "json": 0,
                "ignored": 0,
                "other": 0,
            }
        image_stems = set()
        for name in names:
            stem, ext = osp.splitext(name)
            if ext.lower() in IMAGE_EXTS:
                image_stems.add(stem)
        images = 0
        paired = 0
        ignored = 0
        other = 0
        for name in names:
            stem, ext = osp.splitext(name)
            lower = ext.lower()
            if lower in IMAGE_EXTS:
                images += 1
            elif lower == ".json" and stem in image_stems:
                paired += 1
            elif lower == ".json":
                ignored += 1
            else:
                other += 1
        return {
            "total": len(names),
            "images": images,
            "json": paired,
            "ignored": ignored,
            "other": other,
        }

    def item_by_filename(self, name: str) -> Optional[RenameItem]:
        """Return the item owning name, or None."""

        for item in self.items:
            if name in (item.image_name, item.json_name):
                return item
        return None

    def unchanged_names(self) -> List[str]:
        """Return the current file names of every non renamed item."""

        names: List[str] = []
        for item in self.items:
            if not item.is_renamed():
                names.append(item.image_name)
                names.append(item.json_name)
        names.extend(self.mirrored)
        return names


def entry_name_ok(name: str) -> bool:
    """Return True when name is a legal target file name."""

    if not name or name in (".", ".."):
        return False
    if "/" in name or _WINDOWS_SEP in name:
        return False
    if ".." in name:
        return False
    return not osp.isabs(name)


def natural_key(value: str) -> List[Tuple[int, object]]:
    """Sort key that keeps image_2 before image_10.

    Every chunk carries its kind in front of its value: 0 for a run of
    digits, 1 for a folded character. Two chunks of the same kind
    compare by number or by text, two chunks of a different kind
    compare by kind first, so a folder that mixes names such as 1.jpg
    and a.jpg, or a.jpg and a2.jpg, sorts instead of raising a
    TypeError.

    Only decimal digits open a numeric run. A superscript such as the
    two of a² passes str.isdigit() but int() rejects it with a
    ValueError, so it is compared as the ordinary character it is.
    That matters because plan_directory and check_entry_names run
    inside a Qt slot: an uncaught exception in a slot makes PyQt
    abort the whole application.
    """

    chunks: List[Tuple[int, object]] = []
    buffer = ""
    for char in value:
        if char.isdecimal():
            buffer += char
        else:
            if buffer:
                chunks.append((0, int(buffer)))
                buffer = ""
            chunks.append((1, char.lower()))
    if buffer:
        chunks.append((0, int(buffer)))
    return chunks


def sanitize_label(raw: str) -> str:
    """Turn a raw label into a safe file name component."""

    name = re.sub(r'[\\/:*?"<>|]+', "_", str(raw))
    name = re.sub(r"_+", "_", name).strip("._ ")
    return name or "unnamed"


def normalize_suffix(raw: object) -> Tuple[str, str]:
    """Return the safe suffix and the reason it is unusable.

    The suffix sits between two underscores of the target name, so it
    may not contain an underscore itself: the trailing
    _<suffix>_<time>sf block would be ambiguous to parse otherwise.
    The characters a file name cannot carry and two consecutive dots
    are refused as well. A blank value means "no suffix" and is always
    valid.
    """

    suffix = str(raw if raw is not None else "").strip()
    if not suffix:
        return "", ""
    rejected = sorted(
        {char for char in suffix if char in SUFFIX_REJECTED}
    )
    if rejected:
        return "", "后缀不能包含这些字符：%s" % " ".join(rejected)
    if ".." in suffix:
        return "", "后缀不能包含两个连续的点（..）"
    return suffix, ""


def now_stamp() -> str:
    """Return the local minute of now as YYYYMMDDHHMM."""

    return datetime.datetime.now().strftime(SUFFIX_TIME_FORMAT)


def split_suffixed_stem(
    stem: str,
) -> Optional[Tuple[str, str, str]]:
    """Split <base>_<suffix>_<time>sf into its three parts.

    The time is the 12 digit minute stamp of the current format;
    a legacy 8 digit date is accepted too, so a folder renamed by an
    older build keeps its block instead of being renumbered. A stem
    without that trailing block, or whose leading part is not a plain
    <label>_<n>, returns None and is read as an ordinary source stem.
    The base is matched greedily, exactly like COMPLIANT reads the
    label, so a label carrying digits or underscores stays whole; the
    suffix may not contain an underscore, which is what keeps the
    split unambiguous.
    """

    match = SUFFIXED_STEM.match(stem)
    if match is None:
        return None
    base = match.group("base")
    if COMPLIANT.match(base) is None:
        return None
    return base, match.group("suffix"), match.group("time")


def compose_stem(
    label: str,
    number: int,
    suffix: str = "",
    time_stamp: str = "",
) -> str:
    """Return <label>_<n>, with the suffix block appended when given."""

    base = "%s_%d" % (label, number)
    if not suffix:
        return base
    return "%s_%s_%s%s" % (base, suffix, time_stamp, SUFFIX_MARKER)


def dominant_label(json_path: str) -> Tuple[str, str]:
    """Return the dominant label and the error of one annotation file.

    The label that occurs most often wins, a tie goes to the one seen
    first. Shapes are counted after sanitizing, so the count compares
    the names that would end up on disk. An empty shape list, or shapes
    carrying no label at all, is background. A json that cannot be read
    or parsed, or whose top level is not an object, yields an empty
    label and a Chinese error text.
    """

    try:
        with open(json_path, "rb") as handle:
            data = json.loads(handle.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError) as error:
        return "", "json 读取失败：%s" % error
    except ValueError as error:
        return "", "json 解析失败：%s" % error
    if not isinstance(data, dict):
        return "", "json 顶层不是对象"
    shapes = data.get("shapes")
    if not isinstance(shapes, list) or not shapes:
        return "background", ""
    counts: Dict[str, int] = {}
    order: List[str] = []
    for shape in shapes:
        if not isinstance(shape, dict):
            continue
        raw = str(shape.get("label", "") or "").strip()
        if not raw:
            continue
        clean = sanitize_label(raw)
        if clean not in counts:
            counts[clean] = 0
            order.append(clean)
        counts[clean] += 1
    if not order:
        return "background", ""
    best = order[0]
    for name in order:
        if counts[name] > counts[best]:
            best = name
    return best, ""


def resolve_output_path(directory: str, filename: str) -> str:
    """Return a backup path inside directory that does not exist yet.

    The requested name is used as is when it is free, otherwise _2, _3
    ... is inserted before the extension until an unused name shows up.
    An empty file name falls back to dataset_backup.zip.
    """

    name = (filename or "").strip() or "dataset_backup.zip"
    root, ext = osp.splitext(name)
    if not ext:
        ext = ".zip"
    candidate = osp.join(directory, name)
    index = 2
    while osp.exists(candidate):
        candidate = osp.join(directory, BACKUP_FALLBACK_FORMAT.format(
            stem=root, index=index, suffix=ext
        ))
        index += 1
    return candidate


def _is_dir(path: str) -> bool:
    """Return True when path is a directory, False on any OS error."""

    try:
        return osp.isdir(path)
    except OSError:
        return False


def _read_dir(directory: str) -> List[str]:
    """Return the top level entries in natural order."""

    try:
        names = list(os.listdir(directory))
    except OSError as error:
        raise RenameError("无法读取目录：%s（%s）" % (directory, error))
    names.sort(key=natural_key)
    return names


def _distinct_conflicts(
    conflicts: List[Tuple[str, str]]
) -> List[Tuple[str, str]]:
    """Return one conflict pair per conflicted stem."""

    seen: Dict[str, str] = {}
    result: List[Tuple[str, str]] = []
    for stem, other in conflicts:
        if stem in seen:
            continue
        seen[stem] = other
        result.append((stem, other))
    return result


def _cleanable_jsons(
    names: List[str], ignored: List[str]
) -> List[str]:
    """Return the ignored json files that carry no same stem sibling.

    A json is only offered to delete_orphan_jsons when its stem (folded
    to lower case) has no other top level item except json files: any
    file of another extension, a known image format or not, and any
    directory of the same stem protects it. That keeps the json of a
    .tif or a .gif image - formats the rename tool itself does not
    pair - out of the delete candidates.
    """

    groups: Dict[str, List[str]] = {}
    for name in names:
        stem = osp.splitext(name)[0].lower()
        groups.setdefault(stem, []).append(name)
    result: List[str] = []
    for name in ignored:
        stem = osp.splitext(name)[0].lower()
        protected = any(
            other != name
            and osp.splitext(other)[1].lower() != ".json"
            for other in groups.get(stem, [])
        )
        if not protected:
            result.append(name)
    return result


def plan_directory(
    directory: str,
    progress: Optional[Callable[[int, int, str], None]] = None,
    workers: int = 1,
) -> RenamePlan:
    """Scan the top level of directory and build the rename plan.

    Nothing is written and nothing is renamed: this is a read only
    pass that enumerates the folder, pairs the files and reads the
    labels. progress(done, total, message) is called once per pair,
    in natural order, and once more with message "Done" when the scan
    finished.

    workers > 1 reads that many label files at a time and still
    consumes their results in natural order, so the plan and the
    progress sequence do not depend on the thread count. Reading the
    labels is IO bound - on Windows each first read pays for the
    antivirus scan - which is why parallel reads can be an order of
    magnitude faster. The progress callback always runs on the
    calling thread, not in a worker.
    """

    plan = RenamePlan(directory=directory)
    names = _read_dir(directory)

    subdirectories: List[str] = []
    images: Dict[str, str] = {}
    labels: Dict[str, str] = {}
    image_conflicts: List[Tuple[str, str]] = []
    label_conflicts: List[Tuple[str, str]] = []

    for name in names:
        full = osp.join(directory, name)
        if _is_dir(full):
            subdirectories.append(name)
            continue
        stem, ext = osp.splitext(name)
        lower = ext.lower()
        if lower in IMAGE_EXTS:
            if stem in images:
                image_conflicts.append((stem, images[stem]))
                image_conflicts.append((stem, name))
            else:
                images[stem] = name
            continue
        if lower == ".json":
            if stem in labels:
                label_conflicts.append((stem, labels[stem]))
                label_conflicts.append((stem, name))
            else:
                labels[stem] = name
            continue

    if subdirectories:
        plan.blockers.append(
            "%d 个子目录不支持（只处理顶层文件）：%s"
            % (len(subdirectories), "、".join(subdirectories))
        )
    all_names = {}
    for name in names:
        stem, _ext = osp.splitext(name)
        all_names.setdefault(stem, []).append(name)
    for groups in (
        _distinct_conflicts(image_conflicts),
        _distinct_conflicts(label_conflicts),
    ):
        if not groups:
            continue
        texts = []
        for stem, _other in groups:
            texts.append(
                "%s 同名" % " 与 ".join(all_names.get(stem) or [stem])
            )
        plan.blockers.append(
            "%d 组同名冲突：%s" % (len(groups), "、".join(texts))
        )

    total = len(images)
    done = 0
    bad_json: List[str] = []
    items: List[RenameItem] = []
    missing: List[str] = []
    stems = sorted(images, key=natural_key)

    def _read_label(stem: str) -> Tuple[str, str]:
        json_name = labels.get(stem)
        if json_name is None:
            return "", ""
        return dominant_label(osp.join(directory, json_name))

    def _consume(
        stem: str, lookup: Callable[[str], Tuple[str, str]]
    ) -> None:
        nonlocal done
        image_name = images[stem]
        json_name = labels.get(stem)
        done += 1
        if progress is not None:
            progress(done, total, image_name)
        if json_name is None:
            items.append(
                RenameItem(
                    stem=stem,
                    image_name=image_name,
                    json_name=stem + ".json",
                    error="缺少同名 json",
                )
            )
            missing.append(image_name)
            return
        label, error = lookup(stem)
        items.append(
            RenameItem(
                stem=stem,
                image_name=image_name,
                json_name=json_name,
                label=label,
                error=error,
            )
        )
        if error:
            bad_json.append(json_name)

    wanted = max(1, int(workers or 1))
    if wanted > 1 and total > 1:
        with ThreadPoolExecutor(
            max_workers=min(wanted, total)
        ) as pool:
            futures = {}
            for stem in stems:
                json_name = labels.get(stem)
                if json_name is None:
                    continue
                futures[stem] = pool.submit(
                    dominant_label, osp.join(directory, json_name)
                )
            for stem in stems:
                _consume(
                    stem,
                    lambda target: futures[target].result(),
                )
    else:
        for stem in stems:
            _consume(stem, _read_label)

    item_names = set()
    for item in items:
        item_names.add(item.image_name)
        item_names.add(item.json_name)
    orphan_json: List[str] = []
    for stem in sorted(labels, key=natural_key):
        if stem in images:
            continue
        orphan_json.append(labels[stem])

    plan.ignored = sorted(orphan_json, key=natural_key)
    plan.cleanable = _cleanable_jsons(names, plan.ignored)
    ignored_set = set(plan.ignored)
    mirrored_kept: List[str] = []
    for name in names:
        if name in item_names:
            continue
        if name in ignored_set:
            continue
        if _is_dir(osp.join(directory, name)):
            continue
        mirrored_kept.append(name)

    plan.items = items
    plan.mirrored = mirrored_kept

    if missing:
        plan.blockers.append(
            "%d 张图片缺少同名 json：%s"
            % (len(missing), "、".join(missing))
        )
    if bad_json:
        plan.blockers.append(
            "%d 个 json 无法解析：%s"
            % (len(bad_json), "、".join(bad_json))
        )

    if progress is not None:
        progress(total, total, "Done")
    return plan


def resolve_targets(
    plan: RenamePlan,
    suffix: str = "",
    time_stamp: Optional[str] = None,
    force_suffix: bool = False,
) -> RenamePlan:
    """Compute the target stem and the action of every item.

    A compliant item (<label>_<n> matching its own dominant label)
    keeps its number, everything else takes the smallest free number
    of its label. The same number rule applies to the prefix of an
    item that already carries a suffix block. The block itself - the
    trailing _<suffix>_<YYYYMMDDHHMM>sf - is never edited: an item
    that has one keeps it, whatever suffix the run asks for, and an
    item without one takes the run suffix, which is appended even to
    a name that is compliant already. A legacy 8 digit date block is
    preserved the same way. When force_suffix is true the existing
    block is replaced instead: every item takes the run suffix and
    the run minute - or loses its block when the suffix is blank - so
    a folder renamed with a wrong suffix, or with a stale minute, can
    be rewritten on purpose. The run suffix and the 12 digit minute
    stamp are validated here; an unusable value raises RenameError
    instead of producing a plan. A target name colliding with a kept
    name appends one blocker.
    """

    clean_suffix, error = normalize_suffix(suffix)
    if error:
        raise RenameError(error)
    stamp = now_stamp() if time_stamp is None else str(time_stamp)
    if len(stamp) != 12 or not stamp.isdigit():
        raise RenameError("时间戳必须是 12 位数字：%s" % stamp)

    for item in plan.items:
        item.target_stem = ""
        item.action = ""
        item.suffix = ""
        item.suffix_time = ""

    reserved: Dict[str, set] = {}
    own_number: Dict[int, int] = {}
    existing_block: Dict[int, Tuple[str, str]] = {}
    for item in plan.items:
        if not item.label or item.error:
            continue
        parsed = split_suffixed_stem(item.stem)
        if parsed is None:
            base = item.stem
        else:
            base, suffix_text, suffix_time = parsed
            existing_block[id(item)] = (suffix_text, suffix_time)
        match = COMPLIANT.match(base)
        if match is None:
            continue
        if sanitize_label(match.group("label")) != item.label:
            continue
        number = int(match.group("n"))
        numbers = reserved.setdefault(item.label, set())
        if number in numbers:
            continue
        numbers.add(number)
        own_number[id(item)] = number

    next_number: Dict[str, int] = {}
    for item in sorted(plan.items, key=_item_key):
        if not item.label or item.error:
            continue
        number = own_number.get(id(item))
        if number is None:
            numbers = reserved.get(item.label) or set()
            number = next_number.get(item.label, 1)
            while number in numbers:
                number += 1
            numbers.add(number)
            reserved[item.label] = numbers
            next_number[item.label] = number + 1
        block = existing_block.get(id(item))
        if force_suffix:
            block = (clean_suffix, stamp) if clean_suffix else None
        elif block is None and clean_suffix:
            block = (clean_suffix, stamp)
        item.suffix = block[0] if block is not None else ""
        item.suffix_time = block[1] if block is not None else ""
        target = compose_stem(
            item.label, number, item.suffix, item.suffix_time
        )
        if (
            block is None
            and not clean_suffix
            and not force_suffix
            and id(item) in own_number
        ):
            target = item.stem
        item.target_stem = target
        if item.target_stem == item.stem:
            item.action = ACTION_ALREADY
        else:
            item.action = ACTION_RENAME

    kept = set(plan.unchanged_names())
    collisions: List[str] = []
    for item in plan.items:
        if not item.is_renamed():
            continue
        for name in (item.target_image_name(), item.target_json_name()):
            if name in kept and name not in collisions:
                collisions.append(name)
    if collisions:
        plan.blockers.append(
            "%d 个改名目标与保持原名的文件同名：%s"
            % (len(collisions), "、".join(collisions))
        )
    return plan


def _item_key(item: RenameItem) -> List[object]:
    """Sort key of one plan item: its source stem in natural order."""

    return natural_key(item.stem)


def _top_level_files(directory: str) -> Optional[List[str]]:
    """Return the top level file names of directory, None when unreadable.

    A name counts as a file unless it is a directory, which is the same
    predicate plan_directory uses while it scans. os.scandir answers
    the directory bit from the enumeration itself, so this does not pay
    one stat call per entry; the display asks for the counters on every
    suffix edit of a large folder.
    """

    try:
        with os.scandir(directory) as entries:
            return [
                entry.name
                for entry in entries
                if not entry.is_dir(follow_symlinks=True)
            ]
    except OSError:
        return None


def check_entry_names(plan: RenamePlan) -> List[str]:
    """Return the target name problems of plan, empty when it is clean.

    Beyond the shape of every target name, the plan has to carry every
    top level file of the source folder exactly once: a file the plan
    never mirrors is as wrong as a file it mirrors twice. The ignored
    json files are the one exception - they are deliberately left out
    of the plan - so they are neither demanded nor allowed to show up.
    When the folder cannot be listed again the completeness half is
    skipped, the name shape half still runs.
    """

    counts: Dict[str, int] = {}
    problems: List[str] = []
    for source, name in plan.entries():
        counts[source] = counts.get(source, 0) + 1
        if not entry_name_ok(name):
            problems.append("条目名非法：%s -> %s" % (source, name))
    for source, count in counts.items():
        if count > 1:
            problems.append("源文件在计划里出现 %d 次：%s" % (count, source))
    for name in sorted(
        set(plan.ignored).intersection(counts), key=natural_key
    ):
        problems.append("忽略集合与计划重叠：%s" % name)
    listed = _top_level_files(plan.directory)
    if listed is None:
        return problems
    ignored = set(plan.ignored)
    missing = [
        name for name in listed
        if not counts.get(name) and name not in ignored
    ]
    for name in missing:
        problems.append("源文件没有被计划镜像：%s" % name)
    for name in sorted(set(counts).difference(listed), key=natural_key):
        problems.append("计划里的文件不在源目录：%s" % name)
    return problems


def json_with_image_path(json_path: str, target_image: str) -> bytes:
    """Return the bytes of json_path with imagePath retargeted.

    Only imagePath changes: the value is the base name of the target
    image, keeping the directory prefix of the original value when it
    had one. Nothing is written to disk here.
    """

    try:
        with open(json_path, "rb") as handle:
            data = json.loads(handle.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError) as error:
        raise RenameError("json 读取失败：%s（%s）" % (json_path, error))
    except ValueError as error:
        raise RenameError("json 解析失败：%s（%s）" % (json_path, error))
    if not isinstance(data, dict):
        raise RenameError("json 顶层不是对象：%s" % json_path)
    new_name = posixpath.basename(target_image.replace(_WINDOWS_SEP, "/"))
    old = data.get("imagePath")
    if isinstance(old, str) and ("/" in old or _WINDOWS_SEP in old):
        prefix = posixpath.dirname(old.replace(_WINDOWS_SEP, "/"))
        data["imagePath"] = prefix + "/" + new_name
    else:
        data["imagePath"] = new_name
    text = json.dumps(data, ensure_ascii=False, indent=2)
    return text.encode("utf-8")


def _rename_file(source: str, target: str) -> None:
    """Move one file, refusing to overwrite an existing target."""

    if osp.exists(target):
        raise RenameError("目标文件已存在，拒绝覆盖：%s" % target)
    os.rename(source, target)


def _read_bytes(path: str) -> bytes:
    """Return the whole payload of one file."""

    with open(path, "rb") as handle:
        return handle.read()


def _write_bytes(path: str, payload: bytes) -> None:
    """Replace the whole payload of one file."""

    with open(path, "wb") as handle:
        handle.write(payload)


def _clear_read_only(path: str) -> bool:
    """Clear the write protection of one file, if it has any.

    Windows expresses the protection with the read-only attribute and
    POSIX with the owner write bit; both refuse the write a json
    rewrite needs, while a rename succeeds anyway. Clears the bit only,
    every other attribute stays. Returns True when a bit was cleared,
    False when the file was writable already.
    """

    if os.access(path, os.W_OK):
        return False
    try:
        if os.name == "nt":
            os.chmod(path, stat.S_IWRITE)
        else:
            os.chmod(path, os.stat(path).st_mode | stat.S_IWUSR)
    except OSError as error:
        raise RenameError(
            "清除只读属性失败：%s（%s）" % (path, error)
        )
    return True


def _allocate_staging(
    directory: str, name: str, used: set, counter: int
) -> Tuple[str, int]:
    """Return a free staging path for one file plus the next counter.

    The staging name keeps the extension of the source file, so a
    reader that opens the folder during the rename still sees a known
    file type, and it never collides with an existing file or with a
    staging name handed out earlier in the same run.
    """

    ext = osp.splitext(name)[1]
    while True:
        candidate = osp.join(
            directory, "%s%d%s" % (STAGING_PREFIX, counter, ext)
        )
        counter += 1
        if candidate in used:
            continue
        if osp.exists(candidate):
            continue
        used.add(candidate)
        return candidate, counter


def _rollback(
    moves: List[Tuple[str, str]], restore: List[Tuple[str, bytes]]
) -> str:
    """Undo the moves and json rewrites of a failed apply_renames.

    Every step is attempted even when an earlier one fails. Returns the
    empty string when the folder is back to its original listing, or a
    Chinese note that names the first problem otherwise.
    """

    problems: List[str] = []
    for source, target in reversed(moves):
        try:
            if osp.exists(target) and not osp.exists(source):
                os.rename(target, source)
        except OSError as error:
            problems.append("%s -> %s：%s" % (target, source, error))
    for path, payload in reversed(restore):
        try:
            _write_bytes(path, payload)
        except OSError as error:
            problems.append("%s：%s" % (path, error))
    if problems:
        return "；回滚不完整：%s" % "；".join(problems)
    return "；已回滚"


def write_backup(
    plan: RenamePlan,
    zip_path: str,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, object]:
    """Write every top level file of the source folder into zip_path.

    The archive is a faithful copy taken before apply_renames: every
    file keeps its current name and its current bytes, including the
    ignored json files that are not part of the plan. The archive is
    built as <zip_path>.part and moved over the final name with
    os.replace once it is closed, so a failure never leaves a half
    written archive under the final name. The .part file is kept on
    purpose when something goes wrong and its path is part of the
    raised RenameError message. Images are stored, everything else is
    deflated.

    progress(done, total, name) is called once per entry, without
    throttling, and once more as progress(total, total, "Done") when
    the archive is closed.
    """

    if plan.blocked():
        raise RenameError(
            "计划存在阻塞项，拒绝备份：%s" % "；".join(plan.blockers)
        )
    problems = check_entry_names(plan)
    if problems:
        raise RenameError("；".join(problems))
    if osp.exists(zip_path):
        raise RenameError("备份文件已存在，拒绝覆盖：%s" % zip_path)
    directory = plan.directory
    try:
        root = osp.realpath(directory)
        inside = osp.commonpath(
            [root, osp.realpath(zip_path)]
        ) == root
    except ValueError:
        inside = False
    if inside:
        raise RenameError(
            "备份 zip 不能放在源目录内：%s" % osp.realpath(zip_path)
        )
    part = zip_path + PART_SUFFIX
    if osp.exists(part):
        raise RenameError(
            "临时文件已存在，拒绝覆盖：%s（请自行确认后处理）" % part
        )
    parent = osp.dirname(zip_path)
    if parent and not osp.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    files = _top_level_files(directory)
    if files is None:
        raise RenameError("无法读取目录：%s" % directory)
    files.sort(key=natural_key)
    total = len(files)
    done = 0
    try:
        with zipfile.ZipFile(
            part, "w", compression=METHOD_OTHER, allowZip64=True
        ) as archive:
            for name in files:
                full = osp.join(directory, name)
                lower = osp.splitext(name)[1].lower()
                method = (
                    METHOD_IMAGE if lower in IMAGE_EXTS
                    else METHOD_OTHER
                )
                archive.write(full, name, compress_type=method)
                done += 1
                if progress is not None:
                    progress(done, total, name)
            if progress is not None:
                progress(total, total, "Done")
        os.replace(part, zip_path)
    except Exception as error:  # noqa: BLE001
        raise RenameError(
            "%s：%s（半成品已保留：%s）"
            % (type(error).__name__, error, part)
        )
    return {
        "backup_path": zip_path,
        "files": total,
        "entries": list(files),
        "ignored": len(plan.ignored),
        "mirrored": len(plan.mirrored),
        "source_untouched": True,
    }


def result_plan(
    plan: RenamePlan, result: Dict[str, object]
) -> RenamePlan:
    """Return the plan of the folder as a finished run left it.

    The dominant labels of plan are reused: apply_renames only moves
    files and rewrites imagePath, it never touches the shapes, so no
    json has to be read again. A renamed item takes the target names
    the run wrote, an item that was kept stays as it is. The ignored
    json that the run deleted leaves the plan; a skipped candidate
    stays ignored but is not cleanable any more, so a later run never
    deletes a file the finished one had to skip. check_entry_names is
    the freshness guard: it lists the folder once, so a file that
    appeared during the run still blocks.
    """

    deleted = set(result.get("deleted_names") or [])
    fresh = RenamePlan(directory=plan.directory)
    for item in plan.items:
        if item.is_renamed() and item.target_stem:
            stem = item.target_stem
            image_name = item.target_image_name()
            json_name = item.target_json_name()
        else:
            stem = item.stem
            image_name = item.image_name
            json_name = item.json_name
        fresh.items.append(
            RenameItem(
                stem=stem,
                image_name=image_name,
                json_name=json_name,
                label=item.label,
            )
        )
    fresh.mirrored = list(plan.mirrored)
    fresh.ignored = [
        name for name in plan.ignored if name not in deleted
    ]
    return fresh


def apply_renames(
    plan: RenamePlan,
    progress: Optional[Callable[[int, int, str, str], None]] = None,
    stage_progress: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, object]:
    """Rename the planned files inside the source folder itself.

    Only the items whose action is ACTION_RENAME are touched: their
    image and their json are renamed to the computed target names and
    the imagePath of the json is rewritten to the new image name. An
    item that is compliant already, a mirrored file and an ignored json
    keep their name and their bytes.

    Every source file first goes to a private staging name, then the
    images go to their target names, then the jsons are rewritten and
    moved to theirs. The staging step keeps a target free even when it
    equals the source name of another item (a swap or a cycle). A json
    that is write protected - the Windows read-only attribute, a POSIX
    file without the owner write bit - is made writable right before
    its rewrite: the rename of such a file works anyway, the write does
    not and raises PermissionError. The protection is not restored, the
    target names of the cleared files are returned as
    read_only_cleared. A failure triggers a best effort rollback and
    raises RenameError, whose message names the cleared files; the
    backup written by write_backup is the final safety net.

    progress(done, total, source_name, target_name) is called once per
    renamed file, then once more as progress(total, total, "Done", "").
    stage_progress(done, total) is called at the start of the staging
    pass, then after every _STAGE_PROGRESS_EVERY staged files and once
    when the pass is complete; total is 2 * len(items). It exists so a
    caller can keep its event loop alive: the whole folder is staged
    before anything reaches a target name, and a large staging pass
    would otherwise freeze the window right after the backup finished.
    Pumping once per file would spend more time on the UI than on the
    moves.
    """

    if plan.blocked():
        raise RenameError(
            "计划存在阻塞项，拒绝重命名：%s" % "；".join(plan.blockers)
        )
    problems = check_entry_names(plan)
    if problems:
        raise RenameError("；".join(problems))
    directory = plan.directory
    items = plan.valid_items()
    moves: List[Tuple[str, str]] = []
    restore: List[Tuple[str, bytes]] = []
    cleared: List[Tuple[str, str]] = []

    def _move(source: str, target: str) -> None:
        _rename_file(source, target)
        moves.append((source, target))

    try:
        staged_images: Dict[str, str] = {}
        staged_jsons: Dict[str, str] = {}
        used: set = set()
        counter = 0
        total_stage = 2 * len(items)
        staged = 0
        if stage_progress is not None and total_stage:
            stage_progress(0, total_stage)
        for item in items:
            for source_name, table in (
                (item.image_name, staged_images),
                (item.json_name, staged_jsons),
            ):
                source = osp.join(directory, source_name)
                staging, counter = _allocate_staging(
                    directory, source_name, used, counter
                )
                _move(source, staging)
                table[source_name] = staging
                staged += 1
                if stage_progress is not None and (
                    staged % _STAGE_PROGRESS_EVERY == 0
                    or staged == total_stage
                ):
                    stage_progress(staged, total_stage)
        total = 2 * len(items)
        done = 0
        for item in items:
            image_staging = staged_images[item.image_name]
            image_target = osp.join(directory, item.target_image_name())
            _move(image_staging, image_target)
            done += 1
            if progress is not None:
                progress(
                    done, total, item.image_name,
                    item.target_image_name(),
                )
            json_staging = staged_jsons[item.json_name]
            payload = _read_bytes(json_staging)
            restore.append(
                (osp.join(directory, item.json_name), payload)
            )
            if _clear_read_only(json_staging):
                cleared.append(
                    (item.json_name, item.target_json_name())
                )
            _write_bytes(
                json_staging,
                json_with_image_path(
                    json_staging, item.target_image_name()
                ),
            )
            json_target = osp.join(directory, item.target_json_name())
            _move(json_staging, json_target)
            done += 1
            if progress is not None:
                progress(
                    done, total, item.json_name,
                    item.target_json_name(),
                )
        if progress is not None and items:
            progress(total, total, "Done", "")
    except Exception as error:  # noqa: BLE001
        rollback = _rollback(moves, restore)
        note = ""
        if cleared:
            note = "；已清除只读属性：%d 个文件（%s）" % (
                len(cleared),
                "、".join(name for name, _target in cleared),
            )
        raise RenameError(
            "%s：%s%s%s"
            % (type(error).__name__, error, rollback, note)
        )
    renamed = 2 * len(items)
    entries: List[Tuple[str, str]] = []
    for item in items:
        entries.append((item.image_name, item.target_image_name()))
        entries.append((item.json_name, item.target_json_name()))
    return {
        "directory": directory,
        "renamed": renamed,
        "renamed_items": len(items),
        "kept": 2 * len(plan.unchanged_items()),
        "mirrored": len(plan.mirrored),
        "ignored": len(plan.ignored),
        "moves": entries,
        "read_only_cleared": [
            target for _source, target in cleared
        ],
    }


def delete_orphan_jsons(
    plan: RenamePlan,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, object]:
    """Permanently delete the cleanable orphan json files of plan.

    The caller is expected to have written the backup of plan first:
    that archive keeps every ignored json under its current name, so
    the files removed here stay recoverable. Only the names in
    plan.cleanable are considered. Every name is checked again
    against a fresh listing of the folder: a missing file, a
    directory, a symlink, a name that is not a plain top level file
    name, or a json that gained a same stem sibling in the meantime
    is skipped with a Chinese reason instead of raising. One OSError
    while removing a file - a locked file for instance - is skipped
    too, so it never stops the other files.

    progress(done, total, name) is called once per candidate, then
    progress(total, total, "Done") when the loop finished.
    """

    if plan.blocked():
        raise RenameError(
            "计划存在阻塞项，拒绝删除：%s" % "；".join(plan.blockers)
        )
    directory = plan.directory
    if not directory or not osp.isdir(directory):
        raise RenameError("无法读取目录：%s" % directory)
    candidates = list(plan.cleanable)
    deleted: List[str] = []
    skipped: List[Tuple[str, str]] = []
    if not candidates:
        return {"deleted": 0, "deleted_names": [], "skipped": []}
    names = _read_dir(directory)
    listing = set(names)
    groups: Dict[str, List[str]] = {}
    for name in names:
        stem = osp.splitext(name)[0].lower()
        groups.setdefault(stem, []).append(name)
    total = len(candidates)
    for done, name in enumerate(candidates, start=1):
        reason = ""
        if not entry_name_ok(name):
            reason = "非法文件名"
        elif name not in listing:
            reason = "文件已不存在"
        else:
            full = osp.join(directory, name)
            if _is_dir(full):
                reason = "不是普通文件"
            elif osp.islink(full):
                reason = "符号链接"
            elif not osp.isfile(full):
                reason = "不是普通文件"
            else:
                stem = osp.splitext(name)[0].lower()
                protected = any(
                    other != name
                    and osp.splitext(other)[1].lower() != ".json"
                    for other in groups.get(stem, [])
                )
                if protected:
                    reason = "已有同 stem 的其他文件"
        if reason:
            skipped.append((name, reason))
        else:
            try:
                os.remove(osp.join(directory, name))
            except OSError as error:
                skipped.append((name, "删除失败：%s" % error))
            else:
                deleted.append(name)
        if progress is not None:
            progress(done, total, name)
    if progress is not None:
        progress(total, total, "Done")
    return {
        "deleted": len(deleted),
        "deleted_names": deleted,
        "skipped": skipped,
    }
