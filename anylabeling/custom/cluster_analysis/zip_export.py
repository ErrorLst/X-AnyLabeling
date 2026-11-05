"""Export of one cluster analysis run to a two folder zip file.

The layer is pure stdlib and Qt free: the results page builds an export
plan from a completed analysis result plus the set of images the user
marked as deleted, names a collision free target file and streams the
plan into a .part file that is renamed only after the whole write
succeeded.  The archive keeps the dataset relative paths below two top
level folders: valid/ holds the images the user kept and deleted/ holds
the images marked as deleted together with their LabelMe json, so the
rejected data stays reviewable instead of being dropped.  A cancelled
or failed export keeps the .part file on disk (the caller moves it to
the recycle bin) and an existing zip is never overwritten.
"""

from __future__ import annotations

import datetime
import os
import zipfile
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Set, Tuple

from . import types

__all__ = [
    "DELETED_DIRNAME",
    "ExportCancelled",
    "ExportEntry",
    "ExportPlan",
    "ExportSummary",
    "PART_SUFFIX",
    "VALID_DIRNAME",
    "build_export_plan",
    "default_zip_name",
    "export_zip",
    "is_inside",
    "unique_zip_path",
]

#: Suffix of the temporary archive written before the final rename.
PART_SUFFIX = ".part"

#: Top level folders of the archive.
VALID_DIRNAME = "valid"
DELETED_DIRNAME = "deleted"

#: Progress callback of export_zip: (done_images, total_images, message).
ProgressFn = Callable[[int, int, str], None]

#: Cancellation callback of export_zip; it is checked before every image.
CancelFn = Callable[[], bool]

_LABEL_SUFFIX = ".json"


@dataclass(frozen=True)
class ExportEntry:
    """One image/label pair scheduled for the zip archive."""

    image_path: str
    image_relpath: str
    label_path: str = ""
    label_relpath: str = ""


@dataclass(frozen=True)
class ExportPlan:
    """Files of one export, split into the valid and the deleted part.

    Both tuples keep the scan order; entries and total merge them for
    callers that only need the amount of pictures.
    """

    valid: Tuple[ExportEntry, ...] = ()
    deleted: Tuple[ExportEntry, ...] = ()
    missing_images: int = 0
    missing_labels: int = 0

    @property
    def entries(self) -> Tuple[ExportEntry, ...]:
        """Return the valid entries followed by the deleted ones."""

        return tuple(self.valid) + tuple(self.deleted)

    @property
    def total(self) -> int:
        """Return the amount of pictures the archive will contain."""

        return len(self.valid) + len(self.deleted)


@dataclass(frozen=True)
class ExportSummary:
    """Counters of one finished zip export."""

    zip_path: str
    valid_images: int = 0
    valid_labels: int = 0
    deleted_images: int = 0
    deleted_labels: int = 0
    bytes: int = 0
    missing_images: int = 0
    missing_labels: int = 0

    @property
    def images(self) -> int:
        """Return the amount of pictures of both folders."""

        return int(self.valid_images) + int(self.deleted_images)

    @property
    def labels(self) -> int:
        """Return the amount of json files of both folders."""

        return int(self.valid_labels) + int(self.deleted_labels)


class ExportCancelled(RuntimeError):
    """Raised when the user cancelled the zip export."""


def is_inside(child: str, parent: str) -> bool:
    """Return True when child is parent or lies below parent.

    The comparison normalizes case and relative components first, so
    the helper answers the same question as the report exporter's
    internal check: a path may be exported only when it is not inside
    the analyzed dataset directory.  A path on another drive is never
    inside.
    """

    try:
        child_key = os.path.normcase(os.path.abspath(str(child)))
        parent_key = os.path.normcase(os.path.abspath(str(parent)))
        common = os.path.commonpath([child_key, parent_key])
    except ValueError:
        return False
    return common == parent_key


def _marked_relpaths(marked: Iterable[str]) -> Set[str]:
    """Return the marked image relpaths as a set of strings."""

    if not marked:
        return set()
    return {str(item) for item in marked}


def _entry(
    image_path: str,
    relpath: str,
    label_path: str,
) -> Optional[ExportEntry]:
    """Build one entry, or None when the image file is gone."""

    if not image_path or not os.path.isfile(image_path):
        return None
    if not label_path or not os.path.isfile(label_path):
        label_path = ""
    label_relpath = ""
    if label_path:
        label_relpath = os.path.splitext(relpath)[0] + _LABEL_SUFFIX
    return ExportEntry(
        image_path=image_path,
        image_relpath=relpath,
        label_path=label_path,
        label_relpath=label_relpath,
    )


def _entries_from_records(
    records: Iterable[types.ImageRecord],
    marked: Set[str],
) -> Tuple[List[ExportEntry], List[ExportEntry], int, int]:
    """Build the valid/deleted entries and counters from the records."""

    valid: List[ExportEntry] = []
    deleted: List[ExportEntry] = []
    missing_images = 0
    missing_labels = 0
    for record in records:
        relpath = str(getattr(record, "image_relpath", "") or "")
        if not relpath:
            missing_images += 1
            continue
        image_path = str(getattr(record, "image_path", "") or "")
        label_path = str(getattr(record, "label_path", "") or "")
        entry = _entry(image_path, relpath, label_path)
        if entry is None:
            missing_images += 1
            continue
        if bool(label_path) and not entry.label_path:
            missing_labels += 1
        if relpath in marked:
            deleted.append(entry)
        else:
            valid.append(entry)
    return valid, deleted, missing_images, missing_labels


def _entries_from_samples(
    dataset: Optional[types.DatasetIndex],
    embeddings: Optional[types.EmbeddingSet],
    marked: Set[str],
) -> Tuple[List[ExportEntry], List[ExportEntry], int, int]:
    """Build the entries from samples when records are missing."""

    samples: List[types.SampleSpec] = []
    if dataset is not None:
        samples.extend(getattr(dataset, "samples", None) or [])
    if embeddings is not None:
        samples.extend(getattr(embeddings, "samples", None) or [])
    valid: List[ExportEntry] = []
    deleted: List[ExportEntry] = []
    seen: Set[str] = set()
    missing_images = 0
    for sample in samples:
        relpath = str(getattr(sample, "image_relpath", "") or "")
        if not relpath:
            missing_images += 1
            continue
        if relpath in seen:
            continue
        seen.add(relpath)
        image_path = str(getattr(sample, "image_path", "") or "")
        label_path = os.path.splitext(image_path)[0] + _LABEL_SUFFIX
        entry = _entry(image_path, relpath, label_path)
        if entry is None:
            missing_images += 1
            continue
        if relpath in marked:
            deleted.append(entry)
        else:
            valid.append(entry)
    return valid, deleted, missing_images, 0


def build_export_plan(
    result: types.ClusterResult,
    marked: Iterable[str],
) -> ExportPlan:
    """Build the zip export plan of one cluster analysis result.

    The scan records are the primary source: every record is visited
    in scan order and lands either in valid or in deleted when its
    relpath is in marked.  Records whose image file is gone are skipped
    and counted in missing_images; a label is exported only when its
    json file exists - a record with a missing json still exports the
    image and increments missing_labels.  A record with an empty image
    relpath is always skipped and counted as a missing image.

    When the result carries no scan records the plan falls back to the
    sample lists of the dataset index and of the embedding set, merged
    in this order and de-duplicated by image relpath, so an image with
    several targets is exported exactly once.

    Args:
        result: The completed cluster analysis result.
        marked: Image relpaths the user marked as deleted.

    Returns:
        The frozen ExportPlan in scan order.
    """

    marked_set = _marked_relpaths(marked)
    dataset = getattr(result, "dataset", None)
    embeddings = getattr(result, "embeddings", None)
    records: List[types.ImageRecord] = []
    if dataset is not None:
        records = list(getattr(dataset, "records", None) or [])
    if records:
        counters = _entries_from_records(records, marked_set)
    else:
        counters = _entries_from_samples(
            dataset, embeddings, marked_set
        )
    valid, deleted, missing_images, missing_labels = counters
    return ExportPlan(
        valid=tuple(valid),
        deleted=tuple(deleted),
        missing_images=int(missing_images),
        missing_labels=int(missing_labels),
    )


def _taken(path: str) -> bool:
    """Return True when the zip path or its part file is taken."""

    return os.path.exists(path) or os.path.exists(path + PART_SUFFIX)


def unique_zip_path(path: str) -> str:
    """Return an absolute zip path that neither exists nor is staged.

    Both the requested path and its PART_SUFFIX sibling are checked, so
    a leftover part file of a cancelled export does not get clobbered
    either.  When the path is taken the stem gets a _2, _3, ... suffix
    until both candidates are free.
    """

    target = os.path.abspath(os.path.normpath(str(path)))
    if not _taken(target):
        return target
    stem, extension = os.path.splitext(target)
    suffix = 2
    while True:
        candidate = "{}_{}{}".format(stem, suffix, extension)
        if not _taken(candidate):
            return candidate
        suffix += 1


def default_zip_name(
    dataset_dir: str,
    now: Optional[datetime.datetime] = None,
) -> str:
    """Return the default zip file name of one dataset directory.

    Args:
        dataset_dir: The analyzed dataset directory; only its basename
            is used.  An empty or root-only path falls back to
            dataset.
        now: Timestamp used in the name; defaults to the current local
            time.

    Returns:
        <basename>_export_<YYYYmmdd_HHMMSS>.zip as a bare name.
    """

    root = str(dataset_dir or "").strip()
    name = "dataset"
    if root:
        basename = os.path.basename(os.path.normpath(root))
        if basename and basename not in (".", ".."):
            name = basename
    moment = datetime.datetime.now() if now is None else now
    stamp = moment.strftime("%Y%m%d_%H%M%S")
    return "{}_export_{}.zip".format(name, stamp)


def export_zip(
    zip_path: str,
    plan: ExportPlan,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> ExportSummary:
    """Write the plan into a fresh two folder zip and return a summary.

    The archive is first written to str(zip_path) + PART_SUFFIX and
    renamed with os.replace only after every image and label was
    written, so an existing target file is never overwritten.  The
    valid entries land below valid/ and the deleted ones below
    deleted/; both keep the dataset relative paths.  The cancellation
    callback is checked before each image and the progress callback is
    called once per image, after its files were written.

    Args:
        zip_path: Target path of the zip file (must not exist yet).
        plan: Files to export, in archive order.
        progress: Optional (done, total, message) callback, called once
            per exported image.
        is_cancelled: Optional zero argument callback returning True
            when the user requested a cancellation.

    Returns:
        The ExportSummary with the archive path, the file counters and
        the summed source size in bytes.

    Raises:
        FileExistsError: When the target zip file already exists.
        ExportCancelled: When is_cancelled returned True; the part file
            is kept on disk for the caller to clean up.
    """

    target = os.path.abspath(os.path.normpath(str(zip_path)))
    if os.path.exists(target):
        raise FileExistsError("目标文件已存在：{}".format(target))
    part_path = target + PART_SUFFIX
    groups = (
        (VALID_DIRNAME, tuple(plan.valid)),
        (DELETED_DIRNAME, tuple(plan.deleted)),
    )
    total = sum(len(entries) for _name, entries in groups)
    valid_images = 0
    valid_labels = 0
    deleted_images = 0
    deleted_labels = 0
    written_bytes = 0
    done = 0
    with zipfile.ZipFile(
        part_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for dirname, entries in groups:
            deleted_group = dirname == DELETED_DIRNAME
            for entry in entries:
                if is_cancelled is not None and is_cancelled():
                    raise ExportCancelled("已取消")
                image_path = str(entry.image_path)
                arcname = "{}/{}".format(
                    dirname, str(entry.image_relpath)
                )
                written_bytes += os.path.getsize(image_path)
                archive.write(image_path, arcname=arcname)
                if deleted_group:
                    deleted_images += 1
                else:
                    valid_images += 1
                label_path = str(entry.label_path or "")
                if label_path:
                    label_arcname = "{}/{}".format(
                        dirname, str(entry.label_relpath or "")
                    )
                    if not entry.label_relpath:
                        label_arcname = "{}/{}".format(
                            dirname,
                            os.path.splitext(
                                str(entry.image_relpath)
                            )[0] + _LABEL_SUFFIX,
                        )
                    written_bytes += os.path.getsize(label_path)
                    archive.write(label_path, arcname=label_arcname)
                    if deleted_group:
                        deleted_labels += 1
                    else:
                        valid_labels += 1
                done += 1
                if progress is not None:
                    message = "打包 {}/{}：{}".format(
                        done, total, arcname
                    )
                    progress(done, total, message)
    os.replace(part_path, target)
    return ExportSummary(
        zip_path=target,
        valid_images=valid_images,
        valid_labels=valid_labels,
        deleted_images=deleted_images,
        deleted_labels=deleted_labels,
        bytes=written_bytes,
        missing_images=int(plan.missing_images),
        missing_labels=int(plan.missing_labels),
    )
