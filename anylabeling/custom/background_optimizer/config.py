"""Constants, defaults and small file helpers of the project tool."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import os.path as osp
import shutil
import tempfile

APP_NAME = "background_optimizer"
PROJECT_SCHEMA_VERSION = 1
BACKGROUND_SCHEMA_VERSION = 1
REVIEW_SCHEMA_VERSION = 1
EXPORT_SCHEMA_VERSION = 1
MODEL_SCHEMA_VERSION = 1

PROJECT_FILENAME = "project.json"
CLASSES_FILENAME = "class.txt"
BACKGROUNDS_FILENAME = "backgrounds.json"
DATASET_DIRNAME = "dataset"
MODELS_DIRNAME = "models"
ROUNDS_DIRNAME = "rounds"
REPORTS_DIRNAME = "reports"
LOGS_DIRNAME = "logs"

TASK_HBB = "hbb"
TASK_SEG = "seg"
TASKS = (TASK_HBB, TASK_SEG)
TASK_LABELS = {TASK_HBB: "YOLO HBB", TASK_SEG: "YOLO SEG"}
MODEL_TASKS = {TASK_HBB: "detect", TASK_SEG: "segment"}

BACKGROUND_POOL = "pool"
BACKGROUND_SELECTED = "selected"
BACKGROUND_PROMOTED = "promoted"
BACKGROUND_EXCLUDED = "excluded"
BACKGROUND_STATUSES = (
    BACKGROUND_POOL,
    BACKGROUND_SELECTED,
    BACKGROUND_PROMOTED,
    BACKGROUND_EXCLUDED,
)

STATUS_IMPORTING = "importing"
STATUS_ROUND0_EXPORTED = "round0_exported"
STATUS_AWAITING_MODEL = "awaiting_model"
STATUS_READY = "ready"
STATUS_REVIEWING = "reviewing"
STATUS_SELECTING = "selecting"
STATUS_EXPORTED = "exported"
STATUS_NO_BACKGROUNDS = "no_backgrounds"
STATUS_ERROR = "error"
STATUSES = (
    STATUS_IMPORTING,
    STATUS_ROUND0_EXPORTED,
    STATUS_AWAITING_MODEL,
    STATUS_READY,
    STATUS_REVIEWING,
    STATUS_SELECTING,
    STATUS_EXPORTED,
    STATUS_NO_BACKGROUNDS,
    STATUS_ERROR,
)

PRED_MARKER = "background_optimizer:pred:"
MISSED_DESCRIPTION = "background_optimizer:missed"
STAGING_PREFIX = "staging"
EXPORT_DIRNAME = "export"
REVIEW_FILENAME = "review.json"
REPORT_FILENAME = "report.json"
EXPORT_FILENAME = "export.json"
README_FILENAME = "README.txt"

IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
)

TRASH_DIRNAME = "dsh-trash"
DEFAULT_IOU = 0.45
INFERENCE_CONF = 0.25
DEFAULT_WORKERS = min(4, max(1, (os.cpu_count() or 2) // 2))
MAX_WORKERS = 8
DINO_VARIANT = "dinov2-small"
DINO_DEVICE = "cpu"
DINO_INPUT_SIZE = 224
DINO_BATCH_SIZE = 8
DEDUP_THRESHOLD = 0.95
DEDUP_KNN = 5
CROP_PAD_RATIO = 0.10
SELECTION_RATIO = 0.20
SELECTION_COUNT = 50
SELECTION_SEED = 42
SELECTION_RATIO_MODE = "ratio"
SELECTION_COUNT_MODE = "count"
SELECTION_MODES = (SELECTION_RATIO_MODE, SELECTION_COUNT_MODE)


class BackgroundOptimizerError(RuntimeError):
    """Base error of the background optimizer project."""


class ProjectError(BackgroundOptimizerError):
    """Raised when a project operation cannot be completed."""


class ExportCancelled(BackgroundOptimizerError):
    """Raised when the user cancels a long operation."""


class CancelToken:
    """Cooperative cancellation flag shared with worker threads."""

    def __init__(self) -> None:
        self._event = __import__("threading").Event()

    def is_set(self) -> bool:
        return self._event.is_set()

    def set(self) -> None:
        self._event.set()

    def check(self) -> None:
        if self._event.is_set():
            raise ExportCancelled("已取消")


def natural_key(value: str):
    """Return a natural sort key for a relative path."""

    text = str(value or "").replace("\\", "/")
    parts = []
    digits = ""
    letters = ""
    for char in text:
        if char.isdigit():
            if letters:
                parts.append((1, letters.lower()))
                letters = ""
            digits += char
        else:
            if digits:
                parts.append((0, int(digits)))
                digits = ""
            letters += char
    if digits:
        parts.append((0, int(digits)))
    if letters:
        parts.append((1, letters.lower()))
    return tuple(parts)


def move_to_trash(path: str) -> str:
    """Move a file or directory below <temp>/dsh-trash and return it."""

    source = str(path or "")
    if not source or not osp.exists(source):
        return ""
    base = osp.join(tempfile.gettempdir(), TRASH_DIRNAME)
    os.makedirs(base, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    name = osp.basename(source.rstrip("\\/")) or "item"
    target = osp.join(base, stamp + "-" + name)
    suffix = 1
    while osp.exists(target):
        target = osp.join(base, "%s-%d-%s" % (stamp, suffix, name))
        suffix += 1
    shutil.move(source, target)
    return target


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str):
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json(path: str, data) -> None:
    """Write JSON atomically, creating the parent directory."""

    parent = osp.dirname(osp.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


def load_classes_file(path: str):
    """Load class.txt with the same rules as the model validation tool."""

    if not path or not osp.isfile(path):
        raise ProjectError("类别文件不存在：%s" % path)
    with open(path, "r", encoding="utf-8-sig") as handle:
        raw = handle.read().splitlines()
    names = [line.strip() for line in raw]
    names = [name for name in names if name]
    if not names:
        raise ProjectError("类别文件为空：%s" % path)
    seen = {}
    duplicates = []
    for index, name in enumerate(names):
        if name in seen:
            duplicates.append("%s (#%d 与 #%d)" % (name, seen[name], index))
        else:
            seen[name] = index
    if duplicates:
        raise ProjectError(
            "类别文件存在重复类别：%s" % "，".join(duplicates)
        )
    return names


def normalize_relpath(path: str) -> str:
    return str(path or "").replace("\\", "/").strip("/")


def is_relative_to(path: str, root: str) -> bool:
    try:
        return osp.commonpath(
            [osp.abspath(path), osp.abspath(root)]
        ) == osp.abspath(root)
    except ValueError:
        return False


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path
