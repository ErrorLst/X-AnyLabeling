"""SQLite cache of DINOv2 feature vectors.

The cache key is derived from the preprocessing version, the model
identity, the image sha1 and the crop specification: the label is not
part of the key, so relabeling an object reuses its features while a
model, bbox, padding or input size change invalidates them.

Clearing the cache is a permanent deletion of this disposable database
(the user explicitly asked for a direct deletion for the cache action;
no trash copy is kept).
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from . import config, types

__all__ = ["FeatureStore", "feature_key"]

#: Maximum amount of keys of one SQL SELECT (SQLite variable limit).
_SELECT_CHUNK = 500

_CREATE_META = (
    "CREATE TABLE IF NOT EXISTS meta ("
    "key TEXT PRIMARY KEY, "
    "value TEXT NOT NULL)"
)
_CREATE_FEATURES = (
    "CREATE TABLE IF NOT EXISTS features ("
    "key TEXT PRIMARY KEY, "
    "image_sha1 TEXT NOT NULL, "
    "dim INTEGER NOT NULL, "
    "vector BLOB NOT NULL)"
)
_SCHEMA_KEY = "schema_version"


def feature_key(
    model_id,
    image_sha1,
    scope,
    kind,
    shape_type,
    bbox,
    pad_ratio,
    min_object_px,
    input_size,
) -> str:
    """Return the stable cache key of one feature vector.

    Args:
        model_id: config.model_id() of the model/preprocessing pair.
        image_sha1: sha1 hex digest of the image file bytes.
        scope: types.SCOPE_OBJECT or types.SCOPE_BACKGROUND.
        kind: types.KIND_TARGET or types.KIND_BACKGROUND.
        shape_type: LabelMe shape type of the sample.
        bbox: Pixel box (x0, y0, x1, y1) of the sample.
        pad_ratio: Crop padding ratio.
        min_object_px: Smallest crop side; it changes the crop of tiny
            objects, therefore it is part of the crop specification.
        input_size: Model input size in pixels.

    Returns:
        The sha256 hex digest used as the cache key.
    """

    box = []
    for value in tuple(bbox)[:4]:
        try:
            box.append("{:.2f}".format(float(value)))
        except (TypeError, ValueError):
            box.append("0.00")
    try:
        ratio = "{:.4f}".format(float(pad_ratio))
    except (TypeError, ValueError):
        ratio = "0.0000"
    try:
        min_side = "{:.2f}".format(float(min_object_px))
    except (TypeError, ValueError):
        min_side = "0.00"
    payload = "|".join(
        [
            str(int(config.PREPROCESS_VERSION)),
            str(model_id),
            str(image_sha1),
            str(scope),
            str(kind),
            str(shape_type or ""),
            ",".join(box),
            ratio,
            min_side,
            str(int(input_size)),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class FeatureStore:
    """Read and write feature vectors through one SQLite database."""

    def __init__(self, db_path) -> None:
        """Open (or create) the feature cache database.

        Args:
            db_path: Absolute path of the sqlite database; the parent
                directory is created when it is missing.

        Raises:
            types.ClusterError: when the database cannot be opened or
                carries another cache schema version.
        """

        self.db_path = os.path.abspath(str(db_path))
        self._conn: Optional[sqlite3.Connection] = None
        directory = os.path.dirname(self.db_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        try:
            self._conn = sqlite3.connect(
                self.db_path, check_same_thread=False
            )
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute(_CREATE_META)
            self._conn.execute(_CREATE_FEATURES)
            self._conn.commit()
            self._check_schema()
        except types.ClusterError:
            self.close()
            raise
        except sqlite3.Error as error:
            self.close()
            raise types.ClusterError(
                "无法打开特征缓存数据库：{}（{}）；"
                "请在界面上清理缓存后重试".format(self.db_path, error)
            ) from error

    # ---------------------------------------------------------- helpers
    @property
    def closed(self) -> bool:
        """Return True when the connection was closed."""

        return self._conn is None

    def _connection(self) -> sqlite3.Connection:
        """Return the open connection or raise ClusterError."""

        if self._conn is None:
            raise types.ClusterError("特征缓存已关闭，无法继续读写")
        return self._conn

    def _check_schema(self) -> None:
        """Create or validate the schema version of the database."""

        connection = self._connection()
        row = connection.execute(
            "SELECT value FROM meta WHERE key = ?", (_SCHEMA_KEY,)
        ).fetchone()
        current = str(int(config.CACHE_SCHEMA_VERSION))
        if row is None:
            connection.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                (_SCHEMA_KEY, current),
            )
            connection.commit()
            return
        if str(row[0]) != current:
            raise types.ClusterError(
                "特征缓存版本不符（库内 {}，当前 {}）："
                "请清理缓存后重试，或换一个缓存目录。库文件：{}".format(
                    row[0], current, self.db_path
                )
            )

    # ------------------------------------------------------------- data
    def get_many(self, keys: Iterable[str]) -> Dict[str, np.ndarray]:
        """Return the cached vectors of the given keys.

        Args:
            keys: Cache keys; duplicates and unknown keys are ignored.

        Returns:
            A mapping key -> float32 vector for the keys that are
            cached.
        """

        unique = list(dict.fromkeys(str(key) for key in keys))
        result: Dict[str, np.ndarray] = {}
        if not unique:
            return result
        connection = self._connection()
        for start in range(0, len(unique), _SELECT_CHUNK):
            chunk = unique[start:start + _SELECT_CHUNK]
            placeholders = ",".join("?" for _ in chunk)
            sql = (
                "SELECT key, dim, vector FROM features "
                "WHERE key IN ({})".format(placeholders)
            )
            try:
                rows = connection.execute(sql, chunk).fetchall()
            except sqlite3.Error as error:
                raise types.ClusterError(
                    "读取特征缓存失败：{}".format(error)
                ) from error
            for key, dim, blob in rows:
                try:
                    array = np.frombuffer(blob, dtype=np.float32).copy()
                except (TypeError, ValueError):
                    continue
                if int(dim) > 0 and array.size != int(dim):
                    continue
                result[str(key)] = array
        return result

    def put_many(
        self, items: Mapping[str, Tuple[np.ndarray, str]]
    ) -> None:
        """Insert or replace feature vectors in one transaction.

        Args:
            items: Mapping key -> (float32 vector, image sha1).

        Raises:
            types.ClusterError: when an item is malformed or the write
                fails.
        """

        if not items:
            return
        connection = self._connection()
        rows = []
        for key, value in items.items():
            try:
                vector, image_sha1 = value
            except (TypeError, ValueError):
                raise types.ClusterError(
                    "特征缓存写入项格式错误：{}".format(key)
                ) from None
            array = np.ascontiguousarray(
                np.asarray(vector, dtype=np.float32).reshape(-1)
            )
            rows.append(
                (
                    str(key),
                    str(image_sha1),
                    int(array.size),
                    sqlite3.Binary(array.tobytes()),
                )
            )
        sql = (
            "INSERT OR REPLACE INTO features "
            "(key, image_sha1, dim, vector) VALUES (?, ?, ?, ?)"
        )
        try:
            with connection:
                connection.executemany(sql, rows)
        except sqlite3.Error as error:
            raise types.ClusterError(
                "写入特征缓存失败：{}".format(error)
            ) from error

    def stats(self) -> Dict[str, object]:
        """Return the entry count, the disk size and the database path."""

        connection = self._connection()
        try:
            row = connection.execute(
                "SELECT COUNT(*) FROM features"
            ).fetchone()
        except sqlite3.Error as error:
            raise types.ClusterError(
                "读取特征缓存统计失败：{}".format(error)
            ) from error
        entries = int(row[0]) if row else 0
        size_bytes = 0
        for suffix in ("", "-wal", "-shm"):
            try:
                size_bytes += os.path.getsize(self.db_path + suffix)
            except OSError:
                continue
        return {
            "entries": entries,
            "size_bytes": int(size_bytes),
            "path": self.db_path,
        }

    def clear(self) -> List[str]:
        """Close the store and permanently delete its database files.

        The feature cache is a disposable artifact and the user asked
        for this particular action to delete directly, so no trash copy
        is kept.  The main database plus the sqlite write-ahead log and
        shared-memory files are removed.

        Returns:
            The list of files that were deleted.

        Raises:
            types.ClusterError: when one of the files cannot be removed.
        """

        self.close()
        removed: List[str] = []
        for suffix in ("", "-wal", "-shm"):
            path = self.db_path + suffix
            if not os.path.exists(path):
                continue
            try:
                os.remove(path)
            except OSError as error:
                raise types.ClusterError(
                    "删除特征缓存失败：{}".format(error)
                ) from error
            removed.append(path)
        return removed

    # ------------------------------------------------------- lifecycle
    def close(self) -> None:
        """Close the connection; calling it twice is harmless."""

        connection = self._conn
        self._conn = None
        if connection is None:
            return
        try:
            connection.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> "FeatureStore":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __repr__(self) -> str:
        return "FeatureStore({!r})".format(self.db_path)



