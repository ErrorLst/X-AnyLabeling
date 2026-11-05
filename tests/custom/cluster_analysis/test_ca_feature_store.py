"""Tests of the SQLite feature cache."""

import os
import sqlite3

import numpy as np
import pytest

from anylabeling.custom.cluster_analysis import feature_store, types

BASE_KEY = {
    "model_id": "dinov2-small:abcdef123456:224",
    "image_sha1": "a" * 40,
    "scope": "object",
    "kind": "target",
    "shape_type": "rectangle",
    "bbox": (1.0, 2.0, 30.0, 40.0),
    "pad_ratio": 0.1,
    "min_object_px": 8.0,
    "input_size": 224,
}


def _db_path(ca_work, name="features.sqlite3"):
    return os.path.join(ca_work, name)


def _vector(dim=16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(dim).astype(np.float32)


def _key(**changes):
    values = dict(BASE_KEY)
    values.update(changes)
    return feature_store.feature_key(**values)


def test_feature_key_is_a_stable_sha256():
    key = feature_store.feature_key(**BASE_KEY)
    assert len(key) == 64
    assert all(char in "0123456789abcdef" for char in key)
    assert feature_store.feature_key(**BASE_KEY) == key


def test_feature_key_rounds_the_bbox_to_two_decimals():
    assert _key(bbox=(1.0, 2.0, 30.0, 40.0)) == _key(
        bbox=(1.004, 2.0, 30.0, 40.0)
    )
    assert _key(bbox=(1, 2, 30, 40)) == _key(
        bbox=(1.0, 2.0, 30.0, 40.0)
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"bbox": (2.0, 2.0, 30.0, 40.0)},
        {"model_id": "dinov2-base:abcdef123456:224"},
        {"image_sha1": "b" * 40},
        {"pad_ratio": 0.2},
        {"min_object_px": 16.0},
        {"input_size": 336},
        {"scope": "background"},
        {"kind": "background"},
        {"shape_type": "polygon"},
    ],
)
def test_feature_key_depends_on_the_crop_and_model(changes):
    assert _key(**changes) != _key()


def test_feature_key_does_not_take_a_label():
    with pytest.raises(TypeError):
        feature_store.feature_key(**BASE_KEY, label="cat")


def test_put_and_get_roundtrip(ca_work):
    path = _db_path(ca_work)
    key = _key()
    vector = _vector()
    store = feature_store.FeatureStore(path)
    try:
        store.put_many({key: (vector, "a" * 40)})
        found = store.get_many([key, "missing"])
        assert set(found) == {key}
        assert found[key].dtype == np.float32
        assert np.array_equal(found[key], vector)
    finally:
        store.close()


def test_put_replaces_an_existing_vector(ca_work):
    store = feature_store.FeatureStore(_db_path(ca_work))
    try:
        key = _key()
        store.put_many({key: (_vector(seed=1), "a" * 40)})
        store.put_many({key: (_vector(seed=2), "a" * 40)})
        found = store.get_many([key])
        assert np.array_equal(found[key], _vector(seed=2))
        assert store.stats()["entries"] == 1
    finally:
        store.close()


def test_get_many_of_nothing_is_empty(ca_work):
    store = feature_store.FeatureStore(_db_path(ca_work))
    try:
        assert store.get_many([]) == {}
        assert store.get_many(["nope"]) == {}
    finally:
        store.close()


def test_many_keys_are_read_in_chunks(ca_work):
    store = feature_store.FeatureStore(_db_path(ca_work))
    try:
        items = {}
        for number in range(520):
            key = "{:064x}".format(number + 1)
            items[key] = (_vector(dim=4, seed=number), "sha1")
        store.put_many(items)
        found = store.get_many(list(items))
        assert len(found) == 520
    finally:
        store.close()


def test_stats_reports_entries_and_size(ca_work):
    path = _db_path(ca_work)
    store = feature_store.FeatureStore(path)
    try:
        store.put_many({_key(): (_vector(), "a" * 40)})
        stats = store.stats()
        assert stats["entries"] == 1
        assert stats["path"] == os.path.abspath(path)
        assert stats["size_bytes"] > 0
    finally:
        store.close()


def test_reopening_keeps_the_vectors(ca_work):
    path = _db_path(ca_work)
    key = _key()
    vector = _vector()
    store = feature_store.FeatureStore(path)
    store.put_many({key: (vector, "a" * 40)})
    store.close()
    reopened = feature_store.FeatureStore(path)
    try:
        assert np.array_equal(reopened.get_many([key])[key], vector)
    finally:
        reopened.close()


def test_the_parent_directory_is_created(ca_work):
    path = os.path.join(ca_work, "deep", "nested", "features.sqlite3")
    store = feature_store.FeatureStore(path)
    try:
        store.put_many({_key(): (_vector(), "a" * 40)})
        assert store.stats()["entries"] == 1
    finally:
        store.close()
    assert os.path.isfile(path)


def test_clear_deletes_the_database_permanently(ca_work):
    path = _db_path(ca_work)
    store = feature_store.FeatureStore(path)
    store.put_many({_key(): (_vector(), "a" * 40)})
    removed = store.clear()
    assert path in removed
    assert not os.path.exists(path)
    assert not os.path.exists(path + "-wal")
    assert not os.path.exists(path + "-shm")
    store.close()
    assert store.closed


def test_a_schema_version_mismatch_is_reported(ca_work):
    path = _db_path(ca_work)
    store = feature_store.FeatureStore(path)
    store.close()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE meta SET value = '999' WHERE key = 'schema_version'"
        )
    with pytest.raises(types.ClusterError) as info:
        feature_store.FeatureStore(path)
    assert "版本不符" in str(info.value)


def test_reads_after_close_raise(ca_work):
    store = feature_store.FeatureStore(_db_path(ca_work))
    store.close()
    store.close()
    with pytest.raises(types.ClusterError):
        store.get_many([_key()])
    with pytest.raises(types.ClusterError):
        store.put_many({_key(): (_vector(), "sha1")})
    with pytest.raises(types.ClusterError):
        store.stats()


def test_the_store_supports_the_context_manager(ca_work):
    path = _db_path(ca_work)
    with feature_store.FeatureStore(path) as store:
        store.put_many({_key(): (_vector(), "a" * 40)})
        assert store.stats()["entries"] == 1
    assert store.closed
