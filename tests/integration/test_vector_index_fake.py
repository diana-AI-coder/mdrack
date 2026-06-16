"""Integration tests for VectorIndex using the pure Python fallback."""

from __future__ import annotations

import sqlite3

from mdrack.storage.sqlite.connection import get_connection
from mdrack.storage.sqlite.vector import (
    VectorIndex,
    VectorItem,
    _cosine_similarity,
)


def _make_conn(tmp_path: object) -> sqlite3.Connection:
    import pathlib

    db = pathlib.Path(str(tmp_path)) / "test.db"
    return get_connection(db)


def test_ensure_table_creates_table(tmp_path: object) -> None:
    conn = _make_conn(tmp_path)
    idx = VectorIndex(conn, dimensions=8)
    idx.ensure_table()
    tables = [
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    ]
    assert "vec_chunks" in tables
    conn.close()


def test_upsert_and_search(tmp_path: object) -> None:
    conn = _make_conn(tmp_path)
    idx = VectorIndex(conn, dimensions=8)
    idx.ensure_table()

    vec_a = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    idx.upsert([VectorItem(chunk_id="c1", vector=vec_a)])
    assert idx.count() == 1

    hits = idx.search(vec_a, limit=5)
    assert len(hits) == 1
    assert hits[0].chunk_id == "c1"
    assert hits[0].score > 0.99
    conn.close()


def test_search_returns_nearest(tmp_path: object) -> None:
    conn = _make_conn(tmp_path)
    idx = VectorIndex(conn, dimensions=8)
    idx.ensure_table()

    vec_a = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    vec_b = [0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    vec_c = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    idx.upsert([
        VectorItem(chunk_id="c1", vector=vec_a),
        VectorItem(chunk_id="c2", vector=vec_b),
        VectorItem(chunk_id="c3", vector=vec_c),
    ])

    hits = idx.search(vec_a, limit=3)
    assert len(hits) == 3
    assert hits[0].chunk_id == "c1"
    assert hits[1].chunk_id == "c2"
    assert hits[2].chunk_id == "c3"
    conn.close()


def test_search_respects_limit(tmp_path: object) -> None:
    conn = _make_conn(tmp_path)
    idx = VectorIndex(conn, dimensions=8)
    idx.ensure_table()

    for i in range(10):
        vec = [float(i)] + [0.0] * 7
        idx.upsert([VectorItem(chunk_id=f"c{i}", vector=vec)])

    hits = idx.search([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], limit=3)
    assert len(hits) == 3
    conn.close()


def test_delete_vectors(tmp_path: object) -> None:
    conn = _make_conn(tmp_path)
    idx = VectorIndex(conn, dimensions=8)
    idx.ensure_table()

    vec_a = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    vec_b = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    idx.upsert([
        VectorItem(chunk_id="c1", vector=vec_a),
        VectorItem(chunk_id="c2", vector=vec_b),
    ])
    assert idx.count() == 2

    idx.delete(["c1"])
    assert idx.count() == 1
    hits = idx.search(vec_a, limit=5)
    assert all(h.chunk_id != "c1" for h in hits)
    conn.close()


def test_count(tmp_path: object) -> None:
    conn = _make_conn(tmp_path)
    idx = VectorIndex(conn, dimensions=8)
    idx.ensure_table()
    assert idx.count() == 0

    vec = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    idx.upsert([VectorItem(chunk_id="c1", vector=vec)])
    assert idx.count() == 1

    idx.upsert([VectorItem(chunk_id="c2", vector=vec)])
    assert idx.count() == 2
    conn.close()


def test_healthcheck(tmp_path: object) -> None:
    conn = _make_conn(tmp_path)
    idx = VectorIndex(conn, dimensions=8)
    idx.ensure_table()

    info = idx.healthcheck()
    assert "backend" in info
    assert "dimensions" in info
    assert "count" in info
    assert info["dimensions"] == 8
    assert info["count"] == 0
    conn.close()


def test_empty_search(tmp_path: object) -> None:
    conn = _make_conn(tmp_path)
    idx = VectorIndex(conn, dimensions=8)
    idx.ensure_table()

    hits = idx.search([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], limit=5)
    assert hits == []
    conn.close()


def test_cosine_similarity_accuracy() -> None:
    vec_a = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    vec_b = [0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    vec_c = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    sim_ab = _cosine_similarity(vec_a, vec_b)
    sim_ac = _cosine_similarity(vec_a, vec_c)
    sim_aa = _cosine_similarity(vec_a, vec_a)

    assert sim_aa == 1.0
    assert sim_ab > 0.9
    assert sim_ac == 0.0
    assert sim_ab > sim_ac


def test_upsert_replaces_existing(tmp_path: object) -> None:
    conn = _make_conn(tmp_path)
    idx = VectorIndex(conn, dimensions=8)
    idx.ensure_table()

    vec_v1 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    vec_v2 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    idx.upsert([VectorItem(chunk_id="c1", vector=vec_v1)])
    assert idx.count() == 1

    idx.upsert([VectorItem(chunk_id="c1", vector=vec_v2)])
    assert idx.count() == 1

    hits = idx.search(vec_v2, limit=5)
    assert hits[0].chunk_id == "c1"
    conn.close()
