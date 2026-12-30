"""Opt-in integration tests for PostgreSQL, SQLite import, and the API."""

import os
import sqlite3
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from coordinated_influence_detector import api, db
from coordinated_influence_detector.tools.import_sqlite_database import import_sqlite_database

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL,
    reason="set TEST_DATABASE_URL to a disposable PostgreSQL database",
)


def test_schema_upsert_import_and_score_api(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DATABASE_URL", TEST_DATABASE_URL)
    monkeypatch.setattr(api, "get_conn", db.get_conn)
    db.init_db()

    account_id = f"test-{uuid4().hex}"
    conn = db.get_conn()
    try:
        conn.execute(
            "INSERT INTO accounts (id, username) VALUES (?, ?)",
            (account_id, None),
        )
        conn.execute(
            """
            INSERT INTO scores (
                account_id, influence_score, tier, anomaly_score, scored_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(account_id) DO UPDATE SET
                influence_score = excluded.influence_score,
                tier = excluded.tier,
                anomaly_score = excluded.anomaly_score,
                scored_at = excluded.scored_at
            """,
            (account_id, 82.0, "coordinated", 0.9, "test-time"),
        )
        conn.execute(
            "INSERT OR IGNORE INTO accounts (id) VALUES (?)",
            (account_id,),
        )
        conn.commit()

        row = conn.execute(
            "SELECT id, username FROM accounts WHERE id = ?",
            (account_id,),
        ).fetchone()
        assert row[0] == row["id"] == account_id
        assert dict(row) == {"id": account_id, "username": None}
        assert conn.execute(
            """
            SELECT data_type
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = 'communities'
              AND column_name = 'community_id'
            """
        ).fetchone()[0] == "text"

        frame = db.query_dataframe(
            conn,
            "SELECT influence_score FROM scores WHERE account_id = ?",
            (account_id,),
        )
        assert frame.to_dict("records") == [{"influence_score": 82.0}]
    finally:
        conn.close()

    response = TestClient(api.app).get(
        f"/api/v1/accounts/{account_id}/score"
    )
    assert response.status_code == 200
    assert response.json()["influence_score"] == 82.0
    assert response.json()["signals"]["anomaly"] == 0.9

    source = tmp_path / "legacy.sqlite"
    sqlite_conn = sqlite3.connect(source)
    try:
        sqlite_conn.executescript(
            """
            CREATE TABLE accounts (id TEXT PRIMARY KEY, username TEXT);
            CREATE TABLE posts (
                id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                title TEXT,
                text TEXT
            );
            CREATE TABLE comments (
                id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                text TEXT
            );
            """
        )
        sqlite_conn.execute(
            "INSERT INTO accounts (id, username) VALUES (?, ?)",
            (account_id, None),
        )
        sqlite_conn.execute(
            "INSERT INTO posts (id, account_id, title, text) "
            "VALUES (?, ?, ?, ?)",
            (f"post-{account_id}", account_id, "title", "body"),
        )
        sqlite_conn.execute(
            "INSERT INTO comments (id, account_id, text) VALUES (?, ?, ?)",
            (f"comment-{account_id}", account_id, "comment"),
        )
        sqlite_conn.commit()
    finally:
        sqlite_conn.close()

    processed = import_sqlite_database(source)
    assert processed == {"accounts": 1, "comments": 1, "posts": 1}

    conn = db.get_conn()
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM posts WHERE id = ?",
            (f"post-{account_id}",),
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT COUNT(*) FROM comments WHERE id = ?",
            (f"comment-{account_id}",),
        ).fetchone()[0] == 1
    finally:
        conn.close()
