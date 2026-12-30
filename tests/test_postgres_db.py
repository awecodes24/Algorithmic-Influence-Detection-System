"""Tests for PostgreSQL query adaptation and connection validation."""

import pytest

from coordinated_influence_detector import db


def test_sql_adapter_translates_qmark_parameters():
    assert db._adapt_sql(
        "SELECT account_id FROM scores WHERE account_id=? AND tier=?"
    ) == "SELECT account_id FROM scores WHERE account_id=%s AND tier=%s"

def test_sql_adapter_ignores_conflicts_for_collection_inserts():
    assert db._adapt_sql(
        "INSERT OR IGNORE INTO posts (id, text) VALUES (?, ?);"
    ) == (
        "INSERT INTO posts (id, text) VALUES (%s, %s) "
        "ON CONFLICT DO NOTHING"
    )

def test_postgres_row_supports_mapping_and_sequence_access():
    row = db.PostgresRow((7, "account-a"), ("count", "account_id"))

    assert row[0] == row["count"] == 7
    assert row[1] == row["account_id"] == "account-a"
    assert dict(row) == {"count": 7, "account_id": "account-a"}

def test_get_conn_requires_a_database_url(monkeypatch):
    monkeypatch.setattr(db, "DATABASE_URL", None)
    monkeypatch.delenv("PGHOST", raising=False)

    with pytest.raises(RuntimeError, match="Set DATABASE_URL"):
        db.get_conn()

def test_get_conn_rejects_sqlite_path_argument():
    with pytest.raises(ValueError, match="no longer accepts SQLite paths"):
        db.get_conn("data/influence.db")
