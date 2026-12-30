"""Tests for the read-only API and database health responses."""

import psycopg
from fastapi.testclient import TestClient

from coordinated_influence_detector import api, db


class FakeConnection:
    def __init__(self, row=None, error=None):
        self.row = row
        self.error = error
        self.closed = False

    def execute(self, query, params=None):
        if self.error:
            raise self.error
        if query.strip() == "SELECT 1":
            return self
        return self

    def fetchone(self):
        return self.row

    def close(self):
        self.closed = True

def test_health_checks_postgres(monkeypatch):
    connection = FakeConnection()
    monkeypatch.setattr(api, "get_conn", lambda: connection)

    response = TestClient(api.app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}
    assert connection.closed

def test_account_score_returns_components_and_assessment(monkeypatch):
    connection = FakeConnection(
        db.PostgresRow(
            (
                "account-hash",
                74.5,
                "coordinated",
                "strong_support",
                "high",
                "likely_coordinated_influence",
                0.8,
                0.7,
                0.9,
                0.6,
                0.4,
                "2026-12-30T10:00:00+00:00",
            ),
            (
                "account_id",
                "influence_score",
                "tier",
                "evidence_status",
                "confidence_level",
                "assessment",
                "anomaly_score",
                "coord_score",
                "temporal_score",
                "dup_score",
                "network_score",
                "scored_at",
            ),
        )
    )
    monkeypatch.setattr(api, "get_conn", lambda: connection)

    response = TestClient(api.app).get(
        "/api/v1/accounts/account-hash/score"
    )

    assert response.status_code == 200
    assert response.json() == {
        "account_id": "account-hash",
        "influence_score": 74.5,
        "tier": "coordinated",
        "evidence_status": "strong_support",
        "confidence_level": "high",
        "assessment": "likely_coordinated_influence",
        "signals": {
            "anomaly": 0.8,
            "behavioral_clustering": 0.7,
            "temporal_synchronization": 0.9,
            "content_similarity": 0.6,
            "network_pagerank": 0.4,
        },
        "scored_at": "2026-12-30T10:00:00+00:00",
    }
    assert connection.closed

def test_account_score_returns_404_when_missing(monkeypatch):
    connection = FakeConnection()
    monkeypatch.setattr(api, "get_conn", lambda: connection)

    response = TestClient(api.app).get(
        "/api/v1/accounts/unknown/score"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Account score not found"
    assert connection.closed

def test_health_reports_postgres_unavailable(monkeypatch):
    connection = FakeConnection(error=psycopg.OperationalError("offline"))
    monkeypatch.setattr(api, "get_conn", lambda: connection)

    response = TestClient(api.app).get("/health")

    assert response.status_code == 503
    assert response.json()["detail"] == "PostgreSQL is unavailable"
    assert connection.closed
