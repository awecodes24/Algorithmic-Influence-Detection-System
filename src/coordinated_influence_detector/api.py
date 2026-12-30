"""Read-only API for explainable coordinated-influence scores."""

from __future__ import annotations

import logging

import psycopg
from fastapi import FastAPI, HTTPException, Path
from pydantic import BaseModel

from coordinated_influence_detector.db import get_conn

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Coordinated Influence Detection API",
    version="1.0.0",
    description="Read-only access to pseudonymized account scores and their signals.",
)


class SignalScores(BaseModel):
    """Per-signal components included with an account score."""

    anomaly: float | None
    behavioral_clustering: float | None
    temporal_synchronization: float | None
    content_similarity: float | None
    network_pagerank: float | None


class AccountScore(BaseModel):
    """Composite account assessment and its supporting signal scores."""

    account_id: str
    influence_score: float | None
    tier: str | None
    evidence_status: str | None
    confidence_level: str | None
    assessment: str | None
    signals: SignalScores
    scored_at: str | None

@app.get("/health")
def health() -> dict[str, str]:
    """Report application health, returning 503 when PostgreSQL is unavailable."""

    conn = get_conn()
    try:
        conn.execute("SELECT 1")
    except psycopg.Error as error:
        logger.exception("PostgreSQL health check failed")
        raise HTTPException(
            status_code=503,
            detail="PostgreSQL is unavailable",
        ) from error
    finally:
        conn.close()

    return {"status": "ok", "database": "ok"}

@app.get(
    "/api/v1/accounts/{account_id}/score",
    response_model=AccountScore,
)
def get_account_score(
    account_id: str = Path(min_length=1, max_length=128),
) -> AccountScore:
    """Return the stored assessment and component signals for one account."""

    conn = get_conn()
    try:
        row = conn.execute(
            """
            SELECT
                account_id,
                influence_score,
                tier,
                evidence_status,
                confidence_level,
                assessment,
                anomaly_score,
                coord_score,
                temporal_score,
                dup_score,
                network_score,
                scored_at
            FROM scores
            WHERE account_id = ?
            """,
            (account_id,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        raise HTTPException(status_code=404, detail="Account score not found")

    return AccountScore(
        account_id=row["account_id"],
        influence_score=row["influence_score"],
        tier=row["tier"],
        evidence_status=row["evidence_status"],
        confidence_level=row["confidence_level"],
        assessment=row["assessment"],
        signals=SignalScores(
            anomaly=row["anomaly_score"],
            behavioral_clustering=row["coord_score"],
            temporal_synchronization=row["temporal_score"],
            content_similarity=row["dup_score"],
            network_pagerank=row["network_score"],
        ),
        scored_at=row["scored_at"],
    )
