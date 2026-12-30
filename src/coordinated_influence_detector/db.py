"""PostgreSQL schema, migrations, and database compatibility helpers."""

from __future__ import annotations

import re
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import psycopg

from coordinated_influence_detector.config import DATABASE_URL, ensure_directories


class PostgresRow(tuple):
    """Tuple row with both positional and column-name access."""

    def __new__(cls, values: Sequence[Any], column_names: Sequence[str]):
        row = super().__new__(cls, values)
        row._column_names = tuple(column_names)
        return row

    def __getitem__(self, key: int | slice | str) -> Any:
        if isinstance(key, str):
            try:
                key = self._column_names.index(key)
            except ValueError as error:
                raise IndexError(f"No column named {key!r}") from error
        return super().__getitem__(key)

    def keys(self) -> tuple[str, ...]:
        return self._column_names

def _row_factory(cursor: psycopg.Cursor[Any]) -> Any:
    column_names = tuple(
        column.name
        for column in (cursor.description or ())
    )
    return lambda values: PostgresRow(values, column_names)

class PostgresCursor:
    """Expose the subset of cursor behavior used by the analysis pipeline."""

    def __init__(self, cursor: psycopg.Cursor[Any]):
        self._cursor = cursor

    @property
    def description(self) -> Any:
        return self._cursor.description

    @property
    def rowcount(self) -> int:
        return self._cursor.rowcount

    def execute(
        self,
        query: str,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
    ) -> PostgresCursor:
        query = _adapt_sql(query)
        if params is None:
            self._cursor.execute(query)
        else:
            self._cursor.execute(query, params)
        return self

    def executemany(
        self,
        query: str,
        params_seq: Sequence[Sequence[Any]],
    ) -> PostgresCursor:
        self._cursor.executemany(_adapt_sql(query), params_seq)
        return self

    def fetchone(self) -> PostgresRow | None:
        return self._cursor.fetchone()

    def fetchall(self) -> list[PostgresRow]:
        return self._cursor.fetchall()

    def __iter__(self):
        return iter(self._cursor)

class PostgresConnection:
    """Wrap psycopg connections with the project's query compatibility layer."""

    def __init__(self, database_url: str | None):
        if database_url:
            self._connection = psycopg.connect(
                database_url,
                row_factory=_row_factory,
            )
        else:
            self._connection = psycopg.connect(row_factory=_row_factory)

    def execute(
        self,
        query: str,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
    ) -> PostgresCursor:
        return PostgresCursor(self._connection.cursor()).execute(query, params)

    def executemany(
        self,
        query: str,
        params_seq: Sequence[Sequence[Any]],
    ) -> PostgresCursor:
        return PostgresCursor(self._connection.cursor()).executemany(
            query,
            params_seq,
        )

    def cursor(self) -> PostgresCursor:
        return PostgresCursor(self._connection.cursor())

    def commit(self) -> None:
        self._connection.commit()

    def rollback(self) -> None:
        self._connection.rollback()

    def close(self) -> None:
        self._connection.close()

def _adapt_sql(query: str) -> str:
    """Translate the small SQLite DB-API subset used by the pipeline."""
    ignore_conflicts = re.search(
        r"\bINSERT\s+OR\s+IGNORE\s+INTO\b",
        query,
        flags=re.IGNORECASE,
    )
    if ignore_conflicts:
        query = re.sub(
            r"\bINSERT\s+OR\s+IGNORE\s+INTO\b",
            "INSERT INTO",
            query,
            flags=re.IGNORECASE,
        )
        query = query.rstrip().removesuffix(";").rstrip()
        query += " ON CONFLICT DO NOTHING"

    return query.replace("?", "%s")

def get_conn(db_path: str | Path | None = None) -> PostgresConnection:
    """Open a PostgreSQL connection for the Reddit analysis database."""
    if db_path is not None:
        raise ValueError(
            "get_conn() no longer accepts SQLite paths; set DATABASE_URL "
            "and use SQLITE_IMPORT_PATH only for importing legacy data."
        )

    ensure_directories()

    if not DATABASE_URL and not os.getenv("PGHOST"):
        raise RuntimeError(
            "Set DATABASE_URL or PostgreSQL's PGHOST environment variable "
            "to connect to the application database."
        )

    return PostgresConnection(DATABASE_URL)

def query_dataframe(
    conn: PostgresConnection,
    query: str,
    params: Sequence[Any] | Mapping[str, Any] | None = None,
):
    """Return a pandas DataFrame from a PostgreSQL query, preserving empty columns."""
    import pandas as pd

    cursor = conn.execute(query, params)
    columns = [
        column.name
        for column in (cursor.description or ())
    ]
    rows = [tuple(row) for row in cursor.fetchall()]
    return pd.DataFrame.from_records(rows, columns=columns)

    ensure_directories()

    path = Path(db_path) if db_path else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path)

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 60000")

    return conn

def _migrate_schema(conn):
    """Add missing PostgreSQL columns without deleting existing data."""

    c = conn.cursor()

    coordination_event_columns = {
        row["column_name"]
        for row in conn.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = 'coordination_events'
            """
        ).fetchall()
    }

    required_coordination_event_columns = {
        "target_post_id": "TEXT",
        "source_content_type": "TEXT",
        "target_content_type": "TEXT",
    }

    for column, column_type in required_coordination_event_columns.items():
        if column not in coordination_event_columns:
            c.execute(
                f"""
                ALTER TABLE coordination_events
                ADD COLUMN IF NOT EXISTS {column} {column_type}
                """
            )

    existing_score_columns = {
        row["column_name"]
        for row in conn.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = 'scores'
            """
        ).fetchall()
    }

    required_score_columns = {
        "network_score_topic_scoped": "REAL",
        "temporal_score": "REAL",
        "confidence_level": "TEXT",
        "evidence_status": "TEXT",
        "assessment": "TEXT",
    }

    for column, column_type in required_score_columns.items():
        if column not in existing_score_columns:
            c.execute(
                f"""
                ALTER TABLE scores
                ADD COLUMN IF NOT EXISTS {column} {column_type}
                """
            )

    existing_account_pair_columns = {
        row["column_name"]
        for row in conn.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = 'account_pairs'
            """
        ).fetchall()
    }

    required_account_pair_columns = {
        "network_volume_score": "REAL",
        "network_reciprocity_score": "REAL",
        "network_concentration_score": "REAL",
    }

    for column, column_type in required_account_pair_columns.items():
        if column not in existing_account_pair_columns:
            c.execute(
                f"""
                ALTER TABLE account_pairs
                ADD COLUMN IF NOT EXISTS {column} {column_type}
                """
            )

    c.execute(
    """
        ALTER TABLE communities
        ALTER COLUMN community_id TYPE TEXT
        USING community_id::TEXT
    """
    )

    conn.commit()

def init_db() -> None:
    """Create the PostgreSQL schema and apply additive migrations."""

    conn = get_conn()
    try:
        _initialize_schema(conn)
    finally:
        conn.close()

def _initialize_schema(conn: PostgresConnection) -> None:
    """
    Create all database tables and indexes.

    Existing databases are preserved. Missing columns are added through
    _migrate_schema().
    """

    c = conn.cursor()

    c.execute(
    """


        CREATE TABLE IF NOT EXISTS posts (
            id              TEXT PRIMARY KEY,
            account_id      TEXT NOT NULL,
            subreddit       TEXT,
            title           TEXT,
            text            TEXT,
            content_hash    TEXT,
            created_utc     REAL,
            scraped_at      REAL,
            score           INTEGER,
            num_comments    INTEGER,
            permalink       TEXT,
            edited          INTEGER DEFAULT 0,

            topic           TEXT,
            topic_score     REAL,
            sentiment       REAL,
            language        TEXT,
            is_relevant     INTEGER DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS comments (
            id              TEXT PRIMARY KEY,
            account_id      TEXT NOT NULL,
            post_id         TEXT,
            parent_id       TEXT,
            subreddit       TEXT,
            text            TEXT,
            content_hash    TEXT,
            created_utc     REAL,
            scraped_at      REAL,
            score           INTEGER,
            edited          INTEGER DEFAULT 0,

            topic           TEXT,
            topic_score     REAL,
            sentiment       REAL,
            language        TEXT,
            is_relevant     INTEGER DEFAULT 1
        );


        CREATE TABLE IF NOT EXISTS accounts (
            id              TEXT PRIMARY KEY,
            username        TEXT,
            created_utc     REAL,
            comment_karma   INTEGER,
            link_karma      INTEGER,
            total_posts     INTEGER DEFAULT 0,
            total_comments  INTEGER DEFAULT 0
        );


        CREATE TABLE IF NOT EXISTS account_activity (
            id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,

            account_id TEXT,
            activity_type TEXT,
            subreddit TEXT,
            created_utc REAL,

            UNIQUE(
                account_id,
                activity_type,
                subreddit,
                created_utc
            )
        );


        CREATE TABLE IF NOT EXISTS features (
            account_id              TEXT PRIMARY KEY,

            age_days                REAL,
            posts_per_day           REAL,
            comments_per_day        REAL,
            comment_ratio           REAL,

            karma_score             REAL,
            avg_score               REAL,

            subreddit_count         INTEGER,
            active_days             INTEGER,

            hour_entropy            REAL,
            duplicate_ratio         REAL,

            avg_post_interval       REAL,
            avg_comment_interval    REAL,

            night_activity_ratio    REAL,
            burstiness_score        REAL,
            engagement_rate         REAL,

            computed_at             TEXT
        );


        CREATE TABLE IF NOT EXISTS edges (
            source_account_id   TEXT,
            target_account_id   TEXT,
            edge_type           TEXT,
            weight              REAL DEFAULT 1,

            PRIMARY KEY (
                source_account_id,
                target_account_id,
                edge_type
            )
        );


        CREATE TABLE IF NOT EXISTS content_similarity (
            source_account_id   TEXT,
            target_account_id   TEXT,
            similarity          REAL,
            method              TEXT,

            PRIMARY KEY (
                source_account_id,
                target_account_id
            )
        );


        CREATE TABLE IF NOT EXISTS temporal_similarity (
            source_account_id   TEXT,
            target_account_id   TEXT,
            similarity          REAL,
            avg_time_diff       REAL,

            PRIMARY KEY (
                source_account_id,
                target_account_id
            )
        );


        CREATE TABLE IF NOT EXISTS account_pairs (
            source_account_id   TEXT,
            target_account_id   TEXT,

            content_score               REAL,
            temporal_score              REAL,

            network_score               REAL,
            network_volume_score        REAL,
            network_reciprocity_score   REAL,
            network_concentration_score REAL,

            final_score                 REAL,

            coordination_type   TEXT,

            PRIMARY KEY (
                source_account_id,
                target_account_id
            )
        );


        CREATE TABLE IF NOT EXISTS communities (
            account_id              TEXT PRIMARY KEY,
            community_id            TEXT,
            centrality              REAL,
            pagerank                REAL,
            coordination_strength   REAL
        );


        CREATE TABLE IF NOT EXISTS scores (
            account_id                  TEXT PRIMARY KEY,

            anomaly_score               REAL,
            coord_score                 REAL,
            temporal_score              REAL,
            dup_score                   REAL,
            network_score               REAL,
            network_score_topic_scoped  REAL,

            influence_score             REAL,

            tier                        TEXT,
            cluster_id                  INTEGER,

            evidence_status             TEXT,
            confidence_level            TEXT,

            assessment                  TEXT,

            scored_at                   TEXT
        );


        CREATE TABLE IF NOT EXISTS predictions (
            account_id          TEXT PRIMARY KEY,
            predicted_label     TEXT,
            confidence          REAL,
            reason              TEXT,
            predicted_at        TEXT
        );


        CREATE TABLE IF NOT EXISTS coordination_events (
            id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,

            source_account_id TEXT NOT NULL,
            target_account_id TEXT NOT NULL,

            source_post_id TEXT,
            target_post_id TEXT,

            event_type TEXT NOT NULL,
            similarity REAL,
            event_time REAL,

            source_content_type TEXT,
            target_content_type TEXT,

            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );


        CREATE TABLE IF NOT EXISTS dataset_metadata (
            id                  BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,

            collection_date     TEXT,
            subreddits          TEXT,

            total_posts         INTEGER,
            total_comments      INTEGER,
            total_accounts      INTEGER,

            notes               TEXT
        );


        CREATE TABLE IF NOT EXISTS model_metrics (
            id                  BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,

            model_name          TEXT,
            accuracy            REAL,
            precision           REAL,
            recall              REAL,
            f1                  REAL,
            roc_auc             REAL,

            created_at          TEXT DEFAULT CURRENT_TIMESTAMP
        );


        CREATE TABLE IF NOT EXISTS experiments (
            id                  BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,

            model_name          TEXT,
            parameters          TEXT,

            accuracy            REAL,
            precision_score     REAL,
            recall_score        REAL,
            f1_score            REAL,

            created_at          TEXT DEFAULT CURRENT_TIMESTAMP
        );


        CREATE TABLE IF NOT EXISTS collection_runs (
            run_id              TEXT PRIMARY KEY,

            started_at          TEXT NOT NULL,
            finished_at         TEXT,

            collection_method   TEXT NOT NULL,
            mode                TEXT NOT NULL,

            subreddits          TEXT,
            search_terms        TEXT,

            fetched_posts       INTEGER DEFAULT 0,
            inserted_posts      INTEGER DEFAULT 0,
            duplicate_posts     INTEGER DEFAULT 0,
            rejected_posts      INTEGER DEFAULT 0,

            fetched_comments    INTEGER DEFAULT 0,
            inserted_comments   INTEGER DEFAULT 0,

            new_accounts        INTEGER DEFAULT 0,

            total_posts         INTEGER DEFAULT 0,
            total_accounts      INTEGER DEFAULT 0,

            status              TEXT DEFAULT 'running',
            error_message       TEXT
        );


        CREATE INDEX IF NOT EXISTS idx_posts_account
            ON posts(account_id);

        CREATE INDEX IF NOT EXISTS idx_comments_account
            ON comments(account_id);

        CREATE INDEX IF NOT EXISTS idx_comments_post
            ON comments(post_id);

        CREATE INDEX IF NOT EXISTS idx_comments_parent
            ON comments(parent_id);

        CREATE INDEX IF NOT EXISTS idx_posts_created
            ON posts(created_utc);

        CREATE INDEX IF NOT EXISTS idx_comments_created
            ON comments(created_utc);

        CREATE INDEX IF NOT EXISTS idx_posts_hash
            ON posts(content_hash);

        CREATE INDEX IF NOT EXISTS idx_comments_hash
            ON comments(content_hash);

        CREATE INDEX IF NOT EXISTS idx_post_topic
            ON posts(topic);

        CREATE INDEX IF NOT EXISTS idx_comment_topic
            ON comments(topic);

        CREATE INDEX IF NOT EXISTS idx_post_relevance
            ON posts(is_relevant);

        CREATE INDEX IF NOT EXISTS idx_comment_relevance
            ON comments(is_relevant);

        CREATE INDEX IF NOT EXISTS idx_post_language
            ON posts(language);

        CREATE INDEX IF NOT EXISTS idx_comment_language
            ON comments(language);

        CREATE INDEX IF NOT EXISTS idx_post_sentiment
            ON posts(sentiment);

        CREATE INDEX IF NOT EXISTS idx_comment_sentiment
            ON comments(sentiment);

        CREATE INDEX IF NOT EXISTS idx_post_score
            ON posts(score);

        CREATE INDEX IF NOT EXISTS idx_comment_score
            ON comments(score);

        CREATE INDEX IF NOT EXISTS idx_account_activity
            ON account_activity(account_id);

        CREATE INDEX IF NOT EXISTS idx_account_activity_time
            ON account_activity(created_utc);

        CREATE INDEX IF NOT EXISTS idx_edges_source
            ON edges(source_account_id);

        CREATE INDEX IF NOT EXISTS idx_edges_target
            ON edges(target_account_id);

        CREATE INDEX IF NOT EXISTS idx_pair_score
            ON account_pairs(final_score);

        CREATE INDEX IF NOT EXISTS idx_pair_type
            ON account_pairs(coordination_type);

        CREATE INDEX IF NOT EXISTS idx_community_id
            ON communities(community_id);

        CREATE INDEX IF NOT EXISTS idx_influence_score
            ON scores(influence_score);

        CREATE INDEX IF NOT EXISTS idx_coord_score
            ON scores(coord_score);

        CREATE INDEX IF NOT EXISTS idx_prediction_label
            ON predictions(predicted_label);

        CREATE INDEX IF NOT EXISTS idx_event_type
            ON coordination_events(event_type);

        CREATE INDEX IF NOT EXISTS idx_event_time
            ON coordination_events(event_time);

        CREATE INDEX IF NOT EXISTS idx_collection_runs_status
            ON collection_runs(status);

        CREATE INDEX IF NOT EXISTS idx_collection_runs_started
            ON collection_runs(started_at);
    """
    )

    _migrate_schema(conn)

    c.execute(
    """
        CREATE INDEX IF NOT EXISTS idx_confidence_level
        ON scores(confidence_level)
    """
    )

    c.execute(
    """
        CREATE INDEX IF NOT EXISTS idx_evidence_status
        ON scores(evidence_status)
    """
    )

    c.execute(
    """
        CREATE INDEX IF NOT EXISTS idx_assessment
        ON scores(assessment)
    """
    )

    conn.commit()

if __name__ == "__main__":

    init_db()

    print("PostgreSQL database schema initialised.")

    conn = get_conn()
    c = conn.cursor()

    c.execute("SELECT COUNT(*) FROM posts")
    total_posts = c.fetchone()[0]

    c.execute("SELECT COUNT(*) FROM comments")
    total_comments = c.fetchone()[0]

    c.execute("SELECT COUNT(*) FROM accounts")
    total_users = c.fetchone()[0]

    print(f"Database total posts: {total_posts}")
    print(f"Database total comments: {total_comments}")
    print(f"Database total users: {total_users}")

    conn.close()
