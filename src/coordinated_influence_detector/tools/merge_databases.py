#!/usr/bin/env python3
"""Merge SQLite collection databases into the configured PostgreSQL database."""

import argparse
from pathlib import Path

from coordinated_influence_detector.db import get_conn
from coordinated_influence_detector.tools.import_sqlite_database import import_sqlite_database

DERIVED_TABLES = (
    "features",
    "edges",
    "content_similarity",
    "temporal_similarity",
    "account_pairs",
    "communities",
    "scores",
    "predictions",
    "coordination_events",
)


def merge_databases(sources: list[Path]) -> None:
    for source in sources:
        imported = import_sqlite_database(source)
        print(f"Merged {source}: {sum(imported.values())} source rows processed")

    conn = get_conn()
    try:
        before = {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("posts", "comments", "accounts")
        }

        conn.execute("DELETE FROM account_activity")
        conn.execute(
            """
            INSERT INTO account_activity (
                account_id, activity_type, subreddit, created_utc
            )
            SELECT DISTINCT account_id, 'post', subreddit, created_utc
            FROM posts
            ON CONFLICT DO NOTHING
            """
        )
        conn.execute(
            """
            INSERT INTO account_activity (
                account_id, activity_type, subreddit, created_utc
            )
            SELECT DISTINCT account_id, 'comment', subreddit, created_utc
            FROM comments
            ON CONFLICT DO NOTHING
            """
        )
        conn.execute(
            """
            UPDATE accounts
            SET total_posts = (
                    SELECT COUNT(*) FROM posts
                    WHERE posts.account_id = accounts.id
                ),
                total_comments = (
                    SELECT COUNT(*) FROM comments
                    WHERE comments.account_id = accounts.id
                )
            """
        )

        for table in DERIVED_TABLES:
            conn.execute(f"DELETE FROM {table}")
        conn.commit()

        after = {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("posts", "comments", "accounts")
        }
        print(f"PostgreSQL before: {before}")
        print(f"PostgreSQL after:  {after}")
        print("Derived analysis tables were cleared; rerun the analysis pipeline.")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "sources",
        nargs="+",
        type=Path,
        help="SQLite collection databases to merge into PostgreSQL",
    )
    args = parser.parse_args()
    merge_databases(args.sources)

if __name__ == "__main__":
    main()
