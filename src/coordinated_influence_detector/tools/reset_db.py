"""Clear analysis records from the configured PostgreSQL database."""

import argparse

from coordinated_influence_detector.db import get_conn

TABLES = (
    "account_activity",
    "coordination_events",
    "content_similarity",
    "temporal_similarity",
    "account_pairs",
    "communities",
    "scores",
    "features",
    "predictions",
    "edges",
    "model_metrics",
    "experiments",
    "dataset_metadata",
    "posts",
    "comments",
    "accounts",
    "collection_runs",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Delete all records from the configured PostgreSQL database."
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Required confirmation before deleting database records.",
    )
    args = parser.parse_args()

    if not args.confirm:
        parser.error("pass --confirm to truncate the configured PostgreSQL database")

    conn = get_conn()
    try:
        conn.execute(
            "TRUNCATE TABLE "
            + ", ".join(TABLES)
            + " RESTART IDENTITY CASCADE"
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    print("PostgreSQL analysis database cleared.")

if __name__ == "__main__":
    main()
