"""Import an existing SQLite analysis database into PostgreSQL."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from coordinated_influence_detector.db import get_conn, init_db

BATCH_SIZE = 1000
REQUIRED_TABLES = {"accounts", "posts", "comments"}


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'

def import_sqlite_database(source: Path) -> dict[str, int]:
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"SQLite source database not found: {source}")

    init_db()
    sqlite_conn = sqlite3.connect(
        source.as_uri() + "?mode=ro",
        uri=True,
    )
    sqlite_conn.row_factory = sqlite3.Row
    postgres_conn = get_conn()

    try:
        source_tables = {
            row["name"]
            for row in sqlite_conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        if missing := REQUIRED_TABLES - source_tables:
            raise ValueError(
                f"SQLite source is missing required tables: {sorted(missing)}"
            )

        target_tables = {
            row[0]
            for row in postgres_conn.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = current_schema()
                  AND table_type = 'BASE TABLE'
                """
            ).fetchall()
        }
        shared_tables = sorted(source_tables & target_tables)
        imported_rows: dict[str, int] = {}

        for table in shared_tables:
            quoted_table = _quote_identifier(table)
            source_columns = [
                row["name"]
                for row in sqlite_conn.execute(
                    f"PRAGMA table_info({quoted_table})"
                )
            ]
            target_columns = {
                row[0]
                for row in postgres_conn.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = current_schema()
                      AND table_name = ?
                    """,
                    (table,),
                ).fetchall()
            }
            columns = [
                column
                for column in source_columns
                if column in target_columns
            ]
            if not columns:
                continue

            quoted_columns = ", ".join(
                _quote_identifier(column)
                for column in columns
            )
            placeholders = ", ".join("%s" for _ in columns)
            insert = (
                f"INSERT INTO {quoted_table} ({quoted_columns}) "
                f"VALUES ({placeholders}) ON CONFLICT DO NOTHING"
            )
            source_cursor = sqlite_conn.execute(
                f"SELECT {quoted_columns} FROM {quoted_table}"
            )

            count = 0
            while batch := source_cursor.fetchmany(BATCH_SIZE):
                postgres_conn.executemany(
                    insert,
                    [tuple(row) for row in batch],
                )
                count += len(batch)

            imported_rows[table] = count
            postgres_conn.commit()

        identity_columns = postgres_conn.execute(
            """
            SELECT table_name, column_name
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND is_identity = 'YES'
            """
        ).fetchall()
        for table, column in identity_columns:
            sequence = postgres_conn.execute(
                "SELECT pg_get_serial_sequence(?, ?)",
                (table, column),
            ).fetchone()[0]
            maximum = postgres_conn.execute(
                f"SELECT MAX({_quote_identifier(column)}) "
                f"FROM {_quote_identifier(table)}"
            ).fetchone()[0]
            if sequence:
                postgres_conn.execute(
                    "SELECT setval(?::regclass, ?, ?)",
                    (sequence, maximum or 1, maximum is not None),
                )

        postgres_conn.commit()
        return imported_rows
    except Exception:
        postgres_conn.rollback()
        raise
    finally:
        sqlite_conn.close()
        postgres_conn.close()

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import a legacy SQLite analysis database into PostgreSQL."
    )
    parser.add_argument(
        "source",
        type=Path,
        help="SQLite database to import (for example data/influence.db)",
    )
    args = parser.parse_args()

    imported_rows = import_sqlite_database(args.source)
    for table, count in imported_rows.items():
        print(f"{table}: processed {count} source rows")
    print("SQLite import complete; existing PostgreSQL rows were preserved.")

if __name__ == "__main__":
    main()
