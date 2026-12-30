"""Inspect the configured PostgreSQL schema."""

from coordinated_influence_detector.db import get_conn

conn = get_conn()

try:
    tables = conn.execute(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = current_schema()
          AND table_type = 'BASE TABLE'
        ORDER BY table_name
        """
    ).fetchall()

    for (table,) in tables:
        print(f"\n=== {table} ===")
        columns = conn.execute(
            """
            SELECT column_name, data_type, is_nullable, column_default
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = ?
            ORDER BY ordinal_position
            """,
            (table,),
        )
        for row in columns:
            print(tuple(row))
finally:
    conn.close()

conn.close()
