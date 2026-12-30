"""Print database connectivity and schema diagnostics."""

from coordinated_influence_detector.db import get_conn


def main() -> None:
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
        print("Tables found:", [row[0] for row in tables])

        for table in ("accounts", "posts", "comments"):
            row = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()
            print(f"{table}: {row[0]}")
    finally:
        conn.close()

if __name__ == "__main__":
    main()
