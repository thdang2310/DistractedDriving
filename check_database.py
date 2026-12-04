import sqlite3

db_path = "database/monitoring.db"

conn = sqlite3.connect(db_path)
conn.row_factory = sqlite3.Row
cursor = conn.cursor()

tables = ["monitoring_sessions", "alert_events"]

for table in tables:
    print(f"\n========== {table} ==========")

    cursor.execute(f"SELECT * FROM {table}")
    rows = cursor.fetchall()

    if not rows:
        print("No data")
    else:
        for row in rows:
            print(dict(row))

conn.close()
