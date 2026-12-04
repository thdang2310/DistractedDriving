import sqlite3
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager


class Database:
    def __init__(self):
        project_dir = Path(__file__).resolve().parent.parent
        database_dir = project_dir / "database"
        database_dir.mkdir(parents=True, exist_ok=True)

        self.database_path = database_dir / "monitoring.db"
        self.initialize()

    @contextmanager
    def get_connection(self):
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")

        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def current_datetime():
        return datetime.now().astimezone().isoformat(timespec="seconds")

    def initialize(self):
        with self.get_connection() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS monitoring_sessions (
                    session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    duration_seconds INTEGER DEFAULT 0,
                    total_warnings INTEGER DEFAULT 0,
                    total_dangers INTEGER DEFAULT 0
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS alert_events (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    alert_level TEXT NOT NULL
                        CHECK(alert_level IN ('WARNING', 'DANGER')),
                    alert_type TEXT NOT NULL,
                    reason TEXT DEFAULT '',
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    duration_seconds INTEGER,
                    FOREIGN KEY(session_id)
                        REFERENCES monitoring_sessions(session_id)
                        ON DELETE CASCADE
                )
            """)

    def start_session(self):
        start_time = self.current_datetime()

        with self.get_connection() as connection:
            cursor = connection.execute("""
                INSERT INTO monitoring_sessions (start_time)
                VALUES (?)
            """, (start_time,))

            return cursor.lastrowid

    def end_session(self, session_id):
        end_time = self.current_datetime()

        with self.get_connection() as connection:
            connection.execute("""
                UPDATE alert_events
                SET end_time = ?,
                    duration_seconds = ROUND(
                        (julianday(?) - julianday(start_time)) * 86400,
                        0
                    )
                WHERE session_id = ?
                AND end_time IS NULL
            """, (end_time, end_time, session_id))

            connection.execute("""
                UPDATE monitoring_sessions
                SET end_time = ?,
                    duration_seconds = ROUND(
                        (julianday(?) - julianday(start_time)) * 86400,
                        0
                    )
                WHERE session_id = ?
                AND end_time IS NULL
            """, (end_time, end_time, session_id))

    def start_alert(self, session_id, alert_level, alert_type, reason=""):
        alert_level = alert_level.upper()

        if alert_level not in ("WARNING", "DANGER"):
            raise ValueError("alert_level must be WARNING or DANGER")

        start_time = self.current_datetime()

        with self.get_connection() as connection:
            cursor = connection.execute("""
                INSERT INTO alert_events (
                    session_id,
                    alert_level,
                    alert_type,
                    reason,
                    start_time
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                session_id,
                alert_level,
                alert_type,
                reason,
                start_time
            ))

            if alert_level == "WARNING":
                connection.execute("""
                    UPDATE monitoring_sessions
                    SET total_warnings = total_warnings + 1
                    WHERE session_id = ?
                """, (session_id,))
            else:
                connection.execute("""
                    UPDATE monitoring_sessions
                    SET total_dangers = total_dangers + 1
                    WHERE session_id = ?
                """, (session_id,))

            return cursor.lastrowid

    def end_alert(self, alert_id):
        end_time = self.current_datetime()

        with self.get_connection() as connection:
            connection.execute("""
                UPDATE alert_events
                SET end_time = ?,
                    duration_seconds = ROUND(
                        (julianday(?) - julianday(start_time)) * 86400,
                        0
                    )
                WHERE alert_id = ?
                AND end_time IS NULL
            """, (end_time, end_time, alert_id))

    def get_sessions(self):
        with self.get_connection() as connection:
            rows = connection.execute("""
                SELECT *
                FROM monitoring_sessions
                ORDER BY session_id DESC
            """).fetchall()

            return [dict(row) for row in rows]
        
    def get_alerts_for_session(self, session_id):
        with self.get_connection() as connection:
            rows = connection.execute("""
                SELECT *
                FROM alert_events
                WHERE session_id = ?
                ORDER BY start_time DESC
            """, (session_id,)).fetchall()

            return [dict(row) for row in rows]

    def get_alerts_for_session(self, session_id):
        with self.get_connection() as connection:
            rows = connection.execute("""
                SELECT *
                FROM alert_events
                WHERE session_id = ?
                ORDER BY start_time ASC
            """, (session_id,)).fetchall()

            return [dict(row) for row in rows]
