"""
Логирование всех взаимодействий с ботом в SQLite.
Дневные выгрузки сохраняются в logs/ в папке проекта.
"""
import sqlite3
from contextlib import closing
import csv
from datetime import datetime, date, timedelta
from typing import Optional
from pathlib import Path

from config import DB_PATH, PROJECT_DIR

LOGS_DIR = PROJECT_DIR / "logs"


class DatabaseLogger:
    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path or DB_PATH)
        self._init_database()

    def _init_database(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    user_id TEXT,
                    username TEXT,
                    source TEXT NOT NULL,
                    query TEXT NOT NULL,
                    response TEXT NOT NULL,
                    from_cache INTEGER DEFAULT 0,
                    response_time_ms INTEGER,
                    is_valid INTEGER,
                    version TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(logs)")}
            if "is_valid" not in columns:
                conn.execute("ALTER TABLE logs ADD COLUMN is_valid INTEGER")
            if "version" not in columns:
                conn.execute("ALTER TABLE logs ADD COLUMN version TEXT")
            conn.execute("CREATE TABLE IF NOT EXISTS dialog_resets (user_id TEXT PRIMARY KEY, last_id INTEGER)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_user_id ON logs(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON logs(timestamp)")

    def log_interaction(self, query: str, response: str, source: str = "console",
                        user_id: Optional[str] = None, username: Optional[str] = None,
                        from_cache: bool = False, response_time_ms: Optional[int] = None,
                        is_valid: Optional[bool] = None, version: Optional[str] = None) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("""
                INSERT INTO logs (timestamp, user_id, username, source, query, response,
                                 from_cache, response_time_ms, is_valid, version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (datetime.now().isoformat(), user_id, username, source, query, response,
                  from_cache, response_time_ms, is_valid, version))

    def get_stats(self) -> dict:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            return dict(conn.execute("""
                SELECT COUNT(*) AS total_requests,
                       COUNT(CASE WHEN from_cache = 1 THEN 1 END) AS cached_requests,
                       COUNT(DISTINCT user_id) AS unique_users,
                       CAST(COALESCE(AVG(response_time_ms), 0) AS INTEGER) AS avg_response_time_ms,
                       COUNT(CASE WHEN is_valid = 0 THEN 1 END) AS invalid_responses
                FROM logs
            """).fetchone())

    def get_recent(self, limit: int = 20) -> list:
        """Последние обращения для локального просмотра, включая отклонённые ответы."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            return conn.execute("""
                SELECT timestamp, username, query, response, response_time_ms, is_valid
                FROM logs ORDER BY id DESC LIMIT ?
            """, (limit,)).fetchall()

    def reset_history(self, user_id: str):
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("""
                INSERT OR REPLACE INTO dialog_resets (user_id, last_id)
                SELECT ?, COALESCE(MAX(id), 0) FROM logs WHERE user_id = ?
            """, (user_id, user_id))

    def get_history(self, user_id: str, limit: int = 20, version: str | None = None) -> list:
        with closing(sqlite3.connect(self.db_path)) as conn:
            return conn.execute(
                """SELECT query, CASE WHEN is_valid = 1 AND version = ? THEN response END, timestamp
                   FROM logs WHERE user_id = ?
                   AND id > COALESCE((SELECT last_id FROM dialog_resets WHERE user_id = ?), 0)
                   ORDER BY id DESC LIMIT ?""",
                (version, user_id, user_id, limit)
            ).fetchall()

    def export_daily_csv(self, for_date=None, output_dir: str | None = None) -> Optional[str]:
        """Выгружает один день в logs/logs_YYYY-MM-DD.csv по местному времени."""
        if for_date is None:
            for_date = date.today()
        elif isinstance(for_date, datetime):
            for_date = for_date.date()

        day = for_date.isoformat()
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute("""
                SELECT * FROM logs WHERE timestamp >= ? AND timestamp < ?
                ORDER BY timestamp DESC, id DESC
            """, (day, (for_date + timedelta(days=1)).isoformat()))
            first = rows.fetchone()
            if first is None:
                return None
            out_dir = Path(output_dir) if output_dir else LOGS_DIR
            out_dir.mkdir(parents=True, exist_ok=True)
            output_path = out_dir / f"logs_{day}.csv"
            with output_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(d[0] for d in rows.description)
                writer.writerow(first)
                writer.writerows(rows)
            return str(output_path)
