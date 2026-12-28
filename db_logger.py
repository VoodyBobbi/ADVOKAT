"""
Логирование всех взаимодействий с ботом в SQLite.
Все CSV-экспорты (ручные и ежедневные) складываются в папку logs/ —
она создаётся автоматически, если её ещё нет.
"""
import sqlite3
from contextlib import closing
import csv
from datetime import datetime, date
from typing import Optional
from pathlib import Path

from config import DB_PATH

LOGS_DIR = Path("logs")


class DatabaseLogger:
    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path or DB_PATH)
        self._init_database()

    def _init_database(self) -> None:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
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
        columns = {row[1] for row in cursor.execute("PRAGMA table_info(logs)")}
        if "is_valid" not in columns:
            cursor.execute("ALTER TABLE logs ADD COLUMN is_valid INTEGER")
        if "version" not in columns:
            cursor.execute("ALTER TABLE logs ADD COLUMN version TEXT")
        cursor.execute("CREATE TABLE IF NOT EXISTS dialog_resets (user_id TEXT PRIMARY KEY, last_id INTEGER)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_user_id ON logs(user_id)")
        conn.commit()
        conn.close()

    def log_interaction(self, query: str, response: str, source: str = "console",
                        user_id: Optional[str] = None, username: Optional[str] = None,
                        from_cache: bool = False, response_time_ms: Optional[int] = None,
                        is_valid: Optional[bool] = None, version: Optional[str] = None) -> None:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        timestamp = datetime.now().isoformat()
        cursor.execute("""
            INSERT INTO logs (timestamp, user_id, username, source, query, response,
                             from_cache, response_time_ms, is_valid, version)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (timestamp, user_id, username, source, query, response,
              1 if from_cache else 0, response_time_ms,
              1 if is_valid else 0 if is_valid is not None else None, version))
        conn.commit()
        conn.close()

    def get_stats(self) -> dict:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        stats = {
            "total_requests": cursor.execute("SELECT COUNT(*) FROM logs").fetchone()[0],
            "cached_requests": cursor.execute("SELECT COUNT(*) FROM logs WHERE from_cache = 1").fetchone()[0],
            "unique_users": cursor.execute("SELECT COUNT(DISTINCT user_id) FROM logs WHERE user_id IS NOT NULL").fetchone()[0],
            "avg_response_time_ms": int(cursor.execute("SELECT AVG(response_time_ms) FROM logs WHERE response_time_ms IS NOT NULL").fetchone()[0] or 0),
            "invalid_responses": cursor.execute("SELECT COUNT(*) FROM logs WHERE is_valid = 0").fetchone()[0]
        }
        conn.close()
        return stats

    def reset_history(self, user_id: str):
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("""
                INSERT OR REPLACE INTO dialog_resets (user_id, last_id)
                SELECT ?, COALESCE(MAX(id), 0) FROM logs WHERE user_id = ?
            """, (user_id, user_id))

    def get_history(self, user_id: str, limit: int = 20, version: str | None = None) -> list:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            """SELECT query, CASE WHEN is_valid = 1 AND version = ? THEN response END, timestamp
               FROM logs WHERE user_id = ?
               AND id > COALESCE((SELECT last_id FROM dialog_resets WHERE user_id = ?), 0)
               ORDER BY id DESC LIMIT ?""",
            (version, user_id, user_id, limit)
        )
        rows = cursor.fetchall()
        conn.close()
        return rows

    def export_to_csv(self, output_path: str | None = None) -> str:
        """Полный экспорт всех логов. По умолчанию сохраняет в logs/logs_export.csv."""
        LOGS_DIR.mkdir(exist_ok=True)
        path = output_path or str(LOGS_DIR / "logs_export.csv")

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM logs ORDER BY timestamp DESC")
        rows = cursor.fetchall()
        headers = [d[0] for d in cursor.description]
        conn.close()

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)
        return path

    def export_daily_csv(self, for_date=None, output_dir: str | None = None) -> Optional[str]:
        """
        Экспортирует логи за конкретную дату в CSV.
        Файл: logs/logs_YYYY-MM-DD.csv — папка создаётся автоматически,
        если её ещё нет (раньше файл сохранялся прямо в корень проекта).
        """
        out_dir = Path(output_dir) if output_dir else LOGS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        if for_date is None:
            for_date = date.today()
        elif isinstance(for_date, datetime):
            for_date = for_date.date()

        date_str = for_date.isoformat()

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM logs
            WHERE DATE(timestamp) = ?
            ORDER BY timestamp DESC
        """, (date_str,))
        rows = cursor.fetchall()
        headers = [d[0] for d in cursor.description]
        conn.close()

        if not rows:
            return None

        output_path = str(out_dir / f"logs_{date_str}.csv")
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)

        return output_path
