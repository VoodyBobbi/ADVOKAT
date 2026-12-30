"""Диагностический журнал извлечённых фактов. Обучение использует только файлы JSONL."""

from contextlib import closing
from datetime import datetime
import json
import logging
from pathlib import Path
import sqlite3

logger = logging.getLogger(__name__)


class TrainingLogger:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS training_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    user_id TEXT,
                    raw_text TEXT NOT NULL,
                    extracted_facts TEXT NOT NULL
                )
            """)

    def log_extraction(self, user_id: str, raw_text: str, facts: dict) -> None:
        try:
            with closing(sqlite3.connect(self.db_path)) as conn, conn:
                conn.execute("""
                    INSERT INTO training_samples (timestamp, user_id, raw_text, extracted_facts)
                    VALUES (?, ?, ?, ?)
                """, (datetime.now().isoformat(), user_id, raw_text, json.dumps(facts, ensure_ascii=False)))
        except (sqlite3.Error, TypeError, ValueError) as exc:
            logger.warning("Не удалось записать извлечённые факты (%s)", type(exc).__name__)
