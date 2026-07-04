"""
Training Logger - логирует пары (текст → факты), которые реально
извлекла модель во время работы бота.

v4: убраны validate_sample() / get_unvalidated_samples() / export_for_training().
Эти функции реализовывали идею "кто-то потом проверит и подтвердит записи
из живых диалогов" — но это никто не будет делать, и они никак не были
подключены к интерфейсу бота. Обучение теперь идёт не из этой базы, а из
.jsonl файлов в training_data/ (см. fact_extractor/training.py).

log_extraction() оставлен: это просто лог того, что модель извлекла из
реальных сообщений — полезно для отладки и чтобы видеть, часто ли MT5
вообще выдаёт валидный JSON, но напрямую в обучение это больше не идёт.
"""

import json
import sqlite3
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)

TRAINING_DIR = Path("training_data")


class TrainingLogger:
    """Логирует пары (текст → факты), извлечённые моделью в проде."""

    def __init__(self, db_path: str = None):
        self.db_path = Path(db_path or TRAINING_DIR / "training.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Инициализирует базу данных для лога извлечений."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS training_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                user_id TEXT,
                raw_text TEXT NOT NULL,
                extracted_facts TEXT NOT NULL,
                confidence REAL DEFAULT 0.0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """
        )
        conn.commit()
        conn.close()

    def log_extraction(
        self, user_id: str, raw_text: str, facts: Dict, confidence: float = 0.0
    ):
        """Логирует извлечение фактов (для отладки/статистики, не для обучения)."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO training_samples
                (timestamp, user_id, raw_text, extracted_facts, confidence)
                VALUES (?, ?, ?, ?, ?)
            """,
                (
                    datetime.now().isoformat(),
                    user_id,
                    raw_text,
                    json.dumps(facts, ensure_ascii=False),
                    confidence,
                ),
            )
            conn.commit()
            conn.close()
            logger.debug(f"✓ Извлечение логировано: {raw_text[:50]}")
        except Exception as e:
            logger.error(f"❌ Ошибка логирования: {e}")

    def get_stats(self) -> Dict:
        """Сколько всего извлечений залогировано (просто счётчик, не критерий обучения)."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            total = cursor.execute(
                "SELECT COUNT(*) FROM training_samples"
            ).fetchone()[0]
            conn.close()

            return {"total_extractions_logged": total}
        except Exception as e:
            logger.error(f"❌ Ошибка получения статистики: {e}")
            return {"total_extractions_logged": 0}
