"""Все проверки работают с временными БД без Telegram, Ollama и рабочего журнала."""
from contextlib import closing, redirect_stdout
import csv
from datetime import date, datetime, timedelta
from io import StringIO
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

with patch("dotenv.load_dotenv"):
    from storage.cache import ResponseCache
    from storage.db_logger import DatabaseLogger
    import show_logs


class LogTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / "configured.db"
        self.exports = root / "exports"
        self.enterContext(patch.object(show_logs, "DB_PATH", self.path))
        self.enterContext(patch("storage.db_logger.LOGS_DIR", self.exports))

    @staticmethod
    def cli(*args):
        with redirect_stdout(StringIO()) as output:
            show_logs.main(args)
        return output.getvalue()

    def test_missing_log_does_not_create_files(self):
        self.assertIn("не найден", self.cli())
        self.assertFalse(self.path.exists())
        self.assertFalse(self.exports.exists())

    def test_recent_and_stats_share_configured_database(self):
        log = DatabaseLogger(self.path)
        self.assertEqual(set(log.get_stats().values()), {0})
        log.log_interaction("Первый", "А", user_id="1", response_time_ms=12, is_valid=False)
        log.log_interaction("Второй", "Б", user_id="1", response_time_ms=0, is_valid=True, from_cache=True)
        log.log_interaction("Третий", "В", user_id="2")
        self.assertEqual(log.get_stats(), dict(total_requests=3, cached_requests=1, unique_users=2,
                                               avg_response_time_ms=6, invalid_responses=1))
        output = self.cli()
        self.assertLess(output.index("Третий"), output.index("Первый"))
        self.assertIn("0 мс", output)
        self.assertNotIn("Второй", self.cli("1"))
        self.assertIn("Всего запросов — 3", self.cli("stats"))

    def test_export_is_limited_to_selected_day(self):
        log = DatabaseLogger(self.path)
        self.assertIn("Сегодня записей нет", self.cli("export"))
        self.assertFalse(self.exports.exists())
        today = date.today()
        yesterday = today - timedelta(days=1)
        log.log_interaction("Вчера", "А")
        log.log_interaction("Сегодня", "Б\nВ")
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("UPDATE logs SET timestamp=? WHERE id=1", (yesterday.isoformat() + "T23:59:59",))
            conn.execute("UPDATE logs SET timestamp=? WHERE id=2", (today.isoformat() + "T00:00:00",))
        path = self.exports / f"logs_{today}.csv"
        self.assertIn(str(path), self.cli("export"))
        with path.open(newline="", encoding="utf-8") as file:
            self.assertEqual([(r["query"], r["response"]) for r in csv.DictReader(file)], [("Сегодня", "Б\nВ")])
        past = log.export_daily_csv(datetime.combine(yesterday, datetime.min.time()))
        self.assertIn("Вчера", Path(past).read_text(encoding="utf-8"))
        self.assertNotIn("Сегодня", Path(past).read_text(encoding="utf-8"))

    def test_cache_expires_on_time_and_prunes_on_restart(self):
        with patch("storage.cache.time.time", return_value=100) as now:
            cache = ResponseCache(self.path, ttl_seconds=10)
            cache.set("старое", "ответ")
            now.return_value = 109
            self.assertEqual(cache.get("старое"), "ответ")
            cache.set("новое", "обновление")
            now.return_value = 110
            self.assertIsNone(cache.get("старое"))
            self.assertEqual(cache.size(), 1)
            cache = ResponseCache(self.path, ttl_seconds=10)
            self.assertEqual(cache.get("новое"), "обновление")
            with closing(sqlite3.connect(self.path)) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0], 1)
