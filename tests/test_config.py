"""Настройки запуска без чтения рабочего .env и создания файлов бота."""
from contextlib import chdir
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def settings(**values):
    with patch.dict(os.environ, values, clear=True), patch("dotenv.load_dotenv"):
        return runpy.run_path(str(ROOT / "config.py"))


class PathTests(unittest.TestCase):
    def test_relative_paths_do_not_depend_on_working_directory(self):
        with tempfile.TemporaryDirectory() as working_dir, chdir(working_dir):
            config = settings(DB_PATH="data/logs.db", TRAINING_DIR="examples", MT5_MODEL_DIR="models/test")
        self.assertEqual(config["DB_PATH"], ROOT / "data/logs.db")
        self.assertEqual(config["TRAINING_DB_PATH"], ROOT / "examples/training.db")
        self.assertEqual(config["MT5_MODEL_DIR"], ROOT / "models/test")
        self.assertEqual(config["CHROMA_PATH"], ROOT / "chroma_db")

    def test_explicit_training_database_takes_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "separate.db"
            config = settings(TRAINING_DIR="data", TRAINING_DB_PATH=str(db))
            self.assertEqual(config["TRAINING_DB_PATH"], db)
            self.assertFalse(db.exists())

    def test_invalid_batch_or_memory_limit_names_the_setting(self):
        for key, value in (("EMBED_BATCH_SIZE", "0"), ("MAX_MEMORY_MESSAGES", "-1"),
                           ("HYBRID_SEARCH_VECTOR_TOP_K", "many")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                settings(**{key: value})
