import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.chroma_temp import ChromaTemporaryDirectory


class ChromaCleanupTests(unittest.TestCase):
    def test_unlocked_directory_is_removed_immediately(self):
        with patch("tests.chroma_temp.sleep") as wait:
            with ChromaTemporaryDirectory() as directory:
                root = Path(directory)
                (root / "chroma.sqlite3").touch()
            wait.assert_not_called()
            self.assertFalse(root.exists())

    @unittest.skipUnless(os.name == "nt", "Проверка блокировки открытого файла Windows")
    def test_windows_lock_released_after_first_attempt(self):
        with patch("tests.chroma_temp.sleep") as wait:
            with ChromaTemporaryDirectory() as directory:
                root = Path(directory)
                db = root / "index" / "chroma.sqlite3"
                db.parent.mkdir()
                handle = self.enterContext(db.open("wb"))
                wait.side_effect = lambda delay: handle.close()
            wait.assert_called_once()
            self.assertFalse(root.exists())

    def test_persistent_lock_is_reported(self):
        temp = ChromaTemporaryDirectory()
        self.addCleanup(temp.cleanup)
        locked = PermissionError("Файл занят")
        locked.winerror = 32
        with patch.object(TemporaryDirectory, "cleanup", side_effect=locked) as cleanup, \
                patch("tests.chroma_temp.sleep") as wait, self.assertRaises(PermissionError):
            temp.cleanup()
        self.assertGreater(wait.call_count, 0)
        self.assertEqual(cleanup.call_count, wait.call_count + 1)
        self.assertLessEqual(sum(call.args[0] for call in wait.call_args_list), 2)

    def test_unrelated_permission_error_is_not_retried(self):
        temp = ChromaTemporaryDirectory()
        self.addCleanup(temp.cleanup)
        denied = PermissionError("Нет доступа")
        denied.winerror = 5
        with patch.object(TemporaryDirectory, "cleanup", side_effect=denied) as cleanup, \
                patch("tests.chroma_temp.sleep") as wait, self.assertRaises(PermissionError):
            temp.cleanup()
        cleanup.assert_called_once()
        wait.assert_not_called()
