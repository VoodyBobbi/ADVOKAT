"""Временные базы ChromaDB для тестов с локальными файлами."""
from tempfile import TemporaryDirectory
from time import sleep


class ChromaTemporaryDirectory(TemporaryDirectory):
    def cleanup(self):
        # После client.close() Windows может ещё недолго удерживать файл SQLite.
        # Сначала пробуем удалить сразу. Последняя попытка передаёт ошибку тесту.
        for delay in (0.02, 0.04, 0.08, 0.16, 0.32, 0.64):
            try:
                return super().cleanup()
            except PermissionError as exc:
                if getattr(exc, "winerror", None) != 32:
                    raise
                sleep(delay)
        super().cleanup()
