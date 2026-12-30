"""Локальный просмотр журнала, статистики и выгрузка за сегодня."""
import argparse
from pathlib import Path

from config import DB_PATH
from storage.db_logger import DatabaseLogger


def show_recent(logger: DatabaseLogger, limit: int):
    rows = logger.get_recent(limit)
    if not rows:
        print("Записей пока нет.")
        return
    print(f"Последние обращения ({len(rows)})")
    for timestamp, username, query, response, ms, valid in rows:
        mark = {1: "принят", 0: "отклонён"}.get(valid, "нет проверки")
        print(f"[{timestamp[:16]}] {username or '?'} [{mark}] {ms if ms is not None else '?'} мс")
        print(f"  Вопрос — {query[:100]}{'...' if len(query) > 100 else ''}")
        print(f"  Ответ — {response[:150]}{'...' if len(response) > 150 else ''}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="20", help="число записей, stats или export")
    command = parser.parse_args(argv).command
    if command not in ("stats", "export") and not (command.isdecimal() and 0 < int(command) <= 2**63 - 1):
        parser.error("Укажите положительное число записей, stats или export.")
    if not Path(DB_PATH).is_file():
        print(f"Журнал {DB_PATH} не найден. Запустите бота хотя бы один раз.")
        return
    logger = DatabaseLogger(DB_PATH)
    if command == "stats":
        stats = logger.get_stats()
        print(f"Всего запросов — {stats['total_requests']}")
        print(f"Из кэша — {stats['cached_requests']}")
        print(f"Пользователей — {stats['unique_users']}")
        print(f"Среднее время ответа — {stats['avg_response_time_ms']} мс")
        print(f"Ответов не прошли проверку — {stats['invalid_responses']}")
    elif command == "export":
        path = logger.export_daily_csv()
        print(f"Файл сохранён в {path}" if path else "Сегодня записей нет.")
    else:
        show_recent(logger, int(command))


if __name__ == "__main__":
    main()
