"""Настройки из окружения и проектного .env. Относительные пути задаются от корня проекта."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")


def _path(name: str, default: str | Path) -> Path:
    return PROJECT_DIR / Path(os.getenv(name) or default).expanduser()


def _integer(name: str, default: int, minimum: int = 1) -> int:
    try:
        value = int(os.getenv(name, str(default)))
        if value >= minimum:
            return value
    except ValueError:
        pass
    raise ValueError(f"{name} должно быть целым числом не меньше {minimum}.")


TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
BUNDLED_MODEL = "advokat"
MODEL_NAME = os.getenv("MODEL_NAME", BUNDLED_MODEL)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")

# Данные бота и необязательной mT5
DB_PATH = _path("DB_PATH", "logs.db")
CACHE_DB_PATH = _path("CACHE_DB_PATH", "cache.db")
CHROMA_PATH = _path("CHROMA_PATH", "chroma_db")
DOCS_PATH = _path("DOCS_PATH", "docs")
LOGS_DIR = _path("LOGS_DIR", "logs")
TRAINING_DIR = _path("TRAINING_DIR", "training_data")
TRAINING_DB_PATH = _path("TRAINING_DB_PATH", TRAINING_DIR / "training.db")
MT5_MODEL_DIR = _path("MT5_MODEL_DIR", "models/mt5-finetuned")

# Индексация и поиск
EMBED_BATCH_SIZE = _integer("EMBED_BATCH_SIZE", 16)
HYBRID_SEARCH_VECTOR_TOP_K = _integer("HYBRID_SEARCH_VECTOR_TOP_K", 10)
HYBRID_SEARCH_BM25_TOP_K = _integer("HYBRID_SEARCH_BM25_TOP_K", 10)
RERANK_TOP_K = min(7, _integer("RERANK_TOP_K", 7))

CACHE_TTL_SECONDS = _integer("CACHE_TTL_SECONDS", 7 * 24 * 3600, minimum=0)
MAX_MEMORY_MESSAGES = _integer("MAX_MEMORY_MESSAGES", 20)
MEMORY_RESTORE_LIMIT = _integer("MEMORY_RESTORE_LIMIT", 10, minimum=0)
