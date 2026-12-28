"""
Централизованная конфигурация проекта.
Все настраиваемые значения (пути, URL, имена БД) берутся из .env.
Если переменная не задана в .env — используется значение по умолчанию.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

# Telegram
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")

# --- Модели ---
MODEL_NAME = os.getenv("MODEL_NAME", "advokat")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

# --- Адреса ---
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_CHAT_URL = f"{OLLAMA_URL}/api/chat"
OLLAMA_EMBED_URL = OLLAMA_URL

# --- Пути к данным ---
DB_PATH = os.getenv("DB_PATH", str(PROJECT_DIR / "logs.db"))
CACHE_DB_PATH = os.getenv("CACHE_DB_PATH", str(PROJECT_DIR / "cache.db"))
CHROMA_PATH = os.getenv("CHROMA_PATH", str(PROJECT_DIR / "chroma_db"))
DOCS_PATH = os.getenv("DOCS_PATH", str(PROJECT_DIR / "docs"))

# --- Настройки индексации ---
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))

# --- Настройки поиска ---
HYBRID_SEARCH_VECTOR_TOP_K = int(os.getenv("HYBRID_SEARCH_VECTOR_TOP_K", "10"))
HYBRID_SEARCH_BM25_TOP_K = int(os.getenv("HYBRID_SEARCH_BM25_TOP_K", "10"))
RERANK_TOP_K = min(7, max(1, int(os.getenv("RERANK_TOP_K", "7"))))

# --- Настройки кеша и памяти ---
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", str(7 * 24 * 3600)))
MAX_MEMORY_MESSAGES = int(os.getenv("MAX_MEMORY_MESSAGES", "20"))
MEMORY_RESTORE_LIMIT = int(os.getenv("MEMORY_RESTORE_LIMIT", "10"))
