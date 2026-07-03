"""
Централизованная конфигурация проекта.
Все настраиваемые значения (пути, URL, имена БД) берутся из .env.
Если переменная не задана в .env — используется значение по умолчанию.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# Telegram
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")

# --- Модели ---
MODEL_NAME = os.getenv("MODEL_NAME", "advokat")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

# --- Адреса ---
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_CHAT_URL = f"{OLLAMA_URL}/api/chat"
OLLAMA_EMBED_URL = OLLAMA_URL

# --- Пути к данным ---
DB_PATH = os.getenv("DB_PATH", "logs.db")
CACHE_DB_PATH = os.getenv("CACHE_DB_PATH", "cache.db")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
DOCS_PATH = os.getenv("DOCS_PATH", "docs")

# --- Настройки индексации ---
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))

# --- Настройки поиска ---
HYBRID_SEARCH_VECTOR_TOP_K = int(os.getenv("HYBRID_SEARCH_VECTOR_TOP_K", "10"))
HYBRID_SEARCH_BM25_TOP_K = int(os.getenv("HYBRID_SEARCH_BM25_TOP_K", "10"))
# Сколько статей в итоге попадёт в контекст модели.
# Увеличено с 5 до 7 — при двухшаговом поиске (см. rag.py) часто находятся
# сразу несколько смежных по смыслу статей (например и кража, и грабёж) —
# больше слотов даёт модели возможность явно сравнить их между собой.
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "7"))

# --- Настройки кеша и памяти ---
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", str(7 * 24 * 3600)))
MAX_MEMORY_MESSAGES = int(os.getenv("MAX_MEMORY_MESSAGES", "20"))
MEMORY_RESTORE_LIMIT = int(os.getenv("MEMORY_RESTORE_LIMIT", "10"))
VALIDATOR_CONTEXT_LIMIT = int(os.getenv("VALIDATOR_CONTEXT_LIMIT", "6"))
