"""Подготовка моделей, индекса и хранилищ перед приёмом сообщений."""
import hashlib
import logging

from application.rag import CASE_PROMPT, QUALIFY_PROMPT, RAGAssistant, SEARCH_EXPANSION_PROMPT, SYSTEM_PROMPT
from application.service import QueryService
from application.validator import CHECK_CASE, CHECK_SYSTEM, INDEPENDENT_CHECK, Validator
from config import MODEL_NAME, MT5_MODEL_DIR, TRAINING_DB_PATH
from fact_extractor import MT5FactExtractor
from fact_extractor.semantics import SCENE_PROMPT
from llm.ollama_client import discover_context, ensure_model
from qualification.engine import ALIGN, COMPARE, EXAMINE
from search.index import DocumentIndexManager
from storage.cache import ResponseCache
from storage.db_logger import DatabaseLogger
from storage.training_logger import TrainingLogger

logger = logging.getLogger(__name__)

# При изменении правил прежняя квалификация не должна возвращаться из кэша и журнала.
QUALIFICATION_VERSION = "7"


def _load_extractor():
    if MT5_MODEL_DIR.is_dir():
        try:
            return MT5FactExtractor(MT5_MODEL_DIR)
        except Exception as exc:
            logger.warning("Дополнительные подсказки mT5 недоступны (%s)", type(exc).__name__)
    return None


def initialize_system() -> QueryService:
    digest = ensure_model()
    context = discover_context()
    logger.info("Окно модели %s — %d токенов", MODEL_NAME, context.size)

    def version_for(corpus_version):
        return hashlib.sha256(":".join((
            corpus_version, QUALIFICATION_VERSION, MODEL_NAME, digest, SYSTEM_PROMPT, SEARCH_EXPANSION_PROMPT,
            CASE_PROMPT, QUALIFY_PROMPT,
            CHECK_CASE, CHECK_SYSTEM, SCENE_PROMPT, COMPARE, EXAMINE, ALIGN, INDEPENDENT_CHECK,
        )).encode()).hexdigest()

    index = DocumentIndexManager(require_uk=True)
    try:
        index.add_documents()
        version = version_for(index.corpus_version)
        database = DatabaseLogger()
        rag = RAGAssistant(index, context, db_logger=database, version=version)
        return QueryService(
            rag, ResponseCache(version=version), database, Validator(context),
            fact_extractor=_load_extractor(), training_logger=TrainingLogger(TRAINING_DB_PATH),
            version_for=version_for,
        )
    except Exception:
        index.close()
        raise
