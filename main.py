"""Сначала согласовать модель и индекс. Только потом принимать сообщения."""
import hashlib
import logging

from cache import ResponseCache
from config import MODEL_NAME, PROJECT_DIR
from db_logger import DatabaseLogger
from document_index_manager import DocumentIndexManager
from ollama_client import discover_context, ensure_advokat_model
from rag import CASE_PROMPT, QUALIFY_PROMPT, RAGAssistant, SEARCH_EXPANSION_PROMPT, SYSTEM_PROMPT
from service import QueryService
from validator import CHECK_CASE, CHECK_SYSTEM, INDEPENDENT_CHECK, Validator
from fact_extractor.semantics import SCENE_PROMPT
from qualification import ALIGN, COMPARE, EXAMINE

logger = logging.getLogger(__name__)

# При изменении правил прежняя квалификация не должна возвращаться из кэша и журнала.
QUALIFICATION_VERSION = "6"


def initialize_system() -> QueryService:
    digest = ensure_advokat_model()
    context = discover_context()
    logger.info("Окно модели %s — %d токенов", MODEL_NAME, context.size)
    index = DocumentIndexManager(require_uk=True)
    try:
        index.add_documents()
    except Exception:
        index.close()
        raise
    def version_for(corpus_version):
        return hashlib.sha256(":".join((
            corpus_version, QUALIFICATION_VERSION, MODEL_NAME, digest, SYSTEM_PROMPT, SEARCH_EXPANSION_PROMPT,
            CASE_PROMPT, QUALIFY_PROMPT,
            CHECK_CASE, CHECK_SYSTEM, SCENE_PROMPT, COMPARE, EXAMINE, ALIGN, INDEPENDENT_CHECK,
        )).encode()).hexdigest()

    version = version_for(index.corpus_version)
    database = DatabaseLogger()
    rag = RAGAssistant(index, context, db_logger=database, version=version)
    from fact_extractor import MT5FactExtractor, TrainingLogger
    training = TrainingLogger(PROJECT_DIR / "training_data/training.db")
    extractor = None
    model_dir = PROJECT_DIR / "models/mt5-finetuned"
    if model_dir.is_dir():
        try:
            extractor = MT5FactExtractor(model_path=str(model_dir), use_gpu=True)
        except Exception as exc:
            logger.warning("Дополнительные подсказки mT5 недоступны (%s)", type(exc).__name__)
    return QueryService(rag, ResponseCache(version=version), database, Validator(context),
                        fact_extractor=extractor, training_logger=training, version_for=version_for)
