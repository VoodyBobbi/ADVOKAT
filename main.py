"""Сначала согласовать модель и индекс. Только потом принимать сообщения."""
import hashlib
import logging

from cache import ResponseCache
from config import MODEL_NAME, PROJECT_DIR
from db_logger import DatabaseLogger
from document_index_manager import DocumentIndexManager
from ollama_client import discover_context, ensure_advokat_model
from rag import RAGAssistant, SYSTEM_PROMPT
from service import QueryService
from validator import Validator

logger = logging.getLogger(__name__)


def initialize_system() -> QueryService:
    digest = ensure_advokat_model()
    context = discover_context()
    logger.info("Окно модели %s — %d токенов", MODEL_NAME, context.size)
    index = DocumentIndexManager()
    try:
        index.add_documents()
    except Exception:
        index.close()
        raise
    version = hashlib.sha256(
        f"{index.corpus_version}:{MODEL_NAME}:{digest}:{SYSTEM_PROMPT}".encode()
    ).hexdigest()
    database = DatabaseLogger()
    rag = RAGAssistant(index, context, db_logger=database, version=version)
    extractor = training = None
    try:
        from fact_extractor import MT5FactExtractor, TrainingLogger
        model_dir = PROJECT_DIR / "models/mt5-finetuned"
        try:
            extractor = MT5FactExtractor(model_path=str(model_dir), use_gpu=True)
        except Exception:
            if not model_dir.is_dir():
                raise
            logger.warning("Локальная версия mT5 недоступна, загружаю базовую")
            extractor = MT5FactExtractor(use_gpu=True)
        training = TrainingLogger(PROJECT_DIR / "training_data/training.db")
    except Exception as exc:
        logger.warning("mT5 недоступна. Поиск по исходному вопросу (%s)", type(exc).__name__)
    return QueryService(rag, ResponseCache(version=version), database, Validator(context),
                        fact_extractor=extractor, training_logger=training)
