"""
Сервисный слой — «мозг» приложения с интеграцией MT5 Fact Extractor.
"""
import logging
import re
import time
from rag import RAGAssistant
from cache import ResponseCache
from db_logger import DatabaseLogger
from validator import Validator
from fact_extractor.mt5_model import MT5FactExtractor
from fact_extractor.query_builder import QueryBuilder
from fact_extractor.training_logger import TrainingLogger

logger = logging.getLogger(__name__)

TOPIC_RESET_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"\bнов(?:ая|ую)\s+ситуац(?:ия|ию|ии)\b",
        r"\bнов(?:ая|ую)\s+тем(?:а|у|е)\b",
        r"\bнов(?:ый|ого)\s+случа(?:й|я)\b",
        r"\bдруг(?:ая|ую)\s+ситуац(?:ия|ию|ии)\b",
        r"\bдруг(?:ая|ую)\s+тем(?:а|у|е)\b",
        r"\bнач(?:нем|нём|ать)\s+заново\b",
        r"\bс\s+нуля\b",
        r"\bочисти\s+память\b",
        r"\bсбрось\s+память\b",
        r"\bзабудь\s+прошл(?:ое|ую)\b",
        r"\bне\s+связано\s+с\s+прошл",
    ]
]


def _extract_topic_reset_query(query: str) -> tuple[bool, str]:
    for pattern in TOPIC_RESET_PATTERNS:
        match = pattern.search(query)
        if match:
            rest = query[match.end():].strip(" \t\n\r.,:;!?—–-")
            return True, rest
    return False, query


class QueryService:
    def __init__(self, rag: RAGAssistant, cache: ResponseCache, db_logger: DatabaseLogger, validator: Validator):
        self.rag = rag
        self.cache = cache
        self.logger = db_logger
        self.validator = validator

        # ✨ MT5 для извлечения фактов из текста
        try:
            # Сначала пробуем загрузить дообученную модель
            self.fact_extractor = MT5FactExtractor(model_path="models/mt5-finetuned", use_gpu=True)
        except Exception as e:
            logger.warning(f"⚠ Дообученная модель не найдена, используется базовая MT5: {e}")
            self.fact_extractor = MT5FactExtractor(use_gpu=True)

        self.query_builder = QueryBuilder()
        self.training_logger = TrainingLogger()

        print("✓ Сервисный слой готов (с MT5 Fact Extractor)")

    def answer_query(self, query: str, user_id: str, username: str, source: str) -> str:
        """Основной метод для обработки запроса пользователя."""
        start_time = time.time()
        original_query = query

        reset_requested, query = _extract_topic_reset_query(query)
        if reset_requested:
            self.clear_user_memory(user_id)
            if not query:
                answer = "Память очищена. Опишите новую ситуацию."
                self.logger.log_interaction(
                    query=original_query,
                    response=answer,
                    source=source,
                    user_id=user_id,
                    username=username,
                    from_cache=False,
                    response_time_ms=int((time.time() - start_time) * 1000),
                    is_valid=True
                )
                return answer

        # ✨ НОВОЕ: Извлекаем факты через MT5
        extracted_facts = self.fact_extractor.extract(original_query)

        if extracted_facts:
            # Логируем для обучения модели
            self.training_logger.log_extraction(user_id, original_query, extracted_facts)
            # Строим оптимальный поисковый запрос из фактов
            search_query = self.query_builder.build_search_query(extracted_facts)
            logger.info(f"🔍 MT5 факты извлечены, поисковый запрос: {search_query}")
        else:
            # Fallback к оригинальному запросу если MT5 не сработала
            search_query = original_query
            logger.warning(f"⚠ MT5 не смогла извлечь факты, используется оригинальный запрос")

        has_history = bool(self.rag.get_memory(user_id))
        cached_answer = self.cache.get(query) if not has_history else None
        from_cache = cached_answer is not None

        if from_cache:
            answer = cached_answer
            is_valid = True
        else:
            raw_answer, search_results = self.rag.generate_response(search_query, user_id=user_id)

            context_for_validation = "\n\n---\n\n".join([doc["text"] for doc in search_results])
            self.validator.add_search_context(user_id, context_for_validation)

            is_valid, reason = self.validator.validate(raw_answer, context_for_validation, user_id=user_id)
            if not is_valid:
                logger.warning(f"[{user_id}] Валидатор пометил ответ как подозрительный: {reason}")

            answer = raw_answer
            if not has_history:
                self.cache.set(query, answer)

        response_time_ms = int((time.time() - start_time) * 1000)

        self.logger.log_interaction(
            query=original_query,
            response=answer,
            source=source,
            user_id=user_id,
            username=username,
            from_cache=from_cache,
            response_time_ms=response_time_ms,
            is_valid=is_valid
        )

        return answer

    def clear_user_memory(self, user_id: str):
        self.rag.clear_memory(user_id)
        self.validator.clear_user_context(user_id)

    def get_statistics(self) -> dict:
        return self.logger.get_stats()
