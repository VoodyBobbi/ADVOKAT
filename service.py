"""
Сервисный слой — «мозг» приложения.
"""
import logging
import time
from rag import RAGAssistant
from cache import ResponseCache
from db_logger import DatabaseLogger
from validator import Validator

logger = logging.getLogger(__name__)


class QueryService:
    def __init__(self, rag: RAGAssistant, cache: ResponseCache, logger: DatabaseLogger, validator: Validator):
        self.rag = rag
        self.cache = cache
        self.logger = logger
        self.validator = validator
        print("✓ Сервисный слой готов")

    def answer_query(self, query: str, user_id: str, username: str, source: str) -> str:
        """Основной метод для обработки запроса пользователя."""
        start_time = time.time()

        has_history = bool(self.rag.get_memory(user_id))
        cached_answer = self.cache.get(query) if not has_history else None
        from_cache = cached_answer is not None

        if from_cache:
            answer = cached_answer
            is_valid = True
        else:
            raw_answer, search_results = self.rag.generate_response(query, user_id=user_id)

            context_for_validation = "\n\n---\n\n".join([doc["text"] for doc in search_results])
            self.validator.add_search_context(user_id, context_for_validation)

            is_valid, reason = self.validator.validate(raw_answer, context_for_validation, user_id=user_id)
            if not is_valid:
                # Только логируем — НЕ подменяем ответ. Раньше здесь стояла
                # подстановка SAFE_FALLBACK_ANSWER, из-за которой бот отвечал
                # одной и той же фразой почти на все вопросы.
                logger.warning(f"[{user_id}] Валидатор пометил ответ как подозрительный: {reason}")

            answer = raw_answer
            if not has_history:
                self.cache.set(query, answer)

        response_time_ms = int((time.time() - start_time) * 1000)

        self.logger.log_interaction(
            query=query,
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
