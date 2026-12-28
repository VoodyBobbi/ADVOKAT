"""Одна точка принятия, записи и выдачи проверенного ответа."""
import logging
import re
import time

from context_budget import ContextOverflow
from validator import INSUFFICIENT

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
    def __init__(self, rag, cache, db_logger, validator, *, fact_extractor=None, training_logger=None):
        self.rag = rag
        self.cache = cache
        self.logger = db_logger
        self.validator = validator
        self.fact_extractor = fact_extractor
        self.training_logger = training_logger

    def _hints(self, user_id, query):
        if not self.fact_extractor:
            return ""
        try:
            from fact_extractor.query_builder import QueryBuilder
            facts = self.fact_extractor.extract(query)
            if isinstance(facts, dict) and facts:
                if self.training_logger:
                    self.training_logger.log_extraction(user_id, query, facts)
                return QueryBuilder.build_search_query(facts)
        except Exception as exc:
            logger.warning("Поиск без подсказок mT5 (%s)", type(exc).__name__)
        return ""

    def answer_query(self, query, user_id, username, source):
        started = time.monotonic()
        reset, query = _extract_topic_reset_query(query)
        if reset:
            self.clear_user_memory(user_id)
            if not query:
                return "Память очищена. Опишите новую ситуацию."

        history = self.rag.get_memory(user_id)
        answer = self.cache.get(query) if not history else None
        from_cache = answer is not None
        valid = from_cache
        if not from_cache:
            try:
                raw, fragments = self.rag.generate_response(query, user_id, self._hints(user_id, query))
                valid, answer = self.validator.validate(raw, fragments, query, history)
                if not valid:
                    answer = INSUFFICIENT
            except ContextOverflow:
                answer = "Вопрос и необходимые нормы не помещаются в контекст модели. Уточните или сократите вопрос."
            except Exception as exc:
                logger.warning("Не удалось получить подтверждённый ответ (%s)", type(exc).__name__)
                answer = INSUFFICIENT
            if valid and not history:
                self.cache.set(query, answer)

        self.rag.remember(user_id, query, answer if valid else None)
        self.logger.log_interaction(query=query, response=answer, source=source, user_id=user_id,
                                    username=username, from_cache=from_cache, is_valid=valid,
                                    version=self.rag.version, response_time_ms=int((time.monotonic() - started) * 1000))
        return answer

    def clear_user_memory(self, user_id):
        self.rag.clear_memory(user_id)
        self.logger.reset_history(user_id)

    def get_statistics(self):
        return self.logger.get_stats()
