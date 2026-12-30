"""Одна точка принятия, записи и выдачи проверенного ответа."""
import logging
import re
import time

from context_budget import ContextOverflow
from fact_extractor.circumstances import extract_circumstances
from fact_extractor.query_builder import QueryBuilder
from legal_search import codes
from qualification import NO_MATCH, is_case, qualify
from validator import INSUFFICIENT

logger = logging.getLogger(__name__)

TOPIC_RESET_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"^(?:(?:ок(?:ей)?|хорошо|ладно)[\s.,!]+)?давай(?:те)?\s+"
        r"(?:другую|новую)(?:\s+(?:ситуацию|тему|историю))?(?=\s*[:,.!?—–-]|\s*$)",
        r"\bнов(?:ая|ую)\s+ситуац(?:ия|ию|ии)\b",
        r"\bнов(?:ая|ую)\s+тем(?:а|у|е)\b",
        r"\b(?:нов(?:ый|ого)|друг(?:ой|ого))\s+случа(?:й|я)\b",
        r"\b(?:новое|другое)\s+дело\b",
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
    query = query.strip()
    for pattern in TOPIC_RESET_PATTERNS:
        match = pattern.match(query)
        if match:
            rest = query[match.end():].lstrip(" \t\n\r.,:;!?—–-")
            return True, rest
    return False, query


def _questions(query):
    """Разделяем самостоятельные вопросы, сохраняя вводный рассказ с первым вопросом."""
    if query.count("?") < 2:
        return [query]
    parts = []
    start = 0
    for boundary in re.finditer(r"\?\s+(?=(?:(?:а|и)\s+)?(?:как\w*|что|где|когда|кто|кого|"
                                r"сколько|можно|будет|есть|каков\w*|по какой|за что|чем|куда)\b)", query, re.I):
        prefix = query[:boundary.start()]
        if prefix.count("«") != prefix.count("»") or prefix.count('"') % 2:
            continue
        parts.append(query[start:boundary.start() + 1])
        start = boundary.end()
    parts.append(query[start:])
    return parts


class QueryService:
    def __init__(self, rag, cache, db_logger, validator, *, fact_extractor=None, training_logger=None,
                 version_for=None):
        self.rag = rag
        self.cache = cache
        self.logger = db_logger
        self.validator = validator
        self.fact_extractor = fact_extractor
        self.training_logger = training_logger
        self.version_for = version_for

    @property
    def uk_mode(self):
        return getattr(self.rag.index_manager, "require_uk", False) is True

    def _hints(self, user_id, query, observed):
        suggestions = {}
        if self.fact_extractor:
            try:
                extracted = self.fact_extractor.extract(query)
                if isinstance(extracted, dict):
                    suggestions = extracted
            except Exception as exc:
                logger.warning("Поиск без подсказок mT5 (%s)", type(exc).__name__)
        facts = {**suggestions, **observed}
        if facts and self.training_logger:
            self.training_logger.log_extraction(user_id, query, facts)
        return QueryBuilder.build_search_query(facts)

    def _answer_part(self, query, user_id, history):
        try:
            if getattr(self.rag.index_manager, "has_uk", False) is True and codes(query) - {"ук"}:
                return False, "Квалификация доступна только по УК РФ из папки docs."
            observed = extract_circumstances(query)
            if (not history and observed.keys() == {"object_value"} and len(query.split()) <= 5
                    and not re.search(r"\b(?:укра\w*|хищени\w*|краж\w*|перев\w*|получ\w*|наказани\w*)\b|\?",
                                      query, re.I)):
                return False, "Одной суммы для квалификации недостаточно. Что произошло с имуществом?"
            hints = self._hints(user_id, query, observed)
            if self.uk_mode and is_case(query, history):
                return qualify(self.rag.index_manager, self.rag.model_name, self.rag.context,
                               query, history, hints, self.validator)
            raw, fragments = self.rag.generate_response(query, user_id, hints, facts=observed, history=history)
            valid, answer = self.validator.validate(raw, fragments, query, history)
            return valid, answer if valid else INSUFFICIENT
        except ContextOverflow:
            return False, "Вопрос и необходимые нормы не помещаются в контекст модели. Уточните или сократите вопрос."
        except Exception as exc:
            logger.warning("Ошибка при поиске или генерации ответа (%s)", type(exc).__name__)
            return False, "Не удалось выполнить поиск или обработать ответ модели. Повторите запрос чуть позже."

    def answer_query(self, query, user_id, username, source):
        started = time.monotonic()
        reset, query = _extract_topic_reset_query(query)
        if reset:
            self.clear_user_memory(user_id)
            if not query:
                return "Память очищена. Опишите новую ситуацию."

        if self.version_for:
            index = self.rag.index_manager
            try:
                index.refresh()
            except Exception as exc:
                logger.warning("Не удалось обновить документы: %s", exc)
                return "Не удалось обновить документы в docs. Проверьте файлы и повторите вопрос."
            version = self.version_for(index.corpus_version)
            if self.rag.version != version:
                self.rag.version = self.cache.version = version
                self.rag.memory.clear()  # Из журнала вернутся только сообщения пользователя.
        history = self.rag.history_for(user_id, query)
        answer = self.cache.get(query) if not history else None
        from_cache = answer is not None
        valid = True
        if not from_cache:
            questions = [query] if self.uk_mode and is_case(query, history) else _questions(query)
            replies = []
            context = list(history)
            for number, question in enumerate(questions, 1):
                verified, reply = self._answer_part(question, user_id, context)
                replies.append(f"{number}. {reply}" if len(questions) > 1 else reply)
                valid = valid and verified
                context.append({"role": "user", "content": question})
                if verified:
                    context.append({"role": "assistant", "content": reply})
            answer = "\n\n".join(replies)
            if valid and not history and not answer.startswith(NO_MATCH):
                self.cache.set(query, answer)

        self.rag.remember(user_id, query, answer if valid else None)
        self.logger.log_interaction(query=query, response=answer, source=source, user_id=user_id,
                                    username=username, from_cache=from_cache, is_valid=valid,
                                    version=self.rag.version, response_time_ms=int((time.monotonic() - started) * 1000))
        return answer

    def clear_user_memory(self, user_id):
        self.rag.clear_memory(user_id)
        self.logger.reset_history(user_id)
