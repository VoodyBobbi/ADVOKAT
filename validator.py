"""
Валидатор: диагностика возможных галлюцинаций статей.
НЕ БЛОКИРУЕТ ответы — только помечает подозрительные для последующего анализа.
Раньше блокировал и подставлял общую заглушку, из-за чего почти все
ответы заменялись одной и той же фразой-заглушкой (11 из 19 в реальных
логах). Причина ложных срабатываний — посимвольное чанкование иногда
отрывало номер статьи от её текста. Чанкование исправлено (по статьям),
но блокировку всё равно оставляем выключенной: диагностика полезнее слепого
доверия регулярке, а полное блокирование разговора — хуже редкой неточности.
"""
import logging
import re
from typing import List, Tuple, Dict
from config import VALIDATOR_CONTEXT_LIMIT

logger = logging.getLogger(__name__)


class Validator:
    def __init__(self):
        self.dialogue_contexts: Dict[str, List[str]] = {}
        logger.info("Валидатор готов (режим: только диагностика, не блокирует)")

    def _extract_articles(self, text: str) -> List[str]:
        return re.findall(r'ст(?:атья)?\.?\s*(\d+(?:\.\d+)?)', text, re.IGNORECASE)

    def add_search_context(self, user_id: str, context: str) -> None:
        if user_id not in self.dialogue_contexts:
            self.dialogue_contexts[user_id] = []
        if context.strip():
            self.dialogue_contexts[user_id].append(context)
            self.dialogue_contexts[user_id] = self.dialogue_contexts[user_id][-VALIDATOR_CONTEXT_LIMIT:]

    def clear_user_context(self, user_id: str) -> None:
        if user_id in self.dialogue_contexts:
            self.dialogue_contexts[user_id] = []

    def validate(self, response: str, current_context: str, user_id: str = None) -> Tuple[bool, str]:
        """
        Возвращает (is_valid, reason) — reason всегда заполняется если
        is_valid=False, чтобы можно было анализировать логи и понимать
        реальную ли это галлюцинация или ложное срабатывание регулярки.
        Результат используется ТОЛЬКО для логирования (см. service.py),
        сам ответ никогда не подменяется.
        """
        if not current_context.strip():
            return True, ""

        response_articles = self._extract_articles(response)
        if not response_articles:
            return True, ""

        all_contexts = current_context
        if user_id and user_id in self.dialogue_contexts:
            all_contexts += "\n\n" + "\n\n".join(self.dialogue_contexts[user_id])

        all_articles = self._extract_articles(all_contexts)
        if not all_articles:
            return False, "В ответе есть статьи, но в контексте не найдено ни одной"

        fake = [a for a in response_articles if a not in all_articles]
        if fake:
            return False, f"Возможные галлюцинации: ст. {', '.join(fake)}"

        return True, ""
