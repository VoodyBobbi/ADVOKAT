"""
Валидатор: проверка на галлюцинации статей с поддержкой истории диалога.
Проверяет статьи не только против текущего контекста, но и против всех контекстов в диалоге.
"""
import re
from typing import List, Tuple, Dict

# Дружеский запасной ответ — используется только если ответ не прошёл проверку
SAFE_FALLBACK_ANSWER = (
    "Расскажи подробнее — что именно случилось и при каких обстоятельствах? "
    "Это поможет дать точную оценку."
)


class Validator:
    def __init__(self, model_name: str = None):
        # Накапливаем контексты из всех поисков в диалоге
        self.dialogue_contexts: Dict[str, List[str]] = {}
        print("✓ Валидатор готов")

    def _extract_articles(self, text: str) -> List[str]:
        return re.findall(r'ст(?:атья)?\.?\s*(\d+(?:\.\d+)?)', text, re.IGNORECASE)

    def add_search_context(self, user_id: str, context: str) -> None:
        """Добавляет контекст поиска в историю диалога пользователя."""
        if user_id not in self.dialogue_contexts:
            self.dialogue_contexts[user_id] = []
        if context.strip():
            self.dialogue_contexts[user_id].append(context)

    def clear_user_context(self, user_id: str) -> None:
        """Очищает накопленные контексты при новом диалоге."""
        if user_id in self.dialogue_contexts:
            self.dialogue_contexts[user_id] = []

    def validate(self, response: str, current_context: str, user_id: str = None) -> Tuple[bool, str]:
        """
        Проверяет что все статьи в ответе есть в контексте.
        Защита от галлюцинаций с поддержкой истории диалога.

        Args:
            response: Ответ модели
            current_context: Контекст из текущего поиска
            user_id: ID пользователя для проверки в истории диалога
        """
        if not current_context.strip():
            return True, ""

        response_articles = self._extract_articles(response)
        if not response_articles:
            return True, ""

        # Собираем все контексты: текущий + из истории диалога
        all_contexts = current_context
        if user_id and user_id in self.dialogue_contexts:
            all_contexts += "\n\n" + "\n\n".join(self.dialogue_contexts[user_id])

        all_articles = self._extract_articles(all_contexts)
        if not all_articles:
            return False, "В ответе есть статьи, которых нет в контексте"

        # Проверяем что все статьи из ответа есть в найденных контекстах
        fake = [a for a in response_articles if a not in all_articles]
        if fake:
            return False, f"Возможные галлюцинации: ст. {', '.join(fake)}"

        return True, ""
