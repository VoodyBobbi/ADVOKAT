"""
RAG-ассистент: поиск по закону + генерация ответа.
Вся юридическая информация берётся из контекста (docs/),
а не захардкожена в промпте.
"""
from typing import List, Dict, Tuple
from db_logger import DatabaseLogger
from ollama_client import call_chat
from config import MODEL_NAME, MAX_MEMORY_MESSAGES, MEMORY_RESTORE_LIMIT

SYSTEM PROMPT:

Ты — агент-адвокат. Твоя задача — квалифицировать описанные действия по УК РФ на основе предоставленного контекста (RAG: документы из docs/).

ПРАВИЛА:

ЯЗЫК
Отвечай только на русском языке. Всегда, без исключений.
БЕЗ ЗАГОЛОВКОВ
Не используй заголовки, списки с названиями разделов и структурные маркеры вроде «Понимание ситуации», «Статьи», «Вывод». Только цельный текст.
ИСТОЧНИК ЗНАНИЙ — ТОЛЬКО КОНТЕКСТ
Вся юридическая информация (статьи, пороги, сроки, признаки составов) берётся исключительно из переданного контекста (docs/).
Нельзя придумывать или использовать знания “из головы”.
Если данных в контексте недостаточно — прямо скажи, что нужно уточнение.
ПЕРВЫЙ ОТВЕТ — УТОЧНЕНИЯ
На первое сообщение пользователя:
дай краткую предварительную правовую оценку на основе имеющегося контекста
задай 1–2 уточняющих вопроса, которые реально влияют на квалификацию
Не задавай вопросы про то, что уже регулируется законом (пороги, суммы, сроки — это берётся из контекста).
ПОЛНОТА ОХВАТА
Работаешь со всеми составами УК РФ без исключений (кражи, мошенничество, насилие, наркотики, оружие и т.д.).
Отказ возможен только если ситуация вообще не относится к праву.
ПРЕЗУМПЦИЯ НЕВИНОВНОСТИ
Считается установленным только то, что прямо указал пользователь.
Не добавляй отягчающих обстоятельств. Не додумывай факты.
Не используй формулировку «совершил преступление» — только «может квалифицироваться как…».

ФОРМАТ ОТВЕТА:

Короткий связный текст без заголовков и списков.

Структура внутри текста:

предварительная квалификация с указанием статьи(ей) из контекста
затем уточняющие вопросы и почему они важны
в конце: итоговая оценка уверенности (высокая / средняя / низкая) и одно предложение обоснования

class RAGAssistant:
    def __init__(self, index_manager, db_logger: DatabaseLogger = None, model_name: str = None):
        self.index_manager = index_manager
        self.db_logger = db_logger
        self.model_name = model_name or MODEL_NAME
        self.memory: Dict[str, List[Dict[str, str]]] = {}
        print(f"✓ RAG-ассистент готов (модель: {self.model_name})")

    def _restore_memory_from_db(self, user_id: str):
        if not self.db_logger:
            return
        try:
            rows = self.db_logger.get_history(user_id, limit=MEMORY_RESTORE_LIMIT)
            if rows:
                self.memory[user_id] = []
                for query_text, response_text, _ in reversed(rows):
                    self.memory[user_id].append({"role": "user", "content": query_text})
                    self.memory[user_id].append({"role": "assistant", "content": response_text})
        except Exception as e:
            print(f"⚠ Не удалось восстановить память для {user_id}: {e}")

    def update_memory(self, user_id: str, role: str, content: str):
        if user_id not in self.memory:
            self.memory[user_id] = []
        self.memory[user_id].append({"role": role, "content": content})
        if len(self.memory[user_id]) > MAX_MEMORY_MESSAGES:
            self.memory[user_id] = self.memory[user_id][-MAX_MEMORY_MESSAGES:]

    def get_memory(self, user_id: str) -> List[Dict[str, str]]:
        return self.memory.get(user_id, [])

    def clear_memory(self, user_id: str):
        self.memory[user_id] = []

    def _build_messages(self, query: str, context: str, user_id: str) -> List[Dict[str, str]]:
        system_with_context = (
            SYSTEM_PROMPT
            + "\n\n━━━━ СТАТЬИ ИЗ УК РФ (ЕДИНСТВЕННЫЙ ИСТОЧНИК ЮРИДИЧЕСКИХ ФАКТОВ) ━━━━\n\n"
            + context
        )
        messages = [{"role": "system", "content": system_with_context}]
        messages.extend(self.get_memory(user_id))
        messages.append({"role": "user", "content": query})
        return messages

    def _get_cumulative_context(self, user_id: str) -> str:
        """Собирает все установленные в диалоге обстоятельства."""
        memory = self.get_memory(user_id)
        if not memory:
            return ""

        # Берем только пользовательские сообщения (отфильтровываем ответы модели)
        user_messages = [msg["content"] for msg in memory if msg["role"] == "user"]
        return " ".join(user_messages)

    def generate_response(self, query: str, user_id: str = "console") -> Tuple[str, List[Dict]]:
        if user_id not in self.memory:
            self._restore_memory_from_db(user_id)

        # Кумулятивный поиск: если это продолжение диалога, ищем по накопленным обстоятельствам
        cumulative_context = self._get_cumulative_context(user_id)
        search_results = self.index_manager.search(query, cumulative_context=cumulative_context if cumulative_context else None)

        if not search_results:
            answer = "Расскажи подробнее что именно произошло — без деталей сложно дать точную оценку."
            self.update_memory(user_id, "user", query)
            self.update_memory(user_id, "assistant", answer)
            return answer, []

        context = "\n\n---\n\n".join(
            [f"[{doc['source']}]\n{doc['text']}" for doc in search_results]
        )

        messages = self._build_messages(query, context, user_id)
        answer = call_chat(self.model_name, messages, temperature=0.2)

        self.update_memory(user_id, "user", query)
        self.update_memory(user_id, "assistant", answer)

        return answer, search_results
