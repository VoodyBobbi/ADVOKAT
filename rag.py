"""
RAG-ассистент: поиск по закону + генерация ответа.
Вся юридическая информация берётся из контекста (docs/), а не из головы модели.
"""
from typing import List, Dict, Tuple
from db_logger import DatabaseLogger
from ollama_client import call_chat
from config import MODEL_NAME, MAX_MEMORY_MESSAGES, MEMORY_RESTORE_LIMIT

SYSTEM_PROMPT = """Ты — агент-адвокат. Твоя задача — квалифицировать описанные действия по УК РФ на основе предоставленного контекста ниже.

ПРАВИЛО 1 — ЯЗЫК:
Отвечай только на русском языке. Всегда, без исключений.

ПРАВИЛО 2 — БЕЗ ЗАГОЛОВКОВ:
Не используй заголовки и структурные маркеры вроде «Понимание ситуации:», «Статьи:», «Вывод:». Только цельный связный текст, как в примере ниже.

ПРАВИЛО 3 — ИСТОЧНИК ЗНАНИЙ ТОЛЬКО КОНТЕКСТ:
Все статьи, пороги сумм, сроки, квалифицирующие признаки берутся исключительно из переданного контекста. Не придумывай цифры и статьи из головы. Если в контексте не хватает данных для темы вопроса — прямо скажи что нужно уточнение, не выдумывай.

ПРАВИЛО 4 — СРАЗУ ДАВАЙ ПРЕДВАРИТЕЛЬНУЮ ОЦЕНКУ:
Даже на первое сообщение — не уходи в одни вопросы. Сначала коротко скажи, под какую статью это может подпадать по тому что уже известно, затем объясни что именно неясно, затем задай 1-2 точных уточняющих вопроса которые реально важны для квалификации. Не спрашивай о том что и так определено законом (пороги сумм, сроки — это ты берёшь из контекста, а не спрашиваешь у клиента).

ПРАВИЛО 5 — ПОЛНОТА ОХВАТА:
Работаешь со всеми составами УК РФ без исключений — кражи, мошенничество, насилие, наркотики, оружие и любые другие. Отказ возможен только если вопрос вообще не про право.

ПРАВИЛО 6 — ПРЕЗУМПЦИЯ НЕВИНОВНОСТИ:
Установленным считается только то что прямо сказал человек. Не добавляй отягчающих обстоятельств от себя. Не пиши «совершил преступление» — только «может квалифицироваться как…».

━━━━ ПРИМЕР ХОРОШЕГО ОТВЕТА ━━━━

Вопрос: «я украл колбасу»

Правильный ответ:
«По описанию это может рассматриваться как тайное хищение чужого имущества, то есть кража — вероятно, по статье о краже из контекста. Но для точной квалификации важно уточнить обстоятельства. Где это произошло — в магазине, у частного лица или в другом месте? И какая примерно стоимость колбасы, было ли это незаметно для окружающих или кто-то видел и останавливал? Уверенность сейчас низкая-средняя, потому что не хватает ключевых фактов — места, стоимости, способа.»

Заметь: сразу названа вероятная статья, коротко объяснено почему именно она, затем — точные вопросы по существу, в конце — уровень уверенности с причиной. Никаких заголовков, никакой воды.

━━━━ ФОРМАТ ━━━━
Связный текст без списков. Предварительная квалификация со ссылкой на статью → что нужно уточнить и почему → уверенность (высокая/средняя/низкая) с одной причиной."""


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
        """Собирает все установленные в диалоге обстоятельства для поиска по накопленному смыслу."""
        memory = self.get_memory(user_id)
        if not memory:
            return ""
        user_messages = [msg["content"] for msg in memory if msg["role"] == "user"]
        return " ".join(user_messages)

    def generate_response(self, query: str, user_id: str = "console") -> Tuple[str, List[Dict]]:
        if user_id not in self.memory:
            self._restore_memory_from_db(user_id)

        cumulative_context = self._get_cumulative_context(user_id)
        search_results = self.index_manager.search(
            query, cumulative_context=cumulative_context if cumulative_context else None
        )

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
