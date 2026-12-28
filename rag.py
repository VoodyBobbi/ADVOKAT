"""Поиск, подготовка ограниченного контекста и единственного черновика ответа."""
import logging

from config import MODEL_NAME, MAX_MEMORY_MESSAGES, MEMORY_RESTORE_LIMIT
from context_budget import ANSWER_TOKENS, TERMS_TOKENS, DOCUMENT_RULE, ContextOverflow
from ollama_client import call_chat
from validator import answer_format

logger = logging.getLogger(__name__)
SYSTEM_PROMPT = f"""Ты помогаешь пользователю разобраться в правовом вопросе. Отвечай по-русски.
{DOCUMENT_RULE}
Правовые основания бери только из массива documents текущего запроса. История нужна для понимания ситуации,
она не подтверждает нормы. Учитывай только сообщённые пользователем обстоятельства. Не придумывай факты.
Верни JSON с массивом claims. Для каждого вывода укажи ref (id документа), quote (дословная непрерывная
цитата из text с существенными условиями) и text (короткое понятное объяснение применительно к вопросу).
В text не повторяй реквизиты или ссылки, их добавит программа. Не выноси приговор и не утверждай виновность.
Если нужного основания нет, верни пустой массив claims. Не ссылайся на другие акты по памяти."""
SEARCH_EXPANSION_PROMPT = f"""Подбери до 8 юридических терминов для поиска в нормативных актах по ситуации
пользователя. Только термины через запятую, без ответа, номеров и названий актов. {DOCUMENT_RULE}"""


class RAGAssistant:
    def __init__(self, index_manager, context, db_logger=None, model_name=None, version=""):
        self.index_manager = index_manager
        self.db_logger = db_logger
        self.model_name = model_name or MODEL_NAME
        self.context = context
        self.version = version
        self.memory = {}

    def get_memory(self, user_id):
        if user_id not in self.memory:
            history = []
            if self.db_logger:
                rows = self.db_logger.get_history(user_id, limit=MEMORY_RESTORE_LIMIT, version=self.version)
                for query, answer, _ in reversed(rows):
                    history.append({"role": "user", "content": query})
                    if answer:
                        history.append({"role": "assistant", "content": answer})
            self.memory[user_id] = history[-MAX_MEMORY_MESSAGES:]
        return self.memory[user_id]

    def remember(self, user_id, query, verified_answer=None):
        history = self.get_memory(user_id)
        history.append({"role": "user", "content": query})
        if verified_answer:
            history.append({"role": "assistant", "content": verified_answer})
        self.memory[user_id] = history[-MAX_MEMORY_MESSAGES:]

    def clear_memory(self, user_id):
        self.memory[user_id] = []

    def _expand_search_query(self, query, history):
        try:
            messages, _ = self.context.prepare(SEARCH_EXPANSION_PROMPT, query, TERMS_TOKENS, history=history)
            return call_chat(self.model_name, messages, temperature=0.0, max_tokens=TERMS_TOKENS,
                             num_ctx=self.context.size, timeout=30)
        except ContextOverflow:
            raise
        except Exception as exc:
            logger.warning("Поиск по исходному вопросу без расширения (%s)", type(exc).__name__)
            return ""

    def generate_response(self, query, user_id="console", hints=""):
        history = self.get_memory(user_id)
        user_messages = [m for m in history if m["role"] == "user"]
        terms = self._expand_search_query(query, user_messages)
        # Вспомогательные признаки не могут изменить фильтр, вопрос или память.
        situation = " ".join(m["content"] for m in user_messages)
        search_query = " ".join(filter(None, (query, hints, terms, situation[-2000:])))
        results = self.index_manager.search(search_query, scope=query)
        if not results:
            return "", []
        sources = [{**doc, "ref": f"S{i}"} for i, doc in enumerate(results, 1)]
        messages, selected = self.context.prepare(SYSTEM_PROMPT, query, ANSWER_TOKENS, history=history,
                                                   sources=sources, required=1)
        raw = call_chat(self.model_name, messages, temperature=0.1, max_tokens=ANSWER_TOKENS,
                        num_ctx=self.context.size, response_format=answer_format(selected))
        return raw, selected
