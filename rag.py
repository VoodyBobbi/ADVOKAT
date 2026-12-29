"""Поиск, подготовка ограниченного контекста и единственного черновика ответа."""
import json
import logging
import re

from case_analysis import answer_criteria, assess_case, size_condition, specific_provision
from config import MODEL_NAME, MAX_MEMORY_MESSAGES, MEMORY_RESTORE_LIMIT
from context_budget import ANSWER_TOKENS, TERMS_TOKENS, DOCUMENT_RULE, ContextOverflow
from fact_extractor.circumstances import extract_circumstances
from fact_extractor.dialog import case_facts, standalone_story
from legal_documents import locations, normalize
from legal_provisions import articles, conditions
from legal_search import codes, is_criminal_code, matches_norm, references, source_filter
from ollama_client import call_chat
from validator import answer_format, case_format, case_sentences

logger = logging.getLogger(__name__)
SYSTEM_PROMPT = f"""Ты помогаешь квалифицировать действия по УК РФ. Отвечай кратко по-русски.
{DOCUMENT_RULE}
Описание случая без прямого вопроса — просьба о правовой оценке. Ответь на каждый вопрос самостоятельно.
Сначала квалификация, затем одно короткое основание по фактам. Если факт не установлен,
сформулируй условно («если ...»). Не считай предположение доказанным. Не перечисляй посторонние нормы.
Правовые основания бери только из массива documents текущего запроса. История нужна для понимания ситуации,
она не подтверждает нормы. Учитывай только сообщённые пользователем обстоятельства. Не придумывай факты.
Верни JSON с массивом claims. Для каждого вывода укажи ref (id документа), quote (дословная непрерывная
цитата из text с существенными условиями) и text (короткое понятное объяснение применительно к вопросу).
В text не повторяй реквизиты или ссылки, их добавит программа. Не поручай пользователю проверку норм.
Не выноси приговор и не утверждай виновность.
При квалификации сверь объект, способ, цель, роль каждого лица, последствия, специальные признаки и
примечания. Отсутствие сведений не подтверждает признак. Сумма не определяет способ деяния.
Если нужного основания нет, верни пустой массив
claims. Не ссылайся на другие акты по памяти."""
SEARCH_EXPANSION_PROMPT = (
    "Составь короткий запрос для поиска по предоставленному кодексу. Если человек рассказал "
    "о происшествии, он хочет понять, какое это может быть правонарушение. Учти способ действий и отрицания. "
    "Верни одну строку: наиболее вероятное юридическое название деяния или предмет вопроса, затем через "
    "запятую 2–3 признака языком закона. Не перечисляй наказания, виды ответственности, номера или названия "
    "актов. Не добавляй специальные статусы, обстоятельства и мотивы. Уточнение дополняет прежние факты. "
    + DOCUMENT_RULE
)
CASE_PROMPT = (
    "Ты сопоставляешь описание происшествия и статьи закона. Выбери одну наиболее подходящую норму "
    "по действию и способу его совершения. Не придумывай последствия и виновность. В ref верни id нормы, "
    "а в fact — номер наиболее показательного предложения из рассказа, которое связывает событие с нормой. "
    "Если подходящей статьи нет, верни ref «none». " + DOCUMENT_RULE
)
QUALIFY_PROMPT = f"""Сопоставь пронумерованные фразы человека с диспозициями УК РФ в documents.
Сначала смотри на само действие и его объект. Различай действие, угрозу и результат. Учитывай отрицания.
Не выбирай специальный состав без сведений об особом статусе или связи события со служебными обязанностями.
В ref укажи id наиболее подходящей нормы или none, если совпадений нет. В fact — номер фразы человека
о действии. В element — номер совпавшего признака из text этой нормы, в missing — номер одного
юридически важного признака этой же нормы, о котором ещё нет сведений. В question спроси только об этом
факте простыми словами. Не проси толковать закон. Не переспрашивай сообщённое, не добавляй свои условия.
Если всё существенное для основной квалификации известно, укажи missing 0 и пустую строку в question.
{DOCUMENT_RULE}"""


def _is_case_description(query, history):
    if references(query):
        return False
    if history and re.search(r"\b(?:квалифицировать|квалификация|привлечь|какая статья)\b", query, re.I):
        return True
    if query.rstrip('»". ').endswith("?") or len(query.split()) < 4:
        return False
    return not re.match(r"^(?:как\w*|что|где|когда|кто|сколько|можно|объясни\w*|расскажи\w*|за что)\b", query, re.I)


def _eligible(doc, facts):
    """Поисковое сходство и подсказки моделей не подтверждают особые признаки."""
    law = normalize(doc["meta"]["heading"].splitlines()[-1] + " " + doc.get("excerpt", ""))
    if doc["meta"].get("repealed") or "утратила силу" in law:
        return False
    if "заведомо ложное сообщение об акте терроризма" in law:
        return bool(facts.get("reported_danger"))
    if "заведомо ложный донос" in law or "клевета" in law:
        return facts.get("knowing") is not False
    if "неприкосновенности частной жизни" in law and facts.get("private_secret") is False:
        return False
    if "завладение автомобилем" in law and "без цели хищения" in law:
        return facts.get("temporary_use") is not False
    if "присвоение или растрата" in law and facts.get("entrusted") is False:
        return False
    if "проникновение в жилище" in law and "против воли" in law:
        return facts.get("against_will") is not False
    if "представителя власти" in law:
        return bool(facts.get("official_target") and facts.get("official_duty"))
    if facts.get("person_taken") and "хищение чужого имущества" in law:
        return False
    if "угроза убийством" in law and "основания опасаться" in law:
        return bool(facts.get("threat_to_life"))
    if "причинение смерти" in law and facts.get("threats") and not facts.get("death"):
        return False
    if "мошенничество" in law and "обмана" in law:
        return bool(facts.get("deception") and facts.get("transfer") is not False)
    if "умышленное причинение" in law and "вреда здоровью" in law:
        return facts.get("state_of_mind") != "неосторожно" and facts.get("victim_harm_severity") != "нет"
    if "тайное хищение" in law:
        return not facts.get("taking_denied") and facts.get("visibility") != "видели"
    if "повреждение чужого имущества" in law:
        return facts.get("damage") is True and facts.get("damage_intent") is not False
    return True


def _quoted_point(sources, requested):
    """Модель не должна склеивать заголовок части с несмежным буквенным пунктом."""
    for source in sources:
        meta = source["meta"]
        for start, end, path in locations(meta):
            if not matches_norm(meta, path, requested):
                continue
            quote = source["text"][start:end].strip()
            if not re.match(r"^(?:примечани[ея][.:]|(?:(?:пункт|подпункт|п\.|подп\.)\s+)?"
                            r"(?:[а-яa-z](?:\.\d+)*|\d+(?:\.\d+)*)[.)])", quote, re.I):
                continue
            claim = {"ref": source["ref"], "text": quote, "quote": quote}
            return json.dumps({"claims": [claim]}, ensure_ascii=False), [{**source, "verbatim": True, "path": path}]
    return None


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

    def history_for(self, user_id, query):
        if standalone_story(query):
            return []
        history = self.get_memory(user_id)
        for i in range(len(history) - 1, -1, -1):
            if history[i]["role"] == "user" and standalone_story(history[i]["content"]):
                return history[i:]
        return history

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

    def _match_case(self, query, sources, history, facts):
        # Модель выбирает только номера. Оба текста берём дословно из исходных данных.
        options = []
        criminal = any(is_criminal_code(s["meta"]) for s in sources)
        for doc in sources:
            meta = doc["meta"]
            if not meta.get("article"):
                continue
            quote = doc.get("excerpt")
            if not quote:
                continue
            if criminal and (not is_criminal_code(meta) or not _eligible(doc, facts)):
                continue
            heading = meta["heading"].splitlines()[-1]
            text = "\n".join(f"{i}. {item}" for i, item in enumerate(conditions(quote), 1)) if criminal else quote
            options.append({**doc, "text": text, "meta": {**meta, "label": heading}})
            if len(options) == 5:
                break
        if not options:
            return ("", []) if criminal else None
        sentences = case_sentences(query, history if criminal else ())
        numbered = "\n".join(f"{n}. {s}" for n, s in enumerate(sentences, 1))
        reserve = 320 if criminal else 128
        messages, selected = self.context.prepare(QUALIFY_PROMPT if criminal else CASE_PROMPT, numbered,
                                                   reserve, history=() if criminal else history,
                                                   sources=options, required=1)
        raw = call_chat(self.model_name, messages, temperature=0.0, max_tokens=reserve, num_ctx=self.context.size,
                        response_format=case_format(selected, len(sentences), criminal))
        selected_refs = {s["ref"] for s in selected}
        candidates = [{**s, "qualification": criminal} for s in sources if s["ref"] in selected_refs]
        if criminal:
            # Поиск выбирает статью, а применимые пункты извлекаются из всех её частей.
            lookup = {(a.lead.doc["meta"]["version"], a.lead.doc["meta"]["article"]): a
                      for a in articles(self.index_manager.all_docs, "") if a.lead}
            for candidate in candidates:
                meta = candidate["meta"]
                article = lookup.get((meta["version"], meta["article"]))
                if article and normalize(candidate["excerpt"]) == article.lead.norm:
                    part, detail = specific_provision(article, facts)
                    if part and part is not article.lead:
                        candidate["specific"] = (part, detail, article.lead)
                    else:
                        candidate.update(size_condition(article, facts))
        return raw, candidates

    def generate_response(self, query, user_id="console", hints="", *, facts=None, history=None):
        if history is None:
            history = self.history_for(user_id, query)
        user_messages = [m for m in history if m["role"] == "user"]
        if facts is None:
            facts = extract_circumstances(query)
        observed = case_facts(query, facts, history)
        requested_codes = codes(query)
        if getattr(self.index_manager, "has_uk", False) is True and requested_codes - {"ук"}:
            return "", []
        if not requested_codes - {"ук"}:
            criteria = answer_criteria(self.index_manager.all_docs, query, observed)
            if criteria:
                return criteria
        qualification = not references(query) and not requested_codes - {"ук"} and not re.search(
            r"\b(?:срок\w*|наказани\w*|грозит|штраф\w*|куда|какие документы|определение|процитируй\w*)\b[^?]*\?",
            query, re.I)
        if observed and qualification:
            asked = {m["content"].splitlines()[-1] for m in history
                     if m["role"] == "assistant" and m["content"].endswith("?")}
            assessment = assess_case(self.index_manager.all_docs, query, observed, asked=asked)
            if assessment:
                return assessment
        _, requested = source_filter(query)
        quote_point = (bool(requested.keys() & {"point", "subpoint", "note"})
                       and all(len(values) == 1 for values in requested.values())
                       and re.search(r"\b(?:процитируй\w*|текст|дословно|что (?:написано|говорится|указано|сказано))\b",
                                     query, re.I))
        # Вспомогательные признаки не могут изменить фильтр, вопрос или память.
        situation = " ".join(m["content"] for m in user_messages)
        search_query = " ".join(filter(None, (query, hints, situation[-1500:])))
        has_uk = getattr(self.index_manager, "has_uk", None)
        uk = has_uk is True and not requested_codes - {"ук"}
        case = _is_case_description(query, history) or (uk and qualification and bool(
            re.search(r"\b(?:квалифицир\w*|квалификаци\w*|какая статья|по какой статье|что (?:это|ему) за)\b",
                      query, re.I) or user_messages and len(query.split()) <= 4 or observed.get("events")))
        if case and has_uk is False and not requested_codes - {"ук"}:
            return "", []
        scope = query + " УК РФ" if uk and not requested_codes else query
        terms = "" if quote_point else self._expand_search_query(query, user_messages)
        results = self.index_manager.search(search_query, scope=scope, terms=terms, by_article=case,
                                            evidence=(situation[-1500:] + " " + query).strip())
        if not results:
            logger.info("Поиск не нашёл подходящих фрагментов")
            return "", []
        sources = [{**doc, "ref": f"S{i}"} for i, doc in enumerate(results, 1)]
        if quote_point:
            passage = _quoted_point(sources, requested)
            if passage:
                return passage
        if case and (uk or sources[0]["meta"].get("article")):
            match = self._match_case(query, sources, user_messages, observed)
            if match:
                return match
        messages, selected = self.context.prepare(SYSTEM_PROMPT, query, ANSWER_TOKENS, history=user_messages,
                                                   sources=sources, required=1)
        raw = call_chat(self.model_name, messages, temperature=0.0, max_tokens=ANSWER_TOKENS,
                        num_ctx=self.context.size, response_format=answer_format(selected))
        return raw, selected
