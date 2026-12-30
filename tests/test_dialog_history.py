"""Выбор предыдущих реплик перед анализом очередной ситуации."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from application.rag import RAGAssistant
from application.service import QueryService
from fact_extractor.dialog import INJURY_QUESTION, PRICE_QUESTION, extract_topic_reset_query
from fact_extractor.semantics import user_fragments
from storage.cache import ResponseCache
from storage.db_logger import DatabaseLogger


class DialogHistoryTests(unittest.TestCase):
    def setUp(self):
        state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.log = DatabaseLogger(state / "logs.db")
        self.cache = ResponseCache(state / "cache.db", version="test")
        self.question = PRICE_QUESTION
        self.qualify = self.enterContext(patch("application.service.qualify", side_effect=self.capture))
        self.restart()

    def capture(self, index, model, context, query, history, hints, validator):
        self.history = list(history)
        return True, self.question

    def restart(self):
        rag = RAGAssistant(Mock(require_uk=True), None, self.log, version="test")
        self.service = QueryService(rag, self.cache, self.log, None)

    def ask(self, query):
        return self.service.answer_query(query, "u", "", "test")

    def test_short_independent_actions_replace_old_facts(self):
        self.question = INJURY_QUESTION
        self.ask("Сосед ударил меня по лицу.")
        self.ask("средняя")
        self.assertEqual(self.history[-1]["content"], INJURY_QUESTION)
        self.question = PRICE_QUESTION
        for story in ("Я подделал паспорт.", "В автобусе украли кошелёк из кармана.",
                      "Я украл собаку у соседа", "У меня украли шапку и машину"):
            with self.subTest(story=story):
                self.ask(story)
                self.assertEqual(self.history, [])
                self.restart()
                history = self.service.rag.history_for("u", "Около 10 тысяч")
                self.assertEqual([m["content"] for m in history], [story, PRICE_QUESTION])

    def test_detail_and_repeat_keep_previous_questions_after_restart(self):
        story = "Я украл собаку у соседа"
        detail = "Ну я взял собаку и утащил её, всё! Она дорогая."
        self.ask(story)
        self.ask(detail)
        self.assertEqual(self.history[0]["content"], story)
        self.restart()
        for reply in ("я же написал", "я её забрал", "Я вызвал полицию.", "Полиция нашла собаку.",
                      "Он сказал, что его не было дома, а свидетелей я не видел.", story.lower() + "!"):
            history = self.service.rag.history_for("u", reply)
            fragments = user_fragments(reply, history)
            self.assertEqual(fragments[0].quote, story)
            self.assertEqual(fragments[-1].question, PRICE_QUESTION)
            self.assertTrue(any("утащил" in f.quote for f in fragments))

    def test_reset_in_active_conversation_and_legacy_log(self):
        self.ask("Меня ударил сосед")
        self.assertIn("новую ситуацию", self.ask("Другую!"))
        self.qualify.assert_called_once()
        self.restart()
        self.assertEqual(self.service.rag.get_memory("u"), [])
        self.assertEqual(extract_topic_reset_query("другую сумку"), (False, "другую сумку"))
        self.assertEqual(extract_topic_reset_query("Давай другую. Пропали вещи."), (True, "Пропали вещи."))
        for query in ("У меня украли телефон", "другую", "Не пришёл перевод"):
            self.log.log_interaction(query, "старый ответ", user_id="u", is_valid=True, version="old")
        self.restart()
        self.assertEqual(self.service.rag.get_memory("u"), [{"role": "user", "content": "Не пришёл перевод"}])
