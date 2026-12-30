"""Проверка местного УК и модели Ollama без Telegram и рабочих журналов."""
from pathlib import Path
import tempfile
import unittest

from application.rag import RAGAssistant
from application.service import QueryService
from application.validator import Validator
from config import DOCS_PATH
from llm.ollama_client import discover_context, ensure_model
from search.index import DocumentIndexManager
from storage.cache import ResponseCache
from storage.db_logger import DatabaseLogger
from tests.chroma_temp import ChromaTemporaryDirectory
from tests.test_engine import FAMILY
from tests.test_qualification import COURTYARD, SHOP


class LocalCodeTest(unittest.TestCase):
    def test_followups(self):
        ensure_model()
        with ChromaTemporaryDirectory() as index_dir, tempfile.TemporaryDirectory() as state:
            index = DocumentIndexManager(docs_path=DOCS_PATH, chroma_path=index_dir, require_uk=True)
            try:
                index.add_documents()
                self.assertTrue(index.has_uk, "Для этой проверки нужен полный УК РФ в docs")
                context = discover_context()
                logs = DatabaseLogger(Path(state) / "logs.db")
                rag = RAGAssistant(index, context, logs, version=index.corpus_version)
                cache = ResponseCache(Path(state) / "cache.db", version=index.corpus_version)
                bot = QueryService(rag, cache, logs, Validator(context))

                def ask(text):
                    answer = bot.answer_query(text, "test", "test", "test")
                    print(text, answer, sep="\n", flush=True)
                    self.assertLessEqual(answer.count("?"), 1)
                    return answer

                self.assertIn("ст. 158", ask(SHOP))
                price = ask("Товар больше 5000 стоит")
                self.assertIn("примечаний к ст. 158", price)
                self.assertNotIn("ст. 159", price)
                fight = ask(COURTYARD)
                for wanted in ("ст. 112", "ст. 115", "заключении эксперта"):
                    self.assertIn(wanted, fight)
                for excluded in ("ст. 318", "ст. 158", "ст. 167"):
                    self.assertNotIn(excluded, fight)
                medium = ask("Эксперт установил вред здоровью средней тяжести.")
                self.assertIn("ст. 112", medium)
                self.assertNotIn("ст. 115", medium)
                self.assertIn("ст. 167", ask("Да, стекло разбито."))
                quoted = ask("Новая ситуация. Что написано в п. «е.1» ч. 2 ст. 105 УК РФ?")
                self.assertIn("кровной мести", quoted)
                self.assertIn("ст. 105, ч. 2, п. «е.1»", quoted)
                # Для этих действий выбор статьи и части проходит через поиск и модель.
                passport = ask("Новая ситуация. Мужчина подделал паспорт гражданина Российской Федерации "
                               "в целях его использования.")
                self.assertIn("ст. 327, ч. 2", passport)
                forest = ask("Новая ситуация. Мужчина незаконно срубил деревья в лесу.")
                self.assertIn("ст. 260, ч. 1", forest)
                self.assertIn("ущерба", forest)
                self.assertTrue(forest.endswith("?"))
                self.assertIn("ст. 260, ч. 2, п. «г»", ask("Ущерб по методике — 65 тысяч рублей."))
                less = ask("Уточняю. По расчёту ущерб 1500 руб.")
                self.assertIn("не подтверждён", less)
                self.assertNotIn("Предварительно", less)
                self.assertNotIn("ст.", ask("Новая ситуация. Мать снова пропала."))
                self.assertNotIn("ст.", ask("Новая ситуация. Я продал свой велосипед."))
                animal = ask("Я украл собаку у соседа.")
                self.assertIn("ст. 158", animal)
                self.assertIn("Как забрали", animal)
                detail = ask("Ну я взял собаку и утащил её. Она дорогая.")
                self.assertIn("стоимость", detail)
                self.assertNotIn("Как забрали", detail)
                missing = ask("Вчера в кафе повесил куртку на стул. Повернулся — ни куртки, ни телефона.")
                self.assertIn("пропаже", missing)
                self.assertIn("что имущество кто-то забрал", missing)
                self.assertIn("новую ситуацию", ask("другую"))
                transfer = ask("Продавец попросил предоплату за телефон. Я перевела, он меня в чс кинул.")
                self.assertIn("ст. 159", transfer)
                self.assertIn("до перевода", transfer)
                threat = ask("Бывший муж ломился в дверь и орал, что зарежет меня и ребёнка. Я боюсь.")
                self.assertIn("ст. 119", threat)
                self.assertNotIn("ст. 159", threat)
                first = ask("Новая ситуация. " + FAMILY)
                self.assertIn("ст. 157, ч. 1", first)
                self.assertNotIn("ст. 158", first)
                self.assertIn("Обязательные работы назначили именно за неуплату алиментов", first)
                self.assertNotIn("неоднократно", first)
                second = ask("Да")
                self.assertIn("ст. 157, ч. 1", second)
                self.assertIn("в период", second)
                self.assertNotIn("Обязательные работы назначили", second)
            finally:
                index.close()
