"""Регрессии на поставляемом документе. Никаких внешних обращений, токена или рабочих журналов."""
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from application.rag import RAGAssistant
from application.service import QueryService
from application.validator import Validator
from documents.provisions import articles
from documents.reader import read_document
from documents.references import references, select_ids
from documents.structure import chunk_document, parse_act
from llm.context_budget import ModelContext
from storage.cache import ResponseCache
from storage.db_logger import DatabaseLogger
from tests.test_qualification import COURTYARD, SHOP


class BundledCodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = [p for p in (Path(__file__).resolve().parents[1] / "docs").glob("*.docx")
                 if not p.name.startswith("~$")]
        if len(files) != 1:
            raise unittest.SkipTest("Эта проверка предназначена для комплекта с одним DOCX")
        path = files[0]
        blocks = read_document(path.read_bytes(), path.name)
        cls.act = parse_act(blocks, path.name)
        cls.docs = {}
        for i, d in enumerate(chunk_document(blocks)):
            d["meta"].update(**asdict(cls.act), label=cls.act.label(), source=path.name, ordinal=i, version="uk")
            cls.docs[str(i)] = d

    def setUp(self):
        state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.index = Mock(has_uk=True, all_docs=self.docs)
        ctx = ModelContext(4096, len)
        db = DatabaseLogger(state / "logs.db")
        rag = RAGAssistant(self.index, ctx, db, version="test")
        self.service = QueryService(rag, ResponseCache(state / "cache.db"), db, Validator(ctx))
        self.enterContext(patch("application.rag.call_chat", side_effect=AssertionError("лишняя генерация")))
        self.enterContext(patch("application.validator.call_chat", side_effect=AssertionError("лишняя генерация")))

    def ask(self, query, user="one"):
        answer = self.service.answer_query(query, user, "test", "test")
        self.assertLessEqual(answer.count("?"), 1)
        if "?" in answer:
            self.assertTrue(answer.endswith("?"))
        return answer

    def test_book_paths_and_source(self):
        self.assertEqual(self.act.number, "63-ФЗ")
        self.assertTrue(self.act.revision)
        self.assertGreater(len(articles(self.docs, "")), 450)
        self.assertFalse(any("КонсультантПлюс:" in d["text"] for d in self.docs.values()))
        self.assertEqual(references("п. «е.1» ч. 2 ст. 105")["subpoint"], {"е.1"})
        for query, text in [("п. «е.1» ч. 2 ст. 105", "кровной мести"),
                            ("п. 5 примечаний к ст. 158", "налоговым агентом")]:
            keys, exact = select_ids(self.docs, query)
            self.assertTrue(exact)
            self.assertEqual(len(keys), 1)
            self.assertIn(text, self.docs[next(iter(keys))]["text"])
        self.assertFalse(articles(self.docs, "ст. 129 УК РФ"))
        self.assertTrue(all(d["meta"].get("special_part") for d in self.docs.values()
                            if d["meta"]["article"] == "158"))
        self.assertIn("ст. 37, ч. 1", self.ask("Что такое необходимая оборона по УК РФ?"))
        self.assertIn("только по УК", self.ask("А что в ст. 7.27 КоАП РФ?"))
        self.index.search.assert_not_called()

    def test_story_and_price_are_linked(self):
        first = self.ask(SHOP)
        self.assertTrue(first.startswith("Предварительно — ст. 158 УК РФ"))
        self.assertIn("не подтверждено", first)
        answer = self.ask("Товар больше 5000 стоит")
        self.assertNotIn("ст. 159", answer)
        self.assertIn("5 000 руб", answer)
        self.assertIn("гражданину", answer)
        self.assertIn("не следует", self.ask("А это подходит под ст. 159 УК РФ?"))
        self.assertIn("ст. 158, ч. 1", self.ask("На записи видно, что посетитель тайно забрал товар."))
        self.assertNotIn("значительный ущерб гражданину", self.ask("Имущество принадлежит организации.").lower())

    def test_injury_and_damage_are_separate(self):
        fight = self.ask(COURTYARD)
        self.assertTrue(fight.startswith("Предварительно — ст. 112, ч. 2, п. «з»"))
        self.assertIn("ст. 115, ч. 2, п. «в»", fight)
        self.assertNotIn("ст. 318", fight)
        self.assertNotIn("ст. 167", fight)
        self.assertIn("не подтверждены", self.ask("А это ст. 318 УК РФ?"))
        medium = self.ask("Эксперт установил вред средней тяжести.")
        self.assertNotIn("ст. 115", medium)
        self.assertIn("повреждения имущества", medium)
        damage = self.ask("Да")
        self.assertIn("ст. 167, ч. 1", damage)
        self.assertIn("сумма ущерба", damage)
        self.assertIn("намеренно", self.ask("Ремонт 60000 рублей"))
        correction = self.ask("Нет")
        self.assertIn("ст. 112", correction)
        self.assertNotIn("ст. 167", correction)
        self.assertNotIn("?", correction)

    def test_explanations_for_different_actions(self):
        for i, (story, norm, explanation) in enumerate((
            ("Мужчина умышленно убил двух человек.", "105, ч. 2, п. «а»", "потерпевших"),
            ("Приятель без спроса взял мою машину, чтобы покататься.", "166, ч. 1", "без цели хищения"),
            ("Кассир присвоил вверенные ему деньги.", "160, ч. 1", "вверенного имущества"),
            ("Потребовал денег, угрожая разбить окна.", "163, ч. 1", "под угрозой"),
            ("Посторонний вскрыл чужое письмо и прочёл его.", "138, ч. 1", "тайны переписки"),
            ("Мужчина тайно забрал у меня 250001 рубль.", "158, ч. 3, п. «в»", "крупном размере"),
            ("У меня тайно украли 1 000 001 рубль.", "158, ч. 4, п. «б»", "особо крупном"),
            ("У человека похитили паспорт.", "325, ч. 2", "паспорт"),
            ("Гражданин сознательно сообщил полиции о преступлении, которого не было.",
             "306, ч. 1", "Ложный донос"),
            ("Меня обманули, и я передал обманщику деньги.", "159, ч. 1", "обмана"),
        )):
            with self.subTest(story=story):
                answer = self.ask(story, str(i))
                self.assertTrue(answer.startswith("Предварительно — ст. " + norm), answer)
                self.assertIn(explanation, answer)

    def test_method_of_publication_changes_the_clause(self):
        first = self.ask("Сосед распространил заведомо ложные сведения, порочащие мою честь.")
        self.assertIn("ст. 128.1, ч. 1", first)
        self.assertIn("Где именно", first)
        self.assertIn("ст. 128.1, ч. 2", self.ask("Публично в интернете"))
        other = self.ask("Коллега распространил сведения о моей частной жизни без моего согласия.")
        self.assertIn("ст. 137, ч. 1", other)
        self.assertIn("личную или семейную тайну?", other)
        self.assertNotIn("ст. 128.1", other)

    def test_yes_no_changes_the_legal_element(self):
        response = self.ask("Похитили ребёнка. Его увезли силой в другую область.")
        self.assertIn("ст. 126, ч. 1", response)
        self.assertIn("несовершеннолетний?", response)
        response = self.ask("Да")
        self.assertIn("ст. 126, ч. 2, п. «д»", response)
        self.assertNotIn("ч. 1", response)
        response = self.ask("Новая ситуация. Сосед незаконно проник в мою квартиру против моей воли и угрожал.")
        self.assertIn("ст. 139, ч. 1", response)
        self.assertIn("насилием?", response)
        response = self.ask("Да")
        self.assertIn("ст. 139, ч. 2", response)
        self.assertNotIn("?", response)
        response = self.ask("Новая ситуация. Меня заперли в комнате против моей воли.")
        self.assertIn("ст. 127, ч. 1", response)
        self.assertIn("ст. 126, ч. 1", self.ask("Да"))

    def test_amount_does_not_prove_impact(self):
        response = self.ask("У меня тайно украли 8000 рублей.")
        self.assertNotIn("п. «в»", response)
        self.assertIn("материальном положении", response)
        response = self.ask("Ущерб признан значительным.")
        self.assertIn("ст. 158, ч. 2, п. «в»", response)
        self.assertNotIn("ч. 1", response)
        self.assertNotIn("?", response)

    def test_group_replaces_the_basic_clause_without_losing_the_reason(self):
        response = self.ask("Двое избили меня. Эксперт установил вред средней тяжести.")
        self.assertIn("ст. 112, ч. 2, п. «г»", response)
        self.assertEqual(response.count("ст. 112"), 1)
        self.assertIn("вреда здоровью средней тяжести", response)
        self.assertIn("двое", response)
