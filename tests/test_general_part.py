"""Общая часть из комплектного УК и из вымышленных редакций без сети и модели."""
from dataclasses import asdict
from pathlib import Path
import unittest

from documents.provisions import articles
from documents.reader import read_document
from documents.structure import chunk_document, locations, parse_act
from qualification.general_part import explicit_barriers, select_general
from tests.test_qualification import statute


class GeneralPartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = [p for p in (Path(__file__).resolve().parents[1] / "docs").glob("*.docx")
                 if not p.name.startswith("~$")]
        if len(files) != 1:
            raise unittest.SkipTest("Проверка рассчитана на один DOCX из комплекта")
        path = files[0]
        blocks = read_document(path.read_bytes(), path.name)
        act = parse_act(blocks, path.name)
        docs = {}
        for i, doc in enumerate(chunk_document(blocks)):
            doc["meta"].update(**asdict(act), version="local", ordinal=i)
            docs[str(i)] = doc
        cls.book = articles(docs, "")
        cls.acts = {a.parts[0].doc["meta"]["article"]: a for a in cls.book if a.parts}

    def selected(self, text, number="158"):
        rules = select_general(self.book, text, self.acts[number])
        self.assertLessEqual(len(rules), 4)
        self.assertEqual(rules[0].doc["meta"]["article"], "8")
        self.assertIn("все признаки состава", rules[0].norm)
        for rule in rules:
            meta = rule.doc["meta"]
            self.assertFalse(meta.get("special_part"))
            self.assertEqual(meta["version"], "local")
            self.assertTrue(any(rule.path == path and rule.quote in rule.doc["text"][a:b]
                                for a, b, path in locations(meta)))
        return {p.doc["meta"]["article"] for p in rules}

    def test_defence_needs_context_and_is_not_an_automatic_exemption(self):
        for text, number in [
                ("Я защищался от нападавшего", "37"), ("При задержании преступника", "38"),
                ("Чтобы спасти других", "39"), ("Меня заставили это сделать", "40"),
                ("Это был обоснованный риск", "41"), ("Я действовал по приказу", "42")]:
            with self.subTest(text=text):
                self.assertIn(number, self.selected(text, "112"))
                self.assertFalse(explicit_barriers(self.book, text, self.acts["112"]))
        self.assertNotIn("37", self.selected("Произошла ссора", "112"))

    def test_relevant_general_norms_are_selected_by_current_contents(self):
        for text, number in [
                ("Это было в 2020 году", "9"), ("Вышел новый закон", "10"),
                ("На территории России", "11"), ("Было за границей", "12"),
                ("Деяние малозначительно", "14"), ("Есть специальная норма", "17"),
                ("Есть признаки невменяемости", "21"), ("Действовал неосторожно", "26"),
                ("Не мог предвидеть", "28"), ("Я пытался, но помешали", "30"),
                ("Я передумал", "31"), ("Я был организатором", "33"),
                ("Заранее договорились", "35"), ("Был эксцесс исполнителя", "36"),
                ("Человек сам пришёл с повинной", "75"), ("С потерпевшим помирились", "76"),
                ("Есть судимость", "86")]:
            with self.subTest(text=text):
                self.assertIn(number, self.selected(text))
        combined = self.selected("Я защищался от нападения в России в 2025 году.", "112")
        self.assertEqual(combined, {"8", "37", "11", "9"})

    def test_actor_and_threshold_have_direct_evidence(self):
        for text, number, clause in [
                ("13-летний подросток тайно украл телефон.", "158", "2"),
                ("Мне было 13 лет. Я украл телефон.", "158", "2"),
                ("Исполнителю было 15 лет.", "159", "1")]:
            with self.subTest(text=text):
                self.assertIn("20", self.selected(text, number))
                (rule, reason, quote), = explicit_barriers(self.book, text, self.acts[number])
                self.assertIn(quote, text)
                self.assertIn("возраст", reason)
                self.assertEqual(rule.path, {"clause": clause})
                self.assertEqual(rule.doc["meta"]["article"], "20")
                self.assertIn(rule.quote, rule.doc["text"])

    def test_unknown_role_threshold_or_age_does_not_exclude(self):
        for text, number in [
                ("14-летний подросток украл телефон.", "158"),
                ("Исполнителю 16 лет.", "159"),
                # Для отдельных частей одной статьи перечень различается.
                ("15-летний мальчик повредил стекло.", "167"),
                ("Девочке 12 лет, у неё украли телефон.", "158"),
                ("13-летний подросток видел кражу.", "158"),
                ("13-летняя девочка была избита.", "112"),
                ("13-летний мальчик украл телефон.", "112"),
                ("У него украли велосипед 12 лет назад.", "158"),
                ("Если исполнителю 12 лет?", "158"),
                ("Исполнителю не 12 лет.", "158"),
                ("Исполнителю 12 лет, второму 17 лет.", "158")]:
            with self.subTest(text=text):
                self.assertFalse(explicit_barriers(self.book, text, self.acts[number]))


class EditionTests(unittest.TestCase):
    def test_rules_and_thresholds_do_not_leak_between_editions(self):
        current = statute([
            "Статья 1. Основание",
            "Основанием уголовной ответственности являются все признаки состава преступления.",
            "Статья 2. Возраст",
            "1. Уголовной ответственности подлежит лицо, достигшее ко времени совершения деяния "
            "восемнадцатилетнего возраста.",
            "2. Лица, достигшие ко времени деяния пятнадцатилетнего возраста, подлежат уголовной "
            "ответственности за деяние (статья 872).",
            "Статья 872. Деяние", "1. Деяние в целях проверки.",
        ], version="new")
        old = statute(["Статья 12. Защита", "1. В состоянии необходимой обороны."], version="old")
        book = articles({**old, **current}, "")
        target = next(a for a in book if a.title == "деяние")
        general = select_general(book, "Исполнителю 14 лет. Самооборона.", target)
        self.assertEqual(general[0].doc["meta"]["article"], "1")
        self.assertEqual({p.doc["meta"]["version"] for p in general}, {"new"})
        self.assertTrue(explicit_barriers(book, "Исполнителю 14 лет.", target))
        self.assertFalse(explicit_barriers(book, "Исполнителю 15 лет.", target))
        self.assertFalse(explicit_barriers([target], "Исполнителю 14 лет.", target))
