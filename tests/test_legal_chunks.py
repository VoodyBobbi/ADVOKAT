"""Структура фрагментов УК без БД и подключения к модели."""
import unittest

from documents.docx_reader import Block
from documents.structure import CODE_MAX_SIZE, CODE_OVERLAP, CODE_TARGET_SIZE, chunk_document, locations, norm_label


HEADER = Block('"Уголовный кодекс Российской Федерации" от 13.06.1996 N 63-ФЗ\n(ред. от 02.12.2026)', "table")


def passages(chunk):
    return [(chunk["text"][a:b], path) for a, b, path in locations(chunk["meta"])]


class CriminalCodeChunksTests(unittest.TestCase):
    def test_only_article_text_and_statutory_notes(self):
        chunks = chunk_document([
            HEADER, Block("Источник публикации"), Block("Примечание к документу"),
            Block(" |  | Список изменяющих документов / Федеральный закон", "table"),
            Block("Раздел I. ОБЩИЕ ПРАВИЛА"), Block("Глава 1. ПРАВИЛА"), Block("ДЛЯ ВСЕХ"),
            Block("Статья 1. Пример"), Block("(в ред. Федерального закона от 01.01.2011 N 1-ФЗ)"),
            Block(" |  | КонсультантПлюс: примечание. / Отсылка к документу. | ", "table"),
            Block("1. Условие."), Block("2. То же деяние:"), Block("е) первый признак;"),
            Block("е.1) второй признак, -"), Block('(п. "е.1" введен Федеральным законом от 01.01.2010 N 2-ФЗ)'),
            Block("наказывается штрафом."), Block("Примечания. 1. Ограничение."),
            Block("1.1. Уточнение."), Block("2. Исключение."), Block("Дополнение."),
            Block("ОСОБЕННАЯ ЧАСТЬ"), Block("Статья 2. Утратила силу. - Федеральный закон"),
            Block("Статья 3. Пример"), Block("Текст закона."), Block("Президент"),
            Block("Российской Федерации"), Block("Москва, Кремль"),
        ])
        self.assertEqual([d["meta"]["article"] for d in chunks], ["1", "2", "3"])
        self.assertIn("Глава 1. ПРАВИЛА ДЛЯ ВСЕХ", chunks[0]["meta"]["heading"])
        self.assertEqual(passages(chunks[0]), [
            ("1. Условие.", {"clause": "1"}),
            ("2. То же деяние:", {"clause": "2"}),
            ("е) первый признак;", {"clause": "2", "subpoint": "е"}),
            ("е.1) второй признак, -", {"clause": "2", "subpoint": "е.1"}),
            ("наказывается штрафом.", {"clause": "2"}),
            ("Примечания. 1. Ограничение.", {"note": "1"}),
            ("1.1. Уточнение.", {"note": "1.1"}),
            ("2. Исключение.", {"note": "2"}),
            ("Дополнение.", {"note": "2"}),
        ])
        self.assertIn("«е.1»", norm_label(chunks[0]["meta"], passages(chunks[0])[3][1]))
        self.assertTrue(chunks[1]["meta"]["repealed"])
        self.assertEqual(passages(chunks[2]), [("Текст закона.", {})])

    def test_complete_clauses_and_notes_survive_chunk_boundaries(self):
        first = ["1. " + "признак " * 158 + "-", "наказывается штрафом."]
        second = ["2. Деяние:", "а) " + "уточнение " * 120 + ";", "б) " + "другое " * 165 + "-",
                  "наказывается штрафом."]
        notes = ["Примечания. 1. " + "пояснение " * 50 + ".", "2. " + "объект " * 110 + ".", "Продолжение."]
        chunks = chunk_document([HEADER, Block("Статья 7. Название"),
                                 *(Block(s) for s in first + second + notes)])
        self.assertEqual([[line for line, _ in passages(d)] for d in chunks], [first, second, notes])
        self.assertGreater(len(chunks[1]["text"]), CODE_TARGET_SIZE)
        for doc in chunks:
            self.assertLessEqual(len(doc["text"]), CODE_MAX_SIZE)
            self.assertTrue(doc["meta"]["starts_at_boundary"])
            self.assertTrue(doc["meta"]["ends_at_boundary"])
        self.assertEqual(passages(chunks[2])[-1][1], {"note": "2"})

    def test_oversized_paragraph_carries_bounded_word_overlap(self):
        long_line = "1. " + " ".join(f"слово{n}" for n in range(1200))
        chunks = chunk_document([HEADER, Block("Статья 7. Тест"), Block(long_line)])
        self.assertGreater(len(chunks), 2)
        restored = ""
        for n, doc in enumerate(chunks):
            self.assertLessEqual(len(doc["text"]), CODE_MAX_SIZE)
            self.assertEqual(doc["meta"]["starts_at_boundary"], n == 0)
            self.assertEqual(doc["meta"]["ends_at_boundary"], n == len(chunks) - 1)
            [(text, path)] = passages(doc)
            self.assertEqual(path, {"clause": "1"})
            if n:
                self.assertTrue(text.startswith("слово"))
                overlap = max(i for i in range(1, CODE_OVERLAP + 1) if restored.endswith(text[:i]))
                text = text[overlap:]
            restored += text
        self.assertEqual(restored, long_line)

    def test_repealed_range_is_not_a_subpoint_of_previous_clause(self):
        chunks = chunk_document([HEADER, Block("Статья 1. Пример"), Block("2. Действует."),
                                 Block("3 - 4. Утратили силу."), Block("Примечания. 1. Текст."),
                                 Block("2 - 3. Утратили силу.")])
        self.assertEqual([p for _, p in passages(chunks[0])],
                         [{"clause": "2"}, {"clause": "3–4"}, {"note": "1"}, {"note": "2–3"}])
