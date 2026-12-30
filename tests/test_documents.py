import io
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from chromadb import EmbeddingFunction
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from tests.chroma_temp import ChromaTemporaryDirectory

with patch("dotenv.load_dotenv"):
    from docx_reader import Block, read_docx
    from document_index_manager import DocumentIndexManager
    from legal_documents import chunk_document, locations, parse_act
    from legal_search import references


def make_docx(path, *lines):
    doc = Document()
    for line in lines:
        doc.add_paragraph(line)
    doc.save(path)


class FixedEmbedding(EmbeddingFunction):
    def __init__(self):
        self.calls = 0
        self.fail = False

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return FixedEmbedding()

    @staticmethod
    def name():
        return "local-test"

    def __call__(self, input):
        if self.fail:
            raise RuntimeError("имитация отказа модели векторизации")
        self.calls += 1
        return [[1.0, float(len(x) % 17) / 17] for x in input]


class ReaderTests(unittest.TestCase):
    def test_numeric_and_lettered_points(self):
        for word in ("пункт", "пункта", "пункте", "пункту", "п."):
            self.assertEqual(references(f"по {word} 2 приказа № 25"), {"point": {"2"}})
            self.assertEqual(references(f"{word} «г» ч. 2"), {"clause": {"2"}, "subpoint": {"г"}})

    def test_code_heading_before_and_after_date(self):
        first = parse_act([Block("1 января 2000 года N 3-ФЗ"), Block("РОССИЙСКАЯ ФЕДЕРАЦИЯ"),
                           Block("ГРАЖДАНСКИЙ КОДЕКС РОССИЙСКОЙ ФЕДЕРАЦИИ"), Block("ЧАСТЬ ПЕРВАЯ"),
                           Block("Принят ранее"), Block("В ред. от 03.02.2020")], "a.docx")
        second = parse_act([Block("«Гражданский кодекс РФ (часть I)» от 01.01.2000 № 3-ФЗ"),
                            Block("(ред. от 01.02.2024)")], "b.docx")
        self.assertEqual(first.revision, "")
        self.assertEqual(first.identity("a"), second.identity("b"))
        administrative = parse_act([Block("Кодекс Российской Федерации об административных правонарушениях "
                                          "от 01.01.2000 № 3-ФЗ")], "test.docx")
        self.assertEqual(administrative.number, "3-ФЗ")
        self.assertIn("административных", administrative.title)

    def test_single_line_articles_and_unnumbered_attachment(self):
        chunks = chunk_document([Block("Статья 1. Первая норма.\nСтатья 2. Вторая норма."),
                                 Block("Приложение"), Block("Пункт 7. Условие")])
        self.assertEqual([x["meta"].get("article") for x in chunks], ["1", "2", None])
        self.assertIn("Первая норма", chunks[0]["text"])
        self.assertIn("Вторая норма", chunks[1]["text"])
        self.assertEqual(locations(chunks[2]["meta"])[0][2], {"point": "7"})

    def test_header(self):
        blocks = [Block(line) for line in (
            "ПРИКАЗ Минтруда России от 8 февраля 2020 г. № 12-н",
            "(в редакции от 9 марта 2022 г.)", "Опубликован 11.03.2023",
            "Принят 05.02.2020", "Вступает в силу 10.02.2020",
            "Статья 1. В ред. от 03.02.2030", "Закон от 12.02.2031 № 33",
        )]
        act = parse_act(blocks, "a.docx")
        self.assertEqual((act.issued, act.revision, act.number), ("2020-02-08", "2022-03-09", "12-н"))
        self.assertEqual(act.issuer, "Минтруда России")
        self.assertFalse(parse_act(blocks[:1] + blocks[2:], "b.docx").revision)
        self.assertNotEqual(act.identity("a"), parse_act([Block("Приказ Минфина от 08.02.2020 N 12-н")],
                                                         "a").identity("a"))

    def test_foreign_dates_inside_title(self):
        act = parse_act([Block("Федеральный закон от 01.02.2020 № 7-ФЗ"),
                         Block("«О внесении изменений в закон от 01.06.2010 № 15-ФЗ (ред. от 01.02.2016)»"),
                         Block("(в редакции от 19 июня 2024 года)")], "test.docx")
        self.assertEqual((act.number, act.issued, act.revision), ("7-ФЗ", "2020-02-01", "2024-06-19"))

    def test_order_table_list_notes(self):
        doc = Document()
        doc.add_heading("Глава I. Проверка", 1)
        doc.add_paragraph("Статья 1. Правила")
        doc.add_paragraph("Начало")
        table = doc.add_table(rows=3, cols=2)
        table.cell(0, 0).text, table.cell(0, 1).text = "Группа", "Срок"
        table.cell(1, 0).merge(table.cell(2, 0)).text = "А"
        table.cell(1, 1).text = "10 дней"
        table.cell(2, 1).add_table(rows=1, cols=1).cell(0, 0).text = "вложенная"
        doc.add_paragraph("Первый", "List Number")
        doc.add_paragraph("Второй", "List Number")
        note = OxmlElement("w:footnoteReference")
        note.set(qn("w:id"), "2")
        doc.add_paragraph("После таблицы").add_run()._r.append(note)
        doc.add_paragraph("Приложение № 1")
        doc.add_paragraph("1. Условие")
        doc.add_paragraph("а) Подпункт")
        stream = io.BytesIO()
        doc.save(stream)
        # python-docx не предоставляет интерфейс создания обычной сноски Word.
        result = io.BytesIO()
        with ZipFile(stream) as raw, ZipFile(result, "w") as out:
            for name in raw.namelist():
                data = raw.read(name)
                if name == "word/_rels/document.xml.rels":
                    data = data.replace(b"</Relationships>", (
                        b'<Relationship Id="rId900" Target="footnotes.xml" '
                        b'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes"/>'
                        b'</Relationships>'))
                if name == "[Content_Types].xml":
                    data = data.replace(b"</Types>", b'<Override PartName="/word/footnotes.xml" '
                                        b'ContentType="application/vnd.openxmlformats-officedocument.'
                                        b'wordprocessingml.footnotes+xml"/></Types>')
                out.writestr(name, data)
            out.writestr("word/footnotes.xml",
                         '<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                         '<w:footnote w:id="2"><w:p><w:r><w:t>Оговорка</w:t></w:r></w:p></w:footnote></w:footnotes>')
        blocks = read_docx(result.getvalue())
        text = "\n".join(b.text for b in blocks)
        tokens = ["Начало", "Срок = 10 дней", "вложенная", "1. Первый", "2. Второй", "После таблицы",
                  "Оговорка", "Приложение", "Подпункт"]
        self.assertEqual(sorted(tokens, key=text.index), tokens)
        chunks = chunk_document(blocks)
        self.assertEqual(chunks[0]["meta"]["chapter"], "I")
        self.assertEqual(chunks[1]["meta"]["appendix"], "1")
        self.assertNotIn("article", chunks[1]["meta"])
        self.assertEqual(locations(chunks[1]["meta"])[-1][-1], {"point": "1", "subpoint": "а"})

    def test_split(self):
        blocks = [Block("Раздел I. Начало"), Block("Статья 2.1. Длинная"),
                  Block("1. " + "длинная строка " * 300), Block("2) Конец"),
                  Block("Статья 3. Короткая"), Block("Не смешивать")]
        chunks = chunk_document(blocks)
        self.assertTrue(all(len(item["text"]) <= 1500 for item in chunks))
        self.assertEqual(chunks[-1]["text"], "Раздел I. Начало\nСтатья 3. Короткая\nНе смешивать")
        for a, b in zip(chunks[:-2], chunks[1:-1]):
            self.assertEqual(a["text"][-150:], b["text"].removeprefix(b["meta"]["heading"] + "\n")[:150])
            self.assertEqual(a["meta"]["article"], "2.1")
        self.assertIn("Конец", chunks[-2]["text"])


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(ChromaTemporaryDirectory()))
        self.embed = FixedEmbedding()
        self.index = DocumentIndexManager(docs_path=self.root, chroma_path=self.root / "db", embedding_fn=self.embed)
        self.addCleanup(self.index.close)

    def law(self, name, revision, text):
        header = "Федеральный закон от 01.01.2018 N 7-ФЗ"
        if revision:
            header += f" (ред. от {revision})"
        make_docx(self.root / name, header, "Статья 12. Порядок", text)

    def test_revisions_no_repeat_and_deletion(self):
        self.law("old.docx", "", "Первоначальный")
        self.law("v2.docx", "01.03.2019", "Промежуточный")
        self.law("v3.docx", "02.03.2021", "Последний")
        self.law("copy.docx", "02.03.2021", "Последний")
        os.utime(self.root / "v3.docx", (100, 100))
        self.index.add_documents()
        self.assertEqual({d["meta"]["revision"] for d in self.index.all_docs.values()}, {"2021-03-02"})
        self.assertEqual(len(self.index.search("ст. 12")), 1)
        calls = self.embed.calls
        with patch("document_index_manager.read_document", side_effect=AssertionError), \
                patch("document_index_manager.BM25Plus.__init__", side_effect=AssertionError):
            self.index.add_documents()
        self.assertEqual(self.embed.calls, calls)
        (self.root / "v3.docx").unlink()
        (self.root / "copy.docx").unlink()
        self.index.add_documents()
        self.assertIn("Промежуточный", self.index.search("статья 12")[0]["text"])
        (self.root / "v2.docx").unlink()
        self.index.add_documents()
        self.assertIn("Первоначальный", self.index.search("статья 12")[0]["text"])

    def test_replace_conflict_corrupt_empty(self):
        with self.assertRaisesRegex(RuntimeError, "docx"):
            self.index.add_documents()
        self.law("a.docx", "", "Первый текст")
        self.index.add_documents()
        original = self.index.corpus_version
        self.law("a.docx", "", "Другой текст")
        self.index.add_documents()
        self.assertNotEqual(original, self.index.corpus_version)
        self.assertIn("Другой текст", self.index.search("ст. 12")[0]["text"])
        self.law("b.docx", "", "Спорный текст")
        (self.root / "bad.docx").write_bytes(b"bad")
        with self.assertLogs("document_index_manager", level="WARNING") as logs, self.assertRaises(RuntimeError):
            self.index.add_documents()
        self.assertIn("Конфликт", str(logs.output))
        self.assertIn("bad.docx", str(logs.output))
        self.assertEqual(self.index.collection.count(), 0)
        self.assertFalse(self.index.search("ст. 12"))

    def test_restore_after_removal_changes_generation(self):
        self.law("v1.docx", "", "Первый текст")
        self.index.add_documents()
        before = self.index.corpus_version
        self.law("duplicate.docx", "", "Первый текст")
        calls = self.embed.calls
        self.index.add_documents()
        self.assertEqual(self.index.corpus_version, before)
        self.assertEqual(self.embed.calls, calls)
        self.law("v2.docx", "01.01.2020", "Второй текст")
        self.index.add_documents()
        (self.root / "v2.docx").unlink()
        self.index.add_documents()
        self.assertNotEqual(before, self.index.corpus_version)
        self.assertIn("Первый текст", self.index.search("ст. 12")[0]["text"])
        (self.root / "v1.docx").write_bytes(b"corrupt")
        (self.root / "duplicate.docx").unlink()
        with self.assertLogs(level="WARNING"), self.assertRaises(RuntimeError):
            self.index.add_documents()
        self.assertEqual(self.index.collection.count(), 0)

    def test_failed_index_does_not_remove_previous(self):
        self.law("a.docx", "", "Исходный")
        self.index.add_documents()
        previous = self.index.manifest.read_bytes()
        ids = self.index.collection.get()["ids"]
        self.law("a.docx", "05.05.2024", "Изменённый")
        with patch.object(self.embed, "fail", True), self.assertRaises(RuntimeError):
            self.index.add_documents()
        self.assertEqual(previous, self.index.manifest.read_bytes())
        self.assertEqual(ids, self.index.collection.get()["ids"])
        self.index.add_documents()
        self.assertIn("Изменённый", self.index.search("ст. 12")[0]["text"])

    def test_embedding_model_switch_uses_a_separate_collection(self):
        self.law("a.docx", "", "Первый текст")
        self.index.add_documents()
        original = self.index.manifest.read_bytes()
        with patch("document_index_manager.EMBEDDING_MODEL", "other-model:latest"):
            new = DocumentIndexManager(docs_path=self.root, chroma_path=self.root / "db",
                                       embedding_fn=FixedEmbedding())
            self.addCleanup(new.close)
            new.add_documents()
            self.assertNotEqual(new.collection.name, self.index.collection.name)
            self.assertNotEqual(new.corpus_version, self.index.corpus_version)
            self.assertEqual(self.index.manifest.read_bytes(), original)
            self.assertEqual(len(new.search("ст. 12")), 1)

    def test_sources_parts_and_no_articles(self):
        for name, title, part in [("tk", "Трудовой", ""), ("gk1", "Гражданский", "первая"),
                                 ("gk2", "Гражданский", "вторая")]:
            book = f"(часть {part}) " if part else ""
            make_docx(self.root / (name + ".docx"), f"{title} кодекс Российской Федерации {book}"
                      "от 01.01.2018 № 7-ФЗ", "Статья 5. Заголовок", "1. Текст " + name)
        make_docx(self.root / "order.docx", "Приказ ведомства от 01.01.2020 № 25", "Раздел II. Важно",
                  "1. Вопрос", "2. Порядок")
        self.index.add_documents()
        for query, source in [("ст. 5 ТК РФ", "tk.docx"), ("статья 5 ГК РФ (часть вторая)", "gk2.docx"),
                              ("п. 2 приказа № 25", "order.docx")]:
            self.assertEqual({d["source"] for d in self.index.search(query)}, {source})
        self.assertFalse(self.index.search("ст. 5 УК РФ"))
        self.assertFalse(self.index.search("ст. 100 ГК РФ"))

    def test_code_names_and_embedding_limit(self):
        for i, name in enumerate(("Гражданский процессуальный", "Тестовый"), 1):
            make_docx(self.root / f"{i}.docx", f"{name} кодекс РФ от 01.01.2000 N {i}",
                      *[f"Статья {n}. Рассмотрение обращения." for n in range(1, 10)])
        self.index.add_documents()
        for query, source in [("ГПК РФ", "1.docx"), ("согласно Тестовому кодексу", "2.docx")]:
            results = self.index.search("обращение", scope=query)
            self.assertEqual(len(results), 7)
            self.assertEqual({doc["source"] for doc in results}, {source})
        self.assertFalse(self.index.search("ст. 4 ГК РФ"))

    def test_title_match_survives_unrelated_vector_results(self):
        make_docx(self.root / "test.docx", "Тестовый кодекс РФ от 01.01.2000 № 7",
                  "Статья 1. Недостача", "(в ред. от 01.01.2020)", "1. Недостача имущества.",
                  *[f"Статья {n}. Положение об учёте.\nОбщие правила." for n in range(2, 14)])
        self.index.add_documents()
        unrelated = [k for k, d in self.index.all_docs.items() if d["meta"].get("article") != "1"][:10]
        hits = {"ids": [unrelated], "distances": [[0.01] * len(unrelated)]}
        with patch.object(self.index.collection, "query", return_value=hits):
            found = self.index.search("Мы не смогли найти товар на складе", terms="недостача",
                                      by_article=True)
        self.assertEqual(found[0]["meta"]["article"], "1")
        self.assertEqual(found[0]["excerpt"], "1. Недостача имущества.")
        self.assertFalse(self.index.search("предмет", scope="ст. 99", terms="ст. 1 недостача", by_article=True))
