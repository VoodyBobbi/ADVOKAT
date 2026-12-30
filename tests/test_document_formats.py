import io
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from docx import Document

from documents.pdf_reader import pdf_blocks
from documents.reader import read_document
from documents.references import select_ids
from documents.structure import chunk_document, locations, parse_act
from tests.chroma_temp import ChromaTemporaryDirectory
from tests.test_documents import FixedEmbedding, make_docx

with patch("dotenv.load_dotenv"):
    from application.rag import RAGAssistant
    from application.service import QueryService
    from application.validator import Validator
    from llm.context_budget import ModelContext
    from search.index import DocumentIndexManager
    from storage.cache import ResponseCache
    from storage.db_logger import DatabaseLogger

TITLE = "Уголовный кодекс РФ от 01.01.2000 № 25"
ARTICLE = "Статья 80. Тест"
LINE = "1. Вымышленное условие."


def docx_bytes():
    doc = Document()
    for line in (TITLE, ARTICLE, LINE):
        doc.add_paragraph(line)
    data = io.BytesIO()
    doc.save(data)
    return data.getvalue()


def basic_pdf():
    """Страница со стандартным шрифтом, без дополнительных библиотек генерации PDF."""
    stream = b"BT /F1 14 Tf 50 700 Td (Article 25. Check text.) Tj ET"
    objects = [
        b"<</Type /Catalog /Pages 2 0 R>>",
        b"<</Type /Pages /Kids [3 0 R] /Count 1>>",
        b"<</Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        b"/Resources <</Font <</F1 4 0 R>>>> /Contents 5 0 R>>",
        b"<</Type /Font /Subtype /Type1 /BaseFont /Helvetica>>",
        b"<</Length %d>>\nstream\n%s\nendstream" % (len(stream), stream),
    ]
    data = b"%PDF-1.4\n"
    offsets = []
    for n, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += b"%d 0 obj\n%s\nendobj\n" % (n, obj)
    start = len(data)
    data += b"xref\n0 6\n0000000000 65535 f \n"
    data += b"".join(b"%010d 00000 n \n" % pos for pos in offsets)
    return data + b"trailer\n<</Size 6 /Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % start


class ReadFormatTests(unittest.TestCase):
    def assert_law(self, data, name):
        blocks = read_document(data, name)
        self.assertEqual(parse_act(blocks, name).kind, "кодекс")
        last = chunk_document(blocks)[-1]
        self.assertEqual(last["meta"]["article"], "80")
        self.assertIn(LINE, last["text"])

    def test_format_not_suffix(self):
        lines = [TITLE, ARTICLE, LINE]
        self.assert_law(docx_bytes(), "word.DOC")
        self.assert_law("\r\n".join(lines).encode("utf-16"), "test.doc")
        self.assert_law("\n".join(lines).encode("cp1251"), "test.doc")
        page = "<html><head><title>не норма</title></head><body>" + "".join(f"<p>{x}</p>" for x in lines)
        self.assert_law((page + "<script>не норма</script></body></html>").encode("cp1251"), "test.DoC")
        xml = '<w:wordDocument xmlns:w="urn:schemas-microsoft-com:office:word"><w:body>'
        xml += "".join(f"<w:p><w:r><w:t>{x}</w:t></w:r></w:p>" for x in lines) + "</w:body></w:wordDocument>"
        self.assert_law(xml.encode(), "old.doc")
        rtf = r"{\rtf1\ansi\ansicpg1251 " + r"\par ".join(
            "".join(r"\'%02x" % b for b in line.encode("cp1251")) for line in lines) + "}"
        for suffix in ("doc", "rtf"):
            self.assert_law(rtf.encode(), "old." + suffix)

    def test_templates_and_docm(self):
        from documents.reader import _WORD_TYPES, _WORD_TYPE

        for content_type in _WORD_TYPES:
            output = io.BytesIO()
            with ZipFile(io.BytesIO(docx_bytes())) as src, ZipFile(output, "w") as dst:
                for name in src.namelist():
                    data = src.read(name)
                    dst.writestr(name, data.replace(_WORD_TYPE, content_type))
            self.assert_law(output.getvalue(), "template.docm")

    def test_word_comment_is_not_a_statutory_note(self):
        doc = Document()
        doc.add_paragraph(TITLE)
        doc.add_paragraph(ARTICLE)
        paragraph = doc.add_paragraph(LINE)
        doc.add_comment(paragraph.runs, text="Статья 999. Личное мнение редактора.", author="Редактор")
        doc.add_paragraph("2. Другой пункт.")
        data = io.BytesIO()
        doc.save(data)
        chunks = chunk_document(read_document(data.getvalue(), "law.docx"))
        actual = [d for d in chunks if d["meta"].get("article") and not d["meta"].get("commentary")]
        self.assertEqual({d["meta"]["article"] for d in actual}, {"80"})
        self.assertNotIn("999", str(actual))
        self.assertIn("Другой пункт", str(actual))
        self.assertIn("999", str([d for d in chunks if d["meta"].get("commentary")]))

    def test_pdf_text_and_wrapped_russian_paragraphs(self):
        self.assertIn("Article 25", read_document(basic_pdf(), "test.PDF")[0].text)
        pages = [
            [TITLE, "Статья 80. Умышленное причинение", "вреда здоровью",
             "1. Некий текст с пере-", "носом строки", "Страница 1 из 2"],
            [TITLE, "и продолжением.", "2. То же деяние:", "г) особое условие.", "Примечания.",
             "1. Общее правило.", "2. Правило о сумме.", "Страница 2 из 2"],
        ]
        blocks = list(pdf_blocks(pages))
        self.assertEqual(parse_act(blocks, "test.pdf").number, "25")
        doc = chunk_document(blocks)[-1]
        self.assertIn("с переносом строки и продолжением.", doc["text"])
        self.assertIn("причинение вреда здоровью", doc["meta"]["heading"])
        self.assertNotIn(TITLE, doc["text"])
        self.assertNotIn("Страница", doc["text"])
        paths = [path for _, _, path in locations(doc["meta"])]
        self.assertIn({"clause": "2", "subpoint": "г"}, paths)
        self.assertEqual(paths[-1], {"note": "2"})

    def test_scan_local_ocr(self):
        from PIL import Image

        data = io.BytesIO()
        Image.new("RGB", (40, 40), "white").save(data, format="PDF")
        with patch("documents.pdf_reader._recognize", return_value="\n".join((TITLE, ARTICLE, LINE))) as ocr:
            self.assert_law(data.getvalue(), "scan.pdf")
            ocr.assert_called_once()
        with patch("documents.pdf_reader._recognize", return_value=""):
            with self.assertRaisesRegex(ValueError, "распознать"):
                read_document(data.getvalue(), "scan.pdf")

    def test_pdf_hyphens_and_article_ranges_inside_notes(self):
        pages = [["Уголовный кодекс РФ от 01.01.2000 N 63\u00adФЗ", "Статья 1. Обязанности лица -",
                  "плательщика взносов в Российской", "Федерации", "1. Условие, -", "наказывается штрафом.",
                  "Примечание. Кроме случаев из статей 100 -", "105.2 и 115 настоящего Кодекса."]]
        blocks = list(pdf_blocks(pages))
        self.assertEqual(parse_act(blocks, "test.pdf").number, "63-ФЗ")
        doc = chunk_document(blocks)[-1]
        self.assertTrue(doc["meta"]["heading"].endswith("плательщика взносов в Российской Федерации"))
        start, end, path = locations(doc["meta"])[-1]
        self.assertEqual(path, {"note": ""})
        self.assertIn("100 - 105.2", doc["text"][start:end])

    def test_bad_data_not_treated_as_law(self):
        for name, data in [("bad.pdf", b"there is no text"), ("bad.doc", b"broken"), ("empty.rtf", b"")]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                read_document(data, name)


class FormatIndexTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(ChromaTemporaryDirectory()))
        self.embed = FixedEmbedding()
        self.index = DocumentIndexManager(docs_path=self.root, chroma_path=self.root / "index",
                                          embedding_fn=self.embed)
        self.addCleanup(self.index.close)

    def test_auto_refresh_real_replacement_dedup_and_reactivation(self):
        self.root.joinpath("copy.doc").write_bytes("\n".join([TITLE, ARTICLE, LINE]).encode("cp1251"))
        make_docx(self.root / "law.docx", TITLE, ARTICLE, LINE)
        self.index.add_documents()
        self.assertTrue(self.index.has_uk)
        self.assertEqual({d["meta"]["source"] for d in self.index.all_docs.values()}, {"law.docx"})
        self.assertFalse(self.index.refresh())
        calls = self.embed.calls
        self.root.joinpath("~$tmp.docx").write_bytes(b"partial")
        self.assertFalse(self.index.refresh())
        self.assertEqual(self.embed.calls, calls)
        revised = self.root / "current.DOC"
        revised.write_text(f"{TITLE} (ред. от 03.02.2025)\n{ARTICLE}\n1. Новая формулировка.", encoding="utf-8")
        self.assertTrue(self.index.refresh())
        self.assertIn("Новая формулировка", self.index.search("ст. 80 УК РФ")[0]["text"])
        revised.unlink()
        self.root.joinpath("law.docx").unlink()
        self.assertTrue(self.index.refresh())
        self.assertIn(LINE, self.index.search("ст. 80 УК РФ")[0]["text"])

    def test_application_requires_one_russian_criminal_code(self):
        self.index.require_uk = True
        make_docx(self.root / "other.docx", "Гражданский кодекс РФ", ARTICLE, "1. Посторонний текст.")
        make_docx(self.root / "foreign.docx", "Уголовный кодекс другого государства", ARTICLE, LINE)
        with self.assertRaisesRegex(RuntimeError, "УК РФ"):
            self.index.add_documents()
        make_docx(self.root / "law.docx", TITLE, ARTICLE, LINE)
        self.index.add_documents()
        self.assertEqual({d["meta"]["source"] for d in self.index.all_docs.values()}, {"law.docx"})
        self.assertFalse(self.index.search("ст. 80 ГК РФ"))
        make_docx(self.root / "conflict.docx", TITLE, ARTICLE, "1. Конфликтующий текст.")
        with self.assertLogs("search.index", level="WARNING"), self.assertRaisesRegex(RuntimeError, "УК РФ"):
            self.index.refresh()

    def test_independent_later_clause_and_no_general_or_invented_action(self):
        make_docx(self.root / "law.docx", TITLE, "Статья 1. Цели", "1. Выдача удостоверения.",
                  "ОСОБЕННАЯ ЧАСТЬ", "Статья 27. Документы", "1. Подделка печати.",
                  "2. Подделка удостоверения.", "Статья 28. Неправомерное действие",
                  "1. Нарушение порядка выдачи удостоверения.")
        self.index.add_documents()
        query = "Знакомый подделал удостоверение."
        hits = self.index.search(query, by_article=True, terms="Нарушение порядка выдачи удостоверения",
                                 evidence=query)
        self.assertEqual([d["meta"]["article"] for d in hits], ["27"])
        self.assertEqual(hits[0]["excerpt"], "2. Подделка удостоверения.")
        self.assertFalse(self.index.search("Подделка удостоверения", by_article=True, evidence="Мы поссорились."))

    def test_comments_never_count_as_an_article(self):
        make_docx(self.root / "uk.docx", TITLE, ARTICLE, LINE, "Комментарий к статье 80",
                  "1. Придуманное правило.", "Статья 81. Следующая", "1. Закон продолжается.")
        make_docx(self.root / "book.docx", "Комментарий к Уголовному кодексу РФ", ARTICLE, "1. Версия автора.")
        self.index.add_documents()
        ids, _ = select_ids(self.index.all_docs, "ст. 80 УК РФ")
        texts = [self.index.all_docs[key]["text"] for key in ids]
        self.assertEqual(len(texts), 1)
        self.assertIn(LINE, texts[0])
        self.assertNotIn("Придуманное", texts[0])
        self.assertNotIn("автора", texts[0])
        results = self.index.search("автора", terms="придуманное правило", by_article=True)
        self.assertTrue(results)
        self.assertNotIn("автора", str(results))
        self.assertTrue(select_ids(self.index.all_docs, "ст. 81 УК РФ")[0])

    def test_commented_copy_is_not_a_conflicting_revision(self):
        make_docx(self.root / "plain.docx", TITLE, ARTICLE, LINE)
        self.index.add_documents()
        make_docx(self.root / "annotated.docx", TITLE, ARTICLE, LINE, "Комментарий к статье 80",
                  "1. Автор предлагает считать любой ущерб значительным.")
        self.assertTrue(self.index.refresh())
        self.assertEqual(len(self.index._comment_targets), 1)
        results = self.index.search("ст. 80 УК РФ")
        self.assertEqual(len(results), 1)
        self.assertIn(LINE, results[0]["text"])
        self.assertNotIn("Автор", results[0]["text"])

    def test_only_a_commentary_is_not_a_code(self):
        make_docx(self.root / "book.docx", "Комментарий к Уголовному кодексу РФ", ARTICLE, LINE)
        with self.assertRaisesRegex(RuntimeError, "только комментарии"):
            self.index.add_documents()

    def test_hot_reload_invalidates_cached_reply_before_lookup(self):
        law = self.root / "current.docx"
        make_docx(law, TITLE, "Статья 80. Кража", "1. Кража, то есть тайное хищение чужого имущества.")
        self.index.add_documents()
        version = self.index.corpus_version
        log = DatabaseLogger(self.root / "logs.db")
        ctx = ModelContext(4096, len)
        rag = RAGAssistant(self.index, ctx, log, version=version)
        service = QueryService(rag, ResponseCache(self.root / "cache.db", version=version), log,
                               Validator(ctx), version_for=lambda v: v)
        query = "У меня тайно украли велосипед."
        with patch("application.validator.call_chat", return_value='{"valid":true}'), patch("application.rag.call_chat") as llm:
            answer = service.answer_query(query, "a", "", "test")
            self.assertIn("ст. 80, ч. 1 УК РФ", answer)
            self.assertEqual(service.cache.get(query), answer)
            make_docx(law, TITLE + " (ред. от 01.01.2025)", "Статья 81. Кража",
                      "1. Кража, то есть тайное хищение чужого имущества.")
            answer = service.answer_query(query, "b", "", "test")
            self.assertIn("ст. 81, ч. 1 УК РФ", answer)
            self.assertNotEqual(service.cache.version, version)
            self.assertEqual(rag.get_memory("a"), [{"role": "user", "content": query}])
            self.assertIn("ст. 81, ч. 1 УК РФ", service.answer_query("7000 рублей.", "a", "", "test"))
            llm.assert_not_called()
            law.unlink()
            with self.assertLogs("application.service", level="WARNING"):
                self.assertIn("обновить", service.answer_query(query, "b", "", "test"))
