"""Подбор норм до квалификации. Временный индекс без Ollama и рабочих данных."""
from pathlib import Path
import unittest
from unittest.mock import patch

from ollama import ResponseError

from tests.chroma_temp import ChromaTemporaryDirectory
from tests.test_documents import FixedEmbedding, make_docx

with patch("dotenv.load_dotenv"):
    from search.index import DocumentIndexManager
    from search.lexicon import has_textual_basis


class CandidateSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(ChromaTemporaryDirectory()))
        make_docx(root / "test.docx", "Уголовный кодекс РФ от 01.01.2000 № 25", "(ред. от 03.04.2001)",
                  "Статья 1. Перемещение экспоната", "1. Перемещение экспоната.",
                  "ОСОБЕННАЯ ЧАСТЬ", "Статья 41. Перемещение экспоната", "1. Вывоз коллекции из музея.",
                  "2. Перевозка рукописи на выставку.", "Статья 42. Присвоение",
                  "1. Обращение в свою пользу вверенной вещи.",
                  "Статья 43. Поддельные документы", "1. Подделка печати.", "2. Подделка удостоверения.",
                  "Статья 44. Неправомерное действие", "1. Нарушение порядка выдачи удостоверения.",
                  "Статья 45. Ответственность", "1. Совершение деяния, причинившего значительный ущерб.",
                  "Статья 46. Исчезновение", "Утратила силу.")
        cls.index = DocumentIndexManager(docs_path=root, chroma_path=root / "index",
                                         embedding_fn=FixedEmbedding(), require_uk=True)
        cls.addClassCleanup(cls.index.close)
        cls.index.add_documents()

    def search(self, story, terms="", *, scope="УК РФ", query=None):
        return self.index.search(query or story, evidence=story, terms=terms, scope=scope, by_article=True)

    def test_title_and_disposition_can_be_independent_search_candidates(self):
        story = "Курьер увёз из галереи доверенную ему старинную книгу."
        results = self.search(story, "присвоение, перевозка рукописи, перемещение экспоната")
        self.assertEqual(len(results), 2)
        excerpts = {r["meta"]["article"]: r["excerpt"] for r in results}
        self.assertEqual(excerpts["41"], "2. Перевозка рукописи на выставку.")
        self.assertEqual(excerpts["42"], "1. Обращение в свою пользу вверенной вещи.")

    def test_action_and_object_outweigh_an_unrelated_suggestion(self):
        results = self.search("Знакомый подделал удостоверение.", "присвоение, нарушение порядка выдачи удостоверения")
        self.assertEqual(results[0]["meta"]["article"], "43")
        self.assertEqual(results[0]["excerpt"], "2. Подделка удостоверения.")
        self.assertNotIn("44", {d["meta"]["article"] for d in results})

    def test_noise_and_query_hints_are_not_evidence(self):
        self.assertFalse(self.search("Какой ущерб он причинил в этом году?", "ответственность, преступление"))
        self.assertFalse(self.search("Мы поссорились.", query="Подделка удостоверения"))
        self.assertFalse(self.search("Ничего не знаю.", "исчезновение"))
        self.assertFalse(self.search("Увезли коллекцию.", "перемещение экспоната", scope="ст. 999 УК РФ"))

    def test_terms_do_not_override_the_source_scope(self):
        result = self.search("Куда увезли коллекцию?", "присвоение, ст. 42", scope="ст. 41 УК РФ")
        self.assertEqual({r["meta"]["article"] for r in result}, {"41"})

    def test_translation_and_rank_apply_only_to_retrieval(self):
        story = "Курьер увёз старинную книгу."
        passage = "Перевозка рукописи на выставку."
        title = "Перемещение экспоната"
        self.assertFalse(has_textual_basis(story, passage, title))
        self.assertTrue(has_textual_basis(story, passage, title, terms="перевозка", hints="рукопись"))
        self.assertTrue(has_textual_basis(story, passage, title, hints="рукопись", vector_rank=3))
        self.assertFalse(has_textual_basis(story, passage, title, hints="рукопись", vector_rank=4))
        self.assertFalse(has_textual_basis(story, passage, title, vector_rank=1))

    def test_vector_only_hit_survives_lexical_reranking(self):
        ids = {d["meta"]["article"]: k for k, d in self.index.all_docs.items() if d["meta"].get("article")}
        vectors = {"ids": [[ids["42"], ids["41"]]], "distances": [[1.1, 1.2]]}
        story = "Он увёз старинную книгу."
        with patch.object(self.index.collection, "query", return_value=vectors) as query:
            results = self.index.search(story, scope="УК РФ", terms="перевозка", hints="рукопись",
                                        evidence=story, by_article=True, vector_proposals=True)
        self.assertEqual(query.call_args.kwargs["query_texts"], ["перевозка " + story + " рукопись"])
        self.assertEqual([(h["meta"]["article"], h["vector_rank"]) for h in results], [("41", 2), ("42", 1)])
        self.assertIn("Перевозка рукописи", results[0]["excerpt"])

    def test_transient_ollama_failure_keeps_lexical_search(self):
        with patch.object(self.index.collection, "query", side_effect=ResponseError("GPU", 500)) as query, \
                self.assertLogs("search.index", level="WARNING"):
            hits = self.search("Он подделал удостоверение.")
        self.assertEqual(query.call_count, 2)
        self.assertEqual(hits[0]["meta"]["article"], "43")
        self.assertNotIn("vector_rank", hits[0])


class BundledCandidateTests(unittest.TestCase):
    def test_colloquial_descriptions_and_legal_terms(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        files = [p for p in docs.glob("*.docx") if not p.name.startswith("~$")]
        if len(files) != 1:
            self.skipTest("Проверка рассчитана на поставляемый текст УК")
        root = Path(self.enterContext(ChromaTemporaryDirectory()))
        (root / "uk.docx").write_bytes(files[0].read_bytes())
        index = DocumentIndexManager(docs_path=root, chroma_path=root / "index",
                                     embedding_fn=FixedEmbedding(), require_uk=True)
        self.addCleanup(index.close)
        index.add_documents()
        family = ("Когда мы с женой разошлись, дочка осталась жить со мной, а бывшей суд назначил алименты. "
                  "Она ни копейки за два года не перевела. На звонки не отвечает, по прописке не живёт. "
                  "Судебные приставы её уже к обязательным работам привлекали, она пару дней улицы помела "
                  "и снова пропала.")
        cases = [
            (family, "", "157", "1. Неуплата родителем"),
            (family, "неуплата средств на содержание детей, алименты, родитель", "157", "1. Неуплата родителем"),
            ("Директор полгода не выдаёт зарплату сотрудникам.", "", "145.1", "заработной платы"),
            ("Парень сорвал мою сумку с плеча и убежал.", "грабёж, открытое хищение", "161", "открытое хищение"),
            ("Подделал паспорт гражданина Российской Федерации.", "", "327", "Подделка паспорта"),
        ]
        for story, terms, article, excerpt in cases:
            with self.subTest(article=article, terms=terms):
                hits = index.search(story, terms=terms, evidence=story, scope="УК РФ", by_article=True)
                self.assertEqual(len({r["meta"]["article"] for r in hits}), len(hits))
                top = {r["meta"]["article"]: r["excerpt"] for r in hits[:3]}
                self.assertIn(article, top)
                self.assertIn(excerpt, top[article])
