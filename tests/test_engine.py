"""Проверки рабочего пути QueryService с фиксированными решениями вместо реальной модели."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from application.rag import RAGAssistant
from application.service import QueryService
from application.validator import INDEPENDENT_CHECK, Validator
from documents.provisions import articles
from fact_extractor.semantics import SCENE_PROMPT
from llm.context_budget import ModelContext
from qualification.engine import ALIGN, COMPARE, EXAMINE, NO_MATCH
from qualification.evidence import Status
from storage.cache import ResponseCache
from storage.db_logger import DatabaseLogger
from tests import test_bundled_uk
from tests.test_qualification import COURTYARD, SHOP

FAMILY = ("Когда мы с женой разошлись, дочка осталась жить со мной, а бывшей суд назначил алименты. "
          "Она ни копейки за два года не перевела. На звонки не отвечает, по прописке не живёт. "
          "Судебные приставы её уже к обязательным работам привлекали, она пару дней улицы помела и снова пропала.")


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_bundled_uk.BundledCodeTests.setUpClass()
        cls.docs = test_bundled_uk.BundledCodeTests.docs
        cls.laws = {a.parts[0].doc["meta"]["article"]: a for a in articles(cls.docs, "") if a.parts}

    def setUp(self):
        state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.index = Mock(require_uk=True, has_uk=True, all_docs=self.docs, corpus_version="uk")
        self.ctx = ModelContext(24000, len)
        db = DatabaseLogger(state / "logs.db")
        self.cache = ResponseCache(state / "cache.db", version="new")
        validator = Validator(self.ctx)
        self.review = self.enterContext(patch.object(validator, "verify_review", wraps=validator.verify_review))
        self.bot = QueryService(RAGAssistant(self.index, self.ctx, db, version="new"),
                                self.cache, db, validator, version_for=lambda version: "new")
        self.model = self.enterContext(patch("llm.structured.call_chat", side_effect=self.respond))
        self.relevant = self.valid = True
        self.choose = 1
        self.relation = "same"
        self.steps = []
        self.evidence = {}
        self.hits("157")

    def hits(self, *numbers):
        self.index.search.return_value = [{**self.laws[n].lead.doc, "excerpt": self.laws[n].lead.quote}
                                          for n in numbers]

    def respond(self, model, messages, **kwargs):
        prompt = messages[0]["content"]
        payload = json.loads(messages[-1]["content"])
        self.steps.append((prompt, payload))
        if prompt == SCENE_PROMPT:
            result = dict(actor="", act="", target="", context="", limits="", terms="", separate=[])
        elif prompt == COMPARE:
            ids = [f["id"] for f in payload["факты"]]
            result = dict(choice=self.choose, action=ids[min(1, len(ids)-1)], link=ids[0])
        elif prompt == EXAMINE:
            result = {k: self.evidence.get(name, "?") for k, name in payload["условия"].items()}
            result.update(question="", relevant=self.relevant)
        elif prompt == ALIGN:
            result = dict(incident=payload["рассказ"], statute=payload["норма"], relation=self.relation)
        elif prompt == INDEPENDENT_CHECK:
            result = {"valid": self.valid}
        else:
            raise AssertionError("Неожиданный промпт")
        return json.dumps(result, ensure_ascii=False)

    def ask(self, query, user="u"):
        result = self.bot.answer_query(query, user, "test", "test")
        self.assertNotIn("Не удалось выполнить", result)
        self.assertLessEqual(result.count("?"), 1)
        return result

    def test_control_case_requires_grounded_prior_offence(self):
        self.evidence = {"Обязанность по решению суда": "+1",
                         "Основание прежнего наказания за аналогичное деяние": "+4",
                         "Новое деяние в период действия административного наказания": "+4"}
        first = self.ask(FAMILY)
        self.assertIn("ст. 157, ч. 1", first)
        self.assertIn("неуплата родителем", first.lower())
        self.assertIn("по решению суда", first)
        self.assertIn("Обязательные работы назначили именно за неуплату алиментов", first)
        self.assertNotIn("158", first)
        self.assertNotIn("неоднократно", first)
        self.assertEqual([step[0] for step in self.steps], [SCENE_PROMPT, COMPARE, EXAMINE, INDEPENDENT_CHECK])
        review = self.review.call_args.args[0]
        self.assertTrue(any(p.doc["meta"]["article"] == "8" for p in review.sources))
        previous = [c for c in review.checks if c.norm.path.get("note") == "1"]
        self.assertGreaterEqual(len(previous), 2)
        self.assertTrue(all(c.status == Status.UNKNOWN for c in previous))
        self.assertIn("в период", self.ask("Да"))
        self.assertNotIn("ст. 157", str(self.steps[-4][1]))
        self.assertEqual(self.index.search.call_count, 2)

    def test_negative_answer_excludes_candidate(self):
        self.assertIn("Обязательные работы", self.ask(FAMILY))
        answer = self.ask("Нет, за другое нарушение.")
        self.assertNotIn("ст. 157", answer)
        self.assertNotIn("ст. 158", answer)
        self.assertNotIn("Кто совершил", answer)

    def test_performance_of_an_obligation_is_not_an_omission(self):
        for i, story in enumerate((
                "Отец платит алименты ребёнку по решению суда. Он не отвечает на мои звонки.",
                "Мать перечисляла алименты на содержание дочери, но перестала звонить.",
                "Возможно, отец не платит алименты по решению суда.")):
            with self.subTest(story=story):
                self.assertNotIn("ст.", self.ask(story, str(i)))

    def test_prior_penalty_does_not_close_the_question_of_its_basis(self):
        for i, story in enumerate((
                "Отец не платит алименты по решению суда, ему назначили штраф.",
                "До сих пор нет переводов. Отец алименты по решению суда не заплатил. Был штраф.")):
            with self.subTest(story=story):
                answer = self.ask(story, str(i))
                self.assertIn("ст. 157", answer)
                self.assertIn("Штраф назначили именно за", answer)

    def test_disposition_and_the_same_note_work_under_a_different_article_number(self):
        # Отдельная вымышленная нумерация позволяет выявить привязку к номеру из примера.
        original = self.laws["157"].lead.doc
        meta = {**original["meta"], "article": "987",
                "heading": original["meta"]["heading"].replace("157", "987")}
        replacement = {**original, "meta": meta}
        self.index.all_docs = {**{k: d for k, d in self.docs.items() if d["meta"]["article"] != "157"},
                               "renumbered": replacement}
        self.index.search.return_value = [{**replacement, "excerpt": self.laws["157"].lead.quote}]
        answer = self.ask(FAMILY)
        self.assertIn("ст. 987, ч. 1", answer)
        self.assertNotIn("ст. 157", answer)

    def test_proposal_and_rank_cannot_bypass_semantic_checks(self):
        self.relevant = False
        answer = self.ask("У меня тайно украли телефон из сумки.")
        self.assertIn(NO_MATCH, answer)
        self.assertNotIn("ст.", answer)
        self.review.assert_not_called()

    def test_vector_reserve_requires_a_supported_scope_and_independent_check(self):
        self.hits("260")
        self.index.search.return_value[0]["vector_rank"] = 1
        story = "Посторонний спилил несколько сосен."
        self.assertIn(NO_MATCH, self.ask(story))
        self.assertEqual([prompt for prompt, _ in self.steps], [SCENE_PROMPT, COMPARE, EXAMINE])
        self.review.assert_not_called()
        self.evidence = {"Соответствие деяния, предмета, субъекта и потерпевшего диспозиции": "+1"}
        self.relation = "different"
        self.assertIn(NO_MATCH, self.ask(story, "different"))
        self.review.assert_not_called()
        self.relation = "same"
        self.valid = False
        self.assertIn(NO_MATCH, self.ask(story, "veto"))
        self.review.assert_called_once()
        self.valid = True
        self.assertIn("ст. 260", self.ask(story, "confirmed"))
        self.assertEqual(self.steps[-1][1]["факты"], [{"id": 1, "text": story}])
        self.assertNotIn("ст.", self.ask("Посторонний не спилил сосны.", "negative"))
        self.assertNotIn("ст.", self.ask("Возможно, кто-то спилил сосны.", "uncertain"))

    def test_translated_search_does_not_replace_the_users_evidence(self):
        self.hits("260")
        self.bot.fact_extractor = Mock()
        self.bot.fact_extractor.extract.return_value = {"action": "незаконная рубка лесных насаждений"}
        story = "Кто-то спилил сосны."
        self.assertIn(NO_MATCH, self.ask(story))
        self.assertIn("рубка", self.index.search.call_args.kwargs["hints"])
        self.assertEqual(self.steps[-1][0], EXAMINE)
        self.assertEqual(self.steps[-1][1]["факты"], [{"id": 1, "text": story}])
        self.review.assert_not_called()

    def test_new_case_after_injury_and_clarification_after_theft(self):
        self.hits("166")
        self.assertIn("заключении эксперта", self.ask("Сосед ударил меня по лицу."))
        first = self.ask("Я украл собаку у соседа.")
        self.assertIn("ст. 158", first)
        self.assertNotIn("ст. 112", first)
        self.assertIn("Как забрали", first)
        second = self.ask("Ну я взял собаку и утащил её.")
        self.assertIn("стоимость", second)
        self.assertNotIn("Как забрали", second)
        third = self.ask("У меня украли шапку и машину.")
        self.assertIn("ст. 158", third)
        self.assertNotIn("ст. 166", third)
        car = self.ask("Со двора угнали.")
        self.assertIn("ст. 166", car)
        self.assertIn("только на время", car)
        self.assertNotIn("стоимость", car)
        self.assertNotIn("ст. 166", self.ask("Нет, хотели оставить себе."))

    def test_object_only_after_reset_needs_an_action(self):
        self.hits()
        self.ask("Я украл собаку.")
        self.ask("Она стоит 20 тысяч.")
        self.ask("Другую")
        self.model.reset_mock()
        self.assertEqual(self.ask("Другую собаку"), "Что произошло с собакой?")
        self.model.assert_not_called()
        reply = self.ask("Украл")
        self.assertIn("ст. 158", reply)
        self.assertNotIn("значительный ущерб", reply.lower())
        self.assertNotIn("20 тысяч", self.index.search.call_args.kwargs["evidence"])

    def test_animal_injury_is_not_an_injury_to_a_person(self):
        self.hits("112", "115")
        self.ask("У меня украли шапку и машину.")
        reply = self.ask("Сосед ударил собаку.")
        self.assertIn("состоянии животного", reply)
        self.assertNotIn("ст.", reply)
        self.assertNotIn("ст. 112", self.ask("У неё перелом лапы."))

    def test_veto_still_allows_one_new_factual_question(self):
        self.hits()
        self.valid = False
        first = self.ask("Я украл собаку у соседа.")
        self.assertIn("Как забрали", first)
        self.assertNotIn("ст.", first)
        second = self.ask("Я же написал.")
        self.assertIn("стоимость", second)
        self.assertNotIn("Как забрали", second)

    def test_reminder_does_not_repeat_the_same_conclusion(self):
        self.hits()
        first = self.ask("Я украл собаку у соседа.")
        reminder = self.ask("Я же написал!")
        self.assertIn("стоимость", reminder)
        self.assertNotIn(first.splitlines()[0], reminder)
        self.assertNotIn("Как забрали", reminder)
        self.assertIn("ст. 158", self.ask("Она стоила 15 тысяч рублей."))

    def test_counter_force_prompts_for_context_before_the_medical_report(self):
        self.hits()
        first = self.ask("Двое начали толкать меня и лезть в драку. Я одного ударил, он упал.")
        self.assertIn("нападение", first)
        self.assertNotIn("заключении эксперта", first)
        second = self.ask("Оно уже закончилось.")
        self.assertNotIn("нападение", second)
        self.assertIn("заключении эксперта", second)

    def test_veto_and_no_previous_draft_in_context(self):
        self.valid = False
        answer = self.ask(FAMILY)
        self.assertNotIn("ст.", answer)
        self.assertIsNone(self.cache.get(FAMILY))
        self.review.assert_called_once()
        self.valid = True
        self.assertIn("ст. 157", self.ask("Уточняю, это было в прошлом году."))
        self.assertNotIn("ст. 157", str(self.steps[-4][1]))

    def test_invented_reference_in_rendered_answer_is_blocked_before_llm(self):
        from dataclasses import replace
        self.ask(FAMILY)
        draft = self.review.call_args.args[0]
        changed = replace(draft, lines=("Предварительно — ст. 999 УК РФ. Неуплата.",))
        count = self.model.call_count
        self.assertFalse(self.bot.validator.verify_review(changed))
        self.assertEqual(self.model.call_count, count)

    def test_invalid_choice_and_incomplete_document(self):
        self.choose = 8
        self.assertIn(NO_MATCH, self.ask(FAMILY))
        self.index.all_docs = {k: v for k, v in self.docs.items() if v["meta"]["article"] != "8"}
        self.assertIn("полноту документа", self.ask("Новая ситуация. Кто-то подделал паспорт."))

    def test_disappearance_and_unrelated_legal_terms_are_not_enough(self):
        self.hits("106", "232", "158")
        for i, text in enumerate(("Мать пропала.", "Не отвечает на звонки.", "Деньги не пропадали.")):
            self.assertNotIn("ст.", self.ask(text, str(i)))
        self.review.assert_not_called()

    def test_denied_verb_cannot_establish_document_forgery(self):
        self.hits("327")
        self.assertNotIn("ст.", self.ask("Мужчина не подделывал паспорт. Он просто нашёл его."))

    def test_false_negative_with_unrelated_quote_does_not_veto_other_facts(self):
        self.evidence = {"Соответствие деяния, предмета, субъекта и потерпевшего диспозиции": "-3"}
        self.assertIn("ст. 157", self.ask(FAMILY))

    def test_stale_cache_is_never_an_authority(self):
        ResponseCache(self.cache.db_path, version="old").set(FAMILY, "ст. 158")
        self.assertIn("ст. 157", self.ask(FAMILY))
        self.assertEqual(self.model.call_count, 4)
        self.assertIn("ст. 157", self.ask(FAMILY, "another"))
        self.assertEqual(self.model.call_count, 4)
        self.ask("Да")
        self.assertEqual(self.model.call_count, 8)

    def test_search_is_repeated_and_can_change_after_correction(self):
        self.hits("157", "260")
        self.assertIn("ст. 260", self.ask("Мужчина срубил деревья в лесу."))
        self.hits("191.1")
        self.choose = 1
        answer = self.ask("Уточняю, он только приобрёл заведомо незаконно заготовленную древесину.")
        self.assertIn("ст. 191.1", answer)
        self.assertNotIn("ст. 260", answer)
        self.assertEqual(self.index.search.call_count, 2)

    def test_two_episodes_use_separate_evidence_and_one_question(self):
        first, second = self.laws["157"].lead, self.laws["260"].lead
        self.index.search.side_effect = [[{**p.doc, "excerpt": p.quote}] for p in (first, second)]
        answer = self.ask("Отец не платил алименты. Отдельно сосед срубил деревья в лесу.")
        self.assertIn("ст. 157", answer)
        self.assertIn("ст. 260", answer)
        self.assertEqual(answer.count("?"), 1)
        self.assertEqual([[f.id for f in call.args[0].episode.fragments] for call in self.review.call_args_list],
                         [[1], [2]])

    def test_medium_harm_does_not_imply_other_special_conditions(self):
        self.hits("113", "114", "118", "115", "318")
        initial = self.ask(COURTYARD)
        self.assertIn("ст. 112", initial)
        self.assertIn("ст. 115", initial)
        self.assertNotIn("ст. 318", initial)
        self.steps.clear()
        answer = self.ask("Эксперт установил вред здоровью средней тяжести.")
        self.assertIn("ст. 112, ч. 2", answer)
        self.assertIn("повреждения имущества", answer)
        self.assertNotIn("ст. 167", answer)
        options = next(p["варианты"] for prompt, p in self.steps if prompt == COMPARE)
        self.assertEqual([o["норма"] for o in options], ["ст. 112, ч. 2, п. «з»"])
        self.assertIn("ст. 167", self.ask("Да, стекло разбито."))
        self.assertIn("если", self.review.call_args.args[0].lines[0].lower())

    def test_amount_must_be_grounded_in_the_correct_reply(self):
        self.hits("260")
        self.evidence = {"если эти деяния совершены в значительном размере": "+1"}
        self.assertIn("ущерба", self.ask("Мужчина незаконно срубил деревья в лесу."))
        initial = self.review.call_args.args[0]
        self.assertTrue(any("размере" in c.name and c.status == Status.UNKNOWN for c in initial.checks))
        self.assertIn("ст. 260, ч. 2", self.ask("Ущерб по методике — 65 тысяч рублей."))
        update = self.review.call_args.args[0]
        supported = [c for c in update.checks if c.impact == "qualifier" and "размере" in c.name]
        self.assertEqual(len(supported), 1)
        self.assertEqual(supported[0].status, Status.CONFIRMED)
        self.assertEqual(supported[0].evidence[0].turn, 2)
        self.assertNotIn("Предварительно", self.ask("Уточняю. По расчёту ущерб 1500 руб."))

    def test_store_shortage_and_price_preserve_note(self):
        self.hits("159", "158")
        self.assertIn("ст. 158", self.ask(SHOP))
        answer = self.ask("Товар больше 5000 стоит")
        self.assertIn("п. 2 примечаний к ст. 158", answer)
        self.assertNotIn("ст. 159", answer)

    def test_several_chapters_with_semantic_verification(self):
        self.hits()
        for i, (story, expected) in enumerate((
                ("Посторонний вскрыл чужое письмо и прочёл его.", "ст. 138, ч. 1"),
                ("Гражданин сознательно сообщил полиции о преступлении, которого не было.", "ст. 306, ч. 1"),
                ("Кассир присвоил вверенные ему деньги.", "ст. 160, ч. 1"),
                ("Похитили ребёнка. Его увезли силой в другую область.", "ст. 126, ч. 1"),
                ("У человека похитили паспорт.", "ст. 325, ч. 2"),
                ("Меня обманули, и я передал обманщику деньги.", "ст. 159, ч. 1"))):
            with self.subTest(story=story):
                self.steps.clear()
                self.assertIn(expected, self.ask(story, str(i)))
                self.assertEqual(self.steps[-1][0], INDEPENDENT_CHECK)
