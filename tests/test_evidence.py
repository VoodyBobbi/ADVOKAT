"""Проверка оснований ответа независимо от ранжирования и доступности Ollama."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from documents.provisions import articles
from fact_extractor.semantics import Episode, Fragment, episodes, user_fragments
from qualification.evidence import (Criterion, Status, cited, grounded, label, next_question,
                                    safe_phrase, test_required as assess_required)
from tests.test_qualification import THEFT, statute


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        book = articles(statute(THEFT), "")
        cls.rule = book[0].lead
        cls.point = book[0].find("проникновением", clause="2")
        cls.note = book[0].find("ущерб", note=True)
        cls.other = book[-1].lead

    def setUp(self):
        fragments = user_fragments("Незнакомец тайно забрал сумку. Сумка принадлежала соседу.", [])
        self.episode = Episode(fragments, "", "", "", "", "", "")
        self.act = Criterion("Действие", Status.CONFIRMED, self.rule, fragments[:1], "act")
        self.link = Criterion("Принадлежность", Status.CONFIRMED, self.rule, fragments[1:], "link")
        self.unknown = Criterion("Место", Status.UNKNOWN, self.point, (), "qualifier",
                                 "Где это произошло?", 4)

    def test_only_complete_previous_fine_questions_pass(self):
        for act in ("аналогичное деяние", "неуплату алиментов"):
            for detail in ("", " по тому же решению суда"):
                question = f"Штраф назначили именно за {act}{detail}?"
                self.assertTrue(safe_phrase(question, question=True))
        self.assertFalse(safe_phrase("Штраф назначили именно за другое и теперь грозит новый штраф?", question=True))
        self.assertFalse(safe_phrase("Штраф назначили именно за аналогичное деяние."))

    def test_exact_coordinates_of_point_and_note(self):
        self.assertTrue(cited(self.point, "uk"))
        self.assertEqual(label(self.point), "ст. 41, ч. 2, п. «б»")
        self.assertTrue(cited(self.note, "uk"))
        self.assertIn("п. 2 примечаний", label(self.note))
        for invalid in (
            replace(self.point, path={"clause": "2", "subpoint": "а"}),
            replace(self.point, path={"clause": "3", "subpoint": "б"}),
            replace(self.note, path={"note": "4"}),
            replace(self.rule, doc=self.other.doc),
            replace(self.rule, norm=self.other.norm),
            replace(self.rule, quote=self.other.quote, norm=self.other.norm),
            replace(self.rule, quote=" ", norm=""),
        ):
            with self.subTest(path=invalid.path, quote=invalid.quote):
                self.assertFalse(cited(invalid, "uk"))

    def test_changed_article_version_and_disallowed_sources(self):
        self.assertFalse(cited(self.rule, "previous"))
        doc = self.rule.doc
        for change in ({"article": "43"}, {"commentary": True}, {"repealed": True},
                       {"title": "Семейный кодекс РФ"}, {"version": "old"}):
            with self.subTest(change=change):
                altered = {**doc, "meta": {**doc["meta"], **change}}
                self.assertFalse(cited(replace(self.rule, doc=altered), "uk"))

    def test_preliminary_needs_action_and_link_even_when_qualifier_is_unknown(self):
        self.assertEqual(assess_required([]), Status.UNKNOWN)
        self.assertFalse(grounded(self.episode, [self.act, self.unknown], "uk"))
        checks = [self.act, self.link, self.unknown]
        self.assertEqual(assess_required(checks), Status.UNKNOWN)
        self.assertTrue(grounded(self.episode, checks, "uk"))
        checks[-1] = replace(self.unknown, status=Status.CONTRADICTED, evidence=self.act.evidence)
        self.assertEqual(assess_required(checks), Status.CONTRADICTED)
        self.assertFalse(grounded(self.episode, checks, "uk"))

    def test_alternatives_do_not_cancel_other_mandatory_conditions(self):
        first = replace(self.unknown, name="Помещение", alternative="место", status=Status.CONTRADICTED)
        second = replace(self.unknown, name="Хранилище", alternative="место")
        self.assertEqual(assess_required([first, second]), Status.UNKNOWN)
        rejected = replace(second, status=Status.CONTRADICTED)
        self.assertEqual(assess_required([first, rejected]), Status.CONTRADICTED)
        accepted = replace(second, status=Status.CONFIRMED)
        self.assertEqual(assess_required([first, accepted]), Status.CONFIRMED)
        self.assertEqual(assess_required([first, accepted, replace(self.act, status=Status.CONTRADICTED)]),
                         Status.CONTRADICTED)

    def test_release_and_exclusion_have_different_effects(self):
        for impact, expected in (("release", Status.CONFIRMED), ("exclusion", Status.CONTRADICTED)):
            self.assertEqual(assess_required([self.act, self.link, replace(self.act, impact=impact)]), expected)

    def test_evidence_must_be_literal_and_belong_to_current_episode(self):
        fragment = self.link.evidence[0]
        for evidence in ((), (replace(fragment, turn=5),), (replace(fragment, quote="Сумка моя."),),
                         (Fragment(3, 1, "Другая сумка тоже принадлежала соседу."),)):
            with self.subTest(evidence=evidence):
                self.assertFalse(grounded(self.episode, [self.act, replace(self.link, evidence=evidence)], "uk"))
        blank = Fragment(3, 1, "  ")
        episode = replace(self.episode, fragments=self.episode.fragments + (blank,))
        self.assertFalse(grounded(episode, [self.act, replace(self.link, evidence=(blank,))], "uk"))

    def test_ask_one_new_relevant_question_in_priority_order(self):
        important = replace(self.unknown, impact="required", priority=1, question="Кому принадлежала сумка?")
        invalid = replace(important, question="Где? Когда?")
        known = replace(important, status=Status.CONFIRMED, question="Кто забрал сумку?")
        checks = [self.unknown, invalid, known, important]
        self.assertEqual(next_question(checks, set()), important.question)
        asked = {"Уточните, кому именно принадлежала сумка?"}
        self.assertEqual(next_question(checks, asked), self.unknown.question)
        self.assertEqual(next_question(checks, asked | {self.unknown.question}), "")


class NarrativeTests(unittest.TestCase):
    def test_earlier_conclusion_is_not_evidence_for_short_answer(self):
        history = [
            {"role": "user", "content": "У меня пропал рюкзак."},
            {"role": "assistant", "content": "Вывод по ст. 42 УК РФ.\nВы сами передали рюкзак?"},
        ]
        fragments = user_fragments("Нет. Он оставался в раздевалке.", history)
        self.assertEqual([f.quote for f in fragments], ["У меня пропал рюкзак.", "Нет.",
                                                        "Он оставался в раздевалке."])
        self.assertEqual([f.turn for f in fragments], [1, 2, 2])
        self.assertEqual(fragments[1].display(), {"id": 2, "text": "Нет.", "reply_to": "Вы сами передали рюкзак?"})
        self.assertFalse(fragments[2].question)
        self.assertNotIn("ст. 42", str(fragments))

    @staticmethod
    def scene(actor="", separate=()):
        return dict(actor=actor, act="", target="", context="", limits="", terms="", separate=list(separate))

    def test_independent_episodes_get_separate_summaries_and_evidence(self):
        fragments = user_fragments("Пётр ударил соседа. В другой день Анна подделала паспорт.", [])
        replies = [self.scene("оба"), self.scene("Пётр"), self.scene("Анна")]
        with patch("fact_extractor.semantics.invoke", side_effect=replies) as invoke:
            first, second = episodes(None, None, fragments)
        self.assertEqual((first.actor, second.actor), ("Пётр", "Анна"))
        self.assertEqual((first.fragments, second.fragments), (fragments[:1], fragments[1:]))
        for call, episode in zip(invoke.call_args_list[1:], [first, second], strict=True):
            self.assertEqual(call.args[3], episode.inputs())

    def test_pronoun_does_not_detach_action_from_actor(self):
        fragments = user_fragments("Иван поднял телефон. Он вернул его владельцу.", [])
        with patch("fact_extractor.semantics.invoke", return_value=self.scene("Иван", [2])):
            episode, = episodes(None, None, fragments)
        self.assertEqual(episode.fragments, fragments)

    def test_followup_does_not_turn_source_of_evidence_into_an_episode(self):
        from tests.test_qualification import SHOP
        history = [{"role": "user", "content": SHOP},
                   {"role": "assistant", "content": "Какова стоимость имущества?"}]
        fragments = user_fragments("Товар больше 5000 стоит", history)
        with patch("fact_extractor.semantics.invoke", return_value=self.scene("посетитель", [2])):
            episode, = episodes(None, None, fragments)
        self.assertEqual(episode.fragments, fragments)

    def test_invented_fragment_id_is_rejected(self):
        fragments = user_fragments("Упал на лестнице.", [])
        with patch("fact_extractor.semantics.invoke", return_value=self.scene(separate=[8])):
            with self.assertRaises(ValueError):
                episodes(None, None, fragments)
