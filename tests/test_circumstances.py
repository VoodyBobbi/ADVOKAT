import unittest

from fact_extractor.circumstances import extract_circumstances
from fact_extractor.query_builder import QueryBuilder
from qualification.analysis import assess_case, eligible_candidate
from tests.test_qualification import THEFT, statute


class CircumstancesTests(unittest.TestCase):
    def test_animal_harm_requires_only_animal_targets(self):
        for text in ("Ударил кошку и ушёл.", "Ударил кошку и собаку.", "Кошку ударили. Я позвонил и вызвал врача.",
                     "Ударил кошку. Потом ударил собаку.", "Ударил кошку, но меня не ударил."):
            with self.subTest(text=text):
                self.assertTrue(extract_circumstances(text).get("animal_harm"))
        for text in ("Ударил кошку и меня.", "Ударил кошку. Потом ударил меня.", "Меня и кошку ударили.",
                     "Ударил кошку, собаку и соседа.", "Ударил кошку и ударил человека.", "Кошку не ударили."):
            with self.subTest(text=text):
                self.assertNotIn("animal_harm", extract_circumstances(text))

    def test_taking_keeps_the_method_open(self):
        for text in ("Я украл собаку у соседа.", "Похитили коня.", "Котёнка украли.", "У меня украли шапку и машину.",
                     "Взял щенка и утащил его."):
            with self.subTest(text=text):
                facts = extract_circumstances(text)
                self.assertIn({"action": "завладение"}, facts["events"])
                self.assertNotIn("person_taken", facts)
                self.assertNotIn("visibility", facts)
                _, sources = assess_case(statute(THEFT), text, facts)
                self.assertEqual(sources[0]["meta"]["article"], "41")
                self.assertTrue(sources[0]["article_only"])
                self.assertIn("Как забрали", sources[0]["next_question"])
        for text in ("Своего пса забрал из клиники.", "Вытащил кошку из воды.", "Собаку не украл.",
                     "Утащил свою собаку к ветеринару.",
                     "Похитили ребёнка с собакой.", "У меня украли время."):
            with self.subTest(text=text):
                self.assertNotIn("events", extract_circumstances(text))

    def test_absence_is_not_taking(self):
        for text in ("Повернулся — ни куртки, ни телефона в кармане.", "Ни ключей ни кошелька.",
                     "В сумке не оказалось телефона.", "Кошелька не нашлось.", "Обнаружил пропажу денег."):
            with self.subTest(text=text):
                facts = extract_circumstances(text)
                self.assertTrue(facts.get("missing_property"))
                self.assertNotIn("events", facts)
                self.assertNotIn("pickpocket_from_person", facts)
        for text in ("Не оказалось времени.", "В телефоне не нашлось контактов.",
                     "Не обнаружил пропажу денег.", "Ни денег, ни телефона не брал.",
                     "Не трогал ни телефона, ни кошелька.", "Ни матери, ни дочери дома."):
            with self.subTest(text=text):
                self.assertNotIn("missing_property", extract_circumstances(text))

    def test_prepayment_and_blocking_are_grounds_for_a_question(self):
        text = ("Продавец просил предоплату 10 тысяч, чтобы никому другому не отдал. "
                "Я перевела, а он меня в чс кинул и удалил объявление.")
        facts = extract_circumstances(text)
        self.assertTrue(facts["transfer"])
        self.assertTrue(facts["prepayment_dispute"])
        self.assertNotIn("deception", facts)
        docs = statute(THEFT)
        _, sources = assess_case(docs, text, facts)
        self.assertEqual(sources[0]["meta"]["article"], "42")
        self.assertTrue(sources[0]["article_only"])
        self.assertIn("до перевода", sources[0]["next_question"])
        hit = {**sources[0], "excerpt": sources[0]["computed"][2]}
        self.assertTrue(eligible_candidate(hit, facts))
        corrected = {**facts, "deception": False}
        self.assertFalse(eligible_candidate(hit, corrected))
        self.assertIsNone(assess_case(docs, text, corrected))
        for text in ("Перевёл предоплату продавцу.", "Перевёл предоплату, и банк заблокировал карту.",
                     "Я не переводила предоплату, продавец меня заблокировал."):
            with self.subTest(text=text):
                self.assertNotIn("prepayment_dispute", extract_circumstances(text))

    def test_reported_threat_and_fear_are_separate(self):
        for text in ("Орал что зарежет меня и ребёнка.", "Он крикнул: «Я тебя убью!»",
                     "Написал, что меня застрелит."):
            with self.subTest(text=text):
                facts = extract_circumstances(text)
                self.assertTrue(facts.get("threat_to_life"))
                self.assertNotIn("threat_fear", facts)
                self.assertNotIn("death", facts)
        for text in ("Сказал, что не тронет меня.", "Я боюсь, что он меня убьёт.",
                     "Орал, что зарежет курицу.", "Не сказал, что убьёт меня.",
                     "Он угрожал увольнением. Я боюсь, что он меня убьёт."):
            with self.subTest(text=text):
                self.assertNotIn("threat_to_life", extract_circumstances(text))
        self.assertNotIn("threat_fear", extract_circumstances("Я не боюсь."))

    def test_bank_call_and_transfer_need_independent_confirmation(self):
        text = "Мне сказали, что это служба безопасности банка. Я перевёл сбережения на «безопасный счёт»."
        facts = extract_circumstances(text)
        self.assertTrue(facts.get("safe_account_transfer"))
        self.assertNotIn("deception", facts)
        _, sources = assess_case(statute(THEFT), text, facts)
        self.assertEqual(sources[0]["meta"]["article"], "42")
        self.assertTrue(sources[0]["article_only"])
        self.assertIn("получателе", sources[0]["next_question"])
        for text in ("Я перевёл сбережения на резервный счёт.",
                     "Сотрудник банка позвонил. Я не переводил деньги на безопасный счёт.",
                     "Он представился сотрудником банка. Я пришёл в отделение."):
            with self.subTest(text=text):
                facts = extract_circumstances(text)
                self.assertNotIn("safe_account_transfer", facts)
                self.assertNotIn("deception", facts)

    def test_role_of_officer_and_actual_use_of_object(self):
        actor = extract_circumstances("Я полицейский при исполнении, ударил человека рукой.")
        self.assertNotIn("official_target", actor)
        victim = extract_circumstances("Я полицейский. При исполнении меня ударил водитель.")
        self.assertTrue(victim.get("official_target"))
        unused = extract_circumstances("Он схватил монтировку, но ударил меня кулаком.")
        self.assertFalse(unused.get("instrument"))

    def test_group_and_witness_are_different_roles(self):
        facts = extract_circumstances(
            "Вышли двое парней. Один преградил дорогу: «Снимай куртку, а то хуже будет!». "
            "Второй меня толкнул и сдёрнул куртку на глазах у прохожего."
        )
        self.assertEqual(facts["actor_count"], 2)
        self.assertEqual(facts["group_type"], "группа лиц")
        self.assertEqual(facts["witnesses"], ["прохожий"])
        self.assertEqual(facts["visibility"], "видели")
        self.assertTrue(facts["force_used"])
        self.assertTrue(facts["threats"])
        self.assertEqual([e["action"] for e in facts["events"]], ["требование", "толчок", "завладение"])
        self.assertNotIn("pickpocket_from_person", facts)
        self.assertNotIn("violence_danger", facts)
        self.assertNotIn("group", extract_circumstances("Двое свидетелей видели, как он забрал сумку."))
        self.assertNotIn("group", extract_circumstances("У меня украли два велосипеда."))

    def test_explicit_agreement(self):
        self.assertEqual(extract_circumstances("Вдвоём ударили человека.")["actor_count"], 2)
        facts = extract_circumstances("Мы заранее договорились и группой вошли в магазин.")
        self.assertEqual(facts["group_type"], "группа лиц по предварительному сговору")
        self.assertNotIn("actor_count", facts)

    def test_injury_does_not_determine_severity(self):
        for injury, target in [("нос сломан", "нос"), ("сломана рука", "рука"), ("перелом ребра", "ребра")]:
            with self.subTest(injury=injury):
                facts = extract_circumstances(f"Схватил меня за куртку, ударил кулаком. Врач сказал, что {injury}.")
                self.assertEqual(facts["events"][-1], {"action": "перелом", "target": target})
                self.assertNotIn("victim_harm_severity", facts)
                self.assertNotIn("violence_danger", facts)
        facts = extract_circumstances("Насилие, не опасное для жизни. Установлен вред здоровью средней тяжести.")
        self.assertEqual(facts["violence_danger"], "не опасное для жизни")
        self.assertEqual(facts["victim_harm_severity"], "вред средней тяжести")
        for text in ("Это тяжкий вред здоровью?", "Тяжкий вред здоровью не установлен."):
            self.assertNotIn("victim_harm_severity", extract_circumstances(text))

    def test_no_assumption_from_a_missing_object_or_denial(self):
        facts = extract_circumstances("Телефон лежал в кармане. Пропал. Никто меня не толкал и не угрожал.")
        self.assertFalse(facts["force_used"])
        self.assertFalse(facts["threats"])
        self.assertNotIn("pickpocket_from_person", facts)
        self.assertNotIn("events", facts)
        terms = QueryBuilder.build_search_query(facts)
        self.assertNotIn("насилия", terms)
        self.assertNotIn("угроза", terms)
        facts = extract_circumstances("Вытащил телефон из кармана куртки человека. Никто не видел.")
        self.assertTrue(facts["pickpocket_from_person"])
        self.assertEqual(facts["visibility"], "не видели")
        self.assertIn("при потерпевшем", QueryBuilder.build_search_query(facts))

    def test_structured_fields_are_used_as_search_terms(self):
        terms = QueryBuilder.build_search_query({
            "force_used": True, "group": True, "group_type": "группа лиц", "threats": True,
            "victim_harm_severity": "легкий вред", "weapon": "неизвестно", "raw_text": "личные данные",
        })
        for word in ("применение насилия", "группа лиц", "угроза", "легкий вред"):
            self.assertIn(word, terms)
        self.assertNotIn("неизвестно", terms)
        self.assertNotIn("личные данные", terms)
