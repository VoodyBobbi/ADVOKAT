import unittest

from fact_extractor.circumstances import extract_circumstances
from fact_extractor.query_builder import QueryBuilder


class CircumstancesTests(unittest.TestCase):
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
