"""Локальные признаки служат только поиску. Связь между событием и предметом обязательна."""
import unittest

from fact_extractor.circumstances import extract_circumstances


def _actions(facts):
    return {event["action"] for event in facts.get("events", ())}


class AmbiguityTests(unittest.TestCase):
    def test_absence_without_material_subject_is_not_property_loss(self):
        for text in (
            "Она пару дней работала и снова пропала.",
            "Исчезли двое врачей с оборудованием.",
            "У меня пропал голос.",
            "В телефоне пропала связь.",
            "Пропало время на табло.",
            "У матери не хватает времени.",
            "У команды пропала сумма баллов.",
            "Мать со смартфоном пропала.",
            "Мать купила телефон, а потом пропала.",
            "Дочь с деньгами ушла из дома. Она исчезла.",
            "Пропали дети с рюкзаками.",
            "Из магазина ничего не пропало.",
            "Ребёнок пропал у магазина.",
            "Связь с телефоном пропала.",
            "Снова пропала.",
        ):
            with self.subTest(text=text):
                facts = extract_circumstances(text)
                self.assertNotIn("missing_property", facts)
                self.assertNotIn("person_taken", facts)
                self.assertNotIn("завладение", _actions(facts))

    def test_material_subject_can_precede_or_follow_predicate(self):
        for text in (
            "Телефон матери пропал.",
            "У матери пропал телефон.",
            "У матери пропала сумма денег.",
            "Со счёта пропало пять тысяч рублей.",
            "Со склада исчезли три коробки товара.",
            "Мой смартфон со стола пропал.",
            "В кассе обнаружили недостачу денег.",
            "При инвентаризации не хватает трёх ценных вещей.",
            "Мать снова пропала. У меня пропал кошелёк.",
        ):
            with self.subTest(text=text):
                facts = extract_circumstances(text)
                self.assertTrue(facts.get("missing_property"))
                self.assertNotIn("завладение", _actions(facts))

    def test_hypothesis_dispute_or_question_does_not_confirm_a_fact(self):
        for text in (
            "Неизвестно, пропал ли телефон.",
            "Телефон не исчез.",
            "Пропажи телефона не было.",
            "У вас украли кошелёк?",
            "Может быть, она похитила ребёнка.",
            "Если бы кто-то тайно взял сумку, я бы заметил.",
            "Боюсь, что он мог ударить меня.",
            "Допустим, сосед ударил полицейского при исполнении.",
            "Брат не забрал телефон.",
        ):
            with self.subTest(text=text):
                facts = extract_circumstances(text)
                self.assertNotIn("missing_property", facts)
                self.assertNotIn("person_taken", facts)
                self.assertNotIn("official_target", facts)
                self.assertFalse(_actions(facts))

    def test_person_is_not_an_item_carried_with_them(self):
        for text in (
            "Похитили ребёнка с паспортом.",
            "Мать похитили с телефоном.",
            "У родителей похитили девятилетнюю дочь.",
            "У больницы похитили врача.",
            "Меня похитили.",
        ):
            with self.subTest(text=text):
                facts = extract_circumstances(text)
                self.assertTrue(facts.get("person_taken"))
                self.assertTrue(facts.get("forced_move"))
                self.assertNotIn("personal_document", facts)
                self.assertNotIn("завладение", _actions(facts))

    def test_person_can_own_the_object_of_an_action(self):
        for text in (
            "Телефон ребёнка похитили.",
            "У сына похитили смартфон.",
            "Похитили телефон врача.",
            "У девочки похитили паспорт.",
        ):
            with self.subTest(text=text):
                facts = extract_circumstances(text)
                self.assertIn("завладение", _actions(facts))
                self.assertNotIn("person_taken", facts)
                self.assertNotIn("forced_move", facts)
                self.assertEqual(bool(facts.get("personal_document")), "паспорт" in text)

    def test_separate_objects_are_not_merged(self):
        facts = extract_circumstances("Похитили человека. Позднее у него тайно украли кошелёк.")
        self.assertTrue(facts.get("person_taken"))
        self.assertIn("завладение", _actions(facts))
        for text in ("Из школы забрала дочку.", "Похитили животное.", "У врача пропал телефон."):
            self.assertNotIn("person_taken", extract_circumstances(text))

    def test_return_and_denial_require_the_right_object(self):
        self.assertNotIn("taking_denied", extract_circumstances("Телефон пропал, а мать нашлась."))
        self.assertNotIn("taking_denied", extract_circumstances("Телефон не нашёлся."))
        self.assertTrue(extract_circumstances("Кошелёк нашёлся.")["taking_denied"])

    def test_threat_is_not_its_realization(self):
        facts = extract_circumstances("Посторонний угрожал причинить тяжкий вред здоровью.")
        self.assertTrue(facts.get("threat_to_life"))
        self.assertNotIn("victim_harm_severity", facts)
        self.assertNotIn("danger_signs", extract_circumstances("Насилие не опасное для жизни."))
