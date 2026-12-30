"""Регрессии на коротких вымышленных редакциях, без Ollama и пользовательских файлов."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

with patch("dotenv.load_dotenv"):
    from application.rag import RAGAssistant
    from application.service import QueryService
    from application.validator import INSUFFICIENT, Validator
    from documents.docx_reader import Block
    from documents.references import select_ids
    from documents.structure import chunk_document, locations, norm_label
    from fact_extractor.circumstances import extract_circumstances
    from fact_extractor.dialog import case_facts
    from fact_extractor.money import extract_price, exceeds, ruble_values
    from llm.context_budget import ModelContext
    from storage.cache import ResponseCache
    from storage.db_logger import DatabaseLogger


THEFT = (
    "Статья 41. Кража",
    "1. Кража, то есть тайное хищение чужого имущества, -",
    "наказывается штрафом до ста тысяч рублей.",
    "2. Кража, совершённая:",
    "а) группой лиц по предварительному сговору;",
    "б) с незаконным проникновением в помещение либо иное хранилище;",
    "в) с причинением значительного ущерба гражданину;",
    "г) из одежды, сумки или другой ручной клади при потерпевшем.",
    "3. Кража, совершённая:",
    "а) с незаконным проникновением в жилище;",
    "в) в крупном размере;",
    "г) с банковского счёта.",
    "4. Кража, совершённая:",
    "б) в особо крупном размере.",
    "Примечания. 1. Хищением признаётся безвозмездное изъятие чужого имущества.",
    "2. Значительный ущерб гражданину определяется с учётом его имущественного положения, "
    "но не может составлять менее семи тысяч рублей.",
    "4. Крупным размером признаётся стоимость, превышающая четыреста тысяч рублей, "
    "а особо крупным — два миллиона рублей.",
    "Статья 41.1. Мелкое хищение",
    "Мелкое хищение, совершённое лицом, подвергнутым административному наказанию за мелкое хищение, "
    "предусмотренное частью 2 статьи 7.27 Кодекса Российской Федерации об административных правонарушениях.",
    "Статья 42. Мошенничество",
    "1. Мошенничество, то есть хищение чужого имущества путём обмана или злоупотребления доверием.",
    "Статья 43. Грабёж",
    "1. Грабёж, то есть открытое хищение чужого имущества.",
)
ASSAULT = (
    "Статья 50. Умышленное причинение лёгкого вреда здоровью",
    "1. Умышленное причинение лёгкого вреда здоровью, вызвавшего кратковременное расстройство здоровья.",
    "2. То же деяние:",
    "д) с применением оружия или предметов, используемых в качестве оружия.",
    "Статья 51. Умышленное причинение средней тяжести вреда здоровью",
    "1. Умышленное причинение средней тяжести вреда здоровью, вызвавшего длительное расстройство здоровья.",
    "2. То же деяние:",
    "е) с применением оружия или предметов, используемых в качестве оружия.",
    "Статья 52. Повреждение имущества",
    "1. Умышленное повреждение чужого имущества, повлекшее причинение значительного ущерба.",
    "Статья 53. Применение насилия в отношении представителя власти",
    "1. Насилие в отношении представителя власти в связи с исполнением им должностных обязанностей.",
    "2. Применение насилия, опасного для здоровья.",
    "Примечание. Представителем власти признаётся должностное лицо.",
)
SHOP = ("В торговом зале при подсчёте не хватает трёх дорогих товаров. Камера у входа показывает, "
        "как посетитель стоял у стеллажа, когда продавец отвернулся, а потом быстро вышел.")
COURTYARD = ("Мы во дворе не разъехались на узкой дорожке. Водитель вышел, начал стучать по моему стеклу. "
             "Он схватил с заднего сиденья монтировку и ударил меня по руке. "
             "В больнице гипс наложили — трещина в кости.")


def statute(lines, title="Уголовный кодекс РФ", version="uk"):
    docs = chunk_document([Block(line) for line in lines])
    for n, doc in enumerate(docs):
        doc["meta"].update(title=title, label=title, version=version, ordinal=n, kind="кодекс",
                           number="", issued="", revision="", part="")
    return {f"{version}:{n}": doc for n, doc in enumerate(docs)}


class CalculatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.db = DatabaseLogger(Path(self.temp) / "logs.db")
        self.ctx = ModelContext(8192, len)
        self.index = Mock(has_uk=True)
        self.index.all_docs = statute(THEFT + ASSAULT)
        self.check = self.enterContext(patch("application.validator.call_chat", return_value='{"valid":true}'))
        self.llm = self.enterContext(patch("application.rag.call_chat", side_effect=AssertionError("лишняя генерация")))
        self.service = self.start()

    def start(self):
        rag = RAGAssistant(self.index, self.ctx, self.db, version="v1")
        cache = ResponseCache(Path(self.temp) / "cache.db", version="v1")
        return QueryService(rag, cache, self.db, Validator(self.ctx))

    def ask(self, query, user="one"):
        return self.service.answer_query(query, user, "test", "test")

    def test_price_followup_uses_story_and_notes_after_restart(self):
        first = self.ask(SHOP)
        self.assertIn("ст. 41 УК РФ", first)
        self.assertIn("стоимость", first)
        self.assertNotIn("ч. 1", first)
        self.assertEqual(first.count("?"), 1)
        self.service = self.start()
        second = self.ask("товар больше 5000 стоит")
        for wanted in ("ст. 41 УК РФ", "7 000 руб", "гражданину", "имущественного положения",
                       "п. 2 примечаний к ст. 41"):
            self.assertIn(wanted, second)
        for rejected in ("ст. 42", "ст. 43", "ч. 2, п.", "мошенничество", "2 500", "5 000 руб"):
            self.assertNotIn(rejected, second)
        self.assertEqual(second.count("?"), 1)
        self.check.assert_not_called()
        self.llm.assert_not_called()

    def test_clear_switch_and_separate_property_damage(self):
        self.ask(SHOP)
        self.ask("больше 5000")
        first = self.ask(COURTYARD)
        for wanted in ("ст. 50, ч. 2, п. «д»", "ст. 51, ч. 2, п. «е»", "заключении эксперта"):
            self.assertIn(wanted, first)
        self.assertEqual(first.count("?"), 1)
        for rejected in ("ст. 41", "ст. 53", "ст. 52", "представител"):
            self.assertNotIn(rejected, first)
        second = self.ask("По экспертизе вред средней тяжести")
        self.assertIn("ст. 51", second)
        self.assertNotIn("ст. 50", second)
        self.assertIn("повреждения имущества", second)
        self.assertNotIn("ст. 52", second)
        third = self.ask("Да")
        self.assertIn("ст. 52", third)
        self.assertIn("значительный ущерб", third)
        self.assertIn("сумма ущерба", third)
        fourth = self.ask("Уточняю, стекло целое, повреждений нет")
        self.assertNotIn("ст. 52", fourth)
        self.assertNotIn("повреждения имущества", fourth)
        self.llm.assert_not_called()

    def test_no_assumption_from_trauma_or_officer_at_the_scene(self):
        for i, status in enumerate(("Потом приехал полицейский при исполнении.", "Представителя власти не было.",
                                    "Пристав видел удар.", "Меня ударил полицейский при исполнении.",
                                    "Он не ударил полицейского при исполнении.",
                                    "А если бы он ударил полицейского при исполнении?")):
            answer = self.ask("Водитель ударил меня по руке. Трещина в кости. " + status, str(i))
            self.assertIn("ст. 50", answer)
            self.assertIn("ст. 51", answer)
            self.assertNotIn("ст. 53", answer)
            self.assertNotIn("ч. 2", answer)
        answer = self.ask("Человек ударил полицейского при исполнении его обязанностей.", "official")
        self.assertIn("ст. 53", answer)
        self.assertNotIn("ст. 51", answer)

    def test_explicit_new_short_story_resets_history_even_after_restart(self):
        for i, prefix in enumerate(("Новая ситуация", "Другой случай", "Новое дело")):
            user = str(i)
            self.ask("Водитель ударил меня по руке.", user)
            self.ask(f"{prefix}. Тайно украли телефон.", user)
            self.service = self.start()
            answer = self.ask("9000 рублей", user)
            self.assertIn("ст. 41, ч. 1", answer)
            self.assertNotIn("ст. 43", answer)
            self.assertNotIn("ст. 51", answer)

    def test_fact_before_the_question_is_kept(self):
        answer = self.ask("Водитель ударил меня. По экспертизе вред средней тяжести, какая статья?")
        self.assertIn("ст. 51, ч. 1", answer)
        self.assertNotIn("ст. 50", answer)
        self.assertNotIn("?", answer)

    def test_do_not_mix_people_or_cases(self):
        self.ask(COURTYARD)
        self.ask(SHOP, "two")
        self.assertIn("ст. 50", self.ask("лёгкий"))
        self.assertIn("ст. 41", self.ask("8000 руб.", "two"))
        self.assertIn("ст. 41", self.ask("Новая ситуация. У меня тайно украли велосипед."))
        self.assertNotIn("ст. 50", self.ask("Велосипед стоил 45 тысяч рублей."))

    def test_injury_followups_and_correction(self):
        self.ask(COURTYARD)
        answer = self.ask("Заключения пока нет")
        self.assertIn("Как долго", answer)
        self.assertNotIn("ст. 53", answer)
        answer = self.ask("Эксперт определил лёгкий вред здоровью.")
        self.assertIn("ст. 50", answer)
        self.assertNotIn("ст. 51", answer)
        answer = self.ask("Уточню, вред здоровью средней тяжести.")
        self.assertIn("ст. 51", answer)
        self.assertNotIn("ст. 50", answer)

    def test_fraud_needs_a_method_not_a_price(self):
        self.ask("Он обманул меня, и я передал ему свой кошелёк.")
        self.assertIn("ст. 42", self.ask("В нём было больше 8000 рублей."))
        self.assertNotIn("ст. 42", self.ask("Нет, обмана не было, он тайно забрал кошелёк сам."))
        self.assertIn("ст. 41", self.ask("Всего 8150 рублей."))
        self.assertIn("ст. 43", self.ask("Новая ситуация. У меня открыто выхватили рюкзак."))

    def test_values_relative_to_uploaded_thresholds(self):
        for i, (price, expected, excluded) in enumerate((
            ("400 000 руб.", "ст. 41", "ч. 3"),
            ("400001 руб.", "ч. 3, п. «в»", "ч. 4"),
            ("2 млн руб.", "ч. 3, п. «в»", "ч. 4"),
            ("более двух миллионов рублей", "ч. 4, п. «б»", "ч. 3"),
            ("не более 400 000 руб.", "ст. 41", "ч. 3"),
        )):
            with self.subTest(price=price):
                answer = self.ask(f"У меня тайно украли имущество стоимостью {price}", str(i))
                self.assertIn(expected, answer)
                self.assertNotIn(excluded, answer)
                self.assertNotIn("100 000", answer)
                self.assertNotIn("ст. 42", answer)
        self.assertIn("п. 4 примечаний", self.ask("Тайно украли 450 тысяч рублей.", "extra"))

    def test_even_an_uploaded_other_code_is_not_a_source_of_qualification(self):
        self.index.all_docs.update(statute([
            "Статья 7.27. Мелкое хищение",
            "1. Мелкое хищение стоимостью не более одной тысячи рублей путём кражи.",
            "2. Мелкое хищение стоимостью более одной тысячи, но не более трёх тысяч рублей путём кражи.",
        ], "Кодекс Российской Федерации об административных правонарушениях", "admin"))
        answer = self.ask("У меня тайно украли 2800 рублей.")
        self.assertNotIn("3 000 руб", answer)
        self.assertNotIn("КоАП РФ", answer)
        self.assertIn("не указан", answer)
        self.assertNotIn("ст. 41.1", answer)
        self.assertNotIn("административное наказание", answer)
        self.assertNotIn("3 000 руб", self.ask("Уточню, всего 3500 рублей."))
        other = self.ask("У меня тайно вытащили из кармана 2100 рублей.", "other")
        self.assertIn("ч. 2, п. «г»", other)
        self.assertNotIn("КоАП РФ", other)

    def test_significant_loss_is_not_a_petty_theft_cutoff(self):
        for amount in (2800, 6999, 7000):
            answer = self.ask(f"У меня тайно украли {amount} рублей.", str(amount))
            self.assertNotIn("ст. 41.1", answer)
            self.assertNotIn("наказание", answer)
        answer = self.ask("У меня тайно украли имущество. Это признали мелким хищением.")
        self.assertIn("ст. 41.1", answer)
        self.assertIn("административное наказание", answer)
        self.assertNotIn("ст. 41.1", self.ask("Нет"))

    def test_exact_note_and_its_internal_reference(self):
        notes = tuple(line.replace("определяется", "за исключением статьи 42 определяется") for line in THEFT)
        self.index.all_docs = statute(notes)
        self.index.search.return_value = list(self.index.all_docs.values())
        text = self.ask("Что написано в п. 2 примечаний к ст. 41 УК РФ?")
        self.assertIn("за исключением статьи 42", text)
        self.assertIn("п. 2 примечаний к ст. 41 УК РФ", text)
        self.llm.assert_not_called()

    def test_direct_questions_keep_amount_and_source_together(self):
        answer = self.ask("С какой суммы крупный размер кражи по ст. 41 УК РФ?")
        for expected in ("400 000 руб", "2 000 000 руб", "п. 4 примечаний к ст. 41"):
            self.assertIn(expected, answer)
        self.assertNotIn("п. 1 примечаний", answer)
        self.assertNotIn("7 000", answer)
        answer = self.ask("Каковы пороги кражи по УК РФ?", "direct")
        for expected in ("7 000 руб", "гражданину", "п. 2 примечаний", "ст. 41.1", "не найден"):
            self.assertIn(expected, answer)
        answer = self.ask("Чем отличается кража от мошенничества?", "compare")
        self.assertIn("тайное хищение", answer)
        self.assertIn("обмана", answer)
        self.assertIn("ст. 41, ч. 1", answer)
        self.assertIn("ст. 42, ч. 1", answer)
        self.llm.assert_not_called()

    def test_words_also_have_to_match_the_cited_amount(self):
        source = next(iter(statute(["Статья 1. Условие", "1. До пяти тысяч рублей."]).values()))
        invalid = {"ref": "S1", "text": "До семи тысяч рублей.", "quote": "До пяти тысяч рублей."}
        valid, _ = self.service.validator.validate(json.dumps({"claims": [invalid]}), [{**source, "ref": "S1"}],
                                                    "Какой порог?")
        self.assertFalse(valid)
        self.check.assert_not_called()

    def test_lure_does_not_equal_transfer(self):
        answer = self.ask("Меня обманули для отвлечения внимания, а потом тайно вытащили кошелёк.")
        self.assertIn("ст. 41", answer)
        self.assertNotIn("ст. 42", answer)
        answer = self.ask("В магазине покупатель обманул продавца, чтобы отвлечь его. Пока продавец "
                          "отвернулся, покупатель спрятал товар и ушёл, не заплатив.", "store")
        self.assertIn("ст. 41", answer)
        self.assertNotIn("ст. 42", answer)
        self.assertIn("Как забрали", answer)
        self.assertIn("ст. 41, ч. 1", self.ask("Незаметно", "store"))

    def test_instrument_is_not_stolen_property(self):
        answer = self.ask("Водитель вытащил из багажника монтировку и ударил меня по руке. Трещина в кости.")
        self.assertIn("ст. 51", answer)
        self.assertNotIn("ст. 41", answer)
        self.assertNotIn("ст. 43", answer)

    def test_unknown_price_does_not_start_a_question_loop(self):
        question = self.ask(SHOP).splitlines()[-1]
        self.assertIn("стоимость", question)
        answer = self.ask("Пока не знаю.")
        self.assertNotIn(question, answer)
        self.assertEqual(answer.count("?"), 1)
        self.assertIn("забрал", answer)
        answer = self.ask("На записи видно, что посетитель тайно забрал товар, а затем вышел.")
        self.assertNotIn("только пропажа", answer)
        self.assertIn("ст. 41", answer)

    def test_actor_is_not_property(self):
        past = extract_circumstances("У родственников похитили ребёнка.")
        self.assertTrue(past["person_taken"])
        self.assertNotIn("завладение", {event["action"] for event in past.get("events", [])})

    def test_suggested_article_number_does_not_confirm_special_facts(self):
        self.ask(COURTYARD)
        answer = self.ask("А это ст. 53 УК РФ?")
        self.assertIn("не подтверждены", answer)
        self.assertIn("исполнением", answer)
        self.ask(SHOP, "store")
        answer = self.ask("Это подходит под ст. 42 УК РФ?", "store")
        self.assertIn("такой способ не следует", answer)
        self.llm.assert_not_called()

    def test_amount_alone_requires_a_story(self):
        answer = self.ask("Больше 5000 рублей")
        self.assertEqual(answer.count("?"), 1)
        self.assertNotIn("ст.", answer)
        self.assertIn("ст. 41", self.ask("Имущество забрали тайно"))
        self.llm.assert_not_called()

    def test_item_price_not_assumed_to_be_the_total(self):
        first = self.ask("У меня тайно украли две вещи. Каждая стоит 300000 рублей.")
        self.assertIn("общая стоимость", first)
        self.assertNotIn("п. 2 примечаний", first)
        self.assertIn("ч. 3, п. «в»", self.ask("Всего 600 тысяч рублей."))

    def test_generic_law_supplies_condition_and_one_question(self):
        new = statute(["Статья 800. Тестовая норма", "1. Перемещение экспоната, если причинён вред коллекции."])
        self.index.all_docs = new
        doc = next(iter(new.values()))
        self.index.search.return_value = [{**doc, "excerpt": "1. Перемещение экспоната, если причинён вред коллекции"}]
        story = "Человек переместил экспонат из здания музея в другой зал."
        choice = {"ref": "S1", "fact": 1, "element": 1, "missing": 2, "question": "Пострадала ли коллекция?"}
        self.llm.side_effect = ["экспонат", json.dumps(choice)]
        answer = self.ask(story)
        self.assertIn("ст. 800, ч. 1 УК РФ", answer)
        self.assertIn("Пострадала ли коллекция?", answer)
        self.assertTrue(self.index.search.call_args.kwargs["scope"].endswith("УК РФ"))
        self.assertIn("если причинён вред коллекции", self.check.call_args.args[1][-1]["content"])
        for i, bad in enumerate((dict(element=3), dict(missing=7), dict(fact=0), dict(question="Кто? Что?"),
                                 dict(question="Как применить ст. 777?"), dict(ref="S2"))):
            with self.subTest(bad=bad):
                self.llm.side_effect = ["экспонат", json.dumps({**choice, **bad})]
                self.assertEqual(self.ask(story + " " + str(i)), INSUFFICIENT)

    def test_generic_note_changes_the_clause_after_the_amount_is_known(self):
        lead = "1. Перемещение экспоната в значительном размере."
        self.index.all_docs = statute([
            "Статья 800. Перемещение экспоната", lead,
            "2. То же деяние:", "ж) в крупном размере.",
            "3. Те же действия в особо крупном размере.",
            "Примечание. Значительным размером в настоящей статье признаётся ущерб, превышающий "
            "семь тысяч рублей, крупным размером — восемьдесят тысяч рублей, "
            "особо крупным размером — двести тысяч рублей.",
        ])
        doc = next(iter(self.index.all_docs.values()))
        self.index.search.return_value = [{**doc, "excerpt": lead}]
        choice = {"ref": "S1", "fact": 1, "element": 1, "missing": 0, "question": ""}
        self.llm.side_effect = ["экспонат", json.dumps(choice)] * 5
        answer = self.ask("В музее человек переместил экспонат.")
        self.assertIn("сумма в рублях?", answer)
        for price, expected, threshold in [
            ("7000", "не подтверждён", "7 000"),
            ("65000", "ч. 1", "7 000"),
            ("90000", "ч. 2, п. «ж»", "80 000"),
            ("201000", "ч. 3", "200 000"),
        ]:
            answer = self.ask(f"Уточняю. Ущерб {price} рублей.")
            self.assertIn(expected, answer)
            self.assertIn(threshold + " руб", answer)
            self.assertIn("примечани", answer.lower())
            self.assertNotIn("?", answer)
            self.assertEqual(answer.startswith("Предварительно"), price != "7000")
            self.assertIn("превышающий семь тысяч", self.check.call_args.args[1][-1]["content"])

    def test_unrelated_special_article_is_not_a_fallback(self):
        self.index.all_docs = statute(ASSAULT[-4:])
        doc = next(iter(self.index.all_docs.values()))
        self.index.search.return_value = [{**doc, "excerpt": ASSAULT[-3]}]
        self.llm.side_effect = ["насилие в отношении представителя власти", '{"ref":"S1","fact":1}']
        self.assertEqual(self.ask(COURTYARD), INSUFFICIENT)
        self.assertEqual(self.llm.call_count, 1)
        self.check.assert_not_called()


class FactsAndProvisionsTests(unittest.TestCase):
    def test_note_and_clause_have_distinct_coordinates(self):
        docs = statute(THEFT)
        for key in ["п. 2 примечаний к ст. 41", "примечание 2 к статье 41"]:
            ids, exact = select_ids(docs, key)
            self.assertTrue(exact)
            self.assertTrue(ids)
            for item in ids:
                meta = docs[item]["meta"]
                self.assertTrue(any("п. 2 примечаний к ст. 41" == norm_label(meta, path)
                                    for a, b, path in locations(meta)))
        self.assertFalse(select_ids(docs, "ч. 6 ст. 41")[0])

    def test_no_false_amounts_or_thresholds(self):
        self.assertIsNone(extract_price("было три человека и два свидетеля"))
        self.assertIsNone(extract_price("сумма 6000 долларов"))
        self.assertIsNone(extract_price("ст. 158 ук рф, примечание 2"))
        self.assertEqual(ruble_values("ч. 2 статьи 150 и штраф до двух тысяч пятисот рублей."), [2500])
        self.assertEqual(ruble_values("1,5 млн рублей, 8 000 руб. и 3200 ₽"), [1500000, 8000, 3200])
        self.assertIsNone(exceeds(extract_price("более 1000 рублей"), 2000))
        self.assertTrue(exceeds(extract_price("больше 1000 рублей"), 1000))
        self.assertFalse(exceeds(extract_price("не более 1000 рублей"), 1000))
        self.assertEqual(extract_price("3 вещи стоят 8000 рублей")["amount"], "8000")
        self.assertEqual(extract_price("всего 40000 рублей, каждая по 20000 рублей")["amount"], "40000")

    def test_article_status_and_assistant_are_not_evidence(self):
        past = [{"role": "user", "content": SHOP}, {"role": "assistant", "content":
                "Я полицейский при исполнении, меня обманули. Группа, опасное насилие, ущерб 9000."}]
        facts = case_facts("5000", extract_circumstances("5000"), past)
        self.assertTrue(facts["missing_property"])
        self.assertEqual(facts["object_value"]["amount"], "5000")
        for absent in ("official_target", "deception", "group", "force_used", "violence_danger"):
            self.assertNotIn(absent, facts)
