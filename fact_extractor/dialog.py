"""Восстановление фактов одного случая из реплик пользователя, в том числе после перезапуска."""
import re

from search.morphology import morph

from .circumstances import extract_circumstances, item_question
from .schema import GroupType, HarmSeverity, ViolenceDanger, Visibility

DAMAGE_QUESTION = "Остались ли повреждения имущества после случившегося?"
AGREEMENT_QUESTION = "Договорились ли участники заранее?"
TRANSFER_QUESTION = "Владелец передал имущество именно из-за обмана или злоупотребления доверием?"
DUTY_QUESTION = "Нападение было связано с исполнением потерпевшим должностных обязанностей?"
INJURY_QUESTION = "Какая степень вреда здоровью указана в заключении эксперта?"
DANGER_QUESTION = "Было ли насилие опасным для жизни или здоровья?"
PERSON_FORCE_QUESTION = "Кроме рывка за вещь, применяли ли силу к самому потерпевшему?"
UNPAID_QUESTION = "Был ли среди вынесенных вещей неоплаченный товар из магазина?"
DRIVER_QUESTION = "В этот раз именно вы управляли автомобилем?"
TEST_QUESTION = ("Опьянение установили при освидетельствовании или был отказ выполнить законное "
                 "требование пройти медицинское освидетельствование?")
PRIOR_DRIVING_QUESTION = ("Какое решение было по прошлому эпизоду — административное наказание "
                          "или обвинительный приговор суда?")
DRIVING_HISTORY_QUESTION = ("Было ли раньше наказание за вождение в состоянии опьянения "
                            "или отказ от медицинского освидетельствования?")
OPEN_QUESTION = "Было ли тому, кто забрал имущество, понятно, что окружающие видят хищение?"
METHOD_QUESTION = "Как забрали имущество — незаметно, открыто или его передал сам владелец?"
PRICE_QUESTION = "Какова общая стоимость пропавшего имущества в рублях?"
TAKING_QUESTION = "Что указывает на то, что имущество кто-то забрал?"
OWNER_QUESTION = "Кому принадлежало имущество — гражданину или организации?"
SIGNIFICANCE_QUESTION = "Как потеря отразилась на материальном положении владельца?"
AGE_QUESTION = "Было ли известно, что потерпевший несовершеннолетний?"
ENTRY_QUESTION = "Проживающий возражал против входа в жилище?"
ENTRUSTED_QUESTION = "Собственник вверил имущество тому, кто им распорядился?"
USE_QUESTION = "Машину взяли только на время, без цели присвоить?"
MOVE_QUESTION = "Человека насильно увезли в другое место?"
VIOLENCE_QUESTION = "При проникновении угрожали именно физическим насилием?"
FIRE_QUESTION = "Создавал ли огонь опасность для людей или другого имущества?"
INTENT_QUESTION = "Имущество повредили намеренно?"
PRIOR_QUESTION = "Было ли у этого лица административное наказание за мелкое хищение?"
KNOWLEDGE_QUESTION = "Человек знал, что сведения ложные?"
SECRET_QUESTION = "Эти сведения составляли личную или семейную тайну?"
PUBLIC_QUESTION = "Где именно распространили сведения?"
_YES_NO = {
    DAMAGE_QUESTION: "damage",
    AGREEMENT_QUESTION: "agreement",
    TRANSFER_QUESTION: "transfer",
    DUTY_QUESTION: "official_duty",
    OPEN_QUESTION: "open_taking",
    DANGER_QUESTION: "danger",
    PERSON_FORCE_QUESTION: "force_used",
    UNPAID_QUESTION: "unpaid",
    DRIVER_QUESTION: "driving",
    TEST_QUESTION: "intoxication_established",
    DRIVING_HISTORY_QUESTION: "prior_impaired",
    AGE_QUESTION: "known_age",
    ENTRY_QUESTION: "against_will",
    ENTRUSTED_QUESTION: "entrusted",
    USE_QUESTION: "temporary_use",
    MOVE_QUESTION: "forced_move",
    VIOLENCE_QUESTION: "violence_threat",
    FIRE_QUESTION: "fire_danger",
    INTENT_QUESTION: "damage_intent",
    PRIOR_QUESTION: "prior_petty",
    KNOWLEDGE_QUESTION: "knowing",
    SECRET_QUESTION: "private_secret",
}
_CONTINUATION = re.compile(
    r"^(?:а если|а что|а он|и он|еще|тогда|уточн\w*|дополн\w*|продолж\w*|по этому поводу|"
    r"ну (?:я|так|вот)|я (?:же|уже|имею в виду|имела? в виду)|то есть|в том же|тот же|"
    r"на самом деле|оказывается|по заключению|эксперт\w*|выяснилось|поправка|ошиб\w*|"
    r"стоимост\w*|цена|сумма|ущерб|вред|по экспертизе|врач|теперь|потом|после этого|"
    r"на (?:записи|видео|камере)|по записям|по словам (?:свидетел\w*|очевидц\w*))\b", re.I,
)


TOPIC_RESET_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"^(?:(?:ок(?:ей)?|хорошо|ладно)[\s.,!]+)?(?:давай(?:те)?\s+)?"
        r"(?:другую|новую|другая|новая)(?:\s+(?:ситуацию|тему|историю))?(?=\s*[:,.!?—–-]|\s*$)",
        r"\bнов(?:ая|ую)\s+ситуац(?:ия|ию|ии)\b",
        r"\bнов(?:ая|ую)\s+тем(?:а|у|е)\b",
        r"\b(?:нов(?:ый|ого)|друг(?:ой|ого))\s+случа(?:й|я)\b",
        r"\b(?:новое|другое)\s+дело\b",
        r"\bдруг(?:ая|ую)\s+ситуац(?:ия|ию|ии)\b",
        r"\bдруг(?:ая|ую)\s+тем(?:а|у|е)\b",
        r"\bнач(?:нем|нём|ать)\s+заново\b",
        r"\bс\s+нуля\b",
        r"\bочисти\s+память\b",
        r"\bсбрось\s+память\b",
        r"\bзабудь\s+прошл(?:ое|ую)\b",
        r"\bне\s+связано\s+с\s+прошл",
    ]
]


def extract_topic_reset_query(query: str) -> tuple[bool, str]:
    query = query.strip()
    for pattern in TOPIC_RESET_PATTERNS:
        match = pattern.match(query)
        if match:
            rest = query[match.end():].lstrip(" \t\n\r.,:;!?—–-")
            return True, rest
    return False, query


def _short_account(text):
    """Распознаём новое действие с собственным объектом вне словаря событий."""
    words = re.findall(r"[а-я]+", text)
    if not 2 <= len(words) <= 8 or text.endswith("?"):
        return False
    analyzer = morph()
    if not analyzer:
        return False
    start = 0
    if words[:2] == ["у", "меня"] or words[0] in {"в", "на", "из"}:
        start = 2
    elif words[0] in {"я", "мы"} or analyzer.parse(words[0])[0].tag.POS == "NOUN":
        start = 1
    if start + 1 >= len(words):
        return False
    action = analyzer.parse(words[start])[0]
    if not {"VERB", "past", "tran"} <= action.tag.grammemes:
        return False
    # Сообщения о последствиях, обращении за помощью и показаниях дополняют дело.
    if action.normal_form in {"видеть", "увидеть", "получить", "вызвать", "дать", "написать", "подать",
                               "вернуть", "оплатить", "найти"}:
        return False
    return any(p.tag.POS == "NOUN" and p.tag.case == "accs" for p in analyzer.parse(words[start + 1]))


def standalone_story(text, *, within_turn=False):
    """Самостоятельный рассказ отделяем от дополнений, в том числе длинных."""
    clean = text.casefold().replace("ё", "е").strip()
    if _CONTINUATION.match(clean):
        return False
    # Вводное «да» в новом рассказе не обязательно отвечает на прошлый вопрос.
    intro = re.match(r"^(?:да|нет|а|и)\b[.,!\s]*", clean)
    if intro:
        clean = clean[intro.end():]
        if len(clean.split()) < 8 or _CONTINUATION.match(clean):
            return False
    length = len(clean.split())
    if clean.startswith(('«', '"')) and clean.rstrip(".!?").endswith(('»', '"')) and length >= 12:
        return True
    facts = extract_circumstances(clean)
    if facts.get("driving_context") or facts.get("driving") and facts.get("possible_intoxication"):
        return True
    if intro and not re.search(r"[.!?]\s+", clean):
        return False
    if any(facts.get(key) for key in ("report_crime", "confinement", "person_taken", "misappropriation",
                                       "killing", "home_entry", "vehicle_use", "demand_property", "correspondence",
                                       "threat_to_life", "spread", "prepayment_dispute", "safe_account_transfer",
                                       "animal_harm")):
        return True
    actions = {e["action"] for e in facts.get("events", [])}
    if not actions.intersection({"удар", "завладение", "толчок", "захват", "требование"}) and not (
            facts.get("missing_property") or facts.get("deception") and facts.get("transfer")):
        if facts.keys() & {"object_value", "damage_value", "victim_harm_severity", "damage", "expert_pending"}:
            return False
    elif re.match(r"^(?:меня|у меня|вчера|в магазине|сосед\w*|незнаком\w*|какой-то|мужчин\w*|парень|девушк\w*|"
                  r"прохожий|водител\w*)\b", clean):
        return True
    elif not within_turn and re.match(r"^(?:я|мы)\b", clean) and not re.search(
            r"\b(?:он|она|они|его|ее|ему|ей|их|им|него|нее|них)\b", clean):
        return True
    if re.match(r"^(?:он|она|они|его|ее|ему|ей|их|им)\b", clean):
        return False
    if not within_turn and not intro and not facts.get("transfer") and _short_account(clean):
        return True
    # Внутри рассказа длина фразы и союз сами по себе не подтверждают смену события.
    return not within_turn and length >= 8 and bool(re.search(r"[.!?]\s+|,\s+(?:а|но|и)\s+", clean))


def _short_reply(text, last_answer):
    """«Да» относится только к последнему заданному программой закрытому вопросу."""
    reply = text.casefold().replace("ё", "е").strip(" .!,")
    if last_answer.endswith(PRIOR_DRIVING_QUESTION):
        if re.search(r"\b(?:административн\w*|постановление|по коап)\b", reply):
            return {"prior_decision": "административное"}
        if re.search(r"\b(?:приговор\w*|уголовн\w*|судим\w*)\b", reply):
            return {"prior_decision": "судимость"}
    if last_answer.endswith(PERSON_FORCE_QUESTION) and re.search(r"\bтолько (?:за )?(?:вещь|сумку|рюкзак)\b", reply):
        return {"force_used": False}
    if reply in {"да", "нет", "не было", "были", "было"} or reply.startswith(("да,", "нет,", "да.", "нет.")):
        for question, key in _YES_NO.items():
            if last_answer.endswith(question):
                yes = re.split("[,.]", reply, maxsplit=1)[0] in {"да", "были", "было"}
                if key == "danger":
                    danger = ViolenceDanger.DANGEROUS if yes else ViolenceDanger.NOT_DANGEROUS
                    return {"violence_danger": danger.value}
                if key == "open_taking":
                    visibility = Visibility.SEEN if yes else Visibility.NOT_SEEN
                    return {"open_taking": yes, "visibility": visibility.value}
                return {key: yes}
    if last_answer.endswith(OWNER_QUESTION):
        if reply in {"мне", "его", "мое", "гражданину", "человеку", "физическому лицу"}:
            return {"owner": "гражданин"}
    if last_answer.endswith(SIGNIFICANCE_QUESTION) and reply in {"никак", "незначительно"}:
        return {"significant_loss": False}
    if last_answer.endswith(INJURY_QUESTION):
        if reply in {"нет", "еще нет", "пока нет", "не знаю", "не было"}:
            return {"expert_pending": True}
        for pattern, level in [(r"легк\w*", HarmSeverity.LIGHT), (r"средн\w*", HarmSeverity.MEDIUM),
                               (r"тяжк\w*", HarmSeverity.SEVERE)]:
            if re.fullmatch(pattern, reply):
                return {"victim_harm_severity": level.value}
    return {}


def reply_context(text, last_answer):
    """Передаём проверке только тот вопрос, к которому относится короткий ответ."""
    if _short_reply(text, last_answer):
        return last_answer.splitlines()[-1]
    return ""


def case_facts(query, observed, history):
    facts = {}
    events = []
    last_answer = ""
    last_user = ""
    for message in [*history, {"role": "user", "content": query, "current": True}]:
        if message["role"] != "user":
            last_answer = message["content"]
            continue
        text = message["content"]
        details = observed if message.get("current") else extract_circumstances(text)
        # «Другую собаку» → «Что произошло с собакой?» → «Украл».
        # Дополнение берём только из предыдущей реплики самого человека.
        if (last_answer and last_user and len(text.split()) <= 3
                and last_answer == item_question(last_user)):
            details = extract_circumstances(text.rstrip(" .!") + " " + last_user)
        last_user = text
        updates = {**_short_reply(text, last_answer), **details}
        last_answer = ""
        # У «со двора угнали» объект может быть только в предыдущей реплике.
        if updates.get("driven_away") and facts.get("vehicle_mentioned"):
            updates["vehicle_use"] = True
        if "object_value" in updates and facts.get("damage") and not (
                facts.get("missing_property") or any(e["action"] == "завладение" for e in events)):
            updates["damage_value"] = updates.pop("object_value")
        # Умысел по одному эпизоду сам по себе ничего не сообщает об умысле по второму.
        if ("state_of_mind" in updates and (updates.get("damage") or facts.get("damage"))
                and not (updates.get("force_used") or updates.get("death"))):
            updates["damage_intent"] = updates.pop("state_of_mind") == "умышленно"
        if updates.get("victim_harm_severity"):
            facts.pop("expert_pending", None)
        if updates.get("expert_pending"):
            facts.pop("victim_harm_severity", None)
        if updates.get("agreement") is True:
            updates["group_type"] = GroupType.GROUP_BY_AGREEMENT.value
        if updates.get("agreement") is False:
            updates["group_type"] = GroupType.GROUP.value
        if updates.get("force_used") is False:
            events = [e for e in events if e["action"] not in {"толчок", "удар", "захват"}]
            facts.pop("instrument", None)
            facts.pop("instrument_name", None)
            facts.pop("violence_danger", None)
        if updates.get("taking_denied"):
            events = [e for e in events if e["action"] != "завладение"]
            for key in ("missing_property", "pickpocket_from_person", "concealment"):
                facts.pop(key, None)
        for event in updates.pop("events", ()):
            if event not in events:
                events.append(event)
            if event["action"] == "завладение":
                facts.pop("taking_denied", None)
        facts.update(updates)
    if events:
        facts["events"] = events
    return facts
