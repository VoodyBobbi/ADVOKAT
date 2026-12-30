"""Предварительная квалификация по признакам из действующего локального набора норм."""
from decimal import Decimal
import re

from fact_extractor.dialog import (
    AGE_QUESTION, AGREEMENT_QUESTION, DAMAGE_QUESTION, DANGER_QUESTION, DRIVER_QUESTION,
    DRIVING_HISTORY_QUESTION, DUTY_QUESTION,
    ENTRUSTED_QUESTION, ENTRY_QUESTION, FIRE_QUESTION, INJURY_QUESTION, INTENT_QUESTION,
    KNOWLEDGE_QUESTION, METHOD_QUESTION, MOVE_QUESTION, OPEN_QUESTION, OWNER_QUESTION, PRICE_QUESTION,
    PERSON_FORCE_QUESTION, PRIOR_DRIVING_QUESTION, PRIOR_QUESTION, PUBLIC_QUESTION, SECRET_QUESTION,
    SIGNIFICANCE_QUESTION, TAKING_QUESTION, TEST_QUESTION, TRANSFER_QUESTION, UNPAID_QUESTION,
    USE_QUESTION, VIOLENCE_QUESTION,
)
from fact_extractor.money import display_rubles, exceeds, ruble_values
from fact_extractor.schema import GroupType, HarmSeverity, ViolenceDanger, Visibility
from legal_documents import normalize
from legal_provisions import Assessment, articles
from legal_search import references


def _possible_deception(facts):
    # Подозрительный перевод — повод проверить способ получения денег.
    # Прямое уточнение об отсутствии обмана исключает эту гипотезу.
    return facts.get("deception", facts.get("prepayment_dispute") or facts.get("safe_account_transfer"))


def eligible_candidate(doc, facts, story=""):
    """Поисковое сходство и подсказки моделей не подтверждают особые признаки."""
    law = normalize(doc["meta"]["heading"].splitlines()[-1] + " " + doc.get("excerpt", ""))
    if doc["meta"].get("repealed") or "утратила силу" in law:
        return False
    if facts.get("animal_harm") and ("вреда здоровью" in law or "изнасилование" in law):
        return False
    if "заведомо ложное сообщение об акте терроризма" in law:
        return bool(facts.get("reported_danger"))
    if "заведомо ложный донос" in law or "клевета" in law:
        return facts.get("knowing") is not False
    if "неприкосновенности частной жизни" in law and facts.get("private_secret") is False:
        return False
    if "завладение автомобилем" in law and "без цели хищения" in law:
        if facts.get("theft_reported") and not (facts.get("temporary_use") or facts.get("driven_away")):
            return False
        return facts.get("temporary_use") is not False and bool(facts.get("vehicle_use") or facts.get("vehicle_mentioned"))
    if "присвоение или растрата" in law and facts.get("entrusted") is False:
        return False
    if "проникновение в жилище" in law and "против воли" in law:
        return facts.get("against_will") is not False
    if "представителя власти" in law:
        return bool(facts.get("official_target") and facts.get("official_duty"))
    if facts.get("person_taken") and "хищение чужого имущества" in law:
        return False
    if "угроза убийством" in law and "основания опасаться" in law:
        return bool(facts.get("threat_to_life"))
    if "причинение смерти" in law and facts.get("threats") and not facts.get("death"):
        return False
    if "мошенничество" in law and "обмана" in law:
        return bool(_possible_deception(facts) and facts.get("transfer") is not False)
    if "причинение" in law and "вреда здоровью" in law:
        # Поиск по общей части фразы «вред здоровью» возвращает и привилегированные
        # составы. Сопоставляем именно диспозицию части, включая альтернативы.
        part = normalize(doc.get("excerpt", "")) or law
        levels = {level for level, wording in (
            (HarmSeverity.SEVERE, "тяжкого"), (HarmSeverity.MEDIUM, "средней тяжести"),
            (HarmSeverity.LIGHT, "легкого")) if wording in part.split("вреда здоровью")[0]}
        severity = facts.get("victim_harm_severity")
        if severity and levels and severity not in levels:
            return False
        context = normalize(story)
        if story and any(cue in part and not re.search(pattern, context) for cue, pattern in (
            ("аффекта", r"аффект|волнени|внезапн|издевательств|оскорблен|провокац"),
            ("при превышении пределов необходимой обороны", r"оборон|защищ|отбива|нападен"),
            ("при превышении мер", r"задерж|пойма|передат\w* полици"),
        )):
            return False
    if "умышленное причинение" in law and "вреда здоровью" in law:
        return facts.get("state_of_mind") != "неосторожно" and facts.get("victim_harm_severity") != "нет"
    if "тайное хищение" in law:
        return not facts.get("taking_denied") and facts.get("visibility") != "видели"
    if "повреждение чужого имущества" in law:
        return facts.get("damage") is True and facts.get("damage_intent") is not False
    return True


def _by_definition(book, *terms):
    """Ищем состав по самой диспозиции. Номер статьи и координаты берём только из документа."""
    return next((article for article in book if article.lead
                 and all(term in article.lead.norm for term in terms)), None)


def _group(result, article, facts):
    if not facts.get("group"):
        return
    if facts.get("group_type") == GroupType.ORGANIZED:
        if part := article.find("организованной группой"):
            result.refine(part, "Указано участие организованной группы", article.lead, keep_reason=True)
            return
    part = article.find("группой лиц по предварительному сговору")
    if not part:
        return
    count = facts.get("actor_count")
    persons = {2: "двое", 3: "трое", 4: "четверо", 5: "пятеро"}.get(count, "несколько человек")
    if facts.get("group_type") == GroupType.GROUP_BY_AGREEMENT:
        result.refine(part, f"Действовали {persons} по предварительному сговору", article.lead, keep_reason=True)
    elif "группой лиц," in part.norm:
        result.refine(part, f"Указаны совместные действия группы лиц ({persons})", article.lead, keep_reason=True)
    elif facts.get("agreement") is not False:
        result.add(part, f"Действовали {persons}. Неясно, договорились ли они заранее",
                   base=article.lead, alternative=True)
        result.ask(30, AGREEMENT_QUESTION)


def _open_taking(result, book, facts, actions):
    dangerous = facts.get("violence_danger")
    force = bool(facts.get("force_used") or facts.get("threats"))
    robbery = _by_definition(book, "открытое хищение")
    assault = _by_definition(book, "нападение в целях хищения", "опасного для жизни")
    if robbery and facts.get("carried_out"):
        if facts.get("unpaid") is False:
            result.exclude(robbery.lead, "Хищение товара не подтверждено")
            return
        if "unpaid" not in facts:
            result.ask(2, UNPAID_QUESTION, robbery.lead)
    if robbery and dangerous != ViolenceDanger.DANGEROUS:
        visible = facts.get("visibility") == Visibility.SEEN
        part = robbery.find("насилия, не опасного") if force else None
        known_open = facts.get("open_taking")
        if not part or not known_open and dangerous is None:
            if facts.get("continued_after_notice"):
                text = "Грабёж. После окрика человек отреагировал и продолжил открыто уносить чужую вещь"
            elif known_open:
                text = "Грабёж. Чужое имущество забрали открыто"
            else:
                text = ("Грабёж, если при очевидце действовали заведомо открыто" if visible
                        else "Грабёж, если имущество забрали открыто")
            result.add(robbery.lead, text, article_only=not visible)
        if part:
            detail = "толчок" if "толчок" in actions else "насилие"
            if facts.get("threats"):
                detail = f"{detail} и угроза" if facts.get("force_used") else "угроза"
            if facts.get("carried_out") and detail == "толчок":
                text = ("Грабёж, если толчок помог удержать неоплаченный товар "
                        "и не был опасен для жизни или здоровья")
            else:
                text = f"Грабёж с неопасным насилием или его угрозой. Признак — {detail}"
            result.add(part, text, base=robbery.lead, alternative=not known_open and dangerous is None)
        if facts.get("pulled_item") and "force_used" not in facts and robbery.find("насилия, не опасного"):
            result.ask(4, PERSON_FORCE_QUESTION, robbery.find("насилия, не опасного"))
        _group(result, robbery, facts)
    if assault and force and (dangerous == ViolenceDanger.DANGEROUS or
                              dangerous is None and (facts.get("danger_signs") or facts.get("threat_to_life"))):
        result.add(assault.lead, "Разбой — нападение ради хищения с опасным для жизни или здоровья "
                   "насилием либо его угрозой", alternative=dangerous is None)
        if dangerous == ViolenceDanger.DANGEROUS:
            _group(result, assault, facts)
    if force and dangerous is None and (assault or robbery and robbery.find("насилия, не опасного")):
        result.ask(5, DANGER_QUESTION, assault.lead if assault else robbery.find("насилия, не опасного"))
    elif robbery and not force and not facts.get("open_taking"):
        result.ask(25, OPEN_QUESTION)


def _size(result, article, price):
    """Сопоставляем пункт статьи с относящейся к нему границей в примечании."""
    note = article.find("крупным размером", "превыша", note=True)
    if not price or not note:
        return False
    values = ruble_values(note.norm)
    if not values or exceeds(price, values[0]) is not True:
        return False
    extra = exceeds(price, values[1]) if len(values) == 2 and "особо крупным" in note.norm else None
    term = "в особо крупном размере" if extra else "в крупном размере"
    threshold = values[1] if extra else values[0]
    part = article.find(term)
    if not part:
        return False
    result.add(part, f"Кража {term} при подтверждении тайного хищения", base=article.lead)
    result.add(note, f"Стоимость превышает {display_rubles(threshold)}")
    if extra is None and len(values) > 1:
        result.ask(12, "Какова точная общая стоимость похищенного?")
    return True


def _significant(result, article, facts, price):
    note = article.find("значительный ущерб гражданину", "не может составлять менее", note=True)
    part = article.find("значительного ущерба гражданину")
    if not note or not part:
        return
    values = ruble_values(note.norm)
    if len(values) != 1:
        return
    minimum = values[0]
    text = f"Значительный ущерб гражданину — от {display_rubles(minimum)}"
    if "имущественного положения" in note.norm:
        text += " с учётом его имущественного положения"
    if price and (Decimal(price["amount"]) < minimum and price["relation"] in ("=", "<", "<=")
                  or Decimal(price["amount"]) == minimum and price["relation"] == "<"):
        result.add(note, "Сумма ниже минимума для значительного ущерба гражданину "
                   f"({display_rubles(minimum)}). Предел мелкого хищения в этом примечании не указан")
        return
    if price and facts.get("owner") == "организация":
        return
    if price and Decimal(price["amount"]) >= minimum and price["relation"] in ("=", ">", ">="):
        if facts.get("owner") == "гражданин":
            if facts.get("significant_loss") and price["relation"] == "=":
                result.refine(part, "Кража с причинением значительного ущерба гражданину", article.lead)
            elif "significant_loss" not in facts and "имущественного положения" in note.norm:
                result.ask(22, SIGNIFICANCE_QUESTION, note)
        elif not facts.get("owner"):
            result.ask(23, OWNER_QUESTION, note)
    result.add(note, text)


def _theft(result, book, facts, actions):
    theft = _by_definition(book, "тайное хищение")
    if not theft:
        return
    price = facts.get("object_value")
    if price and price.get("per_item"):
        price = None
    missing = facts.get("missing_property") and "завладение" not in actions
    secret = facts.get("visibility") == Visibility.NOT_SEEN or facts.get("pickpocket_from_person")
    if missing:
        result.ask(15 if facts.get("concealment") else 5, TAKING_QUESTION,
                   theft.find("изъятие", note=True) or theft.lead)
    qualifiers = (
        (facts.get("pickpocket_from_person"), "из одежды",
         "Кража из одежды или ручной клади при потерпевшем"),
        (facts.get("entry_location_type") == "жилище", "незаконным проникновением в жилище",
         "Кража с незаконным проникновением в жилище"),
        (facts.get("entry_location_type") == "помещение", "незаконным проникновением в помещение",
         "Кража с незаконным проникновением в помещение или хранилище"),
        (facts.get("bank_account"), "с банковского счета",
         "Кража с банковского счёта при отсутствии указанного в пункте исключения"),
    )
    has_size = not missing and _size(result, theft, price)
    for value, term, text in qualifiers:
        if value and not missing and (part := theft.find(term)):
            result.add(part, text, base=theft.lead)
    if not result.claims and facts.get("group_type") in {GroupType.GROUP_BY_AGREEMENT, GroupType.ORGANIZED}:
        _group(result, theft, facts)
        if result.claims:
            result.claims[0]["text"] = "Кража. " + result.claims[0]["text"]
    if not result.claims:
        if missing:
            text = "Возможна кража. Известно о пропаже имущества, тайное изъятие пока не подтверждено"
        elif not secret:
            text = "Кража, если чужое имущество забрали тайно"
        else:
            text = "Кража. Чужое имущество забрали тайно"
        result.add(theft.lead, text, article_only=bool(missing or not secret))
    if facts.get("group_type") == GroupType.GROUP:
        _group(result, theft, facts)
    if not price or price.get("relation") != "=":
        note = next((p for p in theft.parts if "note" in p.path and ruble_values(p.norm)
                     and "стоимость" in p.norm), None) or theft.find("значительный ущерб гражданину", note=True)
        if note:
            if not price:
                result.ask(10, PRICE_QUESTION, note)
            else:
                result.ask(18, "Какова точная общая стоимость пропавшего имущества?", note)
    if not has_size and not any(s.get("base") and not s["alternative"] for s in result.sources):
        if price:
            _significant(result, theft, facts, price)
        # Минимум значительного ущерба ничего не говорит о границе мелкого хищения.
        if (facts.get("prior_petty") or facts.get("petty_reported") and "prior_petty" not in facts):
            repeat = _by_definition(book, "мелкое хищение", "подвергнутым административному наказанию")
            if repeat:
                result.add(repeat.lead, "Если хищение мелкое и за прежнее мелкое хищение лицо подвергнуто "
                           "указанному в статье административному наказанию", alternative=True)
                if "prior_petty" not in facts:
                    result.ask(7, PRIOR_QUESTION, repeat.lead)
    if not missing and not secret:
        result.ask(5, METHOD_QUESTION)


def _property_loss(result, book, facts, actions):
    if facts.get("taking_denied") or facts.get("person_taken"):
        return
    if facts.get("personal_document"):
        part = next((p for a in book if (p := a.find("похищение у гражданина паспорта"))), None)
        if part:
            result.add(part, "Похищение личного документа — у гражданина забрали паспорт")
        return
    if facts.get("entrusted_issue"):
        if facts.get("misappropriation") and facts.get("entrusted") is not False:
            article = _by_definition(book, "присвоение или растрата", "вверенного виновному")
            if article:
                _apply(result, article, facts, "Присвоение или растрата — хищение вверенного имущества")
                if "entrusted" not in facts:
                    result.ask(1, ENTRUSTED_QUESTION)
        return
    if facts.get("vehicle_use") and facts.get("temporary_use") is not False and (
        facts.get("temporary_use") or facts.get("against_will") or facts.get("driven_away")
    ):
        article = _by_definition(book, "завладение автомобилем", "без цели хищения")
        if article:
            _apply(result, article, facts, "Угон, если автомобилем завладели неправомерно и без цели хищения")
            if "temporary_use" not in facts:
                result.ask(2, USE_QUESTION)
        return
    if facts.get("demand_property") and facts.get("threats") and "завладение" not in actions:
        article = _by_definition(book, "требование передачи чужого имущества", "под угрозой")
        if article:
            _apply(result, article, facts, "Вымогательство — требование имущества под угрозой")
            if not (facts.get("violence_threat") or facts.get("threat_to_life") or facts.get("threat_content")):
                result.ask(1, "Чем именно угрожали, требуя имущество?")
        return
    took_secretly = "завладение" in actions and (
        facts.get("visibility") == Visibility.NOT_SEEN or facts.get("concealment")
        or facts.get("pickpocket_from_person")
    )
    if _possible_deception(facts) and (facts.get("transfer") or "transfer" not in facts and not took_secretly):
        fraud = _by_definition(book, "хищение чужого имущества", "обмана", "злоупотребления доверием")
        if fraud:
            if "deception" not in facts:
                result.add(fraud.lead, "Возможно мошенничество, если деньги получили путём обмана "
                           "или злоупотребления доверием", article_only=True)
                question = ("Что удалось выяснить в банке о получателе перевода?" if facts.get("safe_account_transfer")
                            else "Что вам сообщили о товаре или услуге до перевода денег?")
                result.ask(2, question, fraud.lead)
            else:
                result.add(fraud.lead, "Мошенничество, если имущество или право на него получили путём обмана "
                           "или злоупотребления доверием", article_only=not facts.get("transfer"))
                if facts.get("transfer") is None:
                    result.ask(2, TRANSFER_QUESTION)
        return
    if ("завладение" in actions or facts.get("missing_property") or facts.get("pickpocket_from_person")):
        if ("завладение" in actions and (facts.get("force_used") or facts.get("threats")
                                         or facts.get("visibility") == Visibility.SEEN)):
            _open_taking(result, book, facts, actions)
        else:
            _theft(result, book, facts, actions)


def _driving(result, book, facts):
    if "driving" not in facts and not facts.get("driving_context"):
        return
    if not (facts.get("possible_intoxication") or "intoxication_established" in facts):
        return
    article = _by_definition(book, "управление автомобилем", "в состоянии опьянения",
                             "подвергнутым административному наказанию")
    if not article:
        return
    lead = article.lead
    if facts.get("driving") is False:
        result.exclude(lead, "По уточнению вы не управляли автомобилем")
        return
    if facts.get("intoxication_established") is False:
        result.exclude(lead, "Состояние опьянения при управлении не подтверждено")
        return
    if facts.get("prior_impaired") is False:
        result.exclude(lead, "Нет сведений о требуемом прежнем наказании или судимости")
        return
    conviction = article.find("имеющим судимость", "в состоянии опьянения")
    decision = facts.get("prior_decision")
    if decision == "судимость" and conviction:
        result.add(conviction, "Если при управлении установлено опьянение и сохраняется судимость "
                   "за одно из преступлений, перечисленных в этой части")
    elif facts.get("prior_impaired"):
        result.add(lead, "Если установлено управление в состоянии опьянения и сохраняется статус лица, "
                   "подвергнутого административному наказанию за такое вождение или отказ от медосвидетельствования")
    else:
        result.add(lead, "Для квалификации управления в состоянии опьянения требуются сведения "
                   "о прежнем наказании или судимости", article_only=True)
    if "driving" not in facts:
        result.ask(1, DRIVER_QUESTION, lead)
    if "intoxication_established" not in facts:
        # Определение может находиться в примечании другой статьи. Проверяем его область действия.
        number = lead.doc["meta"]["article"]
        note = next((p for a in book for p in a.parts if "note" in p.path
                     and "в состоянии опьянения" in p.norm and "медицинского освидетельствования" in p.norm
                     and number in re.findall(r"\b\d+(?:\.\d+)*\b", p.norm)), None)
        if note:
            result.ask(2, TEST_QUESTION, note)
    if "prior_impaired" not in facts:
        result.ask(3, DRIVING_HISTORY_QUESTION, lead)
    elif not decision and conviction:
        result.ask(4, PRIOR_DRIVING_QUESTION, conviction)


def _official_violence(result, book, facts):
    if not (facts.get("official_target") and facts.get("official_duty")):
        return False
    article = _by_definition(book, "в отношении представителя власти", "в связи с исполнением")
    if not article:
        return False
    danger = facts.get("violence_danger")
    part = article.find("насилия, опасного") if danger == ViolenceDanger.DANGEROUS else article.lead
    result.add(part or article.lead, "Насилие в отношении представителя власти в связи с исполнением обязанностей",
               base=article.lead, article_only=not part or not danger)
    if not danger and (part := article.find("насилия, опасного")):
        result.ask(4, DANGER_QUESTION, part)
    return True


def _injuries(result, book, facts):
    if _official_violence(result, book, facts):
        return
    severity = facts.get("victim_harm_severity")
    if facts.get("state_of_mind") == "неосторожно":
        if severity == HarmSeverity.SEVERE:
            article = _by_definition(book, "причинение тяжкого вреда здоровью по неосторожности")
            if article:
                result.add(article.lead, "Указаны тяжкий вред здоровью и неосторожное причинение вреда")
        return
    if severity == HarmSeverity.NONE:
        return
    variants = []
    for level, term, label in [
        (HarmSeverity.MEDIUM, "средней тяжести вреда здоровью", "вреда здоровью средней тяжести"),
        (HarmSeverity.LIGHT, "легкого вреда здоровью", "лёгкого вреда здоровью"),
        (HarmSeverity.SEVERE, "тяжкого вреда здоровью", "тяжкого вреда здоровью"),
    ]:
        if severity and severity != level:
            continue
        if level == HarmSeverity.SEVERE and not severity and not facts.get("danger_signs") and variants:
            continue
        article = _by_definition(book, "умышленное причинение", term)
        if article:
            variants.append((article, label))
    if not variants:
        return
    if not severity:
        if facts.get("expert_pending"):
            if not facts.get("duration_reported") and any("расстройство здоровья" in a.lead.norm for a, _ in variants):
                result.ask(3, "Как долго сохранялось расстройство здоровья после травмы?")
        else:
            result.ask(2, INJURY_QUESTION)
    for i, (article, label) in enumerate(variants):
        used = facts.get("instrument") and article.find("предметов", "в качестве оружия")
        intent = facts.get("state_of_mind") == "умышленно"
        text = f"Умышленное причинение {label}" if severity and intent else f"При умышленном причинении {label}"
        if used and not i:
            instrument = facts.get("instrument_name", "предмет")
            text += f". Признак — применение предмета как оружия ({instrument})"
        elif used and variants[0][0].find("предметов", "в качестве оружия"):
            text += " тем же способом"
        result.add(used or article.lead, text, base=article.lead, alternative=bool(i))
        if severity:
            _group(result, article, facts)
    if facts.get("official_target") and "official_duty" not in facts:
        if _by_definition(book, "в отношении представителя власти", "в связи с исполнением"):
            result.ask(1, DUTY_QUESTION)


def _damage(result, book, facts):
    if facts.get("damage") is False or facts.get("damage_intent") is False:
        return
    article = _by_definition(book, "умышленн", "повреждение чужого имущества", "значительного ущерба")
    if not article:
        return
    if facts.get("damage"):
        fire = facts.get("arson") and facts.get("fire_danger") is not False and article.find("путем поджога")
        text = ("Поджог чужого имущества при подтверждении значительного ущерба и общеопасного способа"
                if fire else "Если чужое имущество повредили умышленно и причинён значительный ущерб")
        result.add(fire or article.lead, text, base=article.lead)
        if not facts.get("damage_value"):
            result.ask(8, "Какова сумма ущерба от повреждения имущества?")
        elif fire and "fire_danger" not in facts:
            result.ask(10, FIRE_QUESTION)
        elif "damage_intent" not in facts and not facts.get("arson"):
            result.ask(12, INTENT_QUESTION)
    elif facts.get("possible_damage") and result.claims:
        result.ask(16, DAMAGE_QUESTION, article.lead)


def _threat(result, book, facts):
    article = _by_definition(book, "угроза убийством", "основания опасаться")
    if article:
        result.add(article.lead, "Угроза убийством или тяжким вредом здоровью, если были основания опасаться её исполнения")
        if not facts.get("threat_fear"):
            result.ask(4, "Что давало основания опасаться, что угрозу исполнят?")


def specific_provision(article, facts):
    """Проверяем общие для разных составов признаки внутри выбранной статьи."""
    for key, term, detail in (
        ("known_age", "заведомо несовершеннолетнего", "возраст потерпевшего был известен"),
        ("two_victims", "двух или более лиц", "указаны два или более потерпевших"),
        ("using_office", "с использованием своего служебного положения", "использовано служебное положение"),
        ("hooligan_motive", "из хулиганских побуждений", "указан хулиганский мотив"),
        ("public_display", "с публичной демонстрацией", "указана публичная демонстрация"),
        ("instrument", "в качестве оружия", "предмет применён как оружие"),
    ):
        if facts.get(key) and (part := article.find(term)):
            return part, detail
    return None, ""


def size_condition(article, facts):
    """Проверяем шкалу размеров, только если она определена в примечании самой статьи."""
    if "в значительном размере" not in article.lead.norm:
        return {}
    note = article.find("значительным размером", "рубл", note=True)
    if not note:
        return {}
    price = facts.get("damage_value") or facts.get("object_value")
    if not price or price.get("per_item") or price.get("relation") != "=":
        question = ("Какую сумму ущерба определили по методике из примечания?"
                    if "методик" in note.norm else "Какова общая сумма в рублях?")
        return {"question_basis": note, "next_question": question,
                "size_reason": "Применимо при подтверждении значительного размера"}
    # Не переносим пороги на другие статьи и не смешиваем несколько шкал.
    labels = re.findall(r"\b(значительным|особо крупным|крупным) размером\b", note.norm)
    values = ruble_values(note.norm)
    if (not labels or labels != ["значительным", "крупным", "особо крупным"][:len(labels)]
            or len(values) != len(labels) or values != sorted(set(values))
            or not re.search(r"\bпревыша\w+ [^,;]*рубл", note.norm)
            or "настоящей статье" not in note.norm):
        return {}
    amount = Decimal(price["amount"])
    part = article.lead
    if amount <= values[0]:
        reason = "По указанной сумме обязательный признак значительного размера не подтверждён"
        detail = f"Для значительного размера требуется сумма свыше {display_rubles(values[0])}"
    else:
        level = max(i for i, value in enumerate(values) if amount > value)
        name, condition = [
            ("значительный", "в значительном размере"),
            ("крупный", "в крупном размере"),
            ("особо крупный", "в особо крупном размере"),
        ][level]
        if amount in values[1:]:
            return {"size_note": (note, note.quote), "next_question": "",
                    "size_reason": "Сумма совпадает с одной из границ в примечании. Часть требует уточнения",
                    "article_only": True}
        if level:
            part = article.find(condition)
            if not part:
                return {}
        reason = f"Указанная сумма соответствует признаку «{name} размер»"
        detail = f"Сумма превышает {display_rubles(values[level])}"
    return {"size_note": (note, detail), "size_reason": reason, "size_excluded": amount <= values[0],
            "next_question": "",
            "specific": (part, reason, article.lead)}


def _apply(result, article, facts, reason):
    part, detail = specific_provision(article, facts)
    if part:
        result.add(part, f"{reason}. Дополнительный признак — {detail}", base=article.lead)
    else:
        result.add(article.lead, reason)
    _group(result, article, facts)


def _personal_liberty(result, book, facts):
    if facts.get("forced_move") and (facts.get("person_taken") or facts.get("confinement")):
        article = _by_definition(book, "похищение человека")
        if article:
            _apply(result, article, facts, "Похищение человека — захват и перемещение против воли")
            minor = article.find("заведомо несовершеннолетнего")
            if minor and facts.get("minor") and "known_age" not in facts:
                result.ask(1, AGE_QUESTION, minor)
    elif facts.get("confinement"):
        article = _by_definition(book, "лишение человека свободы", "не связанное с его похищением")
        if article:
            _apply(result, article, facts, "Незаконное лишение свободы — удержание против воли без похищения")
            if "forced_move" not in facts:
                result.ask(1, MOVE_QUESTION)


def _entry(result, book, facts):
    if not facts.get("home_entry") or facts.get("against_will") is False:
        return
    article = _by_definition(book, "проникновение в жилище", "против воли")
    if not article:
        return
    violence = article.find("с применением насилия", "угрозой")
    if violence and (facts.get("violence_threat") or facts.get("force_used")):
        result.add(violence, "Проникновение в жилище против воли проживающего с насилием или его угрозой",
                   base=article.lead)
    else:
        _apply(result, article, facts, "Нарушение неприкосновенности жилища при входе против воли проживающего")
        if violence and facts.get("threats") and "violence_threat" not in facts:
            result.ask(2, VIOLENCE_QUESTION, violence)
    if "against_will" not in facts:
        result.ask(1, ENTRY_QUESTION)


def _information(result, book, facts):
    if facts.get("false_info") and facts.get("knowing") is not False:
        if facts.get("report_crime") and not facts.get("reported_danger"):
            article = _by_definition(book, "заведомо ложный донос", "о совершении преступления")
            if article:
                result.add(article.lead, "Ложный донос, если заявитель знал, что преступления не было")
                if "knowing" not in facts:
                    result.ask(1, KNOWLEDGE_QUESTION)
            return
        if facts.get("spread") and facts.get("defamatory"):
            article = _by_definition(book, "распространение заведомо ложных сведений", "порочащих")
            if article:
                online = article.find("публично", "интернет")
                if online and facts.get("public_online"):
                    result.add(online, "Клевета — публичное распространение заведомо ложных порочащих "
                               "сведений в интернете", base=article.lead)
                else:
                    _apply(result, article, facts, "Клевета, если порочащие сведения были заведомо ложными")
                    if online:
                        result.ask(5, PUBLIC_QUESTION, online)
                if "knowing" not in facts:
                    result.ask(1, KNOWLEDGE_QUESTION)
            return
    if facts.get("spread") and facts.get("private_life") and facts.get("private_secret") is not False:
        article = _by_definition(book, "сведений о частной жизни", "личную или семейную тайну", "без его согласия")
        if article:
            _apply(result, article, facts, "Нарушение неприкосновенности частной жизни, если без согласия "
                   "распространены сведения, составляющие личную или семейную тайну")
            if "private_secret" not in facts:
                result.ask(1, SECRET_QUESTION)


def assess_case(docs, query, facts, *, asked=(), book=None):
    """Проверяем основной состав и дополнительные признаки по одному и тому же акту."""
    if not isinstance(docs, dict) or not docs:
        return None
    actions = {event["action"] for event in facts.get("events", [])}
    if book is None:
        book = articles(docs, query)
    result = Assessment()
    _driving(result, book, facts)
    _property_loss(result, book, facts, actions)
    if facts.get("death"):
        if facts.get("state_of_mind") == "умышленно" and facts.get("killing"):
            if article := _by_definition(book, "убийство", "умышленное причинение смерти"):
                _apply(result, article, facts, "Убийство — указано умышленное причинение смерти")
        elif not result.claims:
            return None
    _personal_liberty(result, book, facts)
    _information(result, book, facts)
    if facts.get("correspondence"):
        article = _by_definition(book, "нарушение тайны переписки", "сообщений")
        if article:
            _apply(result, article, facts, "Нарушение тайны переписки при неправомерном доступе к чужому сообщению")
    if not result.claims and "завладение" not in actions:
        _entry(result, book, facts)
    if facts.get("threat_to_life") and not facts.get("demand_property") and not actions & {"требование", "завладение"}:
        _threat(result, book, facts)
    if facts.get("force_used") and not facts.get("death") and not facts.get("animal_harm") and "завладение" not in actions and (
        "удар" in actions or "травма" in actions or "перелом" in actions
        or facts.get("victim_harm_severity") or facts.get("official_target")
    ):
        _injuries(result, book, facts)
    _damage(result, book, facts)
    if result.sources and not result.sources[0].get("excluded"):
        result.sources[0]["case"] = True
    return result.result(asked)


def answer_criteria(docs, query, facts):
    """Прямые вопросы о стоимостных границах и различии способов хищения."""
    if not isinstance(docs, dict) or not docs:
        return None
    text = normalize(query)
    refs = references(text)
    # Точное название понятия позволяет привести определение без перефразирования моделью.
    if re.match(r"^(?:что такое|дай(?:те)? определение|что (?:значит|означает))\b", text):
        names = [a for a in articles(docs, query) if a.lead and a.title and
                 re.search(rf"\b{re.escape(a.title)}(?=\s+(?:по |в )?ук\b|[.?! ]*$)", text)]
        if len(names) == 1:
            part = names[0].lead
            result = Assessment()
            result.add(part, re.sub(r"^\d+\.\s*", "", part.quote))
            return result.result()
    # Упоминание номера в уточняющем вопросе не доказывает признаки этого состава.
    if (refs.keys() == {"article"} and len(refs["article"]) == 1 and
            (facts.get("events") or facts.get("missing_property")) and
            re.search(r"\b(?:это|подходит|подпадает|можно ли|почему|квалифицир\w*)\b", text)):
        book = articles(docs, query)
        result = Assessment()
        fraud = _by_definition(book, "хищение чужого имущества", "обмана", "злоупотребления доверием")
        official = _by_definition(book, "в отношении представителя власти", "в связи с исполнением")
        if fraud and not facts.get("deception"):
            result.add(fraud.lead, "Для мошенничества нужно получение имущества или права на него путём "
                       "обмана или злоупотребления доверием. Из описания такой способ не следует")
        elif official and not (facts.get("official_target") and facts.get("official_duty")):
            targets = "представителя власти" + (" или его близких" if "его близких" in official.lead.norm else "")
            result.add(official.lead, f"Нужны данные о насилии в отношении {targets} в связи с исполнением "
                       "обязанностей. Эти признаки пока не подтверждены", article_only=True)
        if result.claims:
            return result.result()
    contrast = re.search(r"\b(?:отлич\w*|разниц\w*|разгранич\w*|или)\b", text)
    methods = [(word, terms) for word, terms in (
        ("краж", ("тайное хищение",)), ("мошенничеств", ("хищение чужого имущества", "обмана")),
        ("грабеж", ("открытое хищение",)), ("разбо", ("нападение в целях хищения",)),
    ) if re.search(rf"\b{word}\w*", text)]
    if contrast and len(methods) >= 2 and not facts.get("events") and not facts.get("missing_property"):
        book = articles(docs, query)
        result = Assessment()
        for _, terms in methods:
            article = _by_definition(book, *terms)
            if not article:
                return None
            definition = re.sub(r"^\d+\.\s*", "", article.lead.quote)
            result.add(article.lead, definition)
        return result.result()
    if not re.search(r"\b(?:порог\w*|границ\w*|значительн\w* ущерб\w*|крупн\w* размер\w*|"
                     r"(?:от|с|до|при) как\w+ (?:сумм|стоимост)\w*|мелк\w* хищени\w*)\b", text):
        return None
    if not refs and (facts.get("events") or facts.get("missing_property")) and not re.search(
            r"\b(?:порог\w*|границ\w*|сколько|како\w* (?:сумм|стоимост|размер)\w*)\b", text):
        return None
    if not (refs or re.search(r"\b(?:краж\w*|хищени\w*|укра\w*)\b", text)
            or facts.get("missing_property") or any(e["action"] == "завладение" for e in facts.get("events", []))):
        return None
    book = articles(docs, query)
    theft = _by_definition(book, "тайное хищение")
    if not theft:
        return None
    result = Assessment()
    specific = "крупн" in text or "значительн" in text or "мелк" in text
    if not specific or "значительн" in text:
        _significant(result, theft, {}, None)
    if not specific or "крупн" in text:
        note = theft.find("крупным размером", "превыша", note=True)
        values = ruble_values(note.norm) if note else []
        if values:
            line = f"Для кражи крупный размер — свыше {display_rubles(values[0])}"
            if len(values) == 2 and "особо крупным" in note.norm:
                line += f", особо крупный — свыше {display_rubles(values[1])}"
            result.add(note, line)
    if (not specific or "мелк" in text) and not refs:
        repeat = _by_definition(book, "мелкое хищение", "подвергнутым административному наказанию")
        if repeat:
            result.add(repeat.lead, "В УК есть ссылка на мелкое хищение. Его стоимостный предел "
                       "в загруженном тексте не найден")
    return result.result()
