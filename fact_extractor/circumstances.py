"""Явные признаки из рассказа. Отсутствие сведений не равнозначно отрицанию."""
import re

from search.morphology import morph

from .driving import driving_facts
from .money import extract_price
from .schema import GroupType, HarmSeverity, ViolenceDanger, Visibility
from .taking import taking_sequence


_COUNTS = {
    "двое": 2, "два": 2, "две": 2, "вдвоем": 2, "оба": 2,
    "трое": 3, "три": 3, "втроем": 3, "четверо": 4, "четыре": 4, "пятеро": 5,
}
_COUNT = rf"(?P<count>{'|'.join(_COUNTS)}|[2-9])"
_JOINT = r"(?:напали|избили|ударили|отобрали|забрали|украли|похитили|выхватили|залезли|угрожали)"
_BONES = (r"носа?|рук[аиу]|ног[аиу]|ребр[оа]|челюст[ьи]|палец|пальца|ключиц[ауые]|"
          r"бедр[оа]|черепа?|позвоночника?|кост[ьи]|запясть[ея]")
_FRACTURE = re.compile(
    rf"(?<!\bне )\b(?:перелом(?:ом|а)? (?P<bone>{_BONES})|"
    rf"(?P<before>{_BONES}) сломан[аоы]?|сломан[аоы]? (?P<after>{_BONES}))\b(?! не\b)"
)
_INSTRUMENT = (r"(?:монтировк|палк|бит|дубинк|бутылк|труб|арматур|доск|лопат|сковород)(?:ой|ою|у)|"
               r"(?:молотк|кирпич|камн|нож|топор|пистолет|лом|кастет)(?:ом|ем)|"
               r"(?:предмет\w*|оруди\w*) (?:в качестве|как) оружи\w*")
_PROPERTY = (r"стекл\w*|окн\w*|машин\w*|автомобил\w*|двер\w*|имуществ\w*|фар[ауы]|"
             r"зеркал\w*|капот\w*|бампер\w*|телефон\w*|ноутбук\w*|витрин\w*|забор\w*|шин[ауы]")
_OFFICIAL = (r"представител\w* власти|сотрудник\w* (?:полиции|дпс|гибдд)|полицейск\w*|"
             r"инспектор\w* (?:дпс|гибдд)|пристав\w*")
_OFFICIAL_OBJECT = (r"представител(?:я|ей) власти|сотрудник(?:а|ов) (?:полиции|дпс|гибдд)|"
                    r"полицейск(?:ого|ую|их)|инспектор(?:а|ов) (?:дпс|гибдд)|пристав(?:а|ов)")
_IMPACT = r"(?:ударил[аи]?|избил[аи]?|побил[аи]?|бил[аи]?|нанес(?:л[аи])? (?:мне |ему |ей )?удар\w*)"
_LIFE_VERB = r"(?:убь(?:ю|ем|ет|ют)|зареж(?:у|ем|ет|ут)|застрел(?:ю|им|ит|ят))"
_THREAT_TARGET = r"(?:меня|тебя|его|ее|вас|нас|их|ребенка|детей|сына|дочь|мать|жену|мужа)"
_REPORTED_THREAT = re.compile(
    r'(?<!\bне )\b(?:орал[аи]?|(?:за|про)?кричал[аи]?|крикнул[аи]?|сказал[аи]?|написал[аи]?)'
    r'(?: (?:мне|ему|ей|нам|им))?[,:\s]+(?:что )?[«"]?(?:(?:я|он|она|они|мы) )?'
    rf'(?:{_THREAT_TARGET} {_LIFE_VERB}|{_LIFE_VERB} {_THREAT_TARGET})\b'
)
_THREAT = re.compile(r"(?<!\bне )\b(?:угрож(?:ал[аи]?|ает|ают|ая)|пригрозил[аи]?|а то (?:хуже будет|будет хуже))\b")
_LIFE_THREAT = re.compile(
    rf"(?<!\bне )\b(?:{_LIFE_VERB}|убить|убийством|лишить жизни|тяжк\w* вред\w*|зарезать|застрелить)\b"
)
# Положительные признаки предметов для поиска. Неодушевлённость сама по себе
# недостаточна — абстрактное понятие тоже может быть грамматическим подлежащим.
_ANIMALS = set("""
    животное питомец собака пес щенок кошка кот котенок конь лошадь кобыла жеребенок
    корова теленок бык коза овца баран свинья поросенок кролик курица попугай
""".split())
_VEHICLE = r"(?:машин[ауые]|автомобил[ьяюеи]|мотоцикл(?:а|ы|е)?|авто|грузовик(?:а|и|е)?)"
_DRIVEN_AWAY = re.compile(r"(?<!\bне )\b(?:угнал[аи]?|угнан[аоы]?)\b")
_VIOLENT_ACT = re.compile(rf"(?<!\bне )\b(?:{_IMPACT}|изнасилова?л[аи]?|покалечил[аи]?|мучил[аи]?)\b")
_ITEMS = _ANIMALS | set("""
    имущество вещь товар продукт средство наличность деньга выручка сбережение купюра банкнота рубль монета
    телефон смартфон ноутбук планшет техника компьютер фотоаппарат инструмент оборудование аппарат велосипед
    автомобиль авто машина мотоцикл самокат чемодан кошелек сумка сумочка рюкзак пакет портфель ключ
    документ паспорт карта одежда куртка шуба шапка пальто обувь часы украшение драгоценность кольцо цепочка серьга браслет
    коробка упаковка бутылка посылка груз запас материал деталь изделие ценность кошель барсетка
""".split())
# Одушевлённая форма существительного не означает, что речь идёт о человеке.
_PEOPLE = set("""
    человек ребенок девушка подросток заложник сын дочь дочка мальчик девочка жена муж родственник потерпевший
    пассажир сестра брат мать отец мама папа родитель мужчина женщина супруг супруга знакомый знакомая сотрудник
    коллега начальник рабочий предприниматель водитель врач пациент прохожий школьник школьница очевидец
    студент студентка младенец гражданин гражданка полицейский сосед соседка подруга друг бабушка дедушка
""".split())
_ABSENCE = re.compile(r"(?<!\bне )\b(?:пропал[аои]?|исчез(?:ла|ло|ли)?|не хватает|не оказалось|не нашлось|"
                      r"недосчитал\w*|пропаж[ауи]|недостач[ауи])\b")
_ABSENT_PAIR = re.compile(
    r"(?:^|[,;:.!?\-—–]\s*|\b(?:а там|смотрю|гляжу|обернул(?:ся|ась)|поворачиваюсь) )"
    r"ни (?:\w+ ){0,3}\w+,? ни \w+"
)
_NI = re.compile(r"\bни\b")
_TAKING = re.compile(
    r"(?<!\bне )\b(?:отобрал[аи]?|выхватил[аи]?|сдернул[аи]?|сорвал[аи]?|забрал[аи]?|"
    r"украл[аи]?|похитил[аи]?|стащил[аи]?|украден[аоы]?|похищен[аоы]?|"
    r"вытащил[аи]?|унес(?:ла|ли)?|вынес(?:ла|ли)?|утащил[аи]?|"
    r"взял[аи]?(?= (?:\w+ ){1,4}и (?:утащил[аи]?|унес(?:ла|ли)?) (?:его|ее|их)\b)|"
    r"(?:тайно|незаметно|открыто) взял[аи]?|"
    r"(?:спрятал[аи]?|положил[аи]?)[^.!?]{0,80}(?:без оплаты|не заплатив|мимо кассы))\b"
)


def item_question(text):
    """Если назван только предмет, уточняем само событие без догадок о нём."""
    words = text.lower().strip(" .!?").split()
    if not 1 <= len(words) <= 3:
        return ""
    analyzer = morph()
    if not analyzer or any(analyzer.parse(w)[0].tag.POS != "ADJF" for w in words[:-1]):
        return ""
    noun = analyzer.parse(words[-1])[0]
    if noun.normal_form.replace("ё", "е") not in _ITEMS:
        return ""
    form = noun.inflect({"ablt"})
    if not form:
        return ""
    prep = "со" if re.match(r"[сзшж][бвгджзклмнпрстфхцчшщ]", form.word) else "с"
    return f"Что произошло {prep} {form.word}?"


def _argument(text, match, case):
    return next(_arguments(text, match, case), None)


def _arguments(text, match, case):
    """Ближайшая именная группа и её однородные члены в том же падеже."""
    analyzer = morph()
    if analyzer is None:
        return
    left = re.split(r"[;:.!?]", text[:match.start()])[-1].replace(",", " , ")
    right = re.split(r"[;:.!?]", text[match.end():], maxsplit=1)[0].replace(",", " , ")
    predicate = analyzer.parse(match[0])[0].tag
    for words, direction in ((right.split()[:8], 1), (left.split()[-8:], -1)):
        counted = False
        found = False
        for i in (range(len(words)) if direction == 1 else reversed(range(len(words)))):
            word = words[i].strip("«»\"")
            if word in {",", "и"}:
                if not found:
                    break
                counted = False
                continue
            parses = analyzer.parse(word)
            pos = parses[0].tag.POS
            if pos in {"VERB", "INFN", "CONJ", "PRTS"} or word == "не":
                break
            if pos == "NUMR" or word.isdecimal() or parses[0].normal_form in {"тысяча", "миллион"}:
                counted = True
                continue
            if direction == 1 and parses[0].normal_form == "сумма":
                # Сумма денег или рублей и сумма баллов имеют разные объекты.
                counted = True
                continue
            if pos not in {"NOUN", "NPRO", "ADJF", "PRTF"}:
                continue
            if i and analyzer.parse(words[i - 1])[0].tag.POS == "PREP":
                continue
            if word in {"ее", "его", "их"} and i + 1 < len(words) and words[i + 1] != ",":
                continue
            # В конструкции «предмет владельца похитили» владелец стоит в
            # родительном падеже, который у одушевлённых может совпасть с винительным.
            if i and direction == -1 and any(p.tag.case == "gent" for p in parses):
                if any(p.tag.POS == "NOUN" and p.tag.case == case for p in analyzer.parse(words[i - 1])):
                    continue
            for parse in parses:
                tag = parse.tag
                if tag.case != case and not (counted and tag.case == "gent"):
                    continue
                if case == "nomn" and not counted:
                    if predicate.gender and tag.gender != predicate.gender:
                        continue
                    if predicate.number and tag.number != predicate.number:
                        continue
                noun = parse.normal_form.replace("ё", "е")
                if noun in _ITEMS:
                    yield noun
                elif noun in _PEOPLE or tag.POS == "NPRO" and noun in {"я", "ты", "мы", "вы"}:
                    yield "person"
                elif tag.POS in {"NOUN", "NPRO"}:
                    yield "unknown"
                else:
                    continue
                found = True
                following = i + direction
                if not 0 <= following < len(words) or words[following] not in {",", "и"}:
                    return
                break
        if found:
            return


def _only_animal_targets(text):
    """Вопрос о животном не должен заслонять другое нападение в том же рассказе."""
    found = False
    for action in _VIOLENT_ACT.finditer(text):
        targets = set(_arguments(text, action, "accs"))
        if not targets or not targets <= _ANIMALS:
            return False
        found = True
    return found


def _missing_property(text):
    for match in _ABSENCE.finditer(text):
        if re.search(r"\bне (?:обнаружил[аи]?|заметил[аи]?|выявил[аи]?) $", text[:match.start()]):
            continue
        if re.match(r"[^,;:.!?]{0,80}\bне (?:было|обнаружено|подтвердил\w*|выявлено)\b", text[match.end():]):
            continue
        case = "nomn" if match[0].startswith(("пропал", "исчез")) else "gent"
        if _argument(text, match, case) in _ITEMS:
            return True
    # Пропущенное сказуемое «нет». Исключаем «не брал ни ... ни ...» и обратный порядок.
    for pair in _ABSENT_PAIR.finditer(text):
        if re.match(r"[^,;:.!?]{0,50}\bне (?!было|оказалось|нашлось)", text[pair.end():]):
            continue
        for marker in _NI.finditer(text, pair.start(), pair.end()):
            if _argument(text, marker, "gent") in _ITEMS:
                return True
    return False


_ASSUMPTION = re.compile(
    r"\b(?:если|допустим|предположим|представим|гипотетически|возможно|вероятно|предположительно|"
    r"якобы|может быть|не факт|неизвестно|сомневаюсь|не уверен[аы]?|не знаю|показалось|"
    r"подозреваю|предполагаю|не подтверждено)\b"
)


def statements(text):
    """Вопрос или предположение не подтверждает ни событие, ни его признаки."""
    parts = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        # «Ну и что, что меня уже лишили прав?» содержит утверждение после второго «что».
        sentence = re.sub(r"^\s*(?:ну )?и что,? что (.+)\?$", r"\1.", sentence)
        if sentence.endswith("?"):
            question = re.search(
                r"[,;:—–-]\s*(?:а |и )?(?:как(?:ая|ой|ие|ов\w*)?|по какой|что|это|будет ли|можно ли)\b",
                sentence,
            )
            if not question:
                continue
            sentence = sentence[:question.start()] + "."
        if assumption := _ASSUMPTION.search(sentence):
            sentence = sentence[:assumption.start()].rstrip(" ,;:")
            if sentence:
                sentence += "."
        if sentence:
            parts.append(sentence)
    return " ".join(parts)


def _group(text, facts):
    # Число очевидцев или прохожих не говорит о числе участников.
    agreement = re.search(
        r"(?<!\bне )\b(?:заранее договорились|договорились заранее|по предварительному сговору)\b",
        text,
    )
    match = re.search(
        rf"\b{_COUNT}\s+(?:(?:парней|мужчин[ы]?|человек[а]?|людей|незнакомцев)\s+)?"
        rf"(?:(?:вместе|меня|на меня|у меня|на него|его)\s+)?{_JOINT}\b", text,
    ) or re.search(rf"(?<!\bне )\b{_JOINT} (?P<count>двое|трое|четверо|пятеро|вдвоем|втроем)\b", text)
    if not match and re.search(r"\bодин\b.{1,350}\b(?:второй|другой)\b", text):
        match = re.search(r"\b(?P<count>двое|два|2)(?: (?:парней|мужчины?|человека?|незнакомцев)\b|(?=[,.:]))", text)
    if not match:
        match = re.search(rf"\b(?:нападавших|их) было {_COUNT}\b(?! (?:свидетел|прохож))", text)
    if match:
        count = match["count"]
        facts["actor_count"] = int(count) if count.isdigit() else _COUNTS[count]
    elif not agreement and not re.search(r"(?<!\bне )\b(?:группой|группа лиц|организованная группа)\b", text):
        return
    group = GroupType.GROUP
    if re.search(r"\bорганизованн(?:ая группа|ой группой)\b", text):
        group = GroupType.ORGANIZED
    elif agreement:
        group = GroupType.GROUP_BY_AGREEMENT
    facts.update(group=True, group_type=group.value)


def _visibility(text, facts):
    if re.search(r"(?<!\bне )\b(?:тайно|скрытно|незаметно|втайне|втихую|исподтишка|пока я спал[а]?)\b", text):
        facts["visibility"] = Visibility.NOT_SEEN.value
    elif re.search(r"\b(?:на глазах у|это видел[аи]?|свидетелем был) прохож|\bпрохож\w* (?:это )?видел[аи]?\b", text):
        facts.update(visibility=Visibility.SEEN.value, witnesses=["прохожий"])
    elif re.search(r"(?<!\bне )\b(?:открыто|на глазах у|у \w+ на глазах|при свидетелях|все видели|"
                   r"прохожие видели|на моих глазах|на виду у)\b", text):
        facts["visibility"] = Visibility.SEEN.value
    elif re.search(r"\b(?:никто (?:этого )?не (?:видел|заметил)|свидетелей не было|никого не было рядом)\b", text):
        facts.update(visibility=Visibility.NOT_SEEN.value, witnesses=[])
    if re.search(r"(?<!\bне )\b(?:открыто|понимал[аи]?,? что (?:его |ее |их )?видят)\b", text):
        facts["open_taking"] = True


def _harm(text, facts):
    # Ни толчок, ни диагноз сами по себе не устанавливают юридическую степень вреда.
    # Содержание угрозы не описывает уже наступившее последствие.
    text = re.sub(r"\b(?:угрожа\w*|пригрозил[аи]?|угроз[ауые])\b[^.!?,;]*", "", text)
    for pattern, severity in [
        (r"вреда (?:здоровью )?не (?:было|причинено|установлено)|без вреда здоровью|"
         r"(?:я|он|она|человек|потерпевш\w*) не пострадал[аи]?", HarmSeverity.NONE),
        (r"тяжк(?:ий|ого|им) вред\w*|вред (?:здоровью )?тяжкий", HarmSeverity.SEVERE),
        (r"средн(?:ей|юю|яя) тяжест[ьи]|средний вред", HarmSeverity.MEDIUM),
        (r"легк(?:ий|ого|им) вред\w*|вред (?:здоровью )?легкий|легк(?:ая|ую) степен[ьи]", HarmSeverity.LIGHT),
    ]:
        if re.search(rf"(?<!\bне )(?<!\bесли )\b(?:{pattern})\b(?! (?:вред\w* )?(?:здоровью )?не\b)", text):
            facts["victim_harm_severity"] = severity.value
            break
    if re.search(r"\b(?:экспертиз\w*|заключени\w*|степень вреда)\b.{0,30}\b(?:нет|пока нет|не (?:было|готов\w*|установлен\w*))\b|"
                 r"\b(?:степень|тяжесть) вреда (?:пока )?неизвестна\b", text):
        facts["expert_pending"] = True
    if re.search(r"\b(?:\d+|две|три|четыре|пять|шесть) (?:дн\w*|день|недел\w*|месяц\w*)\b", text):
        facts["duration_reported"] = True
    if re.search(r"(?<!\bне )\b(?:опасн\w* для жизни|потерял\w* зрение|потеря (?:слуха|зрения|речи)|"
                 r"утрат\w* орган\w*|необратим\w* последстви\w*|реанимаци\w*)\b", text):
        facts["danger_signs"] = True
    if re.search(r"\b(?:случайно|неумышленно|по неосторожности|не специально|без умысла)\b", text):
        facts["state_of_mind"] = "неосторожно"
    elif re.search(r"(?<!\bне )\b(?:умышленно|намеренно|специально)\b", text):
        facts["state_of_mind"] = "умышленно"
    danger = re.search(r"\bнасили[ея]м?,? (не ?)?опасн(?:ое|ым|ого) для жизни\b", text)
    if danger:
        level = ViolenceDanger.NOT_DANGEROUS if danger[1] else ViolenceDanger.DANGEROUS
        facts["violence_danger"] = level.value


def _transfer(text, facts):
    # Отказ продавца отдать товар не опровергает перевод покупателя.
    payment = re.search(
        r"(?<!\bне )\b(?:перевел[аи]?|перевели|перечислил[аи]?|"
        r"(?:отправил[аи]?|скинул[аи]?|внес(?:ла|ли)?|заплатил[аи]?) "
        r"(?:(?:ему|ей|продавцу) )?(?:деньги|предоплату|аванс|задаток|\d+))\b", text,
    )
    if re.search(r"\b(?:не (?:переводил|перевел|перечислил|перечислял|платил)[аи]?|не перевели|"
                 r"без (?:моего )?согласия|без передачи)\b", text):
        facts["transfer"] = False
    elif payment:
        facts["transfer"] = True
        if (re.search(r"\b(?:служб\w* безопасности|сотрудник\w*|работник\w*) банка\b", text[:payment.start()])
                and re.search(r'\bна [«"]?(?:безопасный|защищенный|резервный) счет\b',
                              text[payment.end():payment.end() + 90])):
            facts["safe_account_transfer"] = True
        if re.search(r"\b(?:предоплат[ауые]|аванс(?:а|ом)?|задат(?:ок|ка))\b", text) and re.search(
                r"(?<!\bне )\b(?:заблокировал[аи]? (?:меня|мой номер)|меня заблокировал[аи]?|"
                r"(?:кинул[аи]?|добавил[аи]?|занес(?:ла|ли)?) (?:меня )?в (?:чс|черный список)|"
                r"в (?:чс|черный список) (?:кинул[аи]?|добавил[аи]?)|"
                r"(?:продавец|исполнитель|он|она) (?:пропал[а]?|исчез(?:ла)?|перестал[а]? отвечать)|"
                r"(?:товар|заказ) (?:так и )?не (?:отправил[аи]?|пришел|получил[аи]?))\b",
                text[payment.end():]):
            facts["prepayment_dispute"] = True
    elif re.search(r"\b(?:не (?:отдавал|передавал|передал|отдал)[аи]?|никто ничего не передал|сам забрал)\b", text):
        facts["transfer"] = False
    elif re.search(r"(?<!\bне )\b(?:передал[аи]?|отдал[аи]?|не (?:возражал|препятствовал)[аи]? "
                   r"(?:против )?изъятия)\b", text):
        facts["transfer"] = True


def _property(text, facts):
    if _missing_property(text):
        facts["missing_property"] = True
    if re.search(rf"\b{_VEHICLE}\b", text):
        facts["vehicle_mentioned"] = True
    if _DRIVEN_AWAY.search(text):
        facts["driven_away"] = True
        if facts.get("vehicle_mentioned"):
            facts["vehicle_use"] = True
    if re.search(r"\b(?:пока|когда|как только|стоило)\b[^.!?]{0,50}\b(?:отвернул\w*|отвлек\w*|отош\w*)\b|"
                 r"\b(?:спрятал[аи]?|пронес\w* мимо кассы|вынес\w* без оплаты|без оплаты|не заплатив)\b", text):
        facts["concealment"] = True
    if re.search(r"\b(?:магазин\w*|касс[ауые]|продав[ец]\w*|торгов\w+ зал\w*|супермаркет\w*)\b", text):
        facts["retail"] = True
    if re.search(r"\b(?:принадлеж\w*|собственник\w*|владелец|ущерб|принадлежит)\s*(?:-|это)?\s*"
                 r"(?:ооо|ао|организаци\w*|компани\w*|юрлиц\w*|магазин\w*)\b", text):
        facts["owner"] = "организация"
    elif re.search(r"\b(?:мое имущество|частному лицу|гражданину|физлицу|лично мне|"
                   r"мои деньги|мой (?:кошелек|телефон|ноутбук)|мою (?:сумку|карту))\b", text):
        facts["owner"] = "гражданин"
    elif not facts.get("retail") and re.search(r"\bу (?:меня|него|нее)\b", text) and (
        facts.get("missing_property") or _TAKING.search(text)
    ):
        facts["owner"] = "гражданин"
    if re.fullmatch(r"(?:ооо|организаци[ия]|магазину|компании|юрлицу|юридическому лицу)[.!]?", text):
        facts["owner"] = "организация"
    if re.search(r"\b(?:ущерб (?:для меня )?незначителен|не повлиял\w*|никак не отразил\w*|"
                 r"ущерб незначительный)\b", text):
        facts["significant_loss"] = False
    elif re.search(r"\b(?:значительный ущерб|ущерб (?:признан )?значительн\w*|"
                   r"остал(?:ся|ась) без средств к существованию)\b(?!\?)", text) and "?" not in text:
        facts["significant_loss"] = True
    if re.search(r"\b(?:без обмана|обмана не было|не обман\w*|не (?:вводил\w*|ввел\w*) в заблуждение)\b", text):
        facts["deception"] = False
    elif re.search(r"\b(?:обманул[аи]?|выманил[аи]?|путем обмана|обманом|из-за обмана|злоупотреб\w* доверием|"
                   r"ввел[аи]? (?:\w+ )?в заблуждение|под ложным предлогом|поверил[аи]? (?:обману|лжи)|"
                   r"выдал[аи]? себя за)\b", text):
        facts["deception"] = True
    _transfer(text, facts)
    found = any(_argument(text, m, "nomn") in _ITEMS for m in re.finditer(
        r"(?<!\bне )\bнаш(?:лись|лась|лось|елся)\b", text
    ))
    if found or re.search(r"\b(?:ошибк\w* (?:учета|при подсчете)|ничего не (?:взял|украл|пропало)|"
                          r"никто (?:ничего )?не (?:забрал|брал|украл))\b", text):
        facts["taking_denied"] = True
    if re.search(r"\b(?:со счета|с (?:моей |чужой |банковской )*карт[ы]|с банковского счета)\b", text):
        facts["bank_account"] = True
    if re.search(r"\b(?:вверил[аи]?|вверенн\w*|передал[аи]? на хранение|присвоил[аи]?|растратил[аи]?)\b", text):
        facts["entrusted_issue"] = True
    if re.search(r"\b(?:взломал[аи]?|незаконно проник\w*|проник\w* без разрешения|с незаконным проникновением)\b", text):
        if re.search(r"\b(?:квартир\w*|жилищ\w*|дом[аеу]?)\b", text):
            facts["entry_location_type"] = "жилище"
        elif re.search(r"\b(?:склад\w*|помещени\w*|хранилищ\w*|магазин\w*|гараж\w*)\b", text):
            facts["entry_location_type"] = "помещение"
    if re.search(r"\b(?:был[аи]?|уже|ранее|его|меня) (?:подвергнут\w* административному наказанию|"
                 r"наказан\w*|привлек\w*|штрафовал\w*) за мелкое хищение\b", text):
        facts["prior_petty"] = True
    elif re.search(r"(?<!\bне )\bмелк(?:ое|им) хищени(?:е|ем)\b", text):
        facts["petty_reported"] = True


def _damage(text, facts):
    if re.search(rf"\b(?:не (?:разбил|повредил)[аи]?|повреждений нет|ущерба нет|"
                 rf"(?:{_PROPERTY}) (?:точно |все же )?(?:не (?:пострада\w*|поврежден\w*|разбил\w*)|цел[аоы]?))\b", text):
        facts["damage"] = False
    elif re.search(rf"\b(?:повредил[аи]?|разбил[аи]?|разбил[ао]?сь|сломал[аи]?|поцарапал[аи]?|уничтожил[аи]?|"
                   rf"испортил[аи]?|помял[аи]?|поджег|подожгл[аи]|сжег|сожгл[аи])\b[^.!?]{{0,40}}\b(?:{_PROPERTY})\b|"
                   rf"\b(?:{_PROPERTY})\s+(?:все же )?(?:поврежден\w*|разбит\w*|разбил\w*|треснул\w*|"
                   rf"сломал\w*|поцарапан\w*|испорчен\w*)\b", text):
        facts["damage"] = True
        if re.search(r"(?<!\bне )\b(?:поджег|подожгл[аи]|поджог\w*)\b", text):
            facts["arson"] = True
    elif re.search(rf"\b(?:стуч\w*|бил[аи]?|ударил[аи]?) по (?:\w+ )?(?:{_PROPERTY})\b", text):
        facts["possible_damage"] = True


def _special_status(text, facts):
    if re.search(rf"\bне (?:был[аи]? )?(?:{_OFFICIAL})\b|\b(?:{_OFFICIAL}) не было\b", text):
        facts["official_target"] = False
    elif re.search(rf"(?<!\bне )\b{_IMPACT}\s+(?:(?:дежурного|остановившего|этого) )?(?:{_OFFICIAL_OBJECT})\b|"
                   rf"\b(?:{_OFFICIAL_OBJECT}) (?:ударили|избили|побили)\b|"
                   rf"\bменя\s*[-,]\s*(?:{_OFFICIAL})\b|"
                   rf"\b(?:потерпевш\w*|пострадавш\w*)\s*[-,]?\s*(?:был )?(?:{_OFFICIAL})\b", text):
        facts["official_target"] = True
    elif re.search(rf"\bя\s*[-—]?\s*(?:{_OFFICIAL})\b", text) and re.search(
            rf"(?<!\bне )\b(?:{_IMPACT} (?:именно )?меня|меня (?:(?!не )\w+ )?{_IMPACT}|нанес мне удар\w*)\b", text):
        facts["official_target"] = True
    if re.search(r"\b(?:не при исполнении|не на службе|вне службы|личн\w+ конфликт)\b", text):
        facts["official_duty"] = False
    elif re.search(r"\b(?:при исполнении|в связи с исполнением|за исполнение|исполнял\w* (?:свои )?"
                   r"(?:служебные|должностные) обязанности|при задержании)\b", text):
        facts["official_duty"] = True


def _elements(statement, facts):
    """Различаем действие, объект и цель. Вопрос о признаке сам по себе его не подтверждает."""
    for key, pattern in (
        ("confinement", r"(?:меня|его|ее|человека) (?:насильно )?(?:заперли|запер[ла]?|удержива\w*)|"
                        r"(?:запер(?:ла|ли)?|удерживал[аи]?) (?:меня|его|ее|человека)|"
                        r"(?:меня |его |ее )?не выпускал[аи]? (?:из|несколько)"),
        ("forced_move", r"увез(?:ла|ли)? силой|(?:насильно|силой) увез(?:ла|ли)?"),
        ("minor", r"ребен(?:ка|ок)|детей|несовершеннолетн\w*|малолетн\w*"),
        ("known_age", r"заведомо несовершеннолетн\w*|знал[аи]?,? что (?:он|она|это) (?:еще )?(?:ребенок|несовершеннолетн\w*)"),
        ("two_victims", r"(?:убил[аи]?|похитил[аи]?|избил[аи]?|ударил[аи]?) (?:сразу )?(?:двух|двоих|троих|трех|нескольких|[2-9])"
                        r"(?: (?:людей|человек|лиц|детей|мужчин|женщин)|(?=[.!?]|$))"),
        ("misappropriation", r"присвоил[аи]?|растратил[аи]?|обратил[аи]? в свою пользу"),
        ("entrusted", r"вверил[аи]?|вверенн\w*|передал[аи]? на хранение"),
        ("temporary_use", r"(?:чтобы |просто |решил[аи]? )?покататься|без цели хищения|только на время"),
        ("against_will", r"против (?:моей |его |ее |их )?воли|без (?:спроса|(?:моего |его |ее )?(?:разрешения|согласия))"),
        ("vehicle_use", rf"(?:забрал[аи]?|взял[аи]?|завладел[аи]?)\b[^.!?]{{0,40}}\b{_VEHICLE}"),
        ("demand_property", r"(?:потребовал[аи]?|требу[ею]т|вымога[ею]т)\b[^.!?]{0,45}\b(?:ден\w*|руб\w*|имуществ\w*|перевод\w*|тысяч\w*)"),
        ("violence_threat", r"угрожа\w* (?:уби\w*|физическ\w* расправ\w*|удар\w*|насили\w*|избить)|угроз\w* (?:применения )?насилия"),
        ("threat_content", r"угрожа\w* (?:разби\w*|уничтожи\w*|разгласи\w*|опубликова\w*|распространи\w*|поджечь)"),
        ("killing", r"убил[аи]?|причинил[аи]? смерть"),
        ("home_entry", r"(?:проник\w*|ворвал\w*|вошел|вошл[аи])\b[^.!?]{0,40}\b(?:квартир\w*|жилище|дом)"),
        ("hooligan_motive", r"из хулиганских побуждений"),
        ("public_display", r"с публичной демонстрацией"),
        ("using_office", r"с использованием (?:своего )?служебного положения"),
        ("correspondence", r"(?:вскрыл[аи]?|прочитал[аи]?|прочел|прочл[аи]|читал[аи]?|перехватил[аи]?)"
                           r"\b[^.!?]{0,50}\b(?:письм[оа]|переписк\w*|сообщени\w*)"),
        ("report_crime", r"(?:заявил[аи]?|сообщил[аи]?|донес|подал[аи]? заявление)\b[^.!?]{0,50}"
                         r"\b(?:полиц\w*|прокуратур\w*|следовател\w*)\b[^.!?]{0,60}\b(?:преступлени\w*|краже|убийстве)"),
        ("false_info", r"ложн\w* (?:сведени\w*|сообщени\w*|заявлени\w*|информаци\w*|донос)|"
                       r"преступлени\w*,? которого не было|не существовавшем преступлении|вымышленн\w* преступлени\w*"),
        ("knowing", r"заведомо|сознательно|знал[аи]?,? что (?:это |сведения )?(?:ложь|неправда|ложн\w*)"),
        ("spread", r"опубликовал[аи]?|распространил[аи]?|разместил[аи]?|выложил[аи]?|разгласил[аи]?"),
        ("defamatory", r"порочащ\w*|опорочил[аи]?|подрыва\w* (?:\w+ )?репутаци\w*"),
        ("private_life", r"(?:сведени\w*|информаци\w*) о (?:\w+ )?частной жизни|(?:личн\w*|семейн\w*) тайн\w*"),
        ("private_secret", r"(?:личн\w*|семейн\w*) тайн\w*"),
        ("public_online", r"публично в интернет\w*|в (?:открыт\w*|публичн\w*) (?:канал\w*|групп\w*|доступ\w*)"),
        ("reported_danger", r"взрыв\w*|поджог\w*|заминирован\w*|теракт\w*|бомб\w*|терроризм\w*"),
    ):
        if re.search(rf"(?<!\bне )\b(?:{pattern})\b", statement):
            facts[key] = True


def extract_circumstances(text: str) -> dict:
    """Выделить явно названные обстоятельства и события в порядке упоминания."""
    text = statements(" ".join(text.casefold().replace("ё", "е").split()))
    facts = {}
    if not text:
        return facts
    _group(text, facts)
    _visibility(text, facts)
    _harm(text, facts)
    _property(text, facts)
    driving_facts(text, facts)
    _damage(text, facts)
    _special_status(text, facts)
    _elements(text, facts)
    if _only_animal_targets(text):
        facts["animal_harm"] = True
    if re.search(r"(?<!\bне )\b(?:погиб(?:ла|ли)?|умер(?:ла|ли)?|скончал(?:ся|ась|ись)|убил[аи]?)\b", text):
        facts["death"] = True
    if price := extract_price(text):
        damage = facts.get("damage") or re.search(r"\b(?:ремонт\w*|восстановлени\w*|починк\w*)\b", text)
        key = "damage_value" if damage else "object_value"
        facts[key] = price
        if re.search(r"\b(?:за (?:одну|один|штуку|единицу)|кажд(?:ая|ый|ое)|за шт\.)\b", text) and not re.search(
                r"\b(?:всего|итого|вместе|общая стоимость)\b", text):
            price["per_item"] = True

    events = []
    for action, pattern in [
        ("захват", r"схватил[аи]? (?:меня|его|ее|за (?:рук\w*|шею|плеч\w*|ворот\w*|куртк\w*|рукав\w*))"),
        ("толчок", r"(?:от|по)?толк(?:нул[аи]?|ал[аи]?)"),
        ("удар", rf"{_IMPACT}(?! по (?:\w+ )?(?:{_PROPERTY})\b)"),
    ]:
        for match in re.finditer(rf"(?<!\bне )\b{pattern}\b", text):
            if facts.get("retail") and re.search(
                    r"\b(?:охранник|продавец|кассир|сотрудник охраны) (?:его |ее |покупателя )?$",
                    text[:match.start()]):
                continue
            events.append((match.start(), {"action": action}))
            break
    if events or re.search(r"(?<!\bне )\bприменил[аи]? (?:силу|насилие)\b", text):
        facts["force_used"] = True
        instrument = re.search(rf"\b{_IMPACT}\b[^.!?]{{0,50}}(?<!не )\b({_INSTRUMENT})\b|"
                               rf"(?<!\bне )\b({_INSTRUMENT})\b[^.!?]{{0,40}}\b{_IMPACT}\b", text)
        if instrument and not re.search(rf"\b{_IMPACT}\b[^.!?]{{0,18}}\b(?:кулаком|рукой|ногой|ладонью)\b", text):
            facts["instrument"] = True
            name = instrument[1] or instrument[2]
            if re.fullmatch(r"(?:монтировк|палк|бит|дубинк|бутылк|труб|арматур|доск|лопат|сковород)(?:ой|ою|у)", name):
                facts["instrument_name"] = re.sub(r"(ой|ою|у)$", "а", name)
            elif name.endswith(("ом", "ем")):
                root = name[:-2]
                facts["instrument_name"] = {"молотк": "молоток", "камн": "камень"}.get(root, root)
    elif re.search(r"\b(?:без насилия|насилия не было|не (?:толкал[аи]?|толкнул[аи]?|ударил[аи]?|бил[аи]?|"
                   r"прикасал(?:ся|ась|ись)|применял[аи]? силу))\b", text):
        facts["force_used"] = False
    if re.search(r"\b(?:без оружия и предметов|ничем не бил|никаких предметов не использовал|"
                 r"на самом деле (?:он )?ударил (?:кулаком|рукой))\b", text):
        facts["instrument"] = False
    if match := re.search(r"(?<!\bне )\b(?:отдай(?:те)?|отдавай(?:те)?|снимай(?:те)?|потребовал[аи]?)\b", text):
        events.append((match.start(), {"action": "требование"}))
    for match in _TAKING.finditer(text):
        case = "nomn" if match[0].startswith(("похищен", "украден")) else "accs"
        argument = _argument(text, match, case)
        if argument == "person":
            if match[0].startswith(("похитил", "похищен", "украл", "украден")) or facts.get("forced_move"):
                facts["person_taken"] = True
            if match[0].startswith(("похитил", "похищен")):
                facts["forced_move"] = True
            continue
        if argument == "паспорт":
            facts["personal_document"] = True
        if argument in _ANIMALS and not match[0].startswith(("укра", "похит", "похищ")):
            clause = re.split(r"[,;:.!?]", text[match.start():], maxsplit=1)[0]
            if re.search(r"\b(?:сво[йеюяи]\w*|из воды|из огня|из приюта|из клиники|к ветеринару)\b", clause):
                continue
            if not (match[0].startswith(("взял", "отобрал", "стащ", "утащ")) or re.search(
                    r"\b(?:у (?:меня|него|нее|сосед\w*|хозяина)|чуж\w*|тайно|незаметно|без разрешения)\b", text)):
                continue
        # Достать орудие удара и завладеть чужой вещью — разные действия.
        if facts.get("force_used") and re.match(
                rf"(?:вытащил|забрал|выхватил)[аи]?\b[^.,!?]{{0,40}}\b(?:{_INSTRUMENT}|нож|топор|молоток|лом)\b",
                text[match.start():],
        ):
            continue
        if (argument in _ITEMS or facts.get("object_value") or facts.get("concealment")
                or facts.get("visibility") and argument is None):
            events.append((match.start(), {"action": "завладение"}))
            if argument in _ITEMS and match[0].startswith(("укра", "похит", "похищ")):
                facts["theft_reported"] = True
    if (facts.get("concealment") or facts.get("visibility")) and not facts.get("person_taken") and not any(
            event["action"] == "завладение" for _, event in events):
        if match := re.search(r"(?<!\bне )\b(?:взял[аи]?|засунул[аи]?|спрятал[аи]?|положил[аи]?)\b"
                              r"(?! (?:свой|свое|свою|его за|меня за)\b)", text):
            events.append((match.start(), {"action": "завладение"}))
    taking_sequence(text, facts, events)
    if injury := _FRACTURE.search(text):
        events.append((injury.start(), {"action": "перелом", "target": injury.group(injury.lastgroup)}))
    elif injury := re.search(r"(?<!\bне )\b(?:трещин[ауые] (?:в )?(?:кост\w*|ребр\w*|рук\w*|ног\w*)|"
                             r"гипс|перелом\w*|сотрясени\w*|травм[уыа]|ушиб\w*|ранени\w*)\b", text):
        events.append((injury.start(), {"action": "травма"}))
    if events and facts.get("actor_count") == 2:
        roles = re.search(r"\b(?:один|первый)\b.{1,350}?\b(?:второй|другой)\b", text)
        if roles:
            for position, event in events:
                if position >= roles.start():
                    event["actor"] = "первый" if position < roles.end() else "второй"
    if events:
        facts["events"] = [event for _, event in sorted(events)]

    if _REPORTED_THREAT.search(text):
        facts.update(threats=True, threat_to_life=True)
    for phrase in re.split(r"[.!?;]", text):
        if not _THREAT.search(phrase):
            continue
        facts["threats"] = True
        if _LIFE_THREAT.search(phrase):
            facts["threat_to_life"] = True
            break
    if re.search(r"(?<!\bне )\b(?:боял(?:ся|ась)|опасал(?:ся|ась)|опасаюсь|боюсь|воспринимал[аи]? всерьез|"
                 r"реально опасал\w*|основания опасаться|угроза была реальной)\b", text):
        facts["threat_fear"] = True
    if "threats" not in facts and re.search(r"\b(?:без угроз|угроз не было|не угрожал[аи]?)\b", text):
        facts["threats"] = False

    if re.search(r"\b(?:из|в) (?:\w+ )?карман[ае]?\b", text):
        facts["location"] = "карман"
    if re.search(r"(?<!\bне )\b(?:вытащил[аи]?|вынул[аи]?|украл[аи]?|достал[аи]?)\b[^.!?,]{0,60}"
                 r"\bиз (?:\w+ )?(?:кармана|сумки|рюкзака)\b", text) and re.search(
            r"\b(?:у (?:меня|него|нее)|из мо(?:его|ей)|куртки человека|при потерпевшем|за спиной|на плече)\b", text):
        facts["pickpocket_from_person"] = True
    return facts
