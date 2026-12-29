"""Явные признаки из рассказа. Отсутствие сведений не равнозначно отрицанию."""
import re

from .money import extract_price
from .schema import GroupType, HarmSeverity, ViolenceDanger, Visibility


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
_PERSON = (r"человека|людей|ребенка|детей|девушку|подростка|заложник\w*|сына|дочь|дочку|мальчика|"
           r"девочку|жену|мужа|родственника|потерпевшего|пассажира|сестру|брата")


def _statements(text):
    """Сохраняем факты перед «, какая статья?», исключаем предположения в самом вопросе."""
    parts = []
    for sentence in re.split(r"(?<=[.!?])", text):
        if sentence.endswith("?"):
            question = re.search(
                r"[,;:—–-]\s*(?:а |и )?(?:как(?:ая|ой|ие|ов\w*)?|по какой|что|это|будет ли|можно ли)\b",
                sentence,
            )
            if not question:
                continue
            sentence = sentence[:question.start()] + "."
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
    if re.search(r"\b(?:опасн\w* для жизни|потерял\w* зрение|потеря (?:слуха|зрения|речи)|"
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


def _property(text, facts):
    if re.search(r"\b(?:недостач[ауи]|не хватает|недосчитал\w*|пропал[аои]?|исчез[аоил]*|"
                 r"обнаружил[аи]? пропажу|пропаж[ауи])\b", text):
        facts["missing_property"] = True
    if re.search(r"\b(?:пока|когда|как только|стоило)\b[^.!?]{0,50}\b(?:отвернул\w*|отвлек\w*|отош\w*)\b|"
                 r"\b(?:спрятал[аи]?|пронес\w* мимо кассы|вынес\w* без оплаты|без оплаты|не заплатив)\b", text):
        facts["concealment"] = True
    if re.search(r"\b(?:магазин\w*|касс[ауые]|продав[ец]\w*|торгов\w+ зал\w*|супермаркет\w*)\b", text):
        facts["retail"] = True
    if re.search(rf"\b(?:похитил[аи]?|украл[аи]?|увел[аи]?|забрал[аи]?|пропал[аи]?|исчез[лаи]*)"
                 rf"(?: (?:у меня|мо\w*|нашего|чуж\w*|малолетнего|несовершеннолетн\w*))? (?:{_PERSON})\b", text):
        facts["person_taken"] = True
    if re.search(r"\b(?:принадлеж\w*|собственник\w*|владелец|ущерб|принадлежит)\s*(?:-|это)?\s*"
                 r"(?:ооо|ао|организаци\w*|компани\w*|юрлиц\w*|магазин\w*)\b", text):
        facts["owner"] = "организация"
    elif re.search(r"\b(?:мое имущество|частному лицу|гражданину|физлицу|лично мне|"
                   r"мои деньги|мой (?:кошелек|телефон|ноутбук)|мою (?:сумку|карту))\b", text):
        facts["owner"] = "гражданин"
    elif not facts.get("retail") and re.search(r"\bу (?:меня|него|нее)\b", text):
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
                   r"выдал[аи]? себя за|представил(?:ся|ась|ись) (?:сотрудником|работником))\b", text):
        facts["deception"] = True
    if re.search(r"\b(?:не (?:отдавал|передавал|передал|переводил|отдал)[аи]?|без (?:моего )?согласия|"
                 r"без передачи|никто ничего не передал|сам забрал)\b", text):
        facts["transfer"] = False
    elif re.search(r"(?<!\bне )\b(?:передал[аи]?|отдал[аи]?|перевел[аи]?|перевели|перечислил[аи]?|"
                   r"отправил[аи]? деньги|не (?:возражал|препятствовал)[аи]? (?:против )?изъятия)\b", text):
        facts["transfer"] = True
    if re.search(r"\b(?:ошибк\w* (?:учета|при подсчете)|нашл(?:ись|ась|ось|ся)|ничего не (?:взял|украл|пропало)|"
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
        ("forced_move", r"похитил[аи]?|увез(?:ла|ли)? силой|(?:насильно|силой) увез(?:ла|ли)?"),
        ("minor", r"ребен(?:ка|ок)|детей|несовершеннолетн\w*|малолетн\w*"),
        ("known_age", r"заведомо несовершеннолетн\w*|знал[аи]?,? что (?:он|она|это) (?:еще )?(?:ребенок|несовершеннолетн\w*)"),
        ("two_victims", r"(?:убил[аи]?|похитил[аи]?|избил[аи]?|ударил[аи]?) (?:сразу )?(?:двух|двоих|троих|трех|нескольких|[2-9])"
                        r"(?: (?:людей|человек|лиц|детей|мужчин|женщин)|(?=[.!?]|$))"),
        ("misappropriation", r"присвоил[аи]?|растратил[аи]?|обратил[аи]? в свою пользу"),
        ("personal_document", r"(?:похитил[аи]?|украл[аи]?|стащил[аи]?|забрал[аи]?)\b[^.!?]{0,40}\bпаспорт\w*"),
        ("entrusted", r"вверил[аи]?|вверенн\w*|передал[аи]? на хранение"),
        ("temporary_use", r"(?:чтобы |просто |решил[аи]? )?покататься|без цели хищения|только на время"),
        ("against_will", r"против (?:моей |его |ее |их )?воли|без (?:спроса|(?:моего |его |ее )?(?:разрешения|согласия))"),
        ("vehicle_use", r"(?:угнал[аи]?|забрал[аи]?|взял[аи]?|завладел[аи]?)\b[^.!?]{0,40}\b(?:машин\w*|автомобил\w*|мотоцикл\w*|авто)"),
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
    text = " ".join(text.casefold().replace("ё", "е").split())
    facts = {}
    statements = _statements(text)
    _group(statements, facts)
    _visibility(text, facts)
    _harm(statements, facts)
    _property(statements, facts)
    _damage(text, facts)
    _special_status(statements, facts)
    _elements(statements, facts)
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
        ("захват", r"схватил[аи]? (?:меня|его|ее|за)"),
        ("толчок", r"(?:от|по)?толк(?:нул[аи]?|ал[аи]?)"),
        ("удар", rf"{_IMPACT}(?! по (?:\w+ )?(?:{_PROPERTY})\b)"),
    ]:
        match = re.search(rf"(?<!\bне )\b{pattern}\b", text)
        if match:
            events.append((match.start(), {"action": action}))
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
    for action, pattern in [
        ("требование", r"отдай(?:те)?|отдавай(?:те)?|снимай(?:те)?|потребовал[аи]?"),
        ("завладение", r"отобрал[аи]?|выхватил[аи]?|сдернул[аи]?|сорвал[аи]?|забрал[аи]?|"
                        r"украл[аи]?|похитил[аи]?|стащил[аи]?|украден[аоы]?|похищен[аоы]?|"
                        r"вытащил[аи]?|унес(?:ла|ли)?|вынес(?:ла|ли)?|утащил[аи]?|"
                        r"(?:тайно|незаметно|открыто) взял[аи]?|"
                        r"(?:спрятал[аи]?|положил[аи]?)[^.!?]{0,80}(?:без оплаты|не заплатив|мимо кассы)"),
    ]:
        match = re.search(rf"(?<!\bне )\b(?:{pattern})\b", text)
        if match and action == "завладение":
            # Достать орудие удара и завладеть чужой вещью — разные действия.
            if facts.get("person_taken") or (facts.get("force_used") and re.match(
                rf"(?:вытащил|забрал|выхватил)[аи]?\b[^.,!?]{{0,40}}\b(?:{_INSTRUMENT}|нож|топор|молоток|лом)\b",
                text[match.start():],
            )):
                continue
        if match:
            events.append((match.start(), {"action": action}))
    if (facts.get("concealment") or facts.get("visibility")) and not facts.get("person_taken") and not any(
            event["action"] == "завладение" for _, event in events):
        if match := re.search(r"(?<!\bне )\b(?:взял[аи]?|засунул[аи]?|спрятал[аи]?|положил[аи]?)\b"
                              r"(?! (?:свой|свое|свою|его за|меня за)\b)", text):
            events.append((match.start(), {"action": "завладение"}))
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

    if re.search(r"(?<!\bне )\b(?:угрож(?:ал[аи]?|ает|ают|ая)|пригрозил[аи]?|а то (?:хуже будет|будет хуже))\b", text):
        facts["threats"] = True
        if re.search(r"\b(?:убью|убить|убийством|лишить жизни|тяжк\w* вред\w*|зарежу|зарезать|застрелить)\b", text):
            facts["threat_to_life"] = True
    if re.search(r"\b(?:боял(?:ся|ась)|опасал(?:ся|ась)|опасаюсь|боюсь|воспринимал[аи]? всерьез|"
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
