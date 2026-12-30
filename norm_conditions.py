"""Условия из диспозиций и примечаний. Значение условия определяет текст акта, а не номер статьи."""
from dataclasses import dataclass
import re

from case_evidence import Criterion, Status
from document_index_manager import has_textual_basis
from fact_extractor.circumstances import statements
from fact_extractor.money import extract_price
from legal_documents import normalize
from legal_provisions import Provision, conditions
from morphology import lemma


def omission_evidence(provision, fragments):
    """По одному предмету обязанности нельзя подтвердить её нарушение.

    Для отрицательных названий действий проверяем связь отрицания со сказуемым.
    None означает, что правило для этой диспозиции неприменимо.
    """
    head = re.sub(r"^\d+(?:\.\d+)*\.\s+", "", provision.norm).split()[0]
    if not re.fullmatch(r"не(?:\w+ние|уплата|выплата)", head):
        return None
    root = head[2:6]
    # Разные способы сообщить об отсутствии платежа или иной выплаты.
    if "плата" in head:
        root = r"(?:плат|уплат|выпла|перев[ео]|перечисл|отдал|поступ|получ|заплат)"
    predicate = re.compile(
        rf"\b(?:{head}\w*|не (?:\w+ ){{0,2}}{root}\w*|{root}\w* (?:так и )?не (?:было|стали?|будет|стал[аи])"
        rf"|отказ\w* (?:\w+ )?{root}\w*|перестал\w* {root}\w*)\b")
    result = []
    for f in fragments:
        text = statements(normalize(f.quote))
        if predicate.search(text) or "плата" in head and re.search(
                r"\b(?:ни (?:одн\w* )?(?:копейк\w*|рубл\w*|платеж\w*)|задолженност\w*|"
                r"(?:платеж\w*|выплат\w*|денег|перевод\w*) (?:нет|не было))\b", text):
            result.append(f)
    return tuple(result)


def _condition(phrase, norm, impact="required"):
    """Запрещаем подтверждать специальные условия фразой без сведений об этом условии."""
    text = normalize(phrase)
    if "размере" in text and re.search(r"значительном|крупном", text):
        return Requirement(phrase, norm, impact, key="amount")
    if "значительный ущерб" in text or "значительного ущерба" in text:
        return Requirement(phrase, norm, impact, anchor=r"значительн\w* (?:материальн\w* )?ущерб")
    if text.startswith(("с целью ", "в целях ")):
        return Requirement(phrase, norm, impact, question="С какой целью это было сделано?",
                           anchor=r"\b(?:цел\w*|для|чтобы|ради|хотел\w*|намеревал\w*|сбыт\w*|продал\w*)\b")
    if "административному наказанию" in text:
        return Requirement(phrase, norm, impact, anchor=r"административн\w+ (?:наказан|ответственност)")
    return Requirement(phrase, norm, impact, priority=4 if impact == "qualifier" else 1)


@dataclass(frozen=True)
class Requirement:
    name: str
    norm: Provision
    impact: str = "required"
    question: str = ""
    priority: int = 1
    alternative: str = ""
    # Лексический фильтр только снимает неподкреплённую отметку модели.
    anchor: str = ""
    key: str = ""


def _recurrence(main, notes, text):
    if "неоднократно" not in main.norm:
        return
    definition = next((p for p in notes if "неоднократно" in p.norm
                       and "административному наказанию" in p.norm and "аналогичн" in p.norm), None)
    if not definition:
        yield Requirement("Неоднократность", main, question="Что известно о предыдущих таких действиях?")
        return
    # Вид упомянутой меры позволяет уточнить её основание, но не её юридическую природу.
    sanction = next((word for pattern, word in [
        (r"обязательн\w* работ", "Обязательные работы"), (r"\bштраф\w*", "Штраф"),
        (r"\bарест\w*", "Арест"), (r"\bнаказани\w*", "Наказание"),
    ] if re.search(pattern, text)), "")
    act = "аналогичное деяние"
    if "неуплат" in main.norm and "алимент" in text:
        act = "неуплату алиментов"
    if "решения суда" in main.norm and re.search(r"\bсуд(?:а|ом|ебн\w*)?\b", text):
        act += " по тому же решению суда"
    question = (f"{sanction} назначили именно за {act}?" if sanction else
                f"Назначалось ли ранее административное наказание за {act}?")
    yield Requirement("Основание прежнего наказания за аналогичное деяние", definition,
                      question=question, key="previous",
                      anchor=r"(?:за (?:такое же|то же|аналогичн|друг|иное|неуплат)|не (?:привлекал|наказывал)|"
                             r"наказани\w* не было|никак\w* наказани\w*)")
    if "в период" in definition.norm:
        yield Requirement("Новое деяние в период действия административного наказания", definition,
                          question="Продолжалось ли нарушение в период, когда лицо считалось подвергнутым "
                                   "административному наказанию?",
                          anchor=r"в период|после наказания|срок наказания|считал\w* подвергнут", key="period")


def requirements(candidate, selected, story):
    main = candidate.base or candidate.provision
    law = main.norm
    notes = [p for p in selected if "note" in p.path and
             p.doc["meta"]["article"] == main.doc["meta"]["article"]]
    result = list(_recurrence(main, notes, normalize(story)))
    if "в нарушение решения суда" in law:
        alternative = "основание обязанности" if "или нотариально удостоверенного соглашения" in law else ""
        result.append(Requirement("Обязанность по решению суда", main, alternative=alternative,
                                  question="На каком основании установлена обязанность?",
                                  anchor=r"\bсуд\w*\b|решени\w*|приказ\w*", key="order"))
        if alternative:
            result.append(Requirement("Нотариально удостоверенное соглашение", main,
                                      alternative=alternative, anchor=r"нотари\w*|соглашени\w*"))
    if "без уважительных причин" in law:
        result.append(Requirement("Отсутствие уважительных причин", main,
                                  question="Что известно о причинах неисполнения обязанности?",
                                  anchor=r"уважительн\w* причин\w*|причин\w*|болезн\w*|не мог\w*|не хотел\w*"))
    if "несовершеннолетн" in law and "нетрудоспособн" in law:
        result.append(Requirement("Возраст либо нетрудоспособность получателя", main,
                                  question="Каков был возраст получателя средств в период неуплаты?"
                                  if "неуплат" in law else "Каков был возраст потерпевшего?",
                                  anchor=r"несовершеннолетн|малолетн|нетрудоспособн|инвалид|\d+[- ](?:лет|год)"))
    if candidate.base and candidate.base != candidate.provision:
        result.append(_condition(candidate.provision.quote, candidate.provision, "qualifier"))
    if "умышленн" in law:
        result.append(Requirement("Умышленный характер действия", main,
                                  anchor=r"умышленн|намеренн|специально|с целью|хотел|случайно|неосторожн"))
    # Не превращаем перечисление альтернатив в несколько одновременно обязательных признаков.
    for phrase in conditions(main.quote)[1:]:
        if (len(phrase) < 8 or "неоднократно" in phrase or phrase.startswith(("либо ", "или ", "а равно "))
                or phrase in {"то есть", "совершенные", "совершенное"}):
            continue
        if re.match(r"^(?:если |в целях |с целью |без |в связи с |против воли|под угрозой|при отсутствии|"
                    r"повлекш|причинивш|совершенн\w* (?:лицом|в |с )|подвергнут\w* административному)", phrase, re.I):
            result.append(_condition(phrase, main))
    for p in selected:
        if p in notes and "освобождается от уголовной ответственности" in p.norm:
            result.append(Requirement("Условия освобождения от ответственности", p, "release", priority=5,
                                      anchor=r"погасил\w*|возместил\w*|выплатил\w*|добровольн\w*|освобожд\w*"))
        elif not p.doc["meta"].get("special_part") and "не является преступлением" in p.norm:
            if "в состоянии необходимой обороны" in p.norm:
                result.append(Requirement("Защита от продолжающегося посягательства", p, "exclusion",
                                          question="Когда вы ответили силой, нападение ещё продолжалось или уже закончилось?",
                                          anchor=r"продолжа\w*|закончил\w*|прекратил\w*|оборон\w*|защища\w*|отбива\w*",
                                          priority=0))
            else:
                result.append(Requirement("Обстоятельства, исключающие преступность деяния", p, "exclusion"))
    # Неделимые диспозиции тоже проверяются по полному тексту, включая субъект и способ.
    result.append(Requirement("Соответствие деяния, предмета, субъекта и потерпевшего диспозиции", main,
                              key="scope"))
    return result


def assess(req, value, fragments, candidate):
    """Модель указывает номера фраз. Статус без доказательства по умолчанию неизвестен."""
    answer = next((f for f in reversed(fragments) if req.question and f.question == req.question
                   and re.match(r"^(да|нет)\b", normalize(f.quote))), None)
    evidence = next((f for f in fragments if value in ("+" + str(f.id), "-" + str(f.id))), None)
    status = Status.UNKNOWN
    if req.key == "amount":
        # Критерий размера проверяем только по расчёту из примечания, даже если
        # модель выбрала фразу с описанием самого действия.
        evidence = next((f for f in reversed(fragments) if extract_price(normalize(f.quote))), None)
        if evidence and candidate.notes and not candidate.article_only:
            status = Status.CONTRADICTED if candidate.excluded else Status.CONFIRMED
    elif answer and req.key in {"previous", "period"}:
        evidence = answer
        status = Status.CONFIRMED if normalize(answer.quote).startswith("да") else Status.CONTRADICTED
    elif evidence and (not req.anchor or re.search(req.anchor, normalize(evidence.quote))):
        status = Status.CONFIRMED if value.startswith("+") else Status.CONTRADICTED
        if req.key == "scope" and candidate.semantic_only:
            # Для пересказа без буквального совпадения нужна утвердительная реплика.
            # Поисковые термины и вопрос бота никогда не участвуют в проверке.
            text = normalize(evidence.quote)
            negated = any(lemma(word).endswith(("ть", "ться")) for word in re.findall(r"\bне\s+([а-я]+)", text))
            if not statements(text) or negated and not omission_evidence(req.norm, (evidence,)):
                status = Status.UNKNOWN
        elif req.key == "scope" and not has_textual_basis(evidence.quote, req.norm.quote, ""):
            # Например, отрицание ответа на звонки не опровергает исполнение иной обязанности.
            status = Status.UNKNOWN
        if re.search(r"\b(?:может быть|возможно|наверное|кажется|предположительно|не знаю)\b",
                     normalize(evidence.quote)):
            status = Status.UNKNOWN
    if req.key == "previous":
        # Уточнение может исправить и ранее данный краткий ответ.
        denial = next((f for f in reversed(fragments) if re.search(
            r"(?:административн\w* наказани\w* не было|к административн\w* ответственности не привлекал\w*)",
            normalize(f.quote))), None)
        if denial and (not answer or denial.id > answer.id):
            status, evidence = Status.CONTRADICTED, denial
    return Criterion(req.name, status, req.norm, (evidence,) if status != Status.UNKNOWN else (),
                     req.impact, req.question, req.priority, req.alternative)


def short_reason(candidate, checks):
    """Короткое объяснение из диспозиции. Не выдаём неизвестные условия за установленные."""
    if candidate.suggestion:
        return candidate.suggestion
    part = candidate.base or candidate.provision
    phrase = conditions(part.quote)[0]
    # Отделяем собственно действие от условий, уточняемых по примечанию.
    head, sep, rest = phrase.partition(" без уважительных причин")
    if sep:
        target = re.search(r"\bсредств на содержание (?:несовершеннолетних |нетрудоспособных )?(\w+)", rest)
        if target:
            head += " средств на содержание " + target[1]
        if any(c.name == "Обязанность по решению суда" and c.status == Status.CONFIRMED for c in checks):
            head += " по решению суда"
        return head
    if len(phrase) > 140 or len(phrase.split()) < 2 or candidate.semantic_only:
        phrase = candidate.article.title.capitalize()
    if len(phrase) > 175:
        phrase = phrase[:175].rsplit(" ", 1)[0].rstrip(",") + "…"
    return "Проверяется соответствие признакам «" + phrase + "»"
