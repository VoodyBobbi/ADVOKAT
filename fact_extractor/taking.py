"""Связываем действие с вещью, реакцией очевидца и последующим уходом."""
import re

from .schema import Visibility


_ITEM = (r"сум(?:к|очк)\w*|рюкзак\w*|портфел\w*|пакет\w*|кошел\w*|барсетк\w*|"
         r"телефон\w*|смартфон\w*|ноутбук\w*|планшет\w*|чемодан\w*|цепочк\w*|"
         r"покупк\w*|товар\w*|продукт\w*|вещ\w*|имуществ\w*|деньг\w*|выручк\w*")
_MOVE = re.compile(r"(?<!\bне )\b(?:убежал[аи]?|побежал[аи]?|удрал[аи]?|скрыл(?:ся|ась|ись)|"
                   r"рванул[аи]?|бросил(?:ся|ась|ись) бежать|умчал(?:ся|ась|ись)|"
                   r"выбежал[аи]?|уш(?:ел|ла|ли)|выш(?:ел|ла|ли)|уехал[аи]?)\b")
_GRAB = re.compile(
    rf"(?<!\bне )\b(?P<verb>схватил[аи]?|подхватил[аи]?|хватанул[аи]?|дернул[аи]?|"
    rf"рванул[аи]?|вырвал[аи]?|взял[аи]?) (?:у (?:меня|нее|него) )?(?:за )?"
    rf"(?:(?:мою|мой|мои|ее|его|чуж\w*|дамск\w*) )?(?:{_ITEM})\b"
)
_STOP = re.compile(r"\b(?:стой(?:те)?|держи(?:те)?|останови(?:сь|тесь)|верни(?:те)?|"
                   r"окликнул[аи]?|окрикнул[аи]?|потребовал[аи]? остановиться|"
                   r"попытал(?:ся|ась|ись) (?:его |ее |их )?(?:задержать|остановить|схватить))\b")
_REACT = re.compile(r"(?<!\bне )\b(?:оглянул(?:ся|ась|ись)|обернул(?:ся|ась|ись)|"
                    r"вырвал(?:ся|ась|ись)|оттолкнул[аи]?|толкнул[аи]?|услышал[аи]?|"
                    r"проигнорировал[аи]?|несмотря на (?:крик|окрик|требовани\w*))\b")
_BYPASS = re.compile(r"(?<!\bне )\b(?:мимо касс\w*|в обход касс\w*|без оплаты|не заплатив|"
                     r"не оплатив|не (?:оплатил[аи]?|заплатил[аи]?))\b")


def taking_sequence(text, facts, events):
    """Рывок за вещь, проход мимо кассы и сам по себе уход не доказывают хищение."""
    if facts.get("person_taken") or facts.get("taking_denied"):
        return
    taken = next((pos for pos, event in events if event["action"] == "завладение"), None)
    if re.search(r"\b(?:не удалось (?:вырвать|забрать)|не (?:смог[лаи]* (?:вырвать|забрать)|"
                 r"вырвал[аи]?|удалось завладеть)|(?:сумка|вещь) осталась у)\b", text):
        return
    grab = _GRAB.search(text)
    if grab:
        depart = _MOVE.search(text, grab.end())
        from_person = re.search(r"\b(?:у меня|у него|у нее|из (?:\w+ )?рук\w*|с (?:моего )?плеча|"
                                r"на плече|мою|мой|чуж\w+)\b", text)
        if depart and (from_person or _STOP.search(text) or grab["verb"].startswith("вырвал")):
            if taken is None:
                taken = grab.start()
                events.append((taken, {"action": "завладение"}))
            if grab["verb"].startswith(("дернул", "рванул", "вырвал")):
                facts["pulled_item"] = True

    bypass = _BYPASS.search(text)
    if bypass and facts.get("retail"):
        paid = re.search(r"(?<!\bне )\b(?:оплачен\w*|оплатил[аи]?|заплатил[аи]?|"
                         r"со? сво(?:им|ей|ими) (?:пакетом|сумкой|покупками))\b", text)
        goods = re.search(r"\b(?:набрал[аи]?|взял[аи]?|сложил[аи]?|положил[аи]?|спрятал[аи]?|"
                          r"наполнил[аи]?)\b[^.!?]{0,80}\b(?:корзин\w*|товар\w*|продукт\w*|"
                          r"тележк\w*|пакет\w*|сумк\w*|с полки)\b", text)
        depart = _MOVE.search(text, bypass.end())
        if depart and goods and not paid and re.search(
                rf"\b(?:с|со) (?:\w+ )?(?:{_ITEM}|ним|ней|ними)\b", text[depart.end():depart.end() + 55]):
            if taken is None:
                taken = goods.start()
                events.append((taken, {"action": "завладение"}))
            facts["carried_out"] = True
            if re.search(r"\b(?:без оплаты|не оплатил[аи]?|не заплатил[аи]?|неоплаченн\w*)\b", text):
                facts["unpaid"] = True

    if taken is None:
        return
    stop = _STOP.search(text)
    if stop and not re.search(r"\b(?:не слышал[аи]?|не услышал[аи]?|не заметил[аи]? окрика)\b", text):
        reaction = _REACT.search(text, stop.start())
        if reaction and (taken > reaction.end() or _MOVE.search(text, reaction.end())):
            facts.update(continued_after_notice=True, visibility=Visibility.SEEN.value, open_taking=True)
