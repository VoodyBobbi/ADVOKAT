"""Рубли в сообщениях и нормах. Числа извлекаются без привязки к редакции закона."""
from decimal import Decimal
import re

_WORDS = {
    "один одна одну одного одной": 1, "два две двух": 2, "три трех": 3, "четыре четырех": 4,
    "пять пяти": 5, "шесть шести": 6, "семь семи": 7, "восемь восьми": 8, "девять девяти": 9,
    "десять десяти": 10, "одиннадцать одиннадцати": 11, "двенадцать двенадцати": 12,
    "тринадцать тринадцати": 13, "четырнадцать четырнадцати": 14, "пятнадцать пятнадцати": 15,
    "шестнадцать шестнадцати": 16, "семнадцать семнадцати": 17, "восемнадцать восемнадцати": 18,
    "девятнадцать девятнадцати": 19, "двадцать двадцати": 20, "тридцать тридцати": 30,
    "сорок сорока": 40, "пятьдесят пятидесяти": 50, "шестьдесят шестидесяти": 60,
    "семьдесят семидесяти": 70, "восемьдесят восьмидесяти": 80, "девяносто девяноста": 90,
    "сто ста": 100, "двести двухсот": 200, "триста трехсот": 300, "четыреста четырехсот": 400,
    "пятьсот пятисот": 500, "шестьсот шестисот": 600, "семьсот семисот": 700,
    "восемьсот восьмисот": 800, "девятьсот девятисот": 900,
}
_VALUES = {word: n for forms, n in _WORDS.items() for word in forms.split()}
_SCALES = {"тыс": 1000, "милл": 1_000_000, "млн": 1_000_000}
_SCALE = r"(?:тыс(?:яч[аиуе]?)?|миллион(?:а|ов)?|млн)\.?"
_DIGITS = r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d{1,2})?"
_TOKEN = rf"(?:{_DIGITS}|(?:{'|'.join(_VALUES)})\b|{_SCALE}(?!\w))"
_NUMBER = re.compile(rf"(?<![\w.]){_TOKEN}(?:(?:\s+|(?<=\d)(?=[а-я])){_TOKEN}){{0,10}}(?!\w)")
_RUBLES = re.compile(r"\s*(?:₽|р\.?(\s|$)|руб(?:\.|л(?:ей|я|ь))?\b)")
_RELATIONS = (
    (r"не менее|не меньше|от|>=|≥", ">="), (r"не более|не больше|не превыша\w*|<=|≤", "<="),
    (r"больше|более|выше|свыше|превыша\w*|>", ">"), (r"меньше|менее|ниже|до|<", "<"),
    (r"около|примерно|порядка|~", "~"),
)


def _value(text):
    total = current = Decimal(0)
    for token in re.findall(_TOKEN, text):
        if token[0].isdigit():
            current += Decimal("".join(token.split()).replace(",", "."))
        elif token in _VALUES:
            current += _VALUES[token]
        else:
            scale = next(value for stem, value in _SCALES.items() if token.startswith(stem))
            total += (current or 1) * scale
            current = Decimal(0)
    return total + current


def _amounts(text):
    for match in _NUMBER.finditer(text):
        prefix, suffix = text[:match.start()].rstrip(), text[match.end():]
        relation = next((rel for pattern, rel in _RELATIONS if re.search(rf"(?:^|\s)({pattern})$", prefix)), "=")
        rubles = bool(_RUBLES.match(suffix))
        scaled = bool(re.search(_SCALE, match[0]))
        if not (rubles or scaled or match[0][0].isdigit()):
            continue
        yield match, _value(match[0]), relation, rubles, scaled


def ruble_values(text):
    """Только суммы, относящиеся к рублям, без номеров статей и частей."""
    text = " ".join(text.casefold().replace("ё", "е").split())
    return [value for _, value, _, rubles, _ in _amounts(text) if rubles]


def extract_price(text):
    """Сохраняем границу вместо подмены «больше N» точной ценой N."""
    candidates = []
    for match, value, relation, rubles, scaled in _amounts(text):
        prefix, suffix = text[:match.start()].strip(), text[match.end():].strip()
        if re.match(r"(?:евро|доллар|usd|eur|[$€]|дн|лет|час|месяц|человек|год|%|балл|недел|минут)", suffix):
            continue
        if not rubles:
            cue = r"\b(?:стоимость\w*|сто(?:ит|ят|ил[аои]?)|сумм\w*|цен[аеу]|ущерб\w*|руб\w*|всего|обош\w*)\b"
            if not (scaled or re.search(cue, prefix[-40:]) or re.match(cue, suffix) or
                    re.fullmatch(r"(?:да,?\s+)?(?:больше|более|свыше|меньше|ровно|примерно|около)?", prefix)
                    and not suffix.rstrip(" .!?")):
                continue
        score = 2 if rubles else int(scaled)
        if re.search(r"\b(?:всего|в сумме|вместе|итого|общая стоимость)\b.{0,16}$", prefix):
            score += 3
        candidates.append((score, match.start(), {"amount": format(value, "f"), "currency": "руб",
                                                  "relation": relation, "explicit_currency": rubles}))
    return max(candidates)[2] if candidates else None


def exceeds(price, threshold):
    """Трёхзначное сравнение с открытой нижней границей."""
    if not price or threshold is None:
        return None
    value = Decimal(price["amount"])
    relation = price.get("relation", "=")
    if relation == "=":
        return value > threshold
    if relation == ">" and value >= threshold or relation == ">=" and value > threshold:
        return True
    if relation in {"<", "<="} and value <= threshold:
        return False
    return None


def display_rubles(number):
    return f"{number:,}".replace(",", " ").replace(".", ",") + " руб."
