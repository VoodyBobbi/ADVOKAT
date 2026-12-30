"""Паспорт нормативного акта и разбиение текста с координатами норм."""
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re

from documents.docx_reader import Block

MAX_CHUNK_SIZE = 1500
OVERLAP = 150
# Основная единица поиска в УК — часть статьи со всеми её пунктами и санкцией.
# Превышать целевой размер можно лишь ради целостности одной такой единицы.
CODE_TARGET_SIZE = 2200
CODE_MAX_SIZE = 4000
CODE_OVERLAP = 220
CRIMINAL_CODE = re.compile(r"\b(?:уголовный\s+кодекс|ук)\s+(?:российской\s+федерации|рф)\b", re.I)
MONTHS: list[str] = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
DATE = rf"(?:\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{4}}|\d{{1,2}}\s+(?:{'|'.join(MONTHS)})\s+\d{{4}})"
NUMBER = r"(?:№|(?<!\w)N[oо]?\.?)\s*([\w]+(?:[-–—/][\w]+)*)"
ISSUE = re.compile(rf"(?<!\d)({DATE})\s*(?:г(?:ода|\.)?)?\s*,?\s*{NUMBER}", re.I)
REVISION = re.compile(rf"\b(?:ред\.|в\s+редакции)\s*от\s*({DATE})", re.I)
KIND = re.compile(r"\b(федеральный\s+(?:конституционный\s+)?закон|кодекс|закон|указ|приказ|"
                  r"постановление|распоряжение|положение|регламент|решение|конституция|правила|инструкция)\b", re.I)
PARTS = ("первая", "вторая", "третья", "четвертая", "пятая", "шестая")
PART = re.compile(r"\bчасть\s+(первая|вторая|третья|четв[её]ртая|пятая|шестая|[ivx]+|\d+)\b", re.I)
SECTION = re.compile(r"^(?:(?:УК|КоАП)\s+РФ\s+)?(приложение|раздел|подраздел|глава|статья|ст\.)\s*[№N]?\s*"
                     r"(\d+(?:\.\d+)*|[IVXLCDM]+|[А-ЯЁ])(?=\s|[.):–—-]|$)", re.I)
ITEM = re.compile(r"^(?:(часть|пункт|подпункт|ч\.|п\.|пп\.)\s*)?"
                  r"((?:\d+|[а-яёa-z])(?:\.\d+)*)([.)]|\s*[-–—])?(?=\s|$)", re.I)
LEVELS = ("appendix", "section", "subsection", "chapter", "article")
SECTION_KEYS = dict(zip(("приложение", "раздел", "подраздел", "глава", "статья"), LEVELS))
SECTION_KEYS["ст."] = "article"
LABELS = {"appendix": "приложение", "section": "раздел", "subsection": "подраздел",
          "chapter": "глава", "article": "ст.", "clause": "ч.", "point": "п.", "subpoint": "подп."}
NOTE = re.compile(r"^примечани[ея]\b[.:\s]*(?:(\d+(?:\.\d+)*)[.)](?:\s|$))?", re.I)
_EDITORIAL = re.compile(r"^[\s|]*(?:консультантплюс\s*:\s*примечание|список изменяющих документов|"
                        r"\([^)]*(?:в ред\.|в редакции|введен\w*)\s+федеральн\w+\s+закон\w*[^)]*\)$)", re.I)
COMMENT = re.compile(r"^(?:(?:научно-практический|постатейный|второй|другой)\s+)?"
                     r"комментари[ий]\b(?:\s+к\s+(?:ст\.|статье)\s*(\d+(?:\.\d+)*))?", re.I)


def normalize(text):
    return " ".join(text.lower().replace("ё", "е").replace("–", "-").replace("—", "-").split())


def iso_date(text):
    parts = re.split(r"[\s./-]+", text.lower())
    try:
        month = int(parts[1]) if parts[1].isdigit() else MONTHS.index(parts[1]) + 1
        return date(int(parts[2]), month, int(parts[0])).isoformat()
    except (ValueError, IndexError):
        return ""


def display_date(value):
    return ".".join(reversed(value.split("-")))


def part_number(value):
    value = normalize(value)
    if value in PARTS:
        return str(PARTS.index(value) + 1)
    return {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6"}.get(value, value)


@dataclass(frozen=True)
class Act:
    title: str
    kind: str = ""
    issuer: str = ""
    issued: str = ""
    number: str = ""
    part: str = ""
    revision: str = ""

    def identity(self, filename):
        if self.kind == "комментарий":
            return ("comment", normalize(Path(filename).stem))
        if self.kind == "кодекс" and re.fullmatch(r"(?:уголовный кодекс|ук) (?:рф|российской федерации)",
                                                normalize(self.title)):
            return ("ук рф", self.part)
        if not (self.kind and self.issued and self.number):
            return ("file", normalize(Path(filename).stem), self.part)
        issuer = normalize(self.issuer).replace("российской федерации", "рф")
        name = normalize(self.title).replace("российской федерации", "рф") if self.kind == "кодекс" else ""
        return (normalize(self.kind), issuer, self.issued, normalize(self.number), name, self.part)

    def label(self):
        title = self.title
        if self.part and not PART.search(title):
            title += f" (часть {self.part})"
        if self.issued:
            title += " от " + display_date(self.issued)
        if self.number:
            title += " № " + self.number
        return title + (f", ред. от {display_date(self.revision)}" if self.revision else ", дата редакции не указана")


def _item(text):
    match = ITEM.match(text)
    if not match or re.match(DATE, text, re.I):
        return None
    if match[1] or match[3] or "." in match[2]:
        return match
    return None


def parse_act(blocks: list[Block], filename: str) -> Act:
    """Реквизиты берём только из заголовка до начала норм и списка изменений."""
    lines = []
    for block in blocks[:30]:
        if block.kind == "comment":
            continue
        for raw in block.text.splitlines():
            line = " ".join(raw.split()).strip()
            if not line or re.match(r"^(?:документ предоставлен|дата сохранения|источник публикации)", line, re.I):
                continue
            if (SECTION.match(line) or _item(line) or
                    re.match(r"^(принят[аоы]?|одобрен[аоы]?|список изменяющих|приказываю|постановляю|"
                             r"дата публикации|опубликован|вступает в силу|в соответствии с|на основании|"
                             r"настоящий |согласно |\(?(?:в ред\.|в редакции) (?!от\b))", line, re.I)):
                break
            lines.append(line)
        else:
            continue
        break
    original = " ".join(lines)[:2200]
    # В названии поправок могут стоять реквизиты другого акта. Сохраняем
    # само название для выдачи, но не извлекаем из него паспорт или редакцию.
    header = re.sub(r'[«"](?:Об?|Обо)\s+[^»"]+[»"]', " ", original, flags=re.I)
    header = re.split(r"\b(?:с изм\.|с изменениями|вступа\w* в силу|опубликован\w*|принят[ао]? гос|"
                      r"одобрен[ао]? совет|в соответствии с|согласно федеральному)", header, maxsplit=1, flags=re.I)[0]
    issues = list(ISSUE.finditer(header))
    if len(issues) > 1:
        header = header[:issues[1].start()]
    revision = REVISION.search(header)
    edited = iso_date(revision[1]) if revision else ""
    clean = REVISION.sub("", header).replace("()", " ").strip(' «"')
    kind_match = KIND.search(clean)
    kind = kind_match[1].lower() if kind_match else ""
    # Отдельная ссылка в названии «О ... от ... № ...» не является паспортом акта.
    passport = clean if kind == "кодекс" else re.split(r'\s+(?:«|"|об?\s)', clean, maxsplit=1, flags=re.I)[0]
    issue = ISSUE.search(passport)
    issued, number = (iso_date(issue[1]), issue[2]) if issue else ("", "")
    if not issue:
        number_match = re.search(NUMBER, passport, re.I)
        date_match = re.search(DATE, passport, re.I)
        if number_match:
            number = number_match[1]
        if date_match:
            issued = iso_date(date_match[0])
    part = PART.search(clean) if kind == "кодекс" else None
    part_id = part_number(part[1]) if part else ""
    issuer = ""
    title = Path(filename).stem
    if kind_match:
        beginning = clean[:kind_match.start()]
        beginning = ISSUE.sub("", beginning).strip(' ,«"')
        beginning = re.sub(r"^Российская Федерация\s+", "", beginning, flags=re.I)
        tail = clean[kind_match.end():]
        tail = re.split(rf"\s*(?:\bот\s+{DATE}|{DATE}|{NUMBER}|\(|«|\"|\bоб?\s)", tail,
                        maxsplit=1, flags=re.I)[0].strip(' ,»"')
        if kind == "кодекс":
            title = beginning + " " + clean[kind_match.start():]
            title = re.split(rf"\s+от\s+{DATE}|{DATE}|{NUMBER}|\s*\(", title, maxsplit=1, flags=re.I)[0]
            title = PART.sub("", title).strip(' «»",') or Path(filename).stem
            issuer = "РФ" if re.search(r"\b(РФ|Российской Федерации)\b", title, re.I) else tail
        else:
            if kind.startswith("федеральный"):
                issuer = "РФ"
            elif kind == "закон":
                issuer = tail or beginning
            else:
                issuer = beginning or tail
            title = f"{kind.capitalize()} {issuer}".strip()
            quoted = re.search(r'[«"]([^»"]+)[»"]', original)
            if quoted:
                title += f" «{quoted[1]}»"
            else:
                subject = next((s for s in lines if re.match(r"^О(б|бо)?\s", s, re.I)), "")
                if subject:
                    title += f" «{subject}»"
    if re.match(r"^(?:(?:научно-практический|постатейный)\s+)?комментари[ий]\s+к\b",
                original.strip(' «"'), re.I):
        return Act(lines[0], "комментарий", revision=edited)
    # В выгрузках справочных систем дата и название нередко повторяются в шапке.
    uk = CRIMINAL_CODE.search(clean)
    if uk and kind in ("", "кодекс"):
        title, kind, issuer = "Уголовный кодекс Российской Федерации", "кодекс", "РФ"
    elif not kind and re.fullmatch(r"(?:ук|uk)(?:[-_ ]?(?:рф|rf))?", normalize(title)):
        title, kind, issuer = "Уголовный кодекс Российской Федерации", "кодекс", "РФ"
    return Act(title, kind, issuer, issued, number, part_id, edited)


def _paths(block, current, article):
    if block.kind == "table":
        return current
    if article and (note := NOTE.match(block.text)):
        return {"note": note[1] or ""}
    if article and (interval := re.match(r"^(\d+)\s*[-–—]\s*(\d+)\.\s+Утратили силу\b", block.text, re.I)):
        return {"note" if "note" in current else "clause": f"{interval[1]}–{interval[2]}"}
    if article and re.match(r"^наказыва(?:ется|ются)\b", block.text, re.I):
        # У санкции после списка пунктов та же часть, но нет буквы последнего пункта.
        return {"clause": current["clause"]} if "clause" in current else {}
    match = _item(block.text)
    if match is None:
        return current
    word, value, suffix = match.groups()
    if "note" in current:
        if value[0].isdigit() and suffix in (".", ")"):
            return {"note": value}
        return {**current, "subpoint": value}
    if word:
        key = {"часть": "clause", "ч.": "clause", "пункт": "point", "п.": "point"}.get(word.lower(), "subpoint")
    elif value[0].isalpha() or (block.level or 0) >= 2:
        key = "subpoint"
    elif article and suffix == "." and not block.level:
        key = "clause"
    else:
        key = "point"
    order = ("clause", "point", "subpoint")
    return {**{k: current[k] for k in order[:order.index(key)] if k in current}, key: value}


def _windows(content, spans, prefix_size, code):
    """Сначала граница части или примечания, затем абзац. Слова делим только в длинном абзаце."""
    target = (CODE_TARGET_SIZE if code else MAX_CHUNK_SIZE) - prefix_size
    maximum = (CODE_MAX_SIZE if code else MAX_CHUNK_SIZE) - prefix_size
    overlap = CODE_OVERLAP if code else OVERLAP
    ends = [b for _, b, _ in spans]
    units = [(path.get("clause"), "note" in path) for _, _, path in spans]
    complete = [end for i, end in enumerate(ends) if i + 1 == len(ends) or units[i] != units[i + 1]]
    start = 0
    while start < len(content):
        end = max((b for b in complete if start < b <= start + target), default=None)
        if end is None:
            end = next((b for b in complete if start < b <= start + maximum), None)
        if end is None:
            end = max((b for b in ends if start < b <= start + maximum), default=None)
        if end is not None:
            yield start, end
            start = end + 1  # перенос строки
            continue
        # Один абзац длиннее окна. В повтор попадает не более overlap символов.
        end = content.rfind(" ", start + maximum // 2, start + maximum)
        if end < 0:
            end = start + maximum
        yield start, end
        start = end - overlap
        if code and (word := content.find(" ", start, end)) >= 0:
            start = word + 1


def _lines(blocks, code):
    """Шапка правовой базы, отметки о редакции и подпись не входят в статьи УК."""
    started = not code
    for block in blocks:
        for raw in block.text.splitlines():
            line = raw.strip()
            if not line or _EDITORIAL.match(line):
                continue
            if code:
                if not started:
                    if block.kind != "paragraph" or not SECTION.match(line):
                        continue
                    started = True
                if line.upper() == "ОБЩАЯ ЧАСТЬ":
                    continue
                if block.kind != "comment" and re.fullmatch(r"Президент(?: Российской Федерации)?", line):
                    return
            yield Block(line, block.kind, block.level)


def chunk_document(blocks: list[Block]) -> list[dict]:
    """Диапазоны внутри фрагмента позволяют связать цитату с конкретным пунктом."""
    chunks = []
    headings = {}
    body = []
    current = {}
    commentary = False
    code = bool(CRIMINAL_CODE.fullmatch(parse_act(blocks, "").title))
    special = False

    def flush(include_heading=False):
        if not body and not (headings and include_heading):
            return
        header = "\n".join(label for _, label in headings.values())
        prefix = header + "\n" if header else ""
        if len(prefix) > (CODE_TARGET_SIZE if code else MAX_CHUNK_SIZE) // 2:
            prefix = ", ".join(f"{LABELS[k]} {v[0][:80]}" for k, v in headings.items()) + "\n"
            body.insert(0, (header, {}))
        elif not body:
            # Статья может целиком состоять из одного абзаца с номером.
            body.append((header, {}))
            prefix = ""
        spans = []
        offset = 0
        for line, path in body:
            spans.append((offset, offset + len(line), path))
            offset += len(line) + 1
        content = "\n".join(line for line, _ in body)
        for start, end in _windows(content, spans, len(prefix), code):
            text = prefix + content[start:end]
            ranges = [[max(a - start, 0) + len(prefix), min(b, end) - start + len(prefix), path]
                      for a, b, path in spans if a < end and b > start]
            meta = {k: v[0] for k, v in headings.items()}
            if special:
                meta["special_part"] = True
            if commentary:
                meta["commentary"] = True
            if "article" in headings and re.match(r"^[.:\s]*утратила силу\b",
                                                  SECTION.sub("", headings["article"][1]), re.I):
                meta["repealed"] = True
            meta["starts_at_boundary"] = start == 0 or content[start - 1] == "\n"
            meta["ends_at_boundary"] = end == len(content) or content[end] == "\n"
            meta["heading"] = header
            meta["locations"] = json.dumps(ranges, ensure_ascii=False)
            chunks.append({"text": text, "meta": meta})
        body.clear()

    for block in _lines(blocks, code):
        if code and block.kind == "paragraph" and block.text.upper() == "ОСОБЕННАЯ ЧАСТЬ":
            flush(True)
            special = True
            commentary = False
            current = {}
            headings.clear()
            continue
        if block.kind == "comment":
            flush()
            was_comment = commentary
            commentary = True
            body.append((block.text, {}))
            flush()
            commentary = was_comment
            continue
        heading = SECTION.match(block.text) if block.kind != "table" else None
        if block.kind != "table" and (comment := COMMENT.match(block.text)):
            flush()
            commentary = True
            if comment[1]:
                headings["article"] = (comment[1], block.text)
            current = {}
        if not heading and block.kind != "table" and re.match(r"Приложение(?:[.:]?$|\s+к\s+|\s*\()", block.text, re.I):
            heading = (block.text, "приложение", "без номера")
        if heading:
            key = SECTION_KEYS[heading[1].lower()]
            flush(any(level in headings for level in LEVELS[LEVELS.index(key):]))
            commentary = False
            for level in LEVELS[LEVELS.index(key):]:
                headings.pop(level, None)
            headings[key] = (heading[2], block.text)
            current = {}
        elif code and headings and "article" not in headings and not body and block.text.isupper():
            # Заголовок раздела или главы в Word может занимать несколько абзацев.
            key = next(reversed(headings))
            number, first = headings[key]
            headings[key] = number, first + " " + block.text
        else:
            current = _paths(block, current, "article" in headings)
            body.append((block.text, current))
    flush(True)
    return chunks


def locations(meta):
    return json.loads(meta.get("locations", "[]"))


def norm_label(meta, path=None):
    """Короткая ссылка для ответа. Полный путь хранится в метаданных индекса."""
    location = {**meta, **(path or {})}
    if "note" in location:
        note = location["note"]
        label = f"п. {note} примечаний" if note else "примечание"
        return f"{label} к ст. {location['article']}"
    labels = [f"{LABELS[key]} {location[key]}" for key in ("article", "clause", "point")
              if location.get(key)]
    if letter := location.get("subpoint"):
        prefix = "подп." if location.get("point") else "п."
        labels.append(f"{prefix} «{letter}»")
    return ", ".join(labels)
