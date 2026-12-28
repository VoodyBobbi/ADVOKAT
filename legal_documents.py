"""Паспорт нормативного акта и разбиение текста с координатами норм."""
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re

from docx_reader import Block

MAX_CHUNK_SIZE = 1500
OVERLAP = 150
MONTHS: list[str] = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
DATE = rf"(?:\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{4}}|\d{{1,2}}\s+(?:{'|'.join(MONTHS)})\s+\d{{4}})"
NUMBER = r"(?:№|(?<!\w)N[oо]?\.?)\s*([\w]+(?:[-–—/][\w]+)*)"
ISSUE = re.compile(rf"(?<!\d)({DATE})\s*(?:г(?:ода|\.)?)?\s*,?\s*{NUMBER}", re.I)
REVISION = re.compile(rf"\b(?:ред\.|в\s+редакции)\s*от\s*({DATE})", re.I)
KIND = re.compile(r"\b(федеральный\s+(?:конституционный\s+)?закон|кодекс|закон|указ|приказ|"
                  r"постановление|распоряжение|положение|регламент|решение|конституция|правила|инструкция)\b", re.I)
PARTS = ("первая", "вторая", "третья", "четвертая", "пятая", "шестая")
PART = re.compile(r"\bчасть\s+(первая|вторая|третья|четв[её]ртая|пятая|шестая|[ivx]+|\d+)\b", re.I)
SECTION = re.compile(r"^(приложение|раздел|подраздел|глава|статья|ст\.)\s*[№N]?\s*"
                     r"(\d+(?:\.\d+)*|[IVXLCDM]+|[А-ЯЁ])(?=\s|[.):–—-]|$)", re.I)
ITEM = re.compile(r"^(?:(часть|пункт|подпункт|ч\.|п\.|пп\.)\s*)?"
                  r"(\d+(?:\.\d+)*|[а-яёa-z])([.)]|\s*[-–—])?(?=\s|$)", re.I)
LEVELS = ("appendix", "section", "subsection", "chapter", "article")
SECTION_KEYS = dict(zip(("приложение", "раздел", "подраздел", "глава", "статья"), LEVELS))
SECTION_KEYS["ст."] = "article"
LABELS = {"appendix": "приложение", "section": "раздел", "subsection": "подраздел",
          "chapter": "глава", "article": "ст.", "clause": "ч.", "point": "п.", "subpoint": "подп."}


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
        return title + (f", ред. от {display_date(self.revision)}" if self.revision else ", исходная редакция")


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
    return Act(title, kind, issuer, issued, number, part_id, edited)


def _paths(block, current, article):
    if block.kind == "table":
        return current
    match = _item(block.text)
    if match is None:
        return {} if re.match(r"^Примечани[ея]\b", block.text, re.I) else current
    word, value, suffix = match.groups()
    if word:
        key = {"часть": "clause", "ч.": "clause", "пункт": "point", "п.": "point"}.get(word.lower(), "subpoint")
    elif value.isalpha() or (block.level or 0) >= 2:
        key = "subpoint"
    elif article and suffix == "." and not block.level:
        key = "clause"
    else:
        key = "point"
    order = ("clause", "point", "subpoint")
    return {**{k: current[k] for k in order[:order.index(key)] if k in current}, key: value}


def chunk_document(blocks: list[Block]) -> list[dict]:
    """Диапазоны внутри фрагмента позволяют связать цитату с конкретным пунктом."""
    chunks = []
    headings = {}
    body = []
    current = {}

    def flush(include_heading=False):
        if not body and not (headings and include_heading):
            return
        header = "\n".join(label for _, label in headings.values())
        prefix = header + "\n" if header else ""
        if len(prefix) > MAX_CHUNK_SIZE // 2:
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
        capacity = MAX_CHUNK_SIZE - len(prefix)
        start = 0
        while start < len(content):
            end = min(start + capacity, len(content))
            if end < len(content):
                boundary = content.rfind("\n", start + capacity // 2, end)
                if boundary < 0:
                    boundary = content.rfind(" ", start + capacity // 2, end)
                if boundary > start + OVERLAP:
                    end = boundary
            text = prefix + content[start:end]
            ranges = [[max(a - start, 0) + len(prefix), min(b, end) - start + len(prefix), path]
                      for a, b, path in spans if a < end and b > start]
            meta = {k: v[0] for k, v in headings.items()}
            meta["heading"] = header
            meta["locations"] = json.dumps(ranges, ensure_ascii=False)
            chunks.append({"text": text, "meta": meta})
            if end == len(content):
                break
            start = end - OVERLAP
        body.clear()

    for block in (Block(line.strip(), b.kind, b.level) for b in blocks
                  for line in b.text.splitlines() if line.strip()):
        heading = SECTION.match(block.text) if block.kind != "table" else None
        if not heading and block.kind != "table" and re.match(r"Приложение(?:[.:]?$|\s+к\s+|\s*\()", block.text, re.I):
            heading = (block.text, "приложение", "без номера")
        if heading:
            key = SECTION_KEYS[heading[1].lower()]
            flush(any(level in headings for level in LEVELS[LEVELS.index(key):]))
            for level in LEVELS[LEVELS.index(key):]:
                headings.pop(level, None)
            headings[key] = (heading[2], block.text)
            current = {}
        else:
            current = _paths(block, current, "article" in headings)
            body.append((block.text, current))
    flush(True)
    return chunks


def locations(meta):
    return json.loads(meta.get("locations", "[]"))


def norm_label(meta, path=None):
    labels = [f"{label} {meta[key]}" for key, label in LABELS.items() if meta.get(key)]
    labels.extend(f"{LABELS[key]} {v}" for key, v in (path or {}).items() if key in LABELS)
    return ", ".join(labels) or "текст документа"
