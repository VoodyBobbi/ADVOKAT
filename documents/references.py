"""Точные ограничения поиска по прямым ссылкам в вопросе пользователя."""
import re

from documents.structure import ISSUE, NUMBER, PART, REVISION, iso_date, locations, normalize, part_number

# Сокращения источников не используются для расширения описания ситуации.
CODES = {
    "гк": "гражданск", "ук": "уголовн", "тк": "трудов", "ск": "семейн",
    "нк": "налогов", "жк": "жилищн", "зк": "земельн", "бк": "бюджетн",
    "вк": "водн", "лк": "лесн", "грк": "градостроительн", "взк": "воздушн",
    "гпк": r"гражданск\w*[- ]процессуальн", "упк": "уголовно-процессуальн",
    "уик": "уголовно-исполнительн", "апк": r"арбитражн\w*[- ]процессуальн",
    "коап": "кодекс\\w* (?:рф |российской федерации )?об административных правонарушениях",
    "кас": "кодекс\\w* административного судопроизводства",
}
REFERENCES = {
    "article": r"ст(?:\.|ать[яиюе]|атьей)?",
    "chapter": r"гл(?:\.|ав[аеыу])",
    "section": r"раздел(?:а|е|у)?",
    "appendix": r"приложени[еяи]",
    "clause": r"ч(?:\.|аст[ьи])",
    "point": r"п(?:\.|ункт(?:а|е|у)?\b)",
    "subpoint": r"(?:подп\.|пп\.|подпункт(?:а|е|у)?\b)",
}


def codes(text):
    text = normalize(text)
    found = set()
    for alias, stem in CODES.items():
        pattern = stem if stem.startswith("кодекс") else stem + r"\w*\s+кодекс\w*"
        if re.search(rf"\b(?:{alias}\b|{pattern})", text):
            found.add(alias)
    if not found:
        # Названия, не имеющие общеупотребительного сокращения.
        adjective = re.search(r"\b([а-я-]{4,}?)(?:ый|ий|ой|ого|ому|ым|ом|им|ем)\s+кодекс\w*", text)
        if adjective and adjective[1] not in {"друг", "загруженн", "указанн", "данн", "действующ", "нов"}:
            found.add(adjective[1])
    return found


def _reference_patterns():
    for key, name in REFERENCES.items():
        value = r"\d+(?:\.\d+)*"
        if key in ("section", "chapter", "appendix"):
            value += "|[ivxlcdm]+"
        if key == "subpoint":
            # В кодексах буква под частью статьи — пункт. Внутри номерного пункта — подпункт.
            name = rf'(?:{name}|{REFERENCES["point"]}(?=\s*[«"]?[а-яa-z]\b))'
            value += r"|[а-яa-z](?:\.\d+)*"
        yield key, re.compile(rf'\b{name}\s*[№n]?\s*[«"]?({value})\b[»"]?', re.I)


PATTERNS = dict(_reference_patterns())


def references(text):
    text = normalize(text)
    refs = {key: set(values) for key, pattern in PATTERNS.items() if (values := pattern.findall(text))}
    if "article" in refs and re.search(r"\bпримечани\w*|\bприм\.", text):
        refs["note"] = refs.pop("point", set())
        if match := re.search(r"\b(?:примечани\w*|прим\.)\s*(?:№\s*)?(\d+)\b", text):
            refs["note"].add(match[1])
    return refs


def without_references(text):
    for pattern in PATTERNS.values():
        text = pattern.sub(" ", text)
    return text


def matches_norm(meta, path, refs):
    for key, values in refs.items():
        if key == "note" and not values:
            if "note" not in path:
                return False
            continue
        value = meta.get(key) or path.get(key) or ""
        if normalize(value) not in values:
            return False
    return True


def source_filter(query):
    text = normalize(query)
    requested = codes(text)
    refs = references(text)
    part = PART.search(text)
    source_text = without_references(text)
    number = re.search(NUMBER, source_text, re.I)
    issued = ISSUE.search(source_text)
    revision = REVISION.search(text)
    kind = re.search(r"\b(приказ|указ|распоряжени|постановлени|закон)[ауеяи]?\b", text) if number else None
    # Не путать часть кодекса с частью статьи.
    book = part_number(part[1]) if part and requested and (
        not part[1].isdigit() or "article" not in refs or re.search(r"\(\s*часть\s+\d+\s*\)", text)
    ) else ""
    if book:
        refs.pop("clause", None)
    def matches(meta):
        return (
            not is_commentary(meta)
            and (not requested or (is_criminal_code(meta) if requested == {"ук"}
                                   else bool(requested & codes(meta["title"]))))
            and (not number or normalize(number[1]) == normalize(meta["number"]))
            and (not issued or iso_date(issued[1]) == meta["issued"])
            and (not revision or iso_date(revision[1]) == meta["revision"])
            and (not kind or kind[1] in meta["kind"])
            and (not book or meta["part"] == book)
        )

    return matches, refs


def is_commentary(meta):
    return meta.get("commentary") or meta.get("kind") == "комментарий"


def is_criminal_code(meta):
    return not is_commentary(meta) and "ук" in codes(meta["title"]) and meta.get("kind", "кодекс") in ("", "кодекс")


def select_ids(docs, query):
    matches, refs = source_filter(query)
    matched_versions = {}
    result = set()
    for key, doc in docs.items():
        meta = doc["meta"]
        if is_commentary(meta):
            continue
        version = meta["version"]
        if version not in matched_versions:
            matched_versions[version] = matches(meta)
        if not matched_versions[version]:
            continue
        if refs and not any(matches_norm(meta, path, refs) for _, _, path in locations(meta)):
            continue
        result.add(key)
    return result, bool(refs)
