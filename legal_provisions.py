"""Диспозиции, квалифицирующие признаки и примечания с точной привязкой к источнику."""
from dataclasses import dataclass, field
import json
import re

from legal_documents import SECTION, locations, normalize
from legal_search import is_commentary, is_criminal_code, source_filter


def conditions(quote):
    """Короткие дословные фрагменты диспозиции для выбора признака по номеру."""
    body = re.sub(r"^\d+(?:\.\d+)*\.\s+", "", quote)
    segments = re.split(r"[,;]\s+|\s+(?=(?:если|в целях|с целью|под угрозой|при отсутствии|"
                        r"против воли|без согласия|в связи с)\b)", body)
    return [s.strip(" .—–-") for s in segments if len(s.strip()) >= 5 and s != "то есть"] or [body]


@dataclass
class Provision:
    doc: dict
    path: dict
    quote: str
    norm: str


@dataclass
class Article:
    title: str
    parts: list[Provision] = field(default_factory=list)

    def find(self, *terms, note=False, clause=None):
        for part in self.parts:
            if ("note" in part.path) != note:
                continue
            if clause and part.path.get("clause") != clause:
                continue
            if all(word in part.norm for word in terms):
                return part
        return None

    @property
    def lead(self):
        first = next((p for p in self.parts if p.path == {"clause": "1"}), None)
        return first or next((p for p in self.parts if not p.path), None)


def articles(docs, query):
    """Название и все координаты берём из текущей редакции, без таблицы номеров статей."""
    matches, requested = source_filter(query)
    if requested.keys() - {"article"}:
        return []
    found = {}
    allowed = {}
    for doc in docs.values():
        meta = doc["meta"]
        if not meta.get("article") or is_commentary(meta) or meta.get("repealed"):
            continue
        if requested and meta["article"] not in requested["article"]:
            continue
        version = meta["version"]
        if version not in allowed:
            allowed[version] = is_criminal_code(meta) and matches(meta)
        if not allowed[version]:
            continue
        heading = meta["heading"].splitlines()[-1]
        title = normalize(SECTION.sub("", heading).lstrip(" .:—–-"))
        key = version, meta["heading"]
        if key not in found:
            found[key] = Article(title)
        article = found[key]
        spans = locations(meta)
        for i, (start, end, path) in enumerate(spans):
            if (i == 0 and not meta.get("starts_at_boundary", True)
                    or i == len(spans) - 1 and not meta.get("ends_at_boundary", True)):
                continue
            quote = doc["text"][start:end].strip().rstrip(" ,;—–-")
            norm = normalize(quote)
            if (not norm or re.search(r"\bутратил[аои]? силу\b", norm)
                    or re.match(r"^(?:наказыва\w+|в ред\.|\(|см\.|консультантплюс|статья введена|"
                                r"комментар\w+|примечани[ея][.:]?$)", norm)):
                continue
            # Перекрытие фрагментов может повторить пункт или начало длинного абзаца.
            if article.parts and any(norm in p.norm for p in article.parts[-8:] if p.path == path):
                continue
            article.parts.append(Provision(doc, path, quote, norm))
    return list(found.values())


class Assessment:
    """Выводы с дословными основаниями и один следующий вопрос по приоритету."""

    def __init__(self):
        self.claims = []
        self.sources = []
        self.questions = {}

    def add(self, provision, text, *, base=None, article_only=False, alternative=False, position=None):
        if not provision or any(c["text"] == text and c["quote"] == provision.quote for c in self.claims):
            return
        source = {**provision.doc, "assessment": True, "path": provision.path,
                  "article_only": article_only, "alternative": alternative}
        if base and base is not provision:
            source["base"] = base
        if position is None:
            position = len(self.sources)
        self.sources.insert(position, source)
        self.claims.insert(position, {"text": text, "quote": provision.quote})

    def ask(self, priority, question, basis=None):
        self.questions.setdefault(priority, (question, basis))

    def exclude(self, provision, reason):
        """Показываем, почему проверенная статья пока не подходит."""
        self.add(provision, reason, article_only=True)
        self.sources[-1]["excluded"] = True

    def refine(self, provision, text, base, *, keep_reason=False):
        """При наличии квалифицирующего признака заменяем исходный состав тем же эпизодом."""
        for i, source in enumerate(self.sources):
            if source["meta"] == base.doc["meta"] and source["path"] == base.path:
                if keep_reason:
                    text = self.claims[i]["text"].rstrip(".") + ". " + text
                del self.sources[i]
                del self.claims[i]
                self.add(provision, text, base=base, position=i)
                return
        self.add(provision, text, base=base)

    def result(self, asked=()):
        if not self.claims:
            return None
        first = self.sources[0]
        for key in sorted(self.questions):
            question, basis = self.questions[key]
            if question not in asked:
                first["next_question"], first["question_basis"] = question, basis
                break
        # С моделью не обмениваемся метаданными. Фиксируем программный вывод до сериализации.
        for i, (source, claim) in enumerate(zip(self.sources, self.claims, strict=True), 1):
            source["ref"] = claim["ref"] = f"S{i}"
            source["computed"] = (claim["ref"], claim["text"], claim["quote"])
        return json.dumps({"claims": self.claims}, ensure_ascii=False), self.sources
