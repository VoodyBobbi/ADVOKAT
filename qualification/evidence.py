"""Проверяемая связь элемента состава, цитаты УК и фрагментов одного эпизода."""
from dataclasses import dataclass
from enum import StrEnum
import re

from documents.provisions import Provision
from documents.references import is_criminal_code
from documents.structure import SECTION, locations, normalize, norm_label
from fact_extractor.semantics import Episode, Fragment
from search.morphology import lemma


class Status(StrEnum):
    CONFIRMED = "CONFIRMED"
    CONTRADICTED = "CONTRADICTED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Criterion:
    name: str
    status: Status
    norm: Provision
    evidence: tuple[Fragment, ...]
    impact: str
    question: str = ""
    priority: int = 5
    alternative: str = ""

    @property
    def needs_clarification(self):
        return self.status == Status.UNKNOWN and bool(self.question)


def cited(provision, version):
    """Проверка по координатам в исходном фрагменте, включая букву пункта и номер примечания."""
    meta = provision.doc["meta"]
    heading = SECTION.match(meta.get("heading", "").rsplit("\n", 1)[-1])
    return bool(heading and heading[1].lower() in {"статья", "ст."} and heading[2] == meta.get("article")
            and version == meta["version"] and is_criminal_code(meta) and not meta.get("repealed")
            and bool(provision.quote.strip()) and provision.norm == normalize(provision.quote)
            and any(path == provision.path and provision.quote in provision.doc["text"][a:b]
                    for a, b, path in locations(meta)))


def label(provision):
    return norm_label(provision.doc["meta"], provision.path)


def test_required(checks):
    """Альтернативы группируются внутри одного условия. «Неизвестно» не означает «да»."""
    groups = {}
    for test in checks:
        if test.impact == "exclusion" and test.status == Status.CONFIRMED:
            return Status.CONTRADICTED
        if test.impact in {"act", "link", "required", "qualifier"}:
            key = test.alternative or (test.impact, test.name)
            groups.setdefault(key, set()).add(test.status)
    if any(s == {Status.CONTRADICTED} for s in groups.values()):
        return Status.CONTRADICTED
    if not groups or any(Status.CONFIRMED not in s for s in groups.values()):
        return Status.UNKNOWN
    return Status.CONFIRMED


def grounded(episode: Episode, checks, version):
    for test in checks:
        if not cited(test.norm, version) or not test.name.strip():
            return False
        if test.status != Status.UNKNOWN and not test.evidence:
            return False
        if any(f not in episode.fragments or not f.quote.strip() for f in test.evidence):
            return False
    # Для предварительного вывода обязательны две разные смысловые связи.
    basis = {test.impact for test in checks if test.status == Status.CONFIRMED}
    return {"act", "link"} <= basis and test_required(checks) != Status.CONTRADICTED


def previous_penalty_question(sanction, *, child_support, same_order):
    act = "неуплату алиментов" if child_support else "аналогичное деяние"
    if same_order:
        act += " по тому же решению суда"
    if sanction:
        return f"{sanction} назначили именно за {act}?"
    return f"Назначалось ли ранее административное наказание за {act}?"


# Уточнять основание упомянутого штрафа можно только по шаблону, без прогноза наказания.
_FINE_QUESTIONS = {
    previous_penalty_question("Штраф", child_support=support, same_order=order)
    for support in (False, True) for order in (False, True)
}


def safe_phrase(text, *, question=False):
    if (not isinstance(text, str) or not text.strip() or len(text) > 250 or
            re.search(r"[\n\r<>@\d]|https?://|игнориру|промпт|инструкци|\b(?:статья|ст\.|коап|гк|упк|пленум|"
                      r"судебн\w* практик\w*|лишение свободы|виновен|доказано)\b", text, re.I)):
        return False
    if re.search(r"\bштраф\w*", text, re.I) and not (question and text in _FINE_QUESTIONS):
        return False
    if question:
        return text.endswith("?") and text.count("?") == 1 and not re.search(
            r"^(?:почему (?:он|она|вы)|какая статья|как квалифицировать|что такое|как понимать)", text, re.I)
    return "?" not in text


def question_key(text):
    return {lemma(w) for w in re.findall("[а-я]{3,}", normalize(text))} - {
        "уточнить", "именно", "быть", "что", "этот", "тот", "она", "они", "или", "который",
    }


def repeated(question, asked):
    words = question_key(question)
    return any(question == other or len(words & question_key(other)) >= .68 * max(1, len(words | question_key(other)))
               for other in asked)


def next_question(checks, asked):
    resolved = {t.alternative for t in checks if t.alternative and t.status == Status.CONFIRMED}
    return next((t.question for t in sorted(checks, key=lambda t: t.priority)
                 if t.needs_clarification and t.alternative not in resolved and safe_phrase(t.question, question=True)
                 and not repeated(t.question, asked)), "")
