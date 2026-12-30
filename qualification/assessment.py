"""Предварительные выводы и их основания. JSON нужен только на границе с валидатором."""
from dataclasses import dataclass
import json

from documents.provisions import Provision


@dataclass
class Finding:
    provision: Provision
    text: str
    base: Provision | None = None
    article_only: bool = False
    alternative: bool = False
    excluded: bool = False


class Assessment:
    def __init__(self):
        self.claims: list[Finding] = []
        self.questions: dict[int, tuple[str, Provision | None]] = {}

    def add(self, provision, text, *, base=None, article_only=False, alternative=False, excluded=False, position=None):
        if not provision or any(c.text == text and c.provision.quote == provision.quote for c in self.claims):
            return
        claim = Finding(provision, text, base if base is not provision else None,
                        article_only=article_only, alternative=alternative, excluded=excluded)
        self.claims.insert(len(self.claims) if position is None else position, claim)

    def ask(self, priority, question, basis=None):
        self.questions.setdefault(priority, (question, basis))

    def next_question(self, asked):
        for key in sorted(self.questions):
            question, basis = self.questions[key]
            if question not in asked:
                return question, basis
        return "", None

    def exclude(self, provision, reason):
        self.add(provision, reason, article_only=True, excluded=True)

    def refine(self, provision, text, base, *, keep_reason=False):
        """При наличии квалифицирующего признака заменяем исходный состав тем же эпизодом."""
        for i, claim in enumerate(self.claims):
            if claim.provision.doc["meta"] == base.doc["meta"] and claim.provision.path == base.path:
                if keep_reason:
                    text = claim.text.rstrip(".") + ". " + text
                del self.claims[i]
                self.add(provision, text, base=base, position=i)
                return
        self.add(provision, text, base=base)

    def result(self, asked=(), *, case=False):
        """Подготовить ответ для RAG. Метаданные источников остаются на стороне приложения."""
        if not self.claims:
            return None
        claims, sources = [], []
        for i, finding in enumerate(self.claims, 1):
            p = finding.provision
            ref = f"S{i}"
            claims.append({"ref": ref, "text": finding.text, "quote": p.quote})
            source = {**p.doc, "ref": ref, "assessment": True, "path": p.path,
                      "article_only": finding.article_only, "alternative": finding.alternative,
                      "computed": (ref, finding.text, p.quote)}
            if finding.base:
                source["base"] = finding.base
            if finding.excluded:
                source["excluded"] = True
            sources.append(source)
        if case and not self.claims[0].excluded:
            sources[0]["case"] = True
        question, basis = self.next_question(asked)
        if question:
            sources[0].update(next_question=question, question_basis=basis)
        return json.dumps({"claims": claims}, ensure_ascii=False), sources
