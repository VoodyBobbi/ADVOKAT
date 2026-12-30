"""Единая выдача гипотез из поиска и расчётов. Ни одна ещё не является ответом."""
from dataclasses import dataclass, field
import json
import re

from case_analysis import assess_case, eligible_candidate, size_condition, specific_provision
from case_evidence import label
from document_index_manager import VECTOR_ARTICLE_LIMIT, has_textual_basis
from fact_extractor.circumstances import extract_circumstances, statements
from fact_extractor.dialog import case_facts
from legal_documents import normalize
from legal_provisions import Article, Provision


@dataclass
class Candidate:
    article: Article
    provision: Provision
    base: Provision | None = None
    suggestion: str = ""
    question: str = ""
    basis: Provision | None = None
    notes: list = field(default_factory=list)
    conditional: bool = False
    article_only: bool = False
    excluded: bool = False
    proposal: bool = False
    semantic_only: bool = False

    def sources(self):
        return [p for p in (self.base, self.provision) if p is not None]

    def summary(self):
        result = {"норма": label(self.provision), "текст": [p.quote for p in self.sources()]}
        if self.suggestion:
            result["гипотеза"] = self.suggestion
        return result


def episode_hints(episode):
    """Пересчитываем признаки для одного эпизода, не соединяя реплики разных участников."""
    messages = []
    for frag in episode.fragments:
        if frag.question:
            messages.append({"role": "assistant", "content": frag.question})
        if messages and messages[-1].get("turn") == frag.turn:
            messages[-1]["content"] += " " + frag.quote
        else:
            messages.append({"role": "user", "content": frag.quote, "turn": frag.turn})
    current = messages.pop()["content"]
    return case_facts(current, extract_circumstances(current), messages)


def _proposals(docs, lookup, facts, asked):
    proposed = assess_case(docs, "", facts, asked=asked, book=list(lookup.values()))
    if not proposed:
        return []
    raw, sources = proposed
    result = []
    for claim, source in zip(json.loads(raw)["claims"], sources, strict=True):
        article = lookup.get(source["meta"]["article"])
        if not article:
            continue
        provision = next((p for p in article.parts if p.path == source["path"] and p.quote == claim["quote"]), None)
        if not provision:
            continue
        if "note" in provision.path:
            parent = next((c for c in result if c.article is article), None)
            if parent:
                parent.notes.append((provision, claim["text"]))
            continue
        item = Candidate(article, provision, source.get("base"), claim["text"],
                         conditional=source["alternative"], article_only=source["article_only"],
                         excluded=bool(source.get("excluded")), proposal=True)
        result.append(item)
    first = sources[0]
    if result and first.get("next_question"):
        basis = first.get("question_basis")
        parent = next((c for c in result if basis and basis in c.article.parts), result[0])
        parent.basis = basis or parent.provision
        parent.question = first["next_question"]
    return result


def _retrieved(article, passage, facts):
    part = next((p for p in article.parts if p.norm == normalize(passage) and "note" not in p.path), None)
    if not part:
        return None
    candidate = Candidate(article, part)
    if part is article.lead:
        specific, detail = specific_provision(article, facts)
        if specific and specific is not part:
            return Candidate(article, specific, part, f"{article.title.capitalize()}. Дополнительный признак — {detail}")
        size = size_condition(article, facts)
        if size:
            candidate.suggestion = article.title.capitalize() + ". " + size["size_reason"]
            candidate.question = size["next_question"]
            candidate.basis = size.get("question_basis")
            if "size_note" in size:
                candidate.notes.append(size["size_note"])
            if "specific" in size and size["specific"][0] is not part:
                candidate.base, candidate.provision = part, size["specific"][0]
            candidate.excluded = size.get("size_excluded", False)
            candidate.article_only = size.get("article_only", False)
    return candidate


def candidates(index, book, episode, asked, hints):
    # Область поиска фиксируется кодом. Слова модели не определяют редакцию или номер статьи.
    marked = any(a.parts[0].doc["meta"].get("special_part") for a in book if a.parts)
    lookup = {a.parts[0].doc["meta"]["article"]: a for a in book if a.parts
              and (not marked or a.parts[0].doc["meta"].get("special_part"))}
    facts = episode_hints(episode)
    result = _proposals(index.all_docs, lookup, facts, asked)
    asserted = statements(normalize(episode.text))
    terms = ", ".join(filter(None, (episode.terms, episode.act, episode.target, episode.actor)))
    hits = index.search(episode.text, scope="УК РФ", terms=terms, hints=hints,
                        by_article=True, evidence=episode.text, vector_proposals=True)
    for hit in hits:
        article = lookup.get(hit["meta"]["article"])
        if not article or not eligible_candidate(hit, facts, asserted):
            continue
        passage = hit.get("excerpt", "")
        item = _retrieved(article, passage, facts)
        if not item or any(c.article is article and (c.provision is item.provision or c.base is item.provision
                                                    or c.excluded or c.article_only) for c in result):
            continue
        if not has_textual_basis(asserted, passage, article.title):
            if not asserted or item.excluded:
                continue
            rank = hit.get("vector_rank")
            item.semantic_only = True
            if not has_textual_basis(asserted, passage, article.title, terms=episode.terms,
                                     hints=hints, vector_rank=rank):
                if not rank or rank > VECTOR_ARTICLE_LIMIT:
                    continue
                item.proposal = True
        result.append(item)
    return result


def related_norms(candidate, book):
    """Проверяем пункты, примечания, определения и отсылки именно этой редакции."""
    article = candidate.article
    main = candidate.provision
    number = main.doc["meta"]["article"]
    known = list(candidate.sources())
    for provision in [candidate.basis, *(p for p, _ in candidate.notes)]:
        if provision and provision not in known:
            known.append(provision)
    # Примечание с повтором условий нужной части идёт раньше соседних определений.
    def overlap(part):
        words = set(re.findall(r"[а-я]{5,}", part.norm))
        return len(words & set(re.findall(r"[а-я]{5,}", main.norm)))

    notes = sorted((p for p in article.parts if "note" in p.path), key=overlap, reverse=True)
    for p in notes:
        if p not in known:
            known.append(p)
    for p in article.parts:
        if "subpoint" in p.path and p not in known:
            known.append(p)
    for other in book:
        if other is article:
            continue
        for p in other.parts:
            if "note" in p.path and number in re.findall(r"\b\d+(?:\.\d+)*\b", p.norm) and overlap(p) >= 2:
                known.append(p)
    return known
