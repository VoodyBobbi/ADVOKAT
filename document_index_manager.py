"""Синхронизация локальных документов, ChromaDB и BM25."""
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from pathlib import Path
import re
from uuid import uuid4

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from ollama import ResponseError
from rank_bm25 import BM25Plus

from config import (CHROMA_PATH, DOCS_PATH, OLLAMA_EMBED_URL, EMBEDDING_MODEL,
                    EMBED_BATCH_SIZE, HYBRID_SEARCH_VECTOR_TOP_K,
                    HYBRID_SEARCH_BM25_TOP_K, RERANK_TOP_K)
from document_reader import EXTENSIONS, read_document
from legal_documents import Act, COMMENT, CRIMINAL_CODE, SECTION, chunk_document, locations, normalize, parse_act
from legal_search import is_commentary, is_criminal_code, select_ids
from morphology import lemma as _lemma

logger = logging.getLogger(__name__)
INDEX_SCHEMA = 8
MIN_COMBINED_SCORE = 0.25
VECTOR_ARTICLE_LIMIT = 3


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _tokens(text):
    return [_lemma(t) for t in re.findall(r"[a-zа-я0-9]+", normalize(text))]


def _action_tokens(text):
    """Сохраняем порядок слов. Совпадение дополнения не тождественно совпадению действия."""
    return [word for word in _tokens(text) if len(word) > 2 and word not in {"или", "либо", "при", "для"}]


# Лексика поиска. Это варианты слов пользователя и не доказательства признаков.
_LEGAL_TERMS = {
    "взять": "завладение", "забрать": "завладение", "уехать": "завладение",
    "машина": "автомобиль", "авто": "автомобиль", "грузовик": "автомобиль",
    "угрожать": "угроза", "пригрозить": "угроза", "убить": "убийство",
    "войти": "проникновение", "проникнуть": "проникновение", "ворваться": "проникновение",
    "квартира": "жилище", "дом": "жилище", "потребовать": "требование",
    "выложить": "распространение", "опубликовать": "распространение",
    "сломать": "повреждение", "разбить": "повреждение", "испортить": "повреждение",
    "похитить": "похищение", "украсть": "хищение", "присвоить": "присвоение",
    "подделать": "подделка", "изготовить": "изготовление", "скрыть": "сокрытие",
    "передать": "передача", "получить": "получение", "продать": "сбыт",
    "продажа": "сбыт", "наркотик": "наркотическое средство", "изнасиловать": "изнасилование",
    "срубить": "рубка", "вырубить": "рубка", "лес": "лесной", "незаконно": "незаконный",
    "загрязнить": "загрязнение", "уничтожить": "уничтожение",
    "принудить": "принуждение", "разгласить": "разглашение", "разместить": "распространение",
    "уклоняться": "уклонение", "уклониться": "уклонение", "уплатить": "уплата",
    "превысить": "превышение", "применить": "применение", "нарушить": "нарушение",
    "взломать": "доступ", "платить": "уплата", "задержать": "задержание",
    "удерживать": "лишение", "подслушивать": "переговоры", "опорочить": "клевета",
    "дочка": "ребенок", "дочь": "ребенок", "сын": "ребенок", "мама": "родитель", "папа": "родитель",
    "мать": "родитель", "отец": "родитель", "подделывать": "подделка", "приобрести": "приобретение",
    "алименты": "средства на содержание", "зарплата": "заработная плата", "директор": "руководитель",
    "почта": "почтовый", "медик": "медицинский", "жилье": "жилище",
}
_GENERAL = set("гражданин человек другой знакомый лицо свой весь мой этот его тот который быть или либо "
               "для при если действие совершение совершить деяние преступление российский федерация статья "
               "также часть закон причинить причинение значительный размер ущерб последствие иметь это такой "
               "какой что указанный тот незаконный иной использование против после без это сообщить "
               "как когда потом мочь только ему себе под над еще очень дело год день месяц несколько "
               "число некоторый данный кодекс уголовный ответственность наказание случай через она они "
               "тот этот полный незаконно цель который также так год раз два уже один".split())


def _search_words(words):
    """Поисковые синонимы не попадают в рассказ, извлечённые факты или текст выдачи."""
    return {term for word in words if word in _LEGAL_TERMS for term in _action_tokens(_LEGAL_TERMS[word])}


def has_textual_basis(story, passage, title, *, terms="", hints="", vector_rank=None):
    """Отсекаем совпадения только по должности, предмету или части устойчивого оборота.

    У одного слова пользователя может быть многословное раскрытие. Такое раскрытие
    учитываем один раз и только целиком. Это проверка кандидата перед сопоставлением.
    """
    words = _action_tokens(passage)
    tokens = set(words) - _GENERAL
    # Расширения передаёт только поиск. Проверка доказательств вызывает функцию
    # без них и без ранга, с одной исходной репликой человека.
    source = set(_action_tokens(" ".join((story, terms, hints)))) - _GENERAL
    # Не используем явно отрицаемое сказуемое как совпадение с положительным действием.
    # «Не платит» при этом сохраняет связь с «неуплатой».
    for raw in re.findall(r"\bне\s+([а-я]+)", normalize(story)):
        verb = _lemma(raw)
        if verb.endswith(("ть", "ться")):
            source.discard(verb)
            source.add("не" + _LEGAL_TERMS.get(verb, verb))
    anchors = set()
    # В длинной диспозиции два общих слова могут относиться к периферийному условию.
    # Требуем связь с заголовком, действием либо устойчивой фразой из самой нормы.
    core = (set(_action_tokens(title)) | set(words[:4])) - _GENERAL
    phrase = False
    action = False
    for word in source:
        expansion = _action_tokens(_LEGAL_TERMS.get(word, ""))
        if word in tokens:
            anchors.add(word)
        elif expansion and any(words[i:i + len(expansion)] == expansion for i in range(len(words))):
            anchors.add(expansion[0])
            phrase |= len(expansion) > 1
            action |= word.endswith(("ть", "ться"))
    # Название роли и её производное, например «суд» и «судебный», — одно основание.
    independent = {w[:3] if len(w) >= 3 else w for w in anchors}
    if vector_rank and vector_rank <= VECTOR_ARTICLE_LIMIT:
        return bool(anchors)
    return len(independent) >= 2 and (phrase or action or len(anchors & core) >= 2
                                      or bool(words and words[0] in anchors))


def _article_passages(doc, first_chunk):
    """Цитировать только целые абзацы, исключая пометки о редакциях и обрывки списков."""
    spans = locations(doc["meta"])
    for i, (start, end, path) in enumerate(spans):
        if i == 0 and not doc["meta"].get("starts_at_boundary", first_chunk):
            continue
        if i == len(spans) - 1 and not doc["meta"].get("ends_at_boundary", True):
            continue
        text = doc["text"][start:end].strip()
        if re.match(r"^(?:\(|в ред\.|в редакции|(?:\d+\.\s*)?утратил\w* силу|статья введена|примечани[ея])", text, re.I):
            continue
        if ("note" in path or path.get("subpoint") or text.endswith((":", ";")) or
                re.match(r"^(?:наказыва\w*|\d+(?:\.\d+)*\.\s*(?:те же|то же|деяни\w+, предусмотренн))", text, re.I)):
            continue
        if len(spans) > 1 and i == len(spans) - 1 and not text.endswith((".", "!", "?", "-", "–", "—")):
            continue
        yield text.rstrip(" ,—–-")


@dataclass
class DocumentInfo:
    name: str
    sha256: str
    content_hash: str
    act: Act
    count: int
    annotated: bool = False

    @property
    def version(self):
        return _digest(_json([INDEX_SCHEMA, EMBEDDING_MODEL, self.name, self.sha256]).encode())

    def ids(self):
        return [f"{self.version}:{n}" for n in range(self.count)]


def _select_versions(infos, active):
    groups = defaultdict(list)
    # При добавлении копии с другим именем оставляем уже проиндексированный экземпляр.
    for info in sorted(infos, key=lambda item: (not item.annotated, item.version not in active,
                                                not item.name.lower().endswith(".docx"))):
        groups[info.act.identity(info.name)].append(info)

    seen = set()
    for group in groups.values():
        versions = defaultdict(dict)
        for info in group:
            versions[info.act.revision].setdefault(info.content_hash, info)
        latest = versions[max(versions)]
        if len(latest) > 1:
            logger.warning("Конфликт текстов одной редакции. Акт исключён: %s",
                           ", ".join(item.name for item in group))
            continue
        selected = next(iter(latest.values()))
        if selected.content_hash not in seen:
            seen.add(selected.content_hash)
            yield selected


def _content_key(blocks):
    """Пробелы, поля ссылок и оформление подписей различаются между DOC/DOCX/PDF."""
    lines = []
    commentary = False
    for block in blocks:
        if block.kind == "comment":
            continue
        for line in block.text.splitlines():
            line = line.strip()
            if SECTION.match(line):
                commentary = False
            elif COMMENT.match(line):
                commentary = True
            if not commentary and not re.fullmatch(r"https?://\S+", line):
                lines.append(line.replace(" | ", " "))
    text = " ".join(lines) or " ".join(b.text for b in blocks)
    return _digest(normalize(text).encode())


class DocumentIndexManager:
    def __init__(self, collection_name="legal_docs", *, docs_path=None, chroma_path=None,
                 embedding_fn=None, require_uk=False):
        self.require_uk = require_uk
        self.docs_path = Path(docs_path or DOCS_PATH)
        path = Path(chroma_path or CHROMA_PATH)
        # Chroma фиксирует размерность при первой записи. Смена ID внутри старой
        # коллекции не позволяет перейти на векторы другой размерности.
        collection_name = f"{collection_name}_{_digest(EMBEDDING_MODEL.encode())[:12]}"
        self.manifest = path / f"{collection_name}.index.json"
        self.client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        self.embedding_fn = embedding_fn or OllamaEmbeddingFunction(
            model_name=EMBEDDING_MODEL, url=OLLAMA_EMBED_URL
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name, embedding_function=self.embedding_fn
        )
        self.all_docs = {}
        self.article_starts = {}
        self.bm25_index = None
        self.corpus_version = ""
        self._snapshot = None
        self.has_uk = False
        self._comment_targets = {}
        self._dispositions = {}
        self._positions = {}

    def close(self):
        self.client.close()

    def _previous_state(self):
        try:
            state = json.loads(self.manifest.read_text(encoding="utf-8"))
            if state["schema"] == INDEX_SCHEMA and state["embedding"] == EMBEDDING_MODEL:
                files = {entry["name"]: DocumentInfo(**{**entry, "act": Act(**entry["act"])})
                         for entry in state["files"]}
                return state, files
        except FileNotFoundError:
            pass
        except (ValueError, KeyError, TypeError):
            logger.warning("Повреждён реестр индекса. Повторно проверяю все документы.")
        return {}, {}

    def _files(self):
        if not self.docs_path.is_dir():
            raise RuntimeError(f"Создайте папку {self.docs_path} и положите туда УК РФ (.doc, .docx или .pdf).")
        for file in sorted(self.docs_path.iterdir(), key=lambda p: p.name.casefold()):
            if (file.suffix.lower() in EXTENSIONS and not file.name.startswith(("~$", ".~lock."))
                    and file.is_file() and not file.is_symlink()):
                yield file

    def _file_state(self):
        snapshot = []
        for file in self._files():
            stat = file.stat()
            snapshot.append((file.name, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        return tuple(snapshot)

    def refresh(self):
        if self._file_state() == self._snapshot:
            return False
        before = self.corpus_version
        self.add_documents()
        return before != self.corpus_version

    def _scan(self, previous):
        infos = []
        pending = {}
        for file in self._files():
            data = file.read_bytes()
            digest = _digest(data)
            old = previous.get(file.name)
            if old and old.sha256 == digest:
                infos.append(old)
                continue
            try:
                blocks = read_document(data, file.name)
                act = parse_act(blocks, file.name)
                chunks = chunk_document(blocks)
            except Exception as exc:
                logger.warning("Файл %s повреждён или пуст, исключён из поиска: %s", file.name, exc)
                continue
            if not chunks:
                logger.warning("В файле %s не найдено текста для поиска", file.name)
                continue
            info = DocumentInfo(file.name, digest, _content_key(blocks), act, len(chunks),
                                any(d["meta"].get("commentary") for d in chunks))
            pending[info.version] = chunks
            infos.append(info)
        return infos, pending

    def _index_file(self, info, chunks):
        if chunks is None:  # Возврат к ранее неактивной редакции.
            data = (self.docs_path / info.name).read_bytes()
            if _digest(data) != info.sha256:
                raise RuntimeError(f"Файл {info.name} изменился при запуске. Перезапустите бота.")
            chunks = chunk_document(read_document(data, info.name))
        if not chunks or len(chunks) != info.count:
            raise RuntimeError(f"Неполный текст {info.name}")
        ids = info.ids()
        common = {**asdict(info.act), "source": info.name, "version": info.version,
                  "label": info.act.label()}
        for i in range(0, len(chunks), EMBED_BATCH_SIZE):
            batch = chunks[i:i + EMBED_BATCH_SIZE]
            docs = [chunk["text"] for chunk in batch]
            metas = [{**common, **chunk["meta"], "ordinal": i + n,
                      "tokens": _json(_tokens(common["label"] + " " + chunk["text"]))}
                     for n, chunk in enumerate(batch)]
            self.collection.upsert(ids=ids[i:i + len(batch)], documents=docs, metadatas=metas)
        logger.info("Добавлен %s, фрагментов %d", info.name, len(ids))

    def _read_index(self, ids, cached):
        records = {}
        for i in range(0, len(ids), 1000):
            batch = self.collection.get(ids=ids[i:i+1000], include=["documents", "metadatas"])
            if batch["documents"] is None or batch["metadatas"] is None:
                raise RuntimeError("ChromaDB не вернула текст или реквизиты.")
            for key, text, meta in zip(batch["ids"], batch["documents"], batch["metadatas"], strict=True):
                records[key] = {"text": text, "meta": meta}
        if records.keys() != set(ids):
            raise RuntimeError("В ChromaDB сохранены не все фрагменты.")
        docs = {key: records[key] for key in ids}
        if not docs:
            return {}, None
        # Кэш BM25 содержит только числа, строки и словари. Порядок ID фиксирован.
        if (isinstance(cached, dict) and cached.get("corpus_size") == len(ids)
                and len(cached.get("doc_freqs", ())) == len(ids)
                and len(cached.get("doc_len", ())) == len(ids)
                and {"avgdl", "idf", "k1", "b", "delta"} <= cached.keys()):
            index = BM25Plus.__new__(BM25Plus)
            index.__dict__.update(cached)
        else:
            # Частоты пересчитываются без повторной лемматизации неизменённых актов.
            index = BM25Plus([json.loads(doc["meta"]["tokens"]) for doc in docs.values()], delta=0)
        for doc in docs.values():
            del doc["meta"]["tokens"]
        return docs, index

    def add_documents(self):
        self._snapshot = None
        snapshot = self._file_state()
        previous, files = self._previous_state()
        infos, pending = self._scan(files)
        if self._file_state() != snapshot:
            raise RuntimeError("Документы изменились во время чтения. Повторите запрос после записи файлов.")
        codes = [item for item in infos if CRIMINAL_CODE.fullmatch(item.act.title)
                 and is_criminal_code(asdict(item.act))]
        # В рабочем режиме в Chroma и BM25 попадает ровно одна редакция УК.
        selected = sorted(_select_versions(codes or infos, set(previous.get("active", []))),
                          key=lambda item: item.version)
        if self.require_uk and (not codes or len(selected) != 1):
            raise RuntimeError("Нужен один однозначно определяемый УК РФ в docs. Проверьте текст и редакцию.")
        existing = set(self.collection.get(include=[])["ids"])
        ids = []
        # Новые ID не пересекаются со старыми. После прерывания старый реестр
        # остаётся пригодным, а недописанные версии дополняются через upsert.
        for info in selected:
            keys = info.ids()
            if not existing.issuperset(keys):
                self._index_file(info, pending.get(info.version))
            ids.extend(keys)
        active = [item.version for item in selected]
        unchanged = previous.get("active") == active and bool(previous.get("version"))
        docs, bm25 = self._read_index(ids, previous.get("bm25", {}) if unchanged else {})
        # При переходе A → B → A ответы от первого запуска A не возвращаются.
        version = previous["version"] if unchanged else _digest(_json([active, uuid4().hex]).encode())
        registry = [asdict(item) for item in infos]
        if not unchanged or previous.get("files") != registry or not previous.get("bm25"):
            state = {"schema": INDEX_SCHEMA, "embedding": EMBEDDING_MODEL, "version": version,
                     "files": registry, "active": active, "bm25": vars(bm25) if bm25 else None}
            tmp = self.manifest.with_suffix(".tmp")
            tmp.write_text(_json(state), encoding="utf-8")
            tmp.replace(self.manifest)
        obsolete = sorted(existing.difference(ids))
        for i in range(0, len(obsolete), 1000):
            self.collection.delete(ids=obsolete[i:i+1000])
        if self.collection.count() != len(ids):
            raise RuntimeError("Состав ChromaDB не совпадает с выбранными редакциями.")
        self.all_docs, self.bm25_index, self.corpus_version = docs, bm25, version
        self._positions = {key: i for i, key in enumerate(docs)}
        self.article_starts = {}
        self._comment_targets = {}
        self._dispositions = defaultdict(list)
        uk = {item.version for item in selected if is_criminal_code(asdict(item.act))}
        self.has_uk = bool(uk)
        uk_articles = {}
        for key, doc in docs.items():
            meta = doc["meta"]
            if meta.get("article") and not is_commentary(meta) and not meta.get("repealed"):
                start = self.article_starts.setdefault((meta["version"], meta["heading"]), key)
                if meta["version"] in uk:
                    uk_articles.setdefault(meta["article"], key)
                    for passage in _article_passages(doc, start == key):
                        self._dispositions[start].append((key, passage))
        for key, doc in docs.items():
            meta = doc["meta"]
            if is_commentary(meta) and meta.get("article") in uk_articles and (
                    meta["version"] in uk or re.search(r"\b(?:ук\b|уголовн\w* кодекс)", meta["title"], re.I)):
                self._comment_targets[key] = uk_articles[meta["article"]]
        if not docs:
            raise RuntimeError(f"Нет пригодных документов. Положите УК РФ (.doc, .docx или .pdf) в {self.docs_path}.")
        if all(is_commentary(d["meta"]) for d in docs.values()):
            raise RuntimeError("Найдены только комментарии. Положите в docs сам текст УК РФ.")
        if self.require_uk and not uk_articles:
            raise RuntimeError("В документе УК РФ не найдены статьи. Проверьте текст и формат файла.")
        for info in selected:
            if info.version in uk and not info.act.revision:
                logger.warning("В файле %s не указана дата редакции УК РФ. Актуальность не подтверждена.", info.name)
        self._snapshot = snapshot
        logger.info("Выбрано актов: %d, фрагментов: %d", len(selected), len(docs))

    def _query_vectors(self, text, limit, **restriction):
        # Ollama может выгрузить эмбеддер при переключении между моделями.
        for attempt in range(2):
            try:
                return self.collection.query(query_texts=[text], n_results=limit, **restriction)
            except ResponseError as exc:
                if exc.status_code < 500:
                    raise
                if attempt == 0:
                    logger.warning("Ollama не построила вектор запроса (HTTP %s), повторяю поиск", exc.status_code)
        logger.warning("Векторный поиск недоступен, использую BM25 и текст документа")
        return {"ids": [[]], "distances": [[]]}

    def search(self, query, *, scope=None, terms="", by_article=False, evidence=None,
               hints="", vector_proposals=False):
        """Ограничения источника и нормы извлекаются только из слов пользователя."""
        allowed, exact = select_ids(self.all_docs, scope if scope is not None else query)
        if by_article and not exact:
            special = any(self.all_docs[key]["meta"].get("special_part") for key in allowed)
            allowed = {key for key in allowed if self.all_docs[key]["meta"].get("article")
                       and (not special or self.all_docs[key]["meta"].get("special_part"))
                       and not self.all_docs[key]["meta"].get("repealed")}
        if not allowed:
            return []
        limit = min(HYBRID_SEARCH_VECTOR_TOP_K, len(allowed))
        restriction = {"ids": list(allowed)} if len(allowed) < len(self.all_docs) else {}
        query = (query + " " + hints).strip()
        vector_query = " ".join(filter(None, (terms, query)))
        vectors = self._query_vectors(vector_query, limit, **restriction)
        if vectors["distances"] is None:
            raise RuntimeError("Векторный поиск не вернул оценки близости.")
        # У близких векторов часто почти одинаковые расстояния. Даже лучший из них
        # не должен вытеснить все совпадения по тексту и названиям статей.
        scores = {key: 0.3 / (1.0 + distance)
                  for key, distance in zip(vectors["ids"][0], vectors["distances"][0]) if key in allowed}
        # Термины из короткого запроса оцениваем отдельно от длинного рассказа.
        for text, weight in [(query, 0.35 if terms else 0.7), (terms, 0.65)]:
            if not text:
                continue
            tokens = {word for word in _tokens(text) if len(word) > 2 or word.isdigit()}
            lexical = self.bm25_index.get_scores(sorted(tokens))
            if by_article and not exact and not self.require_uk:
                # Комментарий помогает найти соответствующую статью, но не попадает в цитаты.
                for comment, target in self._comment_targets.items():
                    if target in allowed:
                        lexical[self._positions[target]] = max(lexical[self._positions[target]],
                                                               0.5 * lexical[self._positions[comment]])
            candidates = [(key, value) for key, value in zip(self.all_docs, lexical)
                          if value > 0 and key in allowed]
            candidates.sort(key=lambda pair: pair[1], reverse=True)
            for key, value in candidates[:HYBRID_SEARCH_BM25_TOP_K]:
                scores[key] = scores.get(key, 0) + weight * float(value / candidates[0][1])

        excerpts = {}
        vector_ranks = {}
        reserve = set()
        if by_article and not exact:
            if self.has_uk and evidence is not None:
                # Ранг Chroma до BM25. Несколько фрагментов одной статьи занимают одно место.
                for key in vectors["ids"][0]:
                    if key in allowed:
                        meta = self.all_docs[key]["meta"]
                        vector_ranks.setdefault(meta["heading"], len(vector_ranks) + 1)
            reserve = {heading for heading, rank in vector_ranks.items()
                       if vector_proposals and rank <= VECTOR_ARTICLE_LIMIT}
            scores, excerpts = self._article_scores(scores, allowed, terms, evidence or query,
                                                     check_evidence=evidence is not None,
                                                     hints=hints, reserve=reserve)
        if exact:
            for key in allowed:
                scores[key] = scores.get(key, 0) + 1
        ranked = sorted(scores, key=lambda k: (-scores[k], self.all_docs[k]["meta"]["ordinal"], k))
        if reserve and len(ranked) > RERANK_TOP_K:
            # Оставляем место лучшим векторным гипотезам даже при сильной лексической выдаче.
            reserved = [k for k in ranked if self.all_docs[k]["meta"]["heading"] in reserve]
            selected = set(list(dict.fromkeys(reserved + ranked))[:RERANK_TOP_K])
            ranked = [k for k in ranked if k in selected]
        results = []
        for key in ranked[:RERANK_TOP_K]:
            if scores[key] < MIN_COMBINED_SCORE:
                continue
            doc = self.all_docs[key]
            result = {"id": key, **doc, "source": doc["meta"]["source"], "score": scores[key]}
            if key in excerpts:
                result["excerpt"] = excerpts[key]
            if rank := vector_ranks.get(doc["meta"].get("heading")):
                result["vector_rank"] = rank
            results.append(result)
        return results

    def _article_scores(self, scores, allowed, terms, query, *, check_evidence, hints, reserve):
        # Одна статья может занимать несколько мест в выдаче. Сохраняем лучшее совпадение.
        grouped = {}
        best = {}
        for key, score in scores.items():
            meta = self.all_docs[key]["meta"]
            start = self.article_starts.get((meta["version"], meta["heading"]), key)
            if start in allowed and score > grouped.get(start, 0):
                grouped[start] = score
                best[start] = key

        # Первые поисковые термины описывают основное действие, следующие — детали.
        sequences = [_action_tokens(s) for s in re.split(r"[,;:\n(]", terms) if s.strip()]
        if self.has_uk and check_evidence:
            return self._case_candidates(grouped, allowed, query, sequences, hints, reserve)
        phrases = [set(words) for words in sequences if words]
        action = sequences[0] if sequences else []
        original = set(_tokens(query))
        vocabulary = original | _search_words(original)
        excerpts = {}
        for (_, heading), key in self.article_starts.items():
            if key not in allowed:
                continue
            title = SECTION.sub("", heading.rsplit("\n", 1)[-1])
            ordered = _action_tokens(title)
            words = set(ordered)
            if not words:
                continue
            rank = next((i for i, phrase in enumerate([original, *phrases]) if words <= phrase), None)
            # «Угроза убийством» ближе к «Угрозе убийством или ...», чем к «Убийству».
            depth = min(3, len(action))
            prefix = depth >= 2 and ordered[:depth] == action[:depth]
            if prefix:
                grouped[key] = grouped.get(key, 0) + 1.6
            if len(words & vocabulary) >= 2 and vocabulary.intersection(ordered[:2]):
                grouped[key] = grouped.get(key, 0) + min(1.8, 0.7 * len(words & vocabulary))
            if rank is not None:
                bonus = 0.15 if rank and len(words) == 1 and action[:1] != ordered else 1.0
                grouped[key] = grouped.get(key, 0) + bonus / max(1, rank)
            if key not in grouped:
                continue
            intro = next(_article_passages(self.all_docs[key], True), "")
            lead = set(_tokens(intro))
            matched_lead = any(len(p) >= 3 and p <= lead for p in phrases)
            if matched_lead:
                grouped[key] += 0.3
            if intro and (rank is not None or matched_lead or prefix):
                excerpts[key] = intro
                continue
            # Если совпали детали из более поздней части, показываем сам найденный абзац.
            target = best.get(key, key)
            passages = _article_passages(self.all_docs[target], target == key)
            keywords = original.union(*phrases)
            excerpt = max(passages, key=lambda p: len(keywords.intersection(_tokens(p))), default=intro)
            if excerpt:
                if target != key and excerpt != intro:
                    grouped[target] = grouped.pop(key)
                    key = target
                excerpts[key] = excerpt
        return grouped, excerpts

    def _case_candidates(self, grouped, allowed, evidence, sequences, hints, reserve):
        """По одной самостоятельной диспозиции на статью. Расширение даёт кандидатов, не факты."""
        original = set(_action_tokens(evidence))
        vocabulary = (original | _search_words(original)) - _GENERAL
        actions = _search_words(t for t in original if t.endswith(("ть", "ться"))) - _GENERAL
        phrases = [set(seq) - _GENERAL for seq in sequences if seq]
        translated = set(_action_tokens(hints)).union(*phrases) - _GENERAL
        translated.update(_search_words(translated))
        # Устойчивое сочетание, полученное из одного разговорного слова, значимее
        # отдельных совпадений по профессии или времени.
        phrases.extend(set(_action_tokens(_LEGAL_TERMS[t])) for t in original
                       if t in _LEGAL_TERMS and " " in _LEGAL_TERMS[t])
        phrases = [p for p in phrases if p]
        candidates = []
        matched_objects = set()
        for (_, heading), start in self.article_starts.items():
            if start not in allowed:
                continue
            title = set(_action_tokens(SECTION.sub("", heading.rsplit("\n", 1)[-1]))) - _GENERAL
            title_hits = vocabulary & title
            named = bool(title) and (title <= vocabulary or title in phrases)
            vector = heading in reserve
            best = None
            for target, passage in self._dispositions[start]:
                tokens = [w for w in _action_tokens(passage) if w not in _GENERAL]
                words = set(tokens)
                hits = vocabulary & words
                direct = len(hits) >= 2 or hits.intersection(tokens[:5]) or hits & title
                # Для свободного перефразирования важна фраза целиком. Одного слова
                # расширителя достаточно только для точного названия статьи.
                phrase = max((len(p) for p in phrases if p <= words), default=0)
                translated_hits = translated & words
                if not (direct or named or phrase >= 2 or len(title_hits) >= 2
                        or len(translated_hits) >= 2 or vector):
                    continue
                weight = sum(min(1.0, self.bm25_index.idf.get(w, 0) / 5) for w in hits)
                weight += min(0.9, 0.3 * len(translated_hits - hits))
                weight += 0.65 * bool(hits.intersection(tokens[:2])) + 1.0 * bool(hits & actions)
                weight += min(1.8, 0.7 * len(title_hits)) + 1.3 * named
                if phrase >= 2:
                    weight += min(1.5, 0.4 * phrase)
                if best is None or weight > best[0]:
                    best = (weight, target, passage, hits)
            if best is not None:
                weight, target, passage, hits = best
                if hits & actions:
                    matched_objects.update(hits - actions)
                score = weight + grouped.get(start, 0)
                if vector:
                    score = max(score, MIN_COMBINED_SCORE)
                candidates.append((target, passage, score, hits, named))

        scores, excerpts = {}, {}
        for target, passage, score, hits, named in candidates:
            # Например, при явной подделке удостоверения не заменяем действие
            # на выдачу только из-за общего дополнения. Другие действия сохраняем.
            if not named and len(hits) == 1 and hits <= matched_objects:
                continue
            scores[target] = score
            excerpts[target] = passage
        return scores, excerpts
