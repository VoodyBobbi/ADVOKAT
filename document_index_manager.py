"""Однократная синхронизация DOCX, ChromaDB и BM25 при запуске."""
from collections import defaultdict, namedtuple
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import inspect
import json
import logging
from pathlib import Path
import re
from uuid import uuid4

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from rank_bm25 import BM25Plus

from config import (CHROMA_PATH, DOCS_PATH, OLLAMA_EMBED_URL, EMBEDDING_MODEL,
                    EMBED_BATCH_SIZE, HYBRID_SEARCH_VECTOR_TOP_K,
                    HYBRID_SEARCH_BM25_TOP_K, RERANK_TOP_K)
from docx_reader import read_docx
from legal_documents import Act, chunk_document, normalize, parse_act
from legal_search import select_ids

logger = logging.getLogger(__name__)
INDEX_SCHEMA = 4
MIN_COMBINED_SCORE = 0.25


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@lru_cache(maxsize=1)
def _morph():
    try:
        # Совместимость pymorphy2 с Python 3.11+.
        if not hasattr(inspect, "getargspec"):
            argspec = namedtuple("ArgSpec", "args varargs keywords defaults")
            inspect.getargspec = lambda func: argspec(*inspect.getfullargspec(func)[:4])
        import pymorphy2
        import pymorphy2_dicts_ru
        return pymorphy2.MorphAnalyzer(path=pymorphy2_dicts_ru.get_path(), lang="ru")
    except Exception as exc:
        logger.warning("BM25 работает без лемматизации: %s", exc)
        return None


@lru_cache(maxsize=60000)
def _lemma(token):
    if re.search("[а-я]", token) and (analyzer := _morph()) is not None:
        return analyzer.parse(token)[0].normal_form.replace("ё", "е")
    return token


def _tokens(text):
    return [_lemma(t) for t in re.findall(r"[a-zа-я0-9]+", normalize(text))]


@dataclass
class DocumentInfo:
    name: str
    sha256: str
    content_hash: str
    act: Act
    count: int

    @property
    def version(self):
        return _digest(_json([INDEX_SCHEMA, EMBEDDING_MODEL, self.name, self.sha256]).encode())

    def ids(self):
        return [f"{self.version}:{n}" for n in range(self.count)]


def _select_versions(infos, active):
    groups = defaultdict(list)
    # При добавлении копии с другим именем оставляем уже проиндексированный экземпляр.
    for info in sorted(infos, key=lambda item: item.version not in active):
        groups[info.act.identity(info.name)].append(info)

    seen = set()
    for group in groups.values():
        versions = defaultdict(dict)
        for info in group:
            versions[info.act.revision].setdefault(info.content_hash, info)
        if any(len(values) > 1 for values in versions.values()):
            logger.warning("Конфликт текстов одной редакции. Акт исключён: %s",
                           ", ".join(item.name for item in group))
            continue
        selected = next(iter(versions[max(versions)].values()))
        if selected.content_hash not in seen:
            seen.add(selected.content_hash)
            yield selected


class DocumentIndexManager:
    def __init__(self, collection_name="legal_docs", *, docs_path=None, chroma_path=None,
                 embedding_fn=None):
        self.docs_path = Path(docs_path or DOCS_PATH)
        path = Path(chroma_path or CHROMA_PATH)
        self.manifest = path / f"{collection_name}.index.json"
        self.client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        self.embedding_fn = embedding_fn or OllamaEmbeddingFunction(
            model_name=EMBEDDING_MODEL, url=OLLAMA_EMBED_URL
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name, embedding_function=self.embedding_fn
        )
        self.all_docs = {}
        self.bm25_index = None
        self.corpus_version = ""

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
            logger.warning("Повреждён реестр индекса. Повторно проверяю все DOCX.")
        return {}, {}

    def _scan(self, previous):
        infos = []
        pending = {}
        for file in sorted(self.docs_path.iterdir(), key=lambda p: p.name.casefold()):
            if file.suffix.lower() != ".docx" or file.name.startswith("~$") or not file.is_file():
                continue
            data = file.read_bytes()
            digest = _digest(data)
            old = previous.get(file.name)
            if old and old.sha256 == digest:
                infos.append(old)
                continue
            try:
                blocks = read_docx(data)
            except Exception as exc:
                logger.warning("Файл %s повреждён или пуст, исключён из поиска: %s", file.name, exc)
                continue
            act = parse_act(blocks, file.name)
            chunks = chunk_document(blocks)
            if not chunks:
                logger.warning("В файле %s не найдено текста для поиска", file.name)
                continue
            # Изменённые служебные свойства архива Word не создают конфликт текстов.
            content = _json([(b.kind, b.level, " ".join(b.text.split())) for b in blocks])
            info = DocumentInfo(file.name, digest, _digest(content.encode()), act, len(chunks))
            pending[info.version] = chunks
            infos.append(info)
        return infos, pending

    def _index_file(self, info, chunks):
        if chunks is None:  # Возврат к ранее неактивной редакции.
            data = (self.docs_path / info.name).read_bytes()
            if _digest(data) != info.sha256:
                raise RuntimeError(f"Файл {info.name} изменился при запуске. Перезапустите бота.")
            chunks = chunk_document(read_docx(data))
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
        if not self.docs_path.is_dir():
            raise RuntimeError(f"Создайте папку {self.docs_path}, положите в неё файлы .docx и перезапустите бота.")
        previous, files = self._previous_state()
        infos, pending = self._scan(files)
        selected = sorted(_select_versions(infos, set(previous.get("active", []))), key=lambda item: item.version)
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
        if not docs:
            raise RuntimeError(f"Нет пригодных документов. Положите нормативные акты .docx в {self.docs_path} "
                               "и перезапустите бота.")
        logger.info("Выбрано актов: %d, фрагментов: %d", len(selected), len(docs))

    def search(self, query, *, scope=None):
        """Ограничения источника и нормы извлекаются только из слов пользователя."""
        allowed, exact = select_ids(self.all_docs, scope if scope is not None else query)
        if not allowed:
            return []
        limit = min(HYBRID_SEARCH_VECTOR_TOP_K, len(allowed))
        restriction = {"ids": list(allowed)} if len(allowed) < len(self.all_docs) else {}
        vectors = self.collection.query(query_texts=[query], n_results=limit, **restriction)
        if vectors["distances"] is None:
            raise RuntimeError("Векторный поиск не вернул оценки близости.")
        scores = {key: 0.6 / (1.0 + distance)
                  for key, distance in zip(vectors["ids"][0], vectors["distances"][0]) if key in allowed}
        lexical = self.bm25_index.get_scores(_tokens(query))
        candidates = sorted(((value, key) for key, value in zip(self.all_docs, lexical)
                             if value > 0 and key in allowed), reverse=True)[:HYBRID_SEARCH_BM25_TOP_K]
        for value, key in candidates:
            scores[key] = scores.get(key, 0) + 0.4 * float(value / candidates[0][0])
        if exact:
            for key in allowed:
                scores[key] = scores.get(key, 0) + 1
        ranked = sorted(scores, key=lambda k: (-scores[k], self.all_docs[k]["meta"]["ordinal"], k))
        return [{"id": key, **self.all_docs[key], "source": self.all_docs[key]["meta"]["source"],
                 "score": scores[key]} for key in ranked[:RERANK_TOP_K] if scores[key] >= MIN_COMBINED_SCORE]
