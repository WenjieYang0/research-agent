import asyncio
import hashlib
import math
import re
import threading
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np

from .evidence import rank_chunks


@dataclass(frozen=True)
class RankedText:
    ordinal: int
    text: str
    score: float


@dataclass(frozen=True)
class RetrievalResult:
    items: tuple[RankedText, ...]
    dense_used: bool
    reranker_used: bool
    degraded_reason: str | None = None
    persistence_used: bool = False
    persistence_degraded_reason: str | None = None


class DocumentEmbeddingStore(Protocol):
    async def load_document_embeddings(
        self,
        text_hashes: list[str],
        *,
        model_name: str,
        input_version: str,
    ) -> dict[str, list[float]]: ...

    async def save_document_embeddings(
        self,
        embeddings: dict[str, list[float]],
        *,
        model_name: str,
        input_version: str,
    ) -> None: ...


PERSISTED_EMBEDDING_INPUT_VERSION = "retrieval-text-v1"


_embedding_model_lock = threading.Lock()
_reranker_model_lock = threading.Lock()


@lru_cache(maxsize=4)
def _load_embedding_model(model_name: str, cache_dir: str | None):
    from fastembed import TextEmbedding

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"The model .* now uses mean pooling instead of CLS embedding.*",
            category=UserWarning,
        )
        return TextEmbedding(model_name=model_name, cache_dir=cache_dir)


@lru_cache(maxsize=4)
def _load_reranker_model(model_name: str, cache_dir: str | None):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)


def _embedding_model(model_name: str, cache_dir: str | None):
    with _embedding_model_lock:
        return _load_embedding_model(model_name, cache_dir)


def _reranker_model(model_name: str, cache_dir: str | None):
    with _reranker_model_lock:
        return _load_reranker_model(model_name, cache_dir)


class HybridRetriever:
    """BM25 + dense recall + bounded CrossEncoder reranking.

    Neural stages are optional accelerators. Any import, model, timeout, or inference
    failure returns the lexical result instead of failing a research run.
    """

    def __init__(
        self,
        *,
        embedding_model: str,
        reranker_model: str,
        timeout_seconds: float = 30.0,
        rerank_candidates: int = 20,
        enabled: bool = True,
        cache_size: int = 4096,
        model_cache_dir: str | None = None,
        embedding_store: DocumentEmbeddingStore | None = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.timeout_seconds = timeout_seconds
        self.rerank_candidates = rerank_candidates
        self.enabled = enabled
        self._cache_size = cache_size
        self.model_cache_dir = model_cache_dir
        self.embedding_store = embedding_store
        self._vector_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()

    async def rank(self, query: str, texts: list[str], limit: int) -> RetrievalResult:
        lexical = self._lexical(query, texts, limit)
        if not self.enabled or not texts:
            return RetrievalResult(tuple(lexical), False, False)
        try:
            async with asyncio.timeout(self.timeout_seconds):
                if self.embedding_store is not None:
                    return await self._rank_neural_persistent(query, texts, limit)
                return await asyncio.to_thread(self._rank_neural, query, texts, limit)
        except Exception as exc:
            return RetrievalResult(
                tuple(lexical),
                False,
                False,
                f"{type(exc).__name__}: {exc}"[:500],
            )

    async def warmup(self) -> None:
        """Explicit setup/evaluation path; production ranking remains timeout-bounded."""
        await asyncio.to_thread(self._warmup_sync)

    async def pair_similarities(
        self, pairs: list[tuple[str, str]]
    ) -> list[float | None]:
        if not self.enabled or not pairs:
            return [None] * len(pairs)
        try:
            async with asyncio.timeout(self.timeout_seconds):
                if self.embedding_store is not None:
                    return await self._pair_similarities_persistent(pairs)
                return await asyncio.to_thread(self._pair_similarities_sync, pairs)
        except Exception:
            return [None] * len(pairs)

    def _pair_similarities_sync(self, pairs: list[tuple[str, str]]) -> list[float]:
        flattened = [text for pair in pairs for text in pair]
        vectors = self._embed(flattened)
        return [
            float(vectors[index] @ vectors[index + 1])
            for index in range(0, len(vectors), 2)
        ]

    def _warmup_sync(self) -> None:
        self._embed(["multilingual retrieval warmup"])
        if self.reranker_model:
            model = _reranker_model(self.reranker_model, self.model_cache_dir)
            list(model.rerank("warmup", ["warmup document"]))

    @staticmethod
    def _lexical(query: str, texts: list[str], limit: int) -> list[RankedText]:
        return [
            RankedText(ordinal, text, score)
            for ordinal, text, score in rank_chunks(query, texts, limit)
        ]

    def _rank_neural(self, query: str, texts: list[str], limit: int) -> RetrievalResult:
        if not texts:
            return RetrievalResult((), False, False)
        dense_vectors = self._embed([query, *texts])
        query_vector = dense_vectors[0]
        document_vectors = dense_vectors[1:]
        return self._rank_with_vectors(query, texts, limit, query_vector, document_vectors)

    async def _rank_neural_persistent(
        self,
        query: str,
        texts: list[str],
        limit: int,
    ) -> RetrievalResult:
        query_vector = (await asyncio.to_thread(self._embed, [query]))[0]
        document_vectors, persistence_error = await self._embed_persisted_documents(
            texts,
            expected_dimensions=len(query_vector),
        )
        result = await asyncio.to_thread(
            self._rank_with_vectors,
            query,
            texts,
            limit,
            query_vector,
            document_vectors,
        )
        return RetrievalResult(
            items=result.items,
            dense_used=result.dense_used,
            reranker_used=result.reranker_used,
            degraded_reason=result.degraded_reason,
            persistence_used=persistence_error is None,
            persistence_degraded_reason=persistence_error,
        )

    def _rank_with_vectors(
        self,
        query: str,
        texts: list[str],
        limit: int,
        query_vector: np.ndarray,
        document_vectors: np.ndarray,
    ) -> RetrievalResult:
        lexical = rank_chunks(query, texts, len(texts))
        lexical_rank = {ordinal: rank for rank, (ordinal, _text, _score) in enumerate(lexical)}
        dense_scores = document_vectors @ query_vector
        dense_order = np.argsort(-dense_scores).tolist()
        dense_rank = {ordinal: rank for rank, ordinal in enumerate(dense_order)}

        # Reciprocal-rank fusion is robust to incomparable BM25 and cosine score scales.
        fused = {
            ordinal: 1.0 / (60 + lexical_rank[ordinal]) + 1.0 / (60 + dense_rank[ordinal])
            for ordinal in range(len(texts))
        }
        pool_size = min(len(texts), max(limit, self.rerank_candidates))
        pool = sorted(fused, key=fused.get, reverse=True)[:pool_size]

        reranker_used = False
        try:
            if not self.reranker_model or not _reranker_suits_query(query):
                raise RuntimeError("reranker disabled")
            model = _reranker_model(self.reranker_model, self.model_cache_dir)
            raw = list(model.rerank(query, [texts[index] for index in pool]))
            if len(raw) == len(pool):
                reranker_used = True
                rerank_scores = _minmax(raw)
                fused_scores = _minmax([fused[index] for index in pool])
                final = {
                    index: 0.35 * rerank_scores[position] + 0.65 * fused_scores[position]
                    for position, index in enumerate(pool)
                }
            else:
                final = {index: fused[index] for index in pool}
        except Exception:
            final = {index: fused[index] for index in pool}

        selected = sorted(pool, key=final.get, reverse=True)[:limit]
        normalized = _minmax([final[index] for index in selected])
        return RetrievalResult(
            tuple(
                RankedText(index, texts[index], normalized[position])
                for position, index in enumerate(selected)
            ),
            True,
            reranker_used,
        )

    async def _pair_similarities_persistent(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[float]:
        queries = await asyncio.to_thread(self._embed, [query for query, _text in pairs])
        documents, _error = await self._embed_persisted_documents(
            [text for _query, text in pairs],
            expected_dimensions=queries.shape[1],
        )
        return [
            float(queries[index] @ documents[index])
            for index in range(len(pairs))
        ]

    async def _embed_persisted_documents(
        self,
        texts: list[str],
        *,
        expected_dimensions: int,
    ) -> tuple[np.ndarray, str | None]:
        assert self.embedding_store is not None
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        vectors: list[np.ndarray | None] = [None] * len(texts)
        missing_positions: list[int] = []
        persistence_error: str | None = None

        with self._cache_lock:
            for position, key in enumerate(keys):
                cached = self._vector_cache.get(key)
                if cached is not None and len(cached) == expected_dimensions:
                    self._vector_cache.move_to_end(key)
                    vectors[position] = cached
                else:
                    missing_positions.append(position)

        if missing_positions:
            missing_keys = [keys[position] for position in missing_positions]
            try:
                stored = await self.embedding_store.load_document_embeddings(
                    missing_keys,
                    model_name=self.embedding_model,
                    input_version=PERSISTED_EMBEDDING_INPUT_VERSION,
                )
            except Exception as exc:
                stored = {}
                persistence_error = f"{type(exc).__name__}: {exc}"[:500]
            still_missing: list[int] = []
            for position in missing_positions:
                vector = np.asarray(stored.get(keys[position], []), dtype=np.float32)
                if vector.ndim == 1 and len(vector) == expected_dimensions:
                    vectors[position] = vector
                else:
                    still_missing.append(position)

            if still_missing:
                generated = await asyncio.to_thread(
                    self._embed,
                    [texts[position] for position in still_missing],
                )
                to_store: dict[str, list[float]] = {}
                for generated_index, position in enumerate(still_missing):
                    vector = generated[generated_index]
                    vectors[position] = vector
                    to_store[keys[position]] = vector.tolist()
                if persistence_error is None:
                    try:
                        await self.embedding_store.save_document_embeddings(
                            to_store,
                            model_name=self.embedding_model,
                            input_version=PERSISTED_EMBEDDING_INPUT_VERSION,
                        )
                    except Exception as exc:
                        persistence_error = f"{type(exc).__name__}: {exc}"[:500]

            with self._cache_lock:
                for position in missing_positions:
                    vector = vectors[position]
                    if vector is None:
                        continue
                    self._vector_cache[keys[position]] = vector
                    self._vector_cache.move_to_end(keys[position])
                while len(self._vector_cache) > self._cache_size:
                    self._vector_cache.popitem(last=False)

        return np.stack([vector for vector in vectors if vector is not None]), persistence_error

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[np.ndarray | None] = [None] * len(texts)
        missing_texts: list[str] = []
        missing_positions: list[int] = []
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        with self._cache_lock:
            for position, key in enumerate(keys):
                cached = self._vector_cache.get(key)
                if cached is None:
                    missing_texts.append(texts[position])
                    missing_positions.append(position)
                else:
                    self._vector_cache.move_to_end(key)
                    vectors[position] = cached
        if missing_texts:
            model = _embedding_model(self.embedding_model, self.model_cache_dir)
            generated = [np.asarray(item, dtype=np.float32) for item in model.embed(missing_texts)]
            for position, vector in zip(missing_positions, generated, strict=True):
                norm = float(np.linalg.norm(vector))
                vectors[position] = vector / max(norm, 1e-12)
            with self._cache_lock:
                for position in missing_positions:
                    vector = vectors[position]
                    assert vector is not None
                    self._vector_cache[keys[position]] = vector
                    self._vector_cache.move_to_end(keys[position])
                while len(self._vector_cache) > self._cache_size:
                    self._vector_cache.popitem(last=False)
        return np.stack([item for item in vectors if item is not None])


def _minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if math.isclose(low, high):
        return [1.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def _reranker_suits_query(query: str) -> bool:
    """The selected compact MS MARCO model is English; dense recall handles CJK queries."""
    cjk = len(re.findall(r"[\u3400-\u9fff]", query))
    latin_words = len(re.findall(r"[A-Za-z]{2,}", query))
    return cjk < 5 or latin_words >= 4
