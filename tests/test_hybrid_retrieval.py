import hashlib

import numpy as np

from evidence_research_agent.retrieval import HybridRetriever


class MemoryEmbeddingStore:
    def __init__(self) -> None:
        self.values: dict[tuple[str, str, str], list[float]] = {}

    async def load_document_embeddings(
        self,
        text_hashes: list[str],
        *,
        model_name: str,
        input_version: str,
    ) -> dict[str, list[float]]:
        return {
            text_hash: self.values[(model_name, input_version, text_hash)]
            for text_hash in text_hashes
            if (model_name, input_version, text_hash) in self.values
        }

    async def save_document_embeddings(
        self,
        embeddings: dict[str, list[float]],
        *,
        model_name: str,
        input_version: str,
    ) -> None:
        for text_hash, vector in embeddings.items():
            self.values.setdefault((model_name, input_version, text_hash), vector)


def _fake_embedder(calls: list[str]):
    def embed(texts: list[str]) -> np.ndarray:
        calls.extend(texts)
        return np.asarray(
            [[1.0, 0.0] if "memory" in text else [0.0, 1.0] for text in texts],
            dtype=np.float32,
        )

    return embed


async def test_hybrid_retrieval_failure_preserves_lexical_result(monkeypatch) -> None:
    retriever = HybridRetriever(
        embedding_model="unused",
        reranker_model="unused",
        timeout_seconds=2,
    )

    def fail(*_args):
        raise RuntimeError("local model unavailable")

    monkeypatch.setattr(retriever, "_rank_neural", fail)
    result = await retriever.rank(
        "agent memory",
        ["database indexing", "agent memory keeps decisions and constraints"],
        1,
    )

    assert result.items[0].ordinal == 1
    assert result.dense_used is False
    assert "local model unavailable" in (result.degraded_reason or "")


async def test_disabled_hybrid_retrieval_is_a_deterministic_bm25_path() -> None:
    retriever = HybridRetriever(
        embedding_model="unused",
        reranker_model="unused",
        enabled=False,
    )
    result = await retriever.rank("citation evidence", ["unrelated", "citation evidence"], 2)

    assert [item.ordinal for item in result.items] == [1, 0]
    assert result.reranker_used is False


async def test_document_embeddings_are_reused_across_retriever_instances(monkeypatch) -> None:
    store = MemoryEmbeddingStore()
    texts = ["database indexing", "agent memory keeps decisions"]
    first_calls: list[str] = []
    first = HybridRetriever(
        embedding_model="model-v1",
        reranker_model="",
        embedding_store=store,
    )
    monkeypatch.setattr(first, "_embed", _fake_embedder(first_calls))

    first_result = await first.rank("agent memory", texts, 1)

    second_calls: list[str] = []
    second = HybridRetriever(
        embedding_model="model-v1",
        reranker_model="",
        embedding_store=store,
    )
    monkeypatch.setattr(second, "_embed", _fake_embedder(second_calls))
    second_result = await second.rank("agent memory", texts, 1)

    assert first_result.persistence_used is True
    assert second_result.persistence_used is True
    stored_hashes = {key[2] for key in store.values}
    assert all(
        hashlib.sha256(text.encode()).hexdigest() in stored_hashes
        for text in texts
    )
    assert first_calls == ["agent memory", *texts]
    assert second_calls == ["agent memory"]


async def test_embedding_model_name_isolates_persisted_vectors(monkeypatch) -> None:
    store = MemoryEmbeddingStore()
    text = "agent memory keeps decisions"

    for model_name in ("model-v1", "model-v2"):
        calls: list[str] = []
        retriever = HybridRetriever(
            embedding_model=model_name,
            reranker_model="",
            embedding_store=store,
        )
        monkeypatch.setattr(retriever, "_embed", _fake_embedder(calls))
        await retriever.rank("agent memory", [text], 1)
        assert calls == ["agent memory", text]

    assert {key[0] for key in store.values} == {"model-v1", "model-v2"}


async def test_embedding_store_failure_keeps_dense_retrieval(monkeypatch) -> None:
    class FailingStore(MemoryEmbeddingStore):
        async def load_document_embeddings(self, *_args, **_kwargs):
            raise RuntimeError("database cache unavailable")

    retriever = HybridRetriever(
        embedding_model="model-v1",
        reranker_model="",
        embedding_store=FailingStore(),
    )
    monkeypatch.setattr(retriever, "_embed", _fake_embedder([]))

    result = await retriever.rank(
        "agent memory",
        ["database indexing", "agent memory keeps decisions"],
        1,
    )

    assert result.items[0].ordinal == 1
    assert result.dense_used is True
    assert result.persistence_used is False
    assert "database cache unavailable" in (result.persistence_degraded_reason or "")
