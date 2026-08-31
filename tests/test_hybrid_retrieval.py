from evidence_research_agent.retrieval import HybridRetriever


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
