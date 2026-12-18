"""Two-stage retrieval logic (vector search -> rerank) with fake Pinecone/Gemini."""

from src.tools import SearchResult, format_results_for_llm, search_documents


async def test_search_fetches_candidates_then_reranks(deps, fake_store, fake_embedder) -> None:
    results = await search_documents(deps, "who is the CTO?", match_count=3)

    assert fake_embedder.queries == ["who is the CTO?"]
    assert fake_store.query_top_k == deps.settings.retrieval_candidates  # stage 1: 20
    assert fake_store.rerank_calls == [("who is the CTO?", 3)]  # stage 2: keep 3
    assert [r.chunk_id for r in results] == ["doc#0019", "doc#0018", "doc#0017"]
    assert all(r.score == 0.9 for r in results)


async def test_search_without_reranker(deps, fake_store) -> None:
    results = await search_documents(deps, "q", match_count=2, use_reranker=False)

    assert fake_store.rerank_calls == []
    assert [r.chunk_id for r in results] == ["doc#0000", "doc#0001"]


async def test_match_count_is_capped(deps, fake_store) -> None:
    results = await search_documents(deps, "q", match_count=999)
    assert len(results) == deps.settings.max_match_count


def test_format_results() -> None:
    assert "No relevant information" in format_results_for_llm([])
    text = format_results_for_llm(
        [
            SearchResult(
                chunk_id="a", document_title="T", document_source="t.md", content="C", score=0.5
            )
        ]
    )
    assert "[1] Source: T (t.md)" in text and "C" in text
