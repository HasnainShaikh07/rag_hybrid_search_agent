"""Keyword-first retrieval with semantic fallback, using fake Pinecone/Gemini."""

from src.tools import SearchResult, format_results_for_llm, is_relevant, search_documents
from src.vector_store import Match


def chunk_number(result: SearchResult) -> int:
    return int(result.chunk_id.split("#")[1])


# ----------------------------------------------------------------- auto mode


async def test_auto_uses_keyword_results_when_relevant(deps, fake_store, fake_embedder) -> None:
    fake_store.rerank_scores = [0.8]  # keyword hits are good

    results = await search_documents(deps, "ConversePro launch", match_count=3)

    assert all(r.found_by == "keyword" for r in results)
    assert [chunk_number(r) for r in results] == [29, 28, 27]  # keyword order
    assert fake_embedder.queries == [], "semantic search (Gemini) should be skipped"
    assert fake_store.rerank_calls == [("ConversePro launch", 20, 3)]


async def test_auto_falls_back_to_semantic_when_keywords_miss(
    deps, fake_store, fake_embedder
) -> None:
    fake_store.rerank_scores = [0.1, 0.7]  # keyword hits weak -> semantic hits good

    results = await search_documents(deps, "how do we treat new hires?", match_count=3)

    assert all(r.found_by == "semantic" for r in results)
    assert [chunk_number(r) for r in results] == [0, 1, 2]  # semantic order
    assert fake_embedder.queries == ["how do we treat new hires?"]
    assert len(fake_store.rerank_calls) == 2  # keyword attempt + semantic


async def test_auto_falls_back_when_keyword_search_finds_nothing(deps, fake_store) -> None:
    fake_store.query_sparse = _empty_sparse  # type: ignore[method-assign]

    results = await search_documents(deps, "the of and", match_count=2)

    assert [r.found_by for r in results] == ["semantic", "semantic"]


async def _empty_sparse(vector: object, top_k: int) -> list[Match]:
    return []


async def test_threshold_is_inclusive(deps, fake_store) -> None:
    fake_store.rerank_scores = [deps.settings.relevance_threshold]
    results = await search_documents(deps, "q", match_count=1)
    assert results[0].found_by == "keyword"


# ----------------------------------------------------------------- forced modes


async def test_keyword_only_never_falls_back(deps, fake_store, fake_embedder) -> None:
    fake_store.rerank_scores = [0.01]
    results = await search_documents(deps, "q", match_count=2, search_type="keyword")

    assert [r.found_by for r in results] == ["keyword", "keyword"]
    assert fake_embedder.queries == []


async def test_semantic_only_skips_keyword(deps, fake_store) -> None:
    results = await search_documents(deps, "q", match_count=2, search_type="semantic")

    assert fake_store.sparse_inputs == []
    assert [chunk_number(r) for r in results] == [0, 1]


async def test_match_count_is_capped(deps) -> None:
    results = await search_documents(deps, "q", match_count=999)
    assert len(results) == deps.settings.max_match_count


# ----------------------------------------------------------------- helpers


def test_is_relevant() -> None:
    assert is_relevant([Match(id="a", score=0.6, metadata={})], 0.5)
    assert not is_relevant([Match(id="a", score=0.4, metadata={})], 0.5)
    assert not is_relevant([], 0.5)


def test_format_results_says_which_search() -> None:
    assert "No relevant information" in format_results_for_llm([])
    text = format_results_for_llm(
        [
            SearchResult(
                chunk_id="a",
                document_title="T",
                document_source="t.md",
                content="C",
                score=0.5,
                found_by="keyword",
            )
        ]
    )
    assert text.startswith("Found 1 relevant chunks via keyword search")
    assert "[1] Source: T (t.md)" in text
