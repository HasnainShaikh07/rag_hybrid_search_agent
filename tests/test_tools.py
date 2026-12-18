"""Retrieval logic (hybrid + RRF, fallback, single searches) with fake Pinecone/Gemini.

FakeStore (tests/conftest.py) returns chunks 0, 1, 2, ... for semantic search and the
same chunks in REVERSE order (29, 28, ...) for keyword search.
"""

import pytest

from src.tools import (
    SearchResult,
    format_results_for_llm,
    is_relevant,
    reciprocal_rank_fusion,
    search_documents,
)
from src.vector_store import Match


def m(chunk_id: str) -> Match:
    return Match(id=chunk_id, score=0.0, metadata={"text": chunk_id})


def chunk_number(result: SearchResult | Match) -> int:
    chunk_id = result.chunk_id if isinstance(result, SearchResult) else result.id
    return int(chunk_id.split("#")[1])


# ----------------------------------------------------------------- RRF


def test_rrf_rewards_chunks_found_by_both_searches() -> None:
    keyword = [m("a"), m("b"), m("c")]
    semantic = [m("d"), m("c"), m("e")]

    merged = reciprocal_rank_fusion([keyword, semantic], k=60)

    # "c" is only 3rd and 2nd, but appearing in BOTH lists puts it first.
    assert merged[0].id == "c"
    assert merged[0].score == pytest.approx(1 / 63 + 1 / 62)
    assert {x.id for x in merged} == {"a", "b", "c", "d", "e"}  # deduplicated


def test_rrf_single_list_keeps_order() -> None:
    assert [x.id for x in reciprocal_rank_fusion([[m("x"), m("y")]])] == ["x", "y"]


def test_rrf_empty_lists() -> None:
    assert reciprocal_rank_fusion([[], []]) == []


# ----------------------------------------------------------------- hybrid (default)


async def test_hybrid_is_default_and_runs_both_searches(deps, fake_store, fake_embedder) -> None:
    results = await search_documents(deps, "who is the CTO?", match_count=3)

    assert fake_embedder.queries == ["who is the CTO?"]  # semantic ran
    assert fake_store.sparse_inputs == [(["who is the CTO?"], "query")]  # keyword ran
    assert fake_store.dense_top_k == fake_store.sparse_top_k == 20
    # keyword 29..10 + semantic 0..19 -> 30 unique candidates go to the reranker
    assert fake_store.rerank_calls == [("who is the CTO?", 30, 3)]
    assert [r.found_by for r in results] == ["hybrid"] * 3


async def test_hybrid_puts_chunks_found_by_both_searches_first(deps) -> None:
    results = await search_documents(deps, "q", match_count=10)
    # Chunks 10-19 are in both lists; the (order-preserving) fake reranker shows RRF put
    # them ahead of chunks that only one search found.
    assert sorted(chunk_number(r) for r in results) == list(range(10, 20))


# ----------------------------------------------------------------- fallback


async def test_fallback_uses_keyword_results_when_relevant(deps, fake_store, fake_embedder) -> None:
    fake_store.rerank_scores = [0.8]

    results = await search_documents(deps, "ConversePro", match_count=3, search_type="fallback")

    assert [r.found_by for r in results] == ["keyword"] * 3
    assert [chunk_number(r) for r in results] == [29, 28, 27]
    assert fake_embedder.queries == [], "semantic search should be skipped"


async def test_fallback_switches_to_semantic_when_keywords_miss(
    deps, fake_store, fake_embedder
) -> None:
    fake_store.rerank_scores = [0.1, 0.7]

    results = await search_documents(deps, "new hires?", match_count=3, search_type="fallback")

    assert [r.found_by for r in results] == ["semantic"] * 3
    assert [chunk_number(r) for r in results] == [0, 1, 2]
    assert len(fake_store.rerank_calls) == 2


async def test_fallback_threshold_is_inclusive(deps, fake_store) -> None:
    fake_store.rerank_scores = [deps.settings.relevance_threshold]
    results = await search_documents(deps, "q", match_count=1, search_type="fallback")
    assert results[0].found_by == "keyword"


# ----------------------------------------------------------------- single searches


async def test_keyword_only(deps, fake_store, fake_embedder) -> None:
    fake_store.rerank_scores = [0.01]  # low score, but keyword mode never falls back
    results = await search_documents(deps, "q", match_count=2, search_type="keyword")

    assert [chunk_number(r) for r in results] == [29, 28]
    assert fake_embedder.queries == []


async def test_semantic_only(deps, fake_store) -> None:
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
                found_by="hybrid",
            )
        ]
    )
    assert text.startswith("Found 1 relevant chunks via hybrid search")
    assert "[1] Source: T (t.md)" in text
