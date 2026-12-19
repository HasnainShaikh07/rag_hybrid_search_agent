"""Hybrid retrieval logic (keyword + semantic, RRF) with a fake database and embedder.

FakeStore (tests/conftest.py) returns chunks 0, 1, 2, ... for semantic search and the
same chunks in REVERSE order (29, 28, ...) for keyword search.
"""

import pytest

from src.tools import SearchResult, format_results_for_llm, reciprocal_rank_fusion, search_documents
from src.vector_store import Match


def m(chunk_id: str) -> Match:
    return Match(id=chunk_id, score=0.0, metadata={"text": chunk_id})


def chunk_number(result: SearchResult) -> int:
    return int(result.chunk_id.split("#")[1])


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
    assert fake_store.keyword_queries == [("who is the CTO?", 20)]  # keyword ran
    assert fake_store.dense_top_k == 20
    assert len(results) == 3
    assert all(r.found_by == "hybrid" for r in results)


async def test_hybrid_returns_top_of_rrf_order(deps) -> None:
    results = await search_documents(deps, "q", match_count=10)
    # Keyword gives 29..10, semantic gives 0..19: chunks 10-19 are in BOTH lists, so
    # RRF ranks them above chunks that only one search found. No reranker on this branch.
    assert sorted(chunk_number(r) for r in results) == list(range(10, 20))
    assert 0.0 < results[0].score < 0.05


async def test_hybrid_still_works_when_keyword_search_finds_nothing(deps, fake_store) -> None:
    async def no_keyword_hits(query: str, top_k: int) -> list[Match]:
        return []

    fake_store.query_keyword = no_keyword_hits  # type: ignore[method-assign]
    results = await search_documents(deps, "how do we look after new employees?", match_count=3)

    assert [chunk_number(r) for r in results] == [0, 1, 2]  # semantic order survives


# ----------------------------------------------------------------- single searches


async def test_keyword_only(deps, fake_embedder) -> None:
    results = await search_documents(deps, "q", match_count=2, search_type="keyword")

    assert [chunk_number(r) for r in results] == [29, 28]
    assert fake_embedder.queries == [], "keyword search needs no Gemini call"


async def test_semantic_only(deps, fake_store) -> None:
    results = await search_documents(deps, "q", match_count=2, search_type="semantic")

    assert fake_store.keyword_queries == []
    assert [chunk_number(r) for r in results] == [0, 1]


async def test_match_count_is_capped(deps) -> None:
    results = await search_documents(deps, "q", match_count=999)
    assert len(results) == deps.settings.max_match_count


# ----------------------------------------------------------------- formatting


def test_format_results_says_which_search() -> None:
    assert "No relevant information" in format_results_for_llm([])
    text = format_results_for_llm(
        [
            SearchResult(
                chunk_id="a",
                document_title="T",
                document_source="t.md",
                content="C",
                score=0.03,
                found_by="hybrid",
            )
        ]
    )
    assert text.startswith("Found 1 relevant chunks via hybrid search")
    assert "[1] Source: T (t.md)" in text
