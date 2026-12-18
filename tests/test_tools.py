"""Hybrid retrieval logic (semantic + keyword -> RRF -> rerank) with fake Pinecone/Gemini."""

import pytest

from src.tools import SearchResult, format_results_for_llm, reciprocal_rank_fusion, search_documents
from src.vector_store import Match


def m(chunk_id: str) -> Match:
    return Match(id=chunk_id, score=0.0, metadata={"text": chunk_id})


# ----------------------------------------------------------------- RRF


def test_rrf_rewards_chunks_found_by_both_searches() -> None:
    semantic = [m("a"), m("b"), m("c")]
    keyword = [m("d"), m("c"), m("e")]

    merged = reciprocal_rank_fusion([semantic, keyword], k=60)

    # "c" is only 3rd and 2nd, but appearing in BOTH lists puts it first.
    assert merged[0].id == "c"
    assert merged[0].score == pytest.approx(1 / 63 + 1 / 62)
    assert {x.id for x in merged} == {"a", "b", "c", "d", "e"}  # deduplicated


def test_rrf_single_list_keeps_order() -> None:
    merged = reciprocal_rank_fusion([[m("x"), m("y")]])
    assert [x.id for x in merged] == ["x", "y"]


def test_rrf_empty_lists() -> None:
    assert reciprocal_rank_fusion([[], []]) == []


# ----------------------------------------------------------------- search_documents


async def test_hybrid_runs_both_searches_then_reranks(deps, fake_store, fake_embedder) -> None:
    results = await search_documents(deps, "who is the CTO?", match_count=3)

    assert fake_embedder.queries == ["who is the CTO?"]  # dense query embedding
    assert fake_store.sparse_inputs == [(["who is the CTO?"], "query")]  # sparse query
    assert fake_store.dense_top_k == fake_store.sparse_top_k == 20
    # 20 from each side of 30 chunks: 0-19 and 29-10 -> 30 unique candidates go to the reranker
    assert fake_store.rerank_calls == [("who is the CTO?", 30, 3)]
    assert len(results) == 3 and all(r.score == 0.9 for r in results)


async def test_hybrid_candidates_favour_overlap(deps) -> None:
    results = await search_documents(deps, "q", match_count=3, use_reranker=False)
    # Chunks 10-19 are in both lists; RRF ranks them above chunks found by one search only.
    assert all(10 <= int(r.chunk_id.split("#")[1]) <= 19 for r in results)


async def test_semantic_only(deps, fake_store) -> None:
    results = await search_documents(
        deps, "q", match_count=2, search_type="semantic", use_reranker=False
    )
    assert fake_store.sparse_inputs == []
    assert [r.chunk_id for r in results] == ["doc#0000", "doc#0001"]


async def test_keyword_only(deps, fake_store, fake_embedder) -> None:
    results = await search_documents(
        deps, "q", match_count=2, search_type="keyword", use_reranker=False
    )
    assert fake_embedder.queries == []
    assert [r.chunk_id for r in results] == ["doc#0029", "doc#0028"]


async def test_match_count_is_capped(deps) -> None:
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
