"""Retrieval logic: hybrid search (semantic + keyword) -> RRF merge -> rerank.

This is the "R" in RAG. It is a plain async function (not tied to the agent), so
it can be unit-tested and reused from scripts.

    question ─┬─► Gemini embedding ─► dense index  (meaning)  ─┐
              │                                                 ├─► RRF merge ─► rerank ─► top N
              └─► sparse encoding ─► sparse index (keywords) ─┘
"""

import asyncio
import logging
from typing import Literal

from pydantic import BaseModel, Field

from src.dependencies import AgentDependencies
from src.vector_store import Match

logger = logging.getLogger(__name__)

SearchType = Literal["hybrid", "semantic", "keyword"]


class SearchResult(BaseModel):
    """One retrieved chunk."""

    chunk_id: str = Field(..., description="Pinecone record id")
    document_title: str = Field(..., description="Title of the source document")
    document_source: str = Field(..., description="File path of the source document")
    content: str = Field(..., description="Chunk text")
    score: float = Field(..., description="Rerank score (0-1), RRF score, or raw search score")
    headings: list[str] = Field(default_factory=list, description="Section headings")


def reciprocal_rank_fusion(result_lists: list[list[Match]], k: int = 60) -> list[Match]:
    """Merge several ranked lists into one using Reciprocal Rank Fusion (RRF).

    Semantic scores (cosine, ~0-1) and keyword scores (dotproduct, unbounded) are on
    different scales, so we can't just add them. RRF ignores the raw scores and
    uses only each chunk's *rank* (position) in each list:

        RRF(chunk) = sum over lists of  1 / (k + rank)      (rank starts at 1)

    A chunk that ranks well in BOTH lists beats one that tops only one list.
    k=60 is the standard value from Cormack et al. (2009); a larger k flattens the
    difference between rank 1 and rank 10.

    Args:
        result_lists: Ranked lists of matches (best first).
        k: Smoothing constant.

    Returns:
        Unique matches sorted by fused score (best first), `score` set to the RRF score.
    """
    scores: dict[str, float] = {}
    first_seen: dict[str, Match] = {}
    for results in result_lists:
        for rank, match in enumerate(results, start=1):
            scores[match.id] = scores.get(match.id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(match.id, match)

    ranked_ids = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)
    return [
        Match(id=cid, score=scores[cid], metadata=first_seen[cid].metadata) for cid in ranked_ids
    ]


async def semantic_search(deps: AgentDependencies, query: str, top_k: int) -> list[Match]:
    """Find chunks with similar MEANING (Gemini embedding -> dense index)."""
    vector = await deps.embedder.embed_query(query)
    return await deps.store.query_dense(vector, top_k=top_k)


async def keyword_search(deps: AgentDependencies, query: str, top_k: int) -> list[Match]:
    """Find chunks sharing important WORDS (sparse encoding -> sparse index)."""
    [vector] = await deps.store.encode_sparse([query], input_type="query")
    return await deps.store.query_sparse(vector, top_k=top_k)


async def search_documents(
    deps: AgentDependencies,
    query: str,
    match_count: int | None = None,
    search_type: SearchType = "hybrid",
    use_reranker: bool = True,
) -> list[SearchResult]:
    """Retrieve the most relevant chunks for a query.

    Stage 1 (recall):    run semantic and/or keyword search, `retrieval_candidates` each.
                         In hybrid mode both run concurrently and are merged with RRF.
    Stage 2 (precision): a cross-encoder reranks the candidates; keep the best `match_count`.

    Args:
        deps: Agent dependencies (settings, embedder, store).
        query: The search text.
        match_count: Number of results to return (default from settings).
        search_type: "hybrid" (default), "semantic" or "keyword".
        use_reranker: Set False to see what stage 1 alone returns.

    Returns:
        Results ordered from most to least relevant.
    """
    settings = deps.settings
    match_count = min(match_count or settings.default_match_count, settings.max_match_count)
    top_k = max(settings.retrieval_candidates, match_count)

    if search_type == "semantic":
        candidates = await semantic_search(deps, query, top_k)
    elif search_type == "keyword":
        candidates = await keyword_search(deps, query, top_k)
    else:
        semantic, keyword = await asyncio.gather(
            semantic_search(deps, query, top_k), keyword_search(deps, query, top_k)
        )
        candidates = reciprocal_rank_fusion([semantic, keyword], k=settings.rrf_k)
        logger.info(
            "hybrid: semantic=%d keyword=%d merged=%d", len(semantic), len(keyword), len(candidates)
        )

    if use_reranker:
        final = await deps.store.rerank(query, candidates, top_n=match_count)
    else:
        final = candidates[:match_count]

    logger.info("search query=%r type=%s returned=%d", query, search_type, len(final))
    return [
        SearchResult(
            chunk_id=m.id,
            document_title=str(m.metadata.get("title", "Untitled")),
            document_source=str(m.metadata.get("source", "unknown")),
            content=str(m.metadata.get("text", "")),
            score=m.score,
            headings=list(m.metadata.get("headings", [])),
        )
        for m in final
    ]


def format_results_for_llm(results: list[SearchResult]) -> str:
    """Render results as plain text the LLM can read and cite.

    Args:
        results: Output of `search_documents`.

    Returns:
        A numbered, source-labelled block of text.
    """
    if not results:
        return "No relevant information found in the knowledge base."

    parts = [f"Found {len(results)} relevant chunks:"]
    for i, r in enumerate(results, 1):
        parts.append(
            f"\n[{i}] Source: {r.document_title} ({r.document_source}) | relevance: {r.score:.2f}"
        )
        parts.append(r.content)
    return "\n".join(parts)
