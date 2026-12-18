"""Retrieval logic: hybrid search (keyword + semantic) -> RRF merge -> rerank.

This is the "R" in RAG. It is a plain async function (not tied to the agent), so
it can be unit-tested and reused from scripts.

Default ("hybrid"):

    question ─┬─► sparse encoding ──► sparse index (keywords) ─┐
              │                                                 ├─► RRF merge ─► rerank ─► top N
              └─► Gemini embedding ─► dense index  (meaning)  ─┘

Other modes, for comparison:
- "fallback": keyword search first; semantic search only if the keyword hits aren't
  relevant enough (best rerank score < RELEVANCE_THRESHOLD).
- "keyword" / "semantic": a single search.
"""

import asyncio
import logging
from typing import Literal

from pydantic import BaseModel, Field

from src.dependencies import AgentDependencies
from src.vector_store import Match

logger = logging.getLogger(__name__)

SearchType = Literal["hybrid", "fallback", "keyword", "semantic"]
Method = Literal["hybrid", "keyword", "semantic"]


class SearchResult(BaseModel):
    """One retrieved chunk."""

    chunk_id: str = Field(..., description="Pinecone record id")
    document_title: str = Field(..., description="Title of the source document")
    document_source: str = Field(..., description="File path of the source document")
    content: str = Field(..., description="Chunk text")
    score: float = Field(..., description="Rerank relevance score (0-1)")
    found_by: Method = Field(..., description="Which search produced this chunk")
    headings: list[str] = Field(default_factory=list, description="Section headings")


# ----------------------------------------------------------------------------- searches


async def keyword_search(deps: AgentDependencies, query: str, top_k: int) -> list[Match]:
    """Find chunks sharing important WORDS (sparse encoding -> sparse index)."""
    [vector] = await deps.store.encode_sparse([query], input_type="query")
    return await deps.store.query_sparse(vector, top_k=top_k)


async def semantic_search(deps: AgentDependencies, query: str, top_k: int) -> list[Match]:
    """Find chunks with similar MEANING (Gemini embedding -> dense index)."""
    vector = await deps.embedder.embed_query(query)
    return await deps.store.query_dense(vector, top_k=top_k)


def reciprocal_rank_fusion(result_lists: list[list[Match]], k: int = 60) -> list[Match]:
    """Merge several ranked lists into one using Reciprocal Rank Fusion (RRF).

    Keyword scores (dotproduct, unbounded) and semantic scores (cosine, ~0-1) are on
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


async def hybrid_search(deps: AgentDependencies, query: str, top_k: int) -> list[Match]:
    """Run keyword and semantic search at the same time and merge them with RRF."""
    keyword, semantic = await asyncio.gather(
        keyword_search(deps, query, top_k), semantic_search(deps, query, top_k)
    )
    merged = reciprocal_rank_fusion([keyword, semantic], k=deps.settings.rrf_k)
    logger.info(
        "hybrid: keyword=%d semantic=%d merged=%d", len(keyword), len(semantic), len(merged)
    )
    return merged


def is_relevant(results: list[Match], threshold: float) -> bool:
    """Decide whether reranked results answer the query well enough ("fallback" mode).

    Raw keyword scores can't tell us this: they grow with word overlap and have no
    fixed scale. Rerank scores can: they are 0-1 and comparable across queries.

    Args:
        results: Reranked matches, best first.
        threshold: Minimum score for the best match.

    Returns:
        True if the best match reaches the threshold.
    """
    return bool(results) and results[0].score >= threshold


# ----------------------------------------------------------------------------- entry point


async def search_documents(
    deps: AgentDependencies,
    query: str,
    match_count: int | None = None,
    search_type: SearchType = "hybrid",
) -> list[SearchResult]:
    """Retrieve the most relevant chunks for a query.

    Stage 1 (recall):    fetch `retrieval_candidates` chunks per search
                         ("hybrid" runs both searches and merges them with RRF).
    Stage 2 (precision): a cross-encoder reranks the candidates; keep the best `match_count`.

    Args:
        deps: Agent dependencies (settings, embedder, store).
        query: The search text.
        match_count: Number of results to return (default from settings).
        search_type: "hybrid" (default), "fallback", "keyword" or "semantic".

    Returns:
        Results ordered from most to least relevant.
    """
    settings = deps.settings
    match_count = min(match_count or settings.default_match_count, settings.max_match_count)
    top_k = max(settings.retrieval_candidates, match_count)

    method: Method
    if search_type == "hybrid":
        method = "hybrid"
        candidates = await hybrid_search(deps, query, top_k)
        ranked = await deps.store.rerank(query, candidates, top_n=match_count)

    elif search_type in ("fallback", "keyword"):
        method = "keyword"
        candidates = await keyword_search(deps, query, top_k)
        ranked = await deps.store.rerank(query, candidates, top_n=match_count)

        if search_type == "fallback" and not is_relevant(ranked, settings.relevance_threshold):
            best = f"{ranked[0].score:.2f}" if ranked else "none"
            logger.info("keyword best score %s < threshold, falling back to semantic", best)
            method = "semantic"
            candidates = await semantic_search(deps, query, top_k)
            ranked = await deps.store.rerank(query, candidates, top_n=match_count)

    else:
        method = "semantic"
        candidates = await semantic_search(deps, query, top_k)
        ranked = await deps.store.rerank(query, candidates, top_n=match_count)

    logger.info(
        "search query=%r type=%s used=%s returned=%d", query, search_type, method, len(ranked)
    )
    return [
        SearchResult(
            chunk_id=m.id,
            document_title=str(m.metadata.get("title", "Untitled")),
            document_source=str(m.metadata.get("source", "unknown")),
            content=str(m.metadata.get("text", "")),
            score=m.score,
            found_by=method,
            headings=list(m.metadata.get("headings", [])),
        )
        for m in ranked
    ]


def format_results_for_llm(results: list[SearchResult]) -> str:
    """Render results as plain text the LLM can read and cite.

    Args:
        results: Output of `search_documents`.

    Returns:
        A numbered, source-labelled block of text. The first line says which
        search was used.
    """
    if not results:
        return "No relevant information found in the knowledge base."

    parts = [f"Found {len(results)} relevant chunks via {results[0].found_by} search:"]
    for i, r in enumerate(results, 1):
        parts.append(
            f"\n[{i}] Source: {r.document_title} ({r.document_source}) | relevance: {r.score:.2f}"
        )
        parts.append(r.content)
    return "\n".join(parts)
