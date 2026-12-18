"""Retrieval logic: keyword search first, semantic search as a fallback.

This is the "R" in RAG. It is a plain async function (not tied to the agent), so
it can be unit-tested and reused from scripts.

    question ─► keyword search ─► rerank ─► best score >= threshold? ── yes ─► use keyword results
                                                        │
                                                        no
                                                        ▼
                     semantic search (Gemini embedding) ─► rerank ─────────► use semantic results

Why keyword first? Keyword search is cheap (no Gemini call) and precise when the
question shares words with the answer ("ConversePro launch date"). When it doesn't
("how do we treat new hires?" vs. a chunk about "onboarding"), the reranker scores
the keyword hits low, and semantic search, which understands meaning, takes over.
"""

import logging
from typing import Literal

from pydantic import BaseModel, Field

from src.dependencies import AgentDependencies
from src.vector_store import Match

logger = logging.getLogger(__name__)

SearchType = Literal["auto", "keyword", "semantic"]
Method = Literal["keyword", "semantic"]


class SearchResult(BaseModel):
    """One retrieved chunk."""

    chunk_id: str = Field(..., description="Pinecone record id")
    document_title: str = Field(..., description="Title of the source document")
    document_source: str = Field(..., description="File path of the source document")
    content: str = Field(..., description="Chunk text")
    score: float = Field(..., description="Rerank relevance score (0-1)")
    found_by: Method = Field(..., description="Which search produced this chunk")
    headings: list[str] = Field(default_factory=list, description="Section headings")


async def keyword_search(deps: AgentDependencies, query: str, top_k: int) -> list[Match]:
    """Find chunks sharing important WORDS (sparse encoding -> sparse index)."""
    [vector] = await deps.store.encode_sparse([query], input_type="query")
    return await deps.store.query_sparse(vector, top_k=top_k)


async def semantic_search(deps: AgentDependencies, query: str, top_k: int) -> list[Match]:
    """Find chunks with similar MEANING (Gemini embedding -> dense index)."""
    vector = await deps.embedder.embed_query(query)
    return await deps.store.query_dense(vector, top_k=top_k)


def is_relevant(results: list[Match], threshold: float) -> bool:
    """Decide whether reranked results answer the query well enough.

    Raw keyword scores can't tell us this: they grow with word overlap and have no
    fixed scale. Rerank scores do: they are 0-1, comparable across queries, and
    come from a model that reads the question and the chunk together.

    Args:
        results: Reranked matches, best first.
        threshold: Minimum score for the best match.

    Returns:
        True if the best match reaches the threshold.
    """
    return bool(results) and results[0].score >= threshold


async def search_documents(
    deps: AgentDependencies,
    query: str,
    match_count: int | None = None,
    search_type: SearchType = "auto",
) -> list[SearchResult]:
    """Retrieve the most relevant chunks for a query.

    - "auto" (default): keyword search first; if its best reranked chunk scores below
      `relevance_threshold`, fall back to semantic search.
    - "keyword" / "semantic": run only that search (useful for comparison).

    Every search fetches `retrieval_candidates` chunks, then the reranker keeps the
    best `match_count`.

    Args:
        deps: Agent dependencies (settings, embedder, store).
        query: The search text.
        match_count: Number of results to return (default from settings).
        search_type: "auto", "keyword" or "semantic".

    Returns:
        Results ordered from most to least relevant.
    """
    settings = deps.settings
    match_count = min(match_count or settings.default_match_count, settings.max_match_count)
    top_k = max(settings.retrieval_candidates, match_count)

    method: Method
    if search_type in ("auto", "keyword"):
        method = "keyword"
        candidates = await keyword_search(deps, query, top_k)
        ranked = await deps.store.rerank(query, candidates, top_n=match_count)

        if search_type == "auto" and not is_relevant(ranked, settings.relevance_threshold):
            best = f"{ranked[0].score:.2f}" if ranked else "none"
            logger.info("keyword best score %s < threshold, falling back to semantic", best)
            method = "semantic"
    else:
        method = "semantic"

    if method == "semantic":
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
