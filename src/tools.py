"""Retrieval logic: hybrid search (keyword + semantic) merged with RRF.

This is the "R" in RAG. It is a plain async function (not tied to the agent), so
it can be unit-tested and reused from scripts.

    question ─┬─► Postgres full-text search (keywords) ─────────────┐
              │                                                       ├─► RRF merge ─► top N
              └─► Gemini embedding ─► pgvector search (meaning) ─────┘

Like the original MongoDB version of this project, there is no reranker: the RRF
order decides the final results. (The `main` branch adds a reranker on Pinecone.)
"""

import asyncio
import logging
from typing import Literal

from pydantic import BaseModel, Field

from src.dependencies import AgentDependencies
from src.vector_store import Match

logger = logging.getLogger(__name__)

SearchType = Literal["hybrid", "keyword", "semantic"]


class SearchResult(BaseModel):
    """One retrieved chunk."""

    chunk_id: str = Field(..., description="Chunk id (primary key in the chunks table)")
    document_title: str = Field(..., description="Title of the source document")
    document_source: str = Field(..., description="File path of the source document")
    content: str = Field(..., description="Chunk text")
    score: float = Field(
        ..., description="RRF score (hybrid), cosine similarity (semantic) or ts_rank (keyword)"
    )
    found_by: SearchType = Field(..., description="Which search produced this chunk")
    headings: list[str] = Field(default_factory=list, description="Section headings")


# ----------------------------------------------------------------------------- searches


async def keyword_search(deps: AgentDependencies, query: str, top_k: int) -> list[Match]:
    """Find chunks containing the query's WORDS (Postgres full-text search)."""
    return await deps.store.query_keyword(query, top_k=top_k)


async def semantic_search(deps: AgentDependencies, query: str, top_k: int) -> list[Match]:
    """Find chunks with similar MEANING (Gemini embedding -> pgvector)."""
    vector = await deps.embedder.embed_query(query)
    return await deps.store.query_dense(vector, top_k=top_k)


def reciprocal_rank_fusion(result_lists: list[list[Match]], k: int = 60) -> list[Match]:
    """Merge several ranked lists into one using Reciprocal Rank Fusion (RRF).

    Keyword scores (ts_rank) and semantic scores (cosine similarity) are on different
    scales, so we can't just add them. RRF ignores the raw scores and uses only each
    chunk's *rank* (position) in each list:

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


# ----------------------------------------------------------------------------- entry point


async def search_documents(
    deps: AgentDependencies,
    query: str,
    match_count: int | None = None,
    search_type: SearchType = "hybrid",
) -> list[SearchResult]:
    """Retrieve the most relevant chunks for a query.

    Each search fetches `retrieval_candidates` chunks. In "hybrid" mode both searches
    run concurrently and RRF merges them; the top `match_count` of the result are
    returned.

    Args:
        deps: Agent dependencies (settings, embedder, store).
        query: The search text.
        match_count: Number of results to return (default from settings).
        search_type: "hybrid" (default), "keyword" or "semantic".

    Returns:
        Results ordered from most to least relevant.
    """
    settings = deps.settings
    match_count = min(match_count or settings.default_match_count, settings.max_match_count)
    top_k = max(settings.retrieval_candidates, match_count)

    if search_type == "hybrid":
        matches = await hybrid_search(deps, query, top_k)
    elif search_type == "keyword":
        matches = await keyword_search(deps, query, top_k)
    else:
        matches = await semantic_search(deps, query, top_k)

    final = matches[:match_count]
    logger.info("search query=%r type=%s returned=%d", query, search_type, len(final))
    return [
        SearchResult(
            chunk_id=m.id,
            document_title=str(m.metadata.get("title", "Untitled")),
            document_source=str(m.metadata.get("source", "unknown")),
            content=str(m.metadata.get("text", "")),
            score=m.score,
            found_by=search_type,
            headings=list(m.metadata.get("headings", [])),
        )
        for m in final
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
        parts.append(f"\n[{i}] Source: {r.document_title} ({r.document_source})")
        parts.append(r.content)
    return "\n".join(parts)
