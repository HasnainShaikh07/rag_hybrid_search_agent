"""Retrieval logic: embed the query -> vector search -> rerank.

This is the "R" in RAG. It is a plain async function (not tied to the agent), so
it can be unit-tested and reused from scripts.
"""

import logging

from pydantic import BaseModel, Field

from src.dependencies import AgentDependencies

logger = logging.getLogger(__name__)


class SearchResult(BaseModel):
    """One retrieved chunk."""

    chunk_id: str = Field(..., description="Pinecone record id")
    document_title: str = Field(..., description="Title of the source document")
    document_source: str = Field(..., description="File path of the source document")
    content: str = Field(..., description="Chunk text")
    score: float = Field(..., description="Rerank score (0-1) or cosine similarity")
    headings: list[str] = Field(default_factory=list, description="Section headings")


async def search_documents(
    deps: AgentDependencies,
    query: str,
    match_count: int | None = None,
    use_reranker: bool = True,
) -> list[SearchResult]:
    """Two-stage retrieval: fast vector search, then precise reranking.

    Stage 1 (recall):    fetch `retrieval_candidates` chunks by cosine similarity.
    Stage 2 (precision): a cross-encoder re-scores them and we keep the best `match_count`.

    Args:
        deps: Agent dependencies (settings, embedder, store).
        query: The search text.
        match_count: Number of results to return (default from settings).
        use_reranker: Set False to see what vector search alone returns.

    Returns:
        Results ordered from most to least relevant.
    """
    settings = deps.settings
    match_count = min(match_count or settings.default_match_count, settings.max_match_count)
    candidates = max(settings.retrieval_candidates, match_count)

    query_vector = await deps.embedder.embed_query(query)
    matches = await deps.store.query(query_vector, top_k=candidates)

    if use_reranker:
        matches = await deps.store.rerank(query, matches, top_n=match_count)
    else:
        matches = matches[:match_count]

    logger.info("search query=%r returned=%d rerank=%s", query, len(matches), use_reranker)
    return [
        SearchResult(
            chunk_id=m.id,
            document_title=str(m.metadata.get("title", "Untitled")),
            document_source=str(m.metadata.get("source", "unknown")),
            content=str(m.metadata.get("text", "")),
            score=m.score,
            headings=list(m.metadata.get("headings", [])),
        )
        for m in matches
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
