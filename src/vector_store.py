"""Thin async wrapper around Pinecone: index setup, upserts, queries and reranking.

Keeping all Pinecone calls in one file means the rest of the code never needs to
know which vector database we use.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from pinecone import NotFoundError, PineconeAsyncio, ServerlessSpec

from src.settings import Settings

logger = logging.getLogger(__name__)


@dataclass
class VectorRecord:
    """One chunk ready to be stored in Pinecone."""

    id: str
    values: list[float]
    metadata: dict[str, Any]


@dataclass
class Match:
    """One hit returned from a Pinecone query or rerank."""

    id: str
    score: float
    metadata: dict[str, Any]


class PineconeStore:
    """Async Pinecone client bound to a single index + namespace.

    Use it as an async context manager so connections are always closed:

        async with PineconeStore(settings) as store:
            await store.query(vector, top_k=5)
    """

    def __init__(self, settings: Settings):
        """Create the store (no network calls yet).

        Args:
            settings: Application settings.
        """
        self.settings = settings
        self.namespace = settings.pinecone_namespace
        self._pc = PineconeAsyncio(api_key=settings.pinecone_api_key)
        self._index: Any = None  # pinecone AsyncIndex, created in connect()

    async def __aenter__(self) -> "PineconeStore":
        await self.connect()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def connect(self, create_if_missing: bool = False) -> None:
        """Look up the index host and open a data-plane connection.

        Args:
            create_if_missing: Create a serverless index if it doesn't exist yet.

        Raises:
            RuntimeError: If the index does not exist and create_if_missing is False.
        """
        name = self.settings.pinecone_index_name
        if not await self._pc.has_index(name):
            if not create_if_missing:
                raise RuntimeError(
                    f"Pinecone index '{name}' not found. Run the ingestion script first."
                )
            await self._create_index(name)

        description = await self._pc.describe_index(name)
        if description.dimension != self.settings.embedding_dimension:
            raise RuntimeError(
                f"Index '{name}' has dimension {description.dimension}, but "
                f"EMBEDDING_DIMENSION is {self.settings.embedding_dimension}. "
                "Delete the index or change the setting so they match."
            )
        self._index = self._pc.IndexAsyncio(host=description.host)

    async def _create_index(self, name: str) -> None:
        """Create a serverless dense index and wait until it is ready."""
        logger.info("Creating Pinecone index '%s'", name)
        await self._pc.create_index(
            name=name,
            dimension=self.settings.embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=self.settings.pinecone_cloud, region=self.settings.pinecone_region
            ),
        )
        for _ in range(60):
            description = await self._pc.describe_index(name)
            if description.status.ready:
                return
            await asyncio.sleep(2)
        raise RuntimeError(f"Index '{name}' was not ready after 2 minutes")

    async def close(self) -> None:
        """Close all open HTTP sessions."""
        if self._index is not None:
            await self._index.close()
            self._index = None
        await self._pc.close()

    # ------------------------------------------------------------------ writes

    async def upsert(self, records: list[VectorRecord]) -> None:
        """Insert or overwrite records (same id = overwrite).

        Args:
            records: Vectors with metadata.
        """
        vectors = [{"id": r.id, "values": r.values, "metadata": r.metadata} for r in records]
        await self._index.upsert(
            vectors=vectors, namespace=self.namespace, batch_size=100, show_progress=False
        )

    async def delete_document(self, document_id: str) -> None:
        """Delete every chunk belonging to one source document.

        Args:
            document_id: The `document_id` metadata value used at ingestion time.
        """
        try:
            await self._index.delete(
                filter={"document_id": {"$eq": document_id}}, namespace=self.namespace
            )
        except NotFoundError:
            pass  # namespace doesn't exist yet -> nothing to delete

    async def delete_all(self) -> None:
        """Remove every record in our namespace."""
        try:
            await self._index.delete(delete_all=True, namespace=self.namespace)
        except NotFoundError:
            pass  # namespace doesn't exist yet -> already empty

    async def count(self) -> int:
        """Return how many vectors are stored in our namespace."""
        stats = await self._index.describe_index_stats()
        namespace = stats.namespaces.get(self.namespace)
        return int(namespace.vector_count) if namespace else 0

    # ------------------------------------------------------------------ reads

    async def query(self, vector: list[float], top_k: int) -> list[Match]:
        """Stage 1 retrieval: nearest neighbours by cosine similarity.

        Args:
            vector: Query embedding.
            top_k: Number of matches to return.

        Returns:
            Matches ordered by similarity (highest first).
        """
        response = await self._index.query(
            vector=vector, top_k=top_k, namespace=self.namespace, include_metadata=True
        )
        return [
            Match(id=m.id, score=m.score, metadata=dict(m.metadata or {})) for m in response.matches
        ]

    async def rerank(self, query: str, matches: list[Match], top_n: int) -> list[Match]:
        """Stage 2: re-score candidates with a cross-encoder hosted by Pinecone.

        A reranker reads the query and each chunk *together*, which is slower but much
        more accurate than comparing two independently computed vectors.

        Args:
            query: The user's search text.
            matches: Candidates from `query()`.
            top_n: How many to keep.

        Returns:
            The best `top_n` matches, with `score` replaced by the rerank score (0-1).
        """
        if not matches:
            return []
        documents = [{"id": m.id, "text": m.metadata.get("text", "")} for m in matches]
        result = await self._pc.inference.rerank(
            model=self.settings.rerank_model,
            query=query,
            documents=documents,
            rank_fields=["text"],
            top_n=min(top_n, len(matches)),
            return_documents=False,
            parameters={"truncate": "END"},
        )
        return [
            Match(id=matches[r.index].id, score=r.score, metadata=matches[r.index].metadata)
            for r in result.data
        ]
