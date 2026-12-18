"""Thin async wrapper around Pinecone: two indexes, upserts, queries, sparse encoding, reranking.

Hybrid search uses TWO Pinecone indexes, the layout Pinecone recommends:

- a **dense** index  (cosine)     holding Gemini embeddings  -> finds similar *meaning*
- a **sparse** index (dotproduct) holding keyword vectors    -> finds matching *words*

Both store the same chunk ids and metadata, so their results can be merged.
Keeping all Pinecone calls in this one file means the rest of the code never needs
to know which vector database we use.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Literal

from pinecone import NotFoundError, PineconeAsyncio, ServerlessSpec

from src.settings import Settings

logger = logging.getLogger(__name__)

# Pinecone's hosted sparse model accepts at most 96 texts per request.
_SPARSE_BATCH_SIZE = 96


@dataclass
class SparseVector:
    """A keyword vector: only the non-zero positions are stored.

    Each index is a token id from the sparse model's vocabulary, and each value is
    how important that token is for this text (similar in spirit to BM25 weights).
    """

    indices: list[int]
    values: list[float]


@dataclass
class VectorRecord:
    """One chunk ready to be stored in Pinecone (in both indexes)."""

    id: str
    values: list[float]
    sparse: SparseVector
    metadata: dict[str, Any]


@dataclass
class Match:
    """One hit returned from a Pinecone query or rerank."""

    id: str
    score: float
    metadata: dict[str, Any]


class PineconeStore:
    """Async Pinecone client bound to a dense index, a sparse index and a namespace.

    Use it as an async context manager so connections are always closed:

        async with PineconeStore(settings) as store:
            await store.query_dense(vector, top_k=5)
    """

    def __init__(self, settings: Settings):
        """Create the store (no network calls yet).

        Args:
            settings: Application settings.
        """
        self.settings = settings
        self.namespace = settings.pinecone_namespace
        self._pc = PineconeAsyncio(api_key=settings.pinecone_api_key)
        # pinecone AsyncIndex objects, created in connect()
        self._dense: Any = None
        self._sparse: Any = None

    async def __aenter__(self) -> "PineconeStore":
        await self.connect()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ------------------------------------------------------------------ setup

    async def connect(self, create_if_missing: bool = False) -> None:
        """Look up both indexes and open data-plane connections.

        Args:
            create_if_missing: Create the serverless indexes if they don't exist yet.

        Raises:
            RuntimeError: If an index is missing (and create_if_missing is False),
                or if the dense index dimension doesn't match EMBEDDING_DIMENSION.
        """
        dense_name = self.settings.pinecone_index_name
        sparse_name = self.settings.pinecone_sparse_index_name

        await self._ensure_index(dense_name, "dense", create_if_missing)
        await self._ensure_index(sparse_name, "sparse", create_if_missing)

        dense_info = await self._pc.describe_index(dense_name)
        if dense_info.dimension != self.settings.embedding_dimension:
            raise RuntimeError(
                f"Index '{dense_name}' has dimension {dense_info.dimension}, but "
                f"EMBEDDING_DIMENSION is {self.settings.embedding_dimension}. "
                "Delete the index or change the setting so they match."
            )
        sparse_info = await self._pc.describe_index(sparse_name)

        self._dense = self._pc.IndexAsyncio(host=dense_info.host)
        self._sparse = self._pc.IndexAsyncio(host=sparse_info.host)

    async def _ensure_index(
        self, name: str, kind: Literal["dense", "sparse"], create_if_missing: bool
    ) -> None:
        """Create an index if needed and wait until it is ready."""
        if await self._pc.has_index(name):
            return
        if not create_if_missing:
            raise RuntimeError(
                f"Pinecone index '{name}' not found. Run the ingestion script first."
            )

        logger.info("Creating %s Pinecone index '%s'", kind, name)
        spec = ServerlessSpec(
            cloud=self.settings.pinecone_cloud, region=self.settings.pinecone_region
        )
        if kind == "dense":
            await self._pc.create_index(
                name=name, dimension=self.settings.embedding_dimension, metric="cosine", spec=spec
            )
        else:
            # Sparse indexes have no fixed dimension and must use the dotproduct metric.
            await self._pc.create_index(
                name=name, vector_type="sparse", metric="dotproduct", spec=spec
            )

        for _ in range(60):
            if (await self._pc.describe_index(name)).status.ready:
                return
            await asyncio.sleep(2)
        raise RuntimeError(f"Index '{name}' was not ready after 2 minutes")

    async def close(self) -> None:
        """Close all open HTTP sessions."""
        for index in (self._dense, self._sparse):
            if index is not None:
                await index.close()
        self._dense = self._sparse = None
        await self._pc.close()

    # ------------------------------------------------------------------ sparse encoding

    async def encode_sparse(
        self, texts: list[str], input_type: Literal["passage", "query"]
    ) -> list[SparseVector]:
        """Turn texts into keyword (sparse) vectors with Pinecone's hosted model.

        Like Gemini embeddings, the model treats documents ("passage") and
        questions ("query") slightly differently.

        Args:
            texts: Texts to encode.
            input_type: "passage" when ingesting, "query" when searching.

        Returns:
            One SparseVector per text, in the same order.
        """
        vectors: list[SparseVector] = []
        for start in range(0, len(texts), _SPARSE_BATCH_SIZE):
            batch = texts[start : start + _SPARSE_BATCH_SIZE]
            response = await self._pc.inference.embed(
                model=self.settings.sparse_model,
                inputs=batch,
                parameters={"input_type": input_type, "truncate": "END"},
            )
            vectors += [
                SparseVector(indices=list(e.sparse_indices), values=list(e.sparse_values))
                for e in response.data
            ]
        return vectors

    # ------------------------------------------------------------------ writes

    async def upsert(self, records: list[VectorRecord]) -> None:
        """Insert or overwrite records in BOTH indexes (same id = overwrite).

        Args:
            records: Chunks with dense vector, sparse vector and metadata.
        """
        dense = [{"id": r.id, "values": r.values, "metadata": r.metadata} for r in records]
        sparse = [
            {
                "id": r.id,
                "sparse_values": {"indices": r.sparse.indices, "values": r.sparse.values},
                "metadata": r.metadata,
            }
            for r in records
            if r.sparse.indices  # a chunk with no recognisable words has no sparse vector
        ]
        options = {"namespace": self.namespace, "batch_size": 100, "show_progress": False}
        await asyncio.gather(
            self._dense.upsert(vectors=dense, **options),
            self._sparse.upsert(vectors=sparse, **options),
        )

    async def delete_document(self, document_id: str) -> None:
        """Delete every chunk belonging to one source document, from both indexes.

        Args:
            document_id: The `document_id` metadata value used at ingestion time.
        """
        for index in (self._dense, self._sparse):
            try:
                await index.delete(
                    filter={"document_id": {"$eq": document_id}}, namespace=self.namespace
                )
            except NotFoundError:
                pass  # namespace doesn't exist yet -> nothing to delete

    async def delete_all(self) -> None:
        """Remove every record in our namespace, in both indexes."""
        for index in (self._dense, self._sparse):
            try:
                await index.delete(delete_all=True, namespace=self.namespace)
            except NotFoundError:
                pass  # namespace doesn't exist yet -> already empty

    async def count(self) -> int:
        """Return how many vectors are stored in our namespace of the dense index."""
        stats = await self._dense.describe_index_stats()
        namespace = stats.namespaces.get(self.namespace)
        return int(namespace.vector_count) if namespace else 0

    # ------------------------------------------------------------------ reads

    async def query_dense(self, vector: list[float], top_k: int) -> list[Match]:
        """Semantic search: nearest neighbours by cosine similarity.

        Args:
            vector: Query embedding from Gemini.
            top_k: Number of matches to return.

        Returns:
            Matches ordered by similarity (highest first).
        """
        response = await self._dense.query(
            vector=vector, top_k=top_k, namespace=self.namespace, include_metadata=True
        )
        return _to_matches(response)

    async def query_sparse(self, vector: SparseVector, top_k: int) -> list[Match]:
        """Keyword search: chunks that share the most important words with the query.

        Args:
            vector: Sparse query vector from `encode_sparse(..., "query")`.
            top_k: Number of matches to return.

        Returns:
            Matches ordered by keyword score (highest first).
        """
        if not vector.indices:
            return []  # query contained no recognisable words
        response = await self._sparse.query(
            sparse_vector={"indices": vector.indices, "values": vector.values},
            top_k=top_k,
            namespace=self.namespace,
            include_metadata=True,
        )
        return _to_matches(response)

    async def rerank(self, query: str, matches: list[Match], top_n: int) -> list[Match]:
        """Re-score candidates with a cross-encoder hosted by Pinecone.

        A reranker reads the query and each chunk *together*, which is slower but much
        more accurate than comparing two independently computed vectors.

        Args:
            query: The user's search text.
            matches: Candidates from the search stage.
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


def _to_matches(response: Any) -> list[Match]:
    """Convert a Pinecone QueryResponse into our own Match objects."""
    return [
        Match(id=m.id, score=m.score, metadata=dict(m.metadata or {})) for m in response.matches
    ]
