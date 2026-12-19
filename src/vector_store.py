"""PostgreSQL + pgvector storage: schema, writes, semantic search and keyword search.

Everything lives in two ordinary tables, so you can inspect it with plain SQL:

    documents (id, title, source, created_at)
    chunks    (id, document_id → documents, chunk_index, content, headings, token_count,
               embedding vector(768),     ← Gemini embedding, for SEMANTIC search
               fts tsvector)              ← keywords, computed by Postgres, for KEYWORD search

Keeping all database calls in this one file means the rest of the code never needs
to know which database we use (the `main` branch has a Pinecone version of this file).
Works with any Postgres that has the pgvector extension: Supabase, Neon, or Docker.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import asyncpg
from pgvector.asyncpg import register_vector

from src.settings import Settings

logger = logging.getLogger(__name__)


def schema_sql(dimension: int) -> str:
    """SQL that creates the tables and indexes (safe to run more than once).

    - `vector(N)` is the column type added by pgvector. N must equal EMBEDDING_DIMENSION.
    - The HNSW index makes nearest-neighbour search fast (pgvector can index up to
      2000 dimensions, so 3072-dim embeddings would need the `halfvec` type instead).
    - `fts` is a *generated* column: Postgres turns `content` into a list of stemmed
      keywords ("launches" -> "launch") automatically on every insert.
    - The GIN index makes keyword lookups on `fts` fast.
    """
    return f"""
    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE IF NOT EXISTS documents (
        id          TEXT PRIMARY KEY,
        title       TEXT NOT NULL,
        source      TEXT NOT NULL,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
    );

    CREATE TABLE IF NOT EXISTS chunks (
        id           TEXT PRIMARY KEY,
        document_id  TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        chunk_index  INTEGER NOT NULL,
        content      TEXT NOT NULL,
        headings     TEXT[] NOT NULL DEFAULT '{{}}',
        token_count  INTEGER NOT NULL,
        embedding    vector({dimension}) NOT NULL,
        fts          tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
    );

    CREATE INDEX IF NOT EXISTS chunks_embedding_idx
        ON chunks USING hnsw (embedding vector_cosine_ops);
    CREATE INDEX IF NOT EXISTS chunks_fts_idx
        ON chunks USING gin (fts);
    CREATE INDEX IF NOT EXISTS chunks_document_id_idx
        ON chunks (document_id);
    """


# Columns every search returns, joined with the parent document.
_RESULT_COLUMNS = """
    c.id, c.content, c.headings, c.chunk_index, d.title, d.source
"""


@dataclass
class ChunkRecord:
    """One chunk ready to be stored."""

    id: str
    chunk_index: int
    content: str
    embedding: list[float]
    token_count: int
    headings: list[str] = field(default_factory=list)


@dataclass
class Match:
    """One hit returned from a search."""

    id: str
    score: float
    metadata: dict[str, Any]


class PostgresStore:
    """Async connection pool bound to our two tables.

    Use it as an async context manager so connections are always closed:

        async with PostgresStore(settings) as store:
            await store.query_dense(vector, top_k=5)
    """

    def __init__(self, settings: Settings):
        """Create the store (no network calls yet).

        Args:
            settings: Application settings.
        """
        self.settings = settings
        self._pool: asyncpg.Pool | None = None

    async def __aenter__(self) -> "PostgresStore":
        await self.connect()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ------------------------------------------------------------------ setup

    async def connect(self, create_schema: bool = False) -> None:
        """Open a connection pool, optionally creating the tables first.

        Args:
            create_schema: Run `schema_sql()` (the ingestion script does this).

        Raises:
            RuntimeError: If the pgvector extension or the tables are missing.
        """
        # statement_cache_size=0 keeps asyncpg compatible with connection poolers
        # (Supabase's Supavisor, PgBouncer) that don't support prepared statements.
        options: dict[str, Any] = {"statement_cache_size": 0}

        conn = await asyncpg.connect(self.settings.database_url, **options)
        try:
            if create_schema:
                await conn.execute(schema_sql(self.settings.embedding_dimension))
            vector_schema = await conn.fetchval(
                "SELECT n.nspname FROM pg_type t JOIN pg_namespace n ON n.oid = t.typnamespace "
                "WHERE t.typname = 'vector'"
            )
            if vector_schema is None:
                raise RuntimeError(
                    "The pgvector extension is not enabled. Run the ingestion script, or "
                    "enable 'vector' under Database > Extensions in Supabase."
                )
            dimension = await conn.fetchval(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = to_regclass('chunks') AND attname = 'embedding'"
            )
        finally:
            await conn.close()

        if dimension is None:
            raise RuntimeError("Table 'chunks' not found. Run the ingestion script first.")
        if dimension != self.settings.embedding_dimension:
            raise RuntimeError(
                f"Column chunks.embedding has dimension {dimension}, but EMBEDDING_DIMENSION "
                f"is {self.settings.embedding_dimension}. Drop the tables (DROP TABLE chunks, "
                "documents;) and re-ingest, or change the setting so they match."
            )

        async def init(connection: asyncpg.Connection) -> None:
            # Teach asyncpg to send/receive Python lists as pgvector `vector` values.
            await register_vector(connection, schema=vector_schema)

        self._pool = await asyncpg.create_pool(
            self.settings.database_url, min_size=1, max_size=5, init=init, **options
        )

    async def close(self) -> None:
        """Close the connection pool."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("PostgresStore is not connected. Call connect() first.")
        return self._pool

    # ------------------------------------------------------------------ writes

    async def replace_document(
        self, document_id: str, title: str, source: str, chunks: list[ChunkRecord]
    ) -> None:
        """Store a document and its chunks, replacing any previous version.

        Runs in ONE transaction: if anything fails, the old version stays intact.
        Deleting the document row also deletes its old chunks (ON DELETE CASCADE).

        Args:
            document_id: Stable id derived from the file path.
            title: Document title.
            source: Relative file path.
            chunks: Chunks with their embeddings.
        """
        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute("DELETE FROM documents WHERE id = $1", document_id)
            await conn.execute(
                "INSERT INTO documents (id, title, source) VALUES ($1, $2, $3)",
                document_id,
                title,
                source,
            )
            await conn.executemany(
                """
                INSERT INTO chunks
                    (id, document_id, chunk_index, content, headings, token_count, embedding)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                """,
                [
                    (
                        c.id,
                        document_id,
                        c.chunk_index,
                        c.content,
                        c.headings,
                        c.token_count,
                        c.embedding,
                    )
                    for c in chunks
                ],
            )

    async def delete_all(self) -> None:
        """Remove every document and chunk."""
        await self.pool.execute("TRUNCATE documents, chunks")

    async def count(self) -> int:
        """Return how many chunks are stored."""
        return int(await self.pool.fetchval("SELECT count(*) FROM chunks"))

    # ------------------------------------------------------------------ reads

    async def query_dense(self, vector: list[float], top_k: int) -> list[Match]:
        """Semantic search: nearest chunks by cosine distance (`<=>` operator).

        Args:
            vector: Query embedding from Gemini.
            top_k: Number of matches to return.

        Returns:
            Matches ordered by similarity (highest first); score = 1 - cosine distance.
        """
        rows = await self.pool.fetch(
            f"""
            SELECT {_RESULT_COLUMNS}, 1 - (c.embedding <=> $1) AS score
            FROM chunks c JOIN documents d ON d.id = c.document_id
            ORDER BY c.embedding <=> $1
            LIMIT $2
            """,
            vector,
            top_k,
        )
        return [_to_match(row) for row in rows]

    async def query_keyword(self, query: str, top_k: int) -> list[Match]:
        """Keyword search with Postgres full-text search.

        `plainto_tsquery` turns the query into stemmed keywords joined by AND
        ('neuralflow' & 'revenu' & 'goal'). Requiring EVERY word is too strict for
        questions, so we swap AND (&) for OR (|): a chunk matches if it contains any
        keyword, and `ts_rank` scores chunks that contain more (and rarer) keywords higher.

        Args:
            query: The search text.
            top_k: Number of matches to return.

        Returns:
            Matches ordered by keyword rank (highest first). Empty if no keyword matches.
        """
        rows = await self.pool.fetch(
            f"""
            WITH q AS (
                SELECT replace(plainto_tsquery('english', $1)::text, ' & ', ' | ')::tsquery AS query
            )
            SELECT {_RESULT_COLUMNS}, ts_rank(c.fts, q.query) AS score
            FROM chunks c JOIN documents d ON d.id = c.document_id, q
            WHERE c.fts @@ q.query
            ORDER BY score DESC
            LIMIT $2
            """,
            query,
            top_k,
        )
        return [_to_match(row) for row in rows]


def _to_match(row: asyncpg.Record) -> Match:
    """Convert a result row into a Match (same shape the rest of the code expects)."""
    return Match(
        id=row["id"],
        score=float(row["score"]),
        metadata={
            "text": row["content"],
            "title": row["title"],
            "source": row["source"],
            "headings": list(row["headings"]),
            "chunk_index": row["chunk_index"],
        },
    )
