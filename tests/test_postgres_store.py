"""Integration tests against a REAL Postgres with pgvector (local Docker or Supabase).

Skipped unless TEST_DATABASE_URL is set. The tables in that database are DROPPED,
so never point it at a database you care about:

    docker run -d --name rag-pg -e POSTGRES_PASSWORD=postgres -p 5432:5432 pgvector/pgvector:pg17
    TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/postgres uv run pytest -v

Gemini is not called: embeddings are small hand-made vectors (dimension 4).
"""

import os

import asyncpg
import pytest

from src.dependencies import AgentDependencies
from src.settings import Settings
from src.tools import search_documents
from src.vector_store import ChunkRecord, PostgresStore

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="TEST_DATABASE_URL not set")

DIM = 4


def chunk(doc: str, i: int, content: str, embedding: list[float]) -> ChunkRecord:
    return ChunkRecord(
        id=f"{doc}#{i:04d}", chunk_index=i, content=content, embedding=embedding, token_count=5
    )


@pytest.fixture
async def store():
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        gemini_api_key="unused",
        database_url=DATABASE_URL,
        embedding_dimension=DIM,
    )
    conn = await asyncpg.connect(DATABASE_URL, statement_cache_size=0)
    await conn.execute("DROP TABLE IF EXISTS chunks, documents")
    await conn.close()

    s = PostgresStore(settings)
    await s.connect(create_schema=True)
    await s.replace_document(
        "launch",
        "ConversePro Launch",
        "launch.md",
        [
            chunk(
                "launch", 0, "ConversePro launches in Q3 2025 for enterprise clients.", [1, 0, 0, 0]
            ),
            chunk("launch", 1, "The launch was delayed by two months.", [0.9, 0.1, 0, 0]),
        ],
    )
    await s.replace_document(
        "handbook",
        "Team Handbook",
        "handbook.md",
        [chunk("handbook", 0, "All new hires are paired with a mentor for 90 days.", [0, 0, 1, 0])],
    )
    yield s
    await s.close()


async def test_schema_and_counts(store: PostgresStore) -> None:
    assert await store.count() == 3


async def test_semantic_search_orders_by_cosine_similarity(store: PostgresStore) -> None:
    matches = await store.query_dense([1, 0, 0, 0], top_k=3)

    assert [m.id for m in matches] == ["launch#0000", "launch#0001", "handbook#0000"]
    assert matches[0].score == pytest.approx(1.0)  # identical direction
    assert matches[0].metadata["title"] == "ConversePro Launch"


async def test_keyword_search_matches_any_word_with_stemming(store: PostgresStore) -> None:
    # "launching" is stemmed to "launch", so it matches "launches" and "launch".
    matches = await store.query_keyword("When is ConversePro launching?", top_k=5)

    assert matches[0].id == "launch#0000"  # contains both "ConversePro" and "launch"
    assert {m.id for m in matches} == {"launch#0000", "launch#0001"}


async def test_keyword_search_with_no_matching_words(store: PostgresStore) -> None:
    assert await store.query_keyword("the of and", top_k=5) == []  # only stop-words
    assert await store.query_keyword("xylophone", top_k=5) == []


async def test_replace_document_removes_old_chunks(store: PostgresStore) -> None:
    await store.replace_document(
        "launch",
        "ConversePro Launch",
        "launch.md",
        [chunk("launch", 0, "Shorter now.", [1, 0, 0, 0])],
    )
    assert await store.count() == 2  # launch#0001 deleted by ON DELETE CASCADE


async def test_hybrid_search_end_to_end(store: PostgresStore, settings: Settings) -> None:
    class Embedder:
        async def embed_query(self, query: str) -> list[float]:
            return [0, 0, 1, 0]  # "means" the mentor chunk

    deps = AgentDependencies(
        settings=settings.model_copy(update={"embedding_dimension": DIM}),
        embedder=Embedder(),  # type: ignore[arg-type]
        store=store,
    )
    results = await search_documents(deps, "ConversePro mentor", match_count=3)

    ids = [r.chunk_id for r in results]
    assert set(ids) == {"launch#0000", "handbook#0000", "launch#0001"}
    assert all(r.found_by == "hybrid" for r in results)


async def test_dimension_mismatch_is_reported(store: PostgresStore) -> None:
    wrong = PostgresStore(store.settings.model_copy(update={"embedding_dimension": 768}))
    with pytest.raises(RuntimeError, match="dimension 4"):
        await wrong.connect()
