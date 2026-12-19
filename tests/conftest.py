"""Shared fixtures. Every test runs offline: Gemini and Pinecone are replaced by fakes."""

from pathlib import Path

import pytest

from src.dependencies import AgentDependencies
from src.settings import Settings
from src.vector_store import Match

DOCUMENTS_DIR = Path(__file__).resolve().parent.parent / "documents"


@pytest.fixture
def settings() -> Settings:
    """Settings with dummy keys, ignoring any real .env file."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        gemini_api_key="test-gemini-key",
        database_url="postgresql://test:test@localhost:5432/test",
    )


class FakeEmbedder:
    """Returns a fixed vector and records the queries it saw."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    async def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [0.1, 0.2, 0.3]


class FakeStore:
    """In-memory stand-in for PostgresStore.

    Semantic search returns chunks 0, 1, 2, ... (best first); keyword search returns
    the same chunks in REVERSE order (29, 28, ...), so tests can tell them apart.
    """

    def __init__(self, matches: list[Match]) -> None:
        self.matches = matches
        self.dense_top_k: int | None = None
        self.keyword_queries: list[tuple[str, int]] = []

    async def query_dense(self, vector: list[float], top_k: int) -> list[Match]:
        self.dense_top_k = top_k
        return self.matches[:top_k]

    async def query_keyword(self, query: str, top_k: int) -> list[Match]:
        self.keyword_queries.append((query, top_k))
        return list(reversed(self.matches))[:top_k]


def make_match(i: int) -> Match:
    return Match(
        id=f"doc#{i:04d}",
        score=1.0 - i / 100,
        metadata={"title": f"Doc {i}", "source": f"doc{i}.md", "text": f"chunk text {i}"},
    )


@pytest.fixture
def fake_store() -> FakeStore:
    return FakeStore([make_match(i) for i in range(30)])


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def deps(
    settings: Settings, fake_embedder: FakeEmbedder, fake_store: FakeStore
) -> AgentDependencies:
    return AgentDependencies(
        settings=settings,
        embedder=fake_embedder,  # type: ignore[arg-type]
        store=fake_store,  # type: ignore[arg-type]
    )
