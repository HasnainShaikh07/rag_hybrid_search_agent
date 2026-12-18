"""Shared fixtures. Every test runs offline: Gemini and Pinecone are replaced by fakes."""

from pathlib import Path

import pytest

from src.dependencies import AgentDependencies
from src.settings import Settings
from src.vector_store import Match, SparseVector

DOCUMENTS_DIR = Path(__file__).resolve().parent.parent / "documents"


@pytest.fixture
def settings() -> Settings:
    """Settings with dummy keys, ignoring any real .env file."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        gemini_api_key="test-gemini-key",
        pinecone_api_key="test-pinecone-key",
    )


class FakeEmbedder:
    """Returns a fixed vector and records the queries it saw."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    async def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [0.1, 0.2, 0.3]


class FakeStore:
    """In-memory stand-in for PineconeStore.

    Dense search returns chunks 0, 1, 2, ... (best first); keyword search returns
    the same chunks in REVERSE order, so tests can tell which search was used.
    Set `rerank_scores` to control the score the reranker gives on each call
    (one value per call, in order); otherwise every chunk gets 0.9.
    """

    def __init__(self, matches: list[Match]) -> None:
        self.matches = matches
        self.dense_top_k: int | None = None
        self.sparse_top_k: int | None = None
        self.sparse_inputs: list[tuple[list[str], str]] = []
        self.rerank_calls: list[tuple[str, int, int]] = []  # (query, n_candidates, top_n)
        self.rerank_scores: list[float] = []

    async def query_dense(self, vector: list[float], top_k: int) -> list[Match]:
        self.dense_top_k = top_k
        return self.matches[:top_k]

    async def encode_sparse(self, texts: list[str], input_type: str) -> list[SparseVector]:
        self.sparse_inputs.append((texts, input_type))
        return [SparseVector(indices=[1, 2], values=[0.5, 0.5]) for _ in texts]

    async def query_sparse(self, vector: SparseVector, top_k: int) -> list[Match]:
        self.sparse_top_k = top_k
        return list(reversed(self.matches))[:top_k]

    async def rerank(self, query: str, matches: list[Match], top_n: int) -> list[Match]:
        self.rerank_calls.append((query, len(matches), top_n))
        # Pretend the reranker keeps the candidate order.
        score = self.rerank_scores.pop(0) if self.rerank_scores else 0.9
        return [Match(id=m.id, score=score, metadata=m.metadata) for m in matches[:top_n]]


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
