"""Dependencies that the agent's tools need at runtime.

Pydantic AI passes this object to every tool as `ctx.deps`. We create it ONCE when
the CLI starts (not on every tool call), so connections are reused.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from src.embeddings import GeminiEmbedder
from src.providers import get_genai_client
from src.settings import Settings, get_settings
from src.vector_store import PostgresStore


@dataclass
class AgentDependencies:
    """Everything a search tool needs: config, an embedder and the database store."""

    settings: Settings
    embedder: GeminiEmbedder
    store: PostgresStore


@asynccontextmanager
async def create_dependencies(settings: Settings | None = None) -> AsyncIterator[AgentDependencies]:
    """Open connections, yield the dependencies, and always close them afterwards.

    Args:
        settings: Optional settings override (defaults to `.env`).

    Yields:
        Ready-to-use AgentDependencies.
    """
    settings = settings or get_settings()
    embedder = GeminiEmbedder(
        client=get_genai_client(settings),
        model=settings.embedding_model,
        dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
    )
    async with PostgresStore(settings) as store:
        yield AgentDependencies(settings=settings, embedder=embedder, store=store)
