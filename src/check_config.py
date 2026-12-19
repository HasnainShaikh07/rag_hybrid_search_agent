"""Check that `.env` is valid, Gemini is reachable and the database is ready.

Run with:  uv run python -m src.check_config
"""

import asyncio
from urllib.parse import urlparse

import asyncpg
from rich.console import Console

from src.embeddings import GeminiEmbedder
from src.providers import get_genai_client
from src.settings import get_settings

console = Console()


def mask(secret: str) -> str:
    """Show only the first/last 4 characters of a secret."""
    return "***" if len(secret) < 12 else f"{secret[:4]}...{secret[-4:]}"


async def check() -> bool:
    """Run all checks and print a report.

    Returns:
        True if everything passed.
    """
    ok = True

    console.print("[bold]1. Settings[/bold]")
    try:
        settings = get_settings()
    except ValueError as e:
        console.print(f"  [red]✗ {e}[/red]")
        return False
    console.print(f"  ✓ GEMINI_API_KEY   {mask(settings.gemini_api_key)}")
    console.print(f"  ✓ DATABASE_URL     host {urlparse(settings.database_url).hostname}")

    console.print("[bold]2. Gemini[/bold]")
    client = get_genai_client(settings)
    try:
        reply = await client.aio.models.generate_content(
            model=settings.llm_model, contents="Reply with the single word: OK"
        )
        console.print(f"  ✓ LLM {settings.llm_model} replied: {(reply.text or '').strip()!r}")
    except Exception as e:
        ok = False
        console.print(f"  [red]✗ LLM {settings.llm_model}: {e}[/red]")
    try:
        embedder = GeminiEmbedder(client, settings.embedding_model, settings.embedding_dimension)
        vector = await embedder.embed_query("hello")
        console.print(f"  ✓ Embeddings {settings.embedding_model}: {len(vector)} dimensions")
    except Exception as e:
        ok = False
        console.print(f"  [red]✗ Embeddings {settings.embedding_model}: {e}[/red]")

    console.print("[bold]3. PostgreSQL[/bold]")
    try:
        conn = await asyncpg.connect(settings.database_url, statement_cache_size=0)
        try:
            version = await conn.fetchval("SHOW server_version")
            console.print(f"  ✓ Connected (PostgreSQL {version})")
            available = await conn.fetchval(
                "SELECT default_version FROM pg_available_extensions WHERE name = 'vector'"
            )
            installed = await conn.fetchval(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )
            if installed:
                console.print(f"  ✓ pgvector {installed} enabled")
            elif available:
                console.print(f"  ✓ pgvector {available} available (ingestion will enable it)")
            else:
                ok = False
                console.print("  [red]✗ pgvector is not available on this server[/red]")
            if await conn.fetchval("SELECT to_regclass('chunks') IS NOT NULL"):
                n = await conn.fetchval("SELECT count(*) FROM chunks")
                console.print(f"  ✓ Table 'chunks' exists with {n} chunks")
            else:
                console.print("  ✓ Tables not created yet (ingestion will create them)")
        finally:
            await conn.close()
    except Exception as e:
        ok = False
        console.print(f"  [red]✗ {type(e).__name__}: {e}[/red]")

    console.print(
        "\n[bold green]ALL CHECKS PASSED[/bold green]"
        if ok
        else "\n[bold red]SOME CHECKS FAILED[/bold red]"
    )
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(check()) else 1)
