"""Check that `.env` is valid and both APIs are reachable.

Run with:  uv run python -m src.check_config
"""

import asyncio

from pinecone import PineconeAsyncio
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
    console.print(f"  ✓ PINECONE_API_KEY {mask(settings.pinecone_api_key)}")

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

    console.print("[bold]3. Pinecone[/bold]")
    async with PineconeAsyncio(api_key=settings.pinecone_api_key) as pc:
        try:
            for name in (settings.pinecone_index_name, settings.pinecone_sparse_index_name):
                exists = await pc.has_index(name)
                state = "exists" if exists else "not created yet (ingestion will create it)"
                console.print(f"  ✓ Index '{name}' {state}")
        except Exception as e:
            ok = False
            console.print(f"  [red]✗ {e}[/red]")
        try:
            response = await pc.inference.embed(
                model=settings.sparse_model,
                inputs=["hello world"],
                parameters={"input_type": "query", "truncate": "END"},
            )
            n = len(response.data[0].sparse_indices)
            console.print(f"  ✓ Sparse model {settings.sparse_model}: {n} non-zero terms")
        except Exception as e:
            ok = False
            console.print(f"  [red]✗ Sparse model {settings.sparse_model}: {e}[/red]")

    console.print(
        "\n[bold green]ALL CHECKS PASSED[/bold green]"
        if ok
        else "\n[bold red]SOME CHECKS FAILED[/bold red]"
    )
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(check()) else 1)
