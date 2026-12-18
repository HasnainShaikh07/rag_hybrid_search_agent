"""Ingestion pipeline: files -> Docling -> chunks -> dense + sparse vectors -> Pinecone.

Run with:
    uv run python -m src.ingestion.ingest                 # ingest ./documents
    uv run python -m src.ingestion.ingest -d my_docs      # another folder
    uv run python -m src.ingestion.ingest --clean         # wipe the namespace first
"""

import argparse
import asyncio
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

from docling.document_converter import DocumentConverter
from rich.console import Console

from src.embeddings import GeminiEmbedder
from src.ingestion.chunker import (
    SUPPORTED_EXTENSIONS,
    Chunk,
    DocumentChunker,
    convert_file,
    create_converter,
)
from src.providers import get_genai_client
from src.settings import Settings, get_settings
from src.vector_store import PineconeStore, SparseVector, VectorRecord

console = Console()
logger = logging.getLogger(__name__)

# Pinecone allows 40 KB of metadata per vector; chunk text is far below this.
_MAX_METADATA_TEXT_CHARS = 30_000


@dataclass
class IngestionResult:
    """Outcome for one file."""

    source: str
    chunks: int
    seconds: float
    error: str | None = None


def find_documents(folder: Path) -> list[Path]:
    """List supported files in a folder (recursively), sorted for stable output.

    Args:
        folder: Directory to scan.

    Returns:
        Paths of files whose extension is supported.
    """
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def make_document_id(path: Path, root: Path) -> str:
    """Create a stable, Pinecone-safe id from a file's path.

    Stable ids mean re-ingesting a file overwrites its old chunks instead of
    creating duplicates.

    Args:
        path: The file.
        root: The folder being ingested.

    Returns:
        e.g. "reports-q4-2024-business-review-pdf"
    """
    relative = path.relative_to(root).as_posix().lower()
    return re.sub(r"[^a-z0-9]+", "-", relative).strip("-")


def extract_title(path: Path, chunks: list[Chunk]) -> str:
    """Use the first heading if there is one, otherwise a cleaned-up file name."""
    for chunk in chunks:
        if chunk.headings:
            return chunk.headings[0]
    return path.stem.replace("-", " ").replace("_", " ").title()


def build_records(
    document_id: str,
    title: str,
    source: str,
    chunks: list[Chunk],
    vectors: list[list[float]],
    sparse_vectors: list[SparseVector],
) -> list[VectorRecord]:
    """Pair each chunk with its dense vector, sparse vector and metadata.

    The chunk text is stored in metadata so search results can be shown without a
    second database. Metadata values must be strings, numbers, booleans or lists
    of strings.
    """
    return [
        VectorRecord(
            id=f"{document_id}#{chunk.index:04d}",
            values=vector,
            sparse=sparse,
            metadata={
                "document_id": document_id,
                "title": title,
                "source": source,
                "chunk_index": chunk.index,
                "token_count": chunk.token_count,
                "headings": chunk.headings,
                "text": chunk.text[:_MAX_METADATA_TEXT_CHARS],
            },
        )
        for chunk, vector, sparse in zip(chunks, vectors, sparse_vectors, strict=True)
    ]


async def ingest_file(
    path: Path,
    root: Path,
    converter: DocumentConverter,
    chunker: DocumentChunker,
    embedder: GeminiEmbedder,
    store: PineconeStore,
) -> IngestionResult:
    """Convert, chunk, embed (dense + sparse) and store a single file.

    Docling is synchronous and CPU-heavy, so it runs in a worker thread
    (`asyncio.to_thread`) to avoid blocking the event loop.
    """
    start = time.perf_counter()
    source = path.relative_to(root).as_posix()
    try:
        document = await asyncio.to_thread(convert_file, converter, path)
        chunks = await asyncio.to_thread(chunker.chunk, document)
        if not chunks:
            return IngestionResult(source, 0, time.perf_counter() - start, "no text extracted")

        document_id = make_document_id(path, root)
        title = extract_title(path, chunks)
        texts = [c.text for c in chunks]
        # Dense (Gemini, meaning) and sparse (Pinecone, keywords) vectors, computed concurrently.
        vectors, sparse_vectors = await asyncio.gather(
            embedder.embed_documents(texts, [title] * len(texts)),
            store.encode_sparse(texts, input_type="passage"),
        )
        # Remove old chunks first: if the file got shorter, stale chunks would remain.
        await store.delete_document(document_id)
        await store.upsert(
            build_records(document_id, title, source, chunks, vectors, sparse_vectors)
        )
        return IngestionResult(source, len(chunks), time.perf_counter() - start)
    except Exception as e:  # one bad file must not stop the whole run
        logger.exception("Failed to ingest %s", source)
        return IngestionResult(source, 0, time.perf_counter() - start, f"{type(e).__name__}: {e}")


async def run_ingestion(folder: Path, clean: bool, settings: Settings) -> list[IngestionResult]:
    """Ingest every supported file in `folder`.

    Args:
        folder: Directory with documents.
        clean: Delete everything in the namespace before ingesting.
        settings: Application settings.

    Returns:
        One result per file.
    """
    files = find_documents(folder)
    if not files:
        console.print(f"[yellow]No supported files found in {folder}[/yellow]")
        return []

    console.print(f"Found [bold]{len(files)}[/bold] files in {folder}")
    converter = create_converter()
    chunker = DocumentChunker(max_tokens=settings.chunk_max_tokens)
    embedder = GeminiEmbedder(
        client=get_genai_client(settings),
        model=settings.embedding_model,
        dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
    )

    store = PineconeStore(settings)
    try:
        await store.connect(create_if_missing=True)
        if clean:
            console.print("[yellow]Deleting existing vectors in namespace...[/yellow]")
            await store.delete_all()

        results: list[IngestionResult] = []
        for i, path in enumerate(files, 1):
            console.print(f"[{i}/{len(files)}] {path.name} ... ", end="")
            result = await ingest_file(path, folder, converter, chunker, embedder, store)
            if result.error:
                console.print(f"[red]failed ({result.error})[/red]")
            else:
                console.print(f"[green]{result.chunks} chunks[/green] in {result.seconds:.1f}s")
            results.append(result)
        return results
    finally:
        await store.close()


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Ingest documents into Pinecone")
    parser.add_argument("-d", "--documents", default="documents", help="Folder to ingest")
    parser.add_argument("--clean", action="store_true", help="Delete existing vectors first")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    # Docling warns that no OCR engine is installed; that is intentional here.
    logging.getLogger("docling").setLevel(logging.ERROR)

    folder = Path(args.documents).resolve()
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")

    results = asyncio.run(run_ingestion(folder, args.clean, get_settings()))
    ok = [r for r in results if not r.error]
    console.print(
        f"\n[bold]Done:[/bold] {len(ok)}/{len(results)} files, "
        f"{sum(r.chunks for r in ok)} chunks stored."
    )
    console.print(
        "[dim]Note: Pinecone is eventually consistent; new vectors may take a few "
        "seconds to become searchable.[/dim]"
    )


if __name__ == "__main__":
    main()
