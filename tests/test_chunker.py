"""Docling conversion + HybridChunker on the sample documents (runs fully offline)."""

import pytest

from src.ingestion.chunker import DocumentChunker, convert_file, create_converter
from tests.conftest import DOCUMENTS_DIR


@pytest.fixture(scope="module")
def converter():
    return create_converter()


def test_markdown_keeps_headings(converter) -> None:
    document = convert_file(converter, DOCUMENTS_DIR / "team-handbook.md")
    chunks = DocumentChunker(max_tokens=256).chunk(document)

    assert len(chunks) > 1
    assert any(c.headings for c in chunks), "markdown headings should be preserved"
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_pdf_is_parsed_without_ml_models(converter) -> None:
    document = convert_file(converter, DOCUMENTS_DIR / "q4-2024-business-review.pdf")
    chunks = DocumentChunker(max_tokens=512).chunk(document)

    assert chunks
    assert "revenue" in " ".join(c.text for c in chunks).lower()


@pytest.mark.parametrize("max_tokens", [128, 512])
def test_chunks_respect_token_limit(converter, max_tokens: int) -> None:
    document = convert_file(converter, DOCUMENTS_DIR / "implementation-playbook.md")
    chunks = DocumentChunker(max_tokens=max_tokens).chunk(document)

    # contextualize() adds heading text, so allow a small margin over the limit
    assert all(c.token_count <= max_tokens + 64 for c in chunks)


def test_no_torch_installed() -> None:
    """The whole point of this setup: no PyTorch in the environment."""
    import importlib.util

    assert importlib.util.find_spec("torch") is None
