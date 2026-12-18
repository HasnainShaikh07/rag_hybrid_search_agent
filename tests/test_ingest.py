"""Pure helper functions of the ingestion pipeline."""

from pathlib import Path

from src.ingestion.chunker import Chunk
from src.ingestion.ingest import build_records, extract_title, find_documents, make_document_id
from src.vector_store import SparseVector
from tests.conftest import DOCUMENTS_DIR


def test_find_documents_only_returns_supported_files() -> None:
    files = find_documents(DOCUMENTS_DIR)
    assert files
    assert {f.suffix for f in files} <= {".md", ".pdf", ".docx", ".pptx", ".xlsx", ".html"}


def test_document_id_is_stable_and_safe() -> None:
    root = Path("/data")
    doc_id = make_document_id(Path("/data/Reports/Q4 Review.pdf"), root)
    assert doc_id == "reports-q4-review-pdf"
    assert doc_id == make_document_id(Path("/data/Reports/Q4 Review.pdf"), root)


def test_title_prefers_first_heading() -> None:
    chunks = [Chunk(text="x", index=0, headings=["Team Handbook"])]
    assert extract_title(Path("team-handbook.md"), chunks) == "Team Handbook"
    assert extract_title(Path("q4-business_review.pdf"), []) == "Q4 Business Review"


def test_build_records_ids_and_metadata() -> None:
    chunks = [Chunk(text="hello", index=0, headings=["H"], token_count=1)]
    sparse = [SparseVector(indices=[7], values=[1.0])]
    records = build_records("my-doc", "My Doc", "my-doc.md", chunks, [[0.5, 0.5]], sparse)

    assert records[0].id == "my-doc#0000"
    assert records[0].metadata["text"] == "hello"
    assert records[0].metadata["document_id"] == "my-doc"
    assert records[0].sparse.indices == [7]
