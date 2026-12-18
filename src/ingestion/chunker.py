"""Document conversion and chunking with Docling (CPU-only, no PyTorch).

Two steps:
1. CONVERT a file (PDF, DOCX, PPTX, XLSX, HTML, Markdown) into a `DoclingDocument`,
   Docling's structured representation (headings, paragraphs, tables, lists).
2. CHUNK that document with `HybridChunker`, which splits along the document's
   structure and then makes sure no chunk exceeds `max_tokens`.

Why no PyTorch? We install `docling-slim` with only the format extras we need,
and parse PDFs with Docling's model-free `NativePdfPipeline`. It reads the text
that is already embedded in the PDF instead of running layout/OCR neural networks.
Trade-off: scanned (image-only) PDFs produce no text, and PDF headings/tables are
not detected. Everything else (DOCX, MD, HTML, ...) keeps full structure.
"""

from dataclasses import dataclass, field
from pathlib import Path

import tiktoken
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import NativePdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.native_pdf_pipeline import NativePdfPipeline
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
from docling_core.types.doc import DoclingDocument

SUPPORTED_EXTENSIONS: dict[str, InputFormat] = {
    ".pdf": InputFormat.PDF,
    ".docx": InputFormat.DOCX,
    ".pptx": InputFormat.PPTX,
    ".xlsx": InputFormat.XLSX,
    ".html": InputFormat.HTML,
    ".htm": InputFormat.HTML,
    ".md": InputFormat.MD,
    ".markdown": InputFormat.MD,
}


@dataclass
class Chunk:
    """A piece of a document, ready to be embedded."""

    text: str
    index: int
    headings: list[str] = field(default_factory=list)
    token_count: int = 0


def create_converter() -> DocumentConverter:
    """Build a Docling converter that never loads a neural network.

    Returns:
        A DocumentConverter restricted to our supported formats.
    """
    return DocumentConverter(
        allowed_formats=list(set(SUPPORTED_EXTENSIONS.values())),
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=NativePdfPipeline,
                pipeline_options=NativePdfPipelineOptions(),
            )
        },
    )


def convert_file(converter: DocumentConverter, path: Path) -> DoclingDocument:
    """Convert one file into a DoclingDocument.

    Args:
        converter: From `create_converter()`.
        path: File to convert.

    Returns:
        The structured document.
    """
    return converter.convert(path).document


class DocumentChunker:
    """Wraps Docling's HybridChunker with a tiktoken tokenizer.

    We count tokens with tiktoken's `cl100k_base` encoding. It is not Gemini's exact
    tokenizer, but it is a close, lightweight approximation (no model download), and
    Gemini's embedding limit (8k tokens) is far above our chunk size anyway.
    """

    def __init__(self, max_tokens: int = 512):
        """Create the chunker.

        Args:
            max_tokens: Upper bound on tokens per chunk.
        """
        self.encoding = tiktoken.get_encoding("cl100k_base")
        tokenizer = OpenAITokenizer(tokenizer=self.encoding, max_tokens=max_tokens)
        self.chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)

    def chunk(self, document: DoclingDocument) -> list[Chunk]:
        """Split a document into structure-aware chunks.

        `contextualize()` prepends the chunk's heading path (e.g. "Benefits > Health")
        to its text. That context makes the embedding much more meaningful.

        Args:
            document: A converted DoclingDocument.

        Returns:
            Non-empty chunks in document order.
        """
        chunks: list[Chunk] = []
        for raw in self.chunker.chunk(dl_doc=document):
            text = self.chunker.contextualize(chunk=raw).strip()
            if not text:
                continue
            headings = list(getattr(raw.meta, "headings", None) or [])
            chunks.append(
                Chunk(
                    text=text,
                    index=len(chunks),
                    headings=headings,
                    token_count=len(self.encoding.encode(text)),
                )
            )
        return chunks
