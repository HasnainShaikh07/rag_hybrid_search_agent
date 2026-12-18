# CLAUDE.md

Teaching repo: an agentic RAG system built on **Google Gemini** (LLM + embeddings), **Pinecone** (vector DB + hosted reranker), **Docling** (CPU-only conversion/chunking) and **Pydantic AI**. README.md is the student-facing explanation, so keep it in sync with code changes.

## Commands

```bash
uv sync                                    # install (no PyTorch: keep it that way)
uv run python -m src.check_config          # verify .env + API connectivity
uv run python -m src.ingestion.ingest      # ingest ./documents (add --clean to wipe namespace)
uv run python -m src.cli                   # chat
uv run pytest                              # offline tests: no API keys required
uv run ruff check src tests && uv run ruff format src tests
```

## Architecture

`src/settings.py` (all config) → `src/providers.py` (Gemini clients) → `src/embeddings.py` (GeminiEmbedder) + `src/vector_store.py` (PineconeStore: the only file that imports `pinecone`) → `src/tools.py` (`search_documents`: embed → `query` top `RETRIEVAL_CANDIDATES` → `rerank` to `match_count`) → `src/agent.py` (one tool, `search_knowledge_base`) → `src/cli.py`.

Ingestion: `src/ingestion/chunker.py` (Docling converter + HybridChunker) → `src/ingestion/ingest.py` (embed + upsert).

## Invariants: don't break these

- **No PyTorch / transformers / onnx.** Use `docling-slim` with explicit `format-*` extras, never the `docling` meta-package. PDFs use `NativePdfPipeline` (model-free). `tests/test_chunker.py::test_no_torch_installed` guards this.
- **Chunk text lives in Pinecone metadata** (`text` field). There is no second database. Keep metadata values to str/number/bool/list[str] and under 40 KB.
- **Vector ids are `{document_id}#{chunk_index:04d}`** with `document_id` derived from the file path. Re-ingesting a file deletes its old chunks by `document_id` filter, then upserts.
- **`EMBEDDING_DIMENSION` must equal the index dimension.** `PineconeStore.connect()` fails loudly on mismatch.
- **Embedding inputs:** `gemini-embedding-2` has no `task_type`. Queries use the prefix `task: search result | query: …` and documents use `title: … | text: …`. Each text must be its own `types.Content`, because a plain list of strings is aggregated into a single embedding.
- **Dependencies are created once per process** (`create_dependencies()` context manager) and passed as `deps`. Tools must not open their own connections.
- Tests must stay offline: use the fakes in `tests/conftest.py` and Pydantic AI's `TestModel`.
