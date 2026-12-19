"""Gemini embeddings for documents and queries.

Key idea: documents and queries are embedded *differently*. Retrieval models work
best when they know whether a text is something to be found (a document) or
something doing the finding (a query).

- `gemini-embedding-2` takes that hint as a text prefix inside the input.
- `gemini-embedding-001` takes it as a `task_type` config field instead.

Both variants are supported below so students can compare them.
"""

import asyncio
import logging

from google import genai
from google.genai import errors, types

logger = logging.getLogger(__name__)

# Models that use the older `task_type` field instead of text prefixes.
_TASK_TYPE_MODELS = ("gemini-embedding-001", "text-embedding-004")

_MAX_RETRIES = 5


class GeminiEmbedder:
    """Turns text into vectors using the Gemini embeddings API."""

    def __init__(self, client: genai.Client, model: str, dimension: int, batch_size: int = 50):
        """Create an embedder.

        Args:
            client: google-genai client.
            model: Embedding model id, e.g. "gemini-embedding-2".
            dimension: Output vector size (must match the database column).
            batch_size: Number of texts sent per API request.
        """
        self.client = client
        self.model = model
        self.dimension = dimension
        self.batch_size = batch_size
        self._uses_task_type = model.startswith(_TASK_TYPE_MODELS)

    # ------------------------------------------------------------------ public API

    async def embed_query(self, query: str) -> list[float]:
        """Embed a user's search query.

        Args:
            query: The question or search text.

        Returns:
            One embedding vector.
        """
        if self._uses_task_type:
            vectors = await self._embed([query], task_type="RETRIEVAL_QUERY")
        else:
            vectors = await self._embed([f"task: search result | query: {query}"])
        return vectors[0]

    async def embed_documents(self, texts: list[str], titles: list[str]) -> list[list[float]]:
        """Embed document chunks, in batches.

        Args:
            texts: Chunk texts.
            titles: Title of the source document for each chunk (same length as texts).

        Returns:
            One embedding per input text, in the same order.
        """
        if len(texts) != len(titles):
            raise ValueError("texts and titles must have the same length")

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch_texts = texts[start : start + self.batch_size]
            batch_titles = titles[start : start + self.batch_size]
            if self._uses_task_type:
                vectors += await self._embed(batch_texts, task_type="RETRIEVAL_DOCUMENT")
            else:
                prefixed = [
                    f"title: {title or 'none'} | text: {text}"
                    for text, title in zip(batch_texts, batch_titles, strict=True)
                ]
                vectors += await self._embed(prefixed)
        return vectors

    # ------------------------------------------------------------------ internals

    async def _embed(self, texts: list[str], task_type: str | None = None) -> list[list[float]]:
        """Call the API once for a batch, retrying on rate limits.

        Each text is wrapped in its own `Content` object. This matters: passing a
        plain list of strings to gemini-embedding-2 returns ONE aggregated
        embedding for all of them, not one per string.
        """
        contents = [types.Content(parts=[types.Part(text=t)]) for t in texts]
        config = types.EmbedContentConfig(
            output_dimensionality=self.dimension,
            task_type=task_type,
        )

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = await self.client.aio.models.embed_content(
                    model=self.model, contents=contents, config=config
                )
                break
            except errors.APIError as e:
                if e.code == 429 and attempt < _MAX_RETRIES:
                    wait = 2**attempt
                    logger.warning("Gemini rate limit hit, retrying in %ss", wait)
                    await asyncio.sleep(wait)
                    continue
                raise

        embeddings = response.embeddings or []
        if len(embeddings) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(embeddings)}")
        return [list(e.values or []) for e in embeddings]
