"""GeminiEmbedder request formatting, batching and retries (Gemini API is faked)."""

from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors

from src.embeddings import GeminiEmbedder


class FakeModels:
    def __init__(self, fail_times: int = 0) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_times = fail_times

    async def embed_content(self, *, model: str, contents: list, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.fail_times:
            self.fail_times -= 1
            raise errors.APIError(429, {"error": {"message": "rate limited"}})
        vector = SimpleNamespace(values=[0.0] * config.output_dimensionality)
        return SimpleNamespace(embeddings=[vector] * len(contents))


def make_embedder(model: str = "gemini-embedding-2", fail_times: int = 0, batch_size: int = 2):
    models = FakeModels(fail_times)
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return GeminiEmbedder(client, model, dimension=8, batch_size=batch_size), models  # type: ignore[arg-type]


def texts_sent(call: dict[str, Any]) -> list[str]:
    return [c.parts[0].text for c in call["contents"]]


async def test_query_uses_search_prefix() -> None:
    embedder, models = make_embedder()
    vector = await embedder.embed_query("revenue goal")

    assert len(vector) == 8
    assert texts_sent(models.calls[0]) == ["task: search result | query: revenue goal"]
    assert models.calls[0]["config"].task_type is None


async def test_documents_are_batched_with_title_prefix() -> None:
    embedder, models = make_embedder(batch_size=2)
    vectors = await embedder.embed_documents(["a", "b", "c"], ["T", "T", ""])

    assert len(vectors) == 3
    assert len(models.calls) == 2  # 2 + 1
    assert texts_sent(models.calls[0]) == ["title: T | text: a", "title: T | text: b"]
    assert texts_sent(models.calls[1]) == ["title: none | text: c"]


async def test_legacy_model_uses_task_type() -> None:
    embedder, models = make_embedder(model="gemini-embedding-001")
    await embedder.embed_query("hi")

    assert models.calls[0]["config"].task_type == "RETRIEVAL_QUERY"
    assert texts_sent(models.calls[0]) == ["hi"]


async def test_retries_on_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("src.embeddings.asyncio.sleep", no_sleep)
    embedder, models = make_embedder(fail_times=2)
    await embedder.embed_query("x")
    assert len(models.calls) == 3
