"""Application settings, loaded from environment variables / the `.env` file.

Every tunable value in the project lives here, so students can experiment by
editing `.env` instead of touching code.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for the RAG agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Google Gemini (LLM + embeddings) -------------------------------------------------
    gemini_api_key: str = Field(..., description="API key from https://aistudio.google.com")
    llm_model: str = Field(
        default="gemini-3.8-flash", description="Gemini chat model used by the agent"
    )
    embedding_model: str = Field(default="gemini-embedding-2", description="Gemini embedding model")
    embedding_dimension: int = Field(
        default=768,
        description="Vector size. Must match the Pinecone index (768, 1536 or 3072)",
    )
    embedding_batch_size: int = Field(
        default=50, description="How many chunks to embed per Gemini API request"
    )

    # --- Pinecone (vector database + hosted reranker) -------------------------------------
    pinecone_api_key: str = Field(..., description="API key from https://app.pinecone.io")
    pinecone_index_name: str = Field(
        default="rag-agent", description="Dense index (Gemini embeddings, semantic search)"
    )
    pinecone_sparse_index_name: str = Field(
        default="rag-agent-sparse", description="Sparse index (keyword search)"
    )
    pinecone_namespace: str = Field(
        default="documents", description="Namespace inside the index that holds our chunks"
    )
    pinecone_cloud: str = Field(default="aws", description="Serverless cloud (aws/gcp/azure)")
    pinecone_region: str = Field(default="us-east-1", description="Serverless region")
    sparse_model: str = Field(
        default="pinecone-sparse-english-v0", description="Pinecone-hosted keyword model"
    )
    rerank_model: str = Field(
        default="bge-reranker-v2-m3", description="Pinecone-hosted reranking model"
    )

    # --- Retrieval ------------------------------------------------------------------------
    retrieval_candidates: int = Field(
        default=20,
        description="Stage 1: how many chunks each search fetches before reranking",
    )
    rrf_k: int = Field(
        default=60, description="Reciprocal Rank Fusion constant (60 is the standard value)"
    )
    relevance_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="'fallback' mode only: keyword results are used if the best rerank "
        "score reaches this; otherwise semantic search runs",
    )
    default_match_count: int = Field(
        default=5, description="Stage 2: how many chunks to keep after reranking"
    )
    max_match_count: int = Field(default=15, description="Upper bound the agent may request")

    # --- Chunking -------------------------------------------------------------------------
    chunk_max_tokens: int = Field(default=512, description="Max tokens per chunk")


@lru_cache
def get_settings() -> Settings:
    """Load settings once per process and give a friendly error if keys are missing.

    Returns:
        The cached Settings instance.

    Raises:
        ValueError: If a required environment variable is missing.
    """
    try:
        return Settings()  # type: ignore[call-arg]  # values come from the environment
    except Exception as e:
        raise ValueError(
            f"Could not load settings: {e}\n"
            "Hint: copy .env.example to .env and fill in GEMINI_API_KEY and PINECONE_API_KEY."
        ) from e
