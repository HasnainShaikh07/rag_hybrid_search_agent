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
        description="Vector size. Must match the database column (768 or 1536; max 2000)",
    )
    embedding_batch_size: int = Field(
        default=50, description="How many chunks to embed per Gemini API request"
    )

    # --- PostgreSQL + pgvector (e.g. Supabase) ------------------------------------------
    database_url: str = Field(
        ...,
        description="Postgres connection string, e.g. Supabase's session pooler URL "
        "postgresql://postgres.<ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres",
    )

    # --- Retrieval ------------------------------------------------------------------------
    retrieval_candidates: int = Field(
        default=20, description="How many chunks each search (keyword, semantic) fetches"
    )
    rrf_k: int = Field(
        default=60, description="Reciprocal Rank Fusion constant (60 is the standard value)"
    )
    default_match_count: int = Field(
        default=5, description="How many chunks to return after the RRF merge"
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
            "Hint: copy .env.example to .env and fill in GEMINI_API_KEY and DATABASE_URL."
        ) from e
