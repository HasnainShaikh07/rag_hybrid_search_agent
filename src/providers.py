"""Factories for the Gemini clients used across the project."""

from google import genai
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider

from src.settings import Settings


def get_llm_model(settings: Settings) -> GoogleModel:
    """Build the Pydantic AI model object that talks to Gemini.

    Args:
        settings: Application settings.

    Returns:
        A GoogleModel configured with our API key and model name.
    """
    provider = GoogleProvider(api_key=settings.gemini_api_key)
    return GoogleModel(settings.llm_model, provider=provider)


def get_genai_client(settings: Settings) -> genai.Client:
    """Build a raw google-genai client (used for embeddings).

    Args:
        settings: Application settings.

    Returns:
        A google-genai Client. Use `client.aio` for async calls.
    """
    return genai.Client(api_key=settings.gemini_api_key)
