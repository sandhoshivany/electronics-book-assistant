"""Configurable LLM client wrapper (Google Gemini via google-genai)."""

from __future__ import annotations

from typing import Protocol

from google import genai
from google.genai import types

from src.config import get_settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


class LLMError(RuntimeError):
    """Raised when an LLM provider call fails or is misconfigured."""


class BaseLLMClient(Protocol):
    """Protocol for configurable LLM providers."""

    def generate(
        self,
        user_prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> str:
        """Generate a text response from the LLM."""
        ...


class GeminiLLMClient:
    """Google Gemini API client using the official google-genai SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.gemini_api_key
        self.model_name = model_name or settings.gemini_model
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise LLMError(
                "GEMINI_API_KEY is not configured. Please set it in your .env file."
            )
        self._client = genai.Client(api_key=self.api_key)

    def generate(
        self,
        user_prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> str:
        """Send a prompt to Gemini and return the text output."""
        try:
            config = types.GenerateContentConfig(
                system_instruction=system_prompt if system_prompt else None,
                temperature=temperature,
            )
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=config,
            )
            text = getattr(response, "text", None)
            if not text or not str(text).strip():
                raise LLMError("LLM returned an empty response.")
            return str(text).strip()
        except LLMError:
            raise
        except Exception as exc:
            logger.error("Gemini API call failed: %s", exc)
            raise LLMError(f"LLM API request failed: {exc}") from exc


def get_llm_client() -> BaseLLMClient:
    """Instantiate the configured LLM client."""
    settings = get_settings()
    provider = settings.llm_provider.strip().lower()
    if provider == "gemini":
        return GeminiLLMClient()
    raise LLMError(f"Unsupported LLM_PROVIDER: {provider!r}")
