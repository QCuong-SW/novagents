"""Tầng giao tiếp với Google Gemini API (google-genai)."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Literal, Protocol

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
_PLACEHOLDER_KEYS = {"", "your_api_key", "your_api_key_here"}


class LLMError(RuntimeError):
    """Base exception for LLM client failures."""


class LLMConfigError(LLMError):
    """Raised when required LLM configuration (such as GEMINI_API_KEY) is missing or invalid."""


class LLMMessage(BaseModel):
    """Định dạng message chuẩn gửi tới tầng LLM."""

    role: Literal["user", "model"]
    content: str = Field(..., min_length=1)


class LLMClient(Protocol):
    """Interface tối giản cho mọi LLM backend (giúp dễ dàng inject FakeLLM khi test)."""

    def generate(
        self,
        system_prompt: str,
        messages: Sequence[LLMMessage],
        *,
        json_mode: bool = True,
    ) -> str:
        """Sinh phản hồi dạng chuỗi từ system prompt và danh sách messages."""
        ...


class GeminiLLM:
    """Client giao tiếp với Google Gemini API qua SDK google-genai."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        temperature: float = 0.2,
        load_env: bool = True,
    ) -> None:
        if load_env:
            load_dotenv()

        resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        if resolved_key.lower() in _PLACEHOLDER_KEYS:
            raise LLMConfigError(
                "Missing or placeholder GEMINI_API_KEY. "
                "Please set a valid GEMINI_API_KEY in your .env file."
            )

        resolved_model = (
            model if model is not None else os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        ).strip()
        if not resolved_model:
            resolved_model = DEFAULT_GEMINI_MODEL

        self.api_key = resolved_key
        self.model = resolved_model
        self.temperature = temperature
        self._client = genai.Client(api_key=self.api_key)

    def generate(
        self,
        system_prompt: str,
        messages: Sequence[LLMMessage],
        *,
        json_mode: bool = True,
    ) -> str:
        """Gọi Gemini generate_content với system_instruction và tùy chọn JSON mode."""
        if not messages:
            raise ValueError("messages must contain at least one LLMMessage.")

        contents = [
            types.Content(
                role=msg.role,
                parts=[types.Part.from_text(text=msg.content)],
            )
            for msg in messages
        ]

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self.temperature,
            response_mime_type="application/json" if json_mode else None,
        )

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            raise LLMError(f"Gemini API request failed: {exc}") from exc

        text = (response.text or "").strip()
        if not text:
            raise LLMError("Gemini API returned an empty text response.")

        return text
