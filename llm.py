"""Tầng giao tiếp với Google Gemini API (google-genai) có timeout và retry backoff."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from typing import Literal, Protocol

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
_PLACEHOLDER_KEYS = {"", "your_api_key", "your_api_key_here"}
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_RETRYABLE_EXC_NAMES = frozenset(
    {
        "TimeoutException",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ConnectError",
        "NetworkError",
        "RemoteProtocolError",
    }
)


class LLMError(RuntimeError):
    """Base exception for LLM client failures."""


class LLMConfigError(LLMError):
    """Raised when required LLM configuration (such as GEMINI_API_KEY) is missing or invalid."""


class LLMTransientError(LLMError):
    """Raised when transient LLM API/network errors persist after all retry attempts."""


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
        json_mode: bool = False,
    ) -> str:
        """Sinh phản hồi dạng chuỗi từ system prompt và danh sách messages."""
        ...


def _extract_status_code(exc: Exception) -> int | None:
    """Trích xuất HTTP status code từ SDK exception (nếu có)."""
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def _is_retryable_exception(exc: Exception) -> bool:
    """Phân loại lỗi tạm thời (nên retry) so với lỗi cố định (fail-fast).

    - Retry: 408, 429 (rate limit), 500, 502, 503, 504 và lỗi kết nối/timeout mạng.
    - Fail-fast: 400, 401, 403 (sai API key), 404 (sai model) và lỗi logic.
    """
    status_code = _extract_status_code(exc)
    if status_code is not None:
        return status_code in RETRYABLE_STATUS_CODES

    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True

    return type(exc).__name__ in _RETRYABLE_EXC_NAMES


class GeminiLLM:
    """Client giao tiếp với Google Gemini API qua SDK google-genai."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        temperature: float = 0.2,
        request_timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        load_env: bool = True,
    ) -> None:
        if request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be positive.")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative.")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be non-negative.")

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
        self.request_timeout_seconds = request_timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self._sleep = sleep_fn

        timeout_ms = max(1, int(request_timeout_seconds * 1000))
        self._client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def generate(
        self,
        system_prompt: str,
        messages: Sequence[LLMMessage],
        *,
        json_mode: bool = False,
    ) -> str:
        """Gọi Gemini generate_content với timeout và exponential backoff retry cho lỗi tạm thời."""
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

        total_attempts = self.max_retries + 1
        last_exc: Exception | None = None

        for attempt in range(total_attempts):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                if _is_retryable_exception(exc):
                    if attempt < self.max_retries:
                        delay = self.retry_backoff_seconds * (2**attempt)
                        if delay > 0:
                            self._sleep(delay)
                        continue
                    raise LLMTransientError(
                        f"Gemini API failed after {total_attempts} attempt(s): {exc}"
                    ) from exc

                raise LLMError(f"Gemini API request failed: {exc}") from exc

            text = (response.text or "").strip()
            if not text:
                finish_reason = None
                if getattr(response, "candidates", None):
                    finish_reason = getattr(response.candidates[0], "finish_reason", None)
                detail = f" (finish_reason={finish_reason})" if finish_reason else ""
                empty_exc = LLMTransientError(
                    f"Gemini API returned an empty text response{detail}."
                )
                last_exc = empty_exc
                if attempt < self.max_retries:
                    delay = self.retry_backoff_seconds * (2**attempt)
                    if delay > 0:
                        self._sleep(delay)
                    continue
                raise empty_exc
            return text

        raise LLMTransientError(
            f"Gemini API failed after {total_attempts} attempt(s): {last_exc}"
        ) from last_exc
