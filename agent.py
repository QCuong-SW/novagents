"""Agent Controller, AgentAction schema và vòng lặp Agent Loop cốt lõi.

Stage 1: Định nghĩa Data Contract (AgentAction) và bộ parse/validate output từ LLM.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class ActionParseError(ValueError):
    """Raised when raw LLM output cannot be parsed into a valid AgentAction."""


class AgentAction(BaseModel):
    """Cấu trúc hành động thống nhất mà LLM trả về ở mỗi bước suy luận."""

    thought: str = Field(
        ...,
        min_length=1,
        description="Suy luận ngắn gọn từng bước trước khi chọn hành động.",
    )
    action_type: Literal["tool_call", "final_answer"] = Field(
        ...,
        description="Loại hành động: gọi tool hoặc trả câu trả lời cuối cùng.",
    )
    tool_name: str | None = Field(
        default=None,
        description="Tên tool cần gọi (bắt buộc khi action_type='tool_call').",
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Tham số truyền vào tool dưới dạng JSON object.",
    )
    answer: str | None = Field(
        default=None,
        description="Câu trả lời cuối cùng cho người dùng (bắt buộc khi action_type='final_answer').",
    )

    @model_validator(mode="after")
    def validate_action_consistency(self) -> AgentAction:
        """Đảm bảo tính nhất quán giữa action_type và các trường đi kèm."""
        self.thought = self.thought.strip()
        if not self.thought:
            raise ValueError("Field 'thought' must not be empty.")

        if isinstance(self.tool_name, str):
            self.tool_name = self.tool_name.strip() or None

        if isinstance(self.answer, str):
            self.answer = self.answer.strip() or None

        if self.action_type == "tool_call":
            if self.tool_name is None:
                raise ValueError(
                    "Field 'tool_name' is required when action_type is 'tool_call'."
                )
            if self.answer is not None:
                raise ValueError(
                    "Field 'answer' must be null when action_type is 'tool_call'."
                )
        elif self.action_type == "final_answer":
            if self.answer is None:
                raise ValueError(
                    "Field 'answer' is required when action_type is 'final_answer'."
                )
            if self.tool_name is not None:
                raise ValueError(
                    "Field 'tool_name' must be null when action_type is 'final_answer'."
                )

        return self


def _strip_code_fences(raw_text: str) -> str:
    """Loại bỏ markdown code fence (```json ... ```) nếu LLM vô tình bọc quanh JSON."""
    match = _CODE_FENCE_RE.match(raw_text)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def parse_agent_action(raw_text: str) -> AgentAction:
    """Parse chuỗi JSON thô từ LLM thành AgentAction đã được Pydantic validate."""
    if not raw_text or not raw_text.strip():
        raise ActionParseError("Empty response received from LLM.")

    cleaned = _strip_code_fences(raw_text)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ActionParseError(f"Invalid JSON from LLM: {exc.msg}") from exc

    if not isinstance(payload, dict):
        raise ActionParseError(
            f"Expected a JSON object for AgentAction, got {type(payload).__name__}."
        )

    try:
        return AgentAction.model_validate(payload)
    except ValidationError as exc:
        raise ActionParseError(f"AgentAction validation failed: {exc}") from exc
