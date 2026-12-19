"""Quản lý In-memory history: user task, assistant action, tool observation và final answer."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from llm import LLMMessage

if TYPE_CHECKING:
    from agent import AgentAction

MemoryKind = Literal[
    "user_task",
    "assistant_action",
    "observation",
    "error",
    "final_answer",
]


class MemoryEntry(BaseModel):
    """Một bản ghi có cấu trúc trong bộ nhớ in-memory của NOVA."""

    kind: MemoryKind
    content: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Memory:
    """Bộ nhớ in-memory lưu lịch sử phiên làm việc và chuyển đổi sang context cho LLM."""

    def __init__(self) -> None:
        self._entries: list[MemoryEntry] = []

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        """Xóa toàn bộ lịch sử trong bộ nhớ."""
        self._entries.clear()

    def get_entries(self) -> list[MemoryEntry]:
        """Trả về bản sao danh sách các bản ghi để tránh sửa trực tiếp trạng thái nội bộ."""
        return list(self._entries)

    def add_user_task(self, task: str) -> MemoryEntry:
        """Lưu yêu cầu ban đầu từ người dùng."""
        cleaned = task.strip()
        if not cleaned:
            raise ValueError("User task must not be empty.")

        entry = MemoryEntry(kind="user_task", content=cleaned)
        self._entries.append(entry)
        return entry

    def add_action(self, action: AgentAction) -> MemoryEntry:
        """Lưu quyết định AgentAction của LLM dưới dạng JSON chuẩn."""
        entry = MemoryEntry(
            kind="assistant_action",
            content=action.model_dump_json(),
            metadata={
                "action_type": action.action_type,
                "tool_name": action.tool_name,
            },
        )
        self._entries.append(entry)
        return entry

    def add_observation(self, tool_name: str, result: str) -> MemoryEntry:
        """Lưu kết quả quan sát trả về sau khi thực thi tool."""
        cleaned_name = tool_name.strip()
        if not cleaned_name:
            raise ValueError("tool_name must not be empty.")

        cleaned_result = result.strip() if result and result.strip() else "(empty output)"
        formatted = f"[OBSERVATION] Tool '{cleaned_name}' returned:\n{cleaned_result}"
        entry = MemoryEntry(
            kind="observation",
            content=formatted,
            metadata={"tool_name": cleaned_name},
        )
        self._entries.append(entry)
        return entry

    def add_error(
        self,
        message: str,
        *,
        source: str = "system",
        tool_name: str | None = None,
    ) -> MemoryEntry:
        """Lưu thông báo lỗi (JSON sai, tool lỗi, sai tham số...) để LLM tự điều chỉnh."""
        cleaned_msg = message.strip()
        if not cleaned_msg:
            raise ValueError("Error message must not be empty.")

        cleaned_source = source.strip() or "system"
        prefix = f"[ERROR] ({cleaned_source})"
        if tool_name and tool_name.strip():
            prefix += f" [tool={tool_name.strip()}]"

        formatted = (
            f"{prefix} {cleaned_msg}\n"
            "Please review this error and respond with a valid JSON action."
        )
        entry = MemoryEntry(
            kind="error",
            content=formatted,
            metadata={
                "source": cleaned_source,
                "tool_name": tool_name.strip() if tool_name else None,
            },
        )
        self._entries.append(entry)
        return entry

    def add_final_answer(self, answer: str) -> MemoryEntry:
        """Lưu câu trả lời cuối cùng của Agent cho mục đích tra cứu/hiển thị."""
        cleaned = answer.strip()
        if not cleaned:
            raise ValueError("Final answer must not be empty.")

        entry = MemoryEntry(kind="final_answer", content=cleaned)
        self._entries.append(entry)
        return entry

    def to_llm_messages(self) -> list[LLMMessage]:
        """Chuyển lịch sử có cấu trúc thành danh sách LLMMessage luân phiên role user/model.

        - `final_answer` đứng ngay sau `assistant_action(final_answer)` sẽ được bỏ qua khi tạo
          context để tránh lặp thông tin cho LLM (nhưng vẫn giữ nguyên trong `get_entries()`).
        - Các message liên tiếp cùng role (ví dụ `user_task` + `error` khi parse JSON thất bại)
          sẽ được gộp lại để đảm bảo tương thích với Gemini multi-turn API.
        """
        raw_messages: list[tuple[Literal["user", "model"], str]] = []

        for idx, entry in enumerate(self._entries):
            if entry.kind == "final_answer":
                if idx > 0:
                    prev = self._entries[idx - 1]
                    if (
                        prev.kind == "assistant_action"
                        and prev.metadata.get("action_type") == "final_answer"
                    ):
                        continue
                role: Literal["user", "model"] = "model"
            elif entry.kind == "assistant_action":
                role = "model"
            else:
                role = "user"

            raw_messages.append((role, entry.content))

        merged: list[LLMMessage] = []
        for role, content in raw_messages:
            if merged and merged[-1].role == role:
                merged[-1] = LLMMessage(
                    role=role,
                    content=f"{merged[-1].content}\n\n{content}",
                )
            else:
                merged.append(LLMMessage(role=role, content=content))

        return merged
