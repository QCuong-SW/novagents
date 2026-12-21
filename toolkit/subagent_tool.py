"""SubAgentTool: cầu nối bọc một NovaAgent Con thành Tool chuẩn cho Agent Cha gọi."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from tools import PermissionLevel, Tool, ToolExecutionContext

if TYPE_CHECKING:
    from agent import NovaAgent


class SubAgentInput(BaseModel):
    """Tham số chuẩn khi Agent Cha giao việc cho một Agent Con."""

    model_config = ConfigDict(extra="forbid")

    task: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Clear, self-contained task for this sub-agent to execute.",
    )
    context: str | None = Field(
        default=None,
        max_length=4000,
        description=(
            "Optional brief context or outputs from previous steps that this sub-agent "
            "needs (the sub-agent does not see the parent's conversation history)."
        ),
    )


class SubAgentReport(BaseModel):
    """Báo cáo ngắn gọn Agent Con trả về cho Cha để cô lập ngữ cảnh (Context Isolation)."""

    agent_name: str
    completed: bool
    stop_reason: str
    summary: str
    iterations: int
    tool_calls: int

    def to_observation_text(self) -> str:
        """Định dạng báo cáo gọn sạch (tránh double-escape JSON gây nhiễu cho LLM Cha)."""
        status = "completed" if self.completed else f"stopped ({self.stop_reason})"
        return (
            f"Sub-agent '{self.agent_name}' {status} "
            f"(iterations={self.iterations}, tool_calls={self.tool_calls}).\n"
            f"Summary: {self.summary}"
        )


def _truncate_text(text: str, max_chars: int) -> str:
    """Cắt gọn chuỗi báo cáo nếu quá dài để tránh làm tràn context của Agent Cha."""
    if len(text) <= max_chars:
        return text
    suffix = "\n... [truncated]"
    keep = max(0, max_chars - len(suffix))
    return text[:keep].rstrip() + suffix


class SubAgentTool(Tool):
    """Bọc một NovaAgent Con thành Tool chuẩn trong ToolRegistry của Agent Cha.

    - Mỗi lần gọi tạo mới instance Con qua `agent_factory()` để cô lập hoàn toàn Memory.
    - Chia sẻ chung `ExecutionBudget` (chặn cycle, vượt max_depth, vượt tổng lượt gọi LLM).
    - Chuyển tiếp `on_event` lên Cha để hiển thị cây thực thi phân cấp.
    """

    input_schema = SubAgentInput
    permission = PermissionLevel.READ_ONLY
    requires_approval = False
    bypass_timeout = True

    def __init__(
        self,
        *,
        name: str,
        description: str,
        agent_factory: Callable[[], NovaAgent],
        max_summary_chars: int = 4000,
    ) -> None:
        cleaned_name = name.strip()
        cleaned_desc = description.strip()
        if not cleaned_name:
            raise ValueError("SubAgentTool name must not be empty.")
        if not cleaned_desc:
            raise ValueError("SubAgentTool description must not be empty.")
        if max_summary_chars < 100:
            raise ValueError("max_summary_chars must be at least 100.")

        self.name = cleaned_name
        self.description = cleaned_desc
        self._agent_factory = agent_factory
        self.max_summary_chars = max_summary_chars

    def execute(self, params: BaseModel) -> str:
        return self.execute_with_context(params, context=None)

    def execute_with_context(
        self,
        params: BaseModel,
        context: ToolExecutionContext | None = None,
    ) -> str:
        assert isinstance(params, SubAgentInput)

        child_task = params.task.strip()
        if params.context and params.context.strip():
            child_task = (
                f"Task:\n{child_task}\n\n"
                f"Context from parent agent:\n{params.context.strip()}"
            )

        child_agent = self._agent_factory()
        budget = context.budget if context is not None else None
        on_event = context.on_event if context is not None else None

        result = child_agent.run(
            child_task,
            reset_memory=True,
            on_event=on_event,
            budget=budget,
        )

        if result.stop_reason == "budget_exceeded":
            raise RuntimeError(result.final_answer)

        report = SubAgentReport(
            agent_name=child_agent.name,
            completed=result.completed,
            stop_reason=result.stop_reason,
            summary=_truncate_text(result.final_answer, self.max_summary_chars),
            iterations=result.iterations,
            tool_calls=result.tool_calls,
        )
        return report.to_observation_text()
