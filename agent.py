"""Agent Controller, AgentAction schema và vòng lặp Agent Loop cốt lõi."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from llm import LLMClient, LLMError
from memory import Memory
from prompts import build_system_prompt
from tools import ToolExecutor, ToolRegistry, create_default_registry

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


class AgentStep(BaseModel):
    """Bản ghi chi tiết của một vòng lặp (dùng để hiển thị CLI và kiểm thử)."""

    iteration: int
    thought: str
    action_type: Literal["tool_call", "final_answer", "error"]
    tool_name: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    observation: str | None = None
    tool_success: bool | None = None
    answer: str | None = None


class AgentRunResult(BaseModel):
    """Kết quả hoàn chỉnh sau khi NovaAgent kết thúc xử lý một task."""

    task: str
    final_answer: str
    completed: bool
    iterations: int
    tool_calls: int
    steps: list[AgentStep] = Field(default_factory=list)
    stop_reason: Literal["final_answer", "max_iterations", "max_tool_calls", "error"]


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


class NovaAgent:
    """Agent Controller điều phối vòng lặp: Reasoning -> Action -> Execution -> Observation -> Memory."""

    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry | None = None,
        memory: Memory | None = None,
        *,
        executor: ToolExecutor | None = None,
        max_iterations: int = 6,
        max_tool_calls: int = 5,
        tool_timeout_seconds: float = 10.0,
        max_consecutive_parse_errors: int = 2,
        max_consecutive_tool_errors: int = 3,
        use_json_mode: bool = False,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        if max_tool_calls < 0:
            raise ValueError("max_tool_calls must be non-negative.")
        if max_consecutive_parse_errors < 1:
            raise ValueError("max_consecutive_parse_errors must be at least 1.")
        if max_consecutive_tool_errors < 1:
            raise ValueError("max_consecutive_tool_errors must be at least 1.")

        self.llm = llm
        self.registry = registry if registry is not None else create_default_registry()
        self.memory = memory if memory is not None else Memory()
        self.executor = (
            executor
            if executor is not None
            else ToolExecutor(self.registry, timeout_seconds=tool_timeout_seconds)
        )
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls
        self.max_consecutive_parse_errors = max_consecutive_parse_errors
        self.max_consecutive_tool_errors = max_consecutive_tool_errors
        self.use_json_mode = use_json_mode

    @property
    def system_prompt(self) -> str:
        """System prompt hoàn chỉnh kèm danh sách tools hiện tại trong Registry."""
        return build_system_prompt(self.registry.render_tools_prompt())

    def run(
        self,
        task: str,
        *,
        reset_memory: bool = True,
        on_step: Callable[[AgentStep], None] | None = None,
    ) -> AgentRunResult:
        """Thực thi Agent Loop tuần tự với self-correction và các guardrails an toàn."""
        cleaned_task = task.strip()
        if not cleaned_task:
            raise ValueError("Task must not be empty.")

        if reset_memory:
            self.memory.clear()

        self.memory.add_user_task(cleaned_task)

        steps: list[AgentStep] = []
        tool_calls = 0
        iterations = 0
        consecutive_parse_errors = 0
        consecutive_tool_errors = 0
        system_prompt = self.system_prompt

        for iteration in range(1, self.max_iterations + 1):
            iterations = iteration
            messages = self.memory.to_llm_messages()

            try:
                raw_response = self.llm.generate(
                    system_prompt,
                    messages,
                    json_mode=self.use_json_mode,
                )
            except LLMError as exc:
                err_msg = str(exc)
                step = AgentStep(
                    iteration=iteration,
                    thought="LLM API request failed.",
                    action_type="error",
                    observation=err_msg,
                    tool_success=False,
                )
                steps.append(step)
                if on_step is not None:
                    on_step(step)
                return AgentRunResult(
                    task=cleaned_task,
                    final_answer=f"NOVA stopped due to an LLM error: {err_msg}",
                    completed=False,
                    iterations=iterations,
                    tool_calls=tool_calls,
                    steps=steps,
                    stop_reason="error",
                )

            try:
                action = parse_agent_action(raw_response)
            except ActionParseError as exc:
                consecutive_parse_errors += 1
                err_msg = str(exc)
                self.memory.add_error(err_msg, source="action_parser")
                step = AgentStep(
                    iteration=iteration,
                    thought="LLM returned invalid JSON action; requesting self-correction.",
                    action_type="error",
                    observation=err_msg,
                    tool_success=False,
                )
                steps.append(step)
                if on_step is not None:
                    on_step(step)

                if consecutive_parse_errors >= self.max_consecutive_parse_errors:
                    return AgentRunResult(
                        task=cleaned_task,
                        final_answer=(
                            f"NOVA stopped after {consecutive_parse_errors} consecutive "
                            f"invalid JSON responses: {err_msg}"
                        ),
                        completed=False,
                        iterations=iterations,
                        tool_calls=tool_calls,
                        steps=steps,
                        stop_reason="error",
                    )
                continue

            consecutive_parse_errors = 0
            self.memory.add_action(action)

            if action.action_type == "final_answer":
                assert action.answer is not None
                self.memory.add_final_answer(action.answer)
                step = AgentStep(
                    iteration=iteration,
                    thought=action.thought,
                    action_type="final_answer",
                    answer=action.answer,
                )
                steps.append(step)
                if on_step is not None:
                    on_step(step)
                return AgentRunResult(
                    task=cleaned_task,
                    final_answer=action.answer,
                    completed=True,
                    iterations=iterations,
                    tool_calls=tool_calls,
                    steps=steps,
                    stop_reason="final_answer",
                )

            # action_type == "tool_call"
            assert action.tool_name is not None

            if tool_calls >= self.max_tool_calls:
                limit_msg = (
                    f"Tool call limit reached ({self.max_tool_calls}). "
                    "Do not call additional tools; provide your final_answer now."
                )
                self.memory.add_error(
                    limit_msg,
                    source="agent_guard",
                    tool_name=action.tool_name,
                )
                step = AgentStep(
                    iteration=iteration,
                    thought=action.thought,
                    action_type="tool_call",
                    tool_name=action.tool_name,
                    arguments=action.arguments,
                    observation=limit_msg,
                    tool_success=False,
                )
                steps.append(step)
                if on_step is not None:
                    on_step(step)

                if iteration == self.max_iterations:
                    return AgentRunResult(
                        task=cleaned_task,
                        final_answer=(
                            f"NOVA reached the maximum tool call limit ({self.max_tool_calls}) "
                            "without producing a final answer."
                        ),
                        completed=False,
                        iterations=iterations,
                        tool_calls=tool_calls,
                        steps=steps,
                        stop_reason="max_tool_calls",
                    )
                continue

            tool_calls += 1
            tool_result = self.executor.execute(action.tool_name, action.arguments)
            if tool_result.success:
                consecutive_tool_errors = 0
                self.memory.add_observation(action.tool_name, tool_result.output)
                observation_text = tool_result.output
            else:
                consecutive_tool_errors += 1
                observation_text = tool_result.error or "Unknown tool execution error."
                self.memory.add_error(
                    observation_text,
                    source="tool_execution",
                    tool_name=action.tool_name,
                )

            step = AgentStep(
                iteration=iteration,
                thought=action.thought,
                action_type="tool_call",
                tool_name=action.tool_name,
                arguments=action.arguments,
                observation=observation_text,
                tool_success=tool_result.success,
            )
            steps.append(step)
            if on_step is not None:
                on_step(step)

            if not tool_result.success and consecutive_tool_errors >= self.max_consecutive_tool_errors:
                return AgentRunResult(
                    task=cleaned_task,
                    final_answer=(
                        f"NOVA stopped after {consecutive_tool_errors} consecutive tool errors. "
                        f"Last error: {observation_text}"
                    ),
                    completed=False,
                    iterations=iterations,
                    tool_calls=tool_calls,
                    steps=steps,
                    stop_reason="error",
                )

        return AgentRunResult(
            task=cleaned_task,
            final_answer=(
                f"NOVA reached the maximum number of iterations ({self.max_iterations}) "
                "without producing a final answer."
            ),
            completed=False,
            iterations=iterations,
            tool_calls=tool_calls,
            steps=steps,
            stop_reason="max_iterations",
        )
