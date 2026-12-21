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
from tools import (
    ApprovalHandler,
    ToolExecutionContext,
    ToolExecutor,
    ToolRegistry,
    create_default_registry,
)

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


class AgentEvent(BaseModel):
    """Sự kiện thực thi phân cấp (Cha -> Con) phục vụ hiển thị cây CLI và tracing."""

    agent_name: str
    parent_agent: str | None = None
    depth: int = 0
    step: AgentStep


class ExecutionBudget:
    """Ngân sách thực thi chia sẻ giữa Cha và các Con: chặn lặp chéo, quá sâu và vượt tổng lượt LLM."""

    def __init__(
        self,
        *,
        max_depth: int = 2,
        max_total_llm_calls: int = 20,
    ) -> None:
        if max_depth < 0:
            raise ValueError("max_depth must be non-negative.")
        if max_total_llm_calls < 1:
            raise ValueError("max_total_llm_calls must be at least 1.")
        self.max_depth = max_depth
        self.max_total_llm_calls = max_total_llm_calls
        self.total_llm_calls: int = 0
        self.call_stack: list[str] = []

    @property
    def current_depth(self) -> int:
        return max(0, len(self.call_stack) - 1)

    @property
    def parent_agent(self) -> str | None:
        return self.call_stack[-2] if len(self.call_stack) >= 2 else None

    @property
    def remaining_llm_calls(self) -> int:
        return max(0, self.max_total_llm_calls - self.total_llm_calls)

    def can_enter(self, agent_name: str) -> tuple[bool, str | None]:
        """Kiểm tra một Agent có được phép bắt đầu chạy hay không (chặn cycle & vượt max_depth)."""
        cleaned = agent_name.strip()
        if cleaned in self.call_stack:
            chain = " -> ".join([*self.call_stack, cleaned])
            return False, f"Cycle detected in agent delegation: {chain}."
        next_depth = len(self.call_stack)
        if next_depth > self.max_depth:
            return (
                False,
                f"Maximum agent delegation depth ({self.max_depth}) exceeded for '{cleaned}'.",
            )
        return True, None

    def enter(self, agent_name: str) -> int:
        """Đưa Agent vào call_stack và trả về độ sâu hiện tại (0 = Cha, 1 = Con...)."""
        cleaned = agent_name.strip()
        allowed, reason = self.can_enter(cleaned)
        if not allowed:
            raise ValueError(reason or f"Agent '{cleaned}' is not allowed to enter.")
        self.call_stack.append(cleaned)
        return len(self.call_stack) - 1

    def exit(self, agent_name: str) -> None:
        """Gỡ Agent khỏi call_stack khi kết thúc phiên chạy."""
        cleaned = agent_name.strip()
        if self.call_stack and self.call_stack[-1] == cleaned:
            self.call_stack.pop()

    def consume_llm_call(self) -> bool:
        """Tiêu thụ 1 lượt gọi LLM trong ngân sách tổng; trả về False nếu đã chạm trần."""
        if self.total_llm_calls >= self.max_total_llm_calls:
            return False
        self.total_llm_calls += 1
        return True


class AgentRunResult(BaseModel):
    """Kết quả hoàn chỉnh sau khi NovaAgent kết thúc xử lý một task."""

    task: str
    final_answer: str
    completed: bool
    iterations: int
    tool_calls: int
    steps: list[AgentStep] = Field(default_factory=list)
    stop_reason: Literal[
        "final_answer",
        "max_iterations",
        "max_tool_calls",
        "budget_exceeded",
        "error",
    ]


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
        name: str = "nova",
        role_instruction: str | None = None,
        executor: ToolExecutor | None = None,
        approval_handler: ApprovalHandler | None = None,
        auto_approve: bool = False,
        max_iterations: int = 6,
        max_tool_calls: int = 5,
        tool_timeout_seconds: float = 10.0,
        max_consecutive_parse_errors: int = 2,
        max_consecutive_tool_errors: int = 3,
        use_json_mode: bool = False,
    ) -> None:
        if not name or not name.strip():
            raise ValueError("Agent name must not be empty.")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        if max_tool_calls < 0:
            raise ValueError("max_tool_calls must be non-negative.")
        if max_consecutive_parse_errors < 1:
            raise ValueError("max_consecutive_parse_errors must be at least 1.")
        if max_consecutive_tool_errors < 1:
            raise ValueError("max_consecutive_tool_errors must be at least 1.")

        self.name = name.strip()
        self.role_instruction = role_instruction
        self.llm = llm
        self.registry = registry if registry is not None else create_default_registry()
        self.memory = memory if memory is not None else Memory()
        self.executor = (
            executor
            if executor is not None
            else ToolExecutor(
                self.registry,
                timeout_seconds=tool_timeout_seconds,
                approval_handler=approval_handler,
                auto_approve=auto_approve,
            )
        )
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls
        self.max_consecutive_parse_errors = max_consecutive_parse_errors
        self.max_consecutive_tool_errors = max_consecutive_tool_errors
        self.use_json_mode = use_json_mode

    @property
    def system_prompt(self) -> str:
        """System prompt hoàn chỉnh kèm vai trò chuyên biệt và danh sách tools trong Registry."""
        return build_system_prompt(
            self.registry.render_tools_prompt(),
            role_instruction=self.role_instruction,
        )

    def run(
        self,
        task: str,
        *,
        reset_memory: bool = True,
        on_step: Callable[[AgentStep], None] | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
        budget: ExecutionBudget | None = None,
    ) -> AgentRunResult:
        """Thực thi Agent Loop tuần tự với self-correction, ExecutionBudget và các guardrails an toàn."""
        cleaned_task = task.strip()
        if not cleaned_task:
            raise ValueError("Task must not be empty.")

        active_budget = (
            budget
            if budget is not None
            else ExecutionBudget(max_depth=2, max_total_llm_calls=max(20, self.max_iterations))
        )
        allowed, deny_reason = active_budget.can_enter(self.name)
        if not allowed:
            return AgentRunResult(
                task=cleaned_task,
                final_answer=deny_reason or f"Agent '{self.name}' blocked by execution budget.",
                completed=False,
                iterations=0,
                tool_calls=0,
                steps=[],
                stop_reason="budget_exceeded",
            )

        depth = active_budget.enter(self.name)
        parent_agent = active_budget.parent_agent

        def emit_step(step: AgentStep) -> None:
            steps.append(step)
            if on_step is not None:
                on_step(step)
            if on_event is not None:
                on_event(
                    AgentEvent(
                        agent_name=self.name,
                        parent_agent=parent_agent,
                        depth=depth,
                        step=step,
                    )
                )

        try:
            if reset_memory:
                self.memory.clear()

            self.memory.add_user_task(cleaned_task)

            steps: list[AgentStep] = []
            tool_calls = 0
            iterations = 0
            consecutive_parse_errors = 0
            consecutive_tool_errors = 0
            system_prompt = self.system_prompt
            tool_context = ToolExecutionContext(
                agent_name=self.name,
                budget=active_budget,
                on_event=on_event,
            )

            for iteration in range(1, self.max_iterations + 1):
                iterations = iteration
                if not active_budget.consume_llm_call():
                    budget_msg = (
                        f"Total LLM call budget ({active_budget.max_total_llm_calls}) exhausted "
                        f"during agent '{self.name}'."
                    )
                    emit_step(
                        AgentStep(
                            iteration=iteration,
                            thought="Shared execution budget exhausted.",
                            action_type="error",
                            observation=budget_msg,
                            tool_success=False,
                        )
                    )
                    return AgentRunResult(
                        task=cleaned_task,
                        final_answer=budget_msg,
                        completed=False,
                        iterations=iterations,
                        tool_calls=tool_calls,
                        steps=steps,
                        stop_reason="budget_exceeded",
                    )

                messages = self.memory.to_llm_messages()

                try:
                    raw_response = self.llm.generate(
                        system_prompt,
                        messages,
                        json_mode=self.use_json_mode,
                    )
                except LLMError as exc:
                    err_msg = str(exc)
                    emit_step(
                        AgentStep(
                            iteration=iteration,
                            thought="LLM API request failed.",
                            action_type="error",
                            observation=err_msg,
                            tool_success=False,
                        )
                    )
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
                    emit_step(
                        AgentStep(
                            iteration=iteration,
                            thought="LLM returned invalid JSON action; requesting self-correction.",
                            action_type="error",
                            observation=err_msg,
                            tool_success=False,
                        )
                    )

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
                    emit_step(
                        AgentStep(
                            iteration=iteration,
                            thought=action.thought,
                            action_type="final_answer",
                            answer=action.answer,
                        )
                    )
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
                    emit_step(
                        AgentStep(
                            iteration=iteration,
                            thought=action.thought,
                            action_type="tool_call",
                            tool_name=action.tool_name,
                            arguments=action.arguments,
                            observation=limit_msg,
                            tool_success=False,
                        )
                    )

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
                tool_result = self.executor.execute(
                    action.tool_name,
                    action.arguments,
                    context=tool_context,
                )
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

                emit_step(
                    AgentStep(
                        iteration=iteration,
                        thought=action.thought,
                        action_type="tool_call",
                        tool_name=action.tool_name,
                        arguments=action.arguments,
                        observation=observation_text,
                        tool_success=tool_result.success,
                    )
                )

                if (
                    not tool_result.success
                    and consecutive_tool_errors >= self.max_consecutive_tool_errors
                ):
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
        finally:
            active_budget.exit(self.name)
