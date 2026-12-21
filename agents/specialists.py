"""Factory khởi tạo 4 Agent Con chuyên biệt theo nguyên tắc quyền tối thiểu (Least Privilege)."""

from __future__ import annotations

from agent import NovaAgent
from agents.role_prompts import (
    CODER_ROLE_PROMPT,
    QA_ROLE_PROMPT,
    RESEARCH_ROLE_PROMPT,
    UTILITY_ROLE_PROMPT,
)
from llm import LLMClient
from toolkit.command_tools import RunSafeCommandTool
from toolkit.filesystem_tools import (
    EditFileTool,
    ListFilesTool,
    ReadFileTool,
    SearchCodeTool,
    WriteFileTool,
)
from toolkit.workspace_guard import WorkspaceGuard
from tools import ApprovalHandler, ToolRegistry, create_default_registry


def create_research_agent(
    llm: LLMClient,
    guard: WorkspaceGuard,
    *,
    max_iterations: int = 6,
    max_tool_calls: int = 5,
    tool_timeout_seconds: float = 10.0,
) -> NovaAgent:
    """Con 1: ResearchAgent (READ_ONLY) — chỉ được phép list, search và đọc file."""
    registry = ToolRegistry()
    registry.register(ListFilesTool(guard))
    registry.register(ReadFileTool(guard))
    registry.register(SearchCodeTool(guard))
    return NovaAgent(
        llm=llm,
        registry=registry,
        name="research_agent",
        role_instruction=RESEARCH_ROLE_PROMPT,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
        tool_timeout_seconds=tool_timeout_seconds,
    )


def create_coder_agent(
    llm: LLMClient,
    guard: WorkspaceGuard,
    *,
    approval_handler: ApprovalHandler | None = None,
    auto_approve: bool = False,
    max_iterations: int = 6,
    max_tool_calls: int = 5,
    tool_timeout_seconds: float = 10.0,
) -> NovaAgent:
    """Con 2: CoderAgent (WRITE) — đọc, tạo và sửa file trong sandbox (có HITL)."""
    registry = ToolRegistry()
    registry.register(ReadFileTool(guard))
    registry.register(WriteFileTool(guard))
    registry.register(EditFileTool(guard))
    return NovaAgent(
        llm=llm,
        registry=registry,
        name="coder_agent",
        role_instruction=CODER_ROLE_PROMPT,
        approval_handler=approval_handler,
        auto_approve=auto_approve,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
        tool_timeout_seconds=tool_timeout_seconds,
    )


def create_qa_agent(
    llm: LLMClient,
    guard: WorkspaceGuard,
    *,
    approval_handler: ApprovalHandler | None = None,
    auto_approve: bool = False,
    max_iterations: int = 6,
    max_tool_calls: int = 5,
    command_timeout_seconds: float = 15.0,
) -> NovaAgent:
    """Con 3: QAAgent (EXECUTE) — đọc file và chạy lệnh test/git allowlist (có HITL)."""
    registry = ToolRegistry()
    registry.register(ReadFileTool(guard))
    registry.register(RunSafeCommandTool(guard, command_timeout_seconds=command_timeout_seconds))
    return NovaAgent(
        llm=llm,
        registry=registry,
        name="qa_agent",
        role_instruction=QA_ROLE_PROMPT,
        approval_handler=approval_handler,
        auto_approve=auto_approve,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
        tool_timeout_seconds=command_timeout_seconds + 2.0,
    )


def create_utility_agent(
    llm: LLMClient,
    *,
    max_iterations: int = 6,
    max_tool_calls: int = 5,
    tool_timeout_seconds: float = 10.0,
) -> NovaAgent:
    """Con 4: UtilityAgent (READ_ONLY) — kế thừa 3 tools v1 (calculator, datetime, text_analyzer)."""
    return NovaAgent(
        llm=llm,
        registry=create_default_registry(),
        name="utility_agent",
        role_instruction=UTILITY_ROLE_PROMPT,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
        tool_timeout_seconds=tool_timeout_seconds,
    )
