"""ManagerAgent (Orchestrator / Cha): điều phối 4 Agent Con thông qua SubAgentTool."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from agent import AgentEvent, AgentRunResult, ExecutionBudget, NovaAgent
from agents.role_prompts import MANAGER_ROLE_PROMPT
from agents.specialists import (
    create_coder_agent,
    create_qa_agent,
    create_research_agent,
    create_utility_agent,
)
from llm import LLMClient
from toolkit.subagent_tool import SubAgentTool
from toolkit.workspace_guard import WorkspaceGuard
from tools import ApprovalHandler, ToolRegistry


class SpecialistSpec(BaseModel):
    """Thông tin tóm tắt một Agent Con đang hoạt động dưới quyền Manager."""

    name: str
    role: str
    permissions: str
    tools: list[str]


class MultiAgentSystem(BaseModel):
    """Gói hệ thống Multi-Agent hoàn chỉnh gồm Agent Cha, danh sách Con và cấu hình ngân sách."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    manager: NovaAgent
    workspace_root: Path
    specialists: list[SpecialistSpec]
    default_max_depth: int = 2
    default_max_total_llm_calls: int = 25

    def run(
        self,
        task: str,
        *,
        on_event: Callable[[AgentEvent], None] | None = None,
        max_depth: int | None = None,
        max_total_llm_calls: int | None = None,
    ) -> tuple[AgentRunResult, ExecutionBudget]:
        """Chạy 1 task trên toàn bộ hệ thống Cha–Con với ExecutionBudget dùng chung."""
        budget = ExecutionBudget(
            max_depth=self.default_max_depth if max_depth is None else max_depth,
            max_total_llm_calls=(
                self.default_max_total_llm_calls
                if max_total_llm_calls is None
                else max_total_llm_calls
            ),
        )
        result = self.manager.run(
            task,
            reset_memory=True,
            on_event=on_event,
            budget=budget,
        )
        return result, budget


def create_multi_agent_system(
    *,
    workspace_root: str | Path,
    manager_llm: LLMClient,
    worker_llm: LLMClient | None = None,
    research_llm: LLMClient | None = None,
    coder_llm: LLMClient | None = None,
    qa_llm: LLMClient | None = None,
    utility_llm: LLMClient | None = None,
    approval_handler: ApprovalHandler | None = None,
    auto_approve: bool = False,
    create_workspace_if_missing: bool = True,
    max_manager_iterations: int = 8,
    max_manager_tool_calls: int = 7,
    max_worker_iterations: int = 6,
    max_worker_tool_calls: int = 5,
    max_total_llm_calls: int = 25,
) -> MultiAgentSystem:
    """Khởi tạo trọn bộ hệ thống Multi-Agent Cha–Con (1 Manager + 4 Specialists).

    Hỗ trợ Model Routing linh hoạt: dùng chung 1 LLM, tách riêng LLM cho Cha/Con,
    hoặc chỉ định LLM riêng cho từng Agent Con (rất tiện cho test offline).
    """
    guard = WorkspaceGuard(workspace_root, create_if_missing=create_workspace_if_missing)
    default_worker_llm = worker_llm if worker_llm is not None else manager_llm

    resolved_research_llm = research_llm if research_llm is not None else default_worker_llm
    resolved_coder_llm = coder_llm if coder_llm is not None else default_worker_llm
    resolved_qa_llm = qa_llm if qa_llm is not None else default_worker_llm
    resolved_utility_llm = utility_llm if utility_llm is not None else default_worker_llm

    manager_registry = ToolRegistry()

    manager_registry.register(
        SubAgentTool(
            name="research_agent",
            description=(
                "Read-only codebase explorer. Use this to list files, search code, "
                "and inspect file contents inside the workspace before making changes."
            ),
            agent_factory=lambda: create_research_agent(
                resolved_research_llm,
                guard,
                max_iterations=max_worker_iterations,
                max_tool_calls=max_worker_tool_calls,
            ),
        )
    )

    manager_registry.register(
        SubAgentTool(
            name="coder_agent",
            description=(
                "Workspace code editor. Use this to create new files or apply targeted "
                "edits to existing files inside the sandbox workspace."
            ),
            agent_factory=lambda: create_coder_agent(
                resolved_coder_llm,
                guard,
                approval_handler=approval_handler,
                auto_approve=auto_approve,
                max_iterations=max_worker_iterations,
                max_tool_calls=max_worker_tool_calls,
            ),
        )
    )

    manager_registry.register(
        SubAgentTool(
            name="qa_agent",
            description=(
                "Testing & verification specialist. Use this to run allowlisted commands "
                "(pytest, python -m unittest, git diff, git status) and verify code fixes."
            ),
            agent_factory=lambda: create_qa_agent(
                resolved_qa_llm,
                guard,
                approval_handler=approval_handler,
                auto_approve=auto_approve,
                max_iterations=max_worker_iterations,
                max_tool_calls=max_worker_tool_calls,
            ),
        )
    )

    manager_registry.register(
        SubAgentTool(
            name="utility_agent",
            description=(
                "General utility specialist for safe arithmetic calculations (calculator), "
                "current date/time (datetime), and text statistics (text_analyzer)."
            ),
            agent_factory=lambda: create_utility_agent(
                resolved_utility_llm,
                max_iterations=max_worker_iterations,
                max_tool_calls=max_worker_tool_calls,
            ),
        )
    )

    manager = NovaAgent(
        llm=manager_llm,
        registry=manager_registry,
        name="manager",
        role_instruction=MANAGER_ROLE_PROMPT,
        max_iterations=max_manager_iterations,
        max_tool_calls=max_manager_tool_calls,
    )

    specialists = [
        SpecialistSpec(
            name="research_agent",
            role="Codebase Explorer",
            permissions="READ_ONLY",
            tools=["list_files", "read_file", "search_code"],
        ),
        SpecialistSpec(
            name="coder_agent",
            role="Workspace Code Editor",
            permissions="READ_ONLY + WRITE (HITL)",
            tools=["read_file", "write_file", "edit_file"],
        ),
        SpecialistSpec(
            name="qa_agent",
            role="Test & Verification",
            permissions="READ_ONLY + EXECUTE (HITL)",
            tools=["read_file", "run_safe_command"],
        ),
        SpecialistSpec(
            name="utility_agent",
            role="Math / Time / Text",
            permissions="READ_ONLY",
            tools=["calculator", "datetime", "text_analyzer"],
        ),
    ]

    return MultiAgentSystem(
        manager=manager,
        workspace_root=guard.root,
        specialists=specialists,
        default_max_depth=2,
        default_max_total_llm_calls=max_total_llm_calls,
    )
