"""Unit và integration tests cho hệ thống Multi-Agent Cha–Con (NOVA v2.0)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from io import StringIO
from pathlib import Path

from rich.console import Console

from agent import AgentEvent, ExecutionBudget, NovaAgent
from agents import (
    create_coder_agent,
    create_multi_agent_system,
    create_qa_agent,
    create_research_agent,
)
from llm import LLMMessage
from main import (
    build_arg_parser,
    create_cli_approval_handler,
    render_agents_table,
    render_multi_banner,
    run_multi_task,
)
from prompts import build_system_prompt
from toolkit import SubAgentReport, SubAgentTool, WorkspaceGuard
from tools import ApprovalRequest, CalculatorTool, PermissionLevel, TextAnalyzerTool, ToolRegistry


class ScriptedLLM:
    """Mock LLM trả về chuỗi hành động định sẵn cho test Multi-Agent hoàn toàn offline."""

    def __init__(self, responses: Sequence[dict | str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, list[LLMMessage]]] = []

    def generate(
        self,
        system_prompt: str,
        messages: Sequence[LLMMessage],
        *,
        json_mode: bool = False,
    ) -> str:
        self.calls.append((system_prompt, list(messages)))
        if not self._responses:
            raise AssertionError("ScriptedLLM ran out of responses.")
        item = self._responses.pop(0)
        return json.dumps(item, ensure_ascii=False) if isinstance(item, dict) else item


# Core extensions tests (role_instruction, ExecutionBudget, SubAgentReport)


class TestMultiAgentCorePrimitives:
    def test_build_system_prompt_injects_role_instruction(self) -> None:
        prompt = build_system_prompt("- **t**: desc", role_instruction="Act as QA Engineer.")
        assert "## Role & Specialization" in prompt
        assert "Act as QA Engineer." in prompt
        assert "## Available Tools" in prompt

    def test_execution_budget_enforces_cycle_depth_and_quota(self) -> None:
        budget = ExecutionBudget(max_depth=1, max_total_llm_calls=2)
        assert budget.enter("manager") == 0
        assert budget.parent_agent is None

        ok_cycle, msg_cycle = budget.can_enter("manager")
        assert ok_cycle is False and "Cycle detected" in (msg_cycle or "")

        assert budget.enter("coder") == 1
        assert budget.parent_agent == "manager"

        ok_depth, msg_depth = budget.can_enter("helper")
        assert ok_depth is False and "depth (1) exceeded" in (msg_depth or "")

        assert budget.consume_llm_call() is True
        assert budget.consume_llm_call() is True
        assert budget.consume_llm_call() is False
        assert budget.remaining_llm_calls == 0

        budget.exit("coder")
        budget.exit("manager")
        assert budget.call_stack == []

    def test_subagent_report_formats_clean_observation_text(self) -> None:
        report = SubAgentReport(
            agent_name="research_agent",
            completed=True,
            stop_reason="final_answer",
            summary="Found bug in calc.py line 2.",
            iterations=2,
            tool_calls=1,
        )
        text = report.to_observation_text()
        assert "Sub-agent 'research_agent' completed" in text
        assert "Found bug in calc.py line 2." in text


# SubAgentTool delegation, isolation, cycle & depth tests


class TestSubAgentToolDelegation:
    def test_parent_delegates_to_two_children_with_context_isolation(self) -> None:
        text_llm = ScriptedLLM(
            [
                {
                    "thought": "Analyze text",
                    "action_type": "tool_call",
                    "tool_name": "text_analyzer",
                    "arguments": {"text": "NOVA là một Agent nhỏ gọn và mạnh mẽ"},
                },
                {"thought": "Done", "action_type": "final_answer", "answer": "9 words."},
            ]
        )
        math_llm = ScriptedLLM(
            [
                {
                    "thought": "Multiply 9 * 125",
                    "action_type": "tool_call",
                    "tool_name": "calculator",
                    "arguments": {"expression": "9 * 125"},
                },
                {"thought": "Done", "action_type": "final_answer", "answer": "1125"},
            ]
        )
        mgr_llm = ScriptedLLM(
            [
                {
                    "thought": "Delegate word count",
                    "action_type": "tool_call",
                    "tool_name": "text_worker",
                    "arguments": {"task": "Count words"},
                },
                {
                    "thought": "Delegate multiplication",
                    "action_type": "tool_call",
                    "tool_name": "math_worker",
                    "arguments": {"task": "Compute 9 * 125", "context": "Word count is 9."},
                },
                {"thought": "Finalize", "action_type": "final_answer", "answer": "9 * 125 = 1125."},
            ]
        )

        def make_text() -> NovaAgent:
            reg = ToolRegistry()
            reg.register(TextAnalyzerTool())
            return NovaAgent(llm=text_llm, registry=reg, name="text_worker")

        def make_math() -> NovaAgent:
            reg = ToolRegistry()
            reg.register(CalculatorTool())
            return NovaAgent(llm=math_llm, registry=reg, name="math_worker")

        mgr_reg = ToolRegistry()
        mgr_reg.register(SubAgentTool(name="text_worker", description="Text", agent_factory=make_text))
        mgr_reg.register(SubAgentTool(name="math_worker", description="Math", agent_factory=make_math))

        events: list[AgentEvent] = []
        budget = ExecutionBudget(max_depth=2, max_total_llm_calls=15)
        result = NovaAgent(llm=mgr_llm, registry=mgr_reg, name="manager").run(
            "Count words then multiply by 125",
            budget=budget,
            on_event=events.append,
        )

        assert result.completed is True
        assert result.final_answer == "9 * 125 = 1125."
        assert budget.total_llm_calls == 7
        assert budget.call_stack == []
        child_events = [e for e in events if e.depth == 1]
        assert len(child_events) == 4
        assert all(e.parent_agent == "manager" for e in child_events)
        # Math worker never sees raw text_analyzer tool payload
        assert "text_analyzer" not in math_llm.calls[0][1][0].content

    def test_blocks_delegation_cycle_a_to_b_to_a(self) -> None:
        reg_a = ToolRegistry()
        reg_b = ToolRegistry()
        llm_a = ScriptedLLM(
            [
                {"thought": "Call B", "action_type": "tool_call", "tool_name": "agent_b", "arguments": {"task": "go"}},
                {"thought": "Finish", "action_type": "final_answer", "answer": "Cycle handled."},
            ]
        )
        llm_b = ScriptedLLM(
            [
                {"thought": "Call A back", "action_type": "tool_call", "tool_name": "agent_a", "arguments": {"task": "loop"}},
                {"thought": "Blocked", "action_type": "final_answer", "answer": "Cycle blocked."},
            ]
        )
        reg_a.register(SubAgentTool(name="agent_b", description="B", agent_factory=lambda: NovaAgent(llm=llm_b, registry=reg_b, name="agent_b")))
        reg_b.register(SubAgentTool(name="agent_a", description="A", agent_factory=lambda: NovaAgent(llm=llm_a, registry=reg_a, name="agent_a")))

        events: list[AgentEvent] = []
        res = NovaAgent(llm=llm_a, registry=reg_a, name="agent_a").run(
            "Start", budget=ExecutionBudget(max_depth=3), on_event=events.append
        )
        assert res.completed is True
        b_step = [e.step for e in events if e.agent_name == "agent_b" and e.step.action_type == "tool_call"][0]
        assert b_step.tool_success is False and "Cycle detected" in (b_step.observation or "")

    def test_blocks_delegation_exceeding_max_depth(self) -> None:
        reg_grand = ToolRegistry()
        reg_mid = ToolRegistry()
        reg_top = ToolRegistry()
        llm_mid = ScriptedLLM(
            [
                {"thought": "Call grandchild", "action_type": "tool_call", "tool_name": "grand", "arguments": {"task": "deep"}},
                {"thought": "Stopped", "action_type": "final_answer", "answer": "Blocked."},
            ]
        )
        llm_top = ScriptedLLM(
            [
                {"thought": "Call mid", "action_type": "tool_call", "tool_name": "mid", "arguments": {"task": "go"}},
                {"thought": "Done", "action_type": "final_answer", "answer": "Depth enforced."},
            ]
        )
        reg_mid.register(SubAgentTool(name="grand", description="G", agent_factory=lambda: NovaAgent(llm=ScriptedLLM([]), registry=reg_grand, name="grand")))
        reg_top.register(SubAgentTool(name="mid", description="M", agent_factory=lambda: NovaAgent(llm=llm_mid, registry=reg_mid, name="mid")))

        events: list[AgentEvent] = []
        res = NovaAgent(llm=llm_top, registry=reg_top, name="top").run(
            "Go", budget=ExecutionBudget(max_depth=1), on_event=events.append
        )
        assert res.completed is True
        mid_step = [e.step for e in events if e.agent_name == "mid" and e.step.action_type == "tool_call"][0]
        assert mid_step.tool_success is False and "depth (1) exceeded" in (mid_step.observation or "")


# Full multi-agent coding system tests (Least Privilege, Coder <-> QA loop, HITL)


class TestMultiAgentCodingSystem:
    def test_enforces_least_privilege_tool_separation(self, tmp_path: Path) -> None:
        guard = WorkspaceGuard(tmp_path)
        dummy_llm = ScriptedLLM([])

        research = create_research_agent(dummy_llm, guard)
        coder = create_coder_agent(dummy_llm, guard)
        qa = create_qa_agent(dummy_llm, guard)

        assert set(t.name for t in research.registry.list_tools()) == {"list_files", "read_file", "search_code"}
        assert set(t.name for t in coder.registry.list_tools()) == {"read_file", "write_file", "edit_file"}
        assert set(t.name for t in qa.registry.list_tools()) == {"read_file", "run_safe_command"}

    def test_full_research_coder_qa_fix_loop_with_real_pytest(self, tmp_path: Path) -> None:
        (tmp_path / "calc.py").write_text(
            "def add(a, b):\n    return a - b\n\ndef multiply(a, b):\n    return a + b\n",
            encoding="utf-8",
        )
        (tmp_path / "test_calc.py").write_text(
            "from calc import add, multiply\n"
            "def test_add():\n    assert add(2, 3) == 5\n"
            "def test_multiply():\n    assert multiply(3, 4) == 12\n",
            encoding="utf-8",
        )

        research_llm = ScriptedLLM(
            [
                {"thought": "List files", "action_type": "tool_call", "tool_name": "list_files", "arguments": {}},
                {"thought": "Read calc.py", "action_type": "tool_call", "tool_name": "read_file", "arguments": {"path": "calc.py"}},
                {"thought": "Report bugs", "action_type": "final_answer", "answer": "calc.py has bug in add()."},
            ]
        )
        coder_llm = ScriptedLLM(
            [
                {
                    "thought": "Fix add()",
                    "action_type": "tool_call",
                    "tool_name": "edit_file",
                    "arguments": {"path": "calc.py", "target": "return a - b", "replacement": "return a + b"},
                },
                {"thought": "Report edit 1", "action_type": "final_answer", "answer": "Fixed add()."},
                {
                    "thought": "Fix multiply()",
                    "action_type": "tool_call",
                    "tool_name": "edit_file",
                    "arguments": {
                        "path": "calc.py",
                        "target": "def multiply(a, b):\n    return a + b",
                        "replacement": "def multiply(a, b):\n    return a * b",
                    },
                },
                {"thought": "Report edit 2", "action_type": "final_answer", "answer": "Fixed multiply()."},
            ]
        )
        qa_llm = ScriptedLLM(
            [
                {"thought": "Run pytest #1", "action_type": "tool_call", "tool_name": "run_safe_command", "arguments": {"command": "pytest -q"}},
                {"thought": "Report fail", "action_type": "final_answer", "answer": "STATUS: FAIL - test_multiply failed."},
                {"thought": "Run pytest #2", "action_type": "tool_call", "tool_name": "run_safe_command", "arguments": {"command": "pytest -q"}},
                {"thought": "Report pass", "action_type": "final_answer", "answer": "STATUS: PASS - 2 passed."},
            ]
        )
        mgr_llm = ScriptedLLM(
            [
                {"thought": "Inspect workspace", "action_type": "tool_call", "tool_name": "research_agent", "arguments": {"task": "Find bugs in calc.py"}},
                {"thought": "Fix add", "action_type": "tool_call", "tool_name": "coder_agent", "arguments": {"task": "Fix add() in calc.py"}},
                {"thought": "Verify with QA", "action_type": "tool_call", "tool_name": "qa_agent", "arguments": {"task": "Run pytest"}},
                {"thought": "Fix multiply after QA failure", "action_type": "tool_call", "tool_name": "coder_agent", "arguments": {"task": "Fix multiply()", "context": "test_multiply failed"}},
                {"thought": "Re-verify with QA", "action_type": "tool_call", "tool_name": "qa_agent", "arguments": {"task": "Re-run pytest"}},
                {"thought": "Complete", "action_type": "final_answer", "answer": "Fixed both bugs; pytest passed 2/2."},
            ]
        )

        approvals: list[ApprovalRequest] = []
        system = create_multi_agent_system(
            workspace_root=tmp_path,
            manager_llm=mgr_llm,
            research_llm=research_llm,
            coder_llm=coder_llm,
            qa_llm=qa_llm,
            approval_handler=lambda req: (approvals.append(req) or True),
        )

        events: list[AgentEvent] = []
        result, budget = system.run("Fix calc.py and run pytest", on_event=events.append)

        assert result.completed is True
        assert result.tool_calls == 5
        assert budget.total_llm_calls == 17
        assert len(approvals) == 4
        assert {req.permission for req in approvals} == {PermissionLevel.WRITE, PermissionLevel.EXECUTE}
        final_code = (tmp_path / "calc.py").read_text(encoding="utf-8")
        assert "return a + b" in final_code and "return a * b" in final_code

    def test_hitl_denial_prevents_disk_modification(self, tmp_path: Path) -> None:
        (tmp_path / "app.py").write_text("X = 1\n", encoding="utf-8")

        coder_llm = ScriptedLLM(
            [
                {
                    "thought": "Edit app.py",
                    "action_type": "tool_call",
                    "tool_name": "edit_file",
                    "arguments": {"path": "app.py", "target": "X = 1", "replacement": "X = 2"},
                },
                {"thought": "User denied edit", "action_type": "final_answer", "answer": "User declined edit_file."},
            ]
        )
        mgr_llm = ScriptedLLM(
            [
                {"thought": "Ask coder", "action_type": "tool_call", "tool_name": "coder_agent", "arguments": {"task": "Change X to 2"}},
                {"thought": "Report denial", "action_type": "final_answer", "answer": "Không sửa file vì người dùng từ chối."},
            ]
        )

        system = create_multi_agent_system(
            workspace_root=tmp_path,
            manager_llm=mgr_llm,
            coder_llm=coder_llm,
            approval_handler=lambda req: False,
        )
        result, _ = system.run("Đổi X thành 2")

        assert result.completed is True
        assert "từ chối" in result.final_answer
        assert (tmp_path / "app.py").read_text(encoding="utf-8") == "X = 1\n"


# Multi-Agent CLI & HITL handler smoke tests


class TestMultiAgentCLI:
    def test_arg_parser_and_indented_tree_rendering(self, tmp_path: Path) -> None:
        parsed = build_arg_parser().parse_args(["--mode", "multi", "--workspace", str(tmp_path), "--auto-approve", "Check", "files"])
        assert parsed.mode == "multi"
        assert parsed.auto_approve is True
        assert " ".join(parsed.task) == "Check files"

        (tmp_path / "demo.py").write_text("VALUE = 42\n", encoding="utf-8")
        research_llm = ScriptedLLM(
            [
                {"thought": "Read demo.py", "action_type": "tool_call", "tool_name": "read_file", "arguments": {"path": "demo.py"}},
                {"thought": "Done", "action_type": "final_answer", "answer": "VALUE is 42."},
            ]
        )
        mgr_llm = ScriptedLLM(
            [
                {"thought": "Delegate", "action_type": "tool_call", "tool_name": "research_agent", "arguments": {"task": "Read demo.py"}},
                {"thought": "Finalize", "action_type": "final_answer", "answer": "VALUE = 42."},
            ]
        )
        system = create_multi_agent_system(
            workspace_root=tmp_path,
            manager_llm=mgr_llm,
            research_llm=research_llm,
            auto_approve=True,
        )

        buf = StringIO()
        console = Console(file=buf, force_terminal=False, width=100)
        render_multi_banner(
            console,
            manager_model="gemini-3.1-flash-lite",
            worker_model="gemini-3.1-flash-lite",
            workspace_root=system.workspace_root,
            auto_approve=True,
            specialist_names=[s.name for s in system.specialists],
        )
        render_agents_table(console, system)
        exit_code = run_multi_task(console, system, "Check demo.py")

        output = buf.getvalue()
        assert exit_code == 0
        assert "NOVA v2.0 – Multi-Agent System" in output
        assert "↳ manager → research_agent" in output
        assert "VALUE = 42." in output

    def test_cli_approval_handler_accepts_y_and_rejects_default(self, monkeypatch) -> None:
        buf = StringIO()
        console = Console(file=buf, force_terminal=False, width=100)
        handler = create_cli_approval_handler(console)
        req = ApprovalRequest(
            agent_name="coder_agent",
            tool_name="edit_file",
            permission=PermissionLevel.WRITE,
            arguments={"path": "app.py"},
        )

        monkeypatch.setattr(console, "input", lambda _prompt="": "y")
        assert handler(req) is True

        monkeypatch.setattr(console, "input", lambda _prompt="": "")
        assert handler(req) is False

        def raise_eof(_prompt=""):
            raise EOFError

        monkeypatch.setattr(console, "input", raise_eof)
        assert handler(req) is False
