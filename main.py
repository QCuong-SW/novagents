"""CLI entry point cho NOVA v1 (Single Agent) và v2 (Multi-Agent Cha–Con + HITL)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.markup import escape
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agent import (
    ActionParseError,
    AgentEvent,
    AgentRunResult,
    AgentStep,
    ExecutionBudget,
    NovaAgent,
)
from agents import MultiAgentSystem, create_multi_agent_system
from llm import GeminiLLM, LLMConfigError, LLMError
from tools import ApprovalHandler, ApprovalRequest, create_default_registry

_AGENT_COLORS: dict[str, str] = {
    "manager": "cyan",
    "research_agent": "blue",
    "coder_agent": "yellow",
    "qa_agent": "magenta",
    "utility_agent": "green",
}


# ==============================================================================
# Single-Agent (v1) Renderers & Helpers (Backward-Compatible)
# ==============================================================================


def render_banner(console: Console, model: str, tool_names: list[str]) -> None:
    """Hiển thị thông tin khởi động của NOVA v1 (Single Agent) trên CLI."""
    tools_str = ", ".join(tool_names) if tool_names else "(none)"
    body = (
        f"[bold cyan]NOVA – Mini Autonomous Agent v1.0 (Single Mode)[/bold cyan]\n"
        f"[dim]Model:[/dim] [green]{escape(model)}[/green]  |  "
        f"[dim]Tools:[/dim] [yellow]{escape(tools_str)}[/yellow]\n"
        f"[dim]Commands: /tools, /help, exit[/dim]"
    )
    console.print(Panel(body, border_style="cyan", expand=False))


def render_tools_table(console: Console, agent: NovaAgent) -> None:
    """Hiển thị bảng các tool đang có trong allowlist."""
    table = Table(title="Registered Tools", border_style="blue")
    table.add_column("Tool", style="bold yellow")
    table.add_column("Permission", style="cyan")
    table.add_column("HITL", style="magenta")
    table.add_column("Description", style="white")
    for tool in agent.registry.list_tools():
        table.add_row(
            tool.name,
            tool.permission.value,
            "yes" if tool.requires_approval else "no",
            tool.description,
        )
    console.print(table)


def render_step(console: Console, step: AgentStep) -> None:
    """Hiển thị trực quan từng bước suy luận, gọi tool và observation (Single Mode)."""
    if step.action_type == "tool_call":
        args_json = json.dumps(step.arguments, ensure_ascii=False)
        status_tag = "[green]OK[/green]" if step.tool_success else "[red]ERROR[/red]"
        border = "yellow" if step.tool_success else "red"
        content = (
            f"[bold]Thought:[/bold] {escape(step.thought)}\n"
            f"[bold]Action:[/bold] [cyan]{escape(step.tool_name or '')}[/cyan]({escape(args_json)})\n"
            f"[bold]Observation ({status_tag}):[/bold] {escape(step.observation or '')}"
        )
        console.print(
            Panel(
                content,
                title=f"Step {step.iteration} • Tool Call",
                border_style=border,
            )
        )
    elif step.action_type == "error":
        content = (
            f"[bold]Status:[/bold] {escape(step.thought)}\n"
            f"[bold]Details:[/bold] {escape(step.observation or '')}"
        )
        console.print(
            Panel(
                content,
                title=f"Step {step.iteration} • Error / Self-Correction",
                border_style="red",
            )
        )
    else:
        content = f"[bold]Thought:[/bold] {escape(step.thought)}"
        console.print(
            Panel(
                content,
                title=f"Step {step.iteration} • Reasoning Complete",
                border_style="blue",
            )
        )


def render_result(console: Console, result: AgentRunResult) -> None:
    """Hiển thị câu trả lời cuối cùng cùng thống kê số vòng lặp."""
    border = "green" if result.completed else "red"
    title = "NOVA • Final Answer" if result.completed else f"NOVA • Stopped ({result.stop_reason})"
    subtitle = f"iterations={result.iterations} | tool_calls={result.tool_calls}"
    console.print(
        Panel(
            Text(result.final_answer),
            title=title,
            subtitle=subtitle,
            border_style=border,
        )
    )


def run_task(console: Console, agent: NovaAgent, task: str) -> int:
    """Thực thi một task duy nhất trên Single Agent và hiển thị lỗi thân thiện."""
    try:
        result = agent.run(task, on_step=lambda step: render_step(console, step))
    except (ActionParseError, LLMError, ValueError) as exc:
        console.print(
            Panel(f"[bold red]{escape(str(exc))}[/bold red]", title="Execution Error", border_style="red")
        )
        return 1

    render_result(console, result)
    return 0 if result.completed else 1


def create_agent() -> tuple[NovaAgent, str]:
    """Khởi tạo GeminiLLM, ToolRegistry và NovaAgent (Single Mode v1)."""
    llm = GeminiLLM()
    registry = create_default_registry()
    agent = NovaAgent(llm=llm, registry=registry)
    return agent, llm.model


# ==============================================================================
# Multi-Agent (v2) Tree Renderers, HITL Approval & Factory
# ==============================================================================


def _truncate_preview(text: str, limit: int = 400) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ... [truncated]"


def render_multi_banner(
    console: Console,
    *,
    manager_model: str,
    worker_model: str,
    workspace_root: Path,
    auto_approve: bool,
    specialist_names: list[str],
) -> None:
    """Hiển thị thông tin khởi động của NOVA v2 (Multi-Agent Cha–Con)."""
    model_line = (
        f"[green]{escape(manager_model)}[/green]"
        if manager_model == worker_model
        else f"Manager=[green]{escape(manager_model)}[/green], Workers=[green]{escape(worker_model)}[/green]"
    )
    hitl_status = (
        "[bold yellow]AUTO-APPROVE (sandbox)[/bold yellow]"
        if auto_approve
        else "[bold green]ON (prompts [y/N] for WRITE/EXECUTE)[/bold green]"
    )
    body = (
        "[bold cyan]NOVA v2.0 – Multi-Agent System (Parent–Child Orchestrator)[/bold cyan]\n"
        f"[dim]Models:[/dim] {model_line}\n"
        f"[dim]Workspace:[/dim] [white]{escape(str(workspace_root))}[/white]\n"
        f"[dim]Specialists:[/dim] [yellow]{escape(', '.join(specialist_names))}[/yellow]\n"
        f"[dim]HITL Guard:[/dim] {hitl_status}\n"
        "[dim]Commands: /agents, /help, exit[/dim]"
    )
    console.print(Panel(body, border_style="cyan", expand=False))


def render_agents_table(console: Console, system: MultiAgentSystem) -> None:
    """Hiển thị đội hình các Agent Con và phạm vi quyền hạn (Least Privilege)."""
    table = Table(title="NOVA v2 Specialist Sub-Agents", border_style="cyan")
    table.add_column("Agent", style="bold yellow")
    table.add_column("Role", style="white")
    table.add_column("Permissions", style="magenta")
    table.add_column("Tools", style="green")
    for spec in system.specialists:
        table.add_row(spec.name, spec.role, spec.permissions, ", ".join(spec.tools))
    console.print(table)


def render_agent_event(console: Console, event: AgentEvent) -> None:
    """Hiển thị cây thực thi phân cấp Cha -> Con thụt lề theo depth."""
    step = event.step
    agent_color = _AGENT_COLORS.get(event.agent_name, "white")
    prefix = f"↳ {event.parent_agent} → " if event.parent_agent else ""
    header_agent = f"{prefix}{event.agent_name}"

    if step.action_type == "tool_call":
        args_json = _truncate_preview(json.dumps(step.arguments, ensure_ascii=False), 320)
        obs_preview = _truncate_preview(step.observation or "", 450)
        status_tag = "[green]OK[/green]" if step.tool_success else "[red]ERROR[/red]"
        border = agent_color if step.tool_success else "red"
        title = f"{header_agent} • Step {step.iteration} • Tool Call"
        content = (
            f"[bold]Thought:[/bold] {escape(step.thought)}\n"
            f"[bold]Action:[/bold] [bold {agent_color}]{escape(step.tool_name or '')}[/bold {agent_color}]({escape(args_json)})\n"
            f"[bold]Observation ({status_tag}):[/bold] {escape(obs_preview)}"
        )
    elif step.action_type == "error":
        border = "red"
        title = f"{header_agent} • Step {step.iteration} • Error / Self-Correction"
        content = (
            f"[bold]Status:[/bold] {escape(step.thought)}\n"
            f"[bold]Details:[/bold] {escape(_truncate_preview(step.observation or '', 400))}"
        )
    else:
        border = agent_color
        title = f"{header_agent} • Step {step.iteration} • Done"
        content = f"[bold]Thought:[/bold] {escape(step.thought)}"
        if event.depth > 0 and step.answer:
            content += f"\n[bold]Report to Parent:[/bold] {escape(_truncate_preview(step.answer, 400))}"

    panel = Panel(content, title=title, border_style=border)
    if event.depth > 0:
        console.print(Padding(panel, (0, 0, 0, event.depth * 4)))
    else:
        console.print(panel)


def render_multi_result(
    console: Console,
    result: AgentRunResult,
    budget: ExecutionBudget,
) -> None:
    """Hiển thị kết quả cuối của Multi-Agent kèm thống kê tổng LLM calls toàn cây."""
    border = "green" if result.completed else "red"
    title = (
        "NOVA v2 • Final Answer"
        if result.completed
        else f"NOVA v2 • Stopped ({result.stop_reason})"
    )
    subtitle = (
        f"manager_steps={result.iterations} | delegations={result.tool_calls} | "
        f"total_llm_calls={budget.total_llm_calls}/{budget.max_total_llm_calls}"
    )
    console.print(
        Panel(
            Text(result.final_answer),
            title=title,
            subtitle=subtitle,
            border_style=border,
        )
    )


def create_cli_approval_handler(console: Console) -> ApprovalHandler:
    """Tạo hộp thoại hỏi duyệt Human-in-the-Loop [y/N] an toàn cho WRITE/EXECUTE."""

    def _ask_approval(request: ApprovalRequest) -> bool:
        args_pretty = _truncate_preview(
            json.dumps(request.arguments, ensure_ascii=False, indent=2),
            600,
        )
        body = (
            f"[bold]Agent:[/bold] [yellow]{escape(request.agent_name)}[/yellow]\n"
            f"[bold]Tool:[/bold] [cyan]{escape(request.tool_name)}[/cyan] "
            f"([magenta]{escape(request.permission.value.upper())}[/magenta])\n"
            f"[bold]Arguments:[/bold]\n{escape(args_pretty)}"
        )
        console.print(
            Panel(
                body,
                title="HITL Approval Required",
                border_style="bold yellow",
            )
        )
        try:
            answer = console.input("[bold yellow]Approve this action? [y/N]: [/bold yellow]").strip().lower()
        except (KeyboardInterrupt, EOFError):
            console.print("[red]Denied (interrupted).[/red]")
            return False
        approved = answer in {"y", "yes"}
        console.print("[green]Approved.[/green]" if approved else "[red]Denied by user.[/red]")
        return approved

    return _ask_approval


def run_multi_task(console: Console, system: MultiAgentSystem, task: str) -> int:
    """Thực thi một task trên hệ thống Multi-Agent Cha–Con."""
    try:
        result, budget = system.run(
            task,
            on_event=lambda event: render_agent_event(console, event),
        )
    except (ActionParseError, LLMError, ValueError) as exc:
        console.print(
            Panel(f"[bold red]{escape(str(exc))}[/bold red]", title="Execution Error", border_style="red")
        )
        return 1

    render_multi_result(console, result, budget)
    return 0 if result.completed else 1


def create_multi_agent_cli(
    console: Console,
    *,
    workspace_root: str | Path,
    auto_approve: bool = False,
) -> tuple[MultiAgentSystem, str, str]:
    """Khởi tạo hệ thống Multi-Agent v2 từ cấu hình .env (hỗ trợ model riêng cho Cha/Con)."""
    load_dotenv()
    manager_model_env = (os.getenv("GEMINI_MANAGER_MODEL") or "").strip() or None
    worker_model_env = (os.getenv("GEMINI_WORKER_MODEL") or "").strip() or None

    manager_llm = GeminiLLM(model=manager_model_env)
    worker_llm = (
        GeminiLLM(model=worker_model_env)
        if worker_model_env and worker_model_env != manager_llm.model
        else manager_llm
    )
    approval_handler = None if auto_approve else create_cli_approval_handler(console)

    system = create_multi_agent_system(
        workspace_root=workspace_root,
        manager_llm=manager_llm,
        worker_llm=worker_llm,
        approval_handler=approval_handler,
        auto_approve=auto_approve,
        create_workspace_if_missing=True,
    )
    return system, manager_llm.model, worker_llm.model


# ==============================================================================
# CLI Argument Parser & Entry Point
# ==============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nova",
        description="NOVA – Mini Autonomous Agent (v1 Single Mode & v2 Multi-Agent Mode).",
    )
    parser.add_argument(
        "--mode",
        choices=("single", "multi"),
        default="multi",
        help="Execution mode: 'multi' (v2 Parent–Child coding/automation) or 'single' (v1).",
    )
    parser.add_argument(
        "--workspace",
        default="./sandbox",
        help="Sandbox workspace directory for Multi-Agent coding tools (default: ./sandbox).",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Skip interactive [y/N] HITL prompts inside the sandbox workspace.",
    )
    parser.add_argument(
        "task",
        nargs="*",
        help="Optional single task to run immediately (omit to start interactive REPL).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Điểm vào CLI hỗ trợ Single Mode (v1) và Multi-Agent Mode (v2)."""
    console = Console()
    parsed = build_arg_parser().parse_args(argv)
    single_task = " ".join(parsed.task).strip()

    if parsed.mode == "single":
        try:
            agent, model = create_agent()
        except LLMConfigError as exc:
            console.print(
                Panel(
                    f"[bold red]{escape(str(exc))}[/bold red]\n\n"
                    "[dim]Tip: Copy .env.example to .env and set your GEMINI_API_KEY.[/dim]",
                    title="Configuration Error",
                    border_style="red",
                )
            )
            return 1

        tool_names = [tool.name for tool in agent.registry.list_tools()]
        render_banner(console, model, tool_names)

        if single_task:
            return run_task(console, agent, single_task)

        while True:
            try:
                task = console.input("\n[bold green]You>[/bold green] ").strip()
            except (KeyboardInterrupt, EOFError):
                console.print("\n[dim]Goodbye![/dim]")
                return 0

            if not task:
                continue
            if task.lower() in {"exit", "quit", "/exit", "/quit"}:
                console.print("[dim]Goodbye![/dim]")
                return 0
            if task.lower() == "/tools":
                render_tools_table(console, agent)
                continue
            if task.lower() == "/help":
                console.print(
                    "[dim]Enter any task for NOVA to solve, '/tools' to list tools, or 'exit' to quit.[/dim]"
                )
                continue

            run_task(console, agent, task)

    # Multi-Agent Mode (v2)
    try:
        system, manager_model, worker_model = create_multi_agent_cli(
            console,
            workspace_root=parsed.workspace,
            auto_approve=parsed.auto_approve,
        )
    except (LLMConfigError, ValueError) as exc:
        console.print(
            Panel(
                f"[bold red]{escape(str(exc))}[/bold red]\n\n"
                "[dim]Tip: Copy .env.example to .env and set your GEMINI_API_KEY.[/dim]",
                title="Configuration Error",
                border_style="red",
            )
        )
        return 1

    render_multi_banner(
        console,
        manager_model=manager_model,
        worker_model=worker_model,
        workspace_root=system.workspace_root,
        auto_approve=parsed.auto_approve,
        specialist_names=[spec.name for spec in system.specialists],
    )

    if single_task:
        return run_multi_task(console, system, single_task)

    while True:
        try:
            task = console.input("\n[bold green]You (multi)>[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            return 0

        if not task:
            continue
        if task.lower() in {"exit", "quit", "/exit", "/quit"}:
            console.print("[dim]Goodbye![/dim]")
            return 0
        if task.lower() == "/agents":
            render_agents_table(console, system)
            continue
        if task.lower() == "/help":
            console.print(
                "[dim]Enter any coding or general task for NOVA v2 Manager, '/agents' to inspect the team, or 'exit' to quit.[/dim]"
            )
            continue

        run_multi_task(console, system, task)


if __name__ == "__main__":
    raise SystemExit(main())
