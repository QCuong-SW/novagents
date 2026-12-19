"""CLI entry point: nhận task từ người dùng và hiển thị kết quả bằng Rich."""

from __future__ import annotations

import json
import sys

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agent import ActionParseError, AgentRunResult, AgentStep, NovaAgent
from llm import GeminiLLM, LLMConfigError, LLMError
from tools import create_default_registry


def render_banner(console: Console, model: str, tool_names: list[str]) -> None:
    """Hiển thị thông tin khởi động của NOVA trên CLI."""
    tools_str = ", ".join(tool_names) if tool_names else "(none)"
    body = (
        f"[bold cyan]NOVA – Mini Autonomous Agent v1.0[/bold cyan]\n"
        f"[dim]Model:[/dim] [green]{model}[/green]  |  "
        f"[dim]Tools:[/dim] [yellow]{tools_str}[/yellow]\n"
        f"[dim]Commands: /tools, /help, exit[/dim]"
    )
    console.print(Panel(body, border_style="cyan", expand=False))


def render_tools_table(console: Console, agent: NovaAgent) -> None:
    """Hiển thị bảng các tool đang có trong allowlist."""
    table = Table(title="Registered Tools", border_style="blue")
    table.add_column("Tool", style="bold yellow")
    table.add_column("Description", style="white")
    for tool in agent.registry.list_tools():
        table.add_row(tool.name, tool.description)
    console.print(table)


def render_step(console: Console, step: AgentStep) -> None:
    """Hiển thị trực quan từng bước suy luận, gọi tool và observation."""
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
    """Thực thi một task duy nhất và xử lý hiển thị lỗi thân thiện."""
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
    """Khởi tạo GeminiLLM, ToolRegistry và NovaAgent."""
    llm = GeminiLLM()
    registry = create_default_registry()
    agent = NovaAgent(llm=llm, registry=registry)
    return agent, llm.model


def main(argv: list[str] | None = None) -> int:
    """Điểm vào CLI hỗ trợ chạy 1 lệnh trực tiếp hoặc chế độ tương tác (REPL)."""
    console = Console()
    args = sys.argv[1:] if argv is None else argv

    try:
        agent, model = create_agent()
    except LLMConfigError as exc:
        console.print(
            Panel(
                f"[bold red]{exc}[/bold red]\n\n"
                "[dim]Tip: Copy .env.example to .env and set your GEMINI_API_KEY.[/dim]",
                title="Configuration Error",
                border_style="red",
            )
        )
        return 1

    tool_names = [tool.name for tool in agent.registry.list_tools()]

    # Single-shot mode: python main.py "125 * 8 + 50"
    if args:
        task = " ".join(args).strip()
        render_banner(console, model, tool_names)
        return run_task(console, agent, task)

    # Interactive REPL mode
    render_banner(console, model, tool_names)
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


if __name__ == "__main__":
    raise SystemExit(main())
