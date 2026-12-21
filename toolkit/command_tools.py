"""RunSafeCommandTool: chạy lệnh kiểm thử/inspect an toàn theo allowlist trong workspace."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys

from pydantic import BaseModel, ConfigDict, Field

from toolkit.workspace_guard import WorkspaceGuard
from tools import PermissionLevel, Tool

_FORBIDDEN_SHELL_TOKENS = (";", "&&", "||", "|", ">", "<", "`", "$(", "\n", "\r")
_ALLOWED_GIT_SUBCOMMANDS = frozenset({"status", "diff", "log"})
_ALLOWED_PYTHON_MODULES = frozenset({"pytest", "unittest"})
_MAX_OUTPUT_CHARS = 4000


def _truncate(text: str, limit: int = _MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    suffix = "\n... [output truncated]"
    return text[: max(0, limit - len(suffix))].rstrip() + suffix


class RunSafeCommandInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: str = Field(
        ...,
        min_length=1,
        max_length=300,
        description=(
            "Safe command to run inside workspace. Allowed: "
            "'pytest ...', 'python -m pytest ...', 'python -m unittest ...', "
            "'python <relative_script.py> ...', 'git status', 'git diff', 'git log'."
        ),
    )


class RunSafeCommandTool(Tool):
    """Chạy lệnh kiểm thử hoặc tra cứu git read-only trong sandbox (allowlist + HITL)."""

    name = "run_safe_command"
    description = (
        "Run an allowlisted verification command inside the workspace (no shell chaining). "
        "Allowed: pytest, python -m pytest/unittest, python <script.py>, git status/diff/log."
    )
    input_schema = RunSafeCommandInput
    permission = PermissionLevel.EXECUTE
    requires_approval = True

    def __init__(
        self,
        guard: WorkspaceGuard,
        *,
        command_timeout_seconds: float = 15.0,
    ) -> None:
        if command_timeout_seconds <= 0:
            raise ValueError("command_timeout_seconds must be positive.")
        self.guard = guard
        self.command_timeout_seconds = command_timeout_seconds

    def _build_safe_argv(self, command: str) -> list[str]:
        """Kiểm duyệt chặt command string và chuyển thành argv an toàn (shell=False)."""
        cleaned = command.strip()
        if not cleaned:
            raise ValueError("Command must not be empty.")

        for token in _FORBIDDEN_SHELL_TOKENS:
            if token in cleaned:
                raise ValueError(
                    f"Shell operator or control sequence '{token}' is not allowed."
                )

        try:
            tokens = shlex.split(cleaned, posix=True)
        except ValueError as exc:
            raise ValueError(f"Could not parse command arguments: {exc}") from exc

        if not tokens:
            raise ValueError("Command must not be empty.")

        program = tokens[0].lower()
        rest = tokens[1:]

        if program == "pytest":
            return [sys.executable, "-m", "pytest", *rest]

        if program in {"python", "python3"}:
            if not rest:
                raise ValueError("Specify a module (-m pytest/unittest) or a relative .py script.")
            if rest[0] == "-c":
                raise ValueError("Inline code execution ('python -c') is not allowed.")
            if rest[0] == "-m":
                if len(rest) < 2 or rest[1].lower() not in _ALLOWED_PYTHON_MODULES:
                    allowed = ", ".join(sorted(_ALLOWED_PYTHON_MODULES))
                    raise ValueError(
                        f"Only safe python modules ({allowed}) are allowed with '-m'."
                    )
                return [sys.executable, "-m", rest[1], *rest[2:]]

            script_rel = rest[0]
            if not script_rel.lower().endswith(".py"):
                raise ValueError("Only relative '.py' scripts inside workspace may be executed.")
            script_path = self.guard.resolve_path(script_rel, allow_root=False)
            if not script_path.exists() or not script_path.is_file():
                raise ValueError(f"Python script does not exist in workspace: '{script_rel}'.")
            return [sys.executable, str(script_path), *rest[1:]]

        if program == "git":
            if not rest or rest[0].lower() not in _ALLOWED_GIT_SUBCOMMANDS:
                allowed_git = ", ".join(sorted(_ALLOWED_GIT_SUBCOMMANDS))
                raise ValueError(
                    f"Only read-only git subcommands ({allowed_git}) are allowed."
                )
            return ["git", rest[0].lower(), *rest[1:]]

        raise ValueError(
            f"Command '{tokens[0]}' is not in the allowlist. "
            "Allowed commands: pytest, python (-m pytest/unittest or <script.py>), git (status/diff/log)."
        )

    def execute(self, params: BaseModel) -> str:
        assert isinstance(params, RunSafeCommandInput)
        argv = self._build_safe_argv(params.command)

        try:
            proc = subprocess.run(
                argv,
                cwd=self.guard.root,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.command_timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"Command '{params.command}' timed out after {self.command_timeout_seconds}s."
            ) from exc

        payload = {
            "command": params.command,
            "exit_code": proc.returncode,
            "stdout": _truncate(proc.stdout.strip()),
            "stderr": _truncate(proc.stderr.strip()),
        }
        return json.dumps(payload, ensure_ascii=False)
