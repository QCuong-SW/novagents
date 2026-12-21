"""Unit tests cho WorkspaceGuard, 5 công cụ filesystem và RunSafeCommandTool."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolkit import (
    EditFileTool,
    ListFilesTool,
    ReadFileTool,
    RunSafeCommandTool,
    SearchCodeTool,
    WorkspaceGuard,
    WorkspaceSecurityError,
    WriteFileTool,
)
from tools import ApprovalRequest, PermissionLevel, ToolExecutor, ToolRegistry


def _make_coding_registry(root: Path, *, command_timeout: float = 15.0) -> tuple[WorkspaceGuard, ToolRegistry]:
    guard = WorkspaceGuard(root)
    reg = ToolRegistry()
    reg.register(ListFilesTool(guard))
    reg.register(ReadFileTool(guard))
    reg.register(SearchCodeTool(guard))
    reg.register(WriteFileTool(guard))
    reg.register(EditFileTool(guard))
    reg.register(RunSafeCommandTool(guard, command_timeout_seconds=command_timeout))
    return guard, reg


# WorkspaceGuard security tests


class TestWorkspaceGuard:
    def test_resolves_valid_relative_paths_and_allows_env_template(self, tmp_path: Path) -> None:
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
        (tmp_path / ".env.example").write_text("KEY=demo\n", encoding="utf-8")

        guard = WorkspaceGuard(tmp_path)
        assert guard.resolve_path("src/app.py") == (tmp_path / "src" / "app.py").resolve()
        assert guard.resolve_path(".env.example").name == ".env.example"
        assert guard.resolve_path(".", allow_root=True) == tmp_path.resolve()
        assert guard.to_relative(tmp_path / "src" / "app.py") == "src/app.py"

    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            "   ",
            "app\x00.py",
            "../outside.txt",
            "sub/../../outside.txt",
            ".env",
            ".env.local",
            ".env.production",
            ".git",
            ".git/config",
            "secrets/prod.key",
            "certs/server.pem",
            "credentials.json",
            "secrets.json",
        ],
    )
    def test_blocks_traversal_and_sensitive_paths(self, tmp_path: Path, bad_path: str) -> None:
        guard = WorkspaceGuard(tmp_path)
        with pytest.raises(WorkspaceSecurityError):
            guard.resolve_path(bad_path)

    def test_blocks_absolute_paths_and_root_when_disallowed(self, tmp_path: Path) -> None:
        guard = WorkspaceGuard(tmp_path)
        with pytest.raises(WorkspaceSecurityError):
            guard.resolve_path(str(tmp_path / "app.py"))
        with pytest.raises(WorkspaceSecurityError):
            guard.resolve_path(".", allow_root=False)


# Filesystem tools tests


class TestFilesystemTools:
    def test_list_files_skips_ignored_and_secret_files(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "HEAD").write_text("ref", encoding="utf-8")
        (tmp_path / "__pycache__").mkdir()
        (tmp_path / "__pycache__" / "x.pyc").write_bytes(b"123")
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "mod.py").write_text("a = 1\n", encoding="utf-8")
        (tmp_path / "readme.txt").write_text("hello\n", encoding="utf-8")

        _, reg = _make_coding_registry(tmp_path)
        executor = ToolExecutor(reg)
        res = executor.execute("list_files", {"directory": ".", "max_depth": 3})

        assert res.success is True
        data = json.loads(res.output)
        paths = [entry["path"] for entry in data["entries"]]
        assert "pkg" in paths
        assert "pkg/mod.py" in paths
        assert "readme.txt" in paths
        assert ".env" not in paths
        assert ".git" not in paths
        assert "__pycache__" not in paths

    def test_read_file_supports_line_ranges_and_handles_errors(self, tmp_path: Path) -> None:
        (tmp_path / "sample.py").write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")
        (tmp_path / "empty.txt").write_text("", encoding="utf-8")
        (tmp_path / "binary.bin").write_bytes(b"\xff\xfe\x00\x01")

        _, reg = _make_coding_registry(tmp_path)
        executor = ToolExecutor(reg)

        r1 = executor.execute("read_file", {"path": "sample.py", "start_line": 2, "end_line": 3})
        assert r1.success is True
        assert "showing lines 2-3 of 4" in r1.output
        assert "L2: line2" in r1.output and "L3: line3" in r1.output
        assert "L1:" not in r1.output

        r_empty = executor.execute("read_file", {"path": "empty.txt"})
        assert r_empty.success is True and "empty file" in r_empty.output

        assert executor.execute("read_file", {"path": "missing.py"}).success is False
        assert executor.execute("read_file", {"path": "sample.py", "start_line": 10}).success is False
        assert (
            executor.execute("read_file", {"path": "sample.py", "start_line": 3, "end_line": 2}).success
            is False
        )
        assert executor.execute("read_file", {"path": "binary.bin"}).success is False

    def test_search_code_substring_and_regex(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text("API_KEY=findme\n", encoding="utf-8")
        (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        (tmp_path / "notes.md").write_text("Add two numbers.\n", encoding="utf-8")

        _, reg = _make_coding_registry(tmp_path)
        executor = ToolExecutor(reg)

        # Case-insensitive substring skips .env
        r_sub = json.loads(executor.execute("search_code", {"query": "findme"}).output)
        assert r_sub["count"] == 0

        r_ci = json.loads(executor.execute("search_code", {"query": "add"}).output)
        assert r_ci["count"] == 2

        r_cs = json.loads(
            executor.execute("search_code", {"query": "Add", "case_sensitive": True}).output
        )
        assert r_cs["count"] == 1 and r_cs["matches"][0]["path"] == "notes.md"

        r_rx = json.loads(
            executor.execute("search_code", {"query": r"def\s+\w+\(", "is_regex": True}).output
        )
        assert r_rx["count"] == 1 and r_rx["matches"][0]["path"] == "calc.py"

        r_bad = executor.execute("search_code", {"query": "[unclosed", "is_regex": True})
        assert r_bad.success is False

    def test_write_file_and_edit_file_enforce_hitl_and_safety(self, tmp_path: Path) -> None:
        _, reg = _make_coding_registry(tmp_path)

        # Denied when HITL rejects
        denied_exec = ToolExecutor(reg, approval_handler=lambda req: False)
        r_denied = denied_exec.execute("write_file", {"path": "sub/new.py", "content": "x = 1\n"})
        assert r_denied.success is False and "denied by user" in (r_denied.error or "")
        assert not (tmp_path / "sub" / "new.py").exists()

        # Approved write & overwrite protection
        seen: list[ApprovalRequest] = []
        ok_exec = ToolExecutor(reg, approval_handler=lambda req: (seen.append(req) or True))
        r_wr = ok_exec.execute("write_file", {"path": "sub/new.py", "content": "x = 1\nx = 1\n"})
        assert r_wr.success is True
        assert seen[-1].permission == PermissionLevel.WRITE

        r_no_ow = ok_exec.execute("write_file", {"path": "sub/new.py", "content": "x = 2\n"})
        assert r_no_ow.success is False and "already exists" in (r_no_ow.error or "")

        # Ambiguous edit fails unless replace_all=True
        r_ambig = ok_exec.execute(
            "edit_file", {"path": "sub/new.py", "target": "x = 1", "replacement": "x = 2"}
        )
        assert r_ambig.success is False and "matched 2 times" in (r_ambig.error or "")

        r_all = ok_exec.execute(
            "edit_file",
            {"path": "sub/new.py", "target": "x = 1", "replacement": "x = 2", "replace_all": True},
        )
        assert r_all.success is True
        assert (tmp_path / "sub" / "new.py").read_text(encoding="utf-8") == "x = 2\nx = 2\n"

        # Missing target fails
        r_miss = ok_exec.execute(
            "edit_file", {"path": "sub/new.py", "target": "not_there", "replacement": "y"}
        )
        assert r_miss.success is False


# RunSafeCommandTool tests


class TestRunSafeCommandTool:
    def test_runs_pytest_and_python_script_in_sandbox(self, tmp_path: Path) -> None:
        (tmp_path / "math_mod.py").write_text("def double(x):\n    return x * 2\n", encoding="utf-8")
        (tmp_path / "test_math_mod.py").write_text(
            "from math_mod import double\ndef test_double():\n    assert double(4) == 8\n",
            encoding="utf-8",
        )
        (tmp_path / "hello.py").write_text("print('sandbox ok')\n", encoding="utf-8")

        _, reg = _make_coding_registry(tmp_path)
        executor = ToolExecutor(reg, auto_approve=True)

        r_pytest = executor.execute("run_safe_command", {"command": "pytest -q"})
        assert r_pytest.success is True
        payload = json.loads(r_pytest.output)
        assert payload["exit_code"] == 0 and "1 passed" in payload["stdout"]

        r_script = executor.execute("run_safe_command", {"command": "python hello.py"})
        assert r_script.success is True
        assert json.loads(r_script.output)["stdout"] == "sandbox ok"

    @pytest.mark.parametrize(
        "dangerous_cmd",
        [
            "rm -rf /",
            "del math_mod.py",
            "powershell -Command ls",
            "cmd /c dir",
            "python -c \"import os; print(os.getcwd())\"",
            "python -m http.server",
            "python ../outside.py",
            "pytest -q && echo injected",
            "pytest -q; ls",
            "pytest -q | cat",
            "pytest -q > out.txt",
            "git push origin main",
            "git reset --hard",
            "git clean -fd",
        ],
    )
    def test_blocks_dangerous_commands_and_shell_chaining(
        self,
        tmp_path: Path,
        dangerous_cmd: str,
    ) -> None:
        _, reg = _make_coding_registry(tmp_path)
        executor = ToolExecutor(reg, auto_approve=True)
        res = executor.execute("run_safe_command", {"command": dangerous_cmd})
        assert res.success is False
        assert res.error is not None

    def test_requires_hitl_approval_when_not_auto_approved(self, tmp_path: Path) -> None:
        _, reg = _make_coding_registry(tmp_path)
        executor = ToolExecutor(reg, approval_handler=lambda req: False)
        res = executor.execute("run_safe_command", {"command": "git status"})
        assert res.success is False and "denied by user" in (res.error or "")

    def test_enforces_command_timeout(self, tmp_path: Path) -> None:
        (tmp_path / "hang.py").write_text("import time\ntime.sleep(3)\n", encoding="utf-8")
        _, reg = _make_coding_registry(tmp_path, command_timeout=0.25)
        executor = ToolExecutor(reg, auto_approve=True, timeout_seconds=5.0)
        res = executor.execute("run_safe_command", {"command": "python hang.py"})
        assert res.success is False and "timed out" in (res.error or "")
