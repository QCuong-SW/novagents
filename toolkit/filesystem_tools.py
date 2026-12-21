"""Bộ 5 công cụ thao tác file an toàn trong sandbox (list, read, search, write, edit)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from toolkit.workspace_guard import IGNORED_DIR_NAMES, WorkspaceGuard
from tools import PermissionLevel, Tool

_MAX_FILE_BYTES = 512 * 1024  # 512 KB
_MAX_READ_LINES = 300


# ==============================================================================
# 1. list_files (READ_ONLY)
# ==============================================================================


class ListFilesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: str = Field(
        default=".",
        description="Relative directory path inside the workspace (defaults to '.').",
    )
    max_depth: int = Field(
        default=3,
        ge=1,
        le=6,
        description="Maximum recursion depth (1-6).",
    )
    max_entries: int = Field(
        default=100,
        ge=1,
        le=300,
        description="Maximum number of entries to return (1-300).",
    )


class ListFilesTool(Tool):
    """Liệt kê cây file & thư mục bên trong workspace sandbox."""

    name = "list_files"
    description = (
        "List files and directories inside the workspace sandbox (automatically skips "
        ".git, .venv, __pycache__, and protected secret files)."
    )
    input_schema = ListFilesInput
    permission = PermissionLevel.READ_ONLY
    requires_approval = False

    def __init__(self, guard: WorkspaceGuard) -> None:
        self.guard = guard

    def execute(self, params: BaseModel) -> str:
        assert isinstance(params, ListFilesInput)
        base_dir = self.guard.resolve_path(params.directory, allow_root=True)
        if not base_dir.exists() or not base_dir.is_dir():
            raise ValueError(f"Directory does not exist: '{params.directory}'.")

        entries: list[dict[str, str]] = []
        truncated = False

        def walk(current: Path, depth: int) -> None:
            nonlocal truncated
            if depth > params.max_depth or truncated:
                return
            try:
                children = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                return

            for child in children:
                if len(entries) >= params.max_entries:
                    truncated = True
                    return
                if child.is_dir() and child.name in IGNORED_DIR_NAMES:
                    continue
                if self.guard.is_forbidden_path(child):
                    continue
                kind = "dir" if child.is_dir() else "file"
                entries.append({"path": self.guard.to_relative(child), "type": kind})
                if child.is_dir() and depth < params.max_depth:
                    walk(child, depth + 1)

        walk(base_dir, 1)
        payload = {
            "directory": self.guard.to_relative(base_dir),
            "count": len(entries),
            "truncated": truncated,
            "entries": entries,
        }
        return json.dumps(payload, ensure_ascii=False)


# ==============================================================================
# 2. read_file (READ_ONLY)
# ==============================================================================


class ReadFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., min_length=1, description="Relative path to the file inside workspace.")
    start_line: int = Field(default=1, ge=1, description="1-based start line (inclusive).")
    end_line: int | None = Field(
        default=None,
        ge=1,
        description="Optional 1-based end line (inclusive). At most 300 lines per read.",
    )


class ReadFileTool(Tool):
    """Đọc nội dung file văn bản kèm số dòng (giới hạn dung lượng chống tràn context)."""

    name = "read_file"
    description = (
        "Read a text file inside the workspace with 1-based line numbers "
        "(up to 300 lines per call)."
    )
    input_schema = ReadFileInput
    permission = PermissionLevel.READ_ONLY
    requires_approval = False

    def __init__(self, guard: WorkspaceGuard) -> None:
        self.guard = guard

    def execute(self, params: BaseModel) -> str:
        assert isinstance(params, ReadFileInput)
        target = self.guard.resolve_path(params.path, allow_root=False)
        if not target.exists() or not target.is_file():
            raise ValueError(f"File does not exist: '{params.path}'.")

        size = target.stat().st_size
        if size > _MAX_FILE_BYTES:
            raise ValueError(
                f"File '{params.path}' is too large ({size} bytes; max {_MAX_FILE_BYTES} bytes)."
            )

        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"File '{params.path}' is not valid UTF-8 text.") from exc

        lines = text.splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            return f"File: {self.guard.to_relative(target)} (empty file, 0 lines)"

        start = params.start_line
        if start > total_lines:
            raise ValueError(
                f"start_line ({start}) exceeds total lines ({total_lines}) in '{params.path}'."
            )

        requested_end = params.end_line if params.end_line is not None else total_lines
        if requested_end < start:
            raise ValueError(f"end_line ({requested_end}) must be >= start_line ({start}).")

        effective_end = min(total_lines, requested_end, start + _MAX_READ_LINES - 1)
        numbered = [
            f"L{line_no}: {lines[line_no - 1]}"
            for line_no in range(start, effective_end + 1)
        ]
        header = (
            f"File: {self.guard.to_relative(target)} "
            f"(showing lines {start}-{effective_end} of {total_lines})"
        )
        return header + "\n" + "\n".join(numbered)


# ==============================================================================
# 3. search_code (READ_ONLY)
# ==============================================================================


class SearchCodeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=200, description="Text or regex pattern to search.")
    directory: str = Field(
        default=".",
        description="Relative directory inside workspace to search (defaults to '.').",
    )
    is_regex: bool = Field(default=False, description="Treat query as a regular expression.")
    case_sensitive: bool = Field(default=False, description="Case-sensitive matching.")
    max_results: int = Field(default=50, ge=1, le=100, description="Maximum matching lines (1-100).")


class SearchCodeTool(Tool):
    """Tìm kiếm chuỗi hoặc regex trên các file văn bản trong workspace."""

    name = "search_code"
    description = (
        "Search for a substring or regular expression across text files in the workspace. "
        "Returns matching file paths, line numbers, and line previews."
    )
    input_schema = SearchCodeInput
    permission = PermissionLevel.READ_ONLY
    requires_approval = False

    def __init__(self, guard: WorkspaceGuard) -> None:
        self.guard = guard

    def execute(self, params: BaseModel) -> str:
        assert isinstance(params, SearchCodeInput)
        base_dir = self.guard.resolve_path(params.directory, allow_root=True)
        if not base_dir.exists() or not base_dir.is_dir():
            raise ValueError(f"Directory does not exist: '{params.directory}'.")

        flags = 0 if params.case_sensitive else re.IGNORECASE
        pattern_str = params.query if params.is_regex else re.escape(params.query)
        try:
            pattern = re.compile(pattern_str, flags)
        except re.error as exc:
            raise ValueError(f"Invalid regex pattern '{params.query}': {exc}") from exc

        matches: list[dict[str, str | int]] = []
        truncated = False

        def scan(current: Path) -> None:
            nonlocal truncated
            if truncated:
                return
            try:
                children = sorted(current.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                return

            for child in children:
                if truncated:
                    return
                if child.is_dir():
                    if child.name in IGNORED_DIR_NAMES or self.guard.is_forbidden_path(child):
                        continue
                    scan(child)
                    continue

                if self.guard.is_forbidden_path(child):
                    continue
                try:
                    if child.stat().st_size > _MAX_FILE_BYTES:
                        continue
                    content = child.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue

                rel_path = self.guard.to_relative(child)
                for idx, line in enumerate(content.splitlines(), start=1):
                    if pattern.search(line):
                        matches.append(
                            {
                                "path": rel_path,
                                "line": idx,
                                "preview": line.strip()[:200],
                            }
                        )
                        if len(matches) >= params.max_results:
                            truncated = True
                            return

        scan(base_dir)
        payload = {
            "query": params.query,
            "count": len(matches),
            "truncated": truncated,
            "matches": matches,
        }
        return json.dumps(payload, ensure_ascii=False)


# ==============================================================================
# 4. write_file (WRITE + HITL Approval)
# ==============================================================================


class WriteFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., min_length=1, description="Relative path inside workspace to create/write.")
    content: str = Field(..., max_length=100_000, description="Full UTF-8 text content to write.")
    overwrite: bool = Field(
        default=False,
        description="Set true to overwrite an existing file; false prevents accidental overwrite.",
    )


class WriteFileTool(Tool):
    """Tạo file mới hoặc ghi đè file trong workspace sandbox (yêu cầu duyệt HITL)."""

    name = "write_file"
    description = (
        "Create a new file (or overwrite an existing file when overwrite=true) inside the "
        "workspace sandbox. Automatically creates parent directories."
    )
    input_schema = WriteFileInput
    permission = PermissionLevel.WRITE
    requires_approval = True

    def __init__(self, guard: WorkspaceGuard) -> None:
        self.guard = guard

    def execute(self, params: BaseModel) -> str:
        assert isinstance(params, WriteFileInput)
        target = self.guard.resolve_path(params.path, allow_root=False)
        if target.exists() and target.is_dir():
            raise ValueError(f"Cannot write to '{params.path}': path is a directory.")
        if target.exists() and not params.overwrite:
            raise ValueError(
                f"File '{params.path}' already exists. Use 'edit_file' for targeted changes "
                "or pass overwrite=true."
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(params.content, encoding="utf-8")
        line_count = len(params.content.splitlines())
        payload = {
            "path": self.guard.to_relative(target),
            "bytes_written": len(params.content.encode("utf-8")),
            "lines": line_count,
            "overwritten": params.overwrite,
        }
        return json.dumps(payload, ensure_ascii=False)


# ==============================================================================
# 5. edit_file (WRITE + HITL Approval)
# ==============================================================================


class EditFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., min_length=1, description="Relative path of the existing file to edit.")
    target: str = Field(..., min_length=1, description="Exact existing text block to replace.")
    replacement: str = Field(..., description="Drop-in replacement text.")
    replace_all: bool = Field(
        default=False,
        description="Replace all occurrences if true; otherwise target must appear exactly once.",
    )


class EditFileTool(Tool):
    """Sửa chính xác một đoạn văn bản trong file có sẵn (an toàn hơn ghi đè toàn bộ)."""

    name = "edit_file"
    description = (
        "Replace an exact target text block inside an existing workspace file. "
        "Prefer this over write_file when modifying existing code."
    )
    input_schema = EditFileInput
    permission = PermissionLevel.WRITE
    requires_approval = True

    def __init__(self, guard: WorkspaceGuard) -> None:
        self.guard = guard

    def execute(self, params: BaseModel) -> str:
        assert isinstance(params, EditFileInput)
        target_path = self.guard.resolve_path(params.path, allow_root=False)
        if not target_path.exists() or not target_path.is_file():
            raise ValueError(f"File does not exist: '{params.path}'.")

        try:
            original = target_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"File '{params.path}' is not valid UTF-8 text.") from exc

        count = original.count(params.target)
        if count == 0:
            raise ValueError(f"Target text not found in '{params.path}'.")
        if count > 1 and not params.replace_all:
            raise ValueError(
                f"Target text matched {count} times in '{params.path}'. "
                "Provide more surrounding context to make it unique, or set replace_all=true."
            )

        updated = (
            original.replace(params.target, params.replacement)
            if params.replace_all
            else original.replace(params.target, params.replacement, 1)
        )
        target_path.write_text(updated, encoding="utf-8")

        payload = {
            "path": self.guard.to_relative(target_path),
            "replacements": count if params.replace_all else 1,
            "old_lines": len(original.splitlines()),
            "new_lines": len(updated.splitlines()),
        }
        return json.dumps(payload, ensure_ascii=False)
