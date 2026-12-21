"""WorkspaceGuard: chốt chặn bảo mật đường dẫn trong thư mục sandbox cho Coding Tools."""

from __future__ import annotations

from pathlib import Path

IGNORED_DIR_NAMES = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
    }
)

FORBIDDEN_PATH_PARTS = frozenset({".git"})
FORBIDDEN_FILE_NAMES = frozenset({".env", "credentials.json", "secrets.json"})
FORBIDDEN_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".secret"})
ALLOWED_ENV_TEMPLATES = frozenset({".env.example", ".env.sample", ".env.template"})


class WorkspaceSecurityError(ValueError):
    """Raised when a requested path escapes the sandbox or targets a forbidden secret/system file."""


class WorkspaceGuard:
    """Khóa chặt mọi thao tác đọc/ghi/chạy lệnh bên trong một thư mục workspace_root duy nhất."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        create_if_missing: bool = False,
    ) -> None:
        raw_root = Path(workspace_root)
        if create_if_missing:
            raw_root.mkdir(parents=True, exist_ok=True)
        if not raw_root.exists() or not raw_root.is_dir():
            raise ValueError(f"Workspace root does not exist or is not a directory: '{raw_root}'.")
        self.root = raw_root.resolve()

    def is_forbidden_path(self, path: Path) -> bool:
        """Kiểm tra đường dẫn có chạm vào thư mục .git hoặc file bí mật (.env, *.key, ...) không."""
        try:
            rel = path.resolve().relative_to(self.root)
        except ValueError:
            return True

        parts_lower = [part.lower() for part in rel.parts]
        if any(part in FORBIDDEN_PATH_PARTS for part in parts_lower):
            return True

        if not parts_lower:
            return False

        filename = parts_lower[-1]
        if filename in ALLOWED_ENV_TEMPLATES:
            return False
        if filename in FORBIDDEN_FILE_NAMES or filename.startswith(".env."):
            return True
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            return True
        return False

    def resolve_path(self, relative_path: str = ".", *, allow_root: bool = False) -> Path:
        """Giải mã và kiểm duyệt đường dẫn tương đối bên trong sandbox."""
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise WorkspaceSecurityError("Path must be a non-empty relative path.")
        if "\x00" in relative_path:
            raise WorkspaceSecurityError("Path contains invalid null byte.")

        cleaned = relative_path.strip()
        candidate_raw = Path(cleaned)
        if candidate_raw.is_absolute():
            raise WorkspaceSecurityError(
                f"Absolute paths are not allowed ('{cleaned}'). Use paths relative to the workspace."
            )

        resolved = (self.root / candidate_raw).resolve()
        if not resolved.is_relative_to(self.root):
            raise WorkspaceSecurityError(
                f"Path escapes workspace sandbox: '{cleaned}'."
            )

        if resolved == self.root and not allow_root:
            raise WorkspaceSecurityError("Targeting the workspace root directory itself is not allowed.")

        if self.is_forbidden_path(resolved):
            raise WorkspaceSecurityError(
                f"Access to sensitive or protected path '{cleaned}' is forbidden."
            )

        return resolved

    def to_relative(self, path: Path) -> str:
        """Chuyển đường dẫn tuyệt đối trong sandbox thành chuỗi tương đối POSIX gọn đẹp."""
        rel = path.resolve().relative_to(self.root)
        return "." if not rel.parts else rel.as_posix()
