"""Định nghĩa Tool interface, Tool Registry, Executor và 3 tools (Calculator, DateTime, Text Analyzer)."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from abc import ABC, abstractmethod
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, ValidationError

# ==============================================================================
# Core Tool Models & Interfaces
# ==============================================================================


class PermissionLevel(str, Enum):
    """Phân tầng quyền hạn cho từng Tool để kiểm soát an toàn và HITL."""

    READ_ONLY = "read_only"
    WRITE = "write"
    EXECUTE = "execute"


class ApprovalRequest(BaseModel):
    """Yêu cầu xin duyệt từ người dùng (Human-in-the-Loop) trước khi chạy tool nhạy cảm."""

    agent_name: str = "nova"
    tool_name: str
    permission: PermissionLevel
    arguments: dict[str, Any] = Field(default_factory=dict)


ApprovalHandler = Callable[[ApprovalRequest], bool]


class ToolExecutionContext(BaseModel):
    """Ngữ cảnh thực thi được Agent truyền xuống Tool (hỗ trợ SubAgentTool & HITL)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    agent_name: str = "nova"
    budget: Any = None
    on_event: Any = None


class ToolResult(BaseModel):
    """Kết quả chuẩn hóa sau mỗi lần thực thi tool."""

    tool_name: str
    success: bool
    output: str = ""
    error: str | None = None


class Tool(ABC):
    """Interface chuẩn mà mọi tool trong NOVA phải tuân theo."""

    name: str
    description: str
    input_schema: type[BaseModel]
    permission: PermissionLevel = PermissionLevel.READ_ONLY
    requires_approval: bool = False
    bypass_timeout: bool = False

    @abstractmethod
    def execute(self, params: BaseModel) -> str:
        """Thực thi logic chính của tool sau khi tham số đã được Pydantic validate."""

    def execute_with_context(
        self,
        params: BaseModel,
        context: ToolExecutionContext | None = None,
    ) -> str:
        """Hook thực thi nhận thêm ngữ cảnh (SubAgentTool override hàm này; tool thường giữ nguyên execute)."""
        return self.execute(params)

    def to_prompt_spec(self) -> str:
        """Xuất mô tả tool kèm JSON schema của tham số để đưa vào System Prompt."""
        schema = self.input_schema.model_json_schema()
        compact_schema = {
            "properties": schema.get("properties", {}),
            "required": schema.get("required", []),
        }
        return (
            f"- **{self.name}**: {self.description}\n"
            f"  Arguments JSON Schema: {json.dumps(compact_schema, ensure_ascii=False)}"
        )


class ToolRegistry:
    """Allowlist quản lý danh sách các tool được phép gọi trong NOVA."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Đăng ký một tool mới vào allowlist (không cho phép trùng tên)."""
        name = tool.name.strip()
        if not name:
            raise ValueError("Tool name must not be empty.")
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered.")
        self._tools[name] = tool

    def get(self, tool_name: str) -> Tool | None:
        """Tìm tool theo tên; trả về None nếu không có trong allowlist."""
        return self._tools.get(tool_name.strip())

    def has_tool(self, tool_name: str) -> bool:
        """Kiểm tra tool có tồn tại trong allowlist hay không."""
        return tool_name.strip() in self._tools

    def list_tools(self) -> list[Tool]:
        """Trả về danh sách các tool đã đăng ký."""
        return list(self._tools.values())

    def render_tools_prompt(self) -> str:
        """Tạo chuỗi mô tả toàn bộ tools để nhúng vào System Prompt."""
        return "\n".join(tool.to_prompt_spec() for tool in self._tools.values())


class ToolExecutor:
    """Validate arguments theo Pydantic schema, kiểm duyệt HITL và thực thi tool có timeout."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        timeout_seconds: float = 10.0,
        approval_handler: ApprovalHandler | None = None,
        auto_approve: bool = False,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        self.registry = registry
        self.timeout_seconds = timeout_seconds
        self.approval_handler = approval_handler
        self.auto_approve = auto_approve

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        context: ToolExecutionContext | None = None,
    ) -> ToolResult:
        """Thực thi một tool an toàn: allowlist -> validate input -> HITL approval -> timeout."""
        cleaned_name = (tool_name or "").strip()
        tool = self.registry.get(cleaned_name)
        if tool is None:
            available = ", ".join(t.name for t in self.registry.list_tools()) or "(none)"
            return ToolResult(
                tool_name=cleaned_name,
                success=False,
                error=(
                    f"Tool '{cleaned_name}' does not exist or is not allowed. "
                    f"Available tools: {available}."
                ),
            )

        raw_args = {} if arguments is None else arguments
        if not isinstance(raw_args, dict):
            return ToolResult(
                tool_name=tool.name,
                success=False,
                error=f"Arguments for tool '{tool.name}' must be a JSON object.",
            )

        try:
            validated_params = tool.input_schema.model_validate(raw_args)
        except ValidationError as exc:
            return ToolResult(
                tool_name=tool.name,
                success=False,
                error=f"Invalid arguments for tool '{tool.name}': {exc}",
            )

        if tool.requires_approval and not self.auto_approve:
            if self.approval_handler is None:
                return ToolResult(
                    tool_name=tool.name,
                    success=False,
                    error=(
                        f"Tool '{tool.name}' ({tool.permission.value}) requires user approval, "
                        "but no approval handler is configured."
                    ),
                )
            request = ApprovalRequest(
                agent_name=context.agent_name if context is not None else "nova",
                tool_name=tool.name,
                permission=tool.permission,
                arguments=validated_params.model_dump(),
            )
            try:
                approved = bool(self.approval_handler(request))
            except Exception as exc:
                return ToolResult(
                    tool_name=tool.name,
                    success=False,
                    error=f"Approval handler failed for tool '{tool.name}': {exc}",
                )
            if not approved:
                return ToolResult(
                    tool_name=tool.name,
                    success=False,
                    error=f"Execution of tool '{tool.name}' was denied by user.",
                )

        if tool.bypass_timeout:
            try:
                output = tool.execute_with_context(validated_params, context)
                return ToolResult(
                    tool_name=tool.name,
                    success=True,
                    output=str(output),
                )
            except Exception as exc:
                return ToolResult(
                    tool_name=tool.name,
                    success=False,
                    error=f"Tool '{tool.name}' execution failed: {exc}",
                )

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(tool.execute_with_context, validated_params, context)
        try:
            output = future.result(timeout=self.timeout_seconds)
            return ToolResult(
                tool_name=tool.name,
                success=True,
                output=str(output),
            )
        except FuturesTimeoutError:
            future.cancel()
            return ToolResult(
                tool_name=tool.name,
                success=False,
                error=f"Tool '{tool.name}' timed out after {self.timeout_seconds} seconds.",
            )
        except Exception as exc:
            return ToolResult(
                tool_name=tool.name,
                success=False,
                error=f"Tool '{tool.name}' execution failed: {exc}",
            )
        finally:
            # wait=False ensures execute() returns immediately on timeout (Windows-safe)
            executor.shutdown(wait=False, cancel_futures=True)


# ==============================================================================
# Tool 1: Calculator (Safe AST Evaluator - NO eval())
# ==============================================================================

_MAX_AST_NODES = 100
_MAX_EXPONENT = 1000
_MAX_LOG10_MAGNITUDE = 300.0

_BINARY_OPS: dict[type[ast.operator], Callable[[int | float, int | float], int | float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[int | float], int | float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _safe_pow(base: int | float, exp: int | float) -> int | float:
    """Thực thi phép lũy thừa an toàn, chặn số mũ lớn gây treo CPU/tràn RAM."""
    if abs(exp) > _MAX_EXPONENT:
        raise ValueError(f"Exponent {exp} exceeds safe limit ({_MAX_EXPONENT}).")
    if base != 0 and abs(base) > 1 and exp > 0:
        estimated_digits = exp * math.log10(abs(base))
        if estimated_digits > _MAX_LOG10_MAGNITUDE:
            raise ValueError("Exponentiation result exceeds safe magnitude limit.")
    result = base**exp
    if isinstance(result, complex):
        raise ValueError("Complex numbers are not supported.")
    return result


def _safe_sqrt(value: int | float) -> float:
    if value < 0:
        raise ValueError("Cannot compute square root of a negative number.")
    return math.sqrt(value)


def _safe_round(value: int | float, ndigits: int | float | None = None) -> int | float:
    if ndigits is None:
        return round(value)
    if not isinstance(ndigits, int):
        raise ValueError("Second argument to round() must be an integer.")
    return round(value, ndigits)


_SAFE_FUNCTIONS: dict[str, Callable[..., int | float]] = {
    "abs": abs,
    "round": _safe_round,
    "sqrt": _safe_sqrt,
    "min": min,
    "max": max,
    "pow": _safe_pow,
}


def _eval_ast_node(node: ast.AST) -> int | float:
    """Đệ quy đánh giá cây AST biểu thức toán học với danh sách node được phép."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}.")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unknown identifier '{node.id}'.")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}.")
        return op_fn(_eval_ast_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BINARY_OPS:
            raise ValueError(f"Unsupported binary operator: {op_type.__name__}.")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if op_type is ast.Pow:
            return _safe_pow(left, right)
        try:
            return _BINARY_OPS[op_type](left, right)
        except ZeroDivisionError as exc:
            raise ValueError("Division by zero is not allowed.") from exc

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("Only direct calls to safe math functions without keyword args are allowed.")
        fn = _SAFE_FUNCTIONS.get(node.func.id)
        if fn is None:
            allowed = ", ".join(sorted(_SAFE_FUNCTIONS))
            raise ValueError(f"Function '{node.func.id}' is not allowed. Allowed: {allowed}.")
        if not node.args:
            raise ValueError(f"Function '{node.func.id}' requires at least one argument.")
        args = [_eval_ast_node(arg) for arg in node.args]
        try:
            return fn(*args)
        except TypeError as exc:
            raise ValueError(f"Invalid arguments for '{node.func.id}': {exc}") from exc

    raise ValueError(f"Unsupported syntax element: {type(node).__name__}.")


def safe_evaluate_math(expression: str) -> int | float:
    """Parse và tính biểu thức toán học an toàn qua AST (tuyệt đối không dùng eval())."""
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("Expression must not be empty.")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid math expression syntax: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > _MAX_AST_NODES:
        raise ValueError(f"Expression is too complex ({node_count} nodes; max {_MAX_AST_NODES}).")

    result = _eval_ast_node(tree)
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        raise ValueError("Calculation resulted in an invalid number (NaN or Infinity).")

    return result


def _format_number(value: int | float) -> str:
    """Định dạng số gọn gàng: bỏ đuôi .0 nếu là số nguyên và giảm nhiễu dấu phẩy động."""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.15g}"
    return str(value)


class CalculatorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expression: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description=(
            "Mathematical expression using +, -, *, /, //, %, **, parentheses, "
            "constants (pi, e), and functions (abs, round, sqrt, min, max, pow)."
        ),
    )


class CalculatorTool(Tool):
    """Tool tính toán biểu thức số học an toàn bằng AST parser."""

    name = "calculator"
    description = (
        "Safely evaluate mathematical expressions (+, -, *, /, //, %, **, parentheses, "
        "constants pi/e, and functions abs, round, sqrt, min, max, pow). "
        "Does NOT support Python statements or loops like sum(range(...)); "
        "use mathematical formulas instead."
    )
    input_schema = CalculatorInput

    def execute(self, params: BaseModel) -> str:
        assert isinstance(params, CalculatorInput)
        value = safe_evaluate_math(params.expression)
        return _format_number(value)


# ==============================================================================
# Tool 2: DateTime
# ==============================================================================

_UTC_OFFSET_RE = re.compile(r"^([+-])(\d{2}):?(\d{2})$")


def _resolve_timezone(timezone_name: str | None) -> timezone | ZoneInfo | None:
    """Giải mã timezone từ chuỗi IANA, 'UTC', hoặc offset cố định (+07:00)."""
    if not timezone_name or not timezone_name.strip():
        return None

    tz_str = timezone_name.strip()
    if tz_str.upper() in {"UTC", "Z", "GMT"}:
        return timezone.utc

    offset_match = _UTC_OFFSET_RE.match(tz_str)
    if offset_match:
        sign, hours_str, minutes_str = offset_match.groups()
        hours, minutes = int(hours_str), int(minutes_str)
        if hours > 23 or minutes > 59:
            raise ValueError(f"Invalid UTC offset: '{tz_str}'.")
        delta = timedelta(hours=hours, minutes=minutes)
        return timezone(delta if sign == "+" else -delta)

    try:
        return ZoneInfo(tz_str)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(
            f"Unknown timezone '{tz_str}'. Use 'UTC', a fixed offset like '+07:00', "
            "or a valid IANA timezone name."
        ) from exc


class DateTimeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timezone_name: str | None = Field(
        default=None,
        description=(
            "Optional timezone such as 'UTC', '+07:00', or an IANA name like "
            "'Asia/Ho_Chi_Minh'. Omit to use local system timezone."
        ),
    )


class DateTimeTool(Tool):
    """Tool lấy ngày giờ hiện tại theo múi giờ hệ thống hoặc múi giờ chỉ định."""

    name = "datetime"
    description = "Get the current date, time, weekday, and timezone."
    input_schema = DateTimeInput

    def execute(self, params: BaseModel) -> str:
        assert isinstance(params, DateTimeInput)
        tz = _resolve_timezone(params.timezone_name)
        now = datetime.now().astimezone() if tz is None else datetime.now(tz)

        payload = {
            "iso": now.isoformat(timespec="seconds"),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "weekday": now.strftime("%A"),
            "timezone": now.tzname() or str(now.tzinfo),
        }
        return json.dumps(payload, ensure_ascii=False)


# ==============================================================================
# Tool 3: Text Analyzer
# ==============================================================================

_WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")


class TextAnalyzerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        ...,
        min_length=1,
        description="The text content to analyze.",
    )
    top_n_words: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of most frequent words to include (1-20).",
    )


class TextAnalyzerTool(Tool):
    """Tool phân tích thống kê cơ bản cho một đoạn văn bản."""

    name = "text_analyzer"
    description = (
        "Analyze text statistics: character count, word count, line count, "
        "sentence count, most frequent words, and estimated reading time."
    )
    input_schema = TextAnalyzerInput

    def execute(self, params: BaseModel) -> str:
        assert isinstance(params, TextAnalyzerInput)
        text = params.text
        words = _WORD_RE.findall(text.lower())
        lines = text.splitlines() or [text]
        sentences = [segment.strip() for segment in _SENTENCE_SPLIT_RE.split(text) if segment.strip()]
        top_words = [
            {"word": word, "count": count}
            for word, count in Counter(words).most_common(params.top_n_words)
        ]

        word_count = len(words)
        reading_seconds = round((word_count / 200) * 60, 1) if word_count else 0.0

        payload = {
            "char_count": len(text),
            "char_count_no_spaces": len(re.sub(r"\s+", "", text)),
            "word_count": word_count,
            "line_count": len(lines),
            "sentence_count": len(sentences),
            "top_words": top_words,
            "estimated_reading_time_seconds": reading_seconds,
        }
        return json.dumps(payload, ensure_ascii=False)


# ==============================================================================
# Default Registry Factory
# ==============================================================================


def create_default_registry() -> ToolRegistry:
    """Khởi tạo ToolRegistry với 3 tools mặc định của NOVA v1."""
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(DateTimeTool())
    registry.register(TextAnalyzerTool())
    return registry
