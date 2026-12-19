"""Unit test cho Tool Registry, Validation, Executor và 3 tools mặc định."""

from __future__ import annotations

import json
import time

import pytest
from pydantic import BaseModel

from tools import (
    CalculatorTool,
    Tool,
    ToolExecutor,
    ToolRegistry,
    create_default_registry,
    safe_evaluate_math,
)


# ==============================================================================
# CalculatorTool & AST Security Tests
# ==============================================================================


class TestCalculatorTool:
    def setup_method(self) -> None:
        self.registry = create_default_registry()
        self.executor = ToolExecutor(self.registry, timeout_seconds=5.0)

    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("125 * 8 + 50", "1050"),
            ("100 * 101 / 2", "5050"),
            ("5050 ** 2", "25502500"),
            ("0.1 + 0.2", "0.3"),
            ("sqrt(16) + round(pi, 2)", "7.14"),
            ("abs(-42) + min(3, 7) + max(2, 9)", "54"),
            ("pow(2, 10)", "1024"),
            ("-5 + +12", "7"),
            ("17 // 3 + 17 % 3", "7"),
        ],
    )
    def test_valid_math_expressions(self, expression: str, expected: str) -> None:
        result = self.executor.execute("calculator", {"expression": expression})
        assert result.success is True
        assert result.error is None
        assert result.output == expected

    @pytest.mark.parametrize(
        "malicious_or_invalid",
        [
            "__import__('os').system('echo pwned')",
            "open('secret.txt').read()",
            "sum(range(1, 101))",
            "lambda x: x + 1",
            "9 ** 9 ** 9",
            "10 ** 100000",
            "pow(10, 5000)",
            "1 / 0",
            "sqrt(-9)",
            "True + 1",
            "unknown_var + 1",
            "round(3.14, ndigits=1)",
            "   ",
        ],
    )
    def test_blocks_unsafe_or_invalid_expressions(self, malicious_or_invalid: str) -> None:
        result = self.executor.execute("calculator", {"expression": malicious_or_invalid})
        assert result.success is False
        assert result.error is not None

    def test_blocks_excessively_complex_ast(self) -> None:
        deep_expr = " + ".join(["1"] * 120)
        with pytest.raises(ValueError, match="too complex"):
            safe_evaluate_math(deep_expr)

    def test_forbids_unknown_argument_keys(self) -> None:
        result = self.executor.execute("calculator", {"expr": "2 + 2"})
        assert result.success is False
        assert result.error is not None
        assert "Invalid arguments" in result.error


# ==============================================================================
# DateTimeTool Tests
# ==============================================================================


class TestDateTimeTool:
    def setup_method(self) -> None:
        self.executor = ToolExecutor(create_default_registry(), timeout_seconds=5.0)

    @pytest.mark.parametrize(
        "args",
        [
            {},
            {"timezone_name": None},
            {"timezone_name": "UTC"},
            {"timezone_name": "+07:00"},
            {"timezone_name": "-05:00"},
        ],
    )
    def test_returns_structured_datetime_json(self, args: dict) -> None:
        result = self.executor.execute("datetime", args)
        assert result.success is True
        payload = json.loads(result.output)
        assert {"iso", "date", "time", "weekday", "timezone"} <= set(payload)

    @pytest.mark.parametrize("bad_tz", ["Mars/Olympus", "+25:00", "+07:99"])
    def test_rejects_invalid_timezone(self, bad_tz: str) -> None:
        result = self.executor.execute("datetime", {"timezone_name": bad_tz})
        assert result.success is False
        assert result.error is not None


# ==============================================================================
# TextAnalyzerTool Tests
# ==============================================================================


class TestTextAnalyzerTool:
    def setup_method(self) -> None:
        self.executor = ToolExecutor(create_default_registry(), timeout_seconds=5.0)

    def test_analyzes_vietnamese_and_english_text(self) -> None:
        text = "NOVA là một Agent nhỏ.\nNOVA giúp học Agent Loop!"
        result = self.executor.execute("text_analyzer", {"text": text, "top_n_words": 2})
        assert result.success is True
        data = json.loads(result.output)
        assert data["word_count"] == 10
        assert data["line_count"] == 2
        assert data["sentence_count"] == 2
        assert data["char_count"] == len(text)
        assert len(data["top_words"]) == 2
        assert data["top_words"][0] == {"word": "nova", "count": 2}
        assert data["estimated_reading_time_seconds"] > 0

    def test_validates_bounds_and_empty_text(self) -> None:
        assert self.executor.execute("text_analyzer", {"text": ""}).success is False
        assert (
            self.executor.execute("text_analyzer", {"text": "hello", "top_n_words": 0}).success
            is False
        )
        assert (
            self.executor.execute("text_analyzer", {"text": "hello", "top_n_words": 25}).success
            is False
        )


# ==============================================================================
# ToolRegistry & ToolExecutor Tests
# ==============================================================================


class _SlowInput(BaseModel):
    seconds: float


class _SlowTool(Tool):
    name = "slow_tool"
    description = "Sleeps for a given duration."
    input_schema = _SlowInput

    def execute(self, params: BaseModel) -> str:
        assert isinstance(params, _SlowInput)
        time.sleep(params.seconds)
        return "finished"


class _CrashInput(BaseModel):
    value: str


class _CrashTool(Tool):
    name = "crash_tool"
    description = "Always raises an unexpected runtime error."
    input_schema = _CrashInput

    def execute(self, params: BaseModel) -> str:
        raise RuntimeError("boom")


class TestRegistryAndExecutor:
    def test_default_registry_contains_three_tools_and_renders_prompt(self) -> None:
        registry = create_default_registry()
        names = [t.name for t in registry.list_tools()]
        assert names == ["calculator", "datetime", "text_analyzer"]
        assert registry.has_tool("calculator") is True
        assert registry.has_tool("nonexistent") is False

        spec = registry.render_tools_prompt()
        for name in names:
            assert f"**{name}**" in spec

    def test_registry_rejects_duplicate_tool_names(self) -> None:
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        with pytest.raises(ValueError, match="already registered"):
            registry.register(CalculatorTool())

    def test_executor_blocks_unregistered_tool(self) -> None:
        executor = ToolExecutor(create_default_registry())
        result = executor.execute("shell_exec", {"command": "whoami"})
        assert result.success is False
        assert result.error is not None
        assert "does not exist" in result.error

    def test_executor_rejects_non_dict_arguments(self) -> None:
        executor = ToolExecutor(create_default_registry())
        result = executor.execute("calculator", ["2+2"])  # type: ignore[arg-type]
        assert result.success is False
        assert result.error is not None
        assert "JSON object" in result.error

    def test_executor_catches_unexpected_tool_exception(self) -> None:
        registry = ToolRegistry()
        registry.register(_CrashTool())
        executor = ToolExecutor(registry)
        result = executor.execute("crash_tool", {"value": "x"})
        assert result.success is False
        assert result.error is not None
        assert "boom" in result.error

    def test_executor_enforces_non_blocking_timeout(self) -> None:
        registry = ToolRegistry()
        registry.register(_SlowTool())
        executor = ToolExecutor(registry, timeout_seconds=0.15)

        start = time.monotonic()
        result = executor.execute("slow_tool", {"seconds": 1.5})
        elapsed = time.monotonic() - start

        assert result.success is False
        assert result.error is not None
        assert "timed out" in result.error
        assert elapsed < 0.8
