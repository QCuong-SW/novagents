"""Unit test và multi-step test cho Agent Controller, Memory, LLM retry và Rich CLI."""

from __future__ import annotations

import json
from collections.abc import Sequence
from io import StringIO
from unittest.mock import MagicMock

import pytest
from google.genai.errors import APIError
from rich.console import Console

from agent import ActionParseError, AgentAction, AgentStep, NovaAgent, parse_agent_action
from llm import GeminiLLM, LLMConfigError, LLMError, LLMMessage, LLMTransientError
from main import render_banner, render_tools_table, run_task
from memory import Memory
from prompts import build_system_prompt


class FakeLLM:
    """Mock LLM trả về chuỗi phản hồi định sẵn để test Agent Loop hoàn toàn offline."""

    def __init__(self, responses: Sequence[dict | str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, list[LLMMessage]]] = []

    def generate(
        self,
        system_prompt: str,
        messages: Sequence[LLMMessage],
        *,
        json_mode: bool = True,
    ) -> str:
        assert json_mode is True
        self.calls.append((system_prompt, list(messages)))
        if not self._responses:
            raise AssertionError("FakeLLM ran out of scripted responses.")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, dict):
            return json.dumps(item, ensure_ascii=False)
        return item


# ==============================================================================
# Stage 1: AgentAction Contract & Prompts Tests
# ==============================================================================


class TestAgentActionContract:
    def test_parses_valid_tool_call_and_fenced_final_answer(self) -> None:
        raw_tool = json.dumps(
            {
                "thought": "Calculate product",
                "action_type": "tool_call",
                "tool_name": "calculator",
                "arguments": {"expression": "125 * 8 + 50"},
                "answer": None,
            }
        )
        action = parse_agent_action(raw_tool)
        assert action.action_type == "tool_call"
        assert action.tool_name == "calculator"
        assert action.arguments == {"expression": "125 * 8 + 50"}

        raw_final = "```json\n" + json.dumps(
            {
                "thought": "Done",
                "action_type": "final_answer",
                "tool_name": "",
                "arguments": {},
                "answer": "1050",
            }
        ) + "\n```"
        final_action = parse_agent_action(raw_final)
        assert final_action.action_type == "final_answer"
        assert final_action.tool_name is None
        assert final_action.answer == "1050"

    @pytest.mark.parametrize(
        "bad_payload",
        [
            "",
            "{invalid json",
            "[1, 2, 3]",
            json.dumps({"thought": "   ", "action_type": "final_answer", "answer": "hi"}),
            json.dumps({"thought": "x", "action_type": "tool_call", "tool_name": None}),
            json.dumps(
                {"thought": "x", "action_type": "tool_call", "tool_name": "calc", "answer": "no"}
            ),
            json.dumps({"thought": "x", "action_type": "final_answer", "answer": None}),
            json.dumps(
                {"thought": "x", "action_type": "final_answer", "tool_name": "calc", "answer": "ok"}
            ),
        ],
    )
    def test_rejects_invalid_actions(self, bad_payload: str) -> None:
        with pytest.raises(ActionParseError):
            parse_agent_action(bad_payload)

    def test_build_system_prompt_handles_empty_and_populated_tools(self) -> None:
        no_tools = build_system_prompt()
        assert "No external tools are currently registered" in no_tools

        with_tools = build_system_prompt("- **calculator**: math")
        assert "- **calculator**: math" in with_tools
        assert "No external tools are currently registered" not in with_tools


# ==============================================================================
# Stage 2: Memory Tests
# ==============================================================================


class TestMemory:
    def test_formats_multi_step_history_with_alternating_roles(self) -> None:
        memory = Memory()
        memory.add_user_task("Compute 2 + 2")
        memory.add_action(
            AgentAction(
                thought="Call calculator",
                action_type="tool_call",
                tool_name="calculator",
                arguments={"expression": "2 + 2"},
            )
        )
        memory.add_observation("calculator", "4")
        memory.add_action(
            AgentAction(
                thought="Done",
                action_type="final_answer",
                answer="4",
            )
        )
        memory.add_final_answer("4")

        assert len(memory) == 5
        messages = memory.to_llm_messages()
        assert [m.role for m in messages] == ["user", "model", "user", "model"]
        assert "[OBSERVATION] Tool 'calculator' returned:\n4" in messages[2].content

    def test_coalesces_consecutive_user_messages_on_parse_error(self) -> None:
        memory = Memory()
        memory.add_user_task("Hello")
        memory.add_error("Invalid JSON", source="action_parser")

        messages = memory.to_llm_messages()
        assert len(messages) == 1
        assert messages[0].role == "user"
        assert "Hello" in messages[0].content
        assert "[ERROR] (action_parser)" in messages[0].content


# ==============================================================================
# Stage 5: GeminiLLM Config & Retry Tests
# ==============================================================================


class TestGeminiLLMReliability:
    def test_rejects_placeholder_or_missing_api_key(self) -> None:
        with pytest.raises(LLMConfigError):
            GeminiLLM(api_key="your_api_key_here", load_env=False)
        with pytest.raises(LLMConfigError):
            GeminiLLM(api_key="", load_env=False)

    def test_retries_transient_errors_with_exponential_backoff(self) -> None:
        sleeps: list[float] = []
        client = GeminiLLM(
            api_key="test-key",
            max_retries=2,
            retry_backoff_seconds=0.5,
            sleep_fn=sleeps.append,
            load_env=False,
        )
        ok_resp = MagicMock()
        ok_resp.text = '{"thought":"ok","action_type":"final_answer","answer":"hi"}'
        client._client.models.generate_content = MagicMock(
            side_effect=[
                APIError(429, {"error": "rate limit"}),
                APIError(503, {"error": "unavailable"}),
                ok_resp,
            ]
        )

        text = client.generate("sys", [LLMMessage(role="user", content="hi")])
        assert text == ok_resp.text
        assert sleeps == [0.5, 1.0]
        assert client._client.models.generate_content.call_count == 3

    def test_raises_transient_error_when_retries_exhausted(self) -> None:
        sleeps: list[float] = []
        client = GeminiLLM(
            api_key="test-key",
            max_retries=2,
            retry_backoff_seconds=0.25,
            sleep_fn=sleeps.append,
            load_env=False,
        )
        client._client.models.generate_content = MagicMock(side_effect=TimeoutError("timeout"))

        with pytest.raises(LLMTransientError):
            client.generate("sys", [LLMMessage(role="user", content="hi")])

        assert sleeps == [0.25, 0.5]
        assert client._client.models.generate_content.call_count == 3

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404])
    def test_fails_fast_on_non_retryable_status_codes(self, status_code: int) -> None:
        sleeps: list[float] = []
        client = GeminiLLM(
            api_key="test-key",
            max_retries=2,
            retry_backoff_seconds=0.5,
            sleep_fn=sleeps.append,
            load_env=False,
        )
        client._client.models.generate_content = MagicMock(
            side_effect=APIError(status_code, {"error": "client error"})
        )

        with pytest.raises(LLMError) as exc_info:
            client.generate("sys", [LLMMessage(role="user", content="hi")])

        assert not isinstance(exc_info.value, LLMTransientError)
        assert sleeps == []
        assert client._client.models.generate_content.call_count == 1


# ==============================================================================
# Stage 4 & 5: NovaAgent Loop, Multi-step & Guardrail Tests
# ==============================================================================


class TestNovaAgentLoop:
    def test_single_step_calculator_task(self) -> None:
        llm = FakeLLM(
            [
                {
                    "thought": "Use calculator for arithmetic",
                    "action_type": "tool_call",
                    "tool_name": "calculator",
                    "arguments": {"expression": "125 * 8 + 50"},
                    "answer": None,
                },
                {
                    "thought": "Got exact result",
                    "action_type": "final_answer",
                    "tool_name": None,
                    "arguments": {},
                    "answer": "125 * 8 + 50 = 1050.",
                },
            ]
        )
        result = NovaAgent(llm=llm).run("125 * 8 + 50")

        assert result.completed is True
        assert result.stop_reason == "final_answer"
        assert result.iterations == 2
        assert result.tool_calls == 1
        assert result.steps[0].observation == "1050"
        assert result.final_answer == "125 * 8 + 50 = 1050."

    def test_single_step_datetime_and_text_analyzer_tasks(self) -> None:
        dt_llm = FakeLLM(
            [
                {
                    "thought": "Get current UTC time",
                    "action_type": "tool_call",
                    "tool_name": "datetime",
                    "arguments": {"timezone_name": "UTC"},
                    "answer": None,
                },
                {
                    "thought": "Return time",
                    "action_type": "final_answer",
                    "answer": "Đã lấy ngày giờ UTC thành công.",
                },
            ]
        )
        dt_res = NovaAgent(llm=dt_llm).run("Lấy ngày giờ hiện tại")
        assert dt_res.completed is True
        assert dt_res.steps[0].tool_success is True
        assert "iso" in json.loads(dt_res.steps[0].observation or "{}")

        txt_llm = FakeLLM(
            [
                {
                    "thought": "Analyze text",
                    "action_type": "tool_call",
                    "tool_name": "text_analyzer",
                    "arguments": {"text": "NOVA agent rất gọn. NOVA dễ hiểu!"},
                    "answer": None,
                },
                {
                    "thought": "Report stats",
                    "action_type": "final_answer",
                    "answer": "Đoạn văn có 7 từ và 2 câu.",
                },
            ]
        )
        txt_res = NovaAgent(llm=txt_llm).run("Phân tích đoạn văn bản này")
        assert txt_res.completed is True
        assert json.loads(txt_res.steps[0].observation or "{}")["word_count"] == 7

    def test_multi_step_sum_then_square_propagates_observations(self) -> None:
        llm = FakeLLM(
            [
                {
                    "thought": "Compute sum 1..100 via Gauss formula",
                    "action_type": "tool_call",
                    "tool_name": "calculator",
                    "arguments": {"expression": "100 * 101 / 2"},
                    "answer": None,
                },
                {
                    "thought": "Square the observation 5050",
                    "action_type": "tool_call",
                    "tool_name": "calculator",
                    "arguments": {"expression": "5050 ** 2"},
                    "answer": None,
                },
                {
                    "thought": "Task complete",
                    "action_type": "final_answer",
                    "tool_name": None,
                    "arguments": {},
                    "answer": "Kết quả là 25,502,500.",
                },
            ]
        )
        recorded_steps: list[AgentStep] = []
        result = NovaAgent(llm=llm).run(
            "Tính tổng từ 1 đến 100, sau đó bình phương kết quả.",
            on_step=recorded_steps.append,
        )

        assert result.completed is True
        assert result.iterations == 3
        assert result.tool_calls == 2
        assert len(recorded_steps) == 3
        assert result.steps[0].observation == "5050"
        assert result.steps[1].observation == "25502500"
        assert "5050" in llm.calls[1][1][-1].content
        assert "25502500" in llm.calls[2][1][-1].content
        assert result.final_answer == "Kết quả là 25,502,500."

    def test_handles_nonexistent_tool_safely(self) -> None:
        llm = FakeLLM(
            [
                {
                    "thought": "Try unknown tool",
                    "action_type": "tool_call",
                    "tool_name": "web_browser",
                    "arguments": {"url": "https://example.com"},
                    "answer": None,
                },
                {
                    "thought": "Explain unavailable tool",
                    "action_type": "final_answer",
                    "answer": "Tool web_browser không có trong danh sách được phép.",
                },
            ]
        )
        result = NovaAgent(llm=llm).run("Mở trang web")
        assert result.completed is True
        assert result.steps[0].tool_success is False
        assert "does not exist" in (result.steps[0].observation or "")

    def test_self_corrects_after_tool_error(self) -> None:
        llm = FakeLLM(
            [
                {
                    "thought": "Try Python sum(range)",
                    "action_type": "tool_call",
                    "tool_name": "calculator",
                    "arguments": {"expression": "sum(range(1, 101))"},
                    "answer": None,
                },
                {
                    "thought": "Switch to arithmetic formula",
                    "action_type": "tool_call",
                    "tool_name": "calculator",
                    "arguments": {"expression": "100 * 101 / 2"},
                    "answer": None,
                },
                {
                    "thought": "Return verified answer",
                    "action_type": "final_answer",
                    "answer": "Tổng từ 1 đến 100 là 5050.",
                },
            ]
        )
        result = NovaAgent(llm=llm).run("Tính tổng 1..100")
        assert result.completed is True
        assert result.steps[0].tool_success is False
        assert result.steps[1].tool_success is True
        assert result.steps[1].observation == "5050"

    def test_self_corrects_after_invalid_json_output(self) -> None:
        llm = FakeLLM(
            [
                "{broken json",
                {
                    "thought": "Recovered with valid JSON",
                    "action_type": "final_answer",
                    "answer": "Xin chào!",
                },
            ]
        )
        result = NovaAgent(llm=llm).run("Chào tôi")
        assert result.completed is True
        assert result.iterations == 2
        assert result.steps[0].action_type == "error"
        assert "[ERROR] (action_parser)" in llm.calls[1][1][-1].content

    def test_stops_after_consecutive_parse_errors(self) -> None:
        llm = FakeLLM(["bad 1", "bad 2", "never called"])
        result = NovaAgent(llm=llm, max_consecutive_parse_errors=2).run("Test")
        assert result.completed is False
        assert result.stop_reason == "error"
        assert result.iterations == 2

    def test_stops_after_consecutive_tool_errors(self) -> None:
        bad_call = {
            "thought": "Divide by zero",
            "action_type": "tool_call",
            "tool_name": "calculator",
            "arguments": {"expression": "1 / 0"},
        }
        llm = FakeLLM([bad_call, bad_call, bad_call, bad_call])
        result = NovaAgent(llm=llm, max_consecutive_tool_errors=3).run("Break")
        assert result.completed is False
        assert result.stop_reason == "error"
        assert result.iterations == 3
        assert result.tool_calls == 3

    def test_enforces_max_tool_calls_and_allows_final_summary(self) -> None:
        llm = FakeLLM(
            [
                {
                    "thought": "Step 1",
                    "action_type": "tool_call",
                    "tool_name": "calculator",
                    "arguments": {"expression": "1 + 1"},
                },
                {
                    "thought": "Try extra tool call",
                    "action_type": "tool_call",
                    "tool_name": "calculator",
                    "arguments": {"expression": "2 + 2"},
                },
                {
                    "thought": "Respect quota and finalize",
                    "action_type": "final_answer",
                    "answer": "Kết quả bước 1 là 2.",
                },
            ]
        )
        result = NovaAgent(llm=llm, max_tool_calls=1, max_iterations=3).run("Test quota")
        assert result.completed is True
        assert result.tool_calls == 1
        assert result.steps[1].tool_success is False
        assert "Tool call limit reached" in (result.steps[1].observation or "")

    def test_stops_gracefully_at_max_iterations(self) -> None:
        call = {
            "thought": "Keep computing",
            "action_type": "tool_call",
            "tool_name": "calculator",
            "arguments": {"expression": "1 + 1"},
        }
        llm = FakeLLM([call, call])
        result = NovaAgent(llm=llm, max_iterations=2, max_tool_calls=5).run("Infinite")
        assert result.completed is False
        assert result.stop_reason == "max_iterations"
        assert result.iterations == 2

    def test_catches_llm_error_gracefully(self) -> None:
        llm = FakeLLM([LLMTransientError("503 Service Unavailable")])
        result = NovaAgent(llm=llm).run("Hello")
        assert result.completed is False
        assert result.stop_reason == "error"
        assert "503 Service Unavailable" in result.final_answer


# ==============================================================================
# Rich CLI Smoke Test
# ==============================================================================


class TestRichCLI:
    def test_cli_renders_steps_and_escapes_brackets(self) -> None:
        llm = FakeLLM(
            [
                {
                    "thought": "Analyze [bracketed] text",
                    "action_type": "tool_call",
                    "tool_name": "text_analyzer",
                    "arguments": {"text": "NOVA works. NOVA rocks!"},
                },
                {
                    "thought": "Done",
                    "action_type": "final_answer",
                    "answer": "Có 4 từ và 2 câu.",
                },
            ]
        )
        agent = NovaAgent(llm=llm)
        buf = StringIO()
        console = Console(file=buf, force_terminal=False, width=100)

        render_banner(console, "gemini-2.5-flash", [t.name for t in agent.registry.list_tools()])
        render_tools_table(console, agent)
        exit_code = run_task(console, agent, "Phân tích văn bản")

        output = buf.getvalue()
        assert exit_code == 0
        assert "NOVA – Mini Autonomous Agent v1.0" in output
        assert "text_analyzer" in output
        assert "Có 4 từ và 2 câu." in output
