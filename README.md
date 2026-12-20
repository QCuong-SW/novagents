# NOVA – Mini Autonomous Agent (v1.0)

> Tự xây dựng một **Mini Autonomous Agent** từ con số 0 bằng **Python 3.12+** và **Google Gemini API (`google-genai`)** — không sử dụng LangChain, LangGraph hay bất kỳ framework Agent có sẵn nào.

---

## Mục lục

1. [Giới thiệu](#1-giới-thiệu)
2. [Kiến trúc hệ thống](#2-kiến-trúc-hệ-thống)
3. [Cách sử dụng chi tiết](#3-cách-sử-dụng-chi-tiết)
4. [Chi tiết kỹ thuật](#4-chi-tiết-kỹ-thuật)

---

## 1. Giới thiệu

### NOVA là gì?

**NOVA** không phải là một chatbot gọi API đơn lượt. Nó là một **Autonomous Agent thu nhỏ** có khả năng tự suy luận theo từng bước, lựa chọn công cụ phù hợp, quan sát kết quả trả về từ công cụ, tự sửa lỗi khi gặp sự cố và lặp lại quá trình đó cho đến khi hoàn thành nhiệm vụ nhiều bước (multi-step reasoning).

Dự án được thiết kế theo tư duy cốt lõi giống các agent gọn nhẹ như `smolagents`, nhưng viết hoàn toàn thuần Python để người học nắm chắc từng dòng code bên trong thay vì coi Agent là "hộp đen".

### 6 thành phần cốt lõi trong NOVA

| # | Thành phần | Vai trò trong NOVA |
|---|---|---|
| 1 | **LLM Reasoning** | Nhận ngữ cảnh hiện tại và quyết định bước tiếp theo (`thought` + `action_type`). |
| 2 | **Agent Loop** | Điều phối vòng lặp *Reasoning → Action → Execution → Observation → Memory*. |
| 3 | **Tool Calling** | Chọn công cụ phù hợp trong allowlist cùng tham số đúng JSON Schema. |
| 4 | **Tool Execution** | Validate tham số bằng Pydantic (`extra="forbid"`) và chạy có giới hạn timeout. |
| 5 | **Observation** | Thu thập kết quả (hoặc lỗi) từ tool để đưa ngược lại cho LLM đánh giá. |
| 6 | **Memory** | Lưu lịch sử hành động/quan sát trong RAM và định dạng thành multi-turn context. |

### Công nghệ sử dụng

| Hạng mục | Công nghệ |
|---|---|
| Ngôn ngữ | Python 3.12+ |
| LLM & SDK | Google Gemini API (`google-genai`) |
| Schema & Validation | Pydantic v2 |
| Cấu hình môi trường | `python-dotenv` |
| Giao diện dòng lệnh | `Rich` |
| Kiểm thử | `pytest` (71 tests chạy hoàn toàn offline) |

---

## 2. Kiến trúc hệ thống

### Nguyên tắc thiết kế

> **Gemini quyết định hành động — NOVA kiểm soát toàn bộ việc thực thi.**

LLM không bao giờ được phép chạy code Python tùy ý hay tự ý chạm vào hệ thống. Mọi hành động từ Gemini đều đi qua lớp kiểm duyệt của NOVA (JSON parser → Pydantic validation → Allowlist check → Schema validation → Timeout executor).

### Sơ đồ luồng hoạt động (Agent Loop)

```text
                           USER TASK
                               │
                               ▼
                 ┌───────────────────────────┐
                 │     NOVA Agent Core       │◄─────────────────────────────┐
                 │        (agent.py)         │                              │
                 └─────────────┬─────────────┘                              │
                               │ Memory.to_llm_messages()                   │
                               ▼                                            │
                 ┌───────────────────────────┐                              │
                 │   Gemini API + Retries    │                              │
                 │         (llm.py)          │                              │
                 └─────────────┬─────────────┘                              │
                               │ Raw JSON String                            │
                               ▼                                            │
                 ┌───────────────────────────┐   Invalid JSON / Schema      │
                 │  parse_agent_action()     ├───────────────────────┐      │
                 │   (Pydantic Validator)    │                       │      │
                 └─────────────┬─────────────┘                       │      │
                               │ Valid AgentAction                   │      │
                ┌──────────────┴──────────────┐                      │      │
                ▼                             ▼                      │      │
          tool_call                     final_answer                 │      │
                │                             │                      │      │
                ▼                             ▼                      │      │
   Allowlist + Schema Check          Save Final Answer               │      │
          (tools.py)                          │                      │      │
                │                             ▼                      │      │
                ▼                     Return AgentRunResult          │      │
     Safe Execution (10s)                                            │      │
                │                                                    │      │
                ▼                                                    ▼      │
       Observation / Error ──────────────────────────► Memory Update ───────┘
                                                         (memory.py)
```

> **Tại sao Agent phải quay lại LLM sau khi nhận Observation?**
> Vì công cụ chỉ trả về dữ liệu thô cho **1 bước nhỏ** (ví dụ `5050`), không biết mục tiêu tổng thể của người dùng là gì. Khi đưa Observation ngược lại Memory rồi gọi lại Gemini, LLM mới biết cần thực hiện tiếp bước thứ 2 (`5050 ** 2` → `25502500`) hay đã đủ dữ kiện để tổng hợp `final_answer`.

### Kiến trúc phân tầng & Cấu trúc dự án

Các module được thiết kế theo tầng từ dưới lên (bottom-up), sử dụng **Dependency Injection** để tách biệt hoàn toàn giữa logic Agent, tầng gọi API và giao diện CLI:

```text
novagents/
├── main.py            # Tầng Presentation: CLI giao diện Rich (Single-shot & REPL)
├── agent.py           # Tầng Orchestration: AgentAction, parser & NovaAgent Loop
├── tools.py           # Tầng Execution: Tool interface, Registry allowlist, Executor & 3 tools
├── memory.py          # Tầng State: Structured In-memory history & Gemini message formatter
├── prompts.py         # Tầng Prompt: System prompt & quy chuẩn JSON Action
├── llm.py             # Tầng Transport: LLMClient Protocol & GeminiLLM (timeout + retry)
├── tests/
│   ├── __init__.py
│   ├── test_agent.py  # Kiểm thử Contract, Memory, LLM retry, Multi-step Loop & CLI
│   └── test_tools.py  # Kiểm thử 3 tools, bảo mật AST, Allowlist & Timeout
├── .env.example       # Mẫu biến môi trường (track trên Git)
├── .env               # API key cục bộ (bị .gitignore chặn tuyệt đối)
├── .gitignore         # Chặn secrets, venv, cache, logs, IDE/OS files
├── requirements.txt   # Danh sách dependencies
└── README.md
```

---

## 3. Cách sử dụng chi tiết

### Bước 1: Cài đặt môi trường

#### Windows PowerShell

```powershell
# 1. Clone repo (nếu chưa có)
git clone https://github.com/QCuong-SW/novagents.git
cd novagents

# 2. Tạo và kích hoạt virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Cài đặt thư viện
pip install -r requirements.txt
```

#### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Cấu hình Gemini API Key

1. Tạo API Key tại [Google AI Studio](https://aistudio.google.com/apikey).
2. Tạo file `.env` từ mẫu `.env.example` (nếu chưa có):
   ```powershell
   Copy-Item .env.example .env
   ```
3. Mở `.env` và điền thông tin:
   ```env
   GEMINI_API_KEY=AIzaSy...your_real_api_key...
   GEMINI_MODEL=gemini-3.1-flash-lite
   ```

> **Lưu ý bảo mật:** File `.env` đã được chặn bởi `.gitignore`. Không bao giờ commit API key lên Git.

---

### Bước 3: Chạy NOVA trên CLI

NOVA hỗ trợ **2 chế độ chạy**:

#### Chế độ A — Chạy 1 lệnh trực tiếp (Single-shot)

Phù hợp để test nhanh từng tác vụ từ terminal:

```powershell
# 1. Tính toán đơn (gọi Calculator)
python main.py "125 * 8 + 50"

# 2. Lấy ngày giờ hiện tại (gọi DateTime)
python main.py "Lấy ngày giờ hiện tại theo múi giờ +07:00"

# 3. Phân tích văn bản (gọi Text Analyzer)
python main.py "Phân tích đoạn văn bản: NOVA là một Agent nhỏ. NOVA giúp học Agent Loop!"

# 4. Nhiệm vụ nhiều bước (Multi-step Tool Calling)
python main.py "Tính tổng từ 1 đến 100, sau đó bình phương kết quả."
```

#### Chế độ B — Tương tác liên tục (Interactive REPL)

```powershell
python main.py
```

Các lệnh hỗ trợ trong chế độ REPL:

| Lệnh | Tác dụng |
|---|---|
| `<nhiệm vụ bất kỳ>` | Giao task cho NOVA xử lý theo vòng lặp Agent Loop |
| `/tools` | Hiển thị bảng danh sách các tool đang có trong allowlist |
| `/help` | Xem hướng dẫn sử dụng nhanh |
| `exit` / `quit` / `Ctrl+C` | Thoát chương trình |

#### Minh họa kết quả chạy Multi-step trên CLI

```text
╭───────────── NOVA – Mini Autonomous Agent v1.0 ─────────────╮
│ Model: gemini-3.1-flash-lite | Tools: calculator, datetime, ... │
│ Commands: /tools, /help, exit                               │
╰─────────────────────────────────────────────────────────────╯

You> Tính tổng từ 1 đến 100, sau đó bình phương kết quả.

╭─────────────────── Step 1 • Tool Call ──────────────────────╮
│ Thought: Dùng công thức Gauss để tính tổng từ 1 đến 100.    │
│ Action: calculator({"expression": "100 * 101 / 2"})         │
│ Observation (OK): 5050                                      │
╰─────────────────────────────────────────────────────────────╯
╭─────────────────── Step 2 • Tool Call ──────────────────────╮
│ Thought: Tiếp theo bình phương kết quả 5050 vừa thu được.   │
│ Action: calculator({"expression": "5050 ** 2"})             │
│ Observation (OK): 25502500                                  │
╰─────────────────────────────────────────────────────────────╯
╭─────────────── Step 3 • Reasoning Complete ─────────────────╮
│ Thought: Đã có kết quả cuối cùng, trả lời cho người dùng.   │
╰─────────────────────────────────────────────────────────────╯
╭─────────────────── NOVA • Final Answer ─────────────────────╮
│ Kết quả là 25,502,500.                                      │
╰────────────── iterations=3 | tool_calls=2 ──────────────────╯
```

---

### Bước 4: Sử dụng NOVA như thư viện Python (Programmatic API)

Bạn có thể nhúng `NovaAgent` vào script khác, lắng nghe từng bước qua `on_step`, hoặc đăng ký thêm tool tùy chỉnh:

```python
from pydantic import BaseModel, ConfigDict
from agent import AgentStep, NovaAgent
from llm import GeminiLLM
from tools import Tool, create_default_registry


class ReverseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


class ReverseTool(Tool):
    name = "reverse_text"
    description = "Reverse a given string."
    input_schema = ReverseInput

    def execute(self, params: BaseModel) -> str:
        assert isinstance(params, ReverseInput)
        return params.text[::-1]


registry = create_default_registry()
registry.register(ReverseTool())

agent = NovaAgent(
    llm=GeminiLLM(),
    registry=registry,
    max_iterations=6,
    max_tool_calls=5,
)


def log_step(step: AgentStep) -> None:
    print(f"[Step {step.iteration}] {step.action_type} -> {step.tool_name or 'DONE'}")


result = agent.run("Đảo ngược chuỗi 'NOVA Agent'", on_step=log_step)
print("Completed:", result.completed)
print("Answer:", result.final_answer)
```

---

### Bước 5: Chạy bộ kiểm thử tự động (Pytest)

Toàn bộ **71 test cases** chạy hoàn toàn **offline** (dùng `FakeLLM` + Dependency Injection, không tốn quota Gemini API):

```powershell
# Chạy toàn bộ test suite
pytest -v

# Chạy riêng test cho Tools
pytest tests/test_tools.py -v

# Chạy riêng test cho Agent Loop, Memory & LLM Retry
pytest tests/test_agent.py -v
```

---

## 4. Chi tiết kỹ thuật

### A. Data Contract (`agent.py`)

Mỗi phản hồi của Gemini được yêu cầu xuất JSON thuần qua System Prompt (hỗ trợ tùy chọn `use_json_mode=True` nếu cần) và phải vượt qua `parse_agent_action()` → `AgentAction(BaseModel)`:

**1. Gọi công cụ (`tool_call`):**
```json
{
  "thought": "Cần tính tổng từ 1 đến 100 bằng công thức Gauss.",
  "action_type": "tool_call",
  "tool_name": "calculator",
  "arguments": { "expression": "100 * 101 / 2" },
  "answer": null
}
```

**2. Trả kết quả cuối cùng (`final_answer`):**
```json
{
  "thought": "Đã có đầy đủ kết quả từ tool calculator.",
  "action_type": "final_answer",
  "tool_name": null,
  "arguments": {},
  "answer": "Kết quả là 25,502,500."
}
```

**Ràng buộc validate (`@model_validator`):**
- `thought` bắt buộc khác rỗng (sau khi `strip()`).
- Tự động strip markdown code fences (```` ```json ... ``` ````) nếu LLM vô tình bọc quanh JSON.
- Tự động chuẩn hóa chuỗi rỗng `""` về `None` cho `tool_name` / `answer`.
- `action_type == "tool_call"` ⇒ `tool_name` bắt buộc khác `None`, `answer` phải là `None`.
- `action_type == "final_answer"` ⇒ `answer` bắt buộc khác `None`, `tool_name` phải là `None`.

**Kết quả trả về (`AgentRunResult`):**
- Gồm `task`, `final_answer`, `completed`, `iterations`, `tool_calls`, `steps: list[AgentStep]` và `stop_reason`:
  - `"final_answer"`: hoàn thành nhiệm vụ bình thường.
  - `"max_iterations"`: chạm trần số vòng lặp mà chưa có câu trả lời cuối.
  - `"max_tool_calls"`: vượt hạn mức gọi tool ở vòng cuối.
  - `"error"`: vượt ngưỡng lỗi JSON/tool liên tiếp hoặc lỗi API không thể khắc phục.

---

### B. Memory & Multi-turn Formatter (`memory.py`)

`Memory` tách biệt rõ 2 tầng:

1. **Lưu trữ có cấu trúc (`MemoryEntry`)**: gồm 5 loại sự kiện `user_task`, `assistant_action`, `observation`, `error`, `final_answer` kèm `metadata` và `timestamp` (UTC). Hàm `get_entries()` trả bản sao để tránh mutate ngoài ý muốn.
2. **Chuyển đổi sang ngữ cảnh Gemini (`to_llm_messages()`)**:
   - `user_task`, `observation`, `error` → role `"user"`.
   - `assistant_action` → role `"model"` (JSON gốc model vừa phát ra).
   - Tự động bỏ qua `final_answer` đứng ngay sau `assistant_action(final_answer)` để tránh lặp context cho LLM (vẫn giữ nguyên trong `get_entries()`).
   - Tự động gộp các message liên tiếp cùng role (vd: `user_task` + `error` khi parse JSON thất bại ở lượt đầu) nhằm đảm bảo luôn tuân thủ quy tắc luân phiên `user` / `model` của Gemini API.

---

### C. Chi tiết 3 Built-in Tools & Bảo mật (`tools.py`)

Tất cả `input_schema` đều bật `ConfigDict(extra="forbid")` để chặn ngay nếu LLM tự bịa tên tham số sai.

| Tool | Input Schema | Output | Cơ chế an toàn |
|---|---|---|---|
| `calculator` | `expression: str` (1–500 ký tự) | Chuỗi số gọn (`5050`, `0.3`, `7.14`) | **AST Evaluator thuần Python (cấm `eval()`)**: chỉ cho phép `+ - * / // % ** ()`, hằng số `pi`/`e`, hàm `abs`/`round`/`sqrt`/`min`/`max`/`pow`. Chặn > 100 AST nodes, chặn số mũ lớn (`abs(exp) > 1000` hoặc độ lớn > `10^300` như `9**9**9`), chặn boolean/chia 0/số phức. |
| `datetime` | `timezone_name: str \| None` | JSON (`iso`, `date`, `time`, `weekday`, `timezone`) | Hỗ trợ giờ hệ thống, `UTC`/`GMT`/`Z`, offset cố định (`+07:00`, `-05:00`) và IANA timezone (`zoneinfo`). Validate biên giờ/phút chặt chẽ. |
| `text_analyzer` | `text: str`, `top_n_words: int = 5` (1–20) | JSON (`char_count`, `char_count_no_spaces`, `word_count`, `line_count`, `sentence_count`, `top_words`, `estimated_reading_time_seconds`) | Regex Unicode (`\b\w+\b`) đếm chính xác tiếng Việt và tiếng Anh. |

**Cơ chế Timeout tương thích Windows (`ToolExecutor`):**
- Sử dụng `ThreadPoolExecutor(max_workers=1)` kết hợp `future.result(timeout=10.0)` và `executor.shutdown(wait=False, cancel_futures=True)` trong khối `finally` — đảm bảo hàm `execute()` trả lỗi timeout ngay lập tức thay vì bị block chờ thread kết thúc trên Windows.

---

### D. Reliability & Guardrails (`llm.py` & `agent.py`)

| Cơ chế | Giá trị mặc định | Hành vi chi tiết |
|---|---|---|
| **Max iterations** | `6` | Đủ cho 5 lượt gọi tool liên tiếp + 1 lượt tổng hợp `final_answer`. |
| **Max tool calls** | `5` | Khi chạm trần, hệ thống gửi thông báo yêu cầu LLM dừng gọi tool và tổng hợp `final_answer`. |
| **Tool timeout** | `10.0s` | Trả về `ToolResult(success=False, error="...timed out...")` để LLM xử lý tiếp. |
| **API request timeout** | `30.0s` | Truyền vào `types.HttpOptions(timeout=30000)` (ms) của `google-genai`. |
| **API retry backoff** | `2` lần retry (tổng 3 lần thử) | Exponential backoff (`1s → 2s`) cho lỗi tạm thời (`408`, `429`, `500`, `502`, `503`, `504`, timeout/lỗi mạng). **Fail-fast không retry** với lỗi cố định (`400`, `401`, `403`, `404`). |
| **Self-correction (JSON lỗi)** | Tối đa `2` lần liên tiếp | Đưa `ActionParseError` vào `Memory` (`source="action_parser"`) để LLM tự sửa JSON ở lượt kế tiếp; reset về 0 ngay khi parse hợp lệ. |
| **Self-correction (Tool lỗi)** | Tối đa `3` lần liên tiếp | Đưa lỗi tool vào `Memory` (`source="tool_execution"`) để LLM điều chỉnh tham số/công thức; dừng an toàn nếu lặp lỗi 3 lần liên tiếp. |
| **Tool permissions** | Allowlist (`ToolRegistry`) | Từ chối mọi tool chưa đăng ký, cấm thực thi mã Python tùy ý. |

---

### E. Lịch sử phát triển & Lộ trình nâng cấp

**Hoàn thành NOVA v1.0 (`tag: v1.0.0`):**
- `feat/stage-1-contract-prompt` — `AgentAction`, `prompts.py`, `LLMClient` & `GeminiLLM`
- `feat/stage-2-memory` — `MemoryEntry`, `Memory` & Gemini multi-turn formatter
- `feat/stage-3-tools` — `Tool`, `ToolRegistry`, `ToolExecutor` & 3 built-in tools
- `feat/stage-4-agent-loop` — `NovaAgent` multi-step loop & Rich CLI
- `feat/stage-5-reliability` — Retry backoff, self-correction & guardrails
- `test/stage-6-tests-docs` — 71 offline Pytest tests & tài liệu v1.0

**Định hướng tiếp theo (chưa triển khai trong v1.0):**
- **NOVA v2 – Persistent Agent**: Persistent Memory (SQLite/PostgreSQL), Task Planning, quản lý tool động.
- **NOVA v3 – Advanced Agent**: RAG, MCP (Model Context Protocol), Human-in-the-loop, Evaluation harness.
- **NOVA v4 – Multi-Agent**: Multi-Agent Coordination, Delegation, Workflow orchestration.
