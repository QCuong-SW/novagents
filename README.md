# NOVA – Mini Autonomous Agent (v1.0)

**NOVA** là một Mini Autonomous Agent tự xây dựng từ lõi bằng **Python 3.12+** và **Google Gemini API (`google-genai`)**, không dùng framework Agent có sẵn. Dự án tập trung làm rõ và triển khai trọn vẹn 6 thành phần cốt lõi của một AI Agent:

1. **LLM Reasoning** — nhận context có cấu trúc và suy luận hành động tiếp theo (`thought` + `action_type`).
2. **Agent Loop** — điều khiển vòng lặp *Reasoning → Action → Execution → Observation → Memory*.
3. **Tool Calling** — lựa chọn công cụ phù hợp theo allowlist & JSON Schema.
4. **Tool Execution** — validate tham số bằng Pydantic (`extra="forbid"`) và thực thi an toàn có timeout.
5. **Observation** — thu thập kết quả hoặc lỗi từ tool và đưa ngược lại cho LLM.
6. **Memory** — lưu lịch sử phiên làm việc trong RAM và định dạng thành multi-turn messages cho Gemini.

> **Nguyên tắc thiết kế:** *Gemini quyết định hành động, NOVA kiểm soát toàn bộ việc thực thi.*

---

## Kiến trúc tổng thể

```text
USER TASK
    │
    ▼
┌───────────────────┐
│   NOVA Agent Core │ ◄──────────────────────────┐
│    (agent.py)     │                            │
└─────────┬─────────┘                            │
          │ context (Memory.to_llm_messages)     │
          ▼                                      │
┌───────────────────┐                            │
│    Gemini API     │                            │
│     (llm.py)      │                            │
└─────────┬─────────┘                            │
          │ Structured JSON -> AgentAction       │
          ├─────────────────────┐                │
          ▼                     ▼                │
     tool_call             final_answer          │
          │                     │                │
          ▼                     ▼                │
   Allowlist + Schema     Return Answer          │
   Validation (tools.py)                         │
          │                                      │
          ▼                                      │
   Safe Execution (10s timeout)                  │
          │                                      │
          ▼                                      │
   Observation / Error ──► Memory Update ────────┘
```

---

## Cấu trúc dự án

```text
novagents/
├── main.py            # CLI giao diện Rich (single-shot & interactive REPL)
├── agent.py           # AgentAction schema, parser & NovaAgent multi-step loop
├── llm.py             # LLMClient Protocol & GeminiLLM (timeout + retry backoff)
├── tools.py           # Tool interface, Registry allowlist, Executor & 3 built-in tools
├── memory.py          # In-memory history & Gemini alternating-role formatter
├── prompts.py         # System prompt & hướng dẫn JSON Action
├── tests/
│   ├── __init__.py
│   ├── test_agent.py  # Unit & multi-step loop tests (offline với FakeLLM)
│   └── test_tools.py  # Unit tests cho 3 tools, bảo mật AST & timeout
├── .env.example       # Mẫu cấu hình môi trường
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Cài đặt & Cấu hình

### 1. Tạo môi trường ảo và cài dependencies (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Cấu hình biến môi trường

Sao chép `.env.example` thành `.env` và điền `GEMINI_API_KEY`:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```

---

## Cách sử dụng

### Chạy 1 nhiệm vụ trực tiếp

```powershell
python main.py "Tính tổng từ 1 đến 100, sau đó bình phương kết quả."
```

### Chạy chế độ tương tác (REPL)

```powershell
python main.py
```

Các lệnh hỗ trợ trong REPL:
- `/tools` — xem danh sách tools đang đăng ký.
- `/help` — hướng dẫn nhanh.
- `exit` / `quit` — thoát chương trình.

### Ví dụ luồng Multi-step

```text
You> Tính tổng từ 1 đến 100, sau đó bình phương kết quả.
Step 1 • Tool Call    -> calculator({"expression": "100 * 101 / 2"}) -> Observation: 5050
Step 2 • Tool Call    -> calculator({"expression": "5050 ** 2"})     -> Observation: 25502500
Step 3 • Final Answer -> Kết quả là 25,502,500.
```

---

## 3 Built-in Tools & Ràng buộc v1.0

| Tool | Chức năng | Cơ chế an toàn |
|---|---|---|
| `calculator` | Tính biểu thức toán học (`+ - * / // % ** ()`, `pi`, `e`, `abs`, `round`, `sqrt`, `min`, `max`, `pow`) | AST parser an toàn (**không dùng `eval()`**), giới hạn 100 AST nodes, chặn số mũ lớn (`9**9**9`), chặn boolean/chia 0 |
| `datetime` | Lấy ngày giờ, thứ, ISO và múi giờ (`local`, `UTC`, `+07:00`, IANA) | Validate offset/timezone qua Pydantic & `zoneinfo` |
| `text_analyzer` | Đếm ký tự, từ (hỗ trợ Unicode tiếng Việt), dòng, câu, top từ lặp, thời gian đọc | Validate độ dài & giới hạn `top_n_words` (1–20) |

### Guardrails mặc định

| Hạng mục | Giá trị |
|---|---|
| Execution mode | Single Agent, Sequential Tool Calling |
| Max iterations | `6` *(đủ 1 lượt tổng hợp `final_answer` sau 5 tool calls)* |
| Max tool calls | `5` |
| Tool timeout | `10s` *(non-blocking `ThreadPoolExecutor`, tương thích Windows)* |
| API timeout & retry | `30s`, tối đa `2` lần retry exponential backoff cho `408/429/5xx`; fail-fast cho `400/401/403/404` |
| Self-correction limits | Tối đa `2` lỗi JSON liên tiếp, `3` lỗi tool liên tiếp |
| Tool permissions | Allowlist (`ToolRegistry`), cấm thực thi Python code tùy ý |

---

## Chạy kiểm thử (Pytest)

Toàn bộ bộ test chạy hoàn toàn **offline** (dùng `FakeLLM` + Dependency Injection, không tốn API quota):

```powershell
pytest -v
```

---

## Tiến độ NOVA v1.0

- [x] **M0 / Stage 0** – Project structure, `.venv`, dependencies & `.gitignore`
- [x] **M1 / Stage 1** – `AgentAction` contract, `prompts.py`, `LLMClient` & `GeminiLLM`
- [x] **M3 / Stage 2** – Structured In-memory history & Gemini role formatter (`memory.py`)
- [x] **M2 / Stage 3** – `Tool` interface, `ToolRegistry`, `ToolExecutor` & 3 safe tools (`tools.py`)
- [x] **M1+M3 / Stage 4** – `NovaAgent` multi-step loop & Rich CLI (`agent.py`, `main.py`)
- [x] **M4 / Stage 5** – API retry backoff, self-correction loop & error guardrails
- [x] **M5 / Stage 6** – Offline Pytest suite & v1.0 documentation

## Định hướng tiếp theo

- **NOVA v2** – Persistent Memory, Task Planning, Tool Management.
- **NOVA v3** – RAG, MCP, Human-in-the-loop, Evaluation.
- **NOVA v4** – Multi-Agent Coordination, Delegation, Workflow.
