# NOVA – Autonomous Agent (v1.0 Single Agent & v2.0 Multi-Agent)

> Tự xây dựng hệ thống **AI Agent từ con số 0** bằng **Python 3.12+** và **Google Gemini API (`google-genai`)** — không sử dụng LangChain, LangGraph hay framework Agent có sẵn.
> Hỗ trợ cả **v1.0 (Single Agent)** để học trọn lõi Agent Loop và **v2.0 (Multi-Agent Cha – Con)** chuyên cho **Coding & Automation an toàn** trong sandbox.

> [!WARNING]
> **Cảnh báo & Lưu ý an toàn trước khi pull về chạy thử**
>
> 1. **Mục đích học tập & thử nghiệm (Không dùng bừa cho Production)**: NOVA là dự án nghiên cứu kiến trúc AI Agent từ lõi (v1–v2). LLM có thể suy luận sai hoặc tạo code chưa hoàn hảo — luôn tự kiểm tra lại kết quả trước khi sử dụng thực tế.
> 2. **An toàn thư mục làm việc (`--workspace`)**: Chế độ Multi-Agent có quyền tạo/sửa file và chạy lệnh kiểm thử (`pytest`, `python`, `git`). Luôn chạy thử trong thư mục mặc định `./sandbox` — **không trỏ `--workspace` vào thư mục chứa dữ liệu quan trọng hoặc dự án chưa commit/backup Git**.
> 3. **Duyệt thủ công HITL (`[y/N]`)**: Mặc định NOVA dừng lại hỏi xác nhận trước mọi thao tác `WRITE` và `EXECUTE`. Chỉ dùng cờ `--auto-approve` trong sandbox hoàn toàn tách biệt; **không nên tự ý gỡ bỏ `WorkspaceGuard`, allowlist lệnh hay `ExecutionBudget`** khi chưa chạy trong Docker/VM cô lập.
> 4. **Tránh lạm dụng & test quá tải (API Key & Quota)**: Không bao giờ commit file `.env`. Chế độ Multi-Agent gọi nhiều lượt Gemini trong 1 nhiệm vụ (mặc định giới hạn tối đa `25` lượt/task qua `ExecutionBudget`) — tránh chạy vòng lặp stress-test liên tục với API thật gây cạn quota hoặc phát sinh chi phí ngoài ý muốn.
> 5. **Chạy kiểm thử offline trước**: Luôn ưu tiên chạy `pytest -v` trước (119 test cases chạy 100% offline với mock LLM, không cần API key và không tốn quota) để kiểm tra môi trường trước khi chạy live.

---

## Mục lục

1. [Giới thiệu](#1-giới-thiệu)
2. [Kiến trúc hệ thống](#2-kiến-trúc-hệ-thống)
3. [Cách sử dụng chi tiết](#3-cách-sử-dụng-chi-tiết)
4. [Chi tiết kỹ thuật & Mở rộng](#4-chi-tiết-kỹ-thuật--mở-rộng)

---

## 1. Giới thiệu

**NOVA** được xây dựng qua 2 phiên bản nối tiếp nhau mà không đập đi viết lại lõi:

- **NOVA v1.0 (Single Agent)**: 1 bộ não (`NovaAgent`) nắm trọn 6 thành phần cốt lõi — *LLM Reasoning, Agent Loop, Tool Calling, Tool Execution, Observation, Memory* — kèm 3 tools mặc định (`calculator`, `datetime`, `text_analyzer`).
- **NOVA v2.0 (Multi-Agent Cha – Con)**: Nhân bản chính lõi `NovaAgent` theo mô hình **Orchestrator – Workers (Agent-as-a-Tool)** phổ biến (tương tự `smolagents`, OpenAI Agents SDK):
  - **1 Agent Cha (`manager`)**: lập kế hoạch, chia nhỏ bài toán, giao việc cho đúng Con, điều phối vòng lặp sửa lỗi và tổng hợp câu trả lời cuối.
  - **4 Agent Con chuyên biệt** theo nguyên tắc quyền tối thiểu (*Least Privilege*):
    1. `research_agent` *(READ_ONLY)* — khám phá cấu trúc thư mục, tìm kiếm & đọc code.
    2. `coder_agent` *(WRITE + HITL)* — tạo mới và chỉnh sửa code trong sandbox.
    3. `qa_agent` *(EXECUTE + HITL)* — chạy `pytest`, `unittest`, `git diff/status` để xác nhận kết quả.
    4. `utility_agent` *(READ_ONLY)* — tính toán, ngày giờ và thống kê văn bản (kế thừa v1).

### Công nghệ sử dụng

| Hạng mục | Công nghệ |
|---|---|
| Ngôn ngữ | Python 3.12+ |
| LLM & SDK | Google Gemini API (`google-genai`) |
| Schema & Validation | Pydantic v2 |
| Cấu hình môi trường | `python-dotenv` |
| Giao diện dòng lệnh | `Rich` (Tree/Panel thụt lề Cha → Con + HITL prompt) |
| Kiểm thử | `pytest` (toàn bộ suite chạy **offline**, không tốn API quota) |

---

## 2. Kiến trúc hệ thống

### Nguyên tắc thiết kế

> **Gemini quyết định hành động — NOVA kiểm soát toàn bộ việc thực thi.**

### Sơ đồ Multi-Agent Cha – Con (v2.0)

```text
                                 USER TASK
                                     │
                                     ▼
                    ┌────────────────────────────────┐
                    │   ManagerAgent (Cha / Lead)    │
                    │  • Lập kế hoạch & chia việc    │
                    │  • Điều phối vòng Coder ↔ QA   │
                    │  • Tổng hợp kết quả cuối       │
                    └───────────────┬────────────────┘
                                    │ Gọi Con như gọi Tool (SubAgentTool)
          ┌─────────────────────────┼─────────────────────────┬────────────────────┐
          ▼                         ▼                         ▼                    ▼
┌───────────────────┐     ┌───────────────────┐     ┌───────────────────┐  ┌──────────────────┐
│  research_agent   │     │    coder_agent    │     │     qa_agent      │  │  utility_agent   │
│    (READ_ONLY)    │     │  (WRITE + HITL)   │     │ (EXECUTE + HITL)  │  │   (READ_ONLY)    │
├───────────────────┤     ├───────────────────┤     ├───────────────────┤  ├──────────────────┤
│ • list_files      │     │ • read_file       │     │ • read_file       │  │ • calculator     │
│ • read_file       │     │ • write_file      │     │ • run_safe_cmd    │  │ • datetime       │
│ • search_code     │     │ • edit_file       │     │   (pytest/git)    │  │ • text_analyzer  │
└─────────┬─────────┘     └─────────┬─────────┘     └─────────┬─────────┘  └────────┬─────────┘
          └─────────────────────────┴────────────┬────────────┴─────────────────────┘
                                                 ▼
                            ┌────────────────────────────────────────┐
                            │   Security & Runtime Guardrails        │
                            │ • WorkspaceGuard (khóa trong sandbox/) │
                            │ • PermissionLevel + HITL [y/N]         │
                            │ • ExecutionBudget (depth/cycle/quota)  │
                            │ • Hierarchical AgentEvent (Rich Tree)  │
                            └────────────────────────────────────────┘
```

### Cấu trúc thư mục

```text
novagents/
├── main.py                     # CLI hỗ trợ --mode multi|single, --workspace, --auto-approve, HITL
├── agent.py                    # Lõi NovaAgent, AgentAction, ExecutionBudget, AgentEvent
├── llm.py                      # LLMClient Protocol & GeminiLLM (timeout + retry backoff)
├── memory.py                   # In-memory history cô lập cho từng Agent + Gemini role formatter
├── prompts.py                  # System prompt gốc + hỗ trợ role_instruction theo vai
├── tools.py                    # Tool, PermissionLevel, ApprovalHandler, ToolRegistry, ToolExecutor & 3 tools v1
├── toolkit/                    # Kho tool mở rộng — dễ thêm Web/Git/DB/MCP về sau
│   ├── __init__.py
│   ├── subagent_tool.py        # SubAgentTool: bọc NovaAgent Con thành Tool + SubAgentReport cô lập context
│   ├── workspace_guard.py      # Chốt chặn sandbox (chống ../, đường dẫn tuyệt đối, .env, .git, *.key)
│   ├── filesystem_tools.py     # list_files, read_file, search_code, write_file, edit_file
│   └── command_tools.py        # run_safe_command (shell=False, allowlist pytest/python/git read-only)
├── agents/                     # Đội hình Multi-Agent v2
│   ├── __init__.py
│   ├── role_prompts.py         # Prompt chuyên biệt cho Manager, Research, Coder, QA, Utility
│   ├── specialists.py          # Factory 4 Con theo nguyên tắc Least Privilege
│   └── manager.py              # Factory ManagerAgent + MultiAgentSystem (hỗ trợ model routing Cha/Con)
├── tests/
│   ├── test_tools.py           # Unit tests 3 tools v1, bảo mật AST & timeout
│   ├── test_agent.py           # Unit & loop tests Single Agent, Memory, LLM retry & CLI v1
│   ├── test_coding_tools.py    # Unit tests WorkspaceGuard, 5 filesystem tools, safe command & HITL
│   └── test_multi_agent.py     # Integration tests Cha–Con, Coder↔QA loop, cycle/depth/budget & CLI v2
├── .env.example
├── .gitignore                  # Chặn .env*, .venv/, sandbox/, logs/, cache...
└── requirements.txt
```

---

## 3. Cách sử dụng chi tiết

### Bước 1: Cài đặt môi trường

#### Windows PowerShell
```powershell
git clone https://github.com/QCuong-SW/novagents.git
cd novagents
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Cấu hình `.env`

```powershell
Copy-Item .env.example .env
```

Mở `.env` và điền `GEMINI_API_KEY` lấy từ [Google AI Studio](https://aistudio.google.com/apikey):

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.1-flash-lite

# Tùy chọn tách riêng model cho Cha (suy luận mạnh) và Con (nhanh/rẻ)
# GEMINI_MANAGER_MODEL=gemini-3.1-flash-lite
# GEMINI_WORKER_MODEL=gemini-3.1-flash-lite
```

---

### Bước 3: Chạy NOVA v2 (Multi-Agent Mode — mặc định)

Mặc định NOVA khóa toàn bộ Coding Tools trong thư mục **`./sandbox`** (tự tạo nếu chưa có và được `.gitignore` bỏ qua để bảo vệ máy thật), đồng thời bật **HITL `[y/N]`** hỏi duyệt trước mọi lệnh ghi file hoặc chạy command.

#### Chạy 1 nhiệm vụ trực tiếp (Single-shot)
```powershell
# Coding trong sandbox (có hỏi duyệt [y/N] trước mỗi lần sửa file / chạy pytest)
python main.py "Tạo file math_utils.py có hàm factorial(n) và test_math_utils.py rồi chạy pytest xác nhận."

# Chỉ định thư mục workspace riêng và bật tự duyệt trong sandbox
python main.py --workspace ./sandbox/my_app --auto-approve "Tìm và sửa bug trong calc.py rồi chạy pytest xác nhận."

# Nhiệm vụ tính toán / phân tích chữ (Manager tự giao cho utility_agent)
python main.py "Đếm số từ trong 'NOVA v2 Multi-Agent' rồi nhân số từ với 125."
```

#### Chạy chế độ tương tác (Interactive REPL)
```powershell
python main.py
```

Lệnh hỗ trợ trong REPL Multi-Agent:
- `/agents` — xem bảng đội hình 4 Con, quyền hạn và danh sách tool từng Con.
- `/help` — xem hướng dẫn nhanh.
- `exit` / `quit` — thoát chương trình.

---

### Bước 4: Chạy NOVA v1 (Single Agent Mode)

```powershell
# Single-shot v1
python main.py --mode single "Tính tổng từ 1 đến 100, sau đó bình phương kết quả."

# REPL v1 (hỗ trợ /tools, /help, exit)
python main.py --mode single
```

---

### Bước 5: Chạy bộ kiểm thử tự động (Pytest — 100% Offline)

```powershell
# Chạy toàn bộ test suite (v1 + v2)
pytest -v

# Chạy riêng test Multi-Agent hoặc Coding Tools
pytest tests/test_multi_agent.py -v
pytest tests/test_coding_tools.py -v
```

---

## 4. Chi tiết kỹ thuật & Mở rộng

### A. Cơ chế cô lập & bảo vệ của Multi-Agent v2

| Cơ chế | Giá trị mặc định | Tác dụng |
|---|---|---|
| **Context Isolation (`SubAgentTool`)** | `max_summary_chars = 4000` | Mỗi lần Con chạy đều có `Memory` mới tinh; chỉ trả bản tóm tắt gọn (`SubAgentReport`) về cho Cha. |
| **ExecutionBudget** | `max_depth = 2`, `max_total_llm_calls = 25` | Dùng chung cho cả cây Cha + Con: chặn vòng gọi chéo (`A → B → A`), chặn gọi quá sâu và khống chế tổng lượt gọi API. |
| **WorkspaceGuard** | Khóa trong `--workspace` | Dùng `Path.resolve().is_relative_to(root)`: chặn `../`, đường dẫn tuyệt đối ngoài sandbox, `.git/`, `.env*`, `*.key`, `*.pem`, `credentials.json`. |
| **Permission Tiers + HITL** | `READ_ONLY` tự chạy; `WRITE`/`EXECUTE` hỏi `[y/N]` | Người dùng nhìn rõ Agent nào sắp sửa file gì / chạy lệnh gì trước khi cho phép (`--auto-approve` để tắt trong sandbox). |
| **Safe Command Allowlist** | `shell=False`, timeout `15s` | Chỉ cho `pytest`, `python -m pytest/unittest`, `python <script.py>` trong sandbox, `git status/diff/log`; chặn `;`, `&&`, `|`, `>`, `python -c`, `rm`, `git push/reset`. |
| **LLM Reliability (`llm.py`)** | timeout `30s`, `2` retries backoff | Tự retry lỗi tạm (`408/429/5xx`, timeout, `MALFORMED_RESPONSE`); fail-fast lỗi cố định (`400/401/403/404`). |

---

### B. Cách tự thêm Tool xịn mới vào `toolkit/` (Scale dễ dàng)

Để mở rộng NOVA thêm khả năng mới (vd: Web Search, Git Commit, SQL Read-only, hoặc MCP Adapter), chỉ cần **2 bước** mà không sửa lõi `agent.py`:

```python
from pydantic import BaseModel, ConfigDict, Field
from tools import PermissionLevel, Tool


class MyToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., min_length=1, description="Input query.")


class MyCustomTool(Tool):
    name = "my_custom_tool"
    description = "Describe clearly what this tool does."
    input_schema = MyToolInput
    permission = PermissionLevel.READ_ONLY  # hoặc WRITE / EXECUTE
    requires_approval = False               # đặt True nếu muốn hỏi [y/N]

    def execute(self, params: BaseModel) -> str:
        assert isinstance(params, MyToolInput)
        return f"Result for: {params.query}"
```

Sau đó đăng ký `registry.register(MyCustomTool())` vào đúng Agent Con phụ trách (hoặc tạo hẳn 1 Agent Con mới rồi bọc bằng `SubAgentTool` gắn vào `ManagerAgent`). Toàn bộ validation, timeout, HITL, budget và hiển thị Rich Tree sẽ tự động hoạt động!

---

### C. Lịch sử phiên bản & Định hướng tiếp theo

- **`v1.0.0`**: Single Agent Core (`prompts`, `llm`, `memory`, `tools`, `agent`, `main`) + 71 offline tests.
- **`v2.0.0`**: Multi-Agent Cha–Con (`Manager` + 4 Specialists), `SubAgentTool`, `WorkspaceGuard`, 5 Coding Tools, `RunSafeCommandTool`, HITL `[y/N]`, Rich Tree CLI & full offline test suite.
- **Định hướng tiếp theo (v2.1 / v3.0)**: Persistent Memory (SQLite), Context Compaction cho phiên chạy dài, Web Search tool, và MCP Client Adapter trong `toolkit/`.
