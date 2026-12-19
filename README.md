# NOVA – Mini Autonomous Agent (v1.0)

Mini Autonomous Agent tự xây dựng từ lõi bằng Python và Google Gemini API (không dùng framework Agent có sẵn), tập trung nắm vững Agent Loop: **Reasoning → Action → Tool Execution → Observation → Memory**.

## Cấu trúc dự án

```text
novagents/
├── main.py            # CLI entry point (Rich)
├── agent.py           # Agent Controller & Agent Loop
├── llm.py             # Giao tiếp Google Gemini API
├── tools.py           # Tool interface, Registry & Execution (Calculator, DateTime, Text Analyzer)
├── memory.py          # In-memory history (task, action, observation)
├── prompts.py         # System prompt & hướng dẫn hành vi
├── tests/
│   ├── __init__.py
│   ├── test_agent.py  # Unit & multi-step tests cho Agent Loop
│   └── test_tools.py  # Unit tests cho Tools & Validation
├── .env.example       # Mẫu biến môi trường
├── .gitignore
└── requirements.txt
```

## Lộ trình

- [ ] **M0** – Environment Setup & Gemini API connectivity
- [ ] **M1** – Agent Core (`AgentAction`, Controller, Basic Loop)
- [ ] **M2** – Tool System (Interface, Registry, Executor, 3 Tools)
- [ ] **M3** – Memory & Observation (Multi-step Tool Calling)
- [ ] **M4** – Reliability (Error handling, Retry, Timeout, Limits)
- [ ] **M5** – Testing & Documentation
