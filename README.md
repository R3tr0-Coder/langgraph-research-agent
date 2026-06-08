# 🔍 LangGraph Research Agent

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2.x-FF6B35?style=flat)](https://langchain-ai.github.io/langgraph/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3.x-1C3C3C?style=flat)](https://langchain.com)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991?style=flat&logo=openai)](https://openai.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-pytest-blue?style=flat&logo=pytest)](tests/)

A production-grade **multi-node agentic research assistant** built with LangGraph. Demonstrates stateful graph orchestration, persistent memory, tool use, and human-in-the-loop interrupts — the patterns that show up in every real enterprise AI deployment.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│                    LangGraph StateGraph                  │
│                                                         │
│  ┌──────────┐    ┌──────────┐    ┌──────────────────┐  │
│  │  Router  │───▶│Researcher│───▶│    Synthesiser   │  │
│  │  Node    │    │  Node    │    │      Node        │  │
│  └──────────┘    └──────────┘    └──────────────────┘  │
│       │               │                   │             │
│       │          ┌────▼────┐              │             │
│       │          │  Tools  │              │             │
│       │          │  Node   │              │             │
│       │          └─────────┘              │             │
│       │                                   │             │
│  ┌────▼────────────────────────────────── ▼──────────┐ │
│  │              Shared AgentState                     │ │
│  │   messages │ memory_store │ tool_calls │ metadata  │ │
│  └────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
    │
    ▼
Final Answer + Session Memory
```

### Nodes

| Node | Role |
|------|------|
| **Router** | Classifies intent, decides whether research is needed or memory suffices |
| **Researcher** | Calls tools (web search, Wikipedia, calculator) to gather facts |
| **Tools** | Executes tool calls returned by Researcher via `ToolNode` |
| **Synthesiser** | Distills raw tool outputs into a coherent, cited answer |

### Key Patterns Demonstrated

- **Stateful graph** — `AgentState` TypedDict flows through every node; no globals
- **Conditional edges** — `should_continue` decides Researcher → Tools → Researcher loops
- **Persistent memory** — `SqliteSaver` checkpointer stores conversation across turns
- **Human-in-the-loop** — `interrupt_before=["researcher"]` for optional approval gate
- **Tool use** — Tavily web search, Wikipedia lookup, Python REPL calculator
- **Streaming** — `.stream()` yields token-level deltas for real-time UX

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/R3tr0-Coder/langgraph-research-agent.git
cd langgraph-research-agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set environment variables

```bash
cp .env.example .env
# Fill in your keys — OPENAI_API_KEY is required; TAVILY_API_KEY for live search
```

### 3. Run the CLI

```bash
python -m scripts.run_agent
```

### 4. Run tests

```bash
pytest tests/ -v
```

---

## Project Structure

```
langgraph-research-agent/
├── src/
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── router.py          # Intent classification node
│   │   ├── researcher.py      # Tool-calling LLM node
│   │   └── synthesiser.py     # Answer distillation node
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── web_search.py      # Tavily search wrapper
│   │   ├── wikipedia.py       # Wikipedia lookup tool
│   │   └── calculator.py      # Safe Python eval calculator
│   ├── memory/
│   │   ├── __init__.py
│   │   └── store.py           # SqliteSaver + thread ID management
│   └── graph/
│       ├── __init__.py
│       ├── state.py            # AgentState TypedDict
│       └── builder.py          # StateGraph construction & compilation
├── tests/
│   ├── conftest.py
│   ├── test_tools.py
│   ├── test_nodes.py
│   └── test_graph.py
├── scripts/
│   └── run_agent.py            # CLI entry point
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions: lint + test
├── .env.example
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Example Session

```
$ python -m scripts.run_agent

🔍 LangGraph Research Agent
Thread ID: abc-123 (memory persists across sessions)
Type 'exit' to quit, 'memory' to view session history.

You: What's the latest on OpenAI's o3 model?

[Router]  → needs_research: True
[Researcher] → calling web_search("OpenAI o3 model 2025")
[Tools]   → returned 3 results
[Researcher] → calling web_search("OpenAI o3 benchmark performance")
[Tools]   → returned 2 results
[Synthesiser] → drafting answer...
OpenAI's o3 model is their most capable reasoning model as of mid-2025...
[cited sources listed below]

You: How does that compare to what you told me earlier about o1?

[Router]  → needs_research: False  (memory sufficient)
[Synthesiser] → answering from session memory...

o1 was OpenAI's first dedicated reasoning model, released in late 2024...
```

---

## Extending

- **Add a node**: implement a function `(state: AgentState) -> dict`, register it with `graph.add_node("name", fn)`, wire edges.
- **Add a tool**: decorate with `@tool`, add to `TOOLS` list in `builder.py` — the Researcher picks it up automatically.
- **Swap LLM**: change `ChatOpenAI` to `ChatAnthropic`, `ChatGoogleGenerativeAI`, etc. — the graph is model-agnostic.
- **Persist to Postgres**: swap `SqliteSaver` for `PostgresSaver` from `langgraph-checkpoint-postgres`.

---

## License

MIT — use freely, attribution appreciated.
