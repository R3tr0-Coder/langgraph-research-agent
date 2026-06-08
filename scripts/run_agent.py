"""
scripts/run_agent.py

CLI entry point for the LangGraph Research Agent.

Features
--------
- Streaming output with node-level labels
- Persistent memory across the session (SQLite)
- Thread ID displayed on startup; can be resumed by setting THREAD_ID env var
- Special commands: 'exit', 'memory', 'new', 'thread'

Usage
-----
    python -m scripts.run_agent
    THREAD_ID=<uuid> python -m scripts.run_agent   # resume a session
"""

from __future__ import annotations

import logging
import os
import sys

from langchain_core.messages import HumanMessage

# ── Logging setup (before any local imports) ─────────────────────────────────
log_level = os.getenv("LOG_LEVEL", "WARNING").upper()
logging.basicConfig(
    level=getattr(logging, log_level, logging.WARNING),
    format="%(levelname)s | %(name)s | %(message)s",
)

from src.graph.builder import build_graph  # noqa: E402
from src.memory.store import make_config, new_thread_id  # noqa: E402

# ── Constants ─────────────────────────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════════╗
║         🔍  LangGraph Research Agent                     ║
║                                                          ║
║  Commands:                                               ║
║    exit    → quit                                        ║
║    memory  → show conversation summary                   ║
║    new     → start a fresh session                       ║
║    thread  → print current thread ID                     ║
╚══════════════════════════════════════════════════════════╝
"""

# Node name → display label mapping
NODE_LABELS = {
    "router": "🔀 Router",
    "researcher": "🔬 Researcher",
    "tools": "🛠️  Tools",
    "synthesiser": "✍️  Synthesiser",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def print_separator():
    print("─" * 60)


def show_stream(graph, user_input: str, config: dict):
    """
    Invoke the graph in streaming mode and print node outputs as they arrive.
    Returns the final answer string.
    """
    inputs = {"messages": [HumanMessage(content=user_input)]}
    final_answer = ""

    for chunk in graph.stream(inputs, config=config, stream_mode="updates"):
        for node_name, node_output in chunk.items():
            label = NODE_LABELS.get(node_name, node_name)
            print(f"\n{label}", flush=True)

            messages = node_output.get("messages", [])
            for msg in messages:
                content = getattr(msg, "content", "")
                name = getattr(msg, "name", "")

                # Skip internal routing/trace messages in normal output
                if name in ("router",) and content.startswith("[Router]"):
                    intent = content.split("'")[1] if "'" in content else "?"
                    print(f"  intent → {intent}", flush=True)
                    continue

                if content:
                    print(f"  {content}", flush=True)

            # Capture the final answer
            if node_name == "synthesiser":
                final_answer = node_output.get("final_answer", "")

    return final_answer


def show_memory(graph, config: dict):
    """Print a condensed view of the conversation stored in the checkpointer."""
    try:
        state = graph.get_state(config)
        messages = state.values.get("messages", [])
        if not messages:
            print("  (no messages in memory for this thread)")
            return

        print(f"  {len(messages)} messages in session memory:\n")
        for i, msg in enumerate(messages, 1):
            role = type(msg).__name__.replace("Message", "")
            content = getattr(msg, "content", "")[:120]
            name = getattr(msg, "name", "")
            label = f"[{name}]" if name else f"[{role}]"
            print(f"  {i:>2}. {label:<16} {content}")
    except Exception as exc:
        print(f"  Could not retrieve memory: {exc}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(BANNER)

    db_path = os.getenv("DB_PATH", "memory.db")
    graph = build_graph(db_path=db_path)

    thread_id = os.getenv("THREAD_ID") or new_thread_id()
    config = make_config(thread_id)

    print(f"  Thread ID : {thread_id}")
    print(f"  Memory DB : {db_path}")
    print(f"  Resume    : THREAD_ID={thread_id} python -m scripts.run_agent")
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        # ── Special commands ─────────────────────────────────────────────────
        cmd = user_input.lower()

        if cmd == "exit":
            print("Goodbye!")
            break

        if cmd == "thread":
            print(f"  Current thread ID: {thread_id}")
            continue

        if cmd == "memory":
            print_separator()
            show_memory(graph, config)
            print_separator()
            continue

        if cmd == "new":
            thread_id = new_thread_id()
            config = make_config(thread_id)
            print(f"  Started new session. Thread ID: {thread_id}")
            continue

        # ── Normal query ─────────────────────────────────────────────────────
        print_separator()
        try:
            answer = show_stream(graph, user_input, config)
        except Exception as exc:
            print(f"\n⚠️  Error: {exc}")
            logging.exception("Unhandled graph error")
        print_separator()


if __name__ == "__main__":
    main()
