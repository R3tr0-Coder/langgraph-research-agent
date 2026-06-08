"""
src/graph/builder.py

Assembles the LangGraph StateGraph:

    Router ──(research)──▶ Researcher ──▶ Tools ──▶ Researcher (loop)
      │                                                     │
      │                                            (done / max loops)
      │                                                     │
      └──(memory / chitchat)──────────────────────▶ Synthesiser ──▶ END

The graph is compiled with a SqliteSaver checkpointer so state persists
across Python sessions keyed on ``thread_id``.
"""

from __future__ import annotations

import logging
from typing import Literal

from langchain_core.messages import ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from src.agents.researcher import build_researcher_node
from src.agents.router import router_node
from src.agents.synthesiser import synthesiser_node
from src.graph.state import AgentState
from src.memory.store import get_checkpointer
from src.tools import TOOLS

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

MAX_RESEARCH_ITERATIONS = 5  # guard against infinite tool-call loops


# ── Edge conditions ──────────────────────────────────────────────────────────

def route_after_router(
    state: AgentState,
) -> Literal["researcher", "synthesiser"]:
    """
    Conditional edge leaving the Router node.

    If the intent is 'research', hand off to the Researcher so it can call
    tools.  For 'memory' and 'chitchat' the Synthesiser can answer directly
    from existing messages.
    """
    if state["intent"] == "research":
        logger.debug("Router → Researcher")
        return "researcher"
    logger.debug("Router → Synthesiser (intent=%s)", state["intent"])
    return "synthesiser"


def should_continue(
    state: AgentState,
) -> Literal["tools", "synthesiser"]:
    """
    Conditional edge leaving the Researcher node.

    If the LLM produced tool calls AND we haven't hit the loop cap, execute
    the tools and come back to the Researcher.  Otherwise hand off to the
    Synthesiser.
    """
    last_msg = state["messages"][-1]
    iterations = state.get("research_iterations", 0)

    has_tool_calls = bool(getattr(last_msg, "tool_calls", None))
    under_cap = iterations < MAX_RESEARCH_ITERATIONS

    if has_tool_calls and under_cap:
        logger.debug(
            "Researcher → Tools (iteration %d/%d)",
            iterations + 1,
            MAX_RESEARCH_ITERATIONS,
        )
        return "tools"

    if not under_cap:
        logger.warning("Max research iterations reached — forcing synthesis")

    logger.debug("Researcher → Synthesiser")
    return "synthesiser"


# ── Graph construction ───────────────────────────────────────────────────────

def build_graph(db_path: str = "memory.db") -> "CompiledGraph":  # noqa: F821
    """
    Build and compile the research agent graph.

    Parameters
    ----------
    db_path:
        Path to the SQLite file used for conversation checkpointing.
        Defaults to ``memory.db`` in the working directory.

    Returns
    -------
    CompiledGraph
        A compiled LangGraph graph ready to invoke or stream.
    """
    researcher_node = build_researcher_node(TOOLS)
    tool_node = ToolNode(TOOLS)

    graph = StateGraph(AgentState)

    # ── Register nodes ───────────────────────────────────────────────────────
    graph.add_node("router", router_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("tools", tool_node)
    graph.add_node("synthesiser", synthesiser_node)

    # ── Entry point ──────────────────────────────────────────────────────────
    graph.set_entry_point("router")

    # ── Edges ────────────────────────────────────────────────────────────────
    graph.add_conditional_edges(
        "router",
        route_after_router,
        {"researcher": "researcher", "synthesiser": "synthesiser"},
    )

    graph.add_conditional_edges(
        "researcher",
        should_continue,
        {"tools": "tools", "synthesiser": "synthesiser"},
    )

    # After tools run, always return to the Researcher for another LLM pass
    graph.add_edge("tools", "researcher")

    # Synthesiser is always the terminal node
    graph.add_edge("synthesiser", END)

    # ── Compile with persistent checkpointer ─────────────────────────────────
    checkpointer = get_checkpointer(db_path)
    compiled = graph.compile(
        checkpointer=checkpointer,
        # Uncomment the line below to enable human-in-the-loop approval
        # before every Researcher invocation:
        # interrupt_before=["researcher"],
    )

    logger.info("Graph compiled successfully (db=%s)", db_path)
    return compiled
