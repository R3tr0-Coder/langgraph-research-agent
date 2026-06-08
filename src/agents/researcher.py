"""
src/agents/researcher.py

Researcher node: an LLM bound to the full tool set that decides *which* tools
to call and *what arguments* to pass.  The node returns tool_calls; the
ToolNode in the graph executes them and passes results back here for another
reasoning pass.

The node tracks ``research_iterations`` so the ``should_continue`` edge
condition can enforce an upper-bound on tool-call loops.
"""

from __future__ import annotations

import logging
from typing import Callable, Sequence

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from src.graph.state import AgentState

logger = logging.getLogger(__name__)

# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM = """\
You are a meticulous research assistant with access to tools for searching the
web, looking up Wikipedia articles, and running arithmetic calculations.

Your job is to gather the information needed to answer the user's question
thoroughly and accurately.

Guidelines
----------
- Call tools to fetch facts rather than relying on your training data for
  anything that might have changed after your knowledge cutoff.
- You may call multiple tools in a single response if you need parallel data.
- After receiving tool results, decide whether you have enough information or
  need to search further.  When you have enough, stop calling tools — the next
  node will synthesise the final answer.
- Always prefer specific, targeted queries over vague ones.
- If a tool returns an error, try a different query or tool before giving up.
"""


# ── Factory ───────────────────────────────────────────────────────────────────

def build_researcher_node(tools: Sequence[BaseTool]) -> Callable[[AgentState], dict]:
    """
    Return a researcher node function bound to ``tools``.

    Using a factory keeps the node function pure and lets callers inject
    different tool sets (useful in tests).  The LLM is instantiated lazily
    inside the closure so that importing this module never requires a live
    API key (tests patch ChatOpenAI before calling this factory).
    """
    llm_with_tools = ChatOpenAI(model="gpt-4o", temperature=0).bind_tools(tools)

    def researcher_node(state: AgentState) -> dict:
        """
        Run one reasoning pass of the Researcher LLM.

        The node prepends a system prompt to the conversation history, calls
        the LLM (which may return tool_calls), and increments the iteration
        counter so the loop guard in ``should_continue`` works correctly.
        """
        messages = [SystemMessage(content=_SYSTEM)] + list(state["messages"])
        iterations = state.get("research_iterations", 0)

        logger.info("Researcher pass #%d", iterations + 1)

        try:
            response: AIMessage = llm_with_tools.invoke(messages)
        except Exception as exc:
            logger.error("Researcher LLM call failed: %s", exc)
            return {
                "error": str(exc),
                "messages": [
                    AIMessage(
                        content=f"[Researcher] Error during LLM call: {exc}",
                        name="researcher",
                    )
                ],
            }

        tool_names = (
            [tc["name"] for tc in response.tool_calls]
            if response.tool_calls
            else []
        )
        logger.debug(
            "Researcher response — tool_calls: %s",
            tool_names if tool_names else "none",
        )

        return {
            "messages": [response],
            "research_iterations": iterations + 1,
        }

    return researcher_node
