"""
src/agents/router.py

Router node: classifies the user's latest message into one of three intents
so the graph can take the cheapest path to an answer.

Intent taxonomy
---------------
research   – needs external tool calls (web search, Wikipedia, etc.)
memory     – can be answered from the conversation history already in state
chitchat   – casual / meta question that needs no retrieval
unknown    – fallback; treated as 'research' by the edge condition
"""

from __future__ import annotations

import json
import logging
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.graph.state import AgentState

logger = logging.getLogger(__name__)

# ── LLM ─────────────────────────────────────────────────────────────────────
# Lazy singleton — instantiated on first call so the module can be imported
# in tests without a live API key (tests patch _get_llm() or _llm directly).

_llm: "ChatOpenAI | None" = None


def _get_llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return _llm

# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM = """\
You are an intent classifier for a research assistant.

Given the conversation history and the user's latest message, output a single
JSON object with exactly one key: "intent".

Valid values for "intent":
  "research"  – the question requires fetching current or factual information
                 from external sources (news, data, specific facts, how-to).
  "memory"    – the question can be answered from information already present
                 in this conversation (follow-up, clarification, reference to
                 something mentioned earlier).
  "chitchat"  – casual greeting, meta question about the assistant, or
                 anything that needs no retrieval at all.

Respond with ONLY the JSON, no prose, no markdown fences.
Example: {"intent": "research"}
"""


# ── Node ─────────────────────────────────────────────────────────────────────

def router_node(state: AgentState) -> dict:
    """
    Classify the user's intent and update AgentState accordingly.

    This is a *pure* classification step — it adds an AIMessage summarising
    the routing decision so the decision is visible in the message trace,
    and it sets ``state["intent"]`` for the downstream conditional edge.
    """
    messages = [SystemMessage(content=_SYSTEM)] + list(state["messages"])

    try:
        response = _get_llm().invoke(messages)
        raw = response.content.strip()
        parsed = json.loads(raw)
        intent: Literal["research", "memory", "chitchat", "unknown"] = parsed.get(
            "intent", "unknown"
        )
    except (json.JSONDecodeError, KeyError, Exception) as exc:
        logger.warning("Router classification failed (%s) — defaulting to research", exc)
        intent = "research"

    logger.info("Router classified intent as: %s", intent)

    return {
        "intent": intent,
        "research_iterations": 0,  # reset loop counter for each new turn
        # Surface the routing decision as a trace-visible message
        "messages": [
            AIMessage(
                content=f"[Router] Intent classified as '{intent}'",
                name="router",
            )
        ],
    }
