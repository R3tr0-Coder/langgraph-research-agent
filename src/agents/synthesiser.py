"""
src/agents/synthesiser.py

Synthesiser node: the final reasoning step that reads all messages in state
(including tool results) and produces a clean, well-structured answer for the
user.

This separation of concerns — "gather facts" (Researcher) vs "write answer"
(Synthesiser) — is a common pattern in production agentic systems because it:

1. Keeps the Researcher focused on tool-use strategy, not prose quality.
2. Lets you swap in a cheaper/faster model for synthesis if needed.
3. Makes the graph easier to evaluate — you can check Researcher tool calls
   and Synthesiser outputs independently.
"""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.graph.state import AgentState

logger = logging.getLogger(__name__)

# ── LLM ─────────────────────────────────────────────────────────────────────
# Lazy singleton — avoids import-time credential check in test environments.

_llm: "ChatOpenAI | None" = None


def _get_llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(model="gpt-4o", temperature=0.2)
    return _llm

# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM = """\
You are a helpful research assistant synthesising information for the user.

You have access to the full conversation history, including any tool results
gathered by the research stage.  Your job is to write a clear, accurate, and
well-structured answer.

Guidelines
----------
- Write for a technically literate audience but avoid unnecessary jargon.
- If tool results contain conflicting information, acknowledge the discrepancy.
- Cite the sources from tool results where relevant (tool name + query used).
- If the research stage hit an error, say so transparently and share what you
  do know from training data, clearly flagged as potentially out-of-date.
- For chitchat or memory-only intents, answer conversationally without citing
  tools that were not actually called.
- Keep the response concise but complete — prefer bullet points for lists of
  facts, prose for nuanced explanations.
"""


# ── Node ─────────────────────────────────────────────────────────────────────

def synthesiser_node(state: AgentState) -> dict:
    """
    Synthesise a final user-facing answer from the accumulated state.

    Reads ``state["error"]`` to surface graceful error messages when the
    Researcher failed, and writes ``state["final_answer"]`` so callers can
    extract the answer without parsing the full message list.
    """
    error = state.get("error", "")
    if error:
        logger.warning("Synthesising despite upstream error: %s", error)

    messages = [SystemMessage(content=_SYSTEM)] + list(state["messages"])

    try:
        response: AIMessage = _get_llm().invoke(messages)
    except Exception as exc:
        logger.error("Synthesiser LLM call failed: %s", exc)
        fallback = (
            "I encountered an error while preparing your answer. "
            "Please try again or rephrase your question."
        )
        return {
            "final_answer": fallback,
            "messages": [AIMessage(content=fallback, name="synthesiser")],
        }

    answer = response.content
    logger.info("Synthesiser produced answer (%d chars)", len(answer))

    # Tag the message with name="synthesiser" so it's easy to filter in tests
    tagged = AIMessage(content=answer, name="synthesiser")

    return {
        "final_answer": answer,
        "messages": [tagged],
    }
