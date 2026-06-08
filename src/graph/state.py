"""
src/graph/state.py

Defines the shared AgentState that flows through every node in the graph.
Using TypedDict + Annotated lets LangGraph know how to merge partial updates
from each node (append-only for messages, replace for everything else).
"""

from __future__ import annotations

from typing import Annotated, Literal, Sequence

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """
    Central state object passed between every graph node.

    Fields
    ------
    messages:
        Full conversation history.  The ``add_messages`` reducer appends
        incoming messages rather than replacing the list, so each node only
        needs to return the *new* messages it produces.

    intent:
        Classification produced by the Router node.
        - "research"  → Researcher + Tools loop is invoked
        - "memory"    → answer is synthesised directly from existing messages
        - "chitchat"  → lightweight reply, no tool calls

    research_iterations:
        How many Researcher → Tools round-trips have happened this turn.
        Used by ``should_continue`` to enforce a max-loop guard.

    final_answer:
        Set by the Synthesiser node once an answer is ready.  Empty string
        while the graph is still running.

    error:
        Populated if a tool or node raises an unhandled exception so the
        Synthesiser can surface a graceful error message instead of crashing.
    """

    messages: Annotated[Sequence[BaseMessage], add_messages]
    intent: Literal["research", "memory", "chitchat", "unknown"]
    research_iterations: int
    final_answer: str
    error: str
