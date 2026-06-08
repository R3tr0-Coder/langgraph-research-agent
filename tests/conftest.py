"""
tests/conftest.py

Shared fixtures for the test suite.

Design principles
-----------------
- All fixtures use ``:memory:`` SQLite so tests never write to disk.
- LLM calls are mocked with deterministic responses to keep tests fast,
  free, and repeatable in CI without API keys.
- The ``graph`` fixture returns a real compiled StateGraph wired with mock
  nodes so graph traversal logic is tested, not LLM behaviour.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.graph.state import AgentState


# ── State factory ─────────────────────────────────────────────────────────────

def make_state(
    messages: list | None = None,
    intent: str = "unknown",
    research_iterations: int = 0,
    final_answer: str = "",
    error: str = "",
) -> AgentState:
    """Create a minimal valid AgentState for unit tests."""
    return AgentState(
        messages=messages or [],
        intent=intent,
        research_iterations=research_iterations,
        final_answer=final_answer,
        error=error,
    )


# ── LLM mock helpers ─────────────────────────────────────────────────────────

def mock_llm_response(content: str, tool_calls: list | None = None) -> AIMessage:
    """Return an AIMessage that mimics a real LLM response."""
    msg = AIMessage(content=content)
    if tool_calls:
        msg.tool_calls = tool_calls
    return msg


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def human_message():
    return HumanMessage(content="What is the capital of Malaysia?")


@pytest.fixture
def base_state(human_message):
    return make_state(messages=[human_message])


@pytest.fixture
def research_state(human_message):
    return make_state(messages=[human_message], intent="research")


@pytest.fixture
def memory_state(human_message):
    ai_msg = AIMessage(content="Kuala Lumpur is the capital of Malaysia.")
    return make_state(
        messages=[human_message, ai_msg],
        intent="memory",
    )
