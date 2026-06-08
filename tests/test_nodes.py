"""
tests/test_nodes.py

Unit tests for the three agent nodes.

Each node is tested in isolation:
- The LLM factory (_get_llm) is patched so no API key is needed at import time
- State transitions (returned dicts) are asserted directly
- No actual API calls are made
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from tests.conftest import make_state


# ════════════════════════════════════════════════════════════════════════════
# Router node
# ════════════════════════════════════════════════════════════════════════════

class TestRouterNode:
    def _mock_router(self, content: str):
        """Return a patch context that makes _get_llm() return a mock."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content=content)
        return patch("src.agents.router._get_llm", return_value=mock_llm)

    def test_classifies_research_intent(self):
        with self._mock_router(json.dumps({"intent": "research"})):
            from src.agents.router import router_node
            state = make_state(messages=[HumanMessage(content="What is GPT-5?")])
            result = router_node(state)
        assert result["intent"] == "research"

    def test_classifies_memory_intent(self):
        with self._mock_router(json.dumps({"intent": "memory"})):
            from src.agents.router import router_node
            state = make_state(messages=[HumanMessage(content="What did you say earlier?")])
            result = router_node(state)
        assert result["intent"] == "memory"

    def test_classifies_chitchat_intent(self):
        with self._mock_router(json.dumps({"intent": "chitchat"})):
            from src.agents.router import router_node
            state = make_state(messages=[HumanMessage(content="Hello!")])
            result = router_node(state)
        assert result["intent"] == "chitchat"

    def test_falls_back_on_invalid_json(self):
        with self._mock_router("not valid json {{"):
            from src.agents.router import router_node
            state = make_state(messages=[HumanMessage(content="anything")])
            result = router_node(state)
        # Should default to "research" rather than crashing
        assert result["intent"] == "research"

    def test_resets_research_iterations(self):
        with self._mock_router(json.dumps({"intent": "research"})):
            from src.agents.router import router_node
            state = make_state(
                messages=[HumanMessage(content="New question")],
                research_iterations=3,
            )
            result = router_node(state)
        assert result["research_iterations"] == 0

    def test_appends_trace_message(self):
        with self._mock_router(json.dumps({"intent": "chitchat"})):
            from src.agents.router import router_node
            state = make_state(messages=[HumanMessage(content="Hey")])
            result = router_node(state)
        assert len(result["messages"]) >= 1
        assert "chitchat" in result["messages"][0].content


# ════════════════════════════════════════════════════════════════════════════
# Researcher node
# ════════════════════════════════════════════════════════════════════════════

class TestResearcherNode:
    def _build_node(self, llm_response: AIMessage):
        """Build a researcher node with a mocked LLM bound to tools."""
        mock_bound = MagicMock()
        mock_bound.invoke.return_value = llm_response

        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_bound

        with patch("src.agents.researcher.ChatOpenAI", return_value=mock_llm):
            from src.agents.researcher import build_researcher_node
            from src.tools import TOOLS
            node = build_researcher_node(TOOLS)
        return node

    def test_increments_iterations(self):
        response = AIMessage(content="I need to search for this.")
        response.tool_calls = []
        node = self._build_node(response)
        state = make_state(
            messages=[HumanMessage(content="What is LangGraph?")],
            intent="research",
            research_iterations=1,
        )
        result = node(state)
        assert result["research_iterations"] == 2

    def test_returns_message_with_tool_calls(self):
        response = AIMessage(content="")
        response.tool_calls = [
            {"name": "web_search", "args": {"query": "LangGraph"}, "id": "call_001"}
        ]
        node = self._build_node(response)
        state = make_state(
            messages=[HumanMessage(content="What is LangGraph?")],
            intent="research",
        )
        result = node(state)
        assert len(result["messages"]) == 1
        assert result["messages"][0].tool_calls[0]["name"] == "web_search"

    def test_handles_llm_exception(self):
        mock_bound = MagicMock()
        mock_bound.invoke.side_effect = RuntimeError("API timeout")
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_bound

        with patch("src.agents.researcher.ChatOpenAI", return_value=mock_llm):
            from src.agents.researcher import build_researcher_node
            from src.tools import TOOLS
            node = build_researcher_node(TOOLS)

        state = make_state(messages=[HumanMessage(content="anything")])
        result = node(state)
        assert result.get("error") != ""


# ════════════════════════════════════════════════════════════════════════════
# Synthesiser node
# ════════════════════════════════════════════════════════════════════════════

class TestSynthesiserNode:
    def _mock_synth(self, content: str):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content=content)
        return patch("src.agents.synthesiser._get_llm", return_value=mock_llm)

    def test_sets_final_answer(self):
        expected = "Kuala Lumpur is the capital of Malaysia."
        with self._mock_synth(expected):
            from src.agents.synthesiser import synthesiser_node
            state = make_state(
                messages=[HumanMessage(content="Capital of Malaysia?")],
                intent="memory",
            )
            result = synthesiser_node(state)
        assert result["final_answer"] == expected

    def test_tags_message_as_synthesiser(self):
        with self._mock_synth("Some answer."):
            from src.agents.synthesiser import synthesiser_node
            state = make_state(messages=[HumanMessage(content="?")])
            result = synthesiser_node(state)
        assert result["messages"][0].name == "synthesiser"

    def test_handles_llm_exception(self):
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = RuntimeError("overloaded")
        with patch("src.agents.synthesiser._get_llm", return_value=mock_llm):
            from src.agents.synthesiser import synthesiser_node
            state = make_state(messages=[HumanMessage(content="?")])
            result = synthesiser_node(state)
        # Should return a graceful fallback, not raise
        assert len(result["final_answer"]) > 0

    def test_surfaces_upstream_error_context(self):
        with self._mock_synth("I couldn't retrieve live data but here's what I know."):
            from src.agents.synthesiser import synthesiser_node
            state = make_state(
                messages=[HumanMessage(content="Latest news?")],
                error="Search tool timed out",
            )
            result = synthesiser_node(state)
        # Node should still produce an answer (not crash) when error is set
        assert result["final_answer"] != ""
