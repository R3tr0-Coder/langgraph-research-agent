"""
tests/test_graph.py

Integration tests for the compiled StateGraph.

Uses MemorySaver (in-process, no disk I/O).  LLMs are injected directly
into the module-level ``_llm`` singletons so they are used at graph.invoke()
time, not just at build time.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from src.memory.store import make_config, new_thread_id
from tests.conftest import make_state


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_llm(responses: list[AIMessage]) -> MagicMock:
    """Return a mock LLM that pops responses off the list in order."""
    pool = list(responses)
    m = MagicMock()

    def _invoke(messages):
        return pool.pop(0) if len(pool) > 1 else pool[0]

    m.invoke.side_effect = _invoke
    m.bind_tools.return_value = m
    return m


def _build_graph(router_llm, synth_llm, researcher_llm=None):
    """
    Build a compiled graph with injected mock LLMs and MemorySaver.

    Injects mocks into the module-level _llm singletons directly so they
    are active at invoke() time, not just at import/build time.
    """
    if researcher_llm is None:
        researcher_llm = MagicMock()
        researcher_llm.bind_tools.return_value = researcher_llm

    import src.agents.router as r_mod
    import src.agents.synthesiser as s_mod

    # Inject mocks into the lazy singletons
    r_mod._llm = router_llm
    s_mod._llm = synth_llm

    mock_researcher_cls = MagicMock(return_value=researcher_llm)

    with patch("src.agents.researcher.ChatOpenAI", mock_researcher_cls), \
         patch("src.graph.builder.get_checkpointer", return_value=MemorySaver()):
        from src.graph.builder import build_graph
        g = build_graph(db_path=":memory:")

    return g


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def memory_graph():
    router_llm = _make_llm(
        [AIMessage(content=json.dumps({"intent": "memory"}))] * 4
    )
    synth_llm = _make_llm(
        [AIMessage(content="Kuala Lumpur is the capital of Malaysia.")] * 4
    )
    g = _build_graph(router_llm, synth_llm)
    return g, make_config(new_thread_id())


@pytest.fixture
def chitchat_graph():
    router_llm = _make_llm(
        [AIMessage(content=json.dumps({"intent": "chitchat"}))] * 2
    )
    synth_llm = _make_llm(
        [AIMessage(content="Hello! How can I help?")] * 2
    )
    g = _build_graph(router_llm, synth_llm)
    return g, make_config(new_thread_id())


# ── Graph traversal tests ─────────────────────────────────────────────────────

class TestGraphTraversal:
    def test_memory_path_produces_final_answer(self, memory_graph):
        g, config = memory_graph
        final = g.invoke(
            {"messages": [HumanMessage(content="Capital of Malaysia?")]},
            config=config,
        )
        assert final["final_answer"] == "Kuala Lumpur is the capital of Malaysia."
        assert final["intent"] == "memory"

    def test_chitchat_skips_researcher(self, chitchat_graph):
        g, config = chitchat_graph
        final = g.invoke(
            {"messages": [HumanMessage(content="Hi!")]},
            config=config,
        )
        assert final["intent"] == "chitchat"
        assert len(final["final_answer"]) > 0

    def test_thread_memory_persists_across_turns(self, memory_graph):
        """Checkpointer accumulates messages across two invocations on same thread."""
        g, config = memory_graph
        g.invoke({"messages": [HumanMessage(content="Turn 1")]}, config=config)
        g.invoke({"messages": [HumanMessage(content="Turn 2")]}, config=config)

        state = g.get_state(config)
        human_msgs = [
            m for m in state.values.get("messages", [])
            if isinstance(m, HumanMessage)
        ]
        assert len(human_msgs) == 2

    def test_new_thread_starts_fresh(self, memory_graph):
        """Different thread IDs have independent state."""
        g, config_a = memory_graph
        config_b = make_config(new_thread_id())

        g.invoke({"messages": [HumanMessage(content="Thread A")]}, config=config_a)

        state_b = g.get_state(config_b)
        msgs_b = (
            state_b.values.get("messages", [])
            if state_b and state_b.values
            else []
        )
        assert len(msgs_b) == 0


# ── Edge condition unit tests ─────────────────────────────────────────────────

class TestEdgeConditions:
    def test_routes_to_tools_when_tool_calls_present(self):
        from src.graph.builder import should_continue
        msg = AIMessage(content="")
        msg.tool_calls = [{"name": "web_search", "args": {"query": "x"}, "id": "c1"}]
        assert should_continue(make_state(messages=[msg], research_iterations=1)) == "tools"

    def test_routes_to_synthesiser_when_no_tool_calls(self):
        from src.graph.builder import should_continue
        msg = AIMessage(content="Done.")
        msg.tool_calls = []
        assert should_continue(make_state(messages=[msg], research_iterations=1)) == "synthesiser"

    def test_enforces_max_iterations(self):
        from src.graph.builder import MAX_RESEARCH_ITERATIONS, should_continue
        msg = AIMessage(content="")
        msg.tool_calls = [{"name": "web_search", "args": {"query": "x"}, "id": "c2"}]
        state = make_state(messages=[msg], research_iterations=MAX_RESEARCH_ITERATIONS)
        assert should_continue(state) == "synthesiser"

    def test_route_after_router_research(self):
        from src.graph.builder import route_after_router
        assert route_after_router(make_state(intent="research")) == "researcher"

    def test_route_after_router_memory(self):
        from src.graph.builder import route_after_router
        assert route_after_router(make_state(intent="memory")) == "synthesiser"

    def test_route_after_router_chitchat(self):
        from src.graph.builder import route_after_router
        assert route_after_router(make_state(intent="chitchat")) == "synthesiser"
