"""
src/tools/web_search.py

Tavily web search tool.  Falls back to a DuckDuckGo wrapper when no Tavily
API key is configured so the agent degrades gracefully in local/test
environments.
"""

from __future__ import annotations

import logging
import os

from langchain_core.tools import tool

logger = logging.getLogger(__name__)


def _build_search_fn():
    """
    Return a search callable depending on what API keys are available.

    Priority:
      1. TavilySearchResults — best quality, needs TAVILY_API_KEY
      2. DuckDuckGoSearchRun — no key required, good fallback
    """
    tavily_key = os.getenv("TAVILY_API_KEY", "")
    if tavily_key:
        try:
            from langchain_community.tools.tavily_search import TavilySearchResults

            _client = TavilySearchResults(max_results=5)
            logger.info("Using Tavily for web search")

            def _tavily_search(query: str) -> str:
                results = _client.invoke(query)
                if not results:
                    return "No results found."
                lines = []
                for r in results:
                    title = r.get("title", "")
                    url = r.get("url", "")
                    content = r.get("content", "")[:400]
                    lines.append(f"**{title}** ({url})\n{content}")
                return "\n\n".join(lines)

            return _tavily_search
        except Exception as exc:
            logger.warning("Tavily init failed (%s) — falling back to DuckDuckGo", exc)

    # Fallback
    try:
        from langchain_community.tools import DuckDuckGoSearchRun

        _ddg = DuckDuckGoSearchRun()
        logger.info("Using DuckDuckGo for web search (no Tavily key)")
        return lambda query: _ddg.invoke(query)
    except Exception as exc:
        logger.error("DuckDuckGo also unavailable: %s", exc)
        return lambda query: f"[Search unavailable] Query was: {query}"


_search_fn = _build_search_fn()


@tool
def web_search(query: str) -> str:
    """
    Search the web for current information.

    Use this tool when you need:
    - Recent news or events
    - Specific factual data (prices, statistics, dates)
    - Information that may have changed since your training cutoff

    Args:
        query: A clear, specific search query (e.g. "OpenAI o3 model release date 2025")

    Returns:
        A string containing the top search results with titles, URLs, and snippets.
    """
    logger.debug("web_search(%r)", query)
    try:
        return _search_fn(query)
    except Exception as exc:
        logger.error("web_search error: %s", exc)
        return f"Search error: {exc}"
