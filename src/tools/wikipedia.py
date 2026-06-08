"""
src/tools/wikipedia.py

Wikipedia lookup tool using the langchain-community Wikipedia wrapper.
Returns a concise summary (first ~1 500 chars) to keep tool output tokens
manageable.
"""

from __future__ import annotations

import logging

from langchain_core.tools import tool

logger = logging.getLogger(__name__)


@tool
def wikipedia_lookup(topic: str) -> str:
    """
    Look up a topic on Wikipedia and return a concise summary.

    Use this tool for:
    - Background information on people, places, organisations, or concepts
    - Historical facts or established scientific knowledge
    - Definitions and overviews that are unlikely to change frequently

    Prefer web_search for recent events or time-sensitive data.

    Args:
        topic: The Wikipedia article title or a descriptive topic name
               (e.g. "Large language model", "Transformer architecture").

    Returns:
        A 3-5 sentence summary of the Wikipedia article, or an error message
        if the article is not found.
    """
    logger.debug("wikipedia_lookup(%r)", topic)
    try:
        from langchain_community.utilities import WikipediaAPIWrapper

        wiki = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=1500)
        result = wiki.run(topic)
        if not result:
            return f"No Wikipedia article found for '{topic}'."
        return result
    except Exception as exc:
        logger.error("wikipedia_lookup error: %s", exc)
        return f"Wikipedia lookup error: {exc}"
