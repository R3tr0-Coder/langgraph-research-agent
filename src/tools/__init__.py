"""
src/tools/__init__.py

Exports the canonical TOOLS list consumed by:
  - build_researcher_node()  — to bind tools to the LLM
  - build_graph()            — to register ToolNode

Add new tools here; the graph picks them up automatically.
"""

from src.tools.calculator import calculator
from src.tools.web_search import web_search
from src.tools.wikipedia import wikipedia_lookup

TOOLS = [web_search, wikipedia_lookup, calculator]

__all__ = ["TOOLS", "web_search", "wikipedia_lookup", "calculator"]
