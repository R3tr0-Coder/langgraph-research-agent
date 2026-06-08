"""
tests/test_tools.py

Unit tests for the three agent tools.

- calculator: fully tested (pure Python, no mocking needed)
- wikipedia_lookup: WikipediaAPIWrapper is mocked
- web_search: search backend is mocked
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.tools.calculator import calculator, _safe_eval
from src.tools.wikipedia import wikipedia_lookup
from src.tools.web_search import web_search


# ════════════════════════════════════════════════════════════════════════════
# Calculator
# ════════════════════════════════════════════════════════════════════════════

class TestCalculator:
    def test_addition(self):
        assert calculator.invoke("2 + 3") == "5"

    def test_subtraction(self):
        assert calculator.invoke("10 - 4") == "6"

    def test_multiplication(self):
        assert calculator.invoke("7 * 8") == "56"

    def test_integer_division(self):
        assert calculator.invoke("10 / 2") == "5"

    def test_float_division(self):
        result = calculator.invoke("1 / 3")
        assert result.startswith("0.333")

    def test_floor_division(self):
        assert calculator.invoke("7 // 2") == "3"

    def test_modulo(self):
        assert calculator.invoke("10 % 3") == "1"

    def test_power(self):
        assert calculator.invoke("2 ** 10") == "1024"

    def test_nested_parentheses(self):
        assert calculator.invoke("(2 + 3) * (4 - 1)") == "15"

    def test_unary_minus(self):
        assert calculator.invoke("-5 + 10") == "5"

    def test_float_literals(self):
        result = calculator.invoke("3.14 * 2")
        assert result.startswith("6.28")

    def test_zero_division(self):
        result = calculator.invoke("1 / 0")
        assert "zero" in result.lower()

    def test_invalid_expression(self):
        result = calculator.invoke("not an expression")
        assert "error" in result.lower()

    def test_exponent_guard(self):
        # 2 ** 2000 would produce a ridiculously large number
        result = calculator.invoke("2 ** 2000")
        assert "error" in result.lower()

    def test_no_function_calls(self):
        # Function calls like abs() should be rejected
        result = calculator.invoke("abs(-5)")
        assert "error" in result.lower() or "unsupported" in result.lower()

    def test_underscore_literal(self):
        # Python allows 1_000_000 as a readable number literal
        assert calculator.invoke("1_000_000 / 1000") == "1000"


# ════════════════════════════════════════════════════════════════════════════
# Wikipedia lookup
# ════════════════════════════════════════════════════════════════════════════

class TestWikipediaLookup:
    @patch("langchain_community.utilities.WikipediaAPIWrapper")
    def test_successful_lookup(self, MockWrapper):
        instance = MockWrapper.return_value
        instance.run.return_value = "Kuala Lumpur is the capital city of Malaysia."
        result = wikipedia_lookup.invoke("Kuala Lumpur")
        assert "Kuala Lumpur" in result

    @patch("langchain_community.utilities.WikipediaAPIWrapper")
    def test_empty_result(self, MockWrapper):
        instance = MockWrapper.return_value
        instance.run.return_value = ""
        result = wikipedia_lookup.invoke("xyznonexistent123")
        assert "No Wikipedia article found" in result

    def test_exception_handling(self):
        """If the import itself fails, the tool should return a graceful error."""
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "langchain_community.utilities":
                raise ImportError("simulated missing package")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            result = wikipedia_lookup.invoke("anything")
        assert "error" in result.lower()


# ════════════════════════════════════════════════════════════════════════════
# Web search
# ════════════════════════════════════════════════════════════════════════════

class TestWebSearch:
    def test_returns_string(self):
        """web_search should always return a string, even on error."""
        with patch("src.tools.web_search._search_fn", return_value="some result"):
            result = web_search.invoke("test query")
        assert isinstance(result, str)

    def test_propagates_result(self):
        with patch(
            "src.tools.web_search._search_fn",
            return_value="Result: OpenAI released o3 in 2025",
        ):
            result = web_search.invoke("OpenAI o3 release")
        assert "OpenAI" in result

    def test_handles_search_exception(self):
        with patch(
            "src.tools.web_search._search_fn", side_effect=RuntimeError("timeout")
        ):
            result = web_search.invoke("whatever")
        assert "error" in result.lower() or "Search error" in result
