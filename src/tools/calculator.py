"""
src/tools/calculator.py

A safe arithmetic calculator that evaluates mathematical expressions using
Python's ``ast`` module rather than ``eval()``, preventing code injection.

Supports:
  - Basic arithmetic: + - * / // % **
  - Parentheses and operator precedence
  - Integer and float literals
  - Unary minus/plus

Does NOT support:
  - Function calls (use math-specific tools for sin, log, etc.)
  - Variable references
  - Bitwise operators
"""

from __future__ import annotations

import ast
import logging
import operator
from typing import Union

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# ── Safe AST evaluator ────────────────────────────────────────────────────────

Number = Union[int, float]

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> Number:
    """Recursively evaluate a restricted AST node."""
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported literal type: {type(node.value)}")
        return node.value

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large (> 1000) — refusing to evaluate")
        return op_fn(left, right)

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_safe_eval(node.operand))

    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)

    raise ValueError(f"Unsupported AST node type: {type(node).__name__}")


# ── Tool ─────────────────────────────────────────────────────────────────────

@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical arithmetic expression and return the result.

    Use this tool for:
    - Any numeric calculation the user asks for
    - Verifying arithmetic in research results
    - Unit conversions that can be expressed as arithmetic

    Args:
        expression: A Python-style arithmetic expression using numbers and
                    operators (+, -, *, /, //, %, **) and parentheses.
                    Examples: "2 ** 10", "(3.14 * 6.5) ** 2", "1_000_000 / 365"

    Returns:
        The numeric result as a string, or an error description if the
        expression is invalid or unsafe.
    """
    logger.debug("calculator(%r)", expression)
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree)
        # Format: show int if possible, otherwise float
        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return str(result)
    except ZeroDivisionError:
        return "Error: division by zero"
    except (ValueError, TypeError) as exc:
        return f"Error: {exc}"
    except SyntaxError:
        return f"Error: '{expression}' is not a valid arithmetic expression"
    except Exception as exc:
        logger.error("calculator unexpected error: %s", exc)
        return f"Unexpected error: {exc}"
