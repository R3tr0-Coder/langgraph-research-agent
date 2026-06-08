"""
src/memory/store.py

Manages conversation persistence via LangGraph's SqliteSaver checkpointer.

Each conversation is identified by a ``thread_id``.  Passing the same
thread_id to subsequent graph invocations restores the full message history,
giving the agent cross-turn memory without an external vector store.

Note on SqliteSaver: from_conn_string is a context manager in recent LangGraph
versions. Use get_checkpointer() for a persistent, long-lived instance managed
via a sqlite3 connection opened directly.

To scale to production:
  - Swap SqliteSaver for PostgresSaver (``langgraph-checkpoint-postgres``)
  - Generate deterministic thread IDs from user/session identifiers
"""

from __future__ import annotations

import logging
import sqlite3
import uuid

from langgraph.checkpoint.sqlite import SqliteSaver

logger = logging.getLogger(__name__)


def get_checkpointer(db_path: str = "memory.db") -> SqliteSaver:
    """
    Return a SqliteSaver instance pointing at ``db_path``.

    Opens a raw sqlite3 connection so the checkpointer can be used outside
    a context manager (suitable for long-running CLI sessions).

    Parameters
    ----------
    db_path:
        Filesystem path for the SQLite database.  Use ``:memory:`` for an
        ephemeral in-process database (useful in tests).
    """
    logger.debug("Initialising SqliteSaver at %s", db_path)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)


def new_thread_id() -> str:
    """Generate a fresh UUID4 thread ID for a new conversation session."""
    tid = str(uuid.uuid4())
    logger.debug("Generated new thread_id: %s", tid)
    return tid


def make_config(thread_id: str) -> dict:
    """
    Build the ``config`` dict expected by LangGraph's ``.invoke()`` and
    ``.stream()`` methods.

    Parameters
    ----------
    thread_id:
        The conversation session identifier.

    Returns
    -------
    dict
        ``{"configurable": {"thread_id": thread_id}}``
    """
    return {"configurable": {"thread_id": thread_id}}
