"""LangGraph SOC investigation workflow with SQLite checkpointing and human interrupt."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from sentinelai.agents.nodes import (
    AgentDeps,
    approval_gate_node,
    intel_node,
    investigator_node,
    merge_node,
    report_node,
    response_node,
    triage_node,
)
from sentinelai.agents.state import AgentState


def create_sqlite_checkpointer(db_path: Path | str) -> tuple[sqlite3.Connection, SqliteSaver]:
    """Create and initialize a SQLite-backed LangGraph checkpointer."""
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path_str, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return conn, saver


def build_investigation_graph(*, checkpointer: Any, deps: AgentDeps) -> Any:
    """Compile the SOC LangGraph workflow:

    triage -> (intel || investigator) -> merge -> response -> report -> approval_gate -> END
    """
    graph = StateGraph(AgentState)

    graph.add_node("triage", lambda s: triage_node(s, deps))
    graph.add_node("intel", lambda s: intel_node(s, deps))
    graph.add_node("investigator", lambda s: investigator_node(s, deps))
    graph.add_node("merge", lambda s: merge_node(s, deps))
    graph.add_node("response", lambda s: response_node(s, deps))
    graph.add_node("report", lambda s: report_node(s, deps))
    graph.add_node("approval_gate", lambda s: approval_gate_node(s, deps))

    graph.add_edge(START, "triage")
    # Parallel fan-out from triage to RAG intel + forensic investigator.
    graph.add_edge("triage", "intel")
    graph.add_edge("triage", "investigator")
    # Fan-in join at merge.
    graph.add_edge("intel", "merge")
    graph.add_edge("investigator", "merge")
    graph.add_edge("merge", "response")
    graph.add_edge("response", "report")
    graph.add_edge("report", "approval_gate")
    graph.add_edge("approval_gate", END)

    return graph.compile(checkpointer=checkpointer)
