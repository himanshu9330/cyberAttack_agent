"""LangGraph agent workflow state definition."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def _merge_dicts(
    left: dict[str, dict[str, Any]] | None,
    right: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Reducer allowing parallel intel and investigator nodes to merge per-incident maps."""
    merged: dict[str, dict[str, Any]] = dict(left or {})
    if right:
        merged.update(right)
    return merged


class AgentState(TypedDict, total=False):
    """Shared state passed across LangGraph SOC nodes."""

    scan_id: str
    thread_id: str
    alerts: list[dict[str, Any]]
    incidents: list[dict[str, Any]]
    intel: Annotated[dict[str, dict[str, Any]], _merge_dicts]
    evidence: Annotated[dict[str, dict[str, Any]], _merge_dicts]
    actions: list[dict[str, Any]]
    report: str
    approvals: dict[str, dict[str, Any]]
    errors: Annotated[list[str], operator.add]
