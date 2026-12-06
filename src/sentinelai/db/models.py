"""SQLAlchemy 2.0 ORM models for scans, alerts, incidents, feedback, and actions."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _new_uuid() -> str:
    return uuid.uuid4().hex


class Base(DeclarativeBase):
    """Declarative base for all SentinelAI-X v2 persistence models."""


class ScanRecord(Base):
    """Per-upload scan summary and metadata."""

    __tablename__ = "scans"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="COMPLETED")
    total_flows: Mapped[int] = mapped_column(Integer, nullable=False)
    reported_alerts: Mapped[int] = mapped_column(Integer, nullable=False)
    possible_zero_day_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    verdict_counts: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False, default=dict)
    class_counts: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False, default=dict)
    severity_counts: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False, default=dict)
    missing_raw_columns: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    drift_summary: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    alerts: Mapped[list[AlertRecord]] = relationship(
        back_populates="scan", cascade="all, delete-orphan"
    )
    incidents: Mapped[list[IncidentRecord]] = relationship(
        back_populates="scan", cascade="all, delete-orphan"
    )
    actions: Mapped[list[ActionRecord]] = relationship(
        back_populates="scan", cascade="all, delete-orphan"
    )


class AlertRecord(Base):
    """Per-flow alert meeting or exceeding REPORT_THRESHOLD, scoped to a scan_id."""

    __tablename__ = "alerts"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    scan_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("scans.id", ondelete="CASCADE"), index=True, nullable=False
    )
    row_index: Mapped[int] = mapped_column(Integer, nullable=False)
    flow_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    source_ip: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    destination_ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    timestamp: Mapped[str | None] = mapped_column(String(64), nullable=True)
    verdict: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    attack_class: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    rf_class: Mapped[str] = mapped_column(String(128), nullable=False)
    rf_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    rf_low_confidence_attack: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    attack_prob: Mapped[float] = mapped_column(Float, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    anomaly_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    anomaly_norm: Mapped[float] = mapped_column(Float, nullable=False)
    risk_score: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    possible_zero_day: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    stage_that_fired: Mapped[str] = mapped_column(String(32), nullable=False)
    mitre: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    explanation: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    scan: Mapped[ScanRecord] = relationship(back_populates="alerts")
    feedback_entries: Mapped[list[FeedbackRecord]] = relationship(
        back_populates="alert", cascade="all, delete-orphan"
    )
    actions: Mapped[list[ActionRecord]] = relationship(back_populates="alert")


class IncidentRecord(Base):
    """Grouped incident record derived from alerts within a single scan."""

    __tablename__ = "incidents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    scan_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("scans.id", ondelete="CASCADE"), index=True, nullable=False
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False, default="")
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    attack_class: Mapped[str] = mapped_column(String(128), nullable=False)
    alert_count: Mapped[int] = mapped_column(Integer, nullable=False)
    max_risk_score: Mapped[int] = mapped_column(Integer, nullable=False)
    source_ips: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    alert_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    mitre: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    intel: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    evidence: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    report_markdown: Mapped[str | None] = mapped_column(Text, nullable=True)
    thread_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="OPEN")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    scan: Mapped[ScanRecord] = relationship(back_populates="incidents")
    actions: Mapped[list[ActionRecord]] = relationship(
        back_populates="incident", cascade="all, delete-orphan"
    )


class FeedbackRecord(Base):
    """Analyst TP/FP feedback attached to a specific alert."""

    __tablename__ = "feedback"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    alert_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("alerts.id", ondelete="CASCADE"), index=True, nullable=False
    )
    label: Mapped[str] = mapped_column(String(8), nullable=False)
    analyst_note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    alert: Mapped[AlertRecord] = relationship(back_populates="feedback_entries")


class ActionRecord(Base):
    """Response action log (always dry_run=True unless human-approved)."""

    __tablename__ = "actions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    scan_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("scans.id", ondelete="CASCADE"), index=True, nullable=False
    )
    incident_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("incidents.id", ondelete="CASCADE"), index=True, nullable=True
    )
    alert_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("alerts.id", ondelete="SET NULL"), nullable=True
    )
    action_type: Mapped[str] = mapped_column(String(64), nullable=False)
    target: Mapped[str] = mapped_column(String(255), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="Medium")
    dry_run: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    approved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="proposed")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    scan: Mapped[ScanRecord] = relationship(back_populates="actions")
    incident: Mapped[IncidentRecord | None] = relationship(back_populates="actions")
    alert: Mapped[AlertRecord | None] = relationship(back_populates="actions")


class AgentAuditLog(Base):
    """Immutable audit trail of every LangGraph node execution and tool call."""

    __tablename__ = "agent_audit_logs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    scan_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    thread_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    node_name: Mapped[str] = mapped_column(String(64), nullable=False)
    step_type: Mapped[str] = mapped_column(String(16), nullable=False)  # "node" or "tool"
    tool_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    detail: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
