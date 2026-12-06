"""API request and response Pydantic v2 schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from sentinelai.schemas import (
    Action,
    AlertSeverity,
    EvidenceBundle,
    FlowExplanation,
    Incident,
    IntelFinding,
    MitreTag,
    ScanSummary,
    StageThatFired,
    Verdict,
)


class HealthResponse(BaseModel):
    """Startup health and loaded model metadata summary."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    model_version: str
    num_classes: int = Field(ge=2)
    num_raw_columns: int = Field(ge=1)
    num_selected_features: int = Field(ge=1)
    supervised_model_type: str
    anomaly_detector_type: str
    ae_threshold: float = Field(gt=0.0)
    target_fpr: float | None = None
    supervised_test_metrics: dict[str, float] = Field(default_factory=dict)
    anomaly_test_metrics: dict[str, float] = Field(default_factory=dict)


class AlertResponse(BaseModel):
    """Persisted Alert API representation including scan-scoped IDs."""

    model_config = ConfigDict(extra="forbid")

    id: str
    scan_id: str
    row_index: int = Field(ge=0)
    flow_id: str | None = None
    source_ip: str | None = None
    destination_ip: str | None = None
    timestamp: str | None = None
    verdict: Verdict
    attack_class: str
    rf_class: str
    rf_confidence: float = Field(ge=0.0, le=1.0)
    rf_low_confidence_attack: bool
    attack_prob: float = Field(ge=0.0, le=1.0)
    anomaly_score: float = Field(ge=0.0)
    anomaly_ratio: float = Field(ge=0.0)
    anomaly_norm: float = Field(ge=0.0, le=1.0)
    risk_score: int = Field(ge=0, le=100)
    severity: AlertSeverity
    possible_zero_day: bool
    stage_that_fired: StageThatFired
    mitre: MitreTag | None = None
    explanation: FlowExplanation | None = None


class ScanUploadResponse(BaseModel):
    """Response returned by POST /api/scans."""

    model_config = ConfigDict(extra="forbid")

    scan_id: str
    filename: str
    summary: ScanSummary
    top_alerts: list[AlertResponse]


class ScanDetailResponse(BaseModel):
    """Response returned by GET /api/scans/{scan_id}."""

    model_config = ConfigDict(extra="forbid")

    scan_id: str
    filename: str
    status: str
    created_at: datetime
    summary: ScanSummary


class AlertsPageResponse(BaseModel):
    """Paginated alert listing for GET /api/scans/{scan_id}/alerts."""

    model_config = ConfigDict(extra="forbid")

    scan_id: str
    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1)
    items: list[AlertResponse]


class AlertExplainResponse(BaseModel):
    """Response returned by GET /api/alerts/{alert_id}/explain."""

    model_config = ConfigDict(extra="forbid")

    alert_id: str
    scan_id: str
    verdict: Verdict
    attack_class: str
    risk_score: int = Field(ge=0, le=100)
    severity: AlertSeverity
    explanation: FlowExplanation
    waterfall_png_base64: str


class FeedbackCreate(BaseModel):
    """Analyst feedback payload for POST /api/alerts/{alert_id}/feedback."""

    model_config = ConfigDict(extra="forbid")

    label: Literal["TP", "FP"]
    analyst_note: str = Field(default="", max_length=2000)


class FeedbackResponse(BaseModel):
    """Persisted feedback response."""

    model_config = ConfigDict(extra="forbid")

    id: str
    alert_id: str
    label: Literal["TP", "FP"]
    analyst_note: str
    created_at: datetime


class InvestigateResponse(BaseModel):
    """Response returned by POST /api/scans/{scan_id}/investigate."""

    model_config = ConfigDict(extra="forbid")

    scan_id: str
    thread_id: str
    status: str
    incidents: list[Incident]
    actions: list[Action]
    report: str
    audit_log_count: int = Field(ge=0)
    errors: list[str] = Field(default_factory=list)


class IncidentDetailResponse(BaseModel):
    """Detailed incident response for GET /api/incidents/{id} and approve/reject."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    scan_id: str
    thread_id: str | None = None
    title: str
    rationale: str
    priority: int
    severity: AlertSeverity
    attack_class: str
    status: str
    alert_count: int
    max_risk_score: int
    source_ips: list[str]
    alert_ids: list[str]
    mitre: MitreTag | None = None
    intel: IntelFinding | None = None
    evidence: EvidenceBundle | None = None
    report_markdown: str | None = None
    actions: list[Action] = Field(default_factory=list)


class IncidentDecisionRequest(BaseModel):
    """Human approval or rejection payload."""

    model_config = ConfigDict(extra="forbid")

    reviewer_note: str = Field(default="", max_length=1000)
    dry_run: bool = True
