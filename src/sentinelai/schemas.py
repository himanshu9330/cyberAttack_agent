"""Pydantic v2 contracts for SentinelAI-X v2 hybrid inference."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

Verdict = Literal["KNOWN_ATTACK", "SUSPICIOUS_ANOMALY", "BENIGN"]
StageThatFired = Literal["RF", "AUTOENCODER", "NONE"]
Severity = Literal["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
AlertSeverity = Literal["High", "Medium", "None"]


def _coerce_finite_float_value(value: Any) -> float:
    """Reject booleans and non-finite/non-numeric inputs before float coercion."""
    if isinstance(value, bool):
        raise ValueError("Feature value must be numeric, got bool")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Feature value must be numeric, got {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"Feature value must be finite, got {value!r}")
    return num


FiniteFloat = Annotated[float, BeforeValidator(_coerce_finite_float_value)]


class Flow(BaseModel):
    """Single network flow input row.

    Accepts optional CICIDS flow metadata plus raw numeric flow features either
    under `features` or as top-level extra fields matching CICIDS column names.
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    flow_id: str | None = Field(default=None, alias="Flow ID")
    source_ip: str | None = Field(default=None, alias="Source IP")
    destination_ip: str | None = Field(default=None, alias="Destination IP")
    timestamp: str | None = Field(default=None, alias="Timestamp")
    features: dict[str, FiniteFloat] | None = None

    @staticmethod
    def _coerce_finite_float(name: str, value: Any) -> float:
        try:
            return _coerce_finite_float_value(value)
        except ValueError as exc:
            raise ValueError(f"Feature '{name}': {exc}") from exc

    @model_validator(mode="after")
    def _validate_features(self) -> Flow:
        if self.features is not None:
            self.features = {
                str(k).strip(): self._coerce_finite_float(str(k), v)
                for k, v in self.features.items()
            }

        extras = self.model_extra or {}
        if extras:
            validated_extras: dict[str, float] = {}
            for k, v in extras.items():
                validated_extras[str(k).strip()] = self._coerce_finite_float(str(k), v)
            extras.clear()
            extras.update(validated_extras)

        if not self.features and not extras:
            raise ValueError("Flow must contain at least one feature in `features` or extra fields")
        return self

    def to_feature_dict(self) -> dict[str, float]:
        """Return merged raw feature mapping with stripped column names."""
        merged: dict[str, float] = {}
        if self.features:
            merged.update(self.features)
        if self.model_extra:
            for k, v in self.model_extra.items():
                merged[str(k).strip()] = float(v)
        return merged


class HybridResult(BaseModel):
    """Per-flow hybrid inference contract (Random Forest + Autoencoder)."""

    model_config = ConfigDict(extra="forbid")

    verdict: Verdict
    attack_class: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    anomaly_score: float = Field(ge=0.0)
    anomaly_ratio: float = Field(ge=0.0)
    stage_that_fired: StageThatFired
    severity: Severity
    rf_class: str = Field(min_length=1)
    rf_confidence: float = Field(ge=0.0, le=1.0)
    rf_low_confidence_attack: bool


class BatchSummary(BaseModel):
    """Aggregate statistics for a scored batch of network flows."""

    model_config = ConfigDict(extra="forbid")

    total_flows: int = Field(ge=0)
    benign_count: int = Field(ge=0)
    known_attack_count: int = Field(ge=0)
    suspicious_anomaly_count: int = Field(ge=0)
    low_confidence_attack_count: int = Field(ge=0)
    attack_class_counts: dict[str, int] = Field(default_factory=dict)
    severity_counts: dict[str, int] = Field(default_factory=dict)
    missing_raw_columns: list[str] = Field(default_factory=list)
    model_version: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_counts(self) -> BatchSummary:
        verdict_sum = (
            self.benign_count + self.known_attack_count + self.suspicious_anomaly_count
        )
        if verdict_sum != self.total_flows:
            raise ValueError(
                f"Verdict counts sum ({verdict_sum}) must equal total_flows ({self.total_flows})"
            )
        if self.low_confidence_attack_count > self.total_flows:
            raise ValueError("low_confidence_attack_count cannot exceed total_flows")
        return self


class ModelInfo(BaseModel):
    """Metadata and SHA-256 verification state for `/api/v1/model-info`."""

    model_config = ConfigDict(extra="forbid")

    model_dir: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    supervised_model_type: str = Field(min_length=1)
    anomaly_detector_type: str = Field(min_length=1)
    ae_threshold: float = Field(gt=0.0)
    sup_conf: float = Field(ge=0.0, le=1.0)
    rf_low_conf_flag: float = Field(ge=0.0, le=1.0)
    benign_class: str = Field(min_length=1)
    benign_class_id: int = Field(ge=0)
    class_names: list[str] = Field(min_length=2)
    raw_columns: list[str] = Field(min_length=1)
    selected_features: list[str] = Field(min_length=1)
    file_hashes: dict[str, str]
    versions: dict[str, str]


class ErrorBody(BaseModel):
    """Standard API error payload."""

    model_config = ConfigDict(extra="forbid")

    error: str = Field(min_length=1)
    detail: str
    code: str = Field(min_length=1)


class MitreTag(BaseModel):
    """MITRE ATT&CK tactic and technique mapping for an attack class."""

    model_config = ConfigDict(extra="forbid")

    tactic: str = Field(min_length=1)
    technique_id: str = Field(min_length=1)
    technique_name: str = Field(min_length=1)


class ShapItem(BaseModel):
    """Single feature attribution entry (TreeSHAP or Autoencoder reconstruction share)."""

    model_config = ConfigDict(extra="forbid")

    feature: str = Field(min_length=1)
    raw_value: float
    preprocessed_value: float | None = None
    contribution: float
    abs_importance: float = Field(ge=0.0)


class FlowExplanation(BaseModel):
    """Feature-level explanation attached to an Alert."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["tree_shap", "ae_reconstruction"]
    items: list[ShapItem] = Field(default_factory=list)
    base_value: float | None = None
    skipped_reason: str | None = None


class Alert(BaseModel):
    """Decision-layer alert emitted for flows meeting or exceeding REPORT_THRESHOLD."""

    model_config = ConfigDict(extra="forbid")

    row_index: int = Field(ge=0)
    flow_id: str | None = None
    source_ip: str | None = None
    destination_ip: str | None = None
    timestamp: str | None = None
    verdict: Verdict
    attack_class: str = Field(min_length=1)
    rf_class: str = Field(min_length=1)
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


class DriftFeature(BaseModel):
    """Feature exceeding the PSI drift threshold."""

    model_config = ConfigDict(extra="forbid")

    feature: str = Field(min_length=1)
    psi: float = Field(ge=0.0)


class DriftSummary(BaseModel):
    """Per-scan PSI feature drift summary."""

    model_config = ConfigDict(extra="forbid")

    psi_threshold: float = Field(default=0.2, gt=0.0)
    max_psi: float = Field(default=0.0, ge=0.0)
    drifted_features: list[DriftFeature] = Field(default_factory=list)
    feature_psi: dict[str, float] = Field(default_factory=dict)


class ScanSummary(BaseModel):
    """Whole-scan summary counts across all evaluated flows."""

    model_config = ConfigDict(extra="forbid")

    total_flows: int = Field(ge=0)
    reported_alerts: int = Field(ge=0)
    verdict_counts: dict[str, int] = Field(default_factory=dict)
    class_counts: dict[str, int] = Field(default_factory=dict)
    severity_counts: dict[str, int] = Field(default_factory=dict)
    possible_zero_day_count: int = Field(ge=0)
    missing_raw_columns: list[str] = Field(default_factory=list)
    model_version: str = Field(min_length=1)
    drift_summary: DriftSummary | None = None

    @model_validator(mode="after")
    def _validate_summary_counts(self) -> ScanSummary:
        if self.reported_alerts > self.total_flows:
            raise ValueError("reported_alerts cannot exceed total_flows")
        if sum(self.verdict_counts.values()) != self.total_flows:
            raise ValueError("sum(verdict_counts) must equal total_flows")
        return self


ActionType = Literal["rate_limit", "block_ip", "isolate_host", "monitor"]
ActionStatus = Literal["proposed", "approved", "rejected", "executed_dry_run", "executed"]


class Incident(BaseModel):
    """Clustered security incident produced by the triage agent."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(min_length=1)
    scan_id: str = Field(min_length=1)
    title: str = Field(min_length=1, max_length=255)
    rationale: str = Field(min_length=1, max_length=600)
    priority: int = Field(ge=1, le=5)
    severity: AlertSeverity
    attack_class: str = Field(min_length=1)
    source_ips: list[str] = Field(default_factory=list)
    alert_ids: list[str] = Field(default_factory=list)
    time_window_start: str | None = None
    time_window_end: str | None = None
    max_risk_score: int = Field(ge=0, le=100)
    mitre: MitreTag | None = None


class IntelCitation(BaseModel):
    """Source citation backing an intel RAG finding."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    score: float


class IntelFinding(BaseModel):
    """Threat-intelligence enrichment retrieved from the SOC knowledge base."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(min_length=1)
    found_relevant: bool
    technique_id: str | None = None
    technique_description: str = Field(min_length=1)
    indicators: list[str] = Field(default_factory=list)
    mitigations: list[str] = Field(default_factory=list)
    citations: list[IntelCitation] = Field(default_factory=list)


class EvidenceBundle(BaseModel):
    """Tool-derived forensic evidence collected by the investigator agent."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(min_length=1)
    history: list[dict[str, Any]] = Field(default_factory=list)
    similar_flows: list[dict[str, Any]] = Field(default_factory=list)
    ip_reputation: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls_used: int = Field(ge=0)


class Action(BaseModel):
    """Proposed or approved SOC containment action (dry_run=True by default)."""

    model_config = ConfigDict(extra="forbid")

    action_id: str = Field(min_length=1)
    incident_id: str = Field(min_length=1)
    scan_id: str = Field(min_length=1)
    action_type: ActionType
    target: str = Field(min_length=1, max_length=255)
    reason: str = Field(min_length=1, max_length=500)
    severity: AlertSeverity
    dry_run: bool = True
    approved: bool = False
    status: ActionStatus = "proposed"
