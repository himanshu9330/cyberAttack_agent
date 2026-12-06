"""Vectorized hybrid risk scoring, severity assignment, and Alert/ScanSummary builder."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sentinelai.schemas import Alert, AlertSeverity, DriftSummary, FlowExplanation, MitreTag, ScanSummary


@dataclass(frozen=True)
class RiskConfig:
    """Configurable thresholds and scoring bounds for the decision layer."""

    report_threshold: float = 25.0
    known_attack_base: int = 60
    known_attack_span: int = 40
    anomaly_base: int = 30
    anomaly_span: int = 30
    anomaly_cap: int = 59
    benign_span: int = 40
    benign_cap: int = 20


def compute_anomaly_norm(
    anomaly_scores: np.ndarray | pd.Series,
    ae_threshold: float,
) -> np.ndarray:
    """Compute anomaly_norm = ratio / (ratio + 1) in [0, 1), equal to 0.5 at AE_THRESHOLD."""
    if ae_threshold <= 0.0:
        raise ValueError(f"ae_threshold must be positive, got {ae_threshold}")
    scores = np.maximum(np.asarray(anomaly_scores, dtype=np.float64), 0.0)
    ratio = scores / ae_threshold
    return ratio / (ratio + 1.0)


def score_risk_dataframe(
    predictions_df: pd.DataFrame,
    *,
    ae_threshold: float,
    config: RiskConfig | None = None,
) -> pd.DataFrame:
    """Compute vectorized `anomaly_norm`, `possible_zero_day`, `risk_score`, and `severity`.

    Ranking rules:
    - KNOWN_ATTACK: 60 + round(40 * rf_confidence) -> [60, 100], severity = "High".
    - SUSPICIOUS_ANOMALY: 30 + round(30 * (2 * anomaly_norm - 1)), capped at 59 -> [30, 59],
      severity = "Medium".
    - BENIGN: round(40 * anomaly_norm), capped at 20 -> [0, 20], severity = "None".
    - possible_zero_day = (attack_prob < 0.5) & anomaly_flag (or SUSPICIOUS_ANOMALY);
      when true, severity is bumped to at least "Medium" (and risk_score >= 30).
    """
    cfg = config or RiskConfig()
    out = predictions_df.copy()

    if len(out) == 0:
        out["anomaly_norm"] = pd.Series(dtype=np.float64)
        out["anomaly_flag"] = pd.Series(dtype=bool)
        out["possible_zero_day"] = pd.Series(dtype=bool)
        out["risk_score"] = pd.Series(dtype=np.int64)
        out["severity"] = pd.Series(dtype=object)
        return out

    ae_scores = np.maximum(out["anomaly_score"].to_numpy(dtype=np.float64), 0.0)
    anomaly_norm = compute_anomaly_norm(ae_scores, ae_threshold)
    anomaly_flag = ae_scores > ae_threshold

    verdict = out["verdict"].astype(str).to_numpy()
    rf_conf = np.clip(out["rf_confidence"].to_numpy(dtype=np.float64), 0.0, 1.0)
    if "attack_prob" in out.columns:
        attack_prob = np.clip(out["attack_prob"].to_numpy(dtype=np.float64), 0.0, 1.0)
    else:
        attack_prob = np.where(verdict == "KNOWN_ATTACK", rf_conf, 1.0 - rf_conf)

    possible_zero_day = (verdict == "SUSPICIOUS_ANOMALY") | (
        (attack_prob < 0.5) & anomaly_flag
    )

    known_risk = np.clip(
        cfg.known_attack_base + np.rint(cfg.known_attack_span * rf_conf),
        cfg.known_attack_base,
        100,
    ).astype(np.int64)
    anomaly_risk = np.clip(
        cfg.anomaly_base + np.rint(cfg.anomaly_span * (2.0 * anomaly_norm - 1.0)),
        cfg.anomaly_base,
        cfg.anomaly_cap,
    ).astype(np.int64)
    benign_risk = np.clip(
        np.rint(cfg.benign_span * anomaly_norm),
        0,
        cfg.benign_cap,
    ).astype(np.int64)

    risk_score = np.select(
        [verdict == "KNOWN_ATTACK", verdict == "SUSPICIOUS_ANOMALY"],
        [known_risk, anomaly_risk],
        default=benign_risk,
    )
    # If an external dataframe flags a benign flow with anomaly_flag & attack_prob < 0.5,
    # ensure severity is at least Medium and risk_score is promoted into the anomaly tier.
    risk_score = np.where(
        (verdict == "BENIGN") & possible_zero_day,
        np.maximum(risk_score, anomaly_risk),
        risk_score,
    )

    severity = np.select(
        [verdict == "KNOWN_ATTACK", (verdict == "SUSPICIOUS_ANOMALY") | possible_zero_day],
        ["High", "Medium"],
        default="None",
    )

    out["anomaly_ratio"] = ae_scores / ae_threshold
    out["anomaly_norm"] = anomaly_norm
    out["anomaly_flag"] = anomaly_flag
    out["attack_prob"] = attack_prob
    out["possible_zero_day"] = possible_zero_day
    out["risk_score"] = risk_score
    out["severity"] = severity
    return out


def _meta_str(metadata_df: pd.DataFrame, pos: int, col: str) -> str | None:
    if col not in metadata_df.columns or pos >= len(metadata_df):
        return None
    val = metadata_df[col].iloc[pos]
    if pd.isna(val):
        return None
    text = str(val).strip()
    return text if text else None


def build_alerts(
    metadata_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    mitre_map: Mapping[str, MitreTag | None],
    *,
    ae_threshold: float,
    report_threshold: float = 25.0,
    model_version: str = "unknown",
    missing_raw_columns: Sequence[str] = (),
    explanations_by_row: Mapping[int, FlowExplanation] | None = None,
    drift_summary: DriftSummary | dict[str, object] | None = None,
    config: RiskConfig | None = None,
) -> tuple[list[Alert], ScanSummary]:
    """Build ranked Alert objects for rows >= `report_threshold` plus whole-file ScanSummary."""
    cfg = config or RiskConfig(report_threshold=report_threshold)
    scored = score_risk_dataframe(predictions_df, ae_threshold=ae_threshold, config=cfg)

    total_flows = len(scored)
    verdict_counts = dict(Counter(scored["verdict"].astype(str).tolist()))
    class_counts = dict(Counter(scored["attack_class"].astype(str).tolist()))
    severity_counts = dict(Counter(scored["severity"].astype(str).tolist()))
    zero_day_count = int(scored["possible_zero_day"].sum()) if total_flows else 0

    alerts: list[Alert] = []
    if total_flows > 0:
        # Rank alerts descending by risk_score, breaking ties by anomaly_score.
        mask = scored["risk_score"] >= report_threshold
        candidate_positions = np.flatnonzero(mask.to_numpy())
        if len(candidate_positions) > 0:
            order = sorted(
                candidate_positions.tolist(),
                key=lambda pos: (
                    int(scored["risk_score"].iloc[pos]),
                    float(scored["anomaly_score"].iloc[pos]),
                ),
                reverse=True,
            )
            for pos in order:
                row = scored.iloc[pos]
                attack_cls = str(row["attack_class"])
                sev_raw = str(row["severity"])
                severity: AlertSeverity = (
                    sev_raw if sev_raw in ("High", "Medium", "None") else "None"  # type: ignore[assignment]
                )
                expl = explanations_by_row.get(pos) if explanations_by_row else None
                alerts.append(
                    Alert(
                        row_index=pos,
                        flow_id=_meta_str(metadata_df, pos, "Flow ID"),
                        source_ip=_meta_str(metadata_df, pos, "Source IP"),
                        destination_ip=_meta_str(metadata_df, pos, "Destination IP"),
                        timestamp=_meta_str(metadata_df, pos, "Timestamp"),
                        verdict=str(row["verdict"]),  # type: ignore[arg-type]
                        attack_class=attack_cls,
                        rf_class=str(row["rf_class"]),
                        rf_confidence=float(row["rf_confidence"]),
                        rf_low_confidence_attack=bool(row["rf_low_confidence_attack"]),
                        attack_prob=float(row["attack_prob"]),
                        anomaly_score=float(row["anomaly_score"]),
                        anomaly_ratio=float(row["anomaly_ratio"]),
                        anomaly_norm=float(row["anomaly_norm"]),
                        risk_score=int(row["risk_score"]),
                        severity=severity,
                        possible_zero_day=bool(row["possible_zero_day"]),
                        stage_that_fired=str(row["stage_that_fired"]),  # type: ignore[arg-type]
                        mitre=mitre_map.get(attack_cls),
                        explanation=expl,
                    )
                )

    validated_drift = (
        DriftSummary.model_validate(drift_summary) if drift_summary is not None else None
    )
    summary = ScanSummary(
        total_flows=total_flows,
        reported_alerts=len(alerts),
        verdict_counts=verdict_counts,
        class_counts=class_counts,
        severity_counts=severity_counts,
        possible_zero_day_count=zero_day_count,
        missing_raw_columns=list(missing_raw_columns),
        model_version=model_version,
        drift_summary=validated_drift,
    )
    return alerts, summary
