"""Unit tests for vectorized risk scoring, zero-day promotion, and Alert filtering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sentinelai.decision.mitre import build_mitre_map
from sentinelai.decision.risk import compute_anomaly_norm, build_alerts, score_risk_dataframe


def test_anomaly_norm_properties() -> None:
    thr = 0.01
    vals = np.array([0.0, 0.01, 0.03, 100.0])
    norms = compute_anomaly_norm(vals, thr)
    assert norms[0] == 0.0
    assert norms[1] == pytest.approx(0.5)
    assert norms[2] == pytest.approx(0.75)
    assert 0.0 <= norms.min() <= norms.max() < 1.0


def test_risk_scoring_ranges_and_possible_zero_day() -> None:
    ae_thr = 0.01
    df = pd.DataFrame(
        [
            # 0: BENIGN well below threshold -> risk 0..20, severity None
            {
                "verdict": "BENIGN",
                "attack_class": "Benign",
                "rf_class": "Benign",
                "rf_confidence": 0.95,
                "rf_low_confidence_attack": False,
                "attack_prob": 0.05,
                "anomaly_score": 0.001,
                "stage_that_fired": "NONE",
            },
            # 1: BENIGN row flagged with anomaly (attack_prob < 0.5 & anomaly_score > ae_thr)
            {
                "verdict": "BENIGN",
                "attack_class": "Benign",
                "rf_class": "Benign",
                "rf_confidence": 0.80,
                "rf_low_confidence_attack": False,
                "attack_prob": 0.20,
                "anomaly_score": 0.030,
                "stage_that_fired": "NONE",
            },
            # 2: SUSPICIOUS_ANOMALY at threshold+ -> risk in [30, 59], severity Medium
            {
                "verdict": "SUSPICIOUS_ANOMALY",
                "attack_class": "Unknown",
                "rf_class": "Benign",
                "rf_confidence": 0.70,
                "rf_low_confidence_attack": False,
                "attack_prob": 0.30,
                "anomaly_score": 0.020,
                "stage_that_fired": "AUTOENCODER",
            },
            # 3: SUSPICIOUS_ANOMALY extreme error -> capped at 59 (< KNOWN_ATTACK min 60)
            {
                "verdict": "SUSPICIOUS_ANOMALY",
                "attack_class": "Unknown",
                "rf_class": "Benign",
                "rf_confidence": 0.70,
                "rf_low_confidence_attack": False,
                "attack_prob": 0.30,
                "anomaly_score": 1000.0,
                "stage_that_fired": "AUTOENCODER",
            },
            # 4: KNOWN_ATTACK low RF confidence -> risk >= 60, severity High
            {
                "verdict": "KNOWN_ATTACK",
                "attack_class": "Bot",
                "rf_class": "Bot",
                "rf_confidence": 0.25,
                "rf_low_confidence_attack": True,
                "attack_prob": 0.75,
                "anomaly_score": 0.002,
                "stage_that_fired": "RF",
            },
            # 5: KNOWN_ATTACK max confidence -> risk 100, severity High
            {
                "verdict": "KNOWN_ATTACK",
                "attack_class": "DDOS attack-HOIC",
                "rf_class": "DDOS attack-HOIC",
                "rf_confidence": 1.0,
                "rf_low_confidence_attack": False,
                "attack_prob": 1.0,
                "anomaly_score": 0.05,
                "stage_that_fired": "RF",
            },
        ]
    )

    scored = score_risk_dataframe(df, ae_threshold=ae_thr)

    assert scored.loc[0, "risk_score"] <= 20
    assert scored.loc[0, "severity"] == "None"
    assert bool(scored.loc[0, "possible_zero_day"]) is False

    assert bool(scored.loc[1, "possible_zero_day"]) is True
    assert scored.loc[1, "severity"] == "Medium"
    assert scored.loc[1, "risk_score"] >= 30

    assert 30 <= scored.loc[2, "risk_score"] <= 59
    assert scored.loc[2, "severity"] == "Medium"
    assert bool(scored.loc[2, "possible_zero_day"]) is True

    assert scored.loc[3, "risk_score"] == 59
    assert scored.loc[4, "risk_score"] == 70
    assert scored.loc[4, "severity"] == "High"
    assert scored.loc[5, "risk_score"] == 100
    assert scored.loc[5, "severity"] == "High"


def test_build_alerts_threshold_filtering_and_ranking() -> None:
    ae_thr = 0.01
    meta = pd.DataFrame(
        {
            "Flow ID": ["f0", "f1", "f2"],
            "Source IP": ["10.0.0.1", "10.0.0.2", "10.0.0.3"],
            "Destination IP": ["192.168.1.1"] * 3,
            "Timestamp": ["2026-12-06T00:00:00Z"] * 3,
        }
    )
    preds = pd.DataFrame(
        [
            {
                "verdict": "BENIGN",
                "attack_class": "Benign",
                "rf_class": "Benign",
                "rf_confidence": 0.99,
                "rf_low_confidence_attack": False,
                "attack_prob": 0.01,
                "anomaly_score": 0.001,
                "stage_that_fired": "NONE",
            },
            {
                "verdict": "SUSPICIOUS_ANOMALY",
                "attack_class": "Unknown",
                "rf_class": "Benign",
                "rf_confidence": 0.70,
                "rf_low_confidence_attack": False,
                "attack_prob": 0.30,
                "anomaly_score": 0.025,
                "stage_that_fired": "AUTOENCODER",
            },
            {
                "verdict": "KNOWN_ATTACK",
                "attack_class": "Bot",
                "rf_class": "Bot",
                "rf_confidence": 0.90,
                "rf_low_confidence_attack": False,
                "attack_prob": 0.92,
                "anomaly_score": 0.005,
                "stage_that_fired": "RF",
            },
        ]
    )
    mitre_map = build_mitre_map(["Benign", "Bot"], benign_class_id=0)

    # At threshold=25: excludes BENIGN (<=20), keeps SUSPICIOUS_ANOMALY and KNOWN_ATTACK.
    alerts, summary = build_alerts(
        meta, preds, mitre_map, ae_threshold=ae_thr, report_threshold=25.0, model_version="v1"
    )
    assert summary.total_flows == 3
    assert summary.reported_alerts == 2
    assert summary.verdict_counts == {"BENIGN": 1, "SUSPICIOUS_ANOMALY": 1, "KNOWN_ATTACK": 1}
    assert [a.row_index for a in alerts] == [2, 1]
    assert alerts[0].mitre is not None and alerts[0].mitre.technique_id == "T1071"
    assert alerts[1].mitre is None

    # At threshold=60: only KNOWN_ATTACK remains.
    high_alerts, high_summary = build_alerts(
        meta, preds, mitre_map, ae_threshold=ae_thr, report_threshold=60.0, model_version="v1"
    )
    assert high_summary.reported_alerts == 1
    assert high_alerts[0].row_index == 2
