"""Unit tests for v2 Pydantic schemas and settings loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from sentinelai.config import Settings, load_settings
from sentinelai.schemas import BatchSummary, ErrorBody, Flow, HybridResult, ModelInfo


def test_flow_valid_with_aliases_and_extras() -> None:
    flow = Flow(
        **{
            "Flow ID": "flow-1",
            "Source IP": "10.0.0.1",
            "Destination IP": "10.0.0.2",
            "Timestamp": "2026-12-06T12:00:00Z",
            " Dst Port ": "443",
            "Flow Duration": 1200,
        }
    )
    assert flow.flow_id == "flow-1"
    assert flow.source_ip == "10.0.0.1"
    feat = flow.to_feature_dict()
    assert feat["Dst Port"] == 443.0
    assert feat["Flow Duration"] == 1200.0


def test_flow_rejects_empty_and_non_numeric() -> None:
    with pytest.raises(ValidationError):
        Flow(**{"Flow ID": "only-meta"})

    with pytest.raises(ValidationError):
        Flow(**{"Dst Port": "not-a-number"})

    with pytest.raises(ValidationError):
        Flow(features={"Dst Port": float("nan")})

    with pytest.raises(ValidationError):
        Flow(features={"Dst Port": True})


def test_hybrid_result_valid_and_invalid() -> None:
    res = HybridResult(
        verdict="KNOWN_ATTACK",
        attack_class="Bot",
        confidence=0.92,
        anomaly_score=0.002,
        anomaly_ratio=0.22,
        stage_that_fired="RF",
        severity="CRITICAL",
        rf_class="Bot",
        rf_confidence=0.92,
        rf_low_confidence_attack=False,
    )
    assert res.verdict == "KNOWN_ATTACK"

    with pytest.raises(ValidationError):
        HybridResult(
            verdict="INVALID",
            attack_class="Bot",
            confidence=0.9,
            anomaly_score=0.001,
            anomaly_ratio=0.1,
            stage_that_fired="RF",
            severity="HIGH",
            rf_class="Bot",
            rf_confidence=0.9,
            rf_low_confidence_attack=False,
        )

    with pytest.raises(ValidationError):
        HybridResult(
            verdict="BENIGN",
            attack_class="Benign",
            confidence=1.5,  # > 1.0
            anomaly_score=0.0,
            anomaly_ratio=0.0,
            stage_that_fired="NONE",
            severity="NONE",
            rf_class="Benign",
            rf_confidence=0.9,
            rf_low_confidence_attack=False,
        )


def test_batch_summary_count_invariant() -> None:
    summary = BatchSummary(
        total_flows=5,
        benign_count=3,
        known_attack_count=1,
        suspicious_anomaly_count=1,
        low_confidence_attack_count=1,
        attack_class_counts={"Benign": 3, "Bot": 1, "Unknown": 1},
        severity_counts={"NONE": 3, "HIGH": 1, "LOW": 1},
        missing_raw_columns=[],
        model_version="abc123",
    )
    assert summary.total_flows == 5

    with pytest.raises(ValidationError):
        BatchSummary(
            total_flows=10,
            benign_count=3,
            known_attack_count=1,
            suspicious_anomaly_count=1,
            low_confidence_attack_count=0,
            model_version="abc123",
        )


def test_model_info_and_error_body() -> None:
    info = ModelInfo(
        model_dir="ids_production_model (1)",
        model_version="deadbeef",
        supervised_model_type="RandomForestClassifier",
        anomaly_detector_type="Autoencoder",
        ae_threshold=0.0089,
        sup_conf=0.0,
        rf_low_conf_flag=0.5,
        benign_class="Benign",
        benign_class_id=0,
        class_names=["Benign", "Bot"],
        raw_columns=["Dst Port"],
        selected_features=["Dst Port"],
        file_hashes={"config.json": "abcd"},
        versions={"python": "3.13.1"},
    )
    assert info.ae_threshold > 0

    err = ErrorBody(error="Bad Request", detail="Missing CSV", code="INVALID_UPLOAD")
    assert err.code == "INVALID_UPLOAD"


def test_load_settings_from_json(tmp_path: Path) -> None:
    cfg_path = tmp_path / "settings.json"
    cfg_path.write_text(
        json.dumps(
            {
                "MODEL_DIR": "ids_production_model (1)",
                "SUP_CONF": 0.5,
                "RF_LOW_CONF_FLAG": 0.6,
                "PINNED_SHA256": {"config.json": "abc"},
            }
        ),
        encoding="utf-8",
    )
    s = load_settings(cfg_path)
    assert isinstance(s, Settings)
    assert s.SUP_CONF == 0.5
    assert s.RF_LOW_CONF_FLAG == 0.6
    assert s.PINNED_SHA256 == {"config.json": "abc"}
