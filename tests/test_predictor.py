"""Unit tests for hybrid Predictor logic and 500-row parity with ids_predict.py."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinelai.inference.loader import ModelBundle
from sentinelai.inference.predictor import Predictor, score_hybrid_arrays

MODEL_DIR = Path("ids_production_model (1)")


@pytest.fixture(scope="module")
def loaded_bundle() -> ModelBundle:
    return ModelBundle.load(MODEL_DIR)


def test_sup_conf_zero_matches_ids_predict_rules() -> None:
    # Classes: 0=Benign, 1=Bot, 2=DDoS
    class_names = ["Benign", "Bot", "DDoS"]
    ae_threshold = 0.01
    proba = np.array(
        [
            [0.90, 0.05, 0.05],  # RF benign, AE <= threshold -> BENIGN
            [0.85, 0.10, 0.05],  # RF benign, AE > threshold  -> SUSPICIOUS_ANOMALY
            [0.30, 0.40, 0.30],  # RF non-benign even at 0.40 -> KNOWN_ATTACK (SUP_CONF=0.0)
        ],
        dtype=np.float64,
    )
    ae_err = np.array([0.005, 0.025, 0.050], dtype=np.float64)

    results, df = score_hybrid_arrays(
        proba=proba,
        anomaly_scores=ae_err,
        class_names=class_names,
        benign_id=0,
        benign_class="Benign",
        ae_threshold=ae_threshold,
        sup_conf=0.0,
        rf_low_conf_flag=0.5,
    )

    assert results[0].verdict == "BENIGN"
    assert results[0].stage_that_fired == "NONE"
    assert results[0].rf_low_confidence_attack is False

    assert results[1].verdict == "SUSPICIOUS_ANOMALY"
    assert results[1].attack_class == "Unknown"
    assert results[1].stage_that_fired == "AUTOENCODER"
    assert results[1].rf_low_confidence_attack is False

    assert results[2].verdict == "KNOWN_ATTACK"
    assert results[2].attack_class == "Bot"
    assert results[2].stage_that_fired == "RF"
    assert results[2].rf_low_confidence_attack is True
    assert df["is_attack"].tolist() == [0, 1, 1]


def test_sup_conf_half_boundary_and_fallback_to_autoencoder() -> None:
    class_names = ["Benign", "Bot", "DDoS"]
    ae_threshold = 0.01
    proba = np.array(
        [
            [0.25, 0.50, 0.25],  # confidence == 0.50 (exact threshold) -> KNOWN_ATTACK by RF
            [0.26, 0.49, 0.25],  # confidence == 0.49 (< 0.50), AE > thr -> SUSPICIOUS_ANOMALY
            [0.26, 0.49, 0.25],  # confidence == 0.49 (< 0.50), AE <= thr -> BENIGN
            [0.80, 0.15, 0.05],  # RF benign, AE > thr -> SUSPICIOUS_ANOMALY
        ],
        dtype=np.float64,
    )
    ae_err = np.array([0.05, 0.02, 0.005, 0.03], dtype=np.float64)

    results, _ = score_hybrid_arrays(
        proba=proba,
        anomaly_scores=ae_err,
        class_names=class_names,
        benign_id=0,
        benign_class="Benign",
        ae_threshold=ae_threshold,
        sup_conf=0.5,
        rf_low_conf_flag=0.5,
    )

    # Row 0: exact equality confidence == SUP_CONF stays KNOWN_ATTACK.
    assert results[0].verdict == "KNOWN_ATTACK"
    assert results[0].attack_class == "Bot"
    assert results[0].stage_that_fired == "RF"
    assert results[0].rf_confidence == pytest.approx(0.50)
    assert results[0].rf_low_confidence_attack is False

    # Row 1: below SUP_CONF -> routed to AE -> SUSPICIOUS_ANOMALY, low-conf flag still True.
    assert results[1].verdict == "SUSPICIOUS_ANOMALY"
    assert results[1].attack_class == "Unknown"
    assert results[1].stage_that_fired == "AUTOENCODER"
    assert results[1].rf_class == "Bot"
    assert results[1].rf_confidence == pytest.approx(0.49)
    assert results[1].rf_low_confidence_attack is True

    # Row 2: below SUP_CONF -> routed to AE -> BENIGN, low-conf flag still True.
    assert results[2].verdict == "BENIGN"
    assert results[2].attack_class == "Benign"
    assert results[2].stage_that_fired == "NONE"
    assert results[2].rf_class == "Bot"
    assert results[2].rf_low_confidence_attack is True

    # Row 3: RF benign -> AE -> SUSPICIOUS_ANOMALY, low-conf flag False.
    assert results[3].verdict == "SUSPICIOUS_ANOMALY"
    assert results[3].stage_that_fired == "AUTOENCODER"
    assert results[3].rf_low_confidence_attack is False


def test_predictor_chunking_and_retained_frames(loaded_bundle: ModelBundle) -> None:
    rng = np.random.default_rng(7)
    raw_df = pd.DataFrame(
        rng.uniform(0.0, 500.0, size=(30, len(loaded_bundle.raw_columns))),
        columns=loaded_bundle.raw_columns,
    )
    raw_df.insert(0, "Flow ID", [f"id-{i}" for i in range(30)])

    single = Predictor(loaded_bundle, chunk_size=100).predict_batch(raw_df)
    chunked = Predictor(loaded_bundle, chunk_size=11).predict_batch(raw_df)

    assert single.summary.total_flows == 30
    assert list(single.metadata_df.columns) == ["Flow ID"]
    assert list(single.raw_aligned_df.columns) == loaded_bundle.raw_columns
    assert list(single.preprocessed_df.columns) == loaded_bundle.feature_names
    assert (single.results_df["anomaly_score"] >= 0.0).all()
    assert (single.results_df["anomaly_ratio"] >= 0.0).all()

    assert single.results_df["verdict"].tolist() == chunked.results_df["verdict"].tolist()
    np.testing.assert_allclose(
        single.results_df["anomaly_score"].to_numpy(),
        chunked.results_df["anomaly_score"].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )


def test_parity_500_rows_against_ids_predict(loaded_bundle: ModelBundle) -> None:
    """Verify exact 500-row parity between Predictor (SUP_CONF=0.0) and ids_predict.IDSDetector."""
    sys.path.insert(0, str(MODEL_DIR.resolve()))
    from ids_predict import IDSDetector  # noqa: PLC0415

    detector = IDSDetector(str(MODEL_DIR))

    csv_override = os.environ.get("SENTINEL_PARITY_CSV")
    if csv_override and Path(csv_override).is_file():
        df = pd.read_csv(csv_override).head(500)
    else:
        # Build 500 diverse deterministic CICIDS flows spanning small, medium, and large scales.
        rng = np.random.default_rng(2026)
        n_cols = len(loaded_bundle.raw_columns)
        part_zero = np.zeros((50, n_cols), dtype=np.float64)
        part_low = rng.uniform(0.0, 100.0, size=(150, n_cols))
        part_mid = rng.lognormal(mean=4.0, sigma=2.5, size=(150, n_cols))
        part_high = rng.uniform(0.0, 1e6, size=(150, n_cols))
        data = np.vstack([part_zero, part_low, part_mid, part_high])
        df = pd.DataFrame(data, columns=loaded_bundle.raw_columns)

    assert len(df) == 500

    # Align identically for reference IDSDetector if a real CSV has padded/NaN/Inf cells.
    predictor = Predictor(loaded_bundle, sup_conf=0.0, rf_low_conf_flag=0.5)
    batch = predictor.predict_batch(df)

    # ids_predict.py expects raw numeric flow columns matching training; pass aligned raw features
    # when synthetic or CSV-sourced so NaNs/spaces don't crash the reference script.
    ref_out = detector.predict(batch.raw_aligned_df)

    verdict_map = {
        "Known attack": "KNOWN_ATTACK",
        "Unknown anomaly": "SUSPICIOUS_ANOMALY",
        "Benign": "BENIGN",
    }
    expected_verdicts = [verdict_map[v] for v in ref_out["verdict"].tolist()]

    assert batch.results_df["verdict"].tolist() == expected_verdicts
    assert batch.results_df["attack_class"].tolist() == ref_out["attack_type"].tolist()
    assert batch.results_df["is_attack"].tolist() == ref_out["is_attack"].tolist()
    np.testing.assert_allclose(
        batch.results_df["rf_confidence"].to_numpy(),
        ref_out["supervised_confidence"].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        batch.results_df["anomaly_score"].to_numpy(),
        ref_out["anomaly_score"].to_numpy(),
        rtol=1e-6,
        atol=1e-7,
    )
