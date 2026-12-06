"""Tests for Task 8: PSI drift detection, evaluation pipeline, feedback export, and PDF drift."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sentinelai.config import Settings
from sentinelai.db.models import AlertRecord, FeedbackRecord, ScanRecord
from sentinelai.db.session import create_session_factory
from sentinelai.decision.drift import compute_scan_drift, load_reference_profile
from sentinelai.inference.loader import ModelBundle, PreprocessBundle, _import_keras
from sentinelai.reports.pdf import build_scan_report_pdf


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, Path(rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


evaluate_dataframe = _load_script("evaluate_script", "scripts/evaluate.py").evaluate_dataframe
export_feedback_csv = _load_script(
    "export_feedback_script", "scripts/export_feedback.py"
).export_feedback_csv


def _tiny_bundle(tmp_path: Path) -> ModelBundle:
    raw_cols = ["Dst Port", "TotLen Fwd Pkts", "Fwd Pkt Len Max", "Pkt Len Mean"]
    rng = np.random.default_rng(7)
    x0 = rng.normal(0.0, 0.5, size=(30, 4))
    x1 = rng.normal(50.0, 1.0, size=(30, 4))
    x = np.vstack([x0, x1])
    y = np.array([0] * 30 + [1] * 30)

    pipe = Pipeline([("scale", StandardScaler())])
    z = pipe.fit_transform(pd.DataFrame(x, columns=raw_cols)).astype(np.float32)

    rf = RandomForestClassifier(n_estimators=6, max_depth=4, random_state=42)
    rf.fit(z, y)

    keras = _import_keras()
    inp = keras.Input(shape=(4,))
    ae = keras.Model(
        inputs=inp, outputs=keras.layers.Dense(4)(keras.layers.Dense(2, activation="relu")(inp))
    )
    ae.compile(optimizer="adam", loss="mse")
    ae.fit(z[:30], z[:30], epochs=5, batch_size=10, verbose=0)
    benign_recon = ae.predict(z[:30], verbose=0)
    benign_mse = np.mean((z[:30] - benign_recon) ** 2, axis=1)
    ae_thr = float(np.max(benign_mse) * 1.5)

    return ModelBundle(
        model_dir=tmp_path,
        preprocess=PreprocessBundle(pipe, raw_cols, raw_cols),
        supervised=rf,
        autoencoder=ae,
        raw_columns=raw_cols,
        feature_names=raw_cols,
        class_names=["Benign", "Bot"],
        benign_class="Benign",
        benign_class_id=0,
        ae_threshold=ae_thr,
        file_hashes={"config.json": "sha"},
        model_version="eval-test-model-v1",
        versions={"python": "3.13.1"},
        supervised_model_type="RandomForestClassifier",
        anomaly_detector_type="Autoencoder",
        supervised_test_metrics={"accuracy": 0.99},
        anomaly_test_metrics={"ROC_AUC": 0.90},
        target_fpr=0.01,
    )


def test_psi_drift_detects_shifted_features() -> None:
    cols = ["f1", "f2"]
    ref = load_reference_profile(Path("nonexistent_dir"), cols)

    rng = np.random.default_rng(1)
    # f1 follows standard normal (no drift), f2 is shifted by +5 sigma (severe drift > 0.2)
    df = pd.DataFrame({"f1": rng.normal(0.0, 1.0, 500), "f2": rng.normal(5.0, 0.5, 500)})
    drift = compute_scan_drift(df, reference_profile=ref, psi_threshold=0.2)

    assert drift["feature_psi"]["f1"] < 0.2
    assert drift["feature_psi"]["f2"] > 0.2
    assert [d["feature"] for d in drift["drifted_features"]] == ["f2"]


def test_evaluate_pipeline_and_pdf_drift_section(tmp_path: Path) -> None:
    bundle = _tiny_bundle(tmp_path)
    settings = Settings(MODEL_DIR=tmp_path, REPORT_THRESHOLD=25.0)
    rng = np.random.default_rng(9)

    df = pd.DataFrame(
        np.vstack(
            [
                rng.normal(0.0, 0.5, size=(10, 4)),
                rng.normal(50.0, 1.0, size=(10, 4)),
                rng.normal(500.0, 1.0, size=(5, 4)),
            ]
        ),
        columns=bundle.raw_columns,
    )
    df["Label"] = ["Benign"] * 10 + ["Bot"] * 10 + ["HeldOutZeroDay"] * 5

    report = evaluate_dataframe(
        df,
        bundle=bundle,
        settings=settings,
        label_col="Label",
        zero_day_classes=["HeldOutZeroDay"],
        data_source="unit_test",
    )
    assert report["model_version"] == "eval-test-model-v1"
    assert report["per_class_metrics"]["Bot"]["recall"] >= 0.8
    assert report["benign_false_positive_rate"] <= 0.3
    assert report["zero_day_recall"]["support"] == 5
    assert "drift_summary" in report and report["drift_summary"]["max_psi"] >= 0.0

    # Verify PDF report renders cleanly with model_version and drift_summary.
    scan = ScanRecord(
        id="scan-pdf-drift",
        filename="test.csv",
        status="COMPLETED",
        total_flows=20,
        reported_alerts=10,
        possible_zero_day_count=0,
        verdict_counts={"BENIGN": 10, "KNOWN_ATTACK": 10},
        class_counts={"Benign": 10, "Bot": 10},
        severity_counts={"None": 10, "High": 10},
        missing_raw_columns=[],
        drift_summary={"psi_threshold": 0.2, "max_psi": 1.5, "drifted_features": [{"feature": "Dst Port", "psi": 1.5}]},
        model_version="eval-test-model-v1",
    )
    pdf_bytes = build_scan_report_pdf(scan=scan, incidents=[], top_alerts=[], bundle=bundle)
    assert pdf_bytes.startswith(b"%PDF-")


def test_export_feedback_writes_csv(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'fb.db').as_posix()}"
    engine, session_factory = create_session_factory(db_url)
    try:
        with session_factory() as db:
            scan = ScanRecord(
                id="scan-1",
                filename="x.csv",
                status="COMPLETED",
                total_flows=1,
                reported_alerts=1,
                model_version="v1",
            )
            alert = AlertRecord(
                id="alert-1",
                scan_id="scan-1",
                row_index=0,
                source_ip="10.0.0.1",
                verdict="KNOWN_ATTACK",
                attack_class="Bot",
                rf_class="Bot",
                rf_confidence=0.95,
                rf_low_confidence_attack=False,
                attack_prob=0.95,
                anomaly_score=0.01,
                anomaly_ratio=1.0,
                anomaly_norm=0.5,
                risk_score=98,
                severity="High",
                possible_zero_day=False,
                stage_that_fired="RF",
            )
            fb = FeedbackRecord(
                id="fb-1",
                alert_id="alert-1",
                label="TP",
                analyst_note="Confirmed botnet beacon",
            )
            db.add_all([scan, alert, fb])
            db.commit()
    finally:
        engine.dispose()

    out_csv = tmp_path / "exported_feedback.csv"
    count = export_feedback_csv(db_url, out_csv)
    assert count == 1
    df = pd.read_csv(out_csv)
    assert len(df) == 1
    assert df.loc[0, "label"] == "TP"
    assert df.loc[0, "attack_class"] == "Bot"
