"""Unit tests for TreeSHAP RF explainability, AE anomaly errors, and Agg waterfall plots."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinelai.decision.explain import Explainer, _extract_class_shap_and_base, plot_waterfall
from sentinelai.decision.risk import score_risk_dataframe
from sentinelai.inference.loader import ModelBundle
from sentinelai.inference.predictor import Predictor

MODEL_DIR = Path("ids_production_model (1)")


@pytest.fixture(scope="module")
def bundle_and_explainer() -> tuple[ModelBundle, Explainer]:
    bundle = ModelBundle.load(MODEL_DIR)
    explainer = Explainer(bundle)
    return bundle, explainer


def test_extract_shap_handles_list_and_3d_array_formats() -> None:
    # 2 rows, 3 features, 2 classes
    arr_3d = np.array(
        [
            [[0.1, -0.1], [0.2, -0.2], [0.05, -0.05]],
            [[-0.3, 0.3], [0.1, -0.1], [0.4, -0.4]],
        ]
    )
    list_fmt = [arr_3d[:, :, 0], arr_3d[:, :, 1]]
    expected = np.array([0.6, 0.4])

    v1, b1 = _extract_class_shap_and_base(arr_3d, expected, row_idx=1, class_id=1, n_features=3)
    v2, b2 = _extract_class_shap_and_base(list_fmt, expected, row_idx=1, class_id=1, n_features=3)

    np.testing.assert_allclose(v1, v2)
    np.testing.assert_allclose(v1, np.array([0.3, -0.1, -0.4]))
    assert b1 == b2 == pytest.approx(0.4)


def test_tree_shap_additivity_in_probability_space(
    bundle_and_explainer: tuple[ModelBundle, Explainer],
) -> None:
    bundle, explainer = bundle_and_explainer
    rng = np.random.default_rng(123)
    raw_df = pd.DataFrame(
        rng.uniform(0.0, 5000.0, size=(6, len(bundle.raw_columns))),
        columns=bundle.raw_columns,
    )
    z_df = bundle.preprocess.transform(raw_df)
    z = z_df.to_numpy(dtype=np.float32, copy=False)
    proba = bundle.supervised.predict_proba(z)
    pred_classes = proba.argmax(axis=1)

    shap_matrix, bases = explainer.compute_raw_shap(z_df, pred_classes)
    reconstructed_probs = bases + shap_matrix.sum(axis=1)
    actual_probs = proba[np.arange(len(raw_df)), pred_classes]

    np.testing.assert_allclose(reconstructed_probs, actual_probs, rtol=1e-4, atol=1e-5)


def test_explain_flows_raw_values_and_waterfall_png(
    bundle_and_explainer: tuple[ModelBundle, Explainer],
) -> None:
    bundle, explainer = bundle_and_explainer
    rng = np.random.default_rng(99)
    raw_df = pd.DataFrame(
        rng.lognormal(mean=5.0, sigma=2.0, size=(4, len(bundle.raw_columns))),
        columns=bundle.raw_columns,
    )
    z_df = bundle.preprocess.transform(raw_df)
    proba = bundle.supervised.predict_proba(z_df.to_numpy(dtype=np.float32))
    pred_classes = proba.argmax(axis=1)

    expls = explainer.explain_flows(z_df, pred_classes, raw_df=raw_df, topk=5)
    assert len(expls) == 4
    first = expls[0]
    assert first.method == "tree_shap"
    assert len(first.items) == 5
    # Verify raw_value comes from raw_df rather than preprocessed z_df.
    feat0 = first.items[0].feature
    assert first.items[0].raw_value == pytest.approx(float(raw_df[feat0].iloc[0]))

    png_bytes = plot_waterfall(first, title="TreeSHAP Test")
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_explain_anomalies_and_timeout_skip(
    bundle_and_explainer: tuple[ModelBundle, Explainer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle, explainer = bundle_and_explainer
    rng = np.random.default_rng(77)
    raw_df = pd.DataFrame(
        rng.uniform(0.0, 1e4, size=(3, len(bundle.raw_columns))),
        columns=bundle.raw_columns,
    )
    z_df = bundle.preprocess.transform(raw_df)

    ae_expls = explainer.explain_anomalies(z_df, raw_df=raw_df, topk=5)
    assert len(ae_expls) == 3
    assert ae_expls[0].method == "ae_reconstruction"
    assert len(ae_expls[0].items) == 5
    shares = [item.contribution for item in ae_expls[0].items]
    assert all(0.0 <= s <= 1.0 for s in shares)
    assert sum(shares) <= 1.0 + 1e-6

    png_bytes = plot_waterfall(ae_expls[0], title="AE Error Test")
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    # Simulate slow SHAP execution to verify graceful timeout skip.
    def slow_shap(*args, **kwargs):
        time.sleep(0.25)
        return np.zeros((3, len(bundle.feature_names))), np.zeros(3)

    monkeypatch.setattr(explainer, "compute_raw_shap", slow_shap)
    skipped = explainer.explain_flows(z_df, [0, 0, 0], raw_df=raw_df, timeout_seconds=0.02)
    assert all(ex.skipped_reason is not None and ex.items == [] for ex in skipped)


def test_explain_scan_alerts_skips_benign_and_caps_topk(
    bundle_and_explainer: tuple[ModelBundle, Explainer],
) -> None:
    bundle, explainer = bundle_and_explainer
    rng = np.random.default_rng(2026)
    raw_df = pd.DataFrame(
        rng.lognormal(mean=4.0, sigma=2.5, size=(40, len(bundle.raw_columns))),
        columns=bundle.raw_columns,
    )
    batch = Predictor(bundle, sup_conf=0.0).predict_batch(raw_df)
    scored = score_risk_dataframe(batch.results_df, ae_threshold=bundle.ae_threshold)

    explanations = explainer.explain_scan_alerts(
        scored,
        batch.preprocessed_df,
        batch.raw_aligned_df,
        topk_explain_flows=3,
        topk_features=5,
    )
    for pos, expl in explanations.items():
        verdict = scored["verdict"].iloc[pos]
        assert verdict != "BENIGN"
        if verdict == "KNOWN_ATTACK":
            assert expl.method == "tree_shap"
        else:
            assert expl.method == "ae_reconstruction"

    known_explained = sum(1 for e in explanations.values() if e.method == "tree_shap")
    assert known_explained <= 3
