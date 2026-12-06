"""Population Stability Index (PSI) drift detection against training reference distributions."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Standard Normal deciles (each bin holds expected probability 0.10 for StandardScaler outputs).
_STD_NORMAL_DECILES: tuple[float, ...] = (
    float("-inf"),
    -1.2815515655446004,
    -0.8416212335729143,
    -0.5244005127080407,
    -0.2533471031357997,
    0.0,
    0.2533471031357997,
    0.5244005127080407,
    0.8416212335729143,
    1.2815515655446004,
    float("inf"),
)


def compute_psi(
    expected_probs: Sequence[float],
    actual_values: np.ndarray,
    bin_edges: Sequence[float],
    *,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) for a single numeric feature."""
    if len(actual_values) == 0:
        return 0.0

    counts, _ = np.histogram(actual_values, bins=np.asarray(bin_edges, dtype=np.float64))
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0

    actual_probs = np.clip(counts.astype(np.float64) / total, eps, None)
    actual_probs = actual_probs / actual_probs.sum()

    exp = np.clip(np.asarray(expected_probs, dtype=np.float64), eps, None)
    exp = exp / exp.sum()

    psi = float(np.sum((actual_probs - exp) * np.log(actual_probs / exp)))
    return max(0.0, psi)


def load_reference_profile(
    model_dir: Path | str,
    feature_names: Sequence[str],
) -> dict[str, dict[str, list[float]]]:
    """Load per-feature reference bin edges and expected proportions.

    Precedence:
    1. `feature_bins` in `metrics.json` or `reference_profile.json` if provided.
    2. Otherwise, standard-normal deciles for the StandardScaler-normalized features
       (plus `ref_scores.npz['ae']` deciles for `ae_reconstruction_mse` if present).
    """
    root = Path(model_dir)
    profile: dict[str, dict[str, list[float]]] = {}

    for candidate_name in ("metrics.json", "reference_profile.json"):
        path = root / candidate_name
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                fb = data.get("feature_bins")
                if isinstance(fb, dict):
                    for feat, spec in fb.items():
                        if isinstance(spec, dict) and "edges" in spec and "expected_probs" in spec:
                            profile[str(feat)] = {
                                "edges": [float(x) for x in spec["edges"]],
                                "expected_probs": [float(x) for x in spec["expected_probs"]],
                            }
            except Exception:
                pass

    default_edges = list(_STD_NORMAL_DECILES)
    default_probs = [0.1] * 10
    for feat in feature_names:
        if feat not in profile:
            profile[str(feat)] = {
                "edges": default_edges,
                "expected_probs": default_probs,
            }

    ref_npz = root / "ref_scores.npz"
    if "ae_reconstruction_mse" not in profile and ref_npz.is_file():
        try:
            ref = np.load(ref_npz)
            if "ae" in ref.files and len(ref["ae"]) >= 100:
                ae_ref = np.asarray(ref["ae"], dtype=np.float64)
                quantiles = np.quantile(ae_ref, np.linspace(0.0, 1.0, 11))
                quantiles[0] = float("-inf")
                quantiles[-1] = float("inf")
                # Ensure strictly increasing edges if ties occur.
                for i in range(1, len(quantiles) - 1):
                    if quantiles[i] <= quantiles[i - 1]:
                        quantiles[i] = quantiles[i - 1] + 1e-12
                profile["ae_reconstruction_mse"] = {
                    "edges": [float(x) for x in quantiles],
                    "expected_probs": [0.1] * 10,
                }
        except Exception:
            pass

    return profile


def compute_scan_drift(
    preprocessed_df: pd.DataFrame,
    *,
    anomaly_scores: np.ndarray | Sequence[float] | None = None,
    reference_profile: dict[str, dict[str, list[float]]] | None = None,
    psi_threshold: float = 0.2,
) -> dict[str, Any]:
    """Compute PSI per feature and return features exceeding `psi_threshold`."""
    if len(preprocessed_df) == 0:
        return {
            "psi_threshold": psi_threshold,
            "max_psi": 0.0,
            "drifted_features": [],
            "feature_psi": {},
        }

    ref = reference_profile or load_reference_profile(
        Path("ids_production_model (1)"), list(preprocessed_df.columns)
    )
    feature_psi: dict[str, float] = {}
    for col in preprocessed_df.columns:
        spec = ref.get(str(col))
        if not spec:
            continue
        vals = preprocessed_df[col].to_numpy(dtype=np.float64, copy=False)
        vals = vals[np.isfinite(vals)]
        psi = compute_psi(spec["expected_probs"], vals, spec["edges"])
        feature_psi[str(col)] = round(psi, 4)

    if anomaly_scores is not None and "ae_reconstruction_mse" in ref:
        spec = ref["ae_reconstruction_mse"]
        arr = np.asarray(anomaly_scores, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        feature_psi["ae_reconstruction_mse"] = round(
            compute_psi(spec["expected_probs"], arr, spec["edges"]), 4
        )

    drifted = [
        {"feature": feat, "psi": psi}
        for feat, psi in sorted(feature_psi.items(), key=lambda kv: (-kv[1], kv[0]))
        if psi > psi_threshold
    ]
    max_psi = max(feature_psi.values()) if feature_psi else 0.0

    return {
        "psi_threshold": psi_threshold,
        "max_psi": round(max_psi, 4),
        "drifted_features": drifted,
        "feature_psi": feature_psi,
    }
