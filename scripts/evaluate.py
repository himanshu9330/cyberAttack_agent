"""Evaluate the full hybrid pipeline (Predictor + Risk Engine + Drift) and write pipeline_eval.json."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from sentinelai.config import Settings, load_settings
from sentinelai.decision.drift import compute_scan_drift, load_reference_profile
from sentinelai.decision.risk import score_risk_dataframe
from sentinelai.inference.loader import ModelBundle
from sentinelai.inference.predictor import Predictor


def _build_synthetic_eval_df(
    bundle: ModelBundle,
    *,
    n_rows: int = 300,
    include_held_out_zero_day: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Create a deterministic labeled synthetic evaluation DataFrame (when no CSV is supplied)."""
    rng = np.random.default_rng(42)
    n_cols = len(bundle.raw_columns)
    n_benign = n_rows // 2
    n_zero_day = n_rows // 6 if include_held_out_zero_day else 0
    n_attack = n_rows - n_benign - n_zero_day

    # Benign-like small/zero flows vs high-magnitude flows
    benign_x = np.vstack(
        [
            np.zeros((n_benign // 2, n_cols), dtype=np.float64),
            rng.uniform(0.0, 25.0, size=(n_benign - n_benign // 2, n_cols)),
        ]
    )
    attack_x = rng.uniform(1e4, 1e6, size=(n_attack, n_cols))
    zero_day_x = rng.uniform(5e4, 2e6, size=(n_zero_day, n_cols))

    parts = [benign_x, attack_x] + ([zero_day_x] if n_zero_day > 0 else [])
    data = np.vstack(parts)
    df = pd.DataFrame(data, columns=bundle.raw_columns)

    # Probe real RF predictions on attack_x so per-class labels match actual RF classes.
    probe = Predictor(bundle, sup_conf=0.0).predict_batch(df.iloc[n_benign : n_benign + n_attack])
    attack_labels = probe.results_df["rf_class"].tolist()

    labels = [bundle.benign_class] * n_benign + attack_labels
    zero_day_classes: list[str] = []
    if n_zero_day > 0:
        labels.extend(["NovelZeroDay"] * n_zero_day)
        zero_day_classes.append("NovelZeroDay")

    df["Label"] = labels
    return df, zero_day_classes


def evaluate_dataframe(
    df: pd.DataFrame,
    *,
    bundle: ModelBundle,
    settings: Settings,
    label_col: str = "Label",
    zero_day_classes: Sequence[str] = (),
    data_source: str = "csv",
) -> dict[str, Any]:
    """Run Predictor + Risk Engine on labeled flows and compute precision, recall, FPR, and drift."""
    stripped_map = {str(c).strip(): c for c in df.columns}
    if label_col not in stripped_map:
        raise ValueError(f"Label column {label_col!r} not found in evaluation CSV")

    actual_col = stripped_map[label_col]
    y_true = df[actual_col].astype(str).str.strip().tolist()
    features_df = df.drop(columns=[actual_col])

    predictor = Predictor(
        bundle,
        sup_conf=settings.SUP_CONF,
        rf_low_conf_flag=settings.RF_LOW_CONF_FLAG,
        chunk_size=settings.CHUNK_SIZE,
        ae_batch_size=settings.AE_BATCH_SIZE,
    )
    batch = predictor.predict_batch(features_df)
    scored = score_risk_dataframe(batch.results_df, ae_threshold=bundle.ae_threshold)

    # Map known class names case-insensitively to canonical config.json spelling.
    canonical_by_lower = {c.lower(): c for c in bundle.class_names}
    y_true_norm = [canonical_by_lower.get(lbl.lower(), lbl) for lbl in y_true]
    y_pred_rf = scored["rf_class"].astype(str).tolist()

    known_labels_present = [
        c for c in bundle.class_names if c in set(y_true_norm) or c in set(y_pred_rf)
    ]
    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true_norm,
        y_pred_rf,
        labels=known_labels_present,
        zero_division=0,
    )
    per_class_metrics = {
        cls_name: {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
        }
        for cls_name, p, r, f, s in zip(known_labels_present, prec, rec, f1, supp, strict=True)
    }

    # Benign false-positive rate broken down by severity tier.
    benign_mask = np.array([lbl.lower() == bundle.benign_class.lower() for lbl in y_true_norm])
    n_benign = int(benign_mask.sum())
    benign_severities = Counter(scored.loc[benign_mask, "severity"].astype(str).tolist())
    benign_alert_rate = {
        sev: round(benign_severities.get(sev, 0) / n_benign, 6) if n_benign else 0.0
        for sev in ("High", "Medium", "None")
    }
    benign_fpr = (
        round((benign_severities.get("High", 0) + benign_severities.get("Medium", 0)) / n_benign, 6)
        if n_benign
        else 0.0
    )

    # Zero-day recall on held-out / unseen attack classes.
    zd_set = {z.strip().lower() for z in zero_day_classes if z.strip()}
    if not zd_set:
        # Automatically treat any non-benign label absent from config.json as held-out zero-day.
        zd_set = {
            lbl.lower()
            for lbl in set(y_true_norm)
            if lbl.lower() != bundle.benign_class.lower() and lbl.lower() not in canonical_by_lower
        }

    if zd_set:
        zd_mask = np.array([lbl.lower() in zd_set for lbl in y_true_norm])
        n_zd = int(zd_mask.sum())
        zd_flagged = int(scored.loc[zd_mask, "possible_zero_day"].sum()) if n_zd else 0
        zd_reported = (
            int((scored.loc[zd_mask, "risk_score"] >= settings.REPORT_THRESHOLD).sum()) if n_zd else 0
        )
        zero_day_summary: dict[str, Any] = {
            "classes": sorted(zd_set),
            "support": n_zd,
            "possible_zero_day_flagged": zd_flagged,
            "possible_zero_day_recall": round(zd_flagged / n_zd, 4) if n_zd else None,
            "reported_alert_recall": round(zd_reported / n_zd, 4) if n_zd else None,
        }
    else:
        zero_day_summary = {
            "classes": [],
            "support": 0,
            "possible_zero_day_recall": None,
            "reported_alert_recall": None,
            "note": "No held-out zero-day classes present in evaluated dataset.",
        }

    ref_profile = load_reference_profile(bundle.model_dir, bundle.feature_names)
    drift = compute_scan_drift(
        batch.preprocessed_df,
        anomaly_scores=scored["anomaly_score"].to_numpy(),
        reference_profile=ref_profile,
        psi_threshold=0.2,
    )

    return {
        "data_source": data_source,
        "model_version": bundle.model_version,
        "total_rows": len(df),
        "sup_conf": settings.SUP_CONF,
        "ae_threshold": bundle.ae_threshold,
        "report_threshold": settings.REPORT_THRESHOLD,
        "per_class_metrics": per_class_metrics,
        "benign_support": n_benign,
        "benign_false_positive_rate": benign_fpr,
        "benign_alert_rate_by_severity": benign_alert_rate,
        "zero_day_recall": zero_day_summary,
        "drift_summary": drift,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate hybrid IDS + risk pipeline.")
    parser.add_argument("csv_path", nargs="?", help="Path to labeled held-out test CSV.")
    parser.add_argument("--label-col", default="Label", help="Ground-truth label column name.")
    parser.add_argument(
        "--zero-day-classes",
        nargs="*",
        default=[],
        help="Optional held-out class names to evaluate zero-day recall.",
    )
    parser.add_argument(
        "--synthetic",
        type=int,
        default=0,
        help="Generate N deterministic synthetic labeled rows when no CSV is on disk.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/pipeline_eval.json"),
        help="Output JSON path (default: reports/pipeline_eval.json).",
    )
    args = parser.parse_args(argv)

    settings = load_settings()
    bundle = ModelBundle.load(settings.MODEL_DIR, pinned_hashes=settings.PINNED_SHA256 or None)

    if args.csv_path:
        csv_file = Path(args.csv_path)
        if not csv_file.is_file():
            print(f"Evaluation CSV not found: {csv_file}", file=sys.stderr)
            return 2
        df = pd.read_csv(csv_file)
        zd_classes = list(args.zero_day_classes)
        source = f"csv:{csv_file.name}"
    elif args.synthetic > 0:
        df, syn_zd = _build_synthetic_eval_df(bundle, n_rows=args.synthetic)
        zd_classes = list(args.zero_day_classes) or syn_zd
        source = f"synthetic:{args.synthetic}"
    else:
        print("Provide a held-out test csv_path or --synthetic N.", file=sys.stderr)
        return 2

    report = evaluate_dataframe(
        df,
        bundle=bundle,
        settings=settings,
        label_col=args.label_col,
        zero_day_classes=zd_classes,
        data_source=source,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
