"""Score a CICIDS flow CSV (or deterministic synthetic batch) and print ScanSummary + Alerts JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sentinelai.config import load_settings
from sentinelai.decision.explain import Explainer
from sentinelai.decision.mitre import build_mitre_map
from sentinelai.decision.risk import build_alerts, score_risk_dataframe
from sentinelai.inference.loader import ModelBundle
from sentinelai.inference.predictor import Predictor


def _build_synthetic_flows(raw_columns: list[str], n_rows: int) -> pd.DataFrame:
    """Create deterministic multi-regime synthetic flows for offline CLI verification."""
    rng = np.random.default_rng(2026)
    n_cols = len(raw_columns)
    n_zero = max(1, n_rows // 5)
    n_low = max(1, n_rows // 3)
    n_mid = max(1, n_rows // 3)
    n_high = max(1, n_rows - n_zero - n_low - n_mid)

    parts = [
        np.zeros((n_zero, n_cols), dtype=np.float64),
        rng.uniform(0.0, 100.0, size=(n_low, n_cols)),
        rng.lognormal(mean=4.0, sigma=2.5, size=(n_mid, n_cols)),
        rng.uniform(0.0, 1e6, size=(n_high, n_cols)),
    ]
    data = np.vstack(parts)[:n_rows]
    df = pd.DataFrame(data, columns=raw_columns)
    df.insert(0, "Flow ID", [f"syn-{i:04d}" for i in range(len(df))])
    df.insert(1, "Source IP", [f"10.0.{i % 5}.{(i % 200) + 1}" for i in range(len(df))])
    df.insert(2, "Destination IP", ["192.168.1.10"] * len(df))
    df.insert(3, "Timestamp", ["2026-12-06T12:00:00Z"] * len(df))
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score CICIDS flows and output JSON alerts.")
    parser.add_argument("csv_path", nargs="?", help="Path to CICIDS-style flow CSV file.")
    parser.add_argument(
        "--synthetic",
        type=int,
        default=0,
        help="Generate N synthetic flows instead of reading a CSV file.",
    )
    parser.add_argument(
        "--settings",
        type=Path,
        default=None,
        help="Optional path to settings.json.",
    )
    parser.add_argument(
        "--max-alerts",
        type=int,
        default=10,
        help="Maximum ranked alerts to print in JSON output (default: 10).",
    )
    args = parser.parse_args(argv)

    settings = load_settings(args.settings)
    bundle = ModelBundle.load(
        settings.MODEL_DIR,
        pinned_hashes=settings.PINNED_SHA256 or None,
    )

    if args.synthetic > 0:
        raw_df = _build_synthetic_flows(bundle.raw_columns, args.synthetic)
    elif args.csv_path:
        csv_file = Path(args.csv_path)
        if not csv_file.is_file():
            print(f"CSV file not found: {csv_file}", file=sys.stderr)
            return 2
        raw_df = pd.read_csv(csv_file)
    else:
        print("Provide a csv_path or --synthetic N.", file=sys.stderr)
        return 2

    predictor = Predictor(
        bundle,
        sup_conf=settings.SUP_CONF,
        rf_low_conf_flag=settings.RF_LOW_CONF_FLAG,
        chunk_size=settings.CHUNK_SIZE,
        ae_batch_size=settings.AE_BATCH_SIZE,
    )
    batch = predictor.predict_batch(raw_df)

    scored_df = score_risk_dataframe(batch.results_df, ae_threshold=bundle.ae_threshold)
    explainer = Explainer(bundle, ae_batch_size=settings.AE_BATCH_SIZE)
    explanations = explainer.explain_scan_alerts(
        scored_df,
        batch.preprocessed_df,
        batch.raw_aligned_df,
        topk_explain_flows=settings.TOPK_EXPLAIN_FLOWS,
        topk_features=settings.TOPK_SHAP,
        timeout_seconds=settings.SHAP_TIMEOUT_SECONDS,
    )

    mitre_map = build_mitre_map(bundle.class_names, benign_class_id=bundle.benign_class_id)
    alerts, summary = build_alerts(
        batch.metadata_df,
        batch.results_df,
        mitre_map,
        ae_threshold=bundle.ae_threshold,
        report_threshold=settings.REPORT_THRESHOLD,
        model_version=bundle.model_version,
        missing_raw_columns=batch.summary.missing_raw_columns,
        explanations_by_row=explanations,
    )

    payload = {
        "summary": summary.model_dump(),
        "alerts": [alert.model_dump() for alert in alerts[: args.max_alerts]],
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
