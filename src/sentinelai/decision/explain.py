"""Explainability layer: TreeSHAP for Random Forest attacks and AE error shares for anomalies."""

from __future__ import annotations

import io
import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend safe for headless servers and tests.

from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from sentinelai.inference.loader import ModelBundle  # noqa: E402
from sentinelai.schemas import FlowExplanation, ShapItem  # noqa: E402

logger = logging.getLogger(__name__)


def _extract_class_shap_and_base(
    shap_values: Any,
    expected_value: Any,
    row_idx: int,
    class_id: int,
    n_features: int,
) -> tuple[np.ndarray, float]:
    """Normalize both list-of-arrays and 3-D ndarray SHAP outputs for a single row & class."""
    if isinstance(shap_values, list):
        vec = np.asarray(shap_values[class_id][row_idx], dtype=np.float64)
    else:
        arr = np.asarray(shap_values, dtype=np.float64)
        if arr.ndim == 3:
            vec = arr[row_idx, :, class_id]
        elif arr.ndim == 2:
            vec = arr[row_idx, :]
        else:
            raise ValueError(f"Unexpected SHAP array shape {arr.shape}")

    if vec.shape != (n_features,):
        raise ValueError(f"Expected SHAP vector of length {n_features}, got {vec.shape}")

    exp_arr = np.asarray(expected_value, dtype=np.float64).ravel()
    base_val = float(exp_arr[class_id]) if len(exp_arr) > 1 else float(exp_arr[0])
    return vec, base_val


class Explainer:
    """Startup-built explainer wrapping TreeSHAP (RF) and Autoencoder reconstruction errors."""

    def __init__(self, bundle: ModelBundle, *, ae_batch_size: int = 4096) -> None:
        self.feature_names = list(bundle.feature_names)
        self.raw_columns = list(bundle.raw_columns)
        self.class_names = list(bundle.class_names)
        self.autoencoder = bundle.autoencoder
        self.ae_batch_size = int(ae_batch_size)
        # Build TreeExplainer once at startup using tree-path dependence (no background data).
        self.tree_explainer = shap.TreeExplainer(
            bundle.supervised,
            feature_perturbation="tree_path_dependent",
        )

    def compute_raw_shap(
        self,
        preprocessed_df: pd.DataFrame,
        class_ids: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(shap_matrix, base_values)` for the specified predicted class of each row."""
        n_rows = len(preprocessed_df)
        n_features = len(self.feature_names)
        if n_rows == 0:
            return np.empty((0, n_features), dtype=np.float64), np.empty((0,), dtype=np.float64)
        if len(class_ids) != n_rows:
            raise ValueError(f"class_ids length ({len(class_ids)}) != rows ({n_rows})")

        z = preprocessed_df[self.feature_names].to_numpy(dtype=np.float32, copy=False)
        raw_shap = self.tree_explainer.shap_values(z, check_additivity=False)
        expected = self.tree_explainer.expected_value

        matrix = np.empty((n_rows, n_features), dtype=np.float64)
        bases = np.empty((n_rows,), dtype=np.float64)
        for i, cls_id in enumerate(class_ids):
            vec, base_val = _extract_class_shap_and_base(
                raw_shap, expected, i, int(cls_id), n_features
            )
            matrix[i] = vec
            bases[i] = base_val
        return matrix, bases

    def explain_flows(
        self,
        preprocessed_df: pd.DataFrame,
        class_ids: Sequence[int],
        *,
        raw_df: pd.DataFrame | None = None,
        topk: int = 5,
        timeout_seconds: float = 10.0,
    ) -> list[FlowExplanation]:
        """Explain only the given rows with TreeSHAP, returning top-k signed attributions.

        Computes SHAP on `preprocessed_df` (what the RF sees), displays the corresponding
        raw feature value from `raw_df` when provided, and skips gracefully on timeout.
        """
        n_rows = len(preprocessed_df)
        if n_rows == 0:
            return []

        raw_source = raw_df if raw_df is not None else preprocessed_df

        # Use explicit executor lifecycle without `with` so wait=False returns immediately on timeout.
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(self.compute_raw_shap, preprocessed_df, class_ids)
        try:
            shap_matrix, bases = future.result(timeout=timeout_seconds)
        except FuturesTimeoutError:
            executor.shutdown(wait=False, cancel_futures=True)
            msg = f"TreeSHAP timed out after {timeout_seconds:.1f}s for {n_rows} flows"
            logger.warning(msg)
            return [
                FlowExplanation(method="tree_shap", items=[], skipped_reason=msg)
                for _ in range(n_rows)
            ]
        executor.shutdown(wait=False)

        k = min(max(1, topk), len(self.feature_names))
        explanations: list[FlowExplanation] = []
        for i in range(n_rows):
            vec = shap_matrix[i]
            top_indices = np.argsort(np.abs(vec))[::-1][:k]
            items: list[ShapItem] = []
            for j in top_indices:
                feat = self.feature_names[int(j)]
                pre_val = float(preprocessed_df[feat].iloc[i])
                raw_val = float(raw_source[feat].iloc[i]) if feat in raw_source.columns else pre_val
                val = float(vec[int(j)])
                items.append(
                    ShapItem(
                        feature=feat,
                        raw_value=raw_val,
                        preprocessed_value=pre_val,
                        contribution=val,
                        abs_importance=abs(val),
                    )
                )
            explanations.append(
                FlowExplanation(
                    method="tree_shap",
                    items=items,
                    base_value=float(bases[i]),
                )
            )
        return explanations

    def explain_anomalies(
        self,
        preprocessed_df: pd.DataFrame,
        *,
        raw_df: pd.DataFrame | None = None,
        topk: int = 5,
    ) -> list[FlowExplanation]:
        """Explain SUSPICIOUS_ANOMALY rows via top-k autoencoder squared reconstruction errors."""
        n_rows = len(preprocessed_df)
        if n_rows == 0:
            return []

        raw_source = raw_df if raw_df is not None else preprocessed_df
        z = preprocessed_df[self.feature_names].to_numpy(dtype=np.float32, copy=False)
        recon = self.autoencoder.predict(z, batch_size=self.ae_batch_size, verbose=0)
        sq_err = (z - recon) ** 2
        totals = np.maximum(sq_err.sum(axis=1), 1e-12)

        k = min(max(1, topk), len(self.feature_names))
        explanations: list[FlowExplanation] = []
        for i in range(n_rows):
            row_err = sq_err[i]
            top_indices = np.argsort(row_err)[::-1][:k]
            items: list[ShapItem] = []
            for j in top_indices:
                feat = self.feature_names[int(j)]
                pre_val = float(preprocessed_df[feat].iloc[i])
                raw_val = float(raw_source[feat].iloc[i]) if feat in raw_source.columns else pre_val
                err_val = float(row_err[int(j)])
                share = float(err_val / totals[i])
                items.append(
                    ShapItem(
                        feature=feat,
                        raw_value=raw_val,
                        preprocessed_value=pre_val,
                        contribution=share,
                        abs_importance=err_val,
                    )
                )
            explanations.append(
                FlowExplanation(
                    method="ae_reconstruction",
                    items=items,
                    base_value=None,
                )
            )
        return explanations

    def explain_scan_alerts(
        self,
        scored_df: pd.DataFrame,
        preprocessed_df: pd.DataFrame,
        raw_df: pd.DataFrame,
        *,
        topk_explain_flows: int = 20,
        topk_features: int = 5,
        timeout_seconds: float = 10.0,
    ) -> dict[int, FlowExplanation]:
        """Explain top-K KNOWN_ATTACK rows (TreeSHAP) and SUSPICIOUS_ANOMALY rows (AE error)."""
        explanations: dict[int, FlowExplanation] = {}
        if len(scored_df) == 0:
            return explanations

        verdict = scored_df["verdict"].astype(str).to_numpy()
        risk = scored_df["risk_score"].to_numpy(dtype=np.int64)

        known_positions = np.flatnonzero(verdict == "KNOWN_ATTACK")
        if len(known_positions) > 0:
            known_sorted = known_positions[np.argsort(risk[known_positions])[::-1]][
                :topk_explain_flows
            ]
            pos_list = known_sorted.tolist()
            class_ids = [int(scored_df["rf_class_id"].iloc[p]) for p in pos_list]
            known_expls = self.explain_flows(
                preprocessed_df.iloc[pos_list],
                class_ids,
                raw_df=raw_df.iloc[pos_list],
                topk=topk_features,
                timeout_seconds=timeout_seconds,
            )
            for pos, expl in zip(pos_list, known_expls, strict=True):
                explanations[pos] = expl

        anom_positions = np.flatnonzero(verdict == "SUSPICIOUS_ANOMALY")
        if len(anom_positions) > 0:
            anom_sorted = anom_positions[np.argsort(risk[anom_positions])[::-1]][
                :topk_explain_flows
            ]
            pos_list = anom_sorted.tolist()
            anom_expls = self.explain_anomalies(
                preprocessed_df.iloc[pos_list],
                raw_df=raw_df.iloc[pos_list],
                topk=topk_features,
            )
            for pos, expl in zip(pos_list, anom_expls, strict=True):
                explanations[pos] = expl

        return explanations


def plot_waterfall(explanation: FlowExplanation, *, title: str = "Flow Explanation") -> bytes:
    """Render a feature-attribution waterfall/bar chart to PNG bytes using the Agg backend."""
    fig = Figure(figsize=(8, 4.2), dpi=120)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    if not explanation.items:
        msg = explanation.skipped_reason or "No feature attributions available"
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=10)
        ax.set_axis_off()
    else:
        items = list(reversed(explanation.items))
        labels = [f"{item.feature} ({item.raw_value:.3g})" for item in items]
        values = [item.contribution for item in items]
        colors = ["#d9534f" if v >= 0 else "#337ab7" for v in values]

        y_pos = np.arange(len(labels))
        ax.barh(y_pos, values, color=colors, edgecolor="none", height=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.axvline(0.0, color="#444444", linewidth=0.8)
        xlabel = (
            "Signed TreeSHAP (probability impact)"
            if explanation.method == "tree_shap"
            else "Share of AE Reconstruction Error"
        )
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(title, fontsize=10, pad=10)
        fig.tight_layout()

    buf = io.BytesIO()
    canvas.print_png(buf)
    return buf.getvalue()
