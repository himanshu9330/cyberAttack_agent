"""Hybrid two-stage predictor: Random Forest supervised classifier + Keras Autoencoder."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sentinelai.inference.loader import ModelBundle
from sentinelai.ingest.aligner import align_raw, split_metadata
from sentinelai.schemas import BatchSummary, HybridResult, Severity, StageThatFired, Verdict


def compute_severity(verdict: Verdict, confidence: float, anomaly_ratio: float) -> Severity:
    """Map model verdict and scores deterministically to severity (no LLM on scoring path)."""
    if verdict == "BENIGN":
        return "NONE"
    if verdict == "KNOWN_ATTACK":
        if confidence >= 0.90:
            return "CRITICAL"
        if confidence >= 0.70:
            return "HIGH"
        if confidence >= 0.50:
            return "MEDIUM"
        return "LOW"
    # SUSPICIOUS_ANOMALY: scale severity by how far reconstruction error exceeds AE_THRESHOLD.
    if anomaly_ratio >= 3.0:
        return "CRITICAL"
    if anomaly_ratio >= 2.0:
        return "HIGH"
    if anomaly_ratio >= 1.25:
        return "MEDIUM"
    return "LOW"


def score_hybrid_arrays(
    *,
    proba: np.ndarray,
    anomaly_scores: np.ndarray,
    class_names: Sequence[str],
    benign_id: int,
    benign_class: str,
    ae_threshold: float,
    sup_conf: float = 0.0,
    rf_low_conf_flag: float = 0.5,
) -> tuple[list[HybridResult], pd.DataFrame]:
    """Apply the hybrid RF -> Autoencoder decision cascade to precomputed model outputs.

    Decision rules:
    - RF predicts `rf_cls = argmax(proba)` and `rf_conf = max(proba)`.
    - `rf_low_confidence_attack` is True whenever RF picks a non-benign class with
      `rf_conf < rf_low_conf_flag`, regardless of the final verdict.
    - When `sup_conf == 0.0`, any non-benign RF prediction is `KNOWN_ATTACK` (`stage_that_fired="RF"`),
      matching `ids_predict.py` verbatim.
    - When `sup_conf > 0.0`, a non-benign RF prediction with `rf_conf >= sup_conf` is
      `KNOWN_ATTACK` (`stage_that_fired="RF"`), while `rf_conf < sup_conf` falls through
      to the Autoencoder (alongside RF benign predictions).
    - For rows routed to the Autoencoder: `anomaly_score > ae_threshold` yields
      `SUSPICIOUS_ANOMALY` (`attack_class="Unknown"`, `stage_that_fired="AUTOENCODER"`);
      otherwise `BENIGN` (`attack_class=benign_class`, `stage_that_fired="NONE"`).
    """
    n_rows = proba.shape[0]
    if n_rows == 0:
        empty_df = pd.DataFrame(
            columns=[
                "verdict",
                "attack_class",
                "confidence",
                "anomaly_score",
                "anomaly_ratio",
                "anomaly_norm",
                "stage_that_fired",
                "severity",
                "rf_class",
                "rf_class_id",
                "rf_confidence",
                "rf_low_confidence_attack",
                "attack_prob",
                "is_attack",
            ]
        )
        return [], empty_df

    cls_indices = proba.argmax(axis=1)
    rf_confs = np.clip(proba.max(axis=1).astype(np.float64), 0.0, 1.0)
    attack_probs = np.clip(1.0 - proba[:, benign_id].astype(np.float64), 0.0, 1.0)
    ae_scores = np.maximum(anomaly_scores.astype(np.float64), 0.0)
    ae_ratios = ae_scores / ae_threshold
    ae_norms = ae_ratios / (ae_ratios + 1.0)

    results: list[HybridResult] = []
    rows_for_df: list[dict[str, object]] = []

    for i in range(n_rows):
        rf_idx = int(cls_indices[i])
        rf_cls_name = str(class_names[rf_idx])
        rf_conf = float(rf_confs[i])
        atk_prob = float(attack_probs[i])
        ae_score = float(ae_scores[i])
        ae_ratio = float(ae_ratios[i])
        ae_norm = float(ae_norms[i])

        rf_non_benign = rf_idx != benign_id
        low_conf_flag = bool(rf_non_benign and (rf_conf < rf_low_conf_flag))

        # Stage 1: Random Forest accepts non-benign predictions at or above sup_conf.
        rf_accepts = rf_non_benign and (sup_conf <= 0.0 or rf_conf >= sup_conf)

        if rf_accepts:
            verdict: Verdict = "KNOWN_ATTACK"
            attack_class = rf_cls_name
            stage_that_fired: StageThatFired = "RF"
            confidence = rf_conf
        elif ae_score > ae_threshold:
            verdict = "SUSPICIOUS_ANOMALY"
            attack_class = "Unknown"
            stage_that_fired = "AUTOENCODER"
            # Monotonic bounded confidence in (0.5, 1.0) for AE exceedances.
            confidence = float(min(1.0, max(0.0, ae_ratio / (1.0 + ae_ratio))))
        else:
            verdict = "BENIGN"
            attack_class = benign_class
            stage_that_fired = "NONE"
            confidence = float(np.clip(proba[i, benign_id], 0.0, 1.0)) if rf_non_benign else rf_conf

        severity = compute_severity(verdict, confidence, ae_ratio)

        item = HybridResult(
            verdict=verdict,
            attack_class=attack_class,
            confidence=confidence,
            anomaly_score=ae_score,
            anomaly_ratio=ae_ratio,
            stage_that_fired=stage_that_fired,
            severity=severity,
            rf_class=rf_cls_name,
            rf_confidence=rf_conf,
            rf_low_confidence_attack=low_conf_flag,
        )
        results.append(item)
        row_dict = item.model_dump()
        row_dict["rf_class_id"] = rf_idx
        row_dict["attack_prob"] = atk_prob
        row_dict["anomaly_norm"] = ae_norm
        row_dict["is_attack"] = int(verdict != "BENIGN")
        rows_for_df.append(row_dict)

    return results, pd.DataFrame(rows_for_df)


@dataclass
class PredictionBatch:
    """Complete output of scoring a DataFrame, retaining raw and preprocessed features."""

    results: list[HybridResult]
    results_df: pd.DataFrame
    summary: BatchSummary
    raw_aligned_df: pd.DataFrame
    preprocessed_df: pd.DataFrame
    metadata_df: pd.DataFrame


class Predictor:
    """Hybrid RF + Autoencoder batch predictor following ids_predict.py."""

    def __init__(
        self,
        bundle: ModelBundle,
        *,
        sup_conf: float = 0.0,
        rf_low_conf_flag: float = 0.5,
        chunk_size: int = 50_000,
        ae_batch_size: int = 4096,
    ) -> None:
        if not 0.0 <= sup_conf <= 1.0:
            raise ValueError(f"sup_conf must be in [0.0, 1.0], got {sup_conf}")
        if not 0.0 <= rf_low_conf_flag <= 1.0:
            raise ValueError(f"rf_low_conf_flag must be in [0.0, 1.0], got {rf_low_conf_flag}")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if ae_batch_size < 1:
            raise ValueError(f"ae_batch_size must be >= 1, got {ae_batch_size}")

        self.bundle = bundle
        self.sup_conf = float(sup_conf)
        self.rf_low_conf_flag = float(rf_low_conf_flag)
        self.chunk_size = int(chunk_size)
        self.ae_batch_size = int(ae_batch_size)

    def predict_batch(self, raw_df: pd.DataFrame) -> PredictionBatch:
        """Align raw CICIDS flow features, preprocess, and score in chunks."""
        metadata_df, features_df = split_metadata(raw_df)
        aligned_df, missing_cols = align_raw(features_df, self.bundle.raw_columns)

        if len(aligned_df) == 0:
            empty_pre = pd.DataFrame(columns=self.bundle.feature_names, dtype=np.float32)
            _, empty_res_df = score_hybrid_arrays(
                proba=np.empty((0, len(self.bundle.class_names)), dtype=np.float64),
                anomaly_scores=np.empty((0,), dtype=np.float64),
                class_names=self.bundle.class_names,
                benign_id=self.bundle.benign_class_id,
                benign_class=self.bundle.benign_class,
                ae_threshold=self.bundle.ae_threshold,
                sup_conf=self.sup_conf,
                rf_low_conf_flag=self.rf_low_conf_flag,
            )
            summary = BatchSummary(
                total_flows=0,
                benign_count=0,
                known_attack_count=0,
                suspicious_anomaly_count=0,
                low_confidence_attack_count=0,
                attack_class_counts={},
                severity_counts={},
                missing_raw_columns=missing_cols,
                model_version=self.bundle.model_version,
            )
            return PredictionBatch(
                results=[],
                results_df=empty_res_df,
                summary=summary,
                raw_aligned_df=aligned_df,
                preprocessed_df=empty_pre,
                metadata_df=metadata_df,
            )

        all_results: list[HybridResult] = []
        result_frames: list[pd.DataFrame] = []
        preprocessed_frames: list[pd.DataFrame] = []

        total_rows = len(aligned_df)
        for start in range(0, total_rows, self.chunk_size):
            chunk_raw = aligned_df.iloc[start : start + self.chunk_size]
            z_df = self.bundle.preprocess.transform(chunk_raw)
            z = z_df.to_numpy(dtype=np.float32, copy=False)

            proba = self.bundle.supervised.predict_proba(z)
            recon = self.bundle.autoencoder.predict(z, batch_size=self.ae_batch_size, verbose=0)
            ae_err = np.mean((z - recon) ** 2, axis=1)

            chunk_results, chunk_res_df = score_hybrid_arrays(
                proba=proba,
                anomaly_scores=ae_err,
                class_names=self.bundle.class_names,
                benign_id=self.bundle.benign_class_id,
                benign_class=self.bundle.benign_class,
                ae_threshold=self.bundle.ae_threshold,
                sup_conf=self.sup_conf,
                rf_low_conf_flag=self.rf_low_conf_flag,
            )
            chunk_res_df.index = chunk_raw.index
            all_results.extend(chunk_results)
            result_frames.append(chunk_res_df)
            preprocessed_frames.append(z_df)

        results_df = pd.concat(result_frames, axis=0)
        preprocessed_df = pd.concat(preprocessed_frames, axis=0)

        verdict_counts = Counter(r.verdict for r in all_results)
        attack_class_counts = dict(Counter(r.attack_class for r in all_results))
        severity_counts = dict(Counter(r.severity for r in all_results))
        low_conf_count = sum(1 for r in all_results if r.rf_low_confidence_attack)

        summary = BatchSummary(
            total_flows=len(all_results),
            benign_count=verdict_counts.get("BENIGN", 0),
            known_attack_count=verdict_counts.get("KNOWN_ATTACK", 0),
            suspicious_anomaly_count=verdict_counts.get("SUSPICIOUS_ANOMALY", 0),
            low_confidence_attack_count=low_conf_count,
            attack_class_counts=attack_class_counts,
            severity_counts=severity_counts,
            missing_raw_columns=missing_cols,
            model_version=self.bundle.model_version,
        )

        return PredictionBatch(
            results=all_results,
            results_df=results_df,
            summary=summary,
            raw_aligned_df=aligned_df,
            preprocessed_df=preprocessed_df,
            metadata_df=metadata_df,
        )
