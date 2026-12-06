---
title: SentinelAI-X v2 Hybrid Model Architecture and Limitations
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html"
retrieved: "2026-12-06"
reviewed: false
---

# SentinelAI-X v2 Hybrid Model Architecture and Limitations

This document records the exact behavior and operational boundaries of the trained artifacts in `ids_production_model (1)/` (`config.json` and `ids_predict.py`).

## 1. Two-Stage Hybrid Cascade
1. **Preprocessing (`ids_preprocessor.joblib`):** Accepts 70 raw CICIDS-style flow columns, selects **20** numeric features (`Dst Port`, `TotLen Fwd Pkts`, `Subflow Fwd Byts`, `Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `TotLen Bwd Pkts`, `Bwd Pkt Len Mean`, `Subflow Bwd Byts`, `Fwd Seg Size Avg`, `Bwd Pkt Len Max`, `Bwd Seg Size Avg`, `Fwd Header Len`, `Fwd Pkt Len Std`, `Bwd Pkt Len Std`, `Pkt Len Max`, `Pkt Len Std`, `Pkt Len Var`, `Init Fwd Win Byts`, `Init Bwd Win Byts`, `Pkt Len Mean`), applies `signed_log`, `StandardScaler`, and clips to `[-10, 10]` (`float32`).
2. **Stage 1 — Known Attacks (`RandomForestClassifier`, 100 trees, 15 classes):** Evaluates preprocessed rows first. At the default `SUP_CONF = 0.0`, any non-`Benign` prediction emits `KNOWN_ATTACK` (risk score 60–100, `High` severity). When `SUP_CONF > 0.0`, non-benign predictions with `rf_confidence < SUP_CONF` fall through to Stage 2.
3. **Stage 2 — Unknown Anomalies (Keras `Autoencoder` 20→64→32→6→32→64→20):** Scores rows not accepted by Stage 1 using per-row reconstruction MSE against `AE_THRESHOLD = 0.008928853087127209` (calibrated at `target_fpr = 0.01`). Rows above `AE_THRESHOLD` emit `SUSPICIOUS_ANOMALY` (risk score 30–59, `Medium` severity).

## 2. Documented Validation Metrics and Modest Anomaly Recall
- From `config.json`, the supervised Random Forest achieves test `accuracy = 0.9803`, `macro_F1 = 0.8052`, `weighted_F1 = 0.9798`, `ROC_AUC = 0.9741`, and `FPR = 0.0104`.
- From `config.json`, the Autoencoder anomaly detector achieves test `ROC_AUC = 0.8659`, `PR_AUC = 0.6273`, `precision = 0.8276`, `recall = 0.4888`, `F1 = 0.6146`, and `FPR = 0.0109`.
- **Operational implication:** Because Autoencoder validation recall is modest (~48.9%), **a `SUSPICIOUS_ANOMALY` verdict is an investigative lead, not a confirmed attack** (and conversely, low-deviation zero-day attacks may still pass below `AE_THRESHOLD`). Never take automated destructive containment solely on an unverified anomaly flag.

## 3. Tunable Thresholds and Blind Spots
- **Tunable settings (`settings.json` / `config.json`):** `SUP_CONF` (default `0.0`), `RF_LOW_CONF_FLAG` (default `0.5`), `REPORT_THRESHOLD` (default `25.0`), and `thresholds.Autoencoder` (`0.008929`) can be adjusted for site precision/recall tradeoffs without retraining.
- **No payload or host-state visibility:** The model sees only statistical flow metadata across 20 selected features; encrypted L7 payloads, application HTTP bodies, and endpoint process trees are invisible to the ML stage and must be checked during analyst triage.
- **Domain shift:** Trained on CSE-CIC-IDS2018 traffic; enterprise networks with different MTU sizes, VPN encapsulation, or port distributions may experience elevated `SUSPICIOUS_ANOMALY` rates until recalibrated.

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
