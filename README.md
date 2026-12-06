# SentinelAI-X v2: Hybrid AI-Powered Intrusion Detection and Intelligent Security Analysis System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B%20%7C%203.13-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/SHAP-TreeExplainer-8A2BE2" alt="SHAP" />
  <img src="https://img.shields.io/badge/LangGraph-0.3%2B-1C3C3C" alt="LangGraph" />
  <img src="https://img.shields.io/badge/RAG-BM25%20%2B%20FAISS%20%2B%20CrossEncoder-0A66C2" alt="Hybrid RAG" />
  <img src="https://img.shields.io/badge/Dataset-CSE--CIC--IDS2018-B22222" alt="CSE-CIC-IDS2018" />
</p>

> **A full-stack Network Intrusion Detection System (NIDS) and Agentic SOC Assistant** combining a deterministic **Random Forest + Keras Autoencoder** hybrid detection cascade, **TreeSHAP / reconstruction-error explainability**, **Population Stability Index (PSI)** drift monitoring, **ReportLab PDF reporting**, a **hybrid BM25 + FAISS + CrossEncoder RAG knowledge base**, and a **human-in-the-loop LangGraph investigation workflow**.

---

## Table of Contents

- [1. Executive Summary & Problem Statement](#1-executive-summary--problem-statement)
- [2. Prototype Dashboard & PDF Report Showcase](#2-prototype-dashboard--pdf-report-showcase)
- [3. Deep Technical Explanation of the Hybrid ML Approach](#3-deep-technical-explanation-of-the-hybrid-ml-approach)
  - [A. Dataset, Cleaning, Splitting & Leakage Prevention](#a-dataset-cleaning-splitting--leakage-prevention)
  - [B. Why 41 Features (`Broad`) for Supervised Learning vs. 20 (`Top-20`) in Deployed Export](#b-why-41-features-broad-for-supervised-learning-vs-20-top-20-in-deployed-export)
  - [C. Why 20 Features (`Top-20`) for Unsupervised Anomaly Detection](#c-why-20-features-top-20-for-unsupervised-anomaly-detection)
  - [D. Supervised Learning Pipeline (Random Forest vs. XGBoost)](#d-supervised-learning-pipeline-random-forest-vs-xgboost)
  - [E. Unsupervised Anomaly Pipeline (Autoencoder vs. Isolation Forest vs. Mahalanobis)](#e-unsupervised-anomaly-pipeline-autoencoder-vs-isolation-forest-vs-mahalanobis)
  - [F. Why a Hybrid 3-Signal Architecture? (Including Leave-One-Attack-Out Zero-Day Proof)](#f-why-a-hybrid-3-signal-architecture-including-leave-one-attack-out-zero-day-proof)
  - [G. Exact Cascade Logic, Threat Scoring, MITRE Mapping, Explainability & PSI Drift](#g-exact-cascade-logic-threat-scoring-mitre-mapping-explainability--psi-drift)
- [4. Model Training & Evaluation Visualizations](#4-model-training--evaluation-visualizations)
- [5. AI Security Agent, Hybrid RAG & Human-in-the-Loop Workflow](#5-ai-security-agent-hybrid-rag--human-in-the-loop-workflow)
- [6. System & ML Architecture Diagrams](#6-system--ml-architecture-diagrams)
- [7. Complete Performance Evaluation & Benchmarks](#7-complete-performance-evaluation--benchmarks)
- [8. Technology Stack](#8-technology-stack)
- [9. Installation, Execution & API Reference](#9-installation-execution--api-reference)
- [10. Project Structure](#10-project-structure)
- [11. Honest Limitations & Future Engineering Roadmap](#11-honest-limitations--future-engineering-roadmap)
- [12. Technical Deep Dive: Questions You Should Be Able to Answer](#12-technical-deep-dive-questions-you-should-be-able-to-answer)

---

## 1. Executive Summary & Problem Statement

### What Problem This Project Solves
Modern Security Operations Centers (SOCs) face two simultaneous failure modes with traditional Intrusion Detection Systems:
1. **Signature-only and pure supervised classifiers fail on novel attacks:** Any attack family absent from labeled training data (or obfuscated variants) defaults either to `"Benign"` or to a low-confidence guess.
2. **Unsupervised-only anomaly detectors drown analysts in false positives and lack context:** High reconstruction error or isolation score tells an analyst *that* a flow is unusual, not *what* attack it resembles, *which* packet/byte features triggered the alert, or *what* containment action to take.

### How SentinelAI-X v2 Solves It
SentinelAI-X v2 separates **deterministic, millisecond-latency ML detection** from **bounded, auditable agentic SOC triage**:
- **Single Leakage-Free Preprocessing Pipeline:** `select -> signed_log -> StandardScaler -> clip_z(-10, 10)` fitted strictly on benign training flows so zero attack statistics leak into scaling.
- **Two-Stage Hybrid Inference Cascade:**
  - **Stage 1 (Known Attack Classification):** A 15-class `RandomForestClassifier` classifies known CSE-CIC-IDS2018 attacks (`KNOWN_ATTACK`) and surfaces a deterministic low-confidence flag (`rf_confidence < RF_LOW_CONF_FLAG`).
  - **Stage 2 (Unknown / Zero-Day Anomaly Detection):** Benign-classified (or optionally low-confidence when `SUP_CONF > 0.0`) flows are evaluated by a **Keras Autoencoder** trained exclusively on benign traffic. Flows whose reconstruction MSE exceeds `AE_THRESHOLD` (`0.008929` calibrated at 1% benign FPR) become `SUSPICIOUS_ANOMALY` (`possible_zero_day = True`).
- **Deterministic Decision & XAI Layer (Zero LLM in Scoring):** Computes a 0–100 `risk_score`, assigns `High` / `Medium` / `None` severity, maps classes to **MITRE ATT&CK** techniques, computes exact **TreeSHAP** attributions for known attacks and **per-feature squared reconstruction error shares** for anomalies, and tracks **Population Stability Index (PSI)** drift.
- **LangGraph SOC Agent + Hybrid RAG:** Groups alerts above `REPORT_THRESHOLD = 25.0` into incidents, runs parallel **RAG Threat Intel** (`BM25Okapi` + `all-MiniLM-L6-v2` + `FAISS` + `ms-marco-MiniLM-L-6-v2` CrossEncoder) and **Forensic Investigation** (`get_history`, `similar_flows`, `ip_reputation`), synthesizes containment proposals clamped strictly to `dry_run=True, approved=False`, and pauses at a **SQLite-checkpointed `interrupt` approval gate**.

### Who Benefits
- **SOC Analysts / Tier-1 & Tier-2 Responders:** Immediate triage prioritization, per-flow SHAP/AE waterfalls, MITRE tags, TP/FP feedback recording, and one-click executive PDF reports.
- **Detection Engineers & ML Security Researchers:** Reproducible notebook experiments comparing Mutual Information (`Top-K`) vs. correlation-pruned (`Broad`) feature sets, 5 anomaly detectors, XGBoost vs. Random Forest, and Leave-One-Attack-Out (LOAO) unseen-attack benchmarks.

---

## 2. Prototype Dashboard & PDF Report Showcase

The FastAPI backend serves a dark-theme SOC web console at `/` built with vanilla HTML/CSS/ES modules and Chart.js (`dashboard/`). All screenshots below are captured directly from a live scan of [`data/sample_flows.csv`](data/sample_flows.csv) (30 flows).

### A. Scan Upload, KPI Summary & Live Model Baseline
![Main SOC Dashboard Overview](docs/images/dashboard_overview.png)

* **1. Flow CSV Scan Upload:** Drag-and-drop or file-picker CSV upload (50 MB `MAX_UPLOAD_BYTES` limit enforced cleanly with HTTP 413 protection) submitting multipart data to `POST /api/scans`.
* **5 Real-Time KPI Cards:** Displays `FLOWS SCANNED` (`30`), `ATTACKS & ANOMALIES FOUND` (`22`), `HIGH SEVERITY ALERTS` (`10`), `POSSIBLE ZERO-DAYS` (`12`), and active artifact `MODEL VERSION` (`bd9778baaa19`, truncated SHA-256).
* **Model Baseline & Thresholds Strip (from `/api/health`):** Surfaces live calibration parameters (`AE Threshold = 0.008929`, `Target FPR = 0.0100`) alongside the verified offline test metrics from `ids_production_model (1)/config.json` (`RandomForestClassifier + Autoencoder | 15 classes | 20/70 features`).

### B. Class/Severity Visualizations & Prioritized Alert Queue
![Class Distribution, Severity Doughnut and Prioritized Alerts](docs/images/dashboard_charts_and_alerts.png)
![Prioritized Alerts Known Attack and Suspicious Anomaly Rows](docs/images/dashboard_alerts_table.png)

* **Class & Severity Charts:** Horizontal bar breakdown of predicted classes (`Unknown`: 12, `Brute Force -XSS`: 10, `Benign`: 8) paired with a Severity Distribution doughnut (`High`: 10, `Medium`: 12, `None`: 8).
* **2. Prioritized Alerts Queue:** Filterable by Severity, Attack Class, and Verdict (`KNOWN_ATTACK`, `SUSPICIOUS_ANOMALY`), sortable by Risk Score. Each row displays Source IP, Verdict, Attack Class, deterministic `RISK` (`78` for RF `Brute Force -XSS`, `57–59` for `SUSPICIOUS_ANOMALY`), `RF CONF`, `AE RATIO` (e.g., `241.46x` over threshold), and `MITRE` tag (`T1190 (Initial Access)`).

### C. Alert Detail Drawer: Risk Breakdown, MITRE Tag, TreeSHAP Waterfall & Analyst Feedback
<p align="center">
  <img src="docs/images/dashboard_drawer_shap.png" alt="Alert Detail Drawer SHAP Breakdown" width="48%" />
  <img src="docs/images/dashboard_drawer_chart_feedback.png" alt="Alert Detail Drawer Waterfall Chart and Feedback" width="48%" />
</p>

* **Risk Breakdown (`dashboard_drawer_shap.png`):** Shows exact inference provenance (`Verdict = KNOWN_ATTACK`, `Severity = High`, `Stage Fired = RF`, `Possible Zero-Day = No`, `RF Top Class = Brute Force -XSS (44.2%)`, `Low-Conf RF Attack = Yes`, `Attack Prob = 62.4%`, `AE MSE / Ratio = 2.04559 (229.10x)`). Note why `Low-Conf RF Attack` is `Yes` while `Verdict` is `KNOWN_ATTACK`: under default `SUP_CONF = 0.0`, argmax non-benign (`44.2% < 50%` `RF_LOW_CONF_FLAG`) keeps the RF label while warning the analyst that multi-class probability confidence was below `0.50`.
* **MITRE ATT&CK Mapping & Feature Explanation:** Maps `Brute Force -XSS` to `T1190 — Exploit Public-Facing Application (Tactic: Initial Access)` and lists top-5 `tree_shap` contributors (`Fwd Header Len: 0.0854`, `TotLen Fwd Pkts: 0.0497`, `Bwd Pkt Len Mean: 0.0478`, `Fwd Pkt Len Max: 0.0403`, `Pkt Len Std: 0.0365`).
* **Waterfall Plot & Analyst Feedback (`dashboard_drawer_chart_feedback.png`):** Renders the PNG chart returned by `GET /api/alerts/{alert_id}/explain` and persists analyst `Mark True Positive (TP)` / `Mark False Positive (FP)` decisions plus triage notes via `POST /api/alerts/{alert_id}/feedback`.

### D. Automated ReportLab PDF Incident Report (`GET /api/scans/{scan_id}/report.pdf`)
<p align="center">
  <img src="docs/images/report_pdf_overview.jpg" alt="PDF Report Page 1 Overview and Metrics" width="32%" />
  <img src="docs/images/report_pdf_incidents_drift.png" alt="PDF Report Page 2 Top Incidents and PSI Drift" width="32%" />
  <img src="docs/images/report_pdf_shap_charts.png" alt="PDF Report Page 3 Feature Attribution Charts" width="32%" />
</p>

* **Page 1 (`report_pdf_overview.jpg`):** Scan metadata (`Scan ID`, `Model Version` SHA-256), Section 1 (`Scan Overview & Severity Counts`), and Section 2 (`Trained Model Evaluation Metrics` read dynamically from `config.json` with zero hardcoded numbers).
* **Page 2 (`report_pdf_incidents_drift.png`):** Section 3 (`Top Incidents` aggregated by attack class with alert counts, max risk, and source IPs) and Section 4 (`Feature Drift Summary (PSI)` flagging features exceeding `PSI > 0.2` against training reference distributions).
* **Page 3 (`report_pdf_shap_charts.png`):** Section 5 (`Top Alert Feature Attribution Charts`) embedding Matplotlib Agg-rendered SHAP/AE PNG bar charts for the highest-risk alerts.

---

## 3. Deep Technical Explanation of the Hybrid ML Approach

> **Implementation Reconciliation Note (Notebook v2 vs. Production Folder on Disk):**  
> This repository contains both the **v2 research & export notebook** [`IDS_Hybrid_Supervised_Anomaly_TopK_(2).ipynb`](IDS_Hybrid_Supervised_Anomaly_TopK_%282%29.ipynb) and the **currently deployed model bundle** [`ids_production_model (1)/`](ids_production_model%20%281%29/).  
> - In the **v2 notebook experiments**, the best validation combination uses **different optimal feature subsets per model family**: **Random Forest on `Broad` (41 label-free features)** + **Autoencoder on `Top-20` (20 MI-ranked features)**, both slicing columns from one shared 70-feature `ids_preprocessor.joblib`.  
> - In the **currently deployed [`ids_production_model (1)/`](ids_production_model%20%281%29/) folder**, the saved artifacts use an earlier **shared `Top-20` (`shared_k: 20`) export** where both the **Random Forest** (`ids_supervised.joblib`) and **Autoencoder** (`ids_autoencoder.keras`) operate on the exact same 20 `selected_features` after 70-column preprocessing.  
> Both configurations are documented precisely below with exact numbers from their respective sources.

### A. Dataset, Cleaning, Splitting & Leakage Prevention

All experiments in [`IDS_Hybrid_Supervised_Anomaly_TopK_(2).ipynb`](IDS_Hybrid_Supervised_Anomaly_TopK_%282%29.ipynb) run on **10 day-partitioned CSV files from CSE-CIC-IDS2018**:
`Botnet-Friday-02-03-2018.csv`, `Bruteforce-Wednesday-14-02-2018.csv`, `DDoS1-Tuesday-20-02-2018.csv`, `DDoS2-Wednesday-21-02-2018.csv`, `DoS1-Thursday-15-02-2018.csv`, `DoS2-Friday-16-02-2018.csv`, `Infil1-Wednesday-28-02-2018.csv`, `Infil2-Thursday-01-03-2018.csv`, `Web1-Thursday-22-02-2018.csv`, and `Web2-Friday-23-02-2018.csv`.

| Pipeline Stage | Exact Implementation in Notebook | Purpose / Prevention |
|---|---|---|
| **Metadata Removal** | Drop `DROP_COLS = {'Flow ID', 'Src IP', 'Dst IP', 'Src Port', 'Source IP', 'Destination IP', 'Timestamp'}` | Prevents models from memorizing IP addresses, ephemeral source ports, or capture timestamps |
| **Header & Type Cleaning** | Strip column whitespace; remove repeated header rows (`Label != 'Label'`); coerce features to `float32` | Handles malformed CICIDS CSV exports safely |
| **Missing & Infinite Values** | Replace `[np.inf, -np.inf]` with `NaN`, then `.dropna()` | Eliminates divide-by-zero rate artifacts (`Flow Bytes/s`, `Flow Pkts/s`) cleanly |
| **Deduplication** | `.drop_duplicates()` per file before capping | Prevents duplicate flows from inflating evaluation metrics across splits |
| **Class Capping & Filtering** | Cap Benign at `100,000`/file and `400,000` total; cap each attack class at `5,000` total; drop classes `< 20` rows (`MIN_CLASS_COUNT = 20`) | Keeps training tractable while preserving rare classes -> **`442,720` rows × `79` columns** (`78` numeric + `Label`, **15 classes**) |
| **Stratified 60/20/20 Split** | Nested `train_test_split(..., stratify=Label, random_state=42)`: Fit `265,632` / Val `88,544` / Test `88,544` | Preserves exact `9.65%` attack ratio (`Benign:Attack = 9.4:1`, max/min ratio `7547.2x`) in all three splits |
| **Zero-Variance Pruning** | Drop **8 constant columns** computed strictly on benign fit rows (`y_fit == 0`) | Avoids divide-by-zero in scaling -> **`70` non-constant features (`keep`)** |
| **Leakage-Free Preprocessing** | `Pipeline([select_cols, signed_log, StandardScaler, clip_z(-10, 10)])` fitted **only on `Xb_fit` (`240,000` benign fit rows)** | Neither attack traffic nor val/test splits influence `StandardScaler` mean/variance |
| **Class Imbalance Weighting** | `sample_weight = (n_max / n_class) ** 0.5` (`SOFT_WEIGHT_POWER = 0.5`) during supervised training | Boosts rare classes (`SQL Injection`, `FTP-BruteForce`, `SlowHTTPTest`) without destabilizing benign precision |

The signed log transform `signed_log(x) = sign(x) * log1p(|x|)` followed by `StandardScaler` and `clip(-10, 10)` (`ids_preproc.py`) tames heavy-tailed network counters (e.g., byte counts and inter-arrival times spanning 8+ orders of magnitude) while keeping outliers bounded for neural Autoencoder stability.

---

### B. Why 41 Features (`Broad`) for Supervised Learning vs. 20 (`Top-20`) in Deployed Export

In Cell 14 of [`IDS_Hybrid_Supervised_Anomaly_TopK_(2).ipynb`](IDS_Hybrid_Supervised_Anomaly_TopK_%282%29.ipynb), the notebook constructs five feature sets from the 70 preprocessed columns (`keep`): `Top-10`, `Top-20`, `Top-30`, `Top-40` (via Mutual Information), and **`Broad` (41 features)**:

1. **How `Broad` (41 features) is constructed — Label-Free Correlation Filtering:**
   - Takes a 100,000-row random sample of benign fit scaled features `Zb` (**zero attack labels consulted**).
   - Computes the 70×70 Pearson correlation matrix `|corr|`.
   - Greedily walks the 70 columns in original order and retains feature `j` iff `|corr(j, i)| <= 0.95` (`BROAD_CORR = 0.95`) for all previously kept features `i`.
   - **Result:** 29 near-duplicate collinear columns (for example, `Subflow Fwd Byts` duplicating `TotLen Fwd Pkts`, or `Fwd Seg Size Avg` duplicating `Fwd Pkt Len Mean`) are pruned, leaving **41 diverse, non-redundant features**.
2. **Why `Broad` (41 features) excelled for Supervised Classification (v2 Notebook):**
   - Unlike `Top-K` MI (which compresses toward port/packet-size features that discriminate *known* binary attacks), `Broad` retains timing/IAT, TCP flag, header, and subflow statistics without overfitting to known attack labels.
   - Across all 10 supervised `(feature_set × model)` runs, **Random Forest on `Broad` (41 features)** achieved the highest validation macro-F1 (**`0.7914`**) and strongest test balance (**`test_macro_F1 = 0.8260`**, **`test_accuracy = 0.9845`**, **`test_F1 = 0.9187`**, **`test_FPR = 0.0052`**).
3. **What the Deployed Bundle (`ids_production_model (1)/config.json`) Actually Uses:**
   - The deployed bundle currently on disk uses `shared_k = 20` (`Top-20` `selected_features`), where Random Forest already achieves **`0.9803` accuracy** and **`0.8052` macro-F1** (`FPR = 0.0104`). Meanwhile, `align_raw` (`src/sentinelai/ingest/aligner.py`) aligns incoming CSVs to all **70 raw columns** before `ids_preprocessor.joblib` scales them and slices the configured subset.

---

### C. Why 20 Features (`Top-20`) for Unsupervised Anomaly Detection

In Cell 12, features are ranked via `mutual_info_classif(..., n_neighbors=3, random_state=42)` on a balanced `50,000`-row `fit` sample (`25,000` benign + `25,000` attack, after `signed_log` transform).

- **Exact 20 Features (`Top-20`, verified in `mutual_information_top40.png` and `ids_production_model (1)/config.json`):**  
  `Dst Port`, `TotLen Fwd Pkts`, `Subflow Fwd Byts`, `Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `TotLen Bwd Pkts`, `Bwd Pkt Len Mean`, `Subflow Bwd Byts`, `Fwd Seg Size Avg`, `Bwd Pkt Len Max`, `Bwd Seg Size Avg`, `Fwd Header Len`, `Fwd Pkt Len Std`, `Bwd Pkt Len Std`, `Pkt Len Max`, `Pkt Len Std`, `Pkt Len Var`, `Init Fwd Win Byts`, `Init Bwd Win Byts`, `Pkt Len Mean`.
- **Important Relationship Check (41 vs. 20):**  
  `Top-20` is a **subset of the 70 non-constant pipeline features (`keep`)**, **NOT** a strict subset of the 41 `Broad` features! Notice that `Top-20` includes highly correlated pairs (`TotLen Fwd Pkts` & `Subflow Fwd Byts`, `Fwd Pkt Len Mean` & `Fwd Seg Size Avg`, `Pkt Len Std` & `Pkt Len Var`), whereas `Broad` deliberately dropped one member of each `|corr| > 0.95` pair. Both feature sets are indexed out of the same shared 70-column `Z` matrix (`pos[f]`).
- **Why 20 Features Beat 10, 30, 40, and 41 (`Broad`) for Anomaly Detection (Empirical Evidence):**
  - At `Top-10`, key distributional features (packet length variance, window sizes) are missing, capping Autoencoder `val_macro_recall` at **`0.1957`**.
  - Beyond `Top-20` (`Top-30`: `0.3487`, `Top-40`: `0.3137`, `Broad` 41: **`0.1920`**), extra noisy or weak features dilute the mean-squared reconstruction error $\frac{1}{d}\sum_{j=1}^d (z_j - \hat{z}_j)^2$ and impair density isolation in higher dimensions.
  - At **`Top-20`**, the Autoencoder compresses 20 scaled features through a 6-unit bottleneck (`max(3, round(20 * 0.3)) = 6`) and peaks at **`val_macro_recall = 0.4289`** (**`test_macro_recall = 0.4363`**, **`test_F1 = 0.6721`** at ~1% FPR) — more than **2×** `Broad` Autoencoder and **2.7×** `Top-20` Isolation Forest (`val_macro_recall = 0.1582`).
  - *Caveat noted in Notebook Cell 0:* Because `Top-K` MI uses attack labels during ranking, `Broad` (`test_macro_recall = 0.1982`) serves as the conservative, strictly label-free baseline for unseen attacks.

| Aspect | Supervised Model (Notebook v2 Best) | Unsupervised Model (Notebook v2 Best) | Currently Deployed Bundle (`ids_production_model (1)/`) |
|---|---|---|---|
| **Feature Set & Count** | `Broad` (**41 features**, label-free `\|corr\| <= 0.95` on benign fit) | `Top-20` (**20 features**, `mutual_info_classif` top-20 on balanced fit) | Shared `Top-20` (**20 features** sliced from 70-col pipeline) |
| **Strict Subset?** | Subset of 70 `keep` features | Subset of 70 `keep` features (*not* strict subset of `Broad`) | Both models share the same 20 `selected_features` |
| **Learning Type** | Multi-class supervised (`15` classes) | Unlabeled / one-class benign manifold learning | Hybrid cascade (RF + Autoencoder) |
| **Model Architecture** | `RandomForestClassifier` (`100` trees, `max_depth=20`, `min_samples_leaf=2`) | Keras `Autoencoder` (`20 -> 64 -> 32 -> 6 -> 32 -> 64 -> 20`, MSE) | `RandomForestClassifier` + Keras `Autoencoder` |
| **Training Data** | All fit rows (`265,632`) with soft class weights `(n_max / n_c)^0.5` | Benign fit rows only (`240,000` rows, `y_fit == 0`) | Benign-only AE + multi-class RF |
| **Primary Objective** | Classify known attack categories (`val macro_F1`) | Maximize per-class recall at 1% benign FPR (`val macro_recall`) | Known attack classification + zero-day anomaly fallback |
| **Direct Output** | 15-class probability vector `P(c \| x)` | Scalar reconstruction MSE & threshold flag `mse > 0.008929` | `KNOWN_ATTACK` / `SUSPICIOUS_ANOMALY` / `BENIGN` + Risk `0–100` |

---

### D. Supervised Learning Pipeline (Random Forest vs. XGBoost)

1. **Input & Alignment:** Raw flow DataFrame aligned to the `70` non-constant features (`keep`), transformed once through `ids_preprocessor.joblib` (`signed_log -> StandardScaler -> clip_z(-10, 10)`).
2. **Label Encoding & Class Weighting:** `LabelEncoder` maps the 15 strings (`Benign` at index `0`) to integers `0..14`. Soft inverse-frequency weights $w_c = (N_{\max} / N_c)^{0.5}$ amplify rare attack classes during fitting.
3. **Models Evaluated (`Cell 20`):**
   - `RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=2, n_jobs=-1, random_state=42)`
   - `XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=8, subsample=0.8, colsample_bytree=0.8, tree_method='hist', early_stopping_rounds=20, eval_metric='mlogloss')` (best iterations: `164` on Top-10, `223` on Top-20, `399` on Top-30/40/Broad).
4. **Selection & Result:** Selected on validation `macro_F1`. **Random Forest (`Broad`, 41 features)** won validation (`0.7914`) and achieved `0.9845` test accuracy, `0.8260` test `macro_F1`, and `0.0052` binary FPR (halving XGBoost's FPR of `0.0134`).

---

### E. Unsupervised Anomaly Pipeline (Autoencoder vs. Isolation Forest vs. Mahalanobis)

In `Cell 16`, five detectors are trained exclusively on benign training flows `Zb` (`240,000` rows) across all 5 feature sets (`25` experiments total), calibrated to **`TARGET_FPR = 0.01`** on benign validation rows:
1. **Isolation Forest:** `IsolationForest(n_estimators=200, max_samples=512, random_state=42)`, scored via `-iso.score_samples(Z)`.
2. **Keras Autoencoder:** Symmetric MLP `Dense(64, relu) -> Dense(32, relu) -> Dense(max(3, round(0.3*k)), relu) -> Dense(32, relu) -> Dense(64, relu) -> Dense(k, linear)`, `Adam(1e-3)`, `MSE` loss, `40` epochs (`batch_size=1024`, `EarlyStopping(patience=5)`), scored by per-row reconstruction MSE.
   - *Intuition:* Trained solely to reconstruct benign flow geometry through a tight 6-dimensional bottleneck, unfamiliar attack combinations fail to lie on the learned benign manifold and incur high reconstruction error.
3. **Mahalanobis Distance:** Regularized covariance via `LedoitWolf()` on up to `150,000` benign fit rows.
4. **Ensemble (mean) & Ensemble (max):** Percentile ranks normalized against benign validation score distributions (`np.searchsorted(ref[det], score) / len(ref[det])`), taking either the mean or max across `{Isolation Forest, Autoencoder, Mahalanobis}`.

**Critical Engineering Finding:** While `ids_isolation_forest.joblib` was saved in the export folder alongside `ids_autoencoder.keras`, the Autoencoder on `Top-20` outperformed Isolation Forest by **+27.9 percentage points in test macro recall (`0.4363` vs. `0.1574`)** and **+48.7 points in F1 (`0.6721` vs. `0.1853`)**. Accordingly, the runtime [`ModelBundle`](src/sentinelai/inference/loader.py) intentionally loads only `RandomForestClassifier` + `Autoencoder` (`REQUIRED_ARTIFACTS`) and excludes `ids_isolation_forest.joblib`.

---

### F. Why a Hybrid 3-Signal Architecture? (Including Leave-One-Attack-Out Zero-Day Proof)

| Approach | Strength | Failure Mode on Its Own | Empirical Test Result (Cell 26 & Cell 28) |
|---|---|---|---|
| **Supervised Only (RF)** | High precision (`0.9480`) & exact attack naming (`0.984` multi-class acc) | Misses unseen attack families (`0.000` recall on unseen `Bot`, `SSH-Bruteforce`, `DDOS attack-HOIC` in LOAO) | Binary Test `F1 = 0.9187`, LOAO Mean Unseen Recall = **`0.438`** |
| **Anomaly Only (Autoencoder)** | Label-free detection of unknown deviations (`0.986` unseen `Bot`, `0.996` unseen `SSH`) | Higher false-alarm burden & misses stealthy/low-volume attacks (`SlowHTTPTest = 0.000`, `FTP-BruteForce = 0.000`) | Same 3% FPR Test `F1 = 0.6558`, LOAO Mean Unseen Recall = **`0.481`** |
| **3-Signal Hybrid (RF + Low-Conf + AE)** | Combines exact signature accuracy, RF uncertainty awareness, and AE manifold surprise under one calibrated FPR budget | Moderate precision trade-off (`0.7541`) at `HYBRID_FPR = 3%` | Test `macro_recall = 0.9385`, LOAO Mean Unseen Recall = **`0.844`** (`+40.6 pts` over RF alone) |

**How Leave-One-Attack-Out (LOAO) Proved Zero-Day Generalization (`Cell 28`):**  
For each of the 14 attack classes `c`, the supervised RF was retrained *from scratch* with class `c` completely removed from training data, then evaluated on unseen flows of class `c` using a 3% false-alarm budget (`HYBRID_FPR = 0.03`). The hybrid jumped from **`0.438`** (supervised alone) and **`0.481`** (Autoencoder alone) to **`0.844`** mean detection across all 14 held-out attacks (for example, `DoS attacks-Hulk`: `0.130` RF / `0.165` AE -> **`1.000` Hybrid**; `DDOS attack-HOIC`: `0.000` RF / `0.819` AE -> **`0.896` Hybrid**; `SQL Injection`: `0.559` RF / `0.147` AE -> **`0.882` Hybrid**).

---

### G. Exact Cascade Logic, Threat Scoring, MITRE Mapping, Explainability & PSI Drift

#### 1. Notebook v2 False-Alarm Budget Calibration (`Cell 26`)
Given benign validation arrays (`fs = argmax(P) != benign_id`, `conf = 1 - max(P)`, `sc = AE_MSE`), `calibrate_hybrid` sequentially allocates one total budget `HYBRID_FPR = 0.03`:
1. Supervised flags consume `used = sum(fs)` false positives on benign validation.
2. On remaining benign rows (`~fs`), `thr_c` is set so `CONF_FPR = 0.01` (`conf > 0.3186` calibrated in v2) flags uncertain benign predictions.
3. On rows passing both rules, `thr_a` spends the residual budget (`thr_a = 0.0058` in v2 at 3% hybrid FPR; `0.008929` at 1% standalone AE FPR in `config.json`).

#### 2. Production Cascade & Deterministic Risk Score ([`src/sentinelai/inference/predictor.py`](src/sentinelai/inference/predictor.py) & [`src/sentinelai/decision/risk.py`](src/sentinelai/decision/risk.py))
At inference time (zero LLM calls on per-flow scoring):
1. `rf_cls = argmax(proba)`, `rf_conf = max(proba)`, `attack_prob = 1.0 - proba[benign_id]`.
2. `rf_low_confidence_attack = (rf_cls != benign_id) & (rf_conf < RF_LOW_CONF_FLAG)` (`0.5` default).
3. If `rf_cls != benign_id` and (`SUP_CONF == 0.0` or `rf_conf >= SUP_CONF`):
   - **Verdict:** `KNOWN_ATTACK` (`stage_that_fired = "RF"`).
   - **Risk Score (60–100):** $\text{risk} = 60 + \text{round}(40 \times \text{rf\_conf})$, **Severity:** `"High"`.
4. Otherwise (RF predicted `Benign`, or fell through because `rf_conf < SUP_CONF`):
   - **Normalized Anomaly Signal:** Given $\text{ratio} = \frac{\text{AE\_MSE}}{\text{AE\_THRESHOLD}}$,
     $$\text{anomaly\_norm} = \frac{\text{ratio}}{\text{ratio} + 1} \in [0, 1)$$
     (Note: equals exactly $0.5$ right at `AE_THRESHOLD`.)
   - If $\text{AE\_MSE} > \text{AE\_THRESHOLD}$:
     - **Verdict:** `SUSPICIOUS_ANOMALY` (`attack_class = "Unknown"`, `stage_that_fired = "AUTOENCODER"`).
     - **Risk Score (30–59):** $\text{risk} = \min\!\big(59,\; 30 + \text{round}(30 \times (2 \cdot \text{anomaly\_norm} - 1))\big)$, **Severity:** `"Medium"`.
   - Else:
     - **Verdict:** `BENIGN` (`stage_that_fired = "NONE"`).
     - **Risk Score (0–20):** $\text{risk} = \min\!\big(20,\; \text{round}(40 \times \text{anomaly\_norm})\big)$, **Severity:** `"None"`.
5. **Possible Zero-Day Flag & Alert Threshold:**
   $$\text{possible\_zero\_day} = (\text{verdict} = \text{SUSPICIOUS\_ANOMALY}) \;\lor\; (\text{attack\_prob} < 0.5 \land \text{AE\_MSE} > \text{AE\_THRESHOLD})$$
   Any flow with `risk_score >= REPORT_THRESHOLD` (`25.0`, capturing all `KNOWN_ATTACK` and `SUSPICIOUS_ANOMALY` flows while filtering `BENIGN`) is persisted as an `AlertRecord`.

#### 3. Rule-Based MITRE ATT&CK, XAI & PSI Drift
* **MITRE Mapping ([`src/sentinelai/decision/mitre.py`](src/sentinelai/decision/mitre.py)):** Deterministic regex normalization maps classes dynamically to `T1498` (DDoS/HOIC/LOIC), `T1499` (DoS Hulk/GoldenEye/Slowloris/SlowHTTPTest), `T1190` (SQL Injection, Brute Force -XSS, Heartbleed), `T1110` (FTP/SSH/Web Brute Force), `T1071` (Bot), and `T1021` (`Infilteration`).
* **Explainability ([`src/sentinelai/decision/explain.py`](src/sentinelai/decision/explain.py)):** Startup `shap.TreeExplainer(..., feature_perturbation="tree_path_dependent")` computes top-`5` signed feature attributions (`method="tree_shap"`) for top-`20` highest-risk `KNOWN_ATTACK` flows (`SHAP_TIMEOUT_SECONDS = 10.0`), while `SUSPICIOUS_ANOMALY` flows receive per-feature Autoencoder squared reconstruction error shares.
* **Feature Drift ([`src/sentinelai/decision/drift.py`](src/sentinelai/decision/drift.py)):** Computes **Population Stability Index (PSI)** on incoming scaled features against standard-normal deciles (and `ae_reconstruction_mse` against `ref_scores.npz['ae']`), flagging features with `PSI > 0.2`.

---

## 4. Model Training & Evaluation Visualizations

Every plot below was extracted directly from executing [`IDS_Hybrid_Supervised_Anomaly_TopK_(2).ipynb`](IDS_Hybrid_Supervised_Anomaly_TopK_%282%29.ipynb) on the CSE-CIC-IDS2018 corpus.

### 1. Dataset Class Distribution & Imbalance Profile
![Benign vs Attack Rows and Per-Class Distribution](docs/images/dataset_class_distribution.png)
* **Purpose:** Quantifies binary and multi-class skew after deduplication and class capping (`400,000` Benign vs. `42,720` Attack flows across 14 attack types, `7547.2x` max/min class ratio).
* **Key Insight:** Rare classes such as `FTP-BruteForce`, `DoS attacks-SlowHTTPTest`, and `SQL Injection` contain tens to hundreds of rows, justifying **stratified splits**, **soft class weighting (`power=0.5`)**, and **macro-level evaluation metrics**.

### 2. Top 40 Features Ranked by Mutual Information
![Top 40 Features by Mutual Information](docs/images/mutual_information_top40.png)
* **Purpose:** Ranks the `70` non-constant features by binary Mutual Information (`mutual_info_classif` on `50,000` balanced fit rows in `18s`).
* **Key Insight:** The top 20 features are dominated by `Dst Port`, forward/backward packet lengths (`TotLen Fwd Pkts`, `Fwd Pkt Len Max/Mean/Std`, `Bwd Pkt Len Mean/Max/Std`, `Pkt Len Max/Mean/Std/Var`), TCP window sizes (`Init Fwd/Bwd Win Byts`), and `Fwd Header Len`, defining the `Top-20` feature set used by both the winning Autoencoder and deployed model bundle.

### 3. Unsupervised Anomaly Detection Confusion Matrices (5 Detectors × 5 Feature Sets)
![Anomaly Detection Confusion Matrices Grid](docs/images/anomaly_confusion_matrices.png)
* **Purpose:** Visualizes Benign-vs-Attack confusion matrices on the `88,544`-row test set calibrated to `1%` benign FPR.
* **Key Insight:** All 25 configurations tightly honor `FPR ≈ 0.010` (~`761–890` false positives out of `80,000` benign test flows), while `Autoencoder | Top-20` captures **`4,775`** attack flows vs. `951` for `Isolation Forest | Top-20` and `490` for `Mahalanobis | Top-20`.

### 4. Anomaly Detector Comparison: Macro Recall vs. F1 Across Feature Sets
![Anomaly Detector Macro Recall and F1 Comparison](docs/images/anomaly_detector_comparison.png)
* **Purpose:** Compares all 5 unsupervised detectors on **per-attack-class `test_macro_recall`** (left) and **binary `test_F1`** (right).
* **Key Insight:** `Autoencoder` on `Top-20` decisively peaks across both metrics (`0.4363` test macro-recall, `0.6721` test F1), whereas adding more features (`Top-30`, `Top-40`, `Broad`) degrades reconstruction contrast.

### 5. Per-Attack-Class Anomaly Detection Heatmap (`Top-20`, 1% FPR)
![Per-Attack-Class Anomaly Heatmap on Top-20](docs/images/anomaly_per_class_heatmap.png)
* **Purpose:** Breaks down which specific attack types unsupervised models catch without any attack training labels.
* **Key Insight:** `Autoencoder (Top-20)` achieves high zero-label recall on `DDOS attack-LOIC-UDP` (`1.00`), `SSH-Bruteforce` (`1.00`), `Bot` (`0.98`), `DDOS attack-HOIC` (`0.81`), and `DoS attacks-Slowloris` (`0.73`), while `Ensemble (max)` lifts `Brute Force -Web` to `0.54` — yet stealthy `Infilteration` (`0.02`), `FTP-BruteForce` (`0.00`), and `SlowHTTPTest` (`0.00`) stay hidden inside benign-like feature regions.

### 6. Supervised Confusion Matrices (Random Forest vs. XGBoost Across 5 Feature Sets)
![Supervised Confusion Matrices RF vs XGBoost](docs/images/supervised_confusion_matrices.png)
* **Purpose:** Compares binary Attack-vs-Benign errors for Random Forest (top row) and XGBoost (bottom row) across `Top-10..40` and `Broad`.
* **Key Insight:** Moving from `Top-10` to `Broad` (`41` features) cuts Random Forest false positives on benign test traffic by **85%** (`2,837` -> `418` FPs; `FPR 0.035 -> 0.005`).

### 7. Normalized Multi-Class Confusion Matrix (`Random Forest on Broad`, 15×15 Test Set)
![Random Forest Broad 15x15 Normalized Confusion Matrix](docs/images/rf_broad_confusion_matrix.png)
* **Purpose:** Evaluates per-class classification accuracy across all 15 classes on the held-out test split (`88,544` flows).
* **Key Insight:** Near-perfect diagonal (`0.99–1.00`) on `Benign`, `Bot`, `HOIC`, `LOIC-UDP`, `LOIC-HTTP`, `GoldenEye`, `Hulk`, `Slowloris`, and `SSH-Bruteforce`, alongside honest visibility into weak spots: `Infilteration` mimics `Benign` (`0.91` misclassified as `Benign`), `FTP-BruteForce` overlaps `SlowHTTPTest` (`0.50` / `0.50`), and `SQL Injection` partially overlaps `Brute Force -Web` (`0.29`).

### 8. Leave-One-Attack-Out (LOAO): Unseen-Attack Detection vs. False-Alarm Budget
![LOAO Budget Sweep Curve](docs/images/loao_budget_sweep.png)
* **Purpose:** Simulates genuine zero-day encounters by withholding each of the 14 attack classes during supervised training and sweeping `HYBRID_FPR` from `1%` to `10%`.
* **Key Insight:** The knee of the curve occurs at **`HYBRID_FPR = 0.03` (3% budget)**, where mean unseen-attack recall surges from **`0.438`** (supervised-only) and **`0.481`** (anomaly-only) to **`0.844`**, plateauing softly toward `0.855` at 10% FPR.

---

## 5. AI Security Agent, Hybrid RAG & Human-in-the-Loop Workflow

Triggered on demand via `POST /api/scans/{scan_id}/investigate` ([`src/sentinelai/agents/graph.py`](src/sentinelai/agents/graph.py) & [`nodes.py`](src/sentinelai/agents/nodes.py)):

1. **Triage (`triage`):** Groups alerts above `REPORT_THRESHOLD = 25.0` by attack class into candidate incidents and generates a structured title + one-line rationale (`TriageLLMOutput`).
2. **Parallel Threat Intel & Forensics (`intel || investigator`):**
   - **`intel` (Hybrid RAG):** Queries [`HybridRetriever`](src/sentinelai/rag/retriever.py) backed by heading-chunked Markdown playbooks (`data/kb/classes/`, `data/kb/mitre/`, `soc_playbook.md`, `false_positive_guide.md`, `model_limitations.md`). Combines **BM25Okapi** sparse matching + **`sentence-transformers/all-MiniLM-L6-v2` + `FAISS IndexFlatIP`** dense retrieval, re-ranked with **`cross-encoder/ms-marco-MiniLM-L-6-v2`** (`DEFAULT_MIN_EVIDENCE_SCORE = 0.25` sigmoid threshold below which ungrounded claims are suppressed).
   - **`investigator` (Bounded Forensic Tools):** Calls `get_history(src_ip)`, `similar_flows(alert_id)`, and `ip_reputation(src_ip)` (offline RFC-1918 / link-local / cache check by default; opt-in live lookup only when `IP_REPUTATION_LIVE_API=True`), capped at `MAX_TOOL_CALLS_PER_INCIDENT = 6` and logged to `agent_audit_logs`.
3. **Merge (`merge`):** Joins intel citations and forensic evidence bundles cleanly.
4. **Response Proposal (`response`):** Proposes SOC actions (`block_ip`, `rate_limit`, `isolate_host`, `open_ticket`, `monitor`) with hard deterministic policy clamping: **every action is forced to `dry_run=True` and `approved=False`**, regardless of LLM output.
5. **Report (`report`):** Compiles an evidence-grounded Markdown incident summary.
6. **Human-in-the-Loop Gate (`approval_gate`):** Invokes LangGraph `interrupt(...)` persisted via `SqliteSaver` (`sentinelai_checkpoints.db`), pausing execution until an analyst approves (`POST /api/incidents/{id}/approve`) or rejects (`POST /api/incidents/{id}/reject`) proposed containment actions.

**Security Guardrails ([`src/sentinelai/agents/llm.py`](src/sentinelai/agents/llm.py)):** All telemetry strings pass through ASCII control-character sanitization and truncation before being wrapped in `<<<UNTRUSTED_TELEMETRY_DATA>>> ... <<<END_UNTRUSTED_TELEMETRY_DATA>>>` blocks. Every LLM step validates against strict Pydantic models (`extra="forbid"`) with 1 automated retry on validation error and seamless fallback to `DeterministicFallbackLLM` when no external `LLM_API_KEY` is configured.

---

## 6. System & ML Architecture Diagrams

### Diagram 1: AI Agent Investigation Workflow (LangGraph + Hybrid RAG + Human Gate)
```mermaid
flowchart TD
    Trigger["POST /api/scans/id/investigate"] --> Triage["triage Node: Group Alerts >= 25.0 Risk"]
    Triage --> Intel["intel Node: Hybrid RAG Lookup"]
    Triage --> Invest["investigator Node: Forensic Tools (Max 6 Calls)"]

    subgraph RAG["Hybrid Knowledge Base (data/kb)"]
        BM25["BM25Okapi Sparse Index"] --> CrossEnc["CrossEncoder Reranker (Threshold >= 0.25)"]
        FAISS["MiniLM-L6-v2 + FAISS Dense Index"] --> CrossEnc
    end
    Intel <--> RAG

    subgraph Tools["Audited Forensic Tools"]
        Hist["get_history (AlertRecord DB)"]
        Sim["similar_flows (Attack/Feature Match)"]
        Rep["ip_reputation (RFC1918 / Optional Live API)"]
    end
    Invest <--> Tools

    Intel --> Merge["merge Node: Join Intel + Evidence Bundle"]
    Invest --> Merge
    Merge --> Response["response Node: Propose Actions (Clamped dry_run=True, approved=False)"]
    Response --> Report["report Node: Structured Incident Markdown"]
    Report --> Gate["approval_gate Node: LangGraph SqliteSaver interrupt"]
    Gate -->|"Analyst Approves /api/incidents/id/approve"| Exec["Audit Logged: Approved (Dry-Run Enforced)"]
    Gate -->|"Analyst Rejects /api/incidents/id/reject"| Reject["Audit Logged: Rejected"]
```

### Diagram 2: End-to-End SentinelAI-X System Architecture
```mermaid
flowchart LR
    User["SOC Analyst / Browser"] -->|"Upload CSV <= 50MB"| UI["Dashboard UI (HTML + JS + Chart.js)"]
    UI -->|"REST + SSE (/api/*)"| API["FastAPI Backend (uvicorn)"]

    subgraph Core["Deterministic Detection & XAI Core"]
        Align["align_raw + split_metadata (70 Columns)"]
        Pipe["Shared Preprocessor (signed_log -> StandardScaler -> clip_z)"]
        RF["Random Forest (15 Classes)"]
        AE["Keras Autoencoder (Benign Manifold)"]
        Risk["Risk Scoring (0-100) + MITRE + TreeSHAP + PSI Drift"]
        Align --> Pipe
        Pipe --> RF
        Pipe --> AE
        RF --> Risk
        AE --> Risk
    end

    API --> Core
    Risk --> DB[("SQLite / SQLAlchemy ORM (scans, alerts, feedback, audit)")]
    API --> PDF["ReportLab PDF Generator (/report.pdf)"]
    API --> Agent["LangGraph Multi-Agent Orchestrator"]
    Agent --> Ckpt[("SqliteSaver Checkpoints")]
    Agent --> DB
```

### Diagram 3: Hybrid ML Training (Notebook v2) & Production Inference Flow
```mermaid
flowchart TD
    Raw["10 CSE-CIC-IDS2018 CSVs (442,720 rows x 79 cols)"] --> Clean["Drop Metadata, Float32, Drop Inf/NaN & Duplicates"]
    Clean --> Split["Stratified 60/20/20 Split (Fit 265,632 / Val 88,544 / Test 88,544)"]
    Split -->|"Benign Fit Only (240,000 rows)"| Prune["Drop 8 Constant Cols -> 70 Features"]
    Prune --> FitPre["Fit Preprocessor Once: signed_log -> StandardScaler -> clip(-10, 10)"]

    FitPre -->|"Label-Free \|corr\| <= 0.95"| Broad["Broad Subset (41 Features, v2 Best Supervised)"]
    FitPre -->|"Label-Aware MI Top-20"| Top20["Top-20 Subset (20 Features, Best AE & Deployed Bundle)"]

    Broad --> TrainRF["RandomForestClassifier (Soft Weights power=0.5)"]
    Top20 --> TrainAE["Keras Autoencoder (20-64-32-6-32-64-20, Benign Only)"]

    subgraph Runtime["Runtime Cascade (Zero-Leakage Per-Flow Scoring)"]
        InFlow["Incoming Flow Aligned to 70 Cols"] --> LoadPre["Transform via ids_preprocessor.joblib"]
        LoadPre --> PredRF["RF Predict Class + Confidence"]
        LoadPre --> PredAE["AE Reconstruction MSE"]
        PredRF -->|"Known Class & Conf >= SUP_CONF"| Known["KNOWN_ATTACK (Risk 60-100, High, TreeSHAP)"]
        PredRF -->|"Benign or Below SUP_CONF"| CheckAE{"AE MSE > 0.008929?"}
        PredAE --> CheckAE
        CheckAE -->|"Yes"| ZeroDay["SUSPICIOUS_ANOMALY (Risk 30-59, Medium, AE Error Share)"]
        CheckAE -->|"No"| Ben["BENIGN (Risk 0-20, None)"]
    end
```

---

## 7. Complete Performance Evaluation & Benchmarks

### A. Unsupervised Anomaly Benchmark at 1% Benign FPR (`Cell 16`, Test Set = `88,544` Rows)
Selected highlights from all 25 evaluated `(feature_set × detector)` combinations:

| Feature Set | Detector | Val Macro Recall | Val F1 | Test Macro Recall | Test Binary Recall | Test F1 | Test FPR | Test ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| **Top-20** | **Autoencoder** | **0.4289** | **0.6718** | **0.4363** | **0.5589** | **0.6721** | 0.0111 | 0.8739 |
| Top-30 | Autoencoder | 0.3487 | 0.5313 | 0.3411 | 0.4037 | 0.5395 | 0.0099 | **0.9212** |
| Top-40 | Autoencoder | 0.3137 | 0.4787 | 0.3095 | 0.3452 | 0.4783 | 0.0105 | 0.8988 |
| Top-30 | Ensemble (max) | 0.2918 | 0.4436 | 0.3018 | 0.3196 | 0.4538 | 0.0095 | 0.9107 |
| Top-20 | Ensemble (max) | 0.2716 | 0.3972 | 0.2755 | 0.2756 | 0.4022 | 0.0101 | 0.8542 |
| Top-10 | Autoencoder | 0.1957 | 0.2679 | 0.2020 | 0.1730 | 0.2719 | 0.0106 | 0.7581 |
| Broad (41) | Autoencoder | 0.1920 | 0.2727 | 0.1982 | 0.1764 | 0.2762 | 0.0108 | 0.9149 |
| Top-20 | Isolation Forest | 0.1582 | 0.1860 | 0.1574 | 0.1113 | 0.1853 | 0.0096 | 0.8084 |
| Top-20 | Mahalanobis | 0.1351 | 0.0958 | 0.1417 | 0.0574 | 0.0998 | 0.0099 | 0.7958 |
| Broad (41) | Isolation Forest | 0.0334 | 0.0537 | 0.0355 | 0.0318 | 0.0563 | 0.0105 | 0.8115 |

### B. Supervised Multi-Class Benchmark (`Cell 20`, Test Set = `88,544` Rows, 15 Classes)

| Feature Set | Model | Val Macro F1 | Test Macro F1 | Test Accuracy | Test Binary Recall | Test Binary F1 | Test FPR |
|---|---|---|---|---|---|---|---|
| Top-10 | Random Forest | 0.6532 | 0.6703 | 0.9418 | 0.8880 | 0.8000 | 0.0355 |
| Top-10 | XGBoost | 0.6457 | 0.6681 | 0.9398 | 0.8917 | 0.7940 | 0.0379 |
| Top-20 | Random Forest | 0.7868 | 0.8052 | 0.9803 | 0.8962 | 0.8990 | 0.0104 |
| Top-20 | XGBoost | 0.7781 | 0.7896 | 0.9762 | 0.9025 | 0.8810 | 0.0156 |
| Top-30 | Random Forest | 0.7722 | 0.8161 | 0.9844 | 0.8881 | 0.9181 | 0.0050 |
| Top-40 | XGBoost | 0.7646 | **0.8267** | 0.9785 | 0.8969 | 0.8912 | 0.0124 |
| **Broad (41)** | **Random Forest** | **0.7914** | 0.8260 | **0.9845** | 0.8913 | **0.9187** | **0.0052** |
| Broad (41) | XGBoost | 0.7723 | 0.7980 | 0.9776 | 0.8979 | 0.8874 | 0.0134 |

### C. Hybrid 3-Signal System Comparison & LOAO Unseen-Attack Sweep (`Cell 26` & `Cell 28`)
Notebook v2 combination: `Random Forest (Broad, 41)` + `Low-Confidence Rule (thr_c = 0.3186)` + `Autoencoder (Top-20, thr_a = 0.0058)` at `HYBRID_FPR = 0.03`:

| System Variant (Test Set) | Precision | Binary Recall | Binary F1 | FPR | Mean Per-Class Macro Recall |
|---|---|---|---|---|---|
| Supervised only (`Random Forest`) | **0.9480** | 0.8913 | **0.9187** | **0.0052** | 0.9212 |
| Anomaly only (`Autoencoder`, same 3% budget) | 0.6864 | 0.6278 | 0.6558 | 0.0306 | 0.4867 |
| Supervised + low-confidence rule | 0.8601 | 0.9016 | 0.8803 | 0.0157 | 0.9366 |
| **HYBRID (all three signals)** | 0.7541 | **0.9038** | 0.8222 | 0.0315 | **0.9385** |

| LOAO False-Alarm Budget (`budget`) | Supervised-Only Unseen Recall | Anomaly-Only Unseen Recall | **Hybrid Unseen Recall** | Observed Hybrid Test FPR |
|---|---|---|---|---|
| `0.01` (1%) | 0.438 | 0.433 | **0.443** | 0.011 |
| `0.02` (2%) | 0.438 | 0.474 | **0.687** | 0.021 |
| **`0.03` (3% — Chosen)** | 0.438 | 0.481 | **0.844** | **0.031** |
| `0.05` (5%) | 0.438 | 0.503 | **0.851** | 0.051 |
| `0.10` (10%) | 0.438 | 0.509 | **0.855** | 0.102 |

### D. Currently Deployed Model Metrics (`ids_production_model (1)/config.json`, `shared_k = 20`)
- **RandomForestClassifier:** `accuracy = 0.9803`, `macro_F1 = 0.8052`, `weighted_F1 = 0.9798`, `ROC_AUC = 0.9741`, `PR_AUC = 0.9378`, `precision = 0.9019`, `recall = 0.8962`, `F1 = 0.8990`, `FPR = 0.0104`.
- **Autoencoder (`AE_THRESHOLD = 0.008929`, `target_fpr = 0.01`):** `ROC_AUC = 0.8659`, `PR_AUC = 0.6273`, `precision = 0.8276`, `recall = 0.4888`, `F1 = 0.6146`, `FPR = 0.0109`.

*(Note: `reports/pipeline_eval.json` holds benchmark results generated on a synthetic 300-row sample (`scripts/evaluate.py --synthetic 300`) to smoke-test runtime latency and end-to-end API behavior; it does not represent real CSE-CIC-IDS2018 performance.)*

---

## 8. Technology Stack

| Layer | Technologies Used | Verified Role in Repo |
|---|---|---|
| **ML & Training** | Python `3.13`, `scikit-learn==1.6.1`, `tensorflow==2.21.0`, `xgboost` (notebook), `numpy==2.4.6`, `pandas==2.2.3`, `joblib==1.6.0` | Training notebook & runtime `ModelBundle` inference |
| **Explainability & Drift** | `shap>=0.46` (`TreeExplainer`), `matplotlib>=3.9` (`Agg` backend), custom `compute_psi` | Signed TreeSHAP attributions, AE error shares, waterfall PNGs, PSI drift |
| **Backend & Persistence** | `fastapi>=0.115`, `uvicorn[standard]>=0.32`, `pydantic>=2.10`, `pydantic-settings>=2.6`, `sqlalchemy>=2.0`, SQLite, `reportlab>=4.2` | REST/SSE server, ORM persistence (`scans`, `alerts`, `incidents`, `feedback`, `actions`, `agent_audit_logs`), PDF reports |
| **Agents & Hybrid RAG** | `langgraph>=0.3`, `langgraph-checkpoint-sqlite>=2.0`, `rank-bm25>=0.2.2`, `sentence-transformers>=3.0`, `faiss-cpu>=1.8`, `pyyaml>=6.0`, `httpx>=0.27` | Stateful SOC investigation graph, human `interrupt`, BM25+FAISS+CrossEncoder RAG |
| **Frontend Dashboard** | HTML5, CSS3, Vanilla ES Modules (`dashboard/app.js`), Chart.js | Interactive SOC triage UI, live KPIs, SSE stream, drawer, feedback |
| **Testing & Tooling** | `pytest>=8.0`, `ruff>=0.6` | 11 test modules covering aligner, loader, predictor, risk, explain, MITRE, RAG, agents, API, monitoring |

---

## 9. Installation, Execution & API Reference

### Quick Start (Windows PowerShell / Linux / macOS)

```powershell
# 1. Create virtual environment and install pinned runtime + dev dependencies
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. Run the unit & integration test suite
.venv\Scripts\pytest.exe -v

# 3. Run linter
.venv\Scripts\python.exe -m ruff check src tests

# 4. Launch FastAPI backend + SOC Dashboard (http://127.0.0.1:8000/)
.venv\Scripts\python.exe -m uvicorn sentinelai.api.app:app --host 127.0.0.1 --port 8000
```

Once running, open **`http://127.0.0.1:8000/`** and upload [`data/sample_flows.csv`](data/sample_flows.csv) (30 flows) to view alerts, SHAP/AE waterfalls, MITRE tags, and export the ReportLab PDF.

### Utility CLI Scripts

```powershell
# Score synthetic or real CICIDS CSV batches offline
.venv\Scripts\python.exe scripts/score_csv.py --synthetic 50

# Run synthetic end-to-end pipeline timing/parity evaluation
.venv\Scripts\python.exe scripts/evaluate.py --synthetic 300

# Export analyst TP/FP feedback rows for threshold tuning / active learning
.venv\Scripts\python.exe scripts/export_feedback.py

# Refresh local MITRE ATT&CK STIX cache & markdown KB pages (requires network)
.venv\Scripts\python.exe scripts/fetch_mitre.py
.venv\Scripts\python.exe scripts/build_mitre_pages.py
```

### Runtime Configuration (`settings.json` / `.env` / Environment Variables)
Precedence: init kwargs > env vars > `.env` > `settings.json` > defaults (`src/sentinelai/config.py`):
- `MODEL_DIR="ids_production_model (1)"` (read-only artifact folder, optional `PINNED_SHA256` verification)
- `SUP_CONF=0.0` (matches `ids_predict.py` exactly; set `> 0.0` to cascade low-confidence RF guesses to the Autoencoder)
- `RF_LOW_CONF_FLAG=0.5`, `REPORT_THRESHOLD=25.0`, `MAX_UPLOAD_BYTES=52428800` (50 MB)
- `TOPK_EXPLAIN_FLOWS=20`, `TOPK_SHAP=5`, `SHAP_TIMEOUT_SECONDS=10.0`
- Optional external LLM: `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL` (falls back deterministically when unset)

### FastAPI Endpoints ([`src/sentinelai/api/app.py`](src/sentinelai/api/app.py))

| Method & Path | Purpose |
|---|---|
| `GET /api/health` | Readiness check + live threshold & `config.json` metrics |
| `GET /api/v1/model-info` | Artifact metadata, SHA-256 digests, versions, class list |
| `POST /api/scans` | Upload CSV (`<= 50 MB`), run chunked inference, risk scoring, XAI & PSI drift |
| `GET /api/scans/{scan_id}` | Scan summary, severity/class distributions, drift alerts |
| `GET /api/scans/{scan_id}/alerts` | Filterable, paginated prioritized alerts |
| `GET /api/scans/{scan_id}/stream` | Server-Sent Events (SSE) replay stream of scan alerts |
| `GET /api/alerts/{alert_id}/explain` | Top-5 TreeSHAP / AE error attributions + base64/PNG waterfall |
| `POST /api/alerts/{alert_id}/feedback` | Record analyst `TP` / `FP` verdict and triage note |
| `GET /api/scans/{scan_id}/report.pdf` | Generate multi-page ReportLab PDF scan report |
| `POST /api/scans/{scan_id}/investigate` | Run LangGraph multi-agent workflow (pauses at `approval_gate`) |
| `GET /api/incidents/{incident_id}` | Inspect incident, RAG citations, evidence, proposed actions |
| `POST /api/incidents/{incident_id}/approve` | Resume `SqliteSaver` graph and mark dry-run actions approved |
| `POST /api/incidents/{incident_id}/reject` | Resume `SqliteSaver` graph and reject proposed actions |

---

## 10. Project Structure

```text
.
├── IDS_Hybrid_Supervised_Anomaly_TopK_(2).ipynb  # Full training, ablation, LOAO & export notebook
├── ids_production_model (1)/                     # Read-only trained RF, Autoencoder, Preprocessor, config.json
├── src/sentinelai/
│   ├── config.py                                 # Pydantic Settings (env/.env/settings.json)
│   ├── schemas.py                                # Pydantic domain contracts (Verdict, Alert, Incident, etc.)
│   ├── ingest/aligner.py                         # CICIDS column stripping, metadata split, 70-col alignment
│   ├── inference/
│   │   ├── loader.py                             # Artifact SHA-256 check, Keras/joblib load, 5-row smoke test
│   │   └── predictor.py                          # Hybrid RF -> AE cascade & batch prediction
│   ├── decision/
│   │   ├── risk.py                               # Deterministic 0-100 risk score, zero-day flag, Alert builder
│   │   ├── mitre.py                              # Rule-based class -> MITRE ATT&CK mapper
│   │   ├── explain.py                            # Startup TreeSHAP + AE reconstruction error shares + PNGs
│   │   └── drift.py                              # Population Stability Index (PSI) against reference bins
│   ├── agents/
│   │   ├── state.py                              # LangGraph AgentState TypedDict
│   │   ├── llm.py                                # Untrusted telemetry framing + Pydantic retry + fallback LLM
│   │   ├── tools.py                              # get_history, similar_flows, ip_reputation, audit logger
│   │   ├── nodes.py                              # triage, intel, investigator, merge, response, report, gate
│   │   └── graph.py                              # Compiled StateGraph + SqliteSaver checkpointer
│   ├── rag/
│   │   ├── ingest_kb.py                          # Heading chunker + BM25 + MiniLM + FAISS index builder
│   │   ├── kb.py                                 # Markdown KB helpers
│   │   └── retriever.py                          # Hybrid retriever + CrossEncoder reranker
│   ├── db/                                       # SQLAlchemy 2.0 ORM models & sessions
│   ├── reports/pdf.py                            # ReportLab multi-page PDF incident report generator
│   └── api/                                      # FastAPI routes, bounded CSV upload, dashboard mount
├── dashboard/                                    # Dark-theme SOC UI (index.html, styles.css, app.js)
├── data/
│   ├── kb/                                       # Attack class docs, MITRE pages, SOC playbooks
│   └── sample_flows.csv                          # 30-row CICIDS test sample
├── docs/images/                                  # Dashboard screenshots & notebook evaluation plots
├── scripts/                                      # CLI utilities (evaluate, score_csv, fetch_mitre, feedback)
├── tests/                                        # Pytest unit, parity, API, agent, RAG & monitoring suite
├── Makefile
├── pyproject.toml
└── settings.json
```

---

## 11. Honest Limitations & Future Engineering Roadmap

1. **Stealthy `Infilteration` Remains Challenging:** Even in the v2 notebook (`Broad + Top-20`), `Infilteration` achieves only `0.090` RF recall (`0.184` hybrid; `0.056` when held out in LOAO) because internal lateral flows heavily resemble normal host traffic at single-flow granularity. **Future:** Add host-temporal windowing and session-graph features (`src_ip -> dst_ip` fan-out).
2. **`Top-20` Feature Ranking Is Label-Aware:** Because Mutual Information ranks features using training attack labels, `Top-20` Autoencoder numbers (`0.4363` macro-recall) are slightly optimistic for truly novel attack morphologies compared to the strictly label-free `Broad` baseline (`0.1982`).
3. **Artifact Parity Upgrade (`shared_k=20` -> `Broad 41 + Top-20`):** The deployed [`ids_production_model (1)/`](ids_production_model%20%281%29/) folder currently uses the `shared_k=20` export (`0.8052` RF macro-F1), whereas Cell 30 of the v2 notebook exports dual feature indices (`supervised_features=41 Broad`, `anomaly_features=20 Top-20`, `0.8260` RF macro-F1). Updating the bundle Loader to read `supervised_features` and `anomaly_features` arrays will unlock the v2 LOAO gains in production.
4. **MITRE Mappings & KB Review Status:** Rule-based MITRE IDs in [`mitre.py`](src/sentinelai/decision/mitre.py) carry `# TODO: verify against attack.mitre.org`, and auto-generated KB pages in `data/kb/` carry `reviewed: false` until vetted by a senior SOC engineer.
5. **Dry-Run Enforcement Only:** By design, `response_node` enforces `dry_run=True` and never executes live firewall/EDR blocks; production SOAR webhooks would plug behind `POST /api/incidents/{incident_id}/approve`.

---

## 12. Technical Deep Dive: Questions You Should Be Able to Answer

Use this self-check list to prepare for ML Systems, Security Engineering, and AI Agent interviews on SentinelAI-X v2:

1. **Why fit `StandardScaler` exclusively on benign training rows (`Xb_fit`) rather than the full training split?**  
   *Answer:* Fitting scalers on attack traffic leaks distributional scale and variance of known attacks into both supervised and unsupervised feature spaces. Fitting strictly on benign fit rows defines normal-traffic z-scores independently of test splits or attack mix (`Cell 10`, `ids_preproc.py`).
2. **Why apply `signed_log(x) = sign(x) * log1p(|x|)` and `clip(-10, 10)` before scaling?**  
   *Answer:* CICIDS flow byte counts and inter-arrival times vary over many orders of magnitude and occasionally contain corrupted spikes. `signed_log` compresses heavy tails safely around zero (preserving sign), and `±10` clipping prevents extreme out-of-distribution flows from exploding Autoencoder MSE or neural activations.
3. **Why does the v2 notebook use `41` features (`Broad`) for Random Forest and `20` features (`Top-20`) for the Autoencoder?**  
   *Answer:* Supervised RF benefits from 41 non-redundant features (`|corr| <= 0.95` on benign data) to split subtle inter-class boundaries (`Slowloris` vs. `GoldenEye` vs. `Web`), raising validation `macro_F1` to `0.7914`. Conversely, Autoencoder MSE averages squared errors over `d` dimensions: beyond `Top-20`, weaker features dilute anomaly signal-to-noise ratio (`Top-20` macro-recall `0.4289` vs. `Broad` `0.1920`).
4. **Is `Top-20` a strict subset of the `41` `Broad` features?**  
   *Answer:* No. Both `Top-20` and `Broad` are column-index subsets of the same `70`-feature non-constant pipeline (`keep`). `Top-20` keeps collinear MI winners (e.g., both `TotLen Fwd Pkts` and `Subflow Fwd Byts`), whereas `Broad` drops one feature of every pair with `|Pearson corr| > 0.95`.
5. **Why did Autoencoder beat Isolation Forest by nearly 3× (`0.4363` vs. `0.1574` test macro-recall)?**  
   *Answer:* Isolation Forest relies on random axis-aligned cuts over 512-row subsamples (`max_samples=512`), struggling when benign and attack flows differ primarily through **correlated combinations** (e.g., packet size vs. port vs. TCP window). A bottleneck MLP Autoencoder (`20 -> 64 -> 32 -> 6 -> 32 -> 64 -> 20`) directly models non-linear multi-feature correlations.
6. **Why measure `macro_recall` across attack classes instead of overall `accuracy` or binary `F1`?**  
   *Answer:* Benign traffic is `90.35%` of the dataset and volumetric attacks (`5,000` capped rows) dominate rare classes (`SQL Injection`: 17 test rows, `FTP-BruteForce`: 10 test rows). Overall accuracy or micro F1 hides complete failure on minority attack classes; `macro_recall` weights every attack family equally.
7. **How does the Leave-One-Attack-Out (LOAO) evaluation differ from standard cross-validation?**  
   *Answer:* Standard CV evaluates held-out *flows* from *seen* attack distributions. LOAO removes an *entire attack class* from supervised fit data and tests whether the low-confidence rule + Autoencoder still detect it (`0.844` mean unseen recall at 3% FPR vs. `0.438` supervised-only).
8. **How does `SUP_CONF` change runtime behavior between `0.0` and `> 0.0`?**  
   *Answer:* At `SUP_CONF = 0.0` (matching standalone `ids_predict.py`), any non-benign `argmax` prediction is immediately `KNOWN_ATTACK` (`stage_that_fired="RF"`), though `rf_low_confidence_attack` still warns analysts if `rf_conf < 0.5`. Setting `SUP_CONF > 0.0` forwards uncertain RF attack guesses (`rf_conf < SUP_CONF`) into the Autoencoder stage.
9. **Walk through the exact risk-scoring equations in [`risk.py`](src/sentinelai/decision/risk.py).**  
   *Answer:* `anomaly_norm = ratio / (ratio + 1)` where `ratio = ae_mse / ae_threshold` (bounded in `[0, 1)`, `0.5` at threshold). `KNOWN_ATTACK` scores `60 + round(40 * rf_conf)` (`60–100`, High); `SUSPICIOUS_ANOMALY` scores `min(59, 30 + round(30 * (2 * anomaly_norm - 1)))` (`30–59`, Medium); `BENIGN` scores `min(20, round(40 * anomaly_norm))` (`0–20`, None). That creates a clean separation band around `REPORT_THRESHOLD = 25.0`.
10. **Why compute TreeSHAP on `KNOWN_ATTACK` and reconstruction error shares on `SUSPICIOUS_ANOMALY` instead of TreeSHAP for everything?**  
    *Answer:* When `verdict == "SUSPICIOUS_ANOMALY"`, the Random Forest predicted `Benign` (or low-confidence attack) while the **Autoencoder** actually fired the alert. Explaining an Autoencoder alert via per-feature $(z_j - \hat{z}_j)^2$ directly highlights which features caused the Autoencoder to fire, whereas TreeSHAP on RF would explain why RF thought it looked benign.
11. **Why is `MAX_UPLOAD_BYTES` (`52,428,800` bytes = 50 MB) enforced via chunked streaming read in FastAPI?**  
    *Answer:* Reading an arbitrary multipart upload directly into memory invites OOM denial-of-service. `_read_bounded_csv_bytes` streams in 1 MB chunks, aborts immediately with HTTP `413` above 50 MB, and pairs with `CHUNK_SIZE = 50,000` rows in `Predictor` to bound RAM during inference.
12. **How does PSI (`drift.py`) work when explicit histogram bins aren't exported?**  
    *Answer:* Since `ids_preprocessor.joblib` applies `StandardScaler` to each feature, `load_reference_profile` defaults to standard normal decile bin edges (10% expected probability per bin) unless `feature_bins` is explicitly provided, and builds empirical deciles from `ref_scores.npz['ae']` for `ae_reconstruction_mse`.
13. **Why combine BM25, FAISS (`all-MiniLM-L6-v2`), and a CrossEncoder (`ms-marco-MiniLM-L-6-v2`) in RAG?**  
    *Answer:* Security terms like `T1190`, `SlowHTTPTest`, and `Init Bwd Win Byts` require exact lexical matching (**BM25**), while conceptual queries (`web brute force mitigation`) benefit from semantic similarity (**FAISS dense embeddings**). Fusing both candidate sets and re-scoring pairs jointly via a **CrossEncoder** (gating at `sigmoid >= 0.25`) eliminates weak or hallucinated playbook citations.
14. **How does LangGraph prevent prompt injection from malicious packet payloads or headers?**  
    *Answer:* Raw telemetry fields are never interpolated into system instructions; `sanitize_untrusted_text` strips ASCII control characters, bounds length, and wraps payloads inside `<<<UNTRUSTED_TELEMETRY_DATA>>>` fences, while strict Pydantic schemas (`extra="forbid"`) reject malformed agent outputs and deterministic rules force `dry_run=True`.
15. **How does human-in-the-loop pause/resume survive server restarts?**  
    *Answer:* `build_investigation_graph` compiles with LangGraph `SqliteSaver` (`sentinelai_checkpoints.db`). When `approval_gate_node` executes `interrupt(...)`, the exact `AgentState` is checkpointed on disk by `thread_id`, allowing `POST /api/incidents/{id}/approve` or `/reject` to resume execution via `Command(resume=...)` even across process restarts.
