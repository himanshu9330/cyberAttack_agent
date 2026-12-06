# SentinelAI-X v2

**Hybrid AI-Powered Network Intrusion Detection & SOC Assistant**

[![Python](https://img.shields.io/badge/Python-3.11%2B%20%7C%203.13-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](src/sentinelai/api/app.py)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](pyproject.toml)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00?logo=tensorflow&logoColor=white)](pyproject.toml)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.3%2B-1C3C3C)](src/sentinelai/agents/graph.py)
[![Dataset](https://img.shields.io/badge/Dataset-CSE--CIC--IDS2018-B22222)](IDS_Hybrid_Supervised_Anomaly_TopK_%282%29.ipynb)

SentinelAI-X v2 detects both **known cyberattacks** and **unknown (zero-day) anomalies** in network flow CSVs, explains every alert with **TreeSHAP** or **Autoencoder reconstruction errors**, and assists SOC analysts through a **LangGraph + Hybrid RAG** investigation workflow with human-in-the-loop approval.

---

## Table of Contents

1. [At a Glance](#1-at-a-glance)
2. [Dashboard & PDF Report](#2-dashboard--pdf-report)
3. [How the Hybrid ML Works](#3-how-the-hybrid-ml-works)
4. [Training & Evaluation Plots](#4-training--evaluation-plots)
5. [System & Agent Architecture](#5-system--agent-architecture)
6. [Quick Start & API](#6-quick-start--api)
7. [Project Structure & Limitations](#7-project-structure--limitations)

---

## 1. At a Glance

- **Two-Stage Hybrid Detection:** A **Random Forest** classifies 15 known attack types, while a **Keras Autoencoder** (trained only on benign traffic) catches unfamiliar anomalies.
- **Zero-Day Generalization:** In Leave-One-Attack-Out (LOAO) testing, combining RF + low-confidence fallback + Autoencoder raised unseen-attack detection from **43.8%** (RF alone) to **84.4%** at a 3% false-alarm budget.
- **Explainable & Drift-Aware:** Every alert includes **TreeSHAP** feature attributions (for known attacks) or **Autoencoder MSE shares** (for anomalies), **MITRE ATT&CK** tags, and **PSI** feature drift checks.
- **Safe SOC Agent:** A **LangGraph** workflow (`triage -> intel || investigator -> merge -> response -> report -> approval_gate`) retrieves playbooks via **BM25 + FAISS + CrossEncoder RAG**, clamps all actions to `dry_run=True`, and pauses for human approval.

---

## 2. Dashboard & PDF Report

Upload a CICIDS-format CSV (like [`data/sample_flows.csv`](data/sample_flows.csv)) at `/` to inspect prioritized alerts, SHAP waterfalls, and export multi-page PDF reports.

| Main Dashboard & KPIs | Charts & Prioritized Alerts |
|---|---|
| ![Dashboard Overview](docs/images/dashboard_overview.png) | ![Charts and Alerts](docs/images/dashboard_charts_and_alerts.png) |

| Alert Detail Drawer (MITRE + TreeSHAP) | Automated ReportLab PDF Export |
|---|---|
| ![Alert Drawer SHAP](docs/images/dashboard_drawer_shap.png) | ![PDF Report Overview](docs/images/report_pdf_overview.jpg) |

<details>
<summary>More Screenshots (Alerts Table, SHAP Chart & Feedback, PDF Pages 2–3)</summary>

| Alerts Table | SHAP Chart & Analyst Feedback |
|---|---|
| ![Alerts Table](docs/images/dashboard_alerts_table.png) | ![Drawer Feedback](docs/images/dashboard_drawer_chart_feedback.png) |

| PDF Page 2: Incidents & PSI Drift | PDF Page 3: Attribution Charts |
|---|---|
| ![PDF Incidents and Drift](docs/images/report_pdf_incidents_drift.png) | ![PDF SHAP Charts](docs/images/report_pdf_shap_charts.png) |

</details>

---

## 3. How the Hybrid ML Works

### Dataset & Preprocessing
- **Dataset:** 10 CSE-CIC-IDS2018 CSVs cleaned (`±inf`/NaN dropped, deduplicated, benign capped at `400,000`, attacks capped at `5,000`/class) → **`442,720` flows × `79` columns** across **15 classes**.
- **Split:** Stratified 60/20/20 (`265,632` fit / `88,544` val / `88,544` test, `9.65%` attack share).
- **Zero-Leakage Pipeline:** Drops 8 constant columns (`70` features remain), then fits `signed_log -> StandardScaler -> clip(-10, 10)` **strictly on benign training rows (`240,000` rows)**.

### Why 41 Features (`Broad`) vs. 20 Features (`Top-20`)?

| Model | Notebook v2 Feature Set | Deployed Bundle (`ids_production_model (1)/`) | Why? |
|---|---|---|---|
| **Random Forest** (Supervised) | **`Broad` (41 features)** | `Top-20` (`20` features) | `Broad` removes only near-duplicates (`\|corr\| > 0.95` on benign data), keeping rich timing/flag signals (`val macro_F1 = 0.7914`, `test acc = 0.9845`). |
| **Autoencoder** (Anomaly) | **`Top-20` (20 features)** | `Top-20` (`20` features) | Ranked by Mutual Information. Extra noisy features dilute MSE reconstruction error: `Top-20` gets `0.4363` test macro-recall vs. `0.1982` on `Broad`. |

> **Note:** `Top-20` is *not* a strict subset of `Broad`—both slice columns from the same 70-feature preprocessor. Also, **Autoencoder** beat **Isolation Forest** (`0.4363` vs. `0.1574` test macro-recall), so the runtime loader uses **Random Forest + Autoencoder** only.

### Risk Scoring & Verdict Rules

| Verdict | Trigger Condition | Risk Score | Severity | Explanation Method |
|---|---|---|---|---|
| `KNOWN_ATTACK` | RF predicts non-benign (`conf >= SUP_CONF`) | `60 + round(40 * rf_conf)` (`60–100`) | `High` | `TreeSHAP` (top 5 features) |
| `SUSPICIOUS_ANOMALY` | Routed to AE & `AE_MSE > 0.008929` | `30–59` (scaled by `anomaly_norm`) | `Medium` | Per-feature AE MSE share |
| `BENIGN` | Otherwise | `0–20` | `None` | — |

### Hybrid Performance Summary (Test Set = `88,544` Rows)

| System | Precision | Recall | F1 | FPR | LOAO Unseen Recall (3% FPR) |
|---|---|---|---|---|---|
| Supervised Only (RF) | **0.9480** | 0.8913 | **0.9187** | **0.0052** | 0.438 |
| Anomaly Only (Autoencoder) | 0.6864 | 0.6278 | 0.6558 | 0.0306 | 0.481 |
| **3-Signal Hybrid (RF + Low-Conf + AE)** | 0.7541 | **0.9038** | 0.8222 | 0.0315 | **0.844** |

---

## 4. Training & Evaluation Plots

| Class Distribution (9.4:1 Imbalance) | Anomaly Detector Comparison (Top-20 Wins) |
|---|---|
| ![Dataset Class Distribution](docs/images/dataset_class_distribution.png) | ![Anomaly Detector Comparison](docs/images/anomaly_detector_comparison.png) |

| RF (Broad) 15-Class Confusion Matrix | LOAO Unseen-Attack Detection Curve |
|---|---|
| ![RF Broad Confusion Matrix](docs/images/rf_broad_confusion_matrix.png) | ![LOAO Budget Sweep](docs/images/loao_budget_sweep.png) |

<details>
<summary>More Notebook Plots (Mutual Information Top-40, Confusion Grids, Per-Class Heatmap)</summary>

| Top-40 Mutual Information Features | Per-Class Anomaly Detection Heatmap |
|---|---|
| ![MI Top 40](docs/images/mutual_information_top40.png) | ![Anomaly Per Class Heatmap](docs/images/anomaly_per_class_heatmap.png) |

| Anomaly Confusion Matrices (5×5) | Supervised Confusion Matrices (RF vs. XGBoost) |
|---|---|
| ![Anomaly Confusion Matrices](docs/images/anomaly_confusion_matrices.png) | ![Supervised Confusion Matrices](docs/images/supervised_confusion_matrices.png) |

</details>

---

## 5. System & Agent Architecture

### End-to-End Detection Pipeline
```mermaid
flowchart LR
    UI["SOC Dashboard (HTML/JS/Chart.js)"] -->|"CSV <= 50MB"| API["FastAPI Backend"]
    API --> Align["Align 70 Columns"]
    Align --> Pre["Shared Preprocessor (signed_log + StandardScaler)"]
    Pre --> RF["Random Forest (15 Classes)"]
    Pre --> AE["Keras Autoencoder (Benign Manifold)"]
    RF --> Risk["Risk Score + MITRE + TreeSHAP + PSI Drift"]
    AE --> Risk
    Risk --> DB[("SQLite / SQLAlchemy")]
    API --> PDF["ReportLab PDF"]
    API --> Agent["LangGraph SOC Agent"]
```

### LangGraph SOC Investigation Workflow
```mermaid
flowchart TD
    Start["POST /api/scans/id/investigate"] --> Triage["triage: Group Alerts >= 25 Risk"]
    Triage --> Intel["intel: Hybrid RAG (BM25 + FAISS + CrossEncoder)"]
    Triage --> Invest["investigator: DB History, Similar Flows, IP Rep"]
    Intel --> Merge["merge: Combine Evidence"]
    Invest --> Merge
    Merge --> Resp["response: Propose Actions (dry_run=True)"]
    Resp --> Rep["report: Markdown Summary"]
    Rep --> Gate["approval_gate: SqliteSaver interrupt"]
    Gate -->|"Approve / Reject"| Done["Audit Logged"]
```

---

## 6. Quick Start & API

```powershell
# 1. Create virtual environment & install dependencies
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. Run tests
.venv\Scripts\pytest.exe -v

# 3. Start server + dashboard at http://127.0.0.1:8000/
.venv\Scripts\python.exe -m uvicorn sentinelai.api.app:app --host 127.0.0.1 --port 8000
```

### Key API Endpoints
- `POST /api/scans` — Upload CSV (`<= 50 MB`), run hybrid inference, XAI, and PSI drift
- `GET /api/scans/{scan_id}/alerts` — Filterable, prioritized alerts
- `GET /api/alerts/{alert_id}/explain` — Top-5 SHAP / AE attributions + waterfall PNG
- `POST /api/alerts/{alert_id}/feedback` — Record analyst `TP` / `FP` feedback
- `GET /api/scans/{scan_id}/report.pdf` — Download ReportLab PDF report
- `POST /api/scans/{scan_id}/investigate` — Run LangGraph agent (pauses at `approval_gate`)
- `POST /api/incidents/{incident_id}/approve` | `/reject` — Resume human approval gate

---

## 7. Project Structure & Limitations

```text
├── IDS_Hybrid_Supervised_Anomaly_TopK_(2).ipynb  # Training, ablation, LOAO & export notebook
├── ids_production_model (1)/                     # Read-only RF, Autoencoder, Preprocessor, config.json
├── src/sentinelai/                               # ingest, inference, decision, agents, rag, db, reports, api
├── dashboard/                                    # Dark-theme SOC web UI
├── data/                                         # sample_flows.csv & Markdown KB (data/kb/)
├── docs/images/                                  # Dashboard screenshots & notebook plots
├── scripts/                                      # evaluate.py, score_csv.py, fetch_mitre.py, export_feedback.py
└── tests/                                        # Pytest suite
```

### Known Limitations
1. **`Infilteration` Recall:** Internal lateral traffic mimics benign flows at single-flow level (`0.090` RF recall; `0.184` hybrid).
2. **Label-Aware `Top-20`:** MI ranking uses attack labels, so `Broad` (`0.1982`) is the strictly label-free unseen-attack baseline.
3. **Bundle Parity:** The deployed [`ids_production_model (1)/`](ids_production_model%20%281%29/) uses `shared_k=20`, whereas the v2 notebook exports `Broad` (41) + `Top-20` (20).
4. **Dry-Run Only:** Agent containment actions are clamped to `dry_run=True` and require external SOAR integration for live blocking.
