# SentinelAI-X v2

Network intrusion detection and SOC assistant built around a deterministic two-stage hybrid ML cascade, FastAPI + SQLAlchemy service, interactive SOC dashboard, LangGraph multi-agent workflow, and hybrid RAG knowledge base.

## Architecture

1. **Ingestion & Alignment (`src/sentinelai/ingest/`)**
   - `aligner.py`: strips CICIDS column whitespace, splits flow metadata (`Flow ID`, `Source IP`, `Destination IP`, `Timestamp`), reindexes to the 70 expected raw columns, replaces `±inf`/NaN with `0.0`, and warns if >30% of expected columns are missing.
2. **Hybrid ML Inference (`src/sentinelai/inference/`)**
   - `loader.py`: loads read-only artifacts in place from `ids_production_model (1)/`, verifies SHA-256 digests (with optional `PINNED_SHA256` pinning in `settings.json`), validates library versions and feature widths, locates the benign class dynamically, and runs a 5-row startup smoke test.
   - **Stage 1 (Known Attacks):** `RandomForestClassifier` (`ids_supervised.joblib`, 15 classes, 20 selected features).
   - **Stage 2 (Unknown Anomalies):** Keras `Autoencoder` (`ids_autoencoder.keras`) scoring reconstruction MSE against `thresholds.Autoencoder` (`0.008929`) from `config.json`.
   - Configurable `SUP_CONF` (default `0.0`, matching `ids_predict.py`) and `RF_LOW_CONF_FLAG` (default `0.5`).
3. **Decision, Risk, MITRE & Explainability (`src/sentinelai/decision/`)**
   - `risk.py`: deterministic risk scoring (`KNOWN_ATTACK` 60–100 `High`, `SUSPICIOUS_ANOMALY` 30–59 `Medium`, `BENIGN` 0–20 `None`), `possible_zero_day` detection, and alert filtering via `REPORT_THRESHOLD=25`.
   - `mitre.py`: normalized rule-based MITRE ATT&CK mapping (`T1498`, `T1499`, `T1110`, `T1190`, `T1071`, `T1021`).
   - `explain.py`: startup `shap.TreeExplainer` (`tree_path_dependent`) for top-K `KNOWN_ATTACK` flows, per-feature Autoencoder squared reconstruction error shares for `SUSPICIOUS_ANOMALY` flows, and Agg-backend waterfall PNG charts.
   - `drift.py`: Population Stability Index (PSI) feature drift monitoring (`PSI > 0.2`).
4. **FastAPI Service, Persistence & PDF Reports (`src/sentinelai/api/`, `db/`, `reports/`)**
   - SQLAlchemy 2.0 ORM (`scans`, `alerts`, `incidents`, `feedback`, `actions`, `agent_audit_logs`) on SQLite (Postgres-ready).
   - Endpoints: `POST /api/scans`, `GET /api/scans/{id}`, `GET /api/scans/{id}/alerts`, `GET /api/scans/{id}/stream` (SSE), `GET /api/alerts/{id}/explain`, `POST /api/alerts/{id}/feedback`, `GET /api/scans/{id}/report.pdf` (ReportLab), `GET /api/health`, `GET /api/v1/model-info`, `POST /api/scans/{id}/investigate`, `GET /api/incidents/{id}`, `POST /api/incidents/{id}/approve`, `POST /api/incidents/{id}/reject`.
5. **SOC Dashboard (`dashboard/`)**
   - Dark-theme HTML/CSS/ES-module JS + Chart.js UI served at `/`: CSV upload with progress, KPI cards and `/api/health` model metrics, class/severity charts, filterable/paginated alert table, detail drawer (risk breakdown, MITRE tag, SHAP/AE waterfall, TP/FP feedback), capped live SSE stream, and PDF export.
6. **LangGraph Agents & Hybrid RAG (`src/sentinelai/agents/`, `src/sentinelai/rag/`)**
   - Workflow: `triage -> (intel || investigator) -> merge -> response -> report -> approval_gate` using SQLite checkpointing (`SqliteSaver`) and human-approval `interrupt`.
   - Untrusted telemetry framing (`<<<UNTRUSTED_TELEMETRY_DATA>>>`), Pydantic JSON validation with 1 retry, dry-run enforcement (`dry_run=True`, `approved=False`), and `agent_audit_logs`.
   - `ingest_kb.py` + `retriever.py`: heading-chunked KB (`data/kb/classes/`, `data/kb/mitre/`, `soc_playbook.md`, `false_positive_guide.md`, `model_limitations.md`) indexed with `BM25Okapi` + `SentenceTransformer` + `FAISS` and re-ranked via `CrossEncoder`.

## Project Structure

```text
├── dashboard/                  # Dark-theme SOC web UI
├── data/
│   ├── kb/                     # MITRE, class pages (reviewed: false), and SOC playbooks
│   └── sample_flows.csv        # 30-row CICIDS-format sample CSV for quick testing
├── ids_production_model (1)/   # Read-only trained RF, Autoencoder, Preprocessor, config.json
├── reports/                    # Generated evaluation outputs (pipeline_eval.json)
├── scripts/                    # CLI utilities (fetch_mitre, build_mitre_pages, score_csv, evaluate, export_feedback)
├── src/sentinelai/             # Core Python package
├── tests/                      # Pytest unit, parity, API, agent, RAG, and monitoring tests
├── pyproject.toml
├── settings.json
├── Makefile
└── CHANGELOG.md
```

## Setup & Usage

```powershell
# 1. Create Python 3.13 virtual environment & install pinned dependencies
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. (Optional) Fetch MITRE ATT&CK STIX cache for RAG rebuild/tests
.venv\Scripts\python.exe scripts/fetch_mitre.py

# 3. Run full test suite (41 tests)
.venv\Scripts\pytest.exe -v

# 4. Start FastAPI + SOC Dashboard (http://127.0.0.1:8000/)
.venv\Scripts\python.exe -m uvicorn sentinelai.api.app:app --host 127.0.0.1 --port 8000
```

## CLI Tools

```powershell
.venv\Scripts\python.exe scripts/score_csv.py --synthetic 50
.venv\Scripts\python.exe scripts/evaluate.py --synthetic 300
.venv\Scripts\python.exe scripts/export_feedback.py
```
