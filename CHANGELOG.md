# Changelog

All notable changes to SentinelAI-X v2 are documented in this file.

## [0.8.0] - 2026-12-06

### Added
- `src/sentinelai/decision/drift.py`: PSI feature drift calculation against `metrics.json`/`reference_profile.json` or fitted `StandardScaler` deciles + `ref_scores.npz['ae']`, reporting features above `0.2`.
- Integrated `drift_summary` into `ScanSummary`, `ScanRecord`, `POST /api/scans`, and `src/sentinelai/reports/pdf.py` (alongside full `model_version`).
- `scripts/evaluate.py`: full pipeline evaluation writing `reports/pipeline_eval.json` (per-class precision/recall, benign FPR by severity, zero-day recall, and PSI drift).
- `scripts/export_feedback.py`: exports joined analyst `TP`/`FP` feedback and alerts from SQLAlchemy to CSV for retraining.
- `tests/test_monitoring.py`: unit tests for PSI drift, evaluation metrics, PDF drift section, and feedback CSV export.

## [0.7.0] - 2026-12-06

### Added
- `scripts/fetch_mitre.py` and `scripts/build_mitre_pages.py`: fetches official MITRE ATT&CK STIX data (`enterprise-attack.json` into `data/cache/`) and generates `data/kb/mitre/<ID>.md` pages validated against STIX records.
- `data/kb/classes/*.md`: 14 CSE-CIC-IDS2018 class pages (300–500 words each, `reviewed: false`, front-matter sources, 20 real model features, linked MITRE pages, analyst triage/containment/false-positives).
- `data/kb/soc_playbook.md`, `data/kb/false_positive_guide.md`, and `data/kb/model_limitations.md`: NIST SP 800-61 flow-triage playbook, FP guide, and documented RF + Autoencoder hybrid limitations.
- `src/sentinelai/rag/ingest_kb.py` and updated `src/sentinelai/rag/retriever.py`: heading-based chunking, `BM25Okapi` + `sentence-transformers` + `FAISS` (`IndexFlatIP`) + `CrossEncoder` re-ranking with `retrieve(query, class_name=None, k=5)` and evidence-threshold filtering.
- `tests/test_rag.py`: verifies KB completeness, word counts, ATT&CK STIX ID validity, Slowloris top-1 retrieval, and no-evidence handling for unrelated queries.

## [0.6.0] - 2026-12-06

### Added
- `src/sentinelai/rag/kb.py` and `src/sentinelai/rag/retriever.py`: hybrid BM25 + TF-IDF dense vector RRF retrieval followed by cross-encoder re-ranking and relevance thresholding (no invented citations).
- `src/sentinelai/agents/`: `state.py`, `llm.py` (untrusted-data delimiting, control-char stripping, truncation, 1-retry Pydantic JSON validation), `tools.py` (`get_history`, `similar_flows`, `ip_reputation`, `agent_audit_logs`), `nodes.py` (`triage`, `intel`, `investigator`, `merge`, `response`, `report`, `approval_gate`, `execute_action`), and `graph.py` (parallel fan-out/fan-in with SQLite checkpointing and human-approval `interrupt`).
- `src/sentinelai/schemas.py` & `src/sentinelai/db/models.py`: `Incident`, `IntelFinding`, `EvidenceBundle`, `Action`, and `AgentAuditLog` ORM table.
- `src/sentinelai/api/app.py`: `POST /api/scans/{scan_id}/investigate`, `GET /api/incidents/{incident_id}`, `POST /api/incidents/{incident_id}/approve`, and `POST /api/incidents/{incident_id}/reject`.
- `tests/test_agents.py`: fake-LLM tests covering schema validation, retry on bad JSON, prompt-injection immunity in hostnames/flow IDs, `dry_run` / `approved` enforcement, hybrid RAG relevance gating, and full API `/investigate` + `/approve` + `/reject` workflow.

## [0.5.0] - 2026-12-06

### Added
- `dashboard/` (`index.html`, `styles.css`, `app.js`): responsive dark-theme SOC dashboard with zero fake data, `.csv` upload progress & error display, summary KPIs and real `/api/health` evaluation metrics, Chart.js class/severity charts, filterable/sortable/paginated alerts table, detail drawer with risk breakdown, MITRE ATT&CK tag, SHAP/AE waterfall PNG, TP/FP feedback buttons, capped SSE live stream with pause/resume, and Export PDF button.
- Mounted `dashboard/` at `/` in `src/sentinelai/api/app.py` and exposed `ae_threshold`, `target_fpr`, `supervised_test_metrics`, and `anomaly_test_metrics` on `GET /api/health`.

## [0.4.0] - 2026-12-06

### Added
- `src/sentinelai/db/models.py` and `src/sentinelai/db/session.py`: SQLAlchemy 2.0 ORM tables (`scans`, `alerts`, `incidents`, `feedback`, `actions`) with per-scan UUIDs and app-scoped engine/session factories.
- `src/sentinelai/reports/pdf.py`: ReportLab PDF generator (`build_scan_report_pdf`) rendering scan severity/class counts, real `config.json`/`metrics.json` evaluation metrics, top incidents, and embedded TreeSHAP/AE waterfall charts.
- `src/sentinelai/api/app.py` and `src/sentinelai/api/schemas.py`: FastAPI lifespan service with `POST /api/scans` (bounded CSV validation + threadpool execution), `GET /api/scans/{scan_id}`, `GET /api/scans/{scan_id}/alerts` (severity/class filtering + pagination), `GET /api/scans/{scan_id}/stream` (batched SSE ending with `done`), `GET /api/alerts/{alert_id}/explain`, `POST /api/alerts/{alert_id}/feedback`, `GET /api/scans/{scan_id}/report.pdf`, `GET /api/health`, and `GET /api/v1/model-info`.
- `tests/test_api.py`: async `httpx` test suite using a tiny synthetic `ModelBundle` fixture and isolated SQLite database.

## [0.3.0] - 2026-12-06

### Added
- `src/sentinelai/decision/risk.py`: vectorized hybrid risk scoring (`KNOWN_ATTACK` 60–100, `SUSPICIOUS_ANOMALY` 30–59, `BENIGN` 0–20), `anomaly_norm = ratio / (ratio + 1)`, `possible_zero_day` detection, `"High" / "Medium" / "None"` severity mapping, and `build_alerts(...)` producing `Alert` + `ScanSummary` filtered by `REPORT_THRESHOLD=25`.
- `src/sentinelai/decision/mitre.py`: normalized rule-based MITRE ATT&CK mapper for all `config.json` attack classes (marking technique IDs with TODO verification).
- `src/sentinelai/decision/explain.py`: startup `Explainer` wrapping `shap.TreeExplainer(..., feature_perturbation="tree_path_dependent")` for top-K `KNOWN_ATTACK` flows (with timeout fallback), Autoencoder per-feature squared reconstruction error shares for `SUSPICIOUS_ANOMALY` flows, and Agg-backend `plot_waterfall(...)` PNG renderer.
- `scripts/score_csv.py`: CLI scorer printing `ScanSummary` and ranked `Alert` JSON output.
- Tests: `tests/test_mitre.py`, `tests/test_risk.py`, `tests/test_explain.py`.

## [0.2.0] - 2026-12-06

### Added
- Repository scaffold with `src/sentinelai/` package layout (`ingest`, `inference`, `decision`, `agents`, `rag`, `api`, `db`, `reports`), `pyproject.toml`, `Makefile`, `.gitignore`, and `settings.json`.
- `src/sentinelai/config.py`: `pydantic-settings` configuration supporting `settings.json`, `.env`, `MODEL_DIR`, `SUP_CONF`, `RF_LOW_CONF_FLAG`, `PINNED_SHA256`, `DB_URL`, `TOPK_SHAP`, `REPORT_THRESHOLD`, and LLM settings.
- `src/sentinelai/schemas.py`: clean v2 Pydantic contracts (`Flow`, `HybridResult`, `BatchSummary`, `ModelInfo`, `ErrorBody`).
- `src/sentinelai/ingest/aligner.py`: metadata splitting (`split_metadata`) and CICIDS raw-feature alignment (`align_raw`) with missing-column warnings above 30%.
- `src/sentinelai/inference/loader.py`: read-only `ModelBundle.load` from `ids_production_model (1)` verifying SHA-256 digests, dynamic benign-class discovery, library version checks, `PreprocessBundle`, and 5-row smoke testing (loads `ids_supervised.joblib` Random Forest + `ids_autoencoder.keras`, skipping `ids_isolation_forest.joblib`).
- `src/sentinelai/inference/predictor.py`: `Predictor` hybrid RF -> Autoencoder inference with configurable `SUP_CONF`, `RF_LOW_CONF_FLAG`, deterministic severity mapping, and chunked execution.
- Unit and 500-row `ids_predict.py` parity test suites under `tests/`.
