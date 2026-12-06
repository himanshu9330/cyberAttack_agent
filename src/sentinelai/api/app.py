"""FastAPI service layer for SentinelAI-X v2."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import uuid
from collections import defaultdict
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from sentinelai.agents.graph import build_investigation_graph, create_sqlite_checkpointer
from sentinelai.agents.llm import (
    DeterministicFallbackLLM,
    LLMClient,
    OpenAICompatibleLLM,
    StructuredLLM,
)
from sentinelai.agents.nodes import AgentDeps, execute_action
from sentinelai.api.schemas import (
    AlertExplainResponse,
    AlertResponse,
    AlertsPageResponse,
    FeedbackCreate,
    FeedbackResponse,
    HealthResponse,
    IncidentDecisionRequest,
    IncidentDetailResponse,
    InvestigateResponse,
    ScanDetailResponse,
    ScanUploadResponse,
)
from sentinelai.config import Settings, load_settings
from sentinelai.db.models import (
    ActionRecord,
    AgentAuditLog,
    AlertRecord,
    FeedbackRecord,
    IncidentRecord,
    ScanRecord,
)
from sentinelai.db.session import create_session_factory
from sentinelai.decision.drift import compute_scan_drift, load_reference_profile
from sentinelai.decision.explain import Explainer, plot_waterfall
from sentinelai.decision.mitre import build_mitre_map
from sentinelai.decision.risk import build_alerts, score_risk_dataframe
from sentinelai.inference.loader import ModelBundle
from sentinelai.inference.predictor import Predictor
from sentinelai.rag.retriever import HybridRetriever
from sentinelai.reports.pdf import build_scan_report_pdf
from sentinelai.schemas import (
    Action,
    Alert,
    DriftSummary,
    ErrorBody,
    EvidenceBundle,
    FlowExplanation,
    Incident,
    IntelFinding,
    MitreTag,
    ModelInfo,
    ScanSummary,
)


def _error_response(status_code: int, *, error: str, detail: str, code: str) -> JSONResponse:
    body = ErrorBody(error=error, detail=detail, code=code)
    return JSONResponse(status_code=status_code, content=body.model_dump())


def _alert_record_to_schema(rec: AlertRecord) -> AlertResponse:
    return AlertResponse(
        id=rec.id,
        scan_id=rec.scan_id,
        row_index=rec.row_index,
        flow_id=rec.flow_id,
        source_ip=rec.source_ip,
        destination_ip=rec.destination_ip,
        timestamp=rec.timestamp,
        verdict=rec.verdict,  # type: ignore[arg-type]
        attack_class=rec.attack_class,
        rf_class=rec.rf_class,
        rf_confidence=rec.rf_confidence,
        rf_low_confidence_attack=rec.rf_low_confidence_attack,
        attack_prob=rec.attack_prob,
        anomaly_score=rec.anomaly_score,
        anomaly_ratio=rec.anomaly_ratio,
        anomaly_norm=rec.anomaly_norm,
        risk_score=rec.risk_score,
        severity=rec.severity,  # type: ignore[arg-type]
        possible_zero_day=rec.possible_zero_day,
        stage_that_fired=rec.stage_that_fired,  # type: ignore[arg-type]
        mitre=MitreTag.model_validate(rec.mitre) if rec.mitre else None,
        explanation=FlowExplanation.model_validate(rec.explanation) if rec.explanation else None,
    )


def _scan_record_to_summary(scan: ScanRecord) -> ScanSummary:
    return ScanSummary(
        total_flows=scan.total_flows,
        reported_alerts=scan.reported_alerts,
        verdict_counts=scan.verdict_counts,
        class_counts=scan.class_counts,
        severity_counts=scan.severity_counts,
        possible_zero_day_count=scan.possible_zero_day_count,
        missing_raw_columns=scan.missing_raw_columns,
        model_version=scan.model_version,
        drift_summary=(
            DriftSummary.model_validate(scan.drift_summary) if scan.drift_summary else None
        ),
    )


def _build_incidents_from_alerts(scan_id: str, alerts: list[Alert]) -> list[IncidentRecord]:
    """Group alerts in a scan by (attack_class, severity) into persisted IncidentRecords."""
    groups: dict[tuple[str, str], list[Alert]] = defaultdict(list)
    for alert in alerts:
        groups[(alert.attack_class, alert.severity)].append(alert)

    incidents: list[IncidentRecord] = []
    for (attack_cls, severity), group in groups.items():
        ips = sorted({a.source_ip for a in group if a.source_ip})[:20]
        max_risk = max(a.risk_score for a in group)
        title = (
            f"Suspicious Zero-Day Anomaly ({len(group)} flows)"
            if attack_cls == "Unknown"
            else f"{attack_cls} ({len(group)} flows)"
        )
        incidents.append(
            IncidentRecord(
                scan_id=scan_id,
                title=title,
                severity=severity,
                attack_class=attack_cls,
                alert_count=len(group),
                max_risk_score=max_risk,
                source_ips=ips,
                summary=f"{len(group)} {severity.lower()}-severity alert(s) classified as {attack_cls}; max risk {max_risk}.",
            )
        )
    incidents.sort(key=lambda inc: (inc.max_risk_score, inc.alert_count), reverse=True)
    return incidents


async def _read_bounded_csv_bytes(file: UploadFile, max_bytes: int) -> bytes:
    """Validate extension/content and stream-read upload up to `max_bytes`."""
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a .csv extension",
        )

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded CSV exceeds maximum allowed size of {max_bytes} bytes",
            )
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    if not raw_bytes.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded CSV file is empty",
        )
    if b"\x00" in raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file contains binary NUL bytes and is not valid CSV text",
        )
    try:
        raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded CSV must be UTF-8 text: {exc}",
        ) from exc
    return raw_bytes


def _run_scan_pipeline_sync(
    *,
    raw_bytes: bytes,
    filename: str,
    bundle: ModelBundle,
    explainer: Explainer,
    mitre_map: dict[str, MitreTag | None],
    settings: Settings,
    session_factory: Any,
) -> tuple[ScanRecord, list[AlertRecord]]:
    """Parse CSV, run RF+AE inference, compute risk/SHAP, and persist scan in SQLAlchemy."""
    try:
        raw_df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if raw_df.empty or len(raw_df.columns) == 0:
        raise ValueError("CSV contains no data rows or columns")

    predictor = Predictor(
        bundle,
        sup_conf=settings.SUP_CONF,
        rf_low_conf_flag=settings.RF_LOW_CONF_FLAG,
        chunk_size=settings.CHUNK_SIZE,
        ae_batch_size=settings.AE_BATCH_SIZE,
    )
    batch = predictor.predict_batch(raw_df)
    scored_df = score_risk_dataframe(batch.results_df, ae_threshold=bundle.ae_threshold)

    explanations = explainer.explain_scan_alerts(
        scored_df,
        batch.preprocessed_df,
        batch.raw_aligned_df,
        topk_explain_flows=settings.TOPK_EXPLAIN_FLOWS,
        topk_features=settings.TOPK_SHAP,
        timeout_seconds=settings.SHAP_TIMEOUT_SECONDS,
    )

    ref_profile = load_reference_profile(bundle.model_dir, bundle.feature_names)
    drift_dict = compute_scan_drift(
        batch.preprocessed_df,
        anomaly_scores=batch.results_df["anomaly_score"].to_numpy()
        if "anomaly_score" in batch.results_df
        else None,
        reference_profile=ref_profile,
        psi_threshold=0.2,
    )

    alerts, summary = build_alerts(
        batch.metadata_df,
        batch.results_df,
        mitre_map,
        ae_threshold=bundle.ae_threshold,
        report_threshold=settings.REPORT_THRESHOLD,
        model_version=bundle.model_version,
        missing_raw_columns=batch.summary.missing_raw_columns,
        explanations_by_row=explanations,
        drift_summary=drift_dict,
    )

    with session_factory() as db:  # type: Session
        scan_rec = ScanRecord(
            filename=Path(filename).name,
            status="COMPLETED",
            total_flows=summary.total_flows,
            reported_alerts=summary.reported_alerts,
            possible_zero_day_count=summary.possible_zero_day_count,
            verdict_counts=summary.verdict_counts,
            class_counts=summary.class_counts,
            severity_counts=summary.severity_counts,
            missing_raw_columns=summary.missing_raw_columns,
            drift_summary=summary.drift_summary.model_dump() if summary.drift_summary else None,
            model_version=summary.model_version,
        )
        db.add(scan_rec)
        db.flush()  # Populate scan_rec.id before inserting child alerts and incidents.

        alert_records = [
            AlertRecord(
                scan_id=scan_rec.id,
                row_index=alert.row_index,
                flow_id=alert.flow_id,
                source_ip=alert.source_ip,
                destination_ip=alert.destination_ip,
                timestamp=alert.timestamp,
                verdict=alert.verdict,
                attack_class=alert.attack_class,
                rf_class=alert.rf_class,
                rf_confidence=alert.rf_confidence,
                rf_low_confidence_attack=alert.rf_low_confidence_attack,
                attack_prob=alert.attack_prob,
                anomaly_score=alert.anomaly_score,
                anomaly_ratio=alert.anomaly_ratio,
                anomaly_norm=alert.anomaly_norm,
                risk_score=alert.risk_score,
                severity=alert.severity,
                possible_zero_day=alert.possible_zero_day,
                stage_that_fired=alert.stage_that_fired,
                mitre=alert.mitre.model_dump() if alert.mitre else None,
                explanation=alert.explanation.model_dump() if alert.explanation else None,
            )
            for alert in alerts
        ]
        db.add_all(alert_records)

        incident_records = _build_incidents_from_alerts(scan_rec.id, alerts)
        db.add_all(incident_records)
        db.commit()
        db.refresh(scan_rec)
        for rec in alert_records:
            db.refresh(rec)

    return scan_rec, alert_records


def _action_record_to_schema(rec: ActionRecord) -> Action:
    return Action(
        action_id=rec.id,
        incident_id=rec.incident_id or "",
        scan_id=rec.scan_id,
        action_type=rec.action_type,  # type: ignore[arg-type]
        target=rec.target,
        reason=rec.reason,
        severity=rec.severity,  # type: ignore[arg-type]
        dry_run=rec.dry_run,
        approved=rec.approved,
        status=rec.status,  # type: ignore[arg-type]
    )


def _incident_record_to_detail(
    inc: IncidentRecord,
    actions: list[ActionRecord],
) -> IncidentDetailResponse:
    return IncidentDetailResponse(
        incident_id=inc.id,
        scan_id=inc.scan_id,
        thread_id=inc.thread_id,
        title=inc.title,
        rationale=inc.rationale,
        priority=inc.priority,
        severity=inc.severity,  # type: ignore[arg-type]
        attack_class=inc.attack_class,
        status=inc.status,
        alert_count=inc.alert_count,
        max_risk_score=inc.max_risk_score,
        source_ips=inc.source_ips,
        alert_ids=inc.alert_ids,
        mitre=MitreTag.model_validate(inc.mitre) if inc.mitre else None,
        intel=IntelFinding.model_validate(inc.intel) if inc.intel else None,
        evidence=EvidenceBundle.model_validate(inc.evidence) if inc.evidence else None,
        report_markdown=inc.report_markdown,
        actions=[_action_record_to_schema(a) for a in actions],
    )


def _checkpoint_db_path(cfg: Settings) -> Path | str:
    if cfg.CHECKPOINT_DB_PATH is not None:
        return cfg.CHECKPOINT_DB_PATH
    if cfg.DB_URL.startswith("sqlite:///"):
        raw = cfg.DB_URL.removeprefix("sqlite:///")
        if raw == ":memory:":
            return ":memory:"
        p = Path(raw)
        return p.with_name(f"{p.stem}_checkpoints.db")
    return Path("sentinelai_checkpoints.db")


def create_app(
    settings: Settings | None = None,
    *,
    bundle: ModelBundle | None = None,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    """Create a self-contained FastAPI application with zero module-level mutable state."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        cfg = settings or load_settings()
        engine, session_factory = create_session_factory(cfg.DB_URL)
        loaded_bundle = bundle or ModelBundle.load(
            cfg.MODEL_DIR,
            pinned_hashes=cfg.PINNED_SHA256 or None,
        )
        explainer = Explainer(loaded_bundle, ae_batch_size=cfg.AE_BATCH_SIZE)
        mitre_map = build_mitre_map(
            loaded_bundle.class_names,
            benign_class_id=loaded_bundle.benign_class_id,
        )

        if llm_client is not None:
            resolved_client = llm_client
        elif cfg.LLM_API_KEY is not None:
            resolved_client = OpenAICompatibleLLM(
                api_key=cfg.LLM_API_KEY.get_secret_value(),
                model=cfg.LLM_MODEL,
                base_url=cfg.LLM_BASE_URL,
                timeout_seconds=cfg.LLM_TIMEOUT_SECONDS,
            )
        else:
            resolved_client = DeterministicFallbackLLM()

        retriever = HybridRetriever()
        cp_conn, checkpointer = create_sqlite_checkpointer(_checkpoint_db_path(cfg))
        agent_deps = AgentDeps(
            llm=StructuredLLM(resolved_client),
            retriever=retriever,
            session_factory=session_factory,
            max_tool_calls_per_incident=cfg.MAX_TOOL_CALLS_PER_INCIDENT,
            ip_reputation_live_api=cfg.IP_REPUTATION_LIVE_API,
            ip_reputation_api_key=(
                cfg.IP_REPUTATION_API_KEY.get_secret_value()
                if cfg.IP_REPUTATION_API_KEY
                else None
            ),
        )
        agent_graph = build_investigation_graph(checkpointer=checkpointer, deps=agent_deps)

        app.state.settings = cfg
        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.bundle = loaded_bundle
        app.state.explainer = explainer
        app.state.mitre_map = mitre_map
        app.state.agent_deps = agent_deps
        app.state.agent_graph = agent_graph
        app.state.checkpoint_conn = cp_conn
        try:
            yield
        finally:
            cp_conn.close()
            engine.dispose()

    app = FastAPI(title="SentinelAI-X v2", version="0.2.0", lifespan=lifespan)

    @app.exception_handler(HTTPException)
    async def http_exc_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        return _error_response(
            exc.status_code,
            error="HTTP Error",
            detail=str(exc.detail),
            code=f"HTTP_{exc.status_code}",
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exc_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            error="Validation Error",
            detail=str(exc.errors()),
            code="VALIDATION_ERROR",
        )

    @app.get("/api/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        loaded_bundle: ModelBundle = request.app.state.bundle
        return HealthResponse(
            model_version=loaded_bundle.model_version,
            num_classes=len(loaded_bundle.class_names),
            num_raw_columns=len(loaded_bundle.raw_columns),
            num_selected_features=len(loaded_bundle.feature_names),
            supervised_model_type=loaded_bundle.supervised_model_type,
            anomaly_detector_type=loaded_bundle.anomaly_detector_type,
            ae_threshold=loaded_bundle.ae_threshold,
            target_fpr=loaded_bundle.target_fpr,
            supervised_test_metrics=loaded_bundle.supervised_test_metrics,
            anomaly_test_metrics=loaded_bundle.anomaly_test_metrics,
        )

    @app.get("/api/v1/model-info", response_model=ModelInfo)
    async def model_info(request: Request) -> ModelInfo:
        loaded_bundle: ModelBundle = request.app.state.bundle
        cfg: Settings = request.app.state.settings
        return loaded_bundle.to_model_info(
            sup_conf=cfg.SUP_CONF,
            rf_low_conf_flag=cfg.RF_LOW_CONF_FLAG,
        )

    @app.post("/api/scans", response_model=ScanUploadResponse, status_code=status.HTTP_201_CREATED)
    async def upload_scan(
        request: Request,
        file: UploadFile = File(...),
    ) -> ScanUploadResponse:
        cfg: Settings = request.app.state.settings
        raw_bytes = await _read_bounded_csv_bytes(file, cfg.MAX_UPLOAD_BYTES)

        try:
            scan_rec, alert_records = await asyncio.to_thread(
                _run_scan_pipeline_sync,
                raw_bytes=raw_bytes,
                filename=file.filename or "upload.csv",
                bundle=request.app.state.bundle,
                explainer=request.app.state.explainer,
                mitre_map=request.app.state.mitre_map,
                settings=cfg,
                session_factory=request.app.state.session_factory,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        top_alerts = [_alert_record_to_schema(rec) for rec in alert_records[: cfg.API_TOP_ALERTS]]
        return ScanUploadResponse(
            scan_id=scan_rec.id,
            filename=scan_rec.filename,
            summary=_scan_record_to_summary(scan_rec),
            top_alerts=top_alerts,
        )

    @app.get("/api/scans/{scan_id}", response_model=ScanDetailResponse)
    async def get_scan(request: Request, scan_id: str) -> ScanDetailResponse:
        with request.app.state.session_factory() as db:
            scan_rec = db.get(ScanRecord, scan_id)
            if scan_rec is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Scan '{scan_id}' not found",
                )
            return ScanDetailResponse(
                scan_id=scan_rec.id,
                filename=scan_rec.filename,
                status=scan_rec.status,
                created_at=scan_rec.created_at,
                summary=_scan_record_to_summary(scan_rec),
            )

    @app.get("/api/scans/{scan_id}/alerts", response_model=AlertsPageResponse)
    async def list_scan_alerts(
        request: Request,
        scan_id: str,
        severity: str | None = Query(default=None),
        attack_class: str | None = Query(default=None, alias="class"),
        verdict: str | None = Query(default=None),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> AlertsPageResponse:
        with request.app.state.session_factory() as db:
            if db.get(ScanRecord, scan_id) is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Scan '{scan_id}' not found",
                )

            filters = [AlertRecord.scan_id == scan_id]
            if severity:
                filters.append(func.lower(AlertRecord.severity) == severity.strip().lower())
            if attack_class:
                filters.append(func.lower(AlertRecord.attack_class) == attack_class.strip().lower())
            if verdict:
                filters.append(func.lower(AlertRecord.verdict) == verdict.strip().lower())

            total = int(
                db.scalar(select(func.count()).select_from(AlertRecord).where(*filters)) or 0
            )
            stmt = (
                select(AlertRecord)
                .where(*filters)
                .order_by(AlertRecord.risk_score.desc(), AlertRecord.row_index.asc())
                .offset(offset)
                .limit(limit)
            )
            rows = db.scalars(stmt).all()

        return AlertsPageResponse(
            scan_id=scan_id,
            total=total,
            offset=offset,
            limit=limit,
            items=[_alert_record_to_schema(r) for r in rows],
        )

    @app.get("/api/scans/{scan_id}/stream")
    async def stream_scan_alerts(
        request: Request,
        scan_id: str,
        batch_size: int | None = Query(default=None, ge=1, le=500),
        delay_seconds: float | None = Query(default=None, ge=0.0, le=5.0),
    ) -> StreamingResponse:
        cfg: Settings = request.app.state.settings
        eff_batch = batch_size if batch_size is not None else cfg.SSE_BATCH_SIZE
        eff_delay = delay_seconds if delay_seconds is not None else cfg.SSE_DELAY_SECONDS

        with request.app.state.session_factory() as db:
            if db.get(ScanRecord, scan_id) is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Scan '{scan_id}' not found",
                )
            rows = db.scalars(
                select(AlertRecord)
                .where(AlertRecord.scan_id == scan_id)
                .order_by(AlertRecord.row_index.asc())
            ).all()
            payload_items = [_alert_record_to_schema(r).model_dump() for r in rows]

        async def event_generator() -> AsyncGenerator[str, None]:
            sent = 0
            for start in range(0, len(payload_items), eff_batch):
                chunk = payload_items[start : start + eff_batch]
                sent += len(chunk)
                data = json.dumps({"scan_id": scan_id, "batch": chunk, "sent": sent})
                yield f"event: batch\ndata: {data}\n\n"
                if eff_delay > 0 and sent < len(payload_items):
                    await asyncio.sleep(eff_delay)

            done_data = json.dumps({"scan_id": scan_id, "total_sent": sent})
            yield f"event: done\ndata: {done_data}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.get("/api/alerts/{alert_id}/explain")
    async def explain_alert(
        request: Request,
        alert_id: str,
        format: str = Query(default="json", pattern="^(json|png)$"),
    ) -> Any:
        with request.app.state.session_factory() as db:
            alert_rec = db.get(AlertRecord, alert_id)
            if alert_rec is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Alert '{alert_id}' not found",
                )

        if alert_rec.explanation:
            expl = FlowExplanation.model_validate(alert_rec.explanation)
        else:
            method = (
                "ae_reconstruction" if alert_rec.verdict == "SUSPICIOUS_ANOMALY" else "tree_shap"
            )
            expl = FlowExplanation(
                method=method,  # type: ignore[arg-type]
                items=[],
                skipped_reason="Alert outside top-K explanation budget",
            )

        title = f"Alert {alert_rec.id[:8]} | {alert_rec.attack_class} | Risk {alert_rec.risk_score}"
        png_bytes = plot_waterfall(expl, title=title)
        if format == "png":
            return Response(content=png_bytes, media_type="image/png")

        return AlertExplainResponse(
            alert_id=alert_rec.id,
            scan_id=alert_rec.scan_id,
            verdict=alert_rec.verdict,  # type: ignore[arg-type]
            attack_class=alert_rec.attack_class,
            risk_score=alert_rec.risk_score,
            severity=alert_rec.severity,  # type: ignore[arg-type]
            explanation=expl,
            waterfall_png_base64=base64.b64encode(png_bytes).decode("ascii"),
        )

    @app.post(
        "/api/alerts/{alert_id}/feedback",
        response_model=FeedbackResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def submit_feedback(
        request: Request,
        alert_id: str,
        payload: FeedbackCreate,
    ) -> FeedbackResponse:
        with request.app.state.session_factory() as db:
            alert_rec = db.get(AlertRecord, alert_id)
            if alert_rec is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Alert '{alert_id}' not found",
                )
            fb = FeedbackRecord(
                alert_id=alert_id,
                label=payload.label,
                analyst_note=payload.analyst_note,
            )
            db.add(fb)
            db.commit()
            db.refresh(fb)
            return FeedbackResponse(
                id=fb.id,
                alert_id=fb.alert_id,
                label=fb.label,  # type: ignore[arg-type]
                analyst_note=fb.analyst_note,
                created_at=fb.created_at,
            )

    @app.get("/api/scans/{scan_id}/report.pdf")
    async def download_scan_pdf(request: Request, scan_id: str) -> Response:
        with request.app.state.session_factory() as db:
            scan_rec = db.get(ScanRecord, scan_id)
            if scan_rec is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Scan '{scan_id}' not found",
                )
            incidents = db.scalars(
                select(IncidentRecord)
                .where(IncidentRecord.scan_id == scan_id)
                .order_by(IncidentRecord.max_risk_score.desc(), IncidentRecord.alert_count.desc())
            ).all()
            top_alerts = db.scalars(
                select(AlertRecord)
                .where(AlertRecord.scan_id == scan_id)
                .order_by(AlertRecord.risk_score.desc(), AlertRecord.row_index.asc())
                .limit(10)
            ).all()

        pdf_bytes = await asyncio.to_thread(
            build_scan_report_pdf,
            scan=scan_rec,
            incidents=incidents,
            top_alerts=top_alerts,
            bundle=request.app.state.bundle,
        )
        headers = {"Content-Disposition": f'attachment; filename="scan-{scan_id}.pdf"'}
        return Response(content=pdf_bytes, media_type="application/pdf", headers=headers)

    @app.post(
        "/api/scans/{scan_id}/investigate",
        response_model=InvestigateResponse,
        status_code=status.HTTP_200_OK,
    )
    async def investigate_scan(request: Request, scan_id: str) -> InvestigateResponse:
        with request.app.state.session_factory() as db:
            scan_rec = db.get(ScanRecord, scan_id)
            if scan_rec is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Scan '{scan_id}' not found",
                )
            alert_rows = db.scalars(
                select(AlertRecord)
                .where(AlertRecord.scan_id == scan_id)
                .order_by(AlertRecord.risk_score.desc(), AlertRecord.row_index.asc())
            ).all()
            alert_dicts = [_alert_record_to_schema(r).model_dump() for r in alert_rows]

        thread_id = f"scan-{scan_id}-{uuid.uuid4().hex[:8]}"
        initial_state = {
            "scan_id": scan_id,
            "thread_id": thread_id,
            "alerts": alert_dicts,
            "incidents": [],
            "intel": {},
            "evidence": {},
            "actions": [],
            "report": "",
            "approvals": {},
            "errors": [],
        }

        def _invoke_and_persist() -> tuple[list[Incident], list[Action], str, int, list[str], str]:
            graph_out = request.app.state.agent_graph.invoke(
                initial_state,
                config={"configurable": {"thread_id": thread_id}},
            )
            incidents = [Incident.model_validate(i) for i in graph_out.get("incidents", [])]
            actions = [Action.model_validate(a) for a in graph_out.get("actions", [])]
            intel_map = graph_out.get("intel", {})
            evidence_map = graph_out.get("evidence", {})
            report_md = str(graph_out.get("report", ""))
            errors = [str(e) for e in graph_out.get("errors", [])]
            interrupted = "__interrupt__" in graph_out
            inv_status = "AWAITING_APPROVAL" if interrupted else "COMPLETED"

            with request.app.state.session_factory() as db:
                # Replace preliminary OPEN incident placeholders for this scan with investigated ones.
                db.execute(
                    delete(IncidentRecord).where(
                        IncidentRecord.scan_id == scan_id,
                        IncidentRecord.status == "OPEN",
                    )
                )
                for inc in incidents:
                    db.add(
                        IncidentRecord(
                            id=inc.incident_id,
                            scan_id=scan_id,
                            title=inc.title,
                            rationale=inc.rationale,
                            priority=inc.priority,
                            severity=inc.severity,
                            attack_class=inc.attack_class,
                            alert_count=len(inc.alert_ids),
                            max_risk_score=inc.max_risk_score,
                            source_ips=inc.source_ips,
                            alert_ids=inc.alert_ids,
                            mitre=inc.mitre.model_dump() if inc.mitre else None,
                            intel=intel_map.get(inc.incident_id),
                            evidence=evidence_map.get(inc.incident_id),
                            report_markdown=report_md,
                            thread_id=thread_id,
                            summary=inc.rationale,
                            status=inv_status,
                        )
                    )
                for act in actions:
                    db.add(
                        ActionRecord(
                            id=act.action_id,
                            scan_id=scan_id,
                            incident_id=act.incident_id,
                            action_type=act.action_type,
                            target=act.target,
                            reason=act.reason,
                            severity=act.severity,
                            dry_run=act.dry_run,
                            approved=act.approved,
                            status=act.status,
                        )
                    )
                db.commit()
                audit_count = int(
                    db.scalar(
                        select(func.count())
                        .select_from(AgentAuditLog)
                        .where(AgentAuditLog.thread_id == thread_id)
                    )
                    or 0
                )
            return incidents, actions, report_md, audit_count, errors, inv_status

        incidents, actions, report_md, audit_count, errors, inv_status = await asyncio.to_thread(
            _invoke_and_persist
        )
        return InvestigateResponse(
            scan_id=scan_id,
            thread_id=thread_id,
            status=inv_status,
            incidents=incidents,
            actions=actions,
            report=report_md,
            audit_log_count=audit_count,
            errors=errors,
        )

    @app.get("/api/incidents/{incident_id}", response_model=IncidentDetailResponse)
    async def get_incident(request: Request, incident_id: str) -> IncidentDetailResponse:
        with request.app.state.session_factory() as db:
            inc = db.get(IncidentRecord, incident_id)
            if inc is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Incident '{incident_id}' not found",
                )
            acts = db.scalars(
                select(ActionRecord).where(ActionRecord.incident_id == incident_id)
            ).all()
            return _incident_record_to_detail(inc, list(acts))

    async def _handle_incident_decision(
        request: Request,
        incident_id: str,
        *,
        approve: bool,
        payload: IncidentDecisionRequest,
    ) -> IncidentDetailResponse:
        def _apply_decision() -> IncidentDetailResponse:
            with request.app.state.session_factory() as db:
                inc = db.get(IncidentRecord, incident_id)
                if inc is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Incident '{incident_id}' not found",
                    )
                thread_id = inc.thread_id
                acts = db.scalars(
                    select(ActionRecord).where(ActionRecord.incident_id == incident_id)
                ).all()

                if thread_id:
                    cfg_thread = {"configurable": {"thread_id": thread_id}}
                    snap = request.app.state.agent_graph.get_state(cfg_thread)
                    if snap and snap.next:
                        request.app.state.agent_graph.invoke(
                            Command(
                                resume={
                                    "incident_id": incident_id,
                                    "decision": "approved" if approve else "rejected",
                                    "reviewer_note": payload.reviewer_note,
                                }
                            ),
                            config=cfg_thread,
                        )

                inc.status = "APPROVED" if approve else "REJECTED"
                for act_rec in acts:
                    if approve:
                        act_rec.approved = True
                        act_rec.dry_run = payload.dry_run
                        executed = execute_action(
                            _action_record_to_schema(act_rec),
                            session_factory=request.app.state.session_factory,
                            thread_id=thread_id or "human-approval",
                        )
                        act_rec.status = executed.status
                    else:
                        act_rec.approved = False
                        act_rec.status = "rejected"

                db.commit()
                db.refresh(inc)
                for act_rec in acts:
                    db.refresh(act_rec)
                return _incident_record_to_detail(inc, list(acts))

        return await asyncio.to_thread(_apply_decision)

    @app.post("/api/incidents/{incident_id}/approve", response_model=IncidentDetailResponse)
    async def approve_incident(
        request: Request,
        incident_id: str,
        payload: IncidentDecisionRequest | None = None,
    ) -> IncidentDetailResponse:
        return await _handle_incident_decision(
            request,
            incident_id,
            approve=True,
            payload=payload or IncidentDecisionRequest(),
        )

    @app.post("/api/incidents/{incident_id}/reject", response_model=IncidentDetailResponse)
    async def reject_incident(
        request: Request,
        incident_id: str,
        payload: IncidentDecisionRequest | None = None,
    ) -> IncidentDetailResponse:
        return await _handle_incident_decision(
            request,
            incident_id,
            approve=False,
            payload=payload or IncidentDecisionRequest(),
        )

    dashboard_dir = Path(__file__).resolve().parents[3] / "dashboard"
    if dashboard_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dashboard_dir), html=True), name="dashboard")

    return app


app = create_app()
