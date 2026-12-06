"""LangGraph SOC agent nodes: triage, intel (RAG), investigator, merge, response, report, approval."""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field

from sentinelai.agents.llm import (
    AgentValidationError,
    StructuredLLM,
    sanitize_untrusted_text,
)
from sentinelai.agents.state import AgentState
from sentinelai.agents.tools import (
    get_history,
    ip_reputation,
    record_audit_log,
    similar_flows,
)
from sentinelai.rag.retriever import HybridRetriever
from sentinelai.schemas import (
    Action,
    ActionType,
    AlertSeverity,
    EvidenceBundle,
    Incident,
    IntelCitation,
    IntelFinding,
    MitreTag,
)

logger = logging.getLogger(__name__)


class TriageLLMOutput(BaseModel):
    """Schema returned by LLM during triage (naming and one-line rationale only)."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=255)
    rationale: str = Field(min_length=1, max_length=600)


class IntelLLMOutput(BaseModel):
    """Schema returned by LLM during RAG intel synthesis."""

    model_config = ConfigDict(extra="forbid")

    found_relevant: bool
    technique_id: str | None = None
    technique_description: str = Field(min_length=1)
    indicators: list[str] = Field(default_factory=list)
    mitigations: list[str] = Field(default_factory=list)


class ProposedActionItem(BaseModel):
    """Single action recommendation returned by LLM before strict policy clamping."""

    model_config = ConfigDict(extra="forbid")

    action_type: ActionType
    target: str = Field(min_length=1, max_length=255)
    reason: str = Field(min_length=1, max_length=500)


class ResponseLLMOutput(BaseModel):
    """Schema returned by LLM for response action proposals."""

    model_config = ConfigDict(extra="forbid")

    proposals: list[ProposedActionItem] = Field(default_factory=list)


class ReportLLMOutput(BaseModel):
    """Schema returned by LLM for incident markdown report."""

    model_config = ConfigDict(extra="forbid")

    markdown: str = Field(min_length=1)


@dataclass
class AgentDeps:
    """Dependencies injected into LangGraph nodes (no global singletons)."""

    llm: StructuredLLM
    retriever: HybridRetriever
    session_factory: Any = None
    max_tool_calls_per_incident: int = 6
    ip_reputation_live_api: bool = False
    ip_reputation_api_key: str | None = None


def _time_bucket_15m(ts_raw: str | None) -> str:
    """Bucket ISO timestamps into 15-minute UTC windows for deterministic clustering."""
    if not ts_raw:
        return "unbounded"
    text = str(ts_raw).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
        minute_bucket = (dt.minute // 15) * 15
        return dt.replace(minute=minute_bucket, second=0, microsecond=0).isoformat()
    except ValueError:
        return "unbounded"


def _compute_priority(severity: str, max_risk: int) -> int:
    if severity == "High" and max_risk >= 85:
        return 1
    if severity == "High":
        return 2
    if severity == "Medium":
        return 3
    return 4


def _allowed_actions_for_incident(inc: Incident) -> list[dict[str, str]]:
    """Deterministic severity-to-action policy (untrusted text can never widen this)."""
    target = inc.source_ips[0] if inc.source_ips else inc.incident_id
    cls_lower = inc.attack_class.lower()

    if inc.severity == "High":
        if "bot" in cls_lower or "infilt" in cls_lower:
            return [
                {
                    "action_type": "isolate_host",
                    "target": target,
                    "reason": f"Contain suspected host compromise ({inc.attack_class}, risk {inc.max_risk_score}).",
                },
                {
                    "action_type": "monitor",
                    "target": target,
                    "reason": "Continue telemetry capture for lateral or C2 activity.",
                },
            ]
        return [
            {
                "action_type": "block_ip",
                "target": target,
                "reason": f"Block high-severity {inc.attack_class} source (risk {inc.max_risk_score}).",
            },
            {
                "action_type": "rate_limit",
                "target": target,
                "reason": f"Throttle repeat flows from {target} pending analyst review.",
            },
        ]

    if inc.severity == "Medium":
        return [
            {
                "action_type": "rate_limit",
                "target": target,
                "reason": f"Rate-limit anomalous traffic ({inc.attack_class}, risk {inc.max_risk_score}).",
            },
            {
                "action_type": "monitor",
                "target": target,
                "reason": "Observe flow reconstruction errors and await analyst TP/FP triage.",
            },
        ]

    return [
        {
            "action_type": "monitor",
            "target": target,
            "reason": "Low-risk passive monitoring only.",
        }
    ]


def triage_node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Group high-severity and possible zero-day alerts; LLM names each cluster only."""
    scan_id = state["scan_id"]
    thread_id = state["thread_id"]
    raw_alerts = state.get("alerts", [])
    errors: list[str] = []

    eligible = [
        a
        for a in raw_alerts
        if str(a.get("severity", "")).upper() in {"HIGH", "CRITICAL"}
        or bool(a.get("possible_zero_day", False))
    ]

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for alert in eligible:
        src_ip = sanitize_untrusted_text(alert.get("source_ip") or "unknown", max_len=64)
        atk_cls = str(alert.get("attack_class") or "Unknown")
        bucket = _time_bucket_15m(alert.get("timestamp"))
        groups[(src_ip, atk_cls, bucket)].append(alert)

    incidents: list[dict[str, Any]] = []
    for (src_ip, atk_cls, _bucket), cluster in groups.items():
        severities = [str(a.get("severity", "Medium")) for a in cluster]
        sev: AlertSeverity = "High" if "High" in severities else "Medium"
        max_risk = max(int(a.get("risk_score", 0)) for a in cluster)
        priority = _compute_priority(sev, max_risk)
        timestamps = sorted(str(a["timestamp"]) for a in cluster if a.get("timestamp"))
        alert_ids = [str(a.get("id") or a.get("row_index")) for a in cluster]
        ips = sorted(
            {
                sanitize_untrusted_text(a.get("source_ip"), max_len=64)
                for a in cluster
                if a.get("source_ip")
            }
        )
        first_mitre = next((a.get("mitre") for a in cluster if a.get("mitre")), None)
        mitre_tag = MitreTag.model_validate(first_mitre) if first_mitre else None

        trusted_ctx = {
            "attack_class": atk_cls,
            "severity": sev,
            "priority": priority,
            "alert_count": len(cluster),
            "max_risk_score": max_risk,
        }
        untrusted_sample = [
            {
                "source_ip": a.get("source_ip"),
                "flow_id": a.get("flow_id"),
                "timestamp": a.get("timestamp"),
                "verdict": a.get("verdict"),
                "risk_score": a.get("risk_score"),
            }
            for a in cluster[:5]
        ]

        try:
            llm_out = deps.llm.invoke_json(
                TriageLLMOutput,
                task="triage",
                untrusted_data=untrusted_sample,
                trusted_context=trusted_ctx,
            )
            title = sanitize_untrusted_text(llm_out.title, max_len=255)
            rationale = sanitize_untrusted_text(llm_out.rationale, max_len=600)
        except AgentValidationError as exc:
            errors.append(f"triage LLM validation error for {src_ip}/{atk_cls}: {exc}")
            title = f"{atk_cls} cluster ({len(cluster)} alerts)"
            rationale = (
                f"Deterministic fallback: {len(cluster)} {sev}-severity alert(s) "
                f"for {atk_cls} (max risk {max_risk})."
            )

        inc = Incident(
            incident_id=uuid.uuid4().hex,
            scan_id=scan_id,
            title=title,
            rationale=rationale,
            priority=priority,
            severity=sev,
            attack_class=atk_cls,
            source_ips=ips,
            alert_ids=alert_ids,
            time_window_start=timestamps[0] if timestamps else None,
            time_window_end=timestamps[-1] if timestamps else None,
            max_risk_score=max_risk,
            mitre=mitre_tag,
        )
        incidents.append(inc.model_dump())

    incidents.sort(key=lambda item: (item["priority"], -item["max_risk_score"]))
    record_audit_log(
        deps.session_factory,
        scan_id=scan_id,
        thread_id=thread_id,
        node_name="triage",
        step_type="node",
        status="completed",
        detail={"eligible_alerts": len(eligible), "incident_count": len(incidents)},
    )
    return {"incidents": incidents, "errors": errors}


def intel_node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Retrieve MITRE/SOC knowledge via hybrid BM25 + vector + cross-encoder RAG."""
    scan_id = state["scan_id"]
    thread_id = state["thread_id"]
    incidents = [Incident.model_validate(i) for i in state.get("incidents", [])]
    intel_map: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    for inc in incidents:
        query_parts = [inc.attack_class]
        if inc.mitre:
            query_parts.extend([inc.mitre.technique_id, inc.mitre.technique_name, inc.mitre.tactic])
        if inc.attack_class.lower() == "unknown":
            query_parts.append("autoencoder reconstruction anomaly zero-day")
        query = " ".join(query_parts)

        chunks = deps.retriever.retrieve(query, top_k=3)
        record_audit_log(
            deps.session_factory,
            scan_id=scan_id,
            thread_id=thread_id,
            node_name="intel",
            step_type="tool",
            tool_name="hybrid_rag_retrieve",
            status="completed",
            detail={
                "incident_id": inc.incident_id,
                "query": query,
                "hits": len(chunks),
                "top_score": chunks[0].rerank_score if chunks else 0.0,
            },
        )

        if not chunks:
            finding = IntelFinding(
                incident_id=inc.incident_id,
                found_relevant=False,
                technique_id=inc.mitre.technique_id if inc.mitre else None,
                technique_description="No relevant knowledge base entry found for this incident.",
                indicators=[],
                mitigations=["Review flow features manually; no cited KB mitigation available."],
                citations=[],
            )
            intel_map[inc.incident_id] = finding.model_dump()
            continue

        retrieved_docs = [
            {
                "source_id": c.doc.doc_id,
                "title": c.doc.title,
                "technique_id": c.doc.technique_id,
                "content": c.doc.content,
                "indicators": list(c.doc.indicators),
                "mitigations": list(c.doc.mitigations),
                "score": round(c.rerank_score, 4),
            }
            for c in chunks
        ]
        citations = [
            IntelCitation(
                source_id=c.doc.doc_id,
                title=c.doc.title,
                score=round(c.rerank_score, 4),
            )
            for c in chunks
        ]

        try:
            llm_out = deps.llm.invoke_json(
                IntelLLMOutput,
                task="intel",
                untrusted_data={"incident_title": inc.title, "attack_class": inc.attack_class},
                trusted_context={"found_relevant": True, "retrieved_docs": retrieved_docs},
            )
            finding = IntelFinding(
                incident_id=inc.incident_id,
                found_relevant=llm_out.found_relevant,
                technique_id=llm_out.technique_id or chunks[0].doc.technique_id,
                technique_description=llm_out.technique_description,
                indicators=llm_out.indicators,
                mitigations=llm_out.mitigations,
                citations=citations if llm_out.found_relevant else [],
            )
        except AgentValidationError as exc:
            errors.append(f"intel LLM validation error for {inc.incident_id}: {exc}")
            top = chunks[0].doc
            finding = IntelFinding(
                incident_id=inc.incident_id,
                found_relevant=True,
                technique_id=top.technique_id,
                technique_description=top.content,
                indicators=list(top.indicators),
                mitigations=list(top.mitigations),
                citations=citations,
            )

        intel_map[inc.incident_id] = finding.model_dump()

    record_audit_log(
        deps.session_factory,
        scan_id=scan_id,
        thread_id=thread_id,
        node_name="intel",
        step_type="node",
        status="completed",
        detail={"enriched_incidents": len(intel_map)},
    )
    return {"intel": intel_map, "errors": errors}


def investigator_node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Run capped DB/similarity/IP-reputation tools for each incident."""
    scan_id = state["scan_id"]
    thread_id = state["thread_id"]
    incidents = [Incident.model_validate(i) for i in state.get("incidents", [])]
    evidence_map: dict[str, dict[str, Any]] = {}
    budget = max(1, deps.max_tool_calls_per_incident)

    for inc in incidents:
        calls_used = 0
        history_hits: list[dict[str, Any]] = []
        rep_hits: list[dict[str, Any]] = []
        sim_hits: list[dict[str, Any]] = []

        for ip in inc.source_ips:
            if calls_used >= budget:
                break
            hist = get_history(ip, session_factory=deps.session_factory, exclude_scan_id=scan_id)
            calls_used += 1
            history_hits.extend(hist)
            record_audit_log(
                deps.session_factory,
                scan_id=scan_id,
                thread_id=thread_id,
                node_name="investigator",
                step_type="tool",
                tool_name="get_history",
                status="completed",
                detail={"incident_id": inc.incident_id, "ip": ip, "hits": len(hist)},
            )

            if calls_used >= budget:
                break
            rep = ip_reputation(
                ip,
                use_live_api=deps.ip_reputation_live_api,
                api_key=deps.ip_reputation_api_key,
            )
            calls_used += 1
            rep_hits.append(rep)
            record_audit_log(
                deps.session_factory,
                scan_id=scan_id,
                thread_id=thread_id,
                node_name="investigator",
                step_type="tool",
                tool_name="ip_reputation",
                status="completed",
                detail={"incident_id": inc.incident_id, "ip": ip, "reputation": rep.get("reputation")},
            )

        if calls_used < budget and inc.alert_ids:
            lead_alert_id = inc.alert_ids[0]
            sims = similar_flows(lead_alert_id, k=5, session_factory=deps.session_factory)
            calls_used += 1
            sim_hits.extend(sims)
            record_audit_log(
                deps.session_factory,
                scan_id=scan_id,
                thread_id=thread_id,
                node_name="investigator",
                step_type="tool",
                tool_name="similar_flows",
                status="completed",
                detail={"incident_id": inc.incident_id, "alert_id": lead_alert_id, "hits": len(sims)},
            )

        bundle = EvidenceBundle(
            incident_id=inc.incident_id,
            history=history_hits,
            similar_flows=sim_hits,
            ip_reputation=rep_hits,
            tool_calls_used=calls_used,
        )
        evidence_map[inc.incident_id] = bundle.model_dump()

    record_audit_log(
        deps.session_factory,
        scan_id=scan_id,
        thread_id=thread_id,
        node_name="investigator",
        step_type="node",
        status="completed",
        detail={"investigated_incidents": len(evidence_map)},
    )
    return {"evidence": evidence_map}


def merge_node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Synchronize parallel intel and investigator outputs before response planning."""
    record_audit_log(
        deps.session_factory,
        scan_id=state["scan_id"],
        thread_id=state["thread_id"],
        node_name="merge",
        step_type="node",
        status="completed",
        detail={
            "intel_count": len(state.get("intel", {})),
            "evidence_count": len(state.get("evidence", {})),
        },
    )
    return {}


def response_node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Propose severity-matched dry-run Action objects (never auto-executed)."""
    scan_id = state["scan_id"]
    thread_id = state["thread_id"]
    incidents = [Incident.model_validate(i) for i in state.get("incidents", [])]
    actions: list[dict[str, Any]] = []
    errors: list[str] = []

    for inc in incidents:
        allowed_templates = _allowed_actions_for_incident(inc)
        allowed_types = {item["action_type"] for item in allowed_templates}
        allowed_targets = {item["target"] for item in allowed_templates}

        untrusted_payload = {
            "source_ips": inc.source_ips,
            "incident_title": inc.title,
            "rationale": inc.rationale,
        }
        trusted_ctx = {
            "severity": inc.severity,
            "attack_class": inc.attack_class,
            "max_risk_score": inc.max_risk_score,
            "allowed_proposals": allowed_templates,
        }

        try:
            llm_out = deps.llm.invoke_json(
                ResponseLLMOutput,
                task="response",
                untrusted_data=untrusted_payload,
                trusted_context=trusted_ctx,
            )
            # Clamp any LLM proposal against deterministic policy so prompt injection
            # inside hostnames/IPs/logs can never escalate action_type or alter targets.
            filtered = [
                p
                for p in llm_out.proposals
                if p.action_type in allowed_types and p.target in allowed_targets
            ]
            chosen = filtered if filtered else [ProposedActionItem(**t) for t in allowed_templates]
        except AgentValidationError as exc:
            errors.append(f"response LLM validation error for {inc.incident_id}: {exc}")
            chosen = [ProposedActionItem(**t) for t in allowed_templates]

        for item in chosen:
            act = Action(
                action_id=uuid.uuid4().hex,
                incident_id=inc.incident_id,
                scan_id=scan_id,
                action_type=item.action_type,
                target=sanitize_untrusted_text(item.target, max_len=255),
                reason=sanitize_untrusted_text(item.reason, max_len=500),
                severity=inc.severity,
                dry_run=True,
                approved=False,
                status="proposed",
            )
            actions.append(act.model_dump())

    record_audit_log(
        deps.session_factory,
        scan_id=scan_id,
        thread_id=thread_id,
        node_name="response",
        step_type="node",
        status="completed",
        detail={"proposed_actions": len(actions)},
    )
    return {"actions": actions, "errors": errors}


def _build_draft_markdown(state: AgentState) -> str:
    """Build deterministic markdown report strictly from structured facts in state."""
    scan_id = state["scan_id"]
    alerts_by_id = {str(a.get("id") or a.get("row_index")): a for a in state.get("alerts", [])}
    incidents = [Incident.model_validate(i) for i in state.get("incidents", [])]
    intel_map = state.get("intel", {})
    evidence_map = state.get("evidence", {})
    actions = [Action.model_validate(a) for a in state.get("actions", [])]

    lines = [
        f"# SentinelAI-X v2 — Incident Investigation Report (Scan `{scan_id}`)",
        "",
        "> **Severity Notice:** Severity ratings in this report were determined exclusively by the "
        "ML risk engine (Random Forest + Autoencoder). LLM agents only summarize evidence and propose dry-run actions.",
        "",
    ]

    if not incidents:
        lines.append("No High-severity or possible zero-day incidents required escalation in this scan.")
        return "\n".join(lines)

    for idx, inc in enumerate(incidents, start=1):
        lines.append(f"## Incident {idx}: {inc.title}")
        lines.append(
            f"- **Severity:** {inc.severity} | **Priority:** P{inc.priority} | "
            f"**Max Risk Score:** {inc.max_risk_score}/100 | **Class:** `{inc.attack_class}`"
        )
        lines.append(f"- **Source IPs:** {', '.join(inc.source_ips) if inc.source_ips else 'unknown'}")
        if inc.mitre:
            lines.append(
                f"- **MITRE ATT&CK:** {inc.mitre.technique_id} ({inc.mitre.technique_name} — {inc.mitre.tactic})"
            )
        lines.append(f"- **Triage Rationale:** {inc.rationale}")

        # Top SHAP / AE features from lead alert
        lead_alert = alerts_by_id.get(inc.alert_ids[0]) if inc.alert_ids else None
        expl = (lead_alert or {}).get("explanation") or {}
        expl_items = expl.get("items") or []
        if expl_items:
            lines.append(f"- **Top Feature Attributions (`{expl.get('method', 'unknown')}`):**")
            for feat in expl_items[:5]:
                lines.append(
                    f"  - `{feat['feature']}`: raw={feat['raw_value']:.4g}, contribution={feat['contribution']:.4f}"
                )

        # Intel citations
        intel_raw = intel_map.get(inc.incident_id)
        if intel_raw:
            intel = IntelFinding.model_validate(intel_raw)
            lines.append(f"- **Threat Intel:** {intel.technique_description}")
            if intel.citations:
                cites = ", ".join(f"{c.title} [{c.source_id}]" for c in intel.citations)
                lines.append(f"  - **Citations:** {cites}")
            else:
                lines.append("  - **Citations:** None (no relevant KB match)")

        # Investigator evidence
        ev_raw = evidence_map.get(inc.incident_id)
        if ev_raw:
            ev = EvidenceBundle.model_validate(ev_raw)
            lines.append(
                f"- **Forensic Evidence ({ev.tool_calls_used} tool calls):** "
                f"{len(ev.history)} prior IP alert(s), {len(ev.similar_flows)} similar flow(s), "
                f"{len(ev.ip_reputation)} IP reputation record(s)."
            )

        # Proposed dry-run actions
        inc_actions = [a for a in actions if a.incident_id == inc.incident_id]
        if inc_actions:
            lines.append("- **Proposed Response Actions (dry-run, awaiting human approval):**")
            for act in inc_actions:
                lines.append(
                    f"  - `{act.action_type}` on `{act.target}` "
                    f"(dry_run={act.dry_run}, status={act.status}): {act.reason}"
                )
        lines.append("")

    return "\n".join(lines)


def report_node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Generate structured markdown report grounded strictly in state facts."""
    scan_id = state["scan_id"]
    thread_id = state["thread_id"]
    draft_md = _build_draft_markdown(state)
    errors: list[str] = []

    structured_facts = {
        "scan_id": scan_id,
        "incidents": state.get("incidents", []),
        "intel": state.get("intel", {}),
        "evidence": state.get("evidence", {}),
        "actions": state.get("actions", []),
    }

    try:
        llm_out = deps.llm.invoke_json(
            ReportLLMOutput,
            task="report",
            untrusted_data=structured_facts,
            trusted_context={"draft_markdown": draft_md},
        )
        report_md = llm_out.markdown
    except AgentValidationError as exc:
        errors.append(f"report LLM validation error: {exc}")
        report_md = draft_md

    if "ml risk engine" not in report_md.lower():
        report_md = (
            "> **Severity Notice:** Severity was determined by the ML risk engine.\n\n" + report_md
        )

    record_audit_log(
        deps.session_factory,
        scan_id=scan_id,
        thread_id=thread_id,
        node_name="report",
        step_type="node",
        status="completed",
        detail={"report_chars": len(report_md)},
    )
    return {"report": report_md, "errors": errors}


def approval_gate_node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Pause LangGraph execution for human approval using SQLite checkpointing."""
    scan_id = state["scan_id"]
    thread_id = state["thread_id"]
    incident_ids = [str(i["incident_id"]) for i in state.get("incidents", [])]

    record_audit_log(
        deps.session_factory,
        scan_id=scan_id,
        thread_id=thread_id,
        node_name="approval_gate",
        step_type="node",
        status="interrupted",
        detail={"incident_ids": incident_ids, "action_count": len(state.get("actions", []))},
    )

    decision_payload = interrupt(
        {
            "scan_id": scan_id,
            "incident_ids": incident_ids,
            "action_count": len(state.get("actions", [])),
        }
    )

    approvals = dict(state.get("approvals", {}))
    if isinstance(decision_payload, dict):
        inc_id = str(decision_payload.get("incident_id", "all"))
        approvals[inc_id] = decision_payload

    record_audit_log(
        deps.session_factory,
        scan_id=scan_id,
        thread_id=thread_id,
        node_name="approval_gate",
        step_type="node",
        status="resumed",
        detail={"decision": decision_payload},
    )
    return {"approvals": approvals}


def execute_action(
    action: Action,
    *,
    session_factory: Any = None,
    thread_id: str = "human-approval",
) -> Action:
    """Log execution of a human-approved response action (never executes OS commands)."""
    if not action.approved:
        raise PermissionError(
            f"Action '{action.action_id}' ({action.action_type}) cannot execute without human approval"
        )

    new_status = "executed_dry_run" if action.dry_run else "executed"
    updated = action.model_copy(update={"status": new_status})
    logger.info(
        "Executed approved action %s (%s -> %s) dry_run=%s",
        updated.action_id,
        updated.action_type,
        updated.target,
        updated.dry_run,
    )
    record_audit_log(
        session_factory,
        scan_id=updated.scan_id,
        thread_id=thread_id,
        node_name="execute_action",
        step_type="tool",
        tool_name="execute_action",
        status=new_status,
        detail=updated.model_dump(),
    )
    return updated
