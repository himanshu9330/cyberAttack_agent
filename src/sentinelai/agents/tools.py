"""Forensic investigation tools and agent audit logging."""

from __future__ import annotations

import ipaddress
import math
from typing import Any

import httpx
from sqlalchemy import select

from sentinelai.db.models import AgentAuditLog, AlertRecord


def record_audit_log(
    session_factory: Any,
    *,
    scan_id: str,
    thread_id: str,
    node_name: str,
    step_type: str,
    status: str,
    detail: dict[str, Any],
    tool_name: str | None = None,
) -> None:
    """Persist a single agent step or tool invocation to `agent_audit_logs`."""
    if session_factory is None:
        return
    with session_factory() as db:
        db.add(
            AgentAuditLog(
                scan_id=scan_id,
                thread_id=thread_id,
                node_name=node_name,
                step_type=step_type,
                tool_name=tool_name,
                status=status,
                detail=detail,
            )
        )
        db.commit()


def get_history(
    src_ip: str,
    *,
    session_factory: Any,
    exclude_scan_id: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Query persisted AlertRecords for prior alerts involving `src_ip`."""
    if not src_ip or session_factory is None:
        return []
    with session_factory() as db:
        stmt = select(AlertRecord).where(AlertRecord.source_ip == src_ip)
        if exclude_scan_id:
            stmt = stmt.where(AlertRecord.scan_id != exclude_scan_id)
        stmt = stmt.order_by(AlertRecord.created_at.desc()).limit(limit)
        rows = db.scalars(stmt).all()

    return [
        {
            "alert_id": r.id,
            "scan_id": r.scan_id,
            "attack_class": r.attack_class,
            "verdict": r.verdict,
            "severity": r.severity,
            "risk_score": r.risk_score,
            "timestamp": r.timestamp,
        }
        for r in rows
    ]


def similar_flows(
    alert_id: str,
    k: int = 5,
    *,
    session_factory: Any,
) -> list[dict[str, Any]]:
    """Find the top-k closest persisted alerts by normalized ML feature/score distance."""
    if not alert_id or session_factory is None or k < 1:
        return []

    with session_factory() as db:
        target = db.get(AlertRecord, alert_id)
        if target is None:
            return []
        candidates = db.scalars(
            select(AlertRecord).where(AlertRecord.id != alert_id).limit(500)
        ).all()

    def _vec(rec: AlertRecord) -> tuple[float, float, float, float]:
        return (
            float(rec.rf_confidence),
            float(rec.attack_prob),
            float(rec.anomaly_norm),
            float(rec.risk_score) / 100.0,
        )

    t_vec = _vec(target)
    scored: list[tuple[float, AlertRecord]] = []
    for cand in candidates:
        c_vec = _vec(cand)
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(t_vec, c_vec, strict=True)))
        scored.append((dist, cand))

    scored.sort(key=lambda pair: pair[0])
    return [
        {
            "alert_id": rec.id,
            "scan_id": rec.scan_id,
            "source_ip": rec.source_ip,
            "attack_class": rec.attack_class,
            "risk_score": rec.risk_score,
            "distance": round(dist, 6),
        }
        for dist, rec in scored[:k]
    ]


def ip_reputation(
    ip: str,
    *,
    use_live_api: bool = False,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Return IP reputation metadata (mocked locally by default; live API behind a flag)."""
    cleaned = str(ip).strip()
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return {
            "ip": cleaned,
            "valid": False,
            "reputation": "unknown",
            "source": "local_validator",
        }

    if use_live_api and api_key:
        # Optional AbuseIPDB-compatible lookup only when explicitly enabled by configuration.
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(
                    "https://api.abuseipdb.com/api/v2/check",
                    headers={"Key": api_key, "Accept": "application/json"},
                    params={"ipAddress": str(addr), "maxAgeInDays": "90"},
                )
                resp.raise_for_status()
                payload = resp.json().get("data", {})
                score = int(payload.get("abuseConfidenceScore", 0))
                rep = "malicious" if score >= 50 else ("suspicious" if score > 0 else "clean")
                return {
                    "ip": str(addr),
                    "valid": True,
                    "reputation": rep,
                    "abuse_confidence": score,
                    "source": "abuseipdb_live",
                }
        except Exception as exc:
            return {
                "ip": str(addr),
                "valid": True,
                "reputation": "lookup_error",
                "error": str(exc),
                "source": "abuseipdb_live",
            }

    # Deterministic local mock reputation (no network calls).
    if addr.is_private or addr.is_loopback:
        scope = "internal_private"
        reputation = "internal"
    elif cleaned.startswith(("198.51.100.", "203.0.113.")):
        scope = "documentation_test_net"
        reputation = "suspicious_test_range"
    else:
        scope = "external_public"
        reputation = "unverified_external"

    return {
        "ip": str(addr),
        "valid": True,
        "scope": scope,
        "reputation": reputation,
        "source": "local_mock",
    }
