"""Curated local MITRE ATT&CK and SOC response knowledge base."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KnowledgeDoc:
    """Single cited knowledge-base document for hybrid RAG retrieval."""

    doc_id: str
    title: str
    technique_id: str | None
    content: str
    indicators: tuple[str, ...]
    mitigations: tuple[str, ...]


DEFAULT_SOC_KB: tuple[KnowledgeDoc, ...] = (
    KnowledgeDoc(
        doc_id="kb-mitre-t1498",
        title="MITRE T1498 — Network Denial of Service (DDoS / HOIC / LOIC)",
        technique_id="T1498",
        content=(
            "Adversaries perform Network Denial of Service floods (such as HOIC, LOIC-HTTP, and "
            "LOIC-UDP) to degrade or block availability of target services via high packet rates, "
            "abnormally uniform packet lengths, and sustained subflow byte bursts."
        ),
        indicators=(
            "High Fwd Pkts/s or Flow Pkts/s from single or distributed sources",
            "Repeated identical packet lengths (Pkt Len Std / Pkt Len Max clustering)",
            "Sustained Subflow Fwd Byts spikes targeting a single Dst Port",
        ),
        mitigations=(
            "Apply upstream rate limiting or SYN/UDP flood scrubbing",
            "Block abusive source IPs at perimeter ACL or WAF",
            "Enable connection timeouts and per-IP concurrency caps",
        ),
    ),
    KnowledgeDoc(
        doc_id="kb-mitre-t1499",
        title="MITRE T1499 — Endpoint Denial of Service (Hulk / GoldenEye / Slowloris / SlowHTTPTest)",
        technique_id="T1499",
        content=(
            "Application-layer Endpoint DoS attacks exhaust web server worker pools or memory using "
            "slow partial HTTP requests (Slowloris, SlowHTTPTest) or rapid randomized HTTP GET/POST "
            "floods (Hulk, GoldenEye)."
        ),
        indicators=(
            "Long Flow Duration with low Bwd Pkt Len Mean (slowloris/slowhttp)",
            "Elevated Fwd Header Len and asymmetric Init Fwd Win Byts",
            "High connection churn to HTTP/HTTPS ports 80 or 443",
        ),
        mitigations=(
            "Enforce strict HTTP header/body read timeouts on reverse proxies",
            "Rate limit repeat offending source IPs per virtual host",
            "Isolate or front-proxy degraded web application servers",
        ),
    ),
    KnowledgeDoc(
        doc_id="kb-mitre-t1110",
        title="MITRE T1110 — Brute Force (FTP-BruteForce / SSH-Bruteforce / Brute Force -Web)",
        technique_id="T1110",
        content=(
            "Adversaries use automated credential guessing against SSH (port 22), FTP (port 21), "
            "and web authentication endpoints to gain valid account access."
        ),
        indicators=(
            "Repeated short flows to Dst Port 21, 22, 80, or 443 from one source IP",
            "Consistent small TotLen Fwd Pkts and Init Fwd Win Byts across attempts",
            "Elevated failure-response ratios in Bwd Pkt Len patterns",
        ),
        mitigations=(
            "Enable account lockout, MFA, and fail2ban/rate-limiting on auth ports",
            "Block offending source IP if attempts persist across windows",
            "Disable password-based SSH authentication in favor of keys",
        ),
    ),
    KnowledgeDoc(
        doc_id="kb-mitre-t1190",
        title="MITRE T1190 — Exploit Public-Facing Application (SQL Injection / Brute Force -XSS)",
        technique_id="T1190",
        content=(
            "Adversaries exploit weaknesses in internet-facing web applications via SQL Injection "
            "or Cross-Site Scripting (XSS) payloads delivered inside HTTP requests."
        ),
        indicators=(
            "Unusual Fwd Pkt Len Max / Pkt Len Var spikes targeting HTTP/HTTPS ports",
            "Anomalous Subflow Fwd Byts payloads relative to baseline web requests",
            "Repeated probing sequences from the same client IP",
        ),
        mitigations=(
            "Inspect and block malicious payloads at WAF with OWASP CRS rules",
            "Rate-limit or block the probing source IP pending app log review",
            "Audit parameterized queries and output encoding on the target service",
        ),
    ),
    KnowledgeDoc(
        doc_id="kb-mitre-t1071",
        title="MITRE T1071 — Application Layer Protocol (Botnet C2)",
        technique_id="T1071",
        content=(
            "Compromised hosts communicate with Command and Control (C2) infrastructure over "
            "standard application protocols such as HTTP/HTTPS or DNS to blend with normal traffic."
        ),
        indicators=(
            "Periodic beaconing flows with uniform Pkt Len Mean and Fwd Seg Size Avg",
            "Repeated outbound connections from an internal host to external C2 endpoints",
            "Low-variance bidirectional byte exchanges",
        ),
        mitigations=(
            "Isolate suspected compromised internal host for EDR forensic triage",
            "Block outbound C2 destination IPs/domains at egress firewall",
            "Monitor DNS and proxy logs for beaconing cadence",
        ),
    ),
    KnowledgeDoc(
        doc_id="kb-mitre-t1021",
        title="MITRE T1021 — Lateral Movement / Infiltration (Infilteration)",
        technique_id="T1021",
        content=(
            "Following initial access, adversaries move laterally across internal hosts using "
            "remote services (SMB, RDP, WinRM, SSH) or internal port/service probing."
        ),
        indicators=(
            "East-west internal traffic anomalies on administrative ports",
            "Elevated Fwd Header Len and asymmetric Init Bwd Win Byts",
            "Multiple internal destinations contacted sequentially by one host",
        ),
        mitigations=(
            "Isolate the originating internal host to contain lateral spread",
            "Restrict east-west administrative ports via micro-segmentation",
            "Rotate potentially exposed credentials and inspect host logs",
        ),
    ),
    KnowledgeDoc(
        doc_id="kb-zeroday-ae",
        title="Zero-Day / Unknown Autoencoder Reconstruction Anomaly",
        technique_id=None,
        content=(
            "Flows flagged by the Autoencoder with reconstruction MSE above AE_THRESHOLD when "
            "the Random Forest classifier predicts Benign or low-confidence attack may represent "
            "novel zero-day traffic, evasion variants, or out-of-distribution network behavior."
        ),
        indicators=(
            "Autoencoder reconstruction error exceeding calibrated 99th-percentile benign threshold",
            "Large per-feature squared reconstruction error on packet-size or window features",
            "Low supervised RF confidence despite strong distributional deviation",
        ),
        mitigations=(
            "Place source IP under enhanced monitoring and rate-limiting",
            "Capture packet headers/payload metadata for SOC analyst triage (TP/FP feedback)",
            "Escalate to host isolation if corroborated by historical alerts or bad IP reputation",
        ),
    ),
)
