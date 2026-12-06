---
title: SOC Network-Flow Incident Response Playbook (NIST SP 800-61)
sources:
  - "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r2.pdf"
  - "https://attack.mitre.org/"
retrieved: "2026-12-06"
reviewed: false
---

# SOC Network-Flow Incident Response Playbook

This playbook adapts the NIST SP 800-61 Computer Security Incident Handling Guide lifecycle to SentinelAI-X v2 network-flow alerts.

## 1. Preparation
- Verify model artifact integrity at startup via SHA-256 hashes in `/api/v1/model-info` and confirm `SUP_CONF`, `RF_LOW_CONF_FLAG`, and `REPORT_THRESHOLD` match site policy.
- Maintain accurate asset inventory mappings so internal RFC1918 source/destination IPs in CICIDS-style flow logs resolve quickly to host owners and critical services.
- Ensure firewall, WAF, and EDR containment paths remain behind explicit human approval (`dry_run=true` by default).

## 2. Detection and Analysis
- **Triage by ML Risk Engine:** Prioritized alerts enter at `REPORT_THRESHOLD = 25`. `KNOWN_ATTACK` alerts (`High` severity, risk 60–100) represent supervised Random Forest detections; `SUSPICIOUS_ANOMALY` alerts (`Medium` severity, risk 30–59) represent Autoencoder reconstruction exceedances above `AE_THRESHOLD`.
- **Inspect Feature Attributions:** Open the alert drawer (`/api/alerts/{id}/explain`) to review the top 5 raw flow features (`tree_shap` for known attacks; `ae_reconstruction` shares for anomalies). Verify whether the flagged ports (`Dst Port`), packet lengths (`Pkt Len Mean`, `Pkt Len Max`), and TCP window sizes (`Init Fwd Win Byts`, `Init Bwd Win Byts`) align with the predicted class.
- **Correlate Context:** Review `get_history`, `similar_flows`, and `ip_reputation` evidence from the investigator agent alongside external firewall, proxy, and authentication logs before escalating.

## 3. Containment, Eradication, and Recovery
- **Short-Term Containment:** Match containment strictly to verified scope—rate-limit noisy external clients, block persistent abusive source IPs at the perimeter, or isolate an internal host only after corroborating host/EDR telemetry for `Bot` or `Infilteration` alerts.
- **Human-in-the-Loop Gate:** Approve or reject proposed actions via `/api/incidents/{id}/approve` or `/api/incidents/{id}/reject`. All actions remain `dry_run=true` unless explicitly authorized for live execution.
- **Eradication & Recovery:** Patch exploited web applications, rotate compromised SSH/FTP/web credentials, and monitor post-recovery flow baselines for recurring `SUSPICIOUS_ANOMALY` spikes.

## 4. Post-Incident Activity
- Record **TP** (True Positive) or **FP** (False Positive) analyst feedback via `/api/alerts/{id}/feedback` on every investigated alert.
- Export the scan PDF (`/api/scans/{id}/report.pdf`) and markdown incident report for lessons-learned review and threshold calibration.

## Sources
- https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r2.pdf
- https://attack.mitre.org/
