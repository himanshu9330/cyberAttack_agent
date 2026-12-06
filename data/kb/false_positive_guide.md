---
title: Network-Flow False Positive Triage Guide
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r2.pdf"
retrieved: "2026-12-06"
reviewed: false
---

# Network-Flow False Positive Triage Guide

Flow-based intrusion detectors evaluate packet sizes, header lengths, and TCP window statistics without inspecting application payloads. Analysts should check these common benign causes before approving containment actions.

## 1. Authorized Load Testing and Vulnerability Scanners
- Scheduled scanners (Nessus, Qualys, ZAP) and synthetic load generators mimic `Brute Force -Web`, `Brute Force -XSS`, `SQL Injection`, and `DoS attacks-*` flow signatures (`Dst Port` 80/443, elevated `Fwd Header Len`, unusual `Pkt Len Max`).
- **Check:** Confirm source IP against the approved scanner/QA schedule before blocking.

## 2. Bulk Media, Backup, and Software Update Transfers
- Large legitimate downloads or backups produce high `TotLen Fwd Pkts`, `TotLen Bwd Pkts`, `Subflow Fwd Byts`, and `Subflow Bwd Byts` with large `Pkt Len Mean` and `Pkt Len Max`, which can trigger `SUSPICIOUS_ANOMALY` or volumetric `DDOS attack-HOIC` / `DDoS attacks-LOIC-HTTP` false positives.
- **Check:** Verify destination port, CDN/vendor ownership, and whether bidirectional throughput (`Bwd Pkt Len Mean`) matches normal TLS bulk transfer.

## 3. NAT Gateways, Proxies, and Health-Check Probes
- Reverse proxies and enterprise NAT gateways aggregate hundreds of users behind a single source IP, inflating connection frequency and mimicking flood or brute-force patterns.
- Short health-check polls with small uniform packets and zero backward bytes can resemble `DoS attacks-Slowloris` or `Bot` beaconing.
- **Check:** Never auto-block an internal NAT/proxy VIP without verifying per-client logs behind the proxy.

## 4. Low-Confidence Supervised Predictions (`rf_low_confidence_attack`)
- When `rf_low_confidence_attack` is `true` (default `RF_LOW_CONF_FLAG = 0.5`), the Random Forest probability was split across multiple classes. Inspect the SHAP waterfall to see whether a single extreme feature (e.g., `Init Fwd Win Byts` or an ephemeral `Dst Port`) skewed the tree ensemble.

## 5. Closing the Loop
- Always submit **FP** feedback with a short note in `/api/alerts/{id}/feedback` so recurring benign flows are documented for future model retraining or threshold tuning (`SUP_CONF`, `AE_THRESHOLD`).

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r2.pdf
