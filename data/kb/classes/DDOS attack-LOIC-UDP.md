---
class: "DDOS attack-LOIC-UDP"
mitre_ids: ["T1498"]
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://attack.mitre.org/techniques/T1498/"
retrieved: "2026-12-06"
reviewed: false
---

# DDOS attack-LOIC-UDP

## Summary
`DDOS attack-LOIC-UDP` captures Low Orbit Ion Cannon (LOIC) volumetric UDP floods from the CSE-CIC-IDS2018 dataset. Attackers transmit continuous streams of fixed-payload UDP datagrams toward a victim port to exhaust ingress bandwidth, firewall state tables, and packet-processing CPU without completing any TCP handshake.

## How it appears in flow features
Using SentinelAI-X v2's 20 selected features, `DDOS attack-LOIC-UDP` has a stark unidirectional signature. Because UDP is connectionless and flood targets rarely reply with valid application responses, backward metrics (`TotLen Bwd Pkts`, `Subflow Bwd Byts`, `Bwd Pkt Len Max`, `Bwd Pkt Len Mean`, `Bwd Pkt Len Std`, `Bwd Seg Size Avg`) are typically zero or near-zero, and TCP window fields (`Init Fwd Win Byts`, `Init Bwd Win Byts`) are absent/zeroed (`-1` or `0` in CICIDS exports). Forward packet volume (`TotLen Fwd Pkts`, `Subflow Fwd Byts`) surges toward a fixed `Dst Port`, while uniform LOIC payload strings produce near-zero packet size variance (`Fwd Pkt Len Std`, `Pkt Len Std`, `Pkt Len Var`) and tightly matched `Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `Fwd Seg Size Avg`, `Pkt Len Max`, and `Pkt Len Mean`, alongside minimal `Fwd Header Len` (8 bytes per UDP packet).

## MITRE technique
- [T1498: Network Denial of Service](../mitre/T1498.md) (Impact)

## Triage questions for an analyst
- Is the targeted `Dst Port` actually running a legitimate UDP service (such as DNS, NTP, or QUIC/HTTP3), or is it an unused port?
- Do perimeter firewall logs confirm zero-handshake unidirectional UDP bursts across multiple source IPs?
- Is firewall connection-state memory or upstream link utilization spiking during the alert window?
- Could the source IP be spoofed (requiring upstream ACL/BGP FlowSpec rather than single-host blocking)?

## Containment steps
- Drop unsolicited UDP traffic to non-UDP ports at the perimeter firewall/router (`block_ip` or port ACL; `dry_run=true` pending human approval).
- Apply strict UDP `rate_limit` / policing rules for legitimate UDP services such as DNS or QUIC.
- Coordinate upstream ISP filtering or sinkholing if volumetric ingress traffic saturates local links.

## Common false positives
- High-rate legitimate UDP media streams (VoIP/WebRTC), telemetry/Syslog bursts, or QUIC/HTTP3 transfers where server ACKs are asymmetric or routed asymmetrically.
- Unbalanced network taps missing the return-path traffic, making normal UDP sessions appear unidirectional (`TotLen Bwd Pkts = 0`).

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://attack.mitre.org/techniques/T1498/
