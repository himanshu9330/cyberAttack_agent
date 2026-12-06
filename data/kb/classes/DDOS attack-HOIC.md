---
class: "DDOS attack-HOIC"
mitre_ids: ["T1498"]
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://attack.mitre.org/techniques/T1498/"
retrieved: "2026-12-06"
reviewed: false
---

# DDOS attack-HOIC

## Summary
`DDOS attack-HOIC` in CSE-CIC-IDS2018 represents a High Orbit Ion Cannon (HOIC) distributed denial-of-service flood. HOIC generates high-volume, multi-threaded HTTP GET/POST floods—often rotating user-agent strings and randomized URL paths via "booster" scripts—to saturate target web bandwidth, reverse proxies, and server connection capacity.

## How it appears in flow features
Within SentinelAI-X v2's 20 selected features, HOIC floods concentrate on web destination ports (`Dst Port` 80 or 443) with bursts of small-to-medium forward HTTP requests (`Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `Fwd Pkt Len Std`, `Fwd Seg Size Avg`). Because booster scripts vary header lengths slightly across rapid parallel connections, `Fwd Header Len`, `TotLen Fwd Pkts`, and `Subflow Fwd Byts` show elevated forward volume per flow burst, while `Init Fwd Win Byts` reflects standard client socket defaults. Under saturation or HTTP error responses, backward metrics (`TotLen Bwd Pkts`, `Subflow Bwd Byts`, `Bwd Pkt Len Max`, `Bwd Pkt Len Mean`, `Bwd Pkt Len Std`, `Bwd Seg Size Avg`, `Init Bwd Win Byts`) drop or remain short relative to normal content delivery, shaping overall `Pkt Len Max`, `Pkt Len Mean`, `Pkt Len Std`, and `Pkt Len Var`.

## MITRE technique
- [T1498: Network Denial of Service](../mitre/T1498.md) (Impact)

## Triage questions for an analyst
- Are multiple external source IPs targeting the same web `Destination IP` and `Dst Port` simultaneously?
- Do web server or load-balancer metrics show 502/503/504 spikes, connection-pool exhaustion, or ingress bandwidth saturation?
- Does `similar_flows` reveal hundreds of concurrent short HTTP flows matching the same packet-length profile?
- Are CDN/WAF DDoS scrubbing rules currently active on the affected VIP?

## Containment steps
- Enable upstream DDoS rate-limiting (`rate_limit`) and WAF challenge/bot mitigation on the targeted HTTP virtual host.
- Propose `block_ip` for top offending external flood sources (`dry_run=true` until human approval), avoiding shared CDN/proxy IPs.
- Engage upstream ISP or cloud DDoS scrubbing if ingress bandwidth saturation exceeds perimeter capacity.

## Common false positives
- Legitimate flash crowds, CDN cache misses, or marketing campaign traffic spikes to `Dst Port` 80/443.
- Unthrottled synthetic load/stress testing (JMeter, Locust, k6) executed against staging or production endpoints without SOC notification.

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://attack.mitre.org/techniques/T1498/
