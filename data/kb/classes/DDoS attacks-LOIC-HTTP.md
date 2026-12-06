---
class: "DDoS attacks-LOIC-HTTP"
mitre_ids: ["T1498"]
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://attack.mitre.org/techniques/T1498/"
retrieved: "2026-12-06"
reviewed: false
---

# DDoS attacks-LOIC-HTTP

## Summary
`DDoS attacks-LOIC-HTTP` in CSE-CIC-IDS2018 represents coordinated Low Orbit Ion Cannon (LOIC) TCP/HTTP floods. Multiple hosts open rapid TCP connections to a web server (`Dst Port` 80) and send repetitive HTTP requests with minimal variation, aiming to exhaust TCP connection slots, worker threads, and server bandwidth.

## How it appears in flow features
In SentinelAI-X v2's 20 selected features, `DDoS attacks-LOIC-HTTP` stands out through high connection repetition targeting `Dst Port` 80 (or 443) with repetitive forward HTTP request sizes (`Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `Fwd Pkt Len Std`, `Fwd Seg Size Avg`, `TotLen Fwd Pkts`, `Subflow Fwd Byts`). Unlike randomized HOIC boosters, LOIC-HTTP typically sends static request templates, keeping `Fwd Pkt Len Std`, `Pkt Len Std`, and `Pkt Len Var` comparatively narrow and `Fwd Header Len` proportional to rapid SYN/ACK/PSH bursts. Server replies (`TotLen Bwd Pkts`, `Subflow Bwd Byts`, `Bwd Pkt Len Max`, `Bwd Pkt Len Mean`, `Bwd Pkt Len Std`, `Bwd Seg Size Avg`) shrink or stall under load, while `Init Fwd Win Byts`, `Init Bwd Win Byts`, `Pkt Len Max`, and `Pkt Len Mean` capture truncated TCP exchanges.

## MITRE technique
- [T1498: Network Denial of Service](../mitre/T1498.md) (Impact)

## Triage questions for an analyst
- Are dozens or hundreds of connections arriving at the same web `Destination IP` from automated clients with identical user-agent or URI patterns?
- Do load-balancer logs show elevated SYN backlog, TCP resets, or HTTP 503 timeouts?
- Does `get_history` indicate a burst originating from known botnet or documentation/test IPs?
- Is SYN cookie protection enabled on the target web host or firewall?

## Containment steps
- Apply per-IP connection `rate_limit` and SYN flood protection on the edge load balancer or firewall.
- Propose `block_ip` for confirmed participating external source IPs (`dry_run=true` awaiting human approval).
- Place a WAF/CDN reverse proxy in front of the origin server to absorb repetitive HTTP GET floods.

## Common false positives
- Legitimate automated monitoring probes, uptime checkers, or CDN health checks hitting `Dst Port` 80/443 with uniform request sizes.
- Client applications stuck in tight retry loops after a brief backend outage, producing repetitive short HTTP flows.

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://attack.mitre.org/techniques/T1498/
