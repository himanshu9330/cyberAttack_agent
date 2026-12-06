---
class: "DoS attacks-Slowloris"
mitre_ids: ["T1499"]
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://attack.mitre.org/techniques/T1499/"
retrieved: "2026-12-06"
reviewed: false
---

# DoS attacks-Slowloris

## Summary
`DoS attacks-Slowloris` in CSE-CIC-IDS2018 models Slowloris low-and-slow HTTP denial-of-service attacks. Slowloris opens many simultaneous TCP connections to a target web server and periodically transmits partial HTTP header lines without ever sending the terminating blank CRLF line, keeping server sockets pinned open until legitimate clients cannot connect.

## How it appears in flow features
Across SentinelAI-X v2's 20 selected features, Slowloris is recognizable by minimal payload bytes paired with persistent TCP header overhead on `Dst Port` 80 (or 443). Because Slowloris sends only short partial header fragments every few seconds, `Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `Fwd Pkt Len Std`, and `Fwd Seg Size Avg` stay very small while `Fwd Header Len` accumulates across keep-alive TCP segments and `TotLen Fwd Pkts` / `Subflow Fwd Byts` remain low. The web server waits for the incomplete HTTP request to finish rather than sending a response page, leaving `TotLen Bwd Pkts`, `Subflow Bwd Byts`, `Bwd Pkt Len Max`, `Bwd Pkt Len Mean`, `Bwd Pkt Len Std`, and `Bwd Seg Size Avg` near zero (or limited to TCP ACKs). Overall `Pkt Len Max`, `Pkt Len Mean`, `Pkt Len Std`, `Pkt Len Var`, `Init Fwd Win Byts`, and `Init Bwd Win Byts` reflect long-held, nearly one-way header drips.

## MITRE technique
- [T1499: Endpoint Denial of Service](../mitre/T1499.md) (Impact)

## Triage questions for an analyst
- Do web server status pages show hundreds of slots stuck in "Reading Request" state from one or a few `Source IP` addresses?
- Are HTTP error logs recording 408 Request Timeout spikes without matching completed URI entries?
- Does `get_history` or `similar_flows` show dozens of concurrent zero-response flows to `Dst Port` 80/443?
- Is the target origin server directly exposed without an event-driven proxy buffer?

## Containment steps
- Enforce tight request-header timeouts and maximum concurrent connections per client IP (`rate_limit`) on Nginx/Apache/HAProxy.
- Propose `block_ip` for confirmed Slowloris attackers (`dry_run=true` awaiting analyst approval).
- Terminate TLS and buffer complete HTTP requests at an asynchronous edge proxy/WAF before forwarding to origin workers.

## Common false positives
- Legitimate HTTP health checks, persistent WebSocket upgrades, or stalled mobile browsers dropping connectivity mid-request (`TotLen Bwd Pkts = 0`).
- Corporate monitoring probes opening TCP sockets to verify port 80/443 liveness without completing full HTTP exchanges.

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://attack.mitre.org/techniques/T1499/
