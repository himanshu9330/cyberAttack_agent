---
class: "DoS attacks-SlowHTTPTest"
mitre_ids: ["T1499"]
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://attack.mitre.org/techniques/T1499/"
retrieved: "2026-12-06"
reviewed: false
---

# DoS attacks-SlowHTTPTest

## Summary
`DoS attacks-SlowHTTPTest` in CSE-CIC-IDS2018 represents low-bandwidth application-layer DoS attacks conducted with the `slowhttptest` tool (including slow body POSTs, slow headers, or slow-read techniques). By dripping HTTP bytes very slowly or advertising tiny TCP receive windows, the client holds server sockets open indefinitely and starves concurrent connection pools.

## How it appears in flow features
SentinelAI-X v2 captures SlowHTTPTest behavior across its 20 selected features through pronounced size asymmetry and TCP window clues. Targeting `Dst Port` 80 or 443, slow-header or slow-body flows send tiny incremental segments (`Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `Fwd Pkt Len Std`, `Fwd Seg Size Avg` remain small) while accumulating repeated TCP headers (`Fwd Header Len`) relative to application bytes (`TotLen Fwd Pkts`, `Subflow Fwd Byts`). In slow-read variants, the attacker sets an abnormally small `Init Fwd Win Byts` so the server stalls waiting to transmit responses, suppressing `TotLen Bwd Pkts`, `Subflow Bwd Byts`, `Bwd Pkt Len Max`, `Bwd Pkt Len Mean`, `Bwd Pkt Len Std`, and `Bwd Seg Size Avg`, alongside low `Pkt Len Max`, `Pkt Len Mean`, `Pkt Len Std`, `Pkt Len Var`, and asymmetric `Init Bwd Win Byts`.

## MITRE technique
- [T1499: Endpoint Denial of Service](../mitre/T1499.md) (Impact)

## Triage questions for an analyst
- Are many concurrent connections from one `Source IP` sitting in `READING` or `WRITING` state on the web server (`Dst Port` 80/443)?
- Does `Init Fwd Win Byts` show abnormally tiny TCP receive windows or repeated stalled keep-alive sockets?
- Are reverse-proxy `client_header_timeout` and `client_body_timeout` values tuned below 15 seconds?
- Does `similar_flows` cluster dozens of minimal-byte connections against the same web VIP?

## Containment steps
- Configure strict header/body read timeouts and minimum send-rate thresholds (`mod_reqtimeout`, Nginx `client_body_timeout`) on edge proxies.
- Apply per-IP concurrent connection caps (`rate_limit`) and propose `block_ip` for persistent SlowHTTPTest sources (`dry_run=true` until human approval).
- Place an asynchronous event-driven reverse proxy in front of thread-per-connection application servers.

## Common false positives
- Extremely slow or lossy cellular/satellite mobile clients uploading forms or downloading assets with small TCP windows (`Init Fwd Win Byts`).
- Long-lived Server-Sent Events (SSE) or HTTP long-polling API connections that intentionally hold sockets idle with minimal forward data.

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://attack.mitre.org/techniques/T1499/
