---
class: "DoS attacks-Hulk"
mitre_ids: ["T1499"]
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://attack.mitre.org/techniques/T1499/"
retrieved: "2026-12-06"
reviewed: false
---

# DoS attacks-Hulk

## Summary
`DoS attacks-Hulk` in CSE-CIC-IDS2018 represents HTTP Unbearable Load King (HULK) application-layer DoS attacks. HULK rapidly spawns concurrent HTTP GET floods with randomized query strings, referrers, and user agents to bypass caching layers and force the origin web server to dynamically render responses until CPU and worker pools collapse.

## How it appears in flow features
In SentinelAI-X v2's 20 selected features, `DoS attacks-Hulk` targets `Dst Port` 80 or 443 with rapid, short-lived TCP connections carrying randomized HTTP GET headers. This causes characteristic spreads in `Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `Fwd Pkt Len Std`, `Fwd Seg Size Avg`, and `Fwd Header Len`, while per-flow forward bytes (`TotLen Fwd Pkts`, `Subflow Fwd Byts`) remain moderate. Because HULK aims to trigger expensive dynamic server rendering before the server stalls, backward features (`TotLen Bwd Pkts`, `Subflow Bwd Byts`, `Bwd Pkt Len Max`, `Bwd Pkt Len Mean`, `Bwd Pkt Len Std`, `Bwd Seg Size Avg`) often show full HTML or 500-error payloads early in the attack, then shrink under resource exhaustion. Overall `Pkt Len Max`, `Pkt Len Mean`, `Pkt Len Std`, `Pkt Len Var`, `Init Fwd Win Byts`, and `Init Bwd Win Byts` distinguish HULK from normal browsing sessions.

## MITRE technique
- [T1499: Endpoint Denial of Service](../mitre/T1499.md) (Impact)

## Triage questions for an analyst
- Do HTTP logs show rapid GET requests with random alphanumeric query parameters or spoofed `Referer` headers from a single `Source IP`?
- Are backend application servers or database read pools experiencing CPU saturation during the alert window?
- Does `ip_reputation` or `get_history` link the source IP to prior HTTP flood alerts?
- Are WAF rate-limiting or bot-challenge rules bypassed due to randomized headers?

## Containment steps
- Enforce per-IP `rate_limit` and connection-rate caps at the reverse proxy or WAF edge.
- Propose `block_ip` for confirmed HULK flood sources (`dry_run=true` awaiting analyst approval).
- Enable WAF query-string normalization and challenge anomalous headless clients before requests reach dynamic backend handlers.

## Common false positives
- Authorized performance/load-test harnesses sending randomized query parameters to bypass CDN caches.
- Aggressive third-party SEO crawlers or broken link-checker bots rapidly fetching dynamic URLs on `Dst Port` 80/443.

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://attack.mitre.org/techniques/T1499/
