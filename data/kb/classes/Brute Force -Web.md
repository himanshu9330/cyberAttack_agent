---
class: "Brute Force -Web"
mitre_ids: ["T1110"]
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://attack.mitre.org/techniques/T1110/"
  - "https://owasp.org/www-community/controls/Blocking_Brute_Force_Attacks"
retrieved: "2026-12-06"
reviewed: false
---

# Brute Force -Web

## Summary
`Brute Force -Web` in the CSE-CIC-IDS2018 dataset captures automated credential-stuffing or dictionary password guessing against web application login forms. Rather than exploiting a code flaw, the attacker submits high volumes of HTTP authentication requests from scripted tools to discover valid user credentials, threatening account takeover on internet-facing portals.

## How it appears in flow features
SentinelAI-X v2 evaluates 20 flow statistics that reveal repetitive HTTP authentication attempts without reading request bodies. `Dst Port` concentrates on web ports (80, 443, or 8080), while `Fwd Header Len`, `Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, and `Fwd Pkt Len Std` remain tightly bounded because each login POST carries a nearly identical header structure and short username/password payload. Forward volume counters (`TotLen Fwd Pkts`, `Subflow Fwd Byts`, `Fwd Seg Size Avg`) repeat across successive connections, and backward responses (`TotLen Bwd Pkts`, `Subflow Bwd Byts`, `Bwd Pkt Len Max`, `Bwd Pkt Len Mean`, `Bwd Pkt Len Std`, `Bwd Seg Size Avg`) consistently reflect uniform login-failure pages or 401/302 redirects. `Pkt Len Mean`, `Pkt Len Max`, `Pkt Len Std`, `Pkt Len Var`, `Init Fwd Win Byts`, and `Init Bwd Win Byts` mirror scripted HTTP client behavior.

## MITRE technique
- [T1110: Brute Force](../mitre/T1110.md) (Credential Access)

## Triage questions for an analyst
- Do web server or reverse-proxy logs show repeated HTTP 401, 403, or failed login POST requests from the same `Source IP`?
- Were any login attempts followed by a larger response (`Bwd Pkt Len Max` or `TotLen Bwd Pkts` spike) suggesting an authenticated redirect or session grant?
- Is the `Source IP` a corporate NAT/proxy gateway aggregating legitimate users or an external client?
- Has the targeted application enforced rate limiting, CAPTCHA, or multi-factor authentication?

## Containment steps
- Apply WAF or reverse-proxy `rate_limit` rules per source IP and authentication endpoint, or propose `block_ip` if abuse persists (`dry_run=true` awaiting human approval).
- Review authentication logs for successful logins from the offending IP and force password resets plus session revocation for any targeted accounts.
- Enable MFA and progressive backoff lockouts per OWASP brute-force mitigation guidance.

## Common false positives
- Authorized web vulnerability scanners (such as OWASP ZAP or Burp Suite) crawling authentication endpoints during scheduled assessments.
- Misconfigured single-page applications or mobile clients stuck in an automated token-refresh retry loop after password expiration.

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://attack.mitre.org/techniques/T1110/
- https://owasp.org/www-community/controls/Blocking_Brute_Force_Attacks
