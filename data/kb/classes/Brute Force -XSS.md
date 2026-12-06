---
class: "Brute Force -XSS"
mitre_ids: ["T1190"]
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://attack.mitre.org/techniques/T1190/"
  - "https://owasp.org/www-community/attacks/xss/"
retrieved: "2026-12-06"
reviewed: false
---

# Brute Force -XSS

## Summary
In CSE-CIC-IDS2018, `Brute Force -XSS` denotes automated Cross-Site Scripting (XSS) probing against a public-facing web application. Attack scripts iterate through dozens or hundreds of HTML/JavaScript injection vectors inside query parameters or form fields to find unescaped input reflection or stored script execution, which can steal session cookies or hijack user browsers.

## How it appears in flow features
Across SentinelAI-X v2's 20 selected features, `Brute Force -XSS` traffic targets web service ports (`Dst Port` 80, 443, or 8080) with larger, more variable forward payloads than simple credential checks. Injecting `<script>` tags, event handlers, and encoded payloads elevates `Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `Fwd Pkt Len Std`, `Fwd Seg Size Avg`, `TotLen Fwd Pkts`, and `Subflow Fwd Byts`, while `Fwd Header Len` stays typical of scripted HTTP requests. On the server side, reflected payloads or verbose error pages raise `Bwd Pkt Len Max`, `Bwd Pkt Len Mean`, `Bwd Pkt Len Std`, `Bwd Seg Size Avg`, `TotLen Bwd Pkts`, and `Subflow Bwd Byts`. Combined packet statistics (`Pkt Len Max`, `Pkt Len Mean`, `Pkt Len Std`, `Pkt Len Var`) and client/server window sizes (`Init Fwd Win Byts`, `Init Bwd Win Byts`) distinguish automated fuzzed HTTP probing from baseline browsing.

## MITRE technique
- [T1190: Exploit Public-Facing Application](../mitre/T1190.md) (Initial Access)

## Triage questions for an analyst
- Do WAF or HTTP access logs for the target `Destination IP` and `Dst Port` contain encoded `<script>`, `onerror=`, or `javascript:` strings?
- Did the application return HTTP 200 responses with reflected payload sizes matching `Bwd Pkt Len Max`?
- Is the source IP an approved penetration-testing scanner or an untrusted external address?
- Check `rf_low_confidence_attack`: if RF confidence is modest, inspect the SHAP features to confirm web traffic patterns rather than large API JSON uploads.

## Containment steps
- Enable or tighten OWASP Core Rule Set XSS blocking on the WAF and propose `block_ip` or `rate_limit` for persistent scanners (always `dry_run=true` pending analyst approval).
- Inspect application code on the targeted route for missing context-aware output encoding and strict Content Security Policy (CSP) headers.
- Audit recent administrative/user sessions if stored XSS payloads succeeded.

## Common false positives
- Legitimate rich-text CMS edits, GraphQL/REST API JSON submissions, or automated security scanners (ZAP/Nuclei) hitting web forms with long `Fwd Pkt Len Max` and `Pkt Len Var`.
- Large URL query strings from SSO/OAuth redirects carrying signed JWT tokens.

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://attack.mitre.org/techniques/T1190/
- https://owasp.org/www-community/attacks/xss/
