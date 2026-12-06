---
class: "SQL Injection"
mitre_ids: ["T1190"]
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://attack.mitre.org/techniques/T1190/"
  - "https://owasp.org/www-community/attacks/SQL_Injection"
retrieved: "2026-12-06"
reviewed: false
---

# SQL Injection

## Summary
`SQL Injection` in CSE-CIC-IDS2018 captures automated exploitation attempts against web applications backed by SQL databases. Attack tools inject crafted SQL syntax (`UNION SELECT`, boolean tautologies, time-based payloads) into HTTP parameters or form fields to bypass authentication, enumerate database schemas, or exfiltrate sensitive records.

## How it appears in flow features
Using SentinelAI-X v2's 20 selected features, `SQL Injection` traffic targets HTTP/HTTPS ports (`Dst Port` 80, 443, or 8080) with elevated variability in both request and response sizes. Automated SQLi payloads (such as sqlmap probes) inflate `Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `Fwd Pkt Len Std`, `Fwd Seg Size Avg`, `TotLen Fwd Pkts`, and `Subflow Fwd Byts` relative to standard short GET requests, while `Fwd Header Len` reflects scripted HTTP clients. When queries extract rows or trigger verbose SQL database stack traces, backward features (`TotLen Bwd Pkts`, `Subflow Bwd Byts`, `Bwd Pkt Len Max`, `Bwd Pkt Len Mean`, `Bwd Pkt Len Std`, `Bwd Seg Size Avg`) spike noticeably, driving higher `Pkt Len Max`, `Pkt Len Mean`, `Pkt Len Std`, and `Pkt Len Var` alongside `Init Fwd Win Byts` and `Init Bwd Win Byts`.

## MITRE technique
- [T1190: Exploit Public-Facing Application](../mitre/T1190.md) (Initial Access)

## Triage questions for an analyst
- Do WAF or web access logs show SQL keywords (`UNION`, `SELECT`, `SLEEP(`, `' OR 1=1`) in requests from `Source IP`?
- Did `TotLen Bwd Pkts` or `Bwd Pkt Len Max` jump sharply on specific responses, suggesting successful data extraction or verbose DB errors?
- Is the targeted endpoint backed by parameterized/prepared SQL queries?
- Does `ip_reputation` or `get_history` show prior web exploitation attempts from the same client?

## Containment steps
- Enable strict OWASP SQLi WAF rules on the affected web route and propose `block_ip` or `rate_limit` for offending external scanners (`dry_run=true` pending analyst approval).
- Patch vulnerable application endpoints to use parameterized queries/ORM bindings and disable verbose database error pages.
- Audit database query logs for unauthorized `SELECT`, `INTO OUTFILE`, or schema-dump activity and rotate DB credentials if compromise is suspected.

## Common false positives
- Authorized DAST scanners (sqlmap/ZAP/Burp) running approved web security tests.
- Legitimate search queries, analytics filters, or GraphQL/REST payloads containing SQL-like words or large JSON bodies.

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://attack.mitre.org/techniques/T1190/
- https://owasp.org/www-community/attacks/SQL_Injection
