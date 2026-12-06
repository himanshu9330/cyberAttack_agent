---
class: "FTP-BruteForce"
mitre_ids: ["T1110"]
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://attack.mitre.org/techniques/T1110/"
  - "https://owasp.org/www-community/controls/Blocking_Brute_Force_Attacks"
retrieved: "2026-12-06"
reviewed: false
---

# FTP-BruteForce

## Summary
`FTP-BruteForce` in CSE-CIC-IDS2018 represents automated password-guessing attacks against File Transfer Protocol services (typically `Dst Port` 21) using tools such as Patator or Hydra. Attackers rapidly send `USER`/`PASS` command sequences across repeated short TCP connections to discover valid FTP credentials and gain file-system access.

## How it appears in flow features
Among SentinelAI-X v2's 20 selected features, `FTP-BruteForce` exhibits a tight, repetitive control-channel signature anchored on `Dst Port` 21. Because FTP authentication only exchanges short ASCII `USER`/`PASS` commands and `530 Login incorrect` replies without opening a data transfer channel, forward volume (`TotLen Fwd Pkts`, `Subflow Fwd Byts`, `Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `Fwd Pkt Len Std`, `Fwd Seg Size Avg`) and backward volume (`TotLen Bwd Pkts`, `Subflow Bwd Byts`, `Bwd Pkt Len Max`, `Bwd Pkt Len Mean`, `Bwd Pkt Len Std`, `Bwd Seg Size Avg`) stay small with very low variance. `Fwd Header Len`, `Init Fwd Win Byts`, `Init Bwd Win Byts`, and overall `Pkt Len Max`, `Pkt Len Mean`, `Pkt Len Std`, and `Pkt Len Var` repeat uniformly across dozens of rapid consecutive login flows.

## MITRE technique
- [T1110: Brute Force](../mitre/T1110.md) (Credential Access)

## Triage questions for an analyst
- Do FTP server logs (`vsftpd`, `proftpd`, `FileZilla`) confirm repeated `530 Login incorrect` errors from `Source IP`?
- Did any connection from that IP log a `230 Login successful` event or spawn a secondary high-port passive data transfer?
- Why is legacy plaintext FTP (`Dst Port` 21) exposed, and is it intentionally reachable from external networks?
- Does `ip_reputation` flag the source IP as external or previously abusive?

## Containment steps
- Apply connection `rate_limit` or fail2ban rules on `Dst Port` 21 and propose `block_ip` for offending external sources (`dry_run=true` awaiting human approval).
- Rotate credentials for any targeted FTP accounts and inspect uploaded/downloaded directories if any login succeeded.
- Migrate legacy FTP services to SFTP or FTPS behind VPN/firewall allowlists.

## Common false positives
- Automated batch ETL scripts or legacy backup clients retrying expired FTP passwords on a tight cron schedule.
- Vulnerability scanners probing `Dst Port` 21 for anonymous FTP access or banner versions.

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://attack.mitre.org/techniques/T1110/
- https://owasp.org/www-community/controls/Blocking_Brute_Force_Attacks
