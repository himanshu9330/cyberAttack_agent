---
class: "SSH-Bruteforce"
mitre_ids: ["T1110"]
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://attack.mitre.org/techniques/T1110/"
  - "https://owasp.org/www-community/controls/Blocking_Brute_Force_Attacks"
retrieved: "2026-12-06"
reviewed: false
---

# SSH-Bruteforce

## Summary
`SSH-Bruteforce` in CSE-CIC-IDS2018 represents automated credential-guessing attacks targeting Secure Shell (`Dst Port` 22) using dictionary tools such as Patator. Attackers repeatedly initiate encrypted SSH key-exchange and authentication handshakes across consecutive short flows in an attempt to discover weak passwords and gain remote shell access.

## How it appears in flow features
Within SentinelAI-X v2's 20 selected features, `SSH-Bruteforce` forms a highly uniform, encrypted handshake fingerprint on `Dst Port` 22. Because failed SSH password attempts terminate immediately after banner exchange, Diffie-Hellman key exchange, and a few encrypted auth packets, forward metrics (`TotLen Fwd Pkts`, `Subflow Fwd Byts`, `Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `Fwd Pkt Len Std`, `Fwd Seg Size Avg`, `Fwd Header Len`) and backward metrics (`TotLen Bwd Pkts`, `Subflow Bwd Byts`, `Bwd Pkt Len Max`, `Bwd Pkt Len Mean`, `Bwd Pkt Len Std`, `Bwd Seg Size Avg`) stay tightly clustered across every failed attempt. `Pkt Len Max`, `Pkt Len Mean`, `Pkt Len Std`, `Pkt Len Var`, `Init Fwd Win Byts`, and `Init Bwd Win Byts` remain nearly identical across rapid back-to-back flows from the same `Source IP`.

## MITRE technique
- [T1110: Brute Force](../mitre/T1110.md) (Credential Access)

## Triage questions for an analyst
- Do host `/var/log/auth.log` or `sshd` journal entries record `Failed password` or `Invalid user` bursts from `Source IP`?
- Did any flow from that IP show higher `TotLen Fwd Pkts` or `TotLen Bwd Pkts` indicating an interactive shell opened after authentication succeeded?
- Why is `Dst Port` 22 reachable from untrusted networks rather than restricted to a bastion/VPN?
- Does `ip_reputation` or `get_history` show persistent SSH scanning from this source?

## Containment steps
- Enforce `rate_limit` / `fail2ban` on SSH (`Dst Port` 22) and propose `block_ip` for confirmed external brute-force sources (`dry_run=true` awaiting human approval).
- Disable password-based SSH authentication (`PasswordAuthentication no`), require SSH keys + MFA, and restrict port 22 to jump hosts/VPNs.
- Inspect host logins and authorized keys if any session succeeded.

## Common false positives
- Automated configuration-management tools (Ansible, Terraform, Salt) or Git-over-SSH CI runners opening frequent short SSH sessions to `Dst Port` 22.
- Administrators or monitoring scripts probing SSH availability or running automated key-based checks with mismatched keys.

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://attack.mitre.org/techniques/T1110/
- https://owasp.org/www-community/controls/Blocking_Brute_Force_Attacks
