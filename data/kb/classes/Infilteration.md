---
class: "Infilteration"
mitre_ids: ["T1021"]
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://attack.mitre.org/techniques/T1021/"
retrieved: "2026-12-06"
reviewed: false
---

# Infilteration

## Summary
In CSE-CIC-IDS2018, `Infilteration` (preserving the dataset's original spelling) captures post-compromise internal infiltration and lateral movement from an initially infected workstation. After an internal victim executes a malicious payload (such as a Trojanized document), the host probes internal subnets and leverages remote services or internal scanning to pivot across the LAN.

## How it appears in flow features
Across SentinelAI-X v2's 20 selected features, `Infilteration` manifests as anomalous east-west or internal reconnaissance traffic rather than external perimeter floods. Flows span diverse internal `Dst Port` targets (administrative ports such as 22, 135, 139, 445, 3389, or varied ephemeral ports) with unusual packet-length spreads (`Pkt Len Max`, `Pkt Len Mean`, `Pkt Len Std`, `Pkt Len Var`). Failed connection probes or small administrative handshakes yield low `TotLen Bwd Pkts`, `Subflow Bwd Byts`, `Bwd Pkt Len Max`, `Bwd Pkt Len Mean`, `Bwd Pkt Len Std`, and `Bwd Seg Size Avg`, contrasted with `Fwd Header Len`, `TotLen Fwd Pkts`, `Subflow Fwd Byts`, `Fwd Pkt Len Max`, `Fwd Pkt Len Mean`, `Fwd Pkt Len Std`, `Fwd Seg Size Avg`, `Init Fwd Win Byts`, and `Init Bwd Win Byts` from scanning or remote-service clients.

## MITRE technique
- [T1021: Remote Services](../mitre/T1021.md) (Lateral Movement)

## Triage questions for an analyst
- Is the `Source IP` an internal workstation suddenly contacting multiple internal servers on SMB (445), RDP (3389), or SSH (22)?
- Do EDR/endpoint logs show suspicious child processes, PowerShell execution, or recent phishing attachment opens on that host?
- Does `get_history` reveal an earlier `Bot` or `SUSPICIOUS_ANOMALY` alert on the same internal IP?
- Are administrative remote-service logins from this workstation authorized for the logged-in user?

## Containment steps
- Corroborate with host EDR; if unauthorized internal pivoting is confirmed, propose `isolate_host` for the originating internal endpoint (`dry_run=true` awaiting human approval).
- Restrict east-west administrative ports (`Dst Port` 22, 445, 3389) via host firewalls and network segmentation.
- Revoke and rotate credentials used on the source workstation and audit destination servers for lateral persistence.

## Common false positives
- Authorized IT inventory discovery, endpoint patch-management tools, or SCCM/Ansible runs scanning internal workstations.
- Internal vulnerability scanners (Nessus/OpenVAS) sweeping internal subnets across multiple `Dst Port` targets.

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://attack.mitre.org/techniques/T1021/
