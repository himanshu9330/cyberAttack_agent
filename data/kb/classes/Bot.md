---
class: "Bot"
mitre_ids: ["T1071"]
sources:
  - "https://www.unb.ca/cic/datasets/ids-2018.html"
  - "https://attack.mitre.org/techniques/T1071/"
retrieved: "2026-12-06"
reviewed: false
---

# Bot

## Summary
In the CSE-CIC-IDS2018 dataset, the `Bot` class represents compromised endpoints executing automated botnet Command-and-Control (C2) communication—such as Zeus or Ares-style agents polling an external controller for instructions. Unlike noisy denial-of-service floods, bot traffic intentionally blends into routine web or TCP sessions to maintain persistence and await tasking, staging payloads, or data exfiltration commands.

## How it appears in flow features
Among the 20 selected features used by SentinelAI-X v2, `Bot` flows typically exhibit small, repetitive packet-length distributions (`Pkt Len Mean`, `Pkt Len Std`, `Pkt Len Var`, `Pkt Len Max`) across standard destination ports (`Dst Port` such as 80, 443, or 8080). Forward and backward segment averages (`Fwd Seg Size Avg`, `Bwd Seg Size Avg`) and mean packet sizes (`Fwd Pkt Len Mean`, `Bwd Pkt Len Mean`) often cluster tightly because automated beacons and heartbeat acknowledgments exchange fixed-structure messages. Total subflow byte counters (`TotLen Fwd Pkts`, `Subflow Fwd Byts`, `TotLen Bwd Pkts`, `Subflow Bwd Byts`) remain modest per session, while `Init Fwd Win Byts`, `Init Bwd Win Byts`, and `Fwd Header Len` reflect consistent client-agent TCP stack behavior across repeated connections.

## MITRE technique
- [T1071: Application Layer Protocol](../mitre/T1071.md) (Command and Control)

## Triage questions for an analyst
- Does the internal source IP repeatedly contact an external IP or newly registered domain on a steady interval?
- Which local process on the originating host owns the socket matching `Dst Port` and timestamp?
- Do `get_history` and `ip_reputation` tools indicate prior suspicious outbound alerts or external C2 infrastructure?
- Are `Fwd Pkt Len Std` and `Pkt Len Var` unusually uniform compared with normal interactive browsing from the same host?

## Containment steps
- Verify host telemetry in EDR/proxy logs; if C2 activity is corroborated, propose `isolate_host` for the internal endpoint (`dry_run=true` until human approval).
- Block verified external C2 destination IPs/domains at the egress firewall and DNS resolver.
- Collect volatile memory and scheduled-task/persistence artifacts from the compromised host before remediation.
- Continue `monitor` logging across peer hosts in the same subnet for signs of lateral spread.

## Common false positives
- Legitimate telemetry agents, antivirus signature updaters, monitoring heartbeats, and SaaS desktop sync clients that emit periodic small HTTPS flows (`Pkt Len Mean`, `Init Fwd Win Byts`).
- Automated CI/CD health checks or API polling scripts targeting internal or vendor endpoints.

## Sources
- https://www.unb.ca/cic/datasets/ids-2018.html
- https://attack.mitre.org/techniques/T1071/
