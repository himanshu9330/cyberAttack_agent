"""Dynamic MITRE ATT&CK mapping built from class names in config.json."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from sentinelai.schemas import MitreTag

logger = logging.getLogger(__name__)


def normalize_class_name(name: str) -> str:
    """Lowercase and strip punctuation/extra whitespace for rule-based MITRE matching."""
    return re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()


def map_class_to_mitre(class_name: str) -> MitreTag | None:
    """Map an attack class name from config.json to a MitreTag using pattern rules.

    Note: All technique IDs carry TODO verification against attack.mitre.org.
    Returns None for benign traffic or unmapped classes (with a warning for the latter).
    """
    norm = normalize_class_name(class_name)
    if not norm or norm == "benign" or norm == "unknown":
        return None

    # DDoS / volumetric floods -> T1498 (# TODO: verify against attack.mitre.org)
    if "ddos" in norm or "hoic" in norm or "loic" in norm:
        return MitreTag(
            tactic="Impact",
            technique_id="T1498",  # TODO: verify against attack.mitre.org
            technique_name="Network Denial of Service",
        )

    # HTTP / application-layer DoS -> T1499 (# TODO: verify against attack.mitre.org)
    if "dos" in norm or any(k in norm for k in ("hulk", "goldeneye", "slowloris", "slowhttptest")):
        return MitreTag(
            tactic="Impact",
            technique_id="T1499",  # TODO: verify against attack.mitre.org
            technique_name="Endpoint Denial of Service",
        )

    # SQL injection, XSS (including "Brute Force -XSS"), Heartbleed -> T1190 (# TODO: verify against attack.mitre.org)
    if any(k in norm for k in ("sql", "xss", "heartbleed")):
        return MitreTag(
            tactic="Initial Access",
            technique_id="T1190",  # TODO: verify against attack.mitre.org
            technique_name="Exploit Public-Facing Application",
        )

    # FTP / SSH / Web brute force -> T1110 (# TODO: verify against attack.mitre.org)
    if "brute" in norm or "patator" in norm:
        return MitreTag(
            tactic="Credential Access",
            technique_id="T1110",  # TODO: verify against attack.mitre.org
            technique_name="Brute Force",
        )

    # Botnet C2 -> T1071 (# TODO: verify against attack.mitre.org)
    if "bot" in norm:
        return MitreTag(
            tactic="Command and Control",
            technique_id="T1071",  # TODO: verify against attack.mitre.org
            technique_name="Application Layer Protocol",
        )

    # Infiltration (including CICIDS-2018 spelling "Infilteration") -> Lateral Movement
    if "infilt" in norm:
        return MitreTag(
            tactic="Lateral Movement",
            technique_id="T1021",  # TODO: verify against attack.mitre.org
            technique_name="Remote Services",
        )

    # Port scan if present in other CICIDS variants -> T1046 (# TODO: verify against attack.mitre.org)
    if "portscan" in norm or "port scan" in norm:
        return MitreTag(
            tactic="Discovery",
            technique_id="T1046",  # TODO: verify against attack.mitre.org
            technique_name="Network Service Discovery",
        )

    logger.warning("No MITRE ATT&CK rule matched attack class %r; leaving unmapped", class_name)
    return None


def build_mitre_map(
    class_names: Sequence[str],
    *,
    benign_class_id: int | None = None,
) -> dict[str, MitreTag | None]:
    """Build {class_name: MitreTag | None} dynamically from config.json class names."""
    mapping: dict[str, MitreTag | None] = {}
    for idx, class_name in enumerate(class_names):
        if benign_class_id is not None and idx == benign_class_id:
            mapping[str(class_name)] = None
        else:
            mapping[str(class_name)] = map_class_to_mitre(str(class_name))
    return mapping
