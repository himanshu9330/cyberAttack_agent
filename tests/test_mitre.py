"""Unit tests for dynamic MITRE ATT&CK mapping against config.json classes."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from sentinelai.decision.mitre import build_mitre_map, map_class_to_mitre


def test_all_config_classes_map_or_are_explicitly_benign(caplog) -> None:
    cfg = json.loads(Path("ids_production_model (1)/config.json").read_text(encoding="utf-8"))
    class_names = cfg["classes"]
    benign_id = cfg["benign_id"]

    with caplog.at_level(logging.WARNING):
        mitre_map = build_mitre_map(class_names, benign_class_id=benign_id)

    assert len(mitre_map) == len(class_names)
    assert mitre_map[class_names[benign_id]] is None

    for idx, cls_name in enumerate(class_names):
        if idx == benign_id:
            continue
        assert mitre_map[cls_name] is not None, f"Unmapped class in config.json: {cls_name}"

    assert not caplog.records


def test_mitre_pattern_rules_and_unmapped_warning(caplog) -> None:
    assert map_class_to_mitre("Benign") is None
    assert map_class_to_mitre("DDOS attack-HOIC").technique_id == "T1498"
    assert map_class_to_mitre("DoS attacks-Hulk").technique_id == "T1499"
    assert map_class_to_mitre("DoS attacks-GoldenEye").technique_id == "T1499"
    assert map_class_to_mitre("FTP-BruteForce").technique_id == "T1110"
    assert map_class_to_mitre("SSH-Bruteforce").technique_id == "T1110"
    assert map_class_to_mitre("Brute Force -Web").technique_id == "T1110"
    assert map_class_to_mitre("SQL Injection").technique_id == "T1190"
    assert map_class_to_mitre("Brute Force -XSS").technique_id == "T1190"
    assert map_class_to_mitre("Bot").technique_id == "T1071"
    infilt = map_class_to_mitre("Infilteration")
    assert infilt is not None and infilt.tactic == "Lateral Movement"

    with caplog.at_level(logging.WARNING):
        unmapped = map_class_to_mitre("BrandNewZeroDayFamily")
    assert unmapped is None
    assert any("BrandNewZeroDayFamily" in rec.message for rec in caplog.records)
