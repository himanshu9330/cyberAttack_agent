"""Tests for Task 7: MITRE STIX pages, class KB pages, playbooks, and hybrid RAG ingestion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sentinelai.rag.ingest_kb import (
    DEFAULT_HF_CACHE_DIR,
    DEFAULT_KB_DIR,
    DEFAULT_MIN_EVIDENCE_SCORE,
    KnowledgeBaseIndex,
    parse_markdown_with_frontmatter,
)
from sentinelai.rag.retriever import HybridRetriever

CONFIG_PATH = Path("ids_production_model (1)/config.json")
STIX_PATH = Path("data/cache/enterprise-attack.json")
CLASSES_DIR = DEFAULT_KB_DIR / "classes"
MITRE_DIR = DEFAULT_KB_DIR / "mitre"

REQUIRED_CLASS_SECTIONS = (
    "## Summary",
    "## How it appears in flow features",
    "## MITRE technique",
    "## Triage questions for an analyst",
    "## Containment steps",
    "## Common false positives",
    "## Sources",
)


def _attack_classes_from_config() -> list[str]:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    benign_id = int(cfg["benign_id"])
    return [str(c) for idx, c in enumerate(cfg["classes"]) if idx != benign_id]


def test_every_config_class_has_kb_page_with_required_sections_and_sources() -> None:
    attack_classes = _attack_classes_from_config()
    assert len(attack_classes) == 14

    for cls_name in attack_classes:
        path = CLASSES_DIR / f"{cls_name}.md"
        assert path.is_file(), f"Missing KB class file: {path}"

        meta, body = parse_markdown_with_frontmatter(path)
        assert meta.get("class") == cls_name
        assert meta.get("reviewed") is False
        assert isinstance(meta.get("sources"), list) and len(meta["sources"]) >= 1
        assert all(str(u).startswith("https://") for u in meta["sources"])
        assert isinstance(meta.get("mitre_ids"), list) and len(meta["mitre_ids"]) >= 1

        body_words = len(body.split())
        assert 300 <= body_words <= 500, f"{path.name} has {body_words} body words (expected 300-500)"

        for heading in REQUIRED_CLASS_SECTIONS:
            assert heading in body, f"{path.name} missing section {heading}"

        for tid in meta["mitre_ids"]:
            assert (MITRE_DIR / f"{tid}.md").is_file(), f"Missing MITRE page for {tid}"
            assert f"../mitre/{tid}.md" in body


def test_all_mitre_ids_exist_in_official_stix_data() -> None:
    assert STIX_PATH.is_file(), "data/cache/enterprise-attack.json must exist (run fetch_mitre.py)"
    bundle = json.loads(STIX_PATH.read_text(encoding="utf-8"))
    valid_ids: set[str] = set()
    for obj in bundle["objects"]:
        if obj.get("type") == "attack-pattern" and not obj.get("revoked") and not obj.get("x_mitre_deprecated"):
            for ref in obj.get("external_references", []):
                if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
                    valid_ids.add(str(ref["external_id"]))

    for cls_name in _attack_classes_from_config():
        meta, _ = parse_markdown_with_frontmatter(CLASSES_DIR / f"{cls_name}.md")
        for tid in meta["mitre_ids"]:
            assert tid in valid_ids, f"MITRE ID {tid} not found in ATT&CK STIX data"

    for mitre_md in MITRE_DIR.glob("*.md"):
        meta, _ = parse_markdown_with_frontmatter(mitre_md)
        assert meta["technique_id"] in valid_ids
        assert isinstance(meta.get("sources"), list) and len(meta["sources"]) >= 1


def test_operational_guides_and_model_limitations_exist() -> None:
    for fname in ("soc_playbook.md", "false_positive_guide.md", "model_limitations.md"):
        path = DEFAULT_KB_DIR / fname
        assert path.is_file()
        meta, body = parse_markdown_with_frontmatter(path)
        assert isinstance(meta.get("sources"), list) and len(meta["sources"]) >= 1
        assert len(body) > 200

    lim_text = (DEFAULT_KB_DIR / "model_limitations.md").read_text(encoding="utf-8").lower()
    assert "random forest" in lim_text
    assert "autoencoder" in lim_text
    assert "suspicious_anomaly" in lim_text
    assert "lead" in lim_text
    assert "tunable" in lim_text


@pytest.fixture(scope="module")
def kb_index() -> KnowledgeBaseIndex:
    return KnowledgeBaseIndex.from_directory(DEFAULT_KB_DIR, hf_cache_dir=DEFAULT_HF_CACHE_DIR)


def test_slowloris_query_returns_slowloris_first_and_unrelated_scores_low(
    kb_index: KnowledgeBaseIndex,
) -> None:
    hits = kb_index.retrieve(
        "How does a Slowloris HTTP denial of service attack appear in flow features and how do I contain it?",
        k=5,
    )
    assert len(hits) >= 1
    assert hits[0].chunk.file == "classes/DoS attacks-Slowloris.md"
    assert hits[0].score > DEFAULT_MIN_EVIDENCE_SCORE
    assert len(hits[0].sources) >= 1

    # Class filter returns only matching class chunks.
    ssh_hits = kb_index.retrieve("credential guessing on port 22", class_name="SSH-Bruteforce", k=3)
    assert len(ssh_hits) >= 1
    assert all(h.chunk.class_name == "SSH-Bruteforce" for h in ssh_hits)

    # Unrelated query yields low cross-encoder scores, and HybridRetriever treats it as no evidence.
    unrelated_hits = kb_index.retrieve("banana smoothie recipe with chocolate syrup", k=5)
    assert len(unrelated_hits) >= 1
    assert all(h.score < DEFAULT_MIN_EVIDENCE_SCORE for h in unrelated_hits)

    agent_retriever = HybridRetriever(kb_dir=DEFAULT_KB_DIR, hf_cache_dir=DEFAULT_HF_CACHE_DIR)
    assert agent_retriever.retrieve("banana smoothie recipe with chocolate syrup", top_k=3) == []
