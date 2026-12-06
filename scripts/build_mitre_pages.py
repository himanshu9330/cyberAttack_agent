"""Generate data/kb/mitre/<ID>.md pages from official ATT&CK STIX data and our MITRE map."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sentinelai.decision.mitre import build_mitre_map

CONFIG_PATH = Path("ids_production_model (1)/config.json")
STIX_PATH = Path("data/cache/enterprise-attack.json")
OUT_DIR = Path("data/kb/mitre")


def _clean_stix_text(text: str) -> str:
    """Strip STIX markdown citations/links into clean plain prose."""
    cleaned = re.sub(r"\(Citation:[^)]+\)", "", text)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"</?code>", "`", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _summarize_sentences(text: str, max_sentences: int = 2) -> str:
    cleaned = _clean_stix_text(text)
    if not cleaned:
        return "See the official MITRE ATT&CK page for full technical details."
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return " ".join(parts[:max_sentences])


def _paraphrase_technique_summary(tid: str, stix_name: str, tactics: list[str], stix_desc: str) -> str:
    """Summarize the STIX description concisely in plain SOC language without long verbatim copy."""
    first_sent = _summarize_sentences(stix_desc, max_sentences=1)
    tactic_str = ", ".join(tactics) if tactics else "Enterprise"
    return (
        f"MITRE ATT&CK technique **{tid} ({stix_name})** falls under the **{tactic_str}** "
        f"tactic(s). In ATT&CK, this behavior involves: {first_sent}"
    )


def load_stix_index(stix_path: Path = STIX_PATH) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, str]]], dict[str, list[str]]]:
    """Parse enterprise-attack.json into technique, mitigation, and detection indexes."""
    if not stix_path.is_file():
        raise FileNotFoundError(
            f"ATT&CK STIX bundle missing at {stix_path}. Run scripts/fetch_mitre.py first."
        )

    bundle = json.loads(stix_path.read_text(encoding="utf-8"))
    objects = bundle.get("objects", [])
    by_id: dict[str, dict[str, Any]] = {obj["id"]: obj for obj in objects if "id" in obj}

    techniques: dict[str, dict[str, Any]] = {}
    mitigations_by_target: dict[str, list[dict[str, str]]] = {}
    detections_by_target: dict[str, list[str]] = {}

    for obj in objects:
        if obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        otype = obj.get("type")
        if otype == "attack-pattern":
            for ref in obj.get("external_references", []):
                if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
                    techniques[str(ref["external_id"])] = obj
                    break
        elif otype == "relationship":
            rtype = obj.get("relationship_type")
            src = by_id.get(obj.get("source_ref", ""), {})
            tgt = obj.get("target_ref", "")
            if src.get("revoked") or src.get("x_mitre_deprecated"):
                continue
            if rtype == "mitigates" and src.get("type") == "course-of-action":
                mitigations_by_target.setdefault(tgt, []).append(
                    {
                        "name": str(src.get("name", "Mitigation")),
                        "summary": _summarize_sentences(str(obj.get("description", "")), 1),
                    }
                )
            elif rtype == "detects":
                src_name = str(src.get("name", "")).strip()
                desc = _summarize_sentences(str(obj.get("description", "")), 1)
                note = f"{src_name}: {desc}" if src_name and desc else (src_name or desc)
                if note:
                    detections_by_target.setdefault(tgt, []).append(note)

    return techniques, mitigations_by_target, detections_by_target


def build_mitre_pages(
    *,
    config_path: Path = CONFIG_PATH,
    stix_path: Path = STIX_PATH,
    out_dir: Path = OUT_DIR,
) -> list[Path]:
    """Validate all MITRE IDs from config.json classes and write data/kb/mitre/<ID>.md."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    class_names = [str(c) for c in cfg["classes"]]
    benign_id = int(cfg["benign_id"])
    mitre_map = build_mitre_map(class_names, benign_class_id=benign_id)

    techniques, mitigations_by_target, detections_by_target = load_stix_index(stix_path)

    # Validate every mapped technique ID exists in the real ATT&CK STIX bundle (fail loudly).
    referenced_ids: dict[str, list[str]] = {}
    for cls_name, tag in mitre_map.items():
        if tag is None:
            continue
        if tag.technique_id not in techniques:
            raise ValueError(
                f"MITRE technique ID {tag.technique_id!r} mapped for class {cls_name!r} "
                f"does not exist in {stix_path}"
            )
        referenced_ids.setdefault(tag.technique_id, []).append(cls_name)

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for tid in sorted(referenced_ids):
        obj = techniques[tid]
        stix_id = str(obj["id"])
        stix_name = str(obj["name"])
        tactics = [
            p["phase_name"].replace("-", " ").title()
            for p in obj.get("kill_chain_phases", [])
            if p.get("kill_chain_name") == "mitre-attack"
        ]
        source_url = next(
            (
                str(r["url"])
                for r in obj.get("external_references", [])
                if r.get("source_name") == "mitre-attack" and r.get("url")
            ),
            f"https://attack.mitre.org/techniques/{tid}/",
        )
        desc = _paraphrase_technique_summary(tid, stix_name, tactics, str(obj.get("description", "")))
        mits = mitigations_by_target.get(stix_id, [])
        dets = detections_by_target.get(stix_id, [])
        if not dets and obj.get("x_mitre_detection"):
            dets = [_summarize_sentences(str(obj["x_mitre_detection"]), 2)]

        lines = [
            "---",
            f"technique_id: {tid}",
            f"technique_name: {stix_name}",
            f"tactics: {json.dumps(tactics)}",
            f"mapped_classes: {json.dumps(sorted(referenced_ids[tid]))}",
            f"sources: {json.dumps([source_url])}",
            "---",
            "",
            f"# {tid}: {stix_name}",
            "",
            "## Summary",
            desc,
            "",
            "## Mitigations",
        ]
        if mits:
            for m in mits:
                lines.append(f"- **{m['name']}**: {m['summary']}")
        else:
            lines.append("- Apply perimeter filtering and flow-rate controls per network policy.")

        lines.extend(["", "## Detection Notes"])
        if dets:
            for d in dets[:6]:
                lines.append(f"- {d}")
        else:
            lines.append(
                "- Monitor network flow telemetry (packet lengths, byte rates, destination ports, "
                "and connection symmetry) alongside host logs."
            )

        lines.extend(["", "## Source", f"- {source_url}", ""])

        out_path = out_dir / f"{tid}.md"
        out_path.write_text("\n".join(lines), encoding="utf-8")
        written.append(out_path)

    return written


def main() -> int:
    paths = build_mitre_pages()
    print(f"Generated {len(paths)} MITRE KB pages in {OUT_DIR}: {[p.name for p in paths]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
