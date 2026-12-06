"""Download official MITRE ATT&CK Enterprise STIX bundle into data/cache/."""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx

ENTERPRISE_ATTACK_URL = (
    "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/"
    "enterprise-attack/enterprise-attack.json"
)
DEFAULT_CACHE_PATH = Path("data/cache/enterprise-attack.json")


def fetch_enterprise_attack(
    dest: Path = DEFAULT_CACHE_PATH,
    *,
    url: str = ENTERPRISE_ATTACK_URL,
    force: bool = False,
) -> Path:
    """Download enterprise-attack.json into `dest` unless already cached."""
    if dest.is_file() and not force:
        print(f"Using cached ATT&CK bundle: {dest} ({dest.stat().st_size} bytes)")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".json.tmp")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as handle:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                handle.write(chunk)
    tmp_path.replace(dest)
    print(f"Downloaded ATT&CK bundle to {dest} ({dest.stat().st_size} bytes)")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch MITRE ATT&CK enterprise-attack.json")
    parser.add_argument("--dest", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    fetch_enterprise_attack(args.dest, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
