"""Write core_daemon/data/cloud_public_key.json for a client build: the cloud URL and the licence keys it pins.

    python scripts/write_cloud_client_config.py --from-env       # packaging (build/package.mjs, the Release workflow)
    python scripts/write_cloud_client_config.py --cloud-url https://cloud.example.com              # local development
    python scripts/write_cloud_client_config.py --cloud-url https://cloud.example.com --keys-file keys.json

--from-env reads ASSET_STUDIO_CLOUD_URL and, when set, ASSET_STUDIO_LICENCE_KEYS (the JSON the Keys screen of the
operator console shows, {"keys": [{"kid", "publicKey"}]}); these are GitHub repository variables in the Release
workflow. It always removes an earlier file first, so a stale local config cannot leak into a build; without the URL
it writes nothing and says so (build/package.mjs refuses to build a release installer from such a backend).
Without keys the public keys are fetched from <cloud-url>/cloud/licence/keys. Included: the signing key, a prepared
next key, and keys retired less than 14 days ago (their licences are still valid). build/core.spec bundles the file
when it exists.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import urlopen

TARGET = Path(__file__).resolve().parents[1] / "core_daemon" / "data" / "cloud_public_key.json"


def check_url(url: str) -> str:
    url = url.strip().rstrip("/")
    parts = urlsplit(url)
    local = parts.hostname in ("127.0.0.1", "localhost", "::1")
    if not parts.hostname or parts.username or parts.password or parts.query or parts.fragment or \
            not (parts.scheme == "https" or (parts.scheme == "http" and local)):
        raise SystemExit(f"The cloud URL must use https (http only for localhost): {url!r}")
    return url


def fetch_keys(url: str) -> dict[str, Any]:
    with urlopen(url + "/cloud/licence/keys", timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def pinned_keys(data: Any) -> list[dict[str, str]]:
    keys = []
    horizon = time.time() - 14 * 86400  # licences signed by a retired key stay valid this long
    for key in (data.get("keys") if isinstance(data, dict) else None) or []:
        if key.get("state", "active") == "retired" and (key.get("retiredAt") or 0) <= horizon:
            continue
        try:
            raw = base64.b64decode(key["publicKey"], validate=True)
        except (KeyError, TypeError, ValueError) as exc:
            raise SystemExit(f"key {key.get('kid')} has no valid base64 publicKey") from exc
        if len(raw) != 32 or not key.get("kid"):
            raise SystemExit(f"key {key.get('kid')} is not a 32-byte Ed25519 public key with a kid")
        keys.append({"kid": str(key["kid"]), "publicKey": key["publicKey"]})
    if not keys:
        raise SystemExit("no licence key found")
    return keys


def fetch_skill_keys(url: str) -> dict[str, Any]:
    with urlopen(url + "/cloud/skills/keys", timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def write(out: Path, url: str, keys: list[dict[str, str]], skill_keys: list[dict[str, str]] | None = None) -> None:
    doc: dict[str, Any] = {"cloudUrl": url, "keys": keys}
    if skill_keys:
        doc["skillKeys"] = skill_keys
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: cloud {url}, pinned key(s) {', '.join(k['kid'] for k in keys)}")


def from_env(out: Path) -> int:
    out.unlink(missing_ok=True)
    raw_url = os.getenv("ASSET_STUDIO_CLOUD_URL", "").strip()
    if not raw_url:
        print("No cloud configured: ASSET_STUDIO_CLOUD_URL is not set, so this build cannot log in or fetch presets "
              "(fine for the frozen self-test; a release installer requires it).")
        return 0
    url = check_url(raw_url)
    raw_keys = os.getenv("ASSET_STUDIO_LICENCE_KEYS", "").strip()
    if raw_keys:
        try:
            data = json.loads(raw_keys)
        except ValueError as exc:
            raise SystemExit(f"ASSET_STUDIO_LICENCE_KEYS is not JSON: {exc}") from exc
        source = "ASSET_STUDIO_LICENCE_KEYS"
    else:
        data = fetch_keys(url)
        source = url + "/cloud/licence/keys"
    print(f"licence keys from {source}")
    raw_skill_keys = os.getenv("ASSET_STUDIO_SKILL_KEYS", "").strip()
    if raw_skill_keys:
        try:
            sk_data = json.loads(raw_skill_keys)
        except ValueError as exc:
            raise SystemExit(f"ASSET_STUDIO_SKILL_KEYS is not JSON: {exc}") from exc
    else:
        sk_data = None if raw_keys else fetch_skill_keys(url)
    sk_pinned = pinned_keys(sk_data) if sk_data and sk_data.get("keys") else None
    write(out, url, pinned_keys(data), skill_keys=sk_pinned)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from-env", action="store_true", help="read ASSET_STUDIO_CLOUD_URL and ASSET_STUDIO_LICENCE_KEYS")
    parser.add_argument("--cloud-url")
    parser.add_argument("--keys-file", type=Path, help="JSON with {keys: [{kid, publicKey}]} instead of fetching")
    parser.add_argument("--out", type=Path, default=TARGET)
    args = parser.parse_args(argv)
    if args.from_env:
        return from_env(args.out)
    if not args.cloud_url:
        parser.error("give --cloud-url, or --from-env")
    url = check_url(args.cloud_url)
    data = json.loads(args.keys_file.read_text(encoding="utf-8")) if args.keys_file else fetch_keys(url)
    sk_data = None if args.keys_file else fetch_skill_keys(url)
    sk_pinned = pinned_keys(sk_data) if sk_data and sk_data.get("keys") else None
    write(args.out, url, pinned_keys(data), skill_keys=sk_pinned)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
