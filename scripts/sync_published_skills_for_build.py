"""Fetch and cryptographically verify full-rollout published skills for desktop installer builds.

Called from `build/package.mjs` (`freezeCore`) after `write_cloud_client_config.py`.
Reads `cloudUrl` and pinned Ed25519 `skillKeys` from `cloud_public_key.json`, queries
`<cloudUrl>/cloud/skills/index?appVersion=<version>` without an `installId` (so only skills
explicitly reviewed and rolled out to 100% are eligible), verifies each downloaded package's
Ed25519 signature, SHA-256 digests, and tool-call references via `core_daemon.skill_packages`,
and writes each into `.cache/published-presets/skill/<skill>/`, laid out like the skill it replaces in the installer
(`core_daemon/presets/bundled/skill/<skill>/`): the published chapters, and the repository's `meta.json` with the published
version. `build/core.spec` packs that folder instead. The git working tree is never modified.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core_daemon import agent_skills, skill_packages  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "core_daemon" / "data" / "cloud_public_key.json"
DEFAULT_OUT = REPO_ROOT / ".cache" / "published-presets" / agent_skills.FAMILY


def _http_get_json(url: str, *, retries: int = 3, timeout: float = 15.0) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            with urlopen(url, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError(f"Expected JSON object from {url}")
                return data
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _decode_pinned_skill_keys(cfg: dict[str, Any]) -> dict[str, bytes]:
    raw_keys = cfg.get("skillKeys")
    if not isinstance(raw_keys, list):
        return {}
    out: dict[str, bytes] = {}
    for item in raw_keys:
        if not isinstance(item, dict):
            continue
        kid = str(item.get("kid") or "").strip()
        pub_b64 = str(item.get("publicKey") or "").strip()
        if not kid or not pub_b64:
            continue
        raw = base64.b64decode(pub_b64, validate=True)
        if len(raw) != 32:
            raise ValueError(f"Invalid Ed25519 key length for {kid}")
        out[kid] = raw
    return out


def sync_published_skills(
    *,
    config_path: Path,
    out_dir: Path,
    app_version: str | None = None,
    fetcher=_http_get_json,
    valid_actions: dict[str, frozenset[str]] | None = None,
) -> dict[str, Any]:
    """Always clear `out_dir` first, then populate with verified published skills (if any). `notShipped` in the result
    names the published skills this app has no folder for: they are left out of the installer."""
    if out_dir.exists():
        shutil.rmtree(out_dir)

    if not config_path.is_file():
        return {"synced": {}, "skipped": "no_cloud_config"}

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    cloud_url = str(cfg.get("cloudUrl") or "").strip().rstrip("/")
    if not cloud_url:
        return {"synced": {}, "skipped": "no_cloud_url"}

    pub_keys = _decode_pinned_skill_keys(cfg)
    if not pub_keys:
        return {"synced": {}, "skipped": "no_skill_keys"}

    cur_v = (app_version or skill_packages.app_version()).strip()
    query = urlencode({"appVersion": cur_v})
    # Empty installId ensures `in_rollout` only selects packages at 100% rollout.
    index_doc = fetcher(f"{cloud_url}/cloud/skills/index?{query}")
    offered = index_doc.get("skills")
    if not isinstance(offered, list) or not offered:
        return {"synced": {}, "appVersion": cur_v, "cloudUrl": cloud_url}

    synced: dict[str, int] = {}
    not_shipped: list[str] = []
    for item in offered:
        if not isinstance(item, dict):
            continue
        skill_id = str(item.get("skill") or "").strip()
        version = item.get("version")
        rollout_pct = item.get("rolloutPct")
        if not skill_packages.SKILL_NAME_RE.fullmatch(skill_id) or type(version) is not int or version < 2:
            continue
        if rollout_pct is not None and int(rollout_pct) < 100:
            continue
        if agent_skills.shipped(skill_id) is None:
            not_shipped.append(skill_id)
            continue
        pkg_doc = fetcher(f"{cloud_url}/cloud/skills/packages/{skill_id}/{version}")
        envelope = pkg_doc.get("package")
        files = pkg_doc.get("files")
        manifest = skill_packages.verify_signed_package(
            envelope,
            files,
            pub_keys,
            current_app_version=cur_v,
            valid_actions=valid_actions,
        )
        if manifest["skill"] != skill_id or int(manifest["version"]) != version:
            raise skill_packages.PackageError("MANIFEST_MISMATCH", f"Unexpected manifest for {skill_id} v{version}")
        if lacking := agent_skills.lacking_parts(skill_id, {Path(name).stem: text for name, text in files.items()}):
            # It would take the place of the repository's chapters, and the workflows of this app would stop without them.
            raise skill_packages.PackageError(
                "INCOMPLETE_SKILL", f"{skill_id} v{version} lacks {', '.join(lacking)}: publish a version with these parts before the build")

        target_dir = out_dir / skill_id
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in sorted(files.items()):
            (target_dir / fname).write_bytes(content.encode("utf-8"))
        meta = json.loads((agent_skills.skills_root() / skill_id / "meta.json").read_text(encoding="utf-8"))
        meta["meta"]["version"] = version
        (target_dir / "meta.json").write_bytes((json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        synced[skill_id] = version

    return {"synced": synced, "notShipped": not_shipped, "appVersion": cur_v, "cloudUrl": cloud_url}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bundle verified 100%-rollout cloud skills into installer builds.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--app-version", default=None)
    parser.add_argument(
        "--require",
        action="store_true",
        help="Fail build if cloud skill sync cannot reach the configured cloud server",
    )
    args = parser.parse_args(argv)

    if os.getenv("ASSET_STUDIO_SYNC_PUBLISHED_SKILLS", "1").strip() in ("0", "false", "False"):
        if args.out.exists():
            shutil.rmtree(args.out)
        print("sync_published_skills: disabled by ASSET_STUDIO_SYNC_PUBLISHED_SKILLS=0")
        return 0

    require = args.require or os.getenv("ASSET_STUDIO_REQUIRE_PUBLISHED_SKILLS", "").strip() in ("1", "true", "True")
    try:
        result = sync_published_skills(
            config_path=args.config,
            out_dir=args.out,
            app_version=args.app_version,
        )
    except skill_packages.PackageError as exc:
        print(f"sync_published_skills: published skill refused ({exc.code}): {exc.message}", file=sys.stderr)
        return 1
    except (URLError, TimeoutError, ConnectionError) as exc:
        if require:
            print(f"sync_published_skills: failed to fetch published skills: {exc}", file=sys.stderr)
            return 1
        print(f"sync_published_skills: warning: unable to fetch published skills ({exc}); using repo baseline", file=sys.stderr)
        return 0

    print(f"sync_published_skills: {json.dumps(result, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
