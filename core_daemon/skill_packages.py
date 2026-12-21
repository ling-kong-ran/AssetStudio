"""Signed skill packages: Ed25519 signing/verification, semver compatibility, roll-out bucketing, and tool-call checks."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

PACKAGE_PURPOSE = "skill_package"
SIGNING_DOMAIN = b"assetstudio-skill-pkg-v1\n"
MAX_SKILL_FILE_LINES = 150
MAX_PACKAGE_FILES = 64
MAX_PACKAGE_BYTES = 1024 * 1024  # 1 MiB total text across one skill package

SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
FILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.md$")
SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:[-+][A-Za-z0-9._-]+)?$")

# Matches tool(action="foo") or tool(action='foo') across all 11 MCP tools (same contract as tests).
TOOL_CALL_RE = re.compile(
    r"\b(studio_info|assets|model_3d|motion|character_assembly|vfx|sfx|ui|scene|frame_notes|provider_browser)"
    r"\(\s*action\s*=\s*['\"]([a-z0-9_]+)['\"]",
)

_CACHED_APP_VERSION: str | None = None
_CACHED_VALID_ACTIONS: dict[str, frozenset[str]] | None = None


class PackageError(ValueError):
    """Structured skill package verification error with a stable machine code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def app_version() -> str:
    """Return this app's semantic version (`ASSET_STUDIO_APP_VERSION` override or `package.json`)."""
    override = (os.getenv("ASSET_STUDIO_APP_VERSION") or "").strip()
    if override:
        return override
    global _CACHED_APP_VERSION
    if _CACHED_APP_VERSION is None:
        pkg = Path(__file__).resolve().parent.parent / "package.json"
        try:
            data = json.loads(pkg.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PackageError("INVALID_APP_VERSION", f"Failed to read app version from {pkg}: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("version"), str) or not data["version"].strip():
            raise PackageError("INVALID_APP_VERSION", f"Missing or invalid version in {pkg}")
        _CACHED_APP_VERSION = data["version"].strip()
    return _CACHED_APP_VERSION


def parse_semver(raw: str) -> tuple[int, int, int]:
    m = SEMVER_RE.fullmatch(str(raw or "").strip())
    if not m:
        raise PackageError("INVALID_VERSION", f"Invalid semantic version: {raw!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def is_app_compatible(current: str, min_ver: str | None, max_ver: str | None) -> bool:
    cur = parse_semver(current)
    if min_ver:
        if cur < parse_semver(min_ver):
            return False
    if max_ver:
        if cur > parse_semver(max_ver):
            return False
    return True


def rollout_bucket(installation_id: str, skill: str, version: int) -> int:
    """Deterministic bucket in [0, 99] for staged roll-out from an anonymous installation id."""
    digest = hashlib.sha256(f"{installation_id}:{skill}:{int(version)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 100


def in_rollout(installation_id: str, skill: str, version: int, rollout_pct: int) -> bool:
    pct = max(0, min(100, int(rollout_pct)))
    if pct <= 0:
        return False
    if pct >= 100:
        return True
    if not installation_id:
        return False
    return rollout_bucket(installation_id, skill, version) < pct


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def build_manifest(
    *,
    skill: str,
    version: int,
    files: dict[str, str],
    min_app_version: str = "0.1.0",
    max_app_version: str = "99.99.99",
    published_at: int,
    notes: str = "",
) -> dict[str, Any]:
    if not SKILL_NAME_RE.fullmatch(skill):
        raise PackageError("INVALID_SKILL_NAME", f"Invalid skill name: {skill!r}")
    if type(version) is not int or version < 2:
        raise PackageError("INVALID_PACKAGE_VERSION", "Package version must be an integer >= 2")
    parse_semver(min_app_version)
    parse_semver(max_app_version)
    if parse_semver(min_app_version) > parse_semver(max_app_version):
        raise PackageError("INVALID_VERSION_RANGE", "minAppVersion cannot exceed maxAppVersion")
    if not isinstance(files, dict) or not files or len(files) > MAX_PACKAGE_FILES:
        raise PackageError("INVALID_FILES", "Skill package must include between 1 and 64 markdown files")
    if "SKILL.md" not in files:
        raise PackageError("MISSING_SKILL_MD", "Skill package must include SKILL.md")
    total_bytes = 0
    hashes: dict[str, str] = {}
    for fname, content in sorted(files.items()):
        if not isinstance(fname, str) or not FILE_NAME_RE.fullmatch(fname):
            raise PackageError("INVALID_FILENAME", f"Invalid file name in skill package: {fname!r}")
        if not isinstance(content, str):
            raise PackageError("INVALID_FILE_CONTENT", f"File {fname!r} must be UTF-8 text")
        raw_bytes = content.encode("utf-8")
        total_bytes += len(raw_bytes)
        if total_bytes > MAX_PACKAGE_BYTES:
            raise PackageError("PACKAGE_TOO_LARGE", "Skill package exceeds 1 MiB limit")
        if len(content.splitlines()) > MAX_SKILL_FILE_LINES:
            raise PackageError("FILE_TOO_LONG", f"{fname} exceeds {MAX_SKILL_FILE_LINES} lines")
        hashes[fname] = hashlib.sha256(raw_bytes).hexdigest()
    return {
        "purpose": PACKAGE_PURPOSE,
        "v": 1,
        "skill": skill,
        "version": version,
        "minAppVersion": min_app_version,
        "maxAppVersion": max_app_version,
        "files": hashes,
        "publishedAt": int(published_at),
        "notes": str(notes or "").strip()[:400],
    }


def sign_manifest(manifest: dict[str, Any], *, kid: str, private_key_bytes: bytes) -> dict[str, Any]:
    body = canonical_json(manifest)
    sig = Ed25519PrivateKey.from_private_bytes(private_key_bytes).sign(SIGNING_DOMAIN + body.encode("utf-8"))
    return {
        "v": 1,
        "purpose": PACKAGE_PURPOSE,
        "kid": kid,
        "payload": body,
        "sig": base64.b64encode(sig).decode("ascii"),
    }


def live_mcp_actions() -> dict[str, frozenset[str]]:
    """Inspect the live compact MCP schema once and cache `{tool_name: frozenset(valid_actions)}`."""
    global _CACHED_VALID_ACTIONS
    if _CACHED_VALID_ACTIONS is None:
        import asyncio
        import tempfile
        from .mcp_compact import create_compact_mcp
        from .store import Store

        with tempfile.TemporaryDirectory(prefix="as-skill-schema-") as td:
            server = create_compact_mcp(Store(Path(td)))
            # Run in a fresh event loop even if caller already has one running in this thread.
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                tools = asyncio.run(server.list_tools())
            else:
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    tools = pool.submit(lambda: asyncio.run(server.list_tools())).result()
        _CACHED_VALID_ACTIONS = {
            t.name: frozenset(t.inputSchema["properties"]["action"]["enum"])
            for t in tools
            if isinstance(t.inputSchema, dict) and "action" in (t.inputSchema.get("properties") or {})
        }
    return _CACHED_VALID_ACTIONS


def validate_skill_tool_calls(
    files: dict[str, str],
    valid_actions: dict[str, frozenset[str]] | None = None,
) -> list[str]:
    """Verify every `tool(action='...')` call mentioned in `files` exists in this app's MCP schema.

    Returns a list of offending call strings (empty when valid).
    """
    actions = valid_actions if valid_actions is not None else live_mcp_actions()
    invalid: list[str] = []
    for fname, content in sorted(files.items()):
        for tool_name, action in TOOL_CALL_RE.findall(content):
            if tool_name not in actions or action not in actions[tool_name]:
                invalid.append(f"{fname}: {tool_name}(action={action!r})")
    return invalid


def verify_signed_package(
    envelope: Any,
    files: Any,
    public_keys: dict[str, bytes],
    *,
    current_app_version: str | None = None,
    valid_actions: dict[str, frozenset[str]] | None = None,
) -> dict[str, Any]:
    """Verify signature, purpose, app version compatibility, file hashes, and MCP tool calls.

    Returns the parsed manifest dict on success, or raises `PackageError`.
    """
    if not isinstance(envelope, dict):
        raise PackageError("INVALID_FORMAT", "Package envelope must be an object")
    if envelope.get("v") != 1 or envelope.get("purpose") != PACKAGE_PURPOSE:
        raise PackageError("WRONG_PURPOSE", "Package purpose is not skill_package")
    payload = envelope.get("payload")
    sig_b64 = envelope.get("sig")
    kid = str(envelope.get("kid") or "")
    if not isinstance(payload, str) or not isinstance(sig_b64, str) or not kid:
        raise PackageError("INVALID_FORMAT", "Missing kid, payload, or signature")
    pub_bytes = public_keys.get(kid)
    if pub_bytes is None:
        raise PackageError("UNKNOWN_KEY", f"Signing key {kid!r} is not pinned")
    try:
        sig = base64.b64decode(sig_b64.encode("ascii"), validate=True)
        Ed25519PublicKey.from_public_bytes(pub_bytes).verify(sig, SIGNING_DOMAIN + payload.encode("utf-8"))
        manifest = json.loads(payload)
    except (InvalidSignature, ValueError, TypeError) as exc:
        raise PackageError("BAD_SIGNATURE", "Skill package signature verification failed") from exc

    if not isinstance(manifest, dict) or manifest.get("purpose") != PACKAGE_PURPOSE or manifest.get("v") != 1:
        raise PackageError("INVALID_MANIFEST", "Invalid skill package manifest")
    skill = str(manifest.get("skill") or "")
    version = manifest.get("version")
    if not SKILL_NAME_RE.fullmatch(skill) or type(version) is not int or version < 2:
        raise PackageError("INVALID_MANIFEST", "Invalid skill name or version in manifest")

    min_v = str(manifest.get("minAppVersion") or "")
    max_v = str(manifest.get("maxAppVersion") or "")
    cur_v = current_app_version or app_version()
    if not is_app_compatible(cur_v, min_v, max_v):
        raise PackageError(
            "INCOMPATIBLE_APP_VERSION",
            f"Skill package requires app version {min_v}..{max_v} (this app is {cur_v})",
        )

    expected_files = manifest.get("files")
    if not isinstance(expected_files, dict) or not expected_files or "SKILL.md" not in expected_files:
        raise PackageError("INVALID_MANIFEST", "Manifest files map is missing SKILL.md")
    if not isinstance(files, dict) or set(files.keys()) != set(expected_files.keys()):
        raise PackageError("FILE_MISMATCH", "Downloaded file set does not match signed manifest")

    total_bytes = 0
    for fname, expected_hash in expected_files.items():
        if not FILE_NAME_RE.fullmatch(fname):
            raise PackageError("INVALID_FILENAME", f"Unsafe file name: {fname!r}")
        content = files.get(fname)
        if not isinstance(content, str):
            raise PackageError("INVALID_FILE_CONTENT", f"File {fname!r} is not text")
        raw = content.encode("utf-8")
        total_bytes += len(raw)
        if total_bytes > MAX_PACKAGE_BYTES:
            raise PackageError("PACKAGE_TOO_LARGE", "Skill package exceeds 1 MiB limit")
        if len(content.splitlines()) > MAX_SKILL_FILE_LINES:
            raise PackageError("FILE_TOO_LONG", f"{fname} exceeds {MAX_SKILL_FILE_LINES} lines")
        actual_hash = hashlib.sha256(raw).hexdigest()
        if actual_hash != expected_hash:
            raise PackageError("TAMPERED_FILE", f"Hash mismatch for {fname}")

    bad_calls = validate_skill_tool_calls(files, valid_actions=valid_actions)
    if bad_calls:
        raise PackageError(
            "UNKNOWN_TOOL_CALL",
            "Skill references unsupported tool call(s): " + ", ".join(bad_calls[:5]),
        )

    return manifest
