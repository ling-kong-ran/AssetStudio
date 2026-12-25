"""Signatures over content that comes from outside of the app: skill updates and paid workflows. One check for all of them.

An envelope is `{"v": 1, "purpose", "kid", "payload", "sig"}`. `payload` is a JSON text, `sig` the Ed25519 signature over the domain of
the purpose followed by that text, `kid` names the key. A list of public keys is `[{"kid", "publicKey"}]`, the key as base64."""

from __future__ import annotations

import base64
import json
from typing import Any, Mapping

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


class PackageError(ValueError):
    """Why signed content is refused, with a stable machine code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def canonical_json(obj: Mapping[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def public_keys(rows: Any) -> dict[str, bytes]:
    """The keys of a list by `kid`. One wrong row refuses the whole list, with a ValueError that names it."""
    if not isinstance(rows, list):
        raise ValueError("the keys must be a JSON list")
    found: dict[str, bytes] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("kid"), str) or not row["kid"] or not isinstance(row.get("publicKey"), str):
            raise ValueError("a key needs a kid and a publicKey")
        try:
            raw = base64.b64decode(row["publicKey"], validate=True)
        except ValueError as exc:
            raise ValueError(f"the publicKey of {row['kid']!r} is not base64") from exc
        if len(raw) != 32:
            raise ValueError(f"the publicKey of {row['kid']!r} has not the length of an Ed25519 key")
        if found.get(row["kid"], raw) != raw:
            raise ValueError(f"two different keys are called {row['kid']!r}")
        found[row["kid"]] = raw
    return found


def sign(payload: Mapping[str, Any], *, purpose: str, domain: bytes, kid: str, private_key: bytes) -> dict[str, Any]:
    body = canonical_json(payload)
    sig = Ed25519PrivateKey.from_private_bytes(private_key).sign(domain + body.encode("utf-8"))
    return {"v": 1, "purpose": purpose, "kid": kid, "payload": body, "sig": base64.b64encode(sig).decode("ascii")}


def verified(envelope: Any, keys: Mapping[str, bytes], *, purpose: str, domain: bytes) -> dict[str, Any]:
    """The payload of an envelope that one of `keys` signed for this purpose, or a `PackageError`."""
    if not isinstance(envelope, dict):
        raise PackageError("INVALID_FORMAT", "Package envelope must be an object")
    if envelope.get("v") != 1 or envelope.get("purpose") != purpose:
        raise PackageError("WRONG_PURPOSE", f"Package purpose is not {purpose}")
    payload, sig, kid = envelope.get("payload"), envelope.get("sig"), envelope.get("kid")
    if not isinstance(payload, str) or not isinstance(sig, str) or not isinstance(kid, str) or not kid:
        raise PackageError("INVALID_FORMAT", "Missing kid, payload, or signature")
    if kid not in keys:
        raise PackageError("UNKNOWN_KEY", f"Signing key {kid!r} is not pinned")
    try:
        Ed25519PublicKey.from_public_bytes(keys[kid]).verify(base64.b64decode(sig, validate=True), domain + payload.encode("utf-8"))
        found = json.loads(payload)
    except (InvalidSignature, ValueError) as exc:
        raise PackageError("BAD_SIGNATURE", "Package signature verification failed") from exc
    if not isinstance(found, dict) or found.get("purpose") != purpose or found.get("v") != 1:
        raise PackageError("INVALID_MANIFEST", "The signed content is not for this purpose")
    return found
