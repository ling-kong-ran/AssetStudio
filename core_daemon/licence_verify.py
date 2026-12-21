"""Client-side Ed25519 signed licence verification (offline-capable, public keys only)."""
from __future__ import annotations

import base64
import hmac
import json
import time
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

CLOCK_SKEW = 300


class LicenceError(ValueError):
    """Why a licence was rejected: format, unknown_key, signature, device, expired, clock."""


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"), validate=True)


def verify_licence(
    doc: Any,
    public_keys: dict[str, bytes],
    *,
    device_id: str,
    now: float | None = None,
    floor: float | None = None,
) -> dict[str, Any]:
    """Check a signed licence offline. `floor` is the latest time this client has seen (clock set back)."""
    if not isinstance(doc, dict) or not isinstance(doc.get("payload"), str) or not isinstance(doc.get("sig"), str):
        raise LicenceError("format")
    key = public_keys.get(str(doc.get("kid") or ""))
    if key is None:
        raise LicenceError("unknown_key")
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(_unb64(doc["sig"]), doc["payload"].encode("utf-8"))
        payload = json.loads(doc["payload"])
    except (InvalidSignature, ValueError, TypeError) as exc:
        raise LicenceError("signature") from exc
    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise LicenceError("format")
    if not device_id or not hmac.compare_digest(str(payload.get("deviceId") or ""), str(device_id)):
        raise LicenceError("device")
    t = time.time() if now is None else float(now)
    issued, not_after = float(payload.get("issuedAt") or 0), float(payload.get("notAfter") or 0)
    if t + CLOCK_SKEW < issued or (floor is not None and t + CLOCK_SKEW < float(floor)):
        raise LicenceError("clock")
    if t > not_after + CLOCK_SKEW:
        raise LicenceError("expired")
    return payload
