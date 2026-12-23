"""Encryption of preset payloads, shared by the cloud (cloud_assets.py) and the client (preset_store.py).

Blob: header, then the payload in chunks of `chunk` bytes, each sealed with AES-256-GCM under the version's content
key. The nonce of chunk i is the header's 4-byte prefix and i; the associated data is the whole header (format,
chunk size, payload length, asset version id) plus i and a last-chunk flag, so chunks cannot be reordered, dropped,
truncated or moved to another version without a tag failing. A content key is used for one encryption only.

Content keys are wrapped at rest by the cloud master key and, per grant, to a device's X25519 key: ephemeral X25519,
HKDF-SHA256 (salt: both public keys, info: "assetstudio-cek-v1|" + version id), AES-256-GCM with the version id as
associated data. Format and limits: docs/PRESET_DELIVERY.md.
"""
from __future__ import annotations

import base64
import json
import os
import struct
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

MAGIC = b"ASPK"
FORMAT = 1
CHUNK = 1 << 20
_HEAD = struct.Struct("<4sBBHIQ4sH")
_TAG = 16
_INFO = b"assetstudio-cek-v1|"
_REST = b"assetstudio-cek-rest-v1|"


class IntegrityError(ValueError):
    """A blob or wrapped key failed verification."""


def b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def unb64u(text: str) -> bytes:
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (ValueError, TypeError) as exc:
        raise IntegrityError("bad base64") from exc


def _header(version_id: str, plain_size: int, chunk: int, prefix: bytes) -> bytes:
    vid = version_id.encode("utf-8")
    return _HEAD.pack(MAGIC, FORMAT, 0, 0, chunk, plain_size, prefix, len(vid)) + vid


def _chunks(plain_size: int, chunk: int) -> int:
    return max(1, -(-plain_size // chunk))


def _nonce(prefix: bytes, index: int) -> bytes:
    return prefix + struct.pack(">Q", index)


def _aad(header: bytes, index: int, last: bool) -> bytes:
    return header + struct.pack("<QB", index, 1 if last else 0)


def encrypt_payload(plain: bytes, key: bytes, version_id: str, *, chunk: int = CHUNK) -> bytes:
    header = _header(version_id, len(plain), chunk, os.urandom(4))
    prefix = header[_HEAD.size - 6:_HEAD.size - 2]
    gcm, count = AESGCM(key), _chunks(len(plain), chunk)
    parts = [header]
    for i in range(count):
        parts.append(gcm.encrypt(_nonce(prefix, i), plain[i * chunk:(i + 1) * chunk], _aad(header, i, i == count - 1)))
    return b"".join(parts)


def blob_header(blob: bytes) -> dict[str, Any]:
    if len(blob) < _HEAD.size:
        raise IntegrityError("blob too short")
    magic, fmt, _flags, _res, chunk, plain_size, prefix, vid_len = _HEAD.unpack_from(blob)
    if magic != MAGIC or fmt != FORMAT or not 4096 <= chunk <= 16 << 20 or len(blob) < _HEAD.size + vid_len:
        raise IntegrityError("not a preset blob")
    vid = blob[_HEAD.size:_HEAD.size + vid_len].decode("utf-8", "replace")
    return {"chunk": chunk, "plainSize": plain_size, "prefix": prefix, "versionId": vid, "size": _HEAD.size + vid_len}


def decrypt_payload(blob: bytes, key: bytes, version_id: str) -> bytes:
    head = blob_header(blob)
    if head["versionId"] != version_id:
        raise IntegrityError("blob belongs to another asset version")
    chunk, plain_size, start = head["chunk"], head["plainSize"], head["size"]
    count = _chunks(plain_size, chunk)
    if len(blob) != start + plain_size + count * _TAG:
        raise IntegrityError("blob length does not match its header")
    header, gcm, out, pos = blob[:start], AESGCM(key), [], start
    for i in range(count):
        size = min(chunk, plain_size - i * chunk) + _TAG
        try:
            out.append(gcm.decrypt(_nonce(head["prefix"], i), blob[pos:pos + size], _aad(header, i, i == count - 1)))
        except InvalidTag as exc:
            raise IntegrityError(f"chunk {i} failed authentication") from exc
        pos += size
    return b"".join(out)


def seal_at_rest(cek: bytes, master: bytes, version_id: str) -> str:
    nonce = os.urandom(12)
    return "r1." + b64u(nonce) + "." + b64u(AESGCM(master).encrypt(nonce, cek, _REST + version_id.encode()))


def open_at_rest(sealed: str, master: bytes, version_id: str) -> bytes:
    tag, nonce, ct = (sealed.split(".") + ["", "", ""])[:3]
    if tag != "r1":
        raise IntegrityError("unknown key format")
    try:
        return AESGCM(master).decrypt(unb64u(nonce), unb64u(ct), _REST + version_id.encode())
    except InvalidTag as exc:
        raise IntegrityError("content key does not open with this master key") from exc


def _raw(key: X25519PublicKey) -> bytes:
    return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _kek(shared: bytes, eph_pub: bytes, device_pub: bytes, version_id: str) -> bytes:
    return HKDF(hashes.SHA256(), 32, salt=eph_pub + device_pub, info=_INFO + version_id.encode()).derive(shared)


def wrap_for_device(cek: bytes, device_pub: bytes, version_id: str) -> str:
    peer = X25519PublicKey.from_public_bytes(device_pub)
    eph = X25519PrivateKey.generate()
    eph_pub = _raw(eph.public_key())
    nonce = os.urandom(12)
    ct = AESGCM(_kek(eph.exchange(peer), eph_pub, device_pub, version_id)).encrypt(nonce, cek, version_id.encode())
    return ".".join(("v1", b64u(eph_pub), b64u(nonce), b64u(ct)))


def unwrap_for_device(wrapped: str, device_private: bytes, version_id: str) -> bytes:
    parts = wrapped.split(".") if isinstance(wrapped, str) else []
    if len(parts) != 4 or parts[0] != "v1":
        raise IntegrityError("unknown wrapped key format")
    eph_pub, nonce, ct = (unb64u(p) for p in parts[1:])
    try:
        own = X25519PrivateKey.from_private_bytes(device_private)
        shared = own.exchange(X25519PublicKey.from_public_bytes(eph_pub))
        kek = _kek(shared, eph_pub, _raw(own.public_key()), version_id)
        return AESGCM(kek).decrypt(nonce, ct, version_id.encode())
    except (InvalidTag, ValueError) as exc:
        raise IntegrityError("the content key was not wrapped for this device and version") from exc


def canonical(doc: Any) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
