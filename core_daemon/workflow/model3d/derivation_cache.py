"""Bounded, disposable derived data. Never a source of truth for the archive.

Each entry is an atomic envelope with a versioned input key, a JSON result and
a small fixed set of hashed byte strings. No archive extraction, object arrays,
absolute filenames or cross-project links. A miss simply rebuilds that layer.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import tempfile
import threading
import time
from functools import wraps
from hashlib import sha256
from pathlib import Path

from ...const import const
from .material_source import _json

MAGIC = b"ASDERIVED1"
MAX_PAYLOAD = 160 * 1024**2
RESERVE = 2 * 1024**3
_last_prune = {}
_guard = threading.Lock()
_buckets = tuple(threading.Lock() for _ in range(64))


def _locked(fn):
    # Windows readers hold a file handle denying replacement. Serialize
    # colliding keys without blocking independent projections.
    @wraps(fn)
    def run(ctx, digest, *args, **kwargs):
        with _buckets[hash(digest) % len(_buckets)]:
            return fn(ctx, digest, *args, **kwargs)

    return run


def key(layer, inputs):
    return sha256(_json([layer, inputs])).hexdigest()


def _root(ctx):
    return Path(ctx.store.root) / "model_cache" / "derived-v1"


def _file(ctx, digest):
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid cache key")
    return _root(ctx) / (digest + ".aspart")


def _trim(root, required):
    # Keep usage bounded even on many consecutive runs. Never walk outside
    # the cache or remove a file of another kind.
    with _guard:
        now, limit = time.monotonic(), const("disk.model_steps")
        last, amount = _last_prune.get(root, (-1.0e9, 0))
        if now - last < 45 and amount + required < limit:
            _last_prune[root] = (last, amount + required)
            return
        files = []
        amount = required
        for path in root.glob("*.aspart"):
            if not re.fullmatch("[0-9a-f]{64}\\.aspart", path.name) or path.is_symlink():
                continue
            try:
                st = path.stat()
            except OSError:
                continue
            files.append((st.st_mtime_ns, path, st.st_size))
            amount += st.st_size
        for _, path, size in sorted(files):
            if amount <= limit:
                break
            try:
                path.unlink()
                amount -= size
            except OSError:
                pass
        _last_prune[root] = (now, amount)


@_locked
def read(ctx, digest, keys):
    path = _file(ctx, digest)
    try:
        if path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as stream:
            if stream.read(len(MAGIC)) != MAGIC:
                return None
            size = struct.unpack("<I", stream.read(4))[0]
            signature = stream.read(32)
            if not 0 < size <= 65536:
                return None
            raw = stream.read(size)
            if sha256(raw).digest() != signature:
                return None
            meta = json.loads(raw)
            if (
                not isinstance(meta, dict)
                or meta.get("key") != digest
                or not isinstance(meta.get("result"), dict)
                or not isinstance(meta.get("files"), dict)
                or set(keys) != set(meta["files"])
            ):
                return None
            data = {}
            remaining = MAX_PAYLOAD
            for name, (n, expected) in meta["files"].items():
                if type(n) is not int or not 0 < n <= remaining:
                    return None
                item = stream.read(n)
                if len(item) != n or sha256(item).hexdigest() != expected:
                    return None
                data[name] = item
                remaining -= n
            if stream.read(1):
                return None
        try:
            if time.time() - path.stat().st_mtime > 300:
                path.touch(exist_ok=True)
        except OSError:
            pass
        return meta["result"], data
    except (OSError, ValueError, TypeError, struct.error, RecursionError):
        return None


@_locked
def put(ctx, digest, result, data):
    path = _file(ctx, digest)
    total = sum(len(v) for v in data.values())
    if total > MAX_PAYLOAD or not data:
        return False
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.parent.resolve().is_relative_to(Path(ctx.store.root).resolve()):
            return False
        if shutil.disk_usage(path.parent).free < RESERVE + total:
            return False
        header = _json(
            {
                "key": digest,
                "result": result,
                "files": {k: [len(v), sha256(v).hexdigest()] for k, v in data.items()},
            }
        )
        if len(header) > 65536:
            return False
        _trim(path.parent, total)
        with tempfile.NamedTemporaryFile(prefix="write-", suffix=".tmp", dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(MAGIC + struct.pack("<I", len(header)) + sha256(header).digest() + header)
            for name in sorted(data):
                stream.write(data[name])
        os.replace(tmp, path)
        tmp = None
        return True
    except (OSError, TypeError, ValueError, OverflowError):
        return False
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
