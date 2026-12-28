"""The GLB container: the most it can hold, and reading and writing it with one copy of its data in memory."""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .const import const
from .i18n import tr

MAGIC, VERSION = b"glTF", 2
JSON_CHUNK, BIN_CHUNK = b"JSON", b"BIN\0"
# The file format states the length of the file and of every chunk as a 32-bit number, and a chunk ends on 4 bytes.
MAX_BYTES = const("format.glb") - 4

Chunk = tuple[bytes, "bytes | bytearray | memoryview"]


@dataclass
class Document:
    gltf: dict[str, Any]
    bin_data: bytes | bytearray
    has_bin: bool
    extra_chunks: list[Chunk]

    def append(self, payload: bytes) -> int:
        """Add to the binary chunk, on 4 bytes, and return where it starts."""
        if not isinstance(self.bin_data, bytearray):
            self.bin_data = bytearray(self.bin_data)
        padding = -len(self.bin_data) % 4
        offset = len(self.bin_data) + padding
        added = b"".join((bytes(padding), payload, bytes(-len(payload) % 4)))
        try:
            self.bin_data += added
        except BufferError:  # an array still looks at the old data, and goes on doing so
            self.bin_data = self.bin_data + added
        self.has_bin = True
        self.gltf["buffers"][0]["byteLength"] = len(self.bin_data)
        return offset


class TooLarge(ValueError):
    """The model does not fit into one GLB."""


def triangles(indices: np.ndarray, mode: int = 4) -> np.ndarray:
    """The triangles [n, 3] of a primitive, a list (4), strip (5) or fan (6) of them, all wound the way the format says. Points and lines
    have none."""
    if mode == 4:
        return indices[:len(indices) // 3 * 3].reshape(-1, 3)
    if mode == 5:
        rows = np.stack([indices[:-2], indices[1:-1], indices[2:]], 1)
        rows[1::2] = rows[1::2][:, [0, 2, 1]]
        return rows
    if mode == 6:
        return np.stack([indices[1:-1], indices[2:], np.repeat(indices[:1], max(len(indices) - 2, 0))], 1)
    return np.zeros((0, 3), indices.dtype)


def too_large(size: int) -> str:
    return tr("模型有 {size} GB，而 GLB 文件格式最多放得下 4 GB。请减少面数、降低贴图分辨率，或者分成几个模型。",
              size=f"{size / 1024**3:.2f}")


def _padding(size: int) -> int:
    return -size % 4


def _open(source: Path | bytes | bytearray | memoryview):
    if isinstance(source, (bytes, bytearray, memoryview)):
        return _Memory(source)
    return Path(source).open("rb")


class _Memory:
    """The part of a binary file that `read` uses, over bytes that are in memory already."""

    def __init__(self, data):
        self.data, self.at = memoryview(data).cast("B"), 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.data.release()

    def read(self, size: int) -> bytes:
        self.at += size
        return bytes(self.data[self.at - size:self.at])

    def readinto(self, target) -> int:
        part = self.data[self.at:self.at + len(target)]
        target[:len(part)] = part
        self.at += len(part)
        return len(part)


def read(source: Path | bytes | bytearray | memoryview) -> tuple[dict[str, Any], bytearray | None, list[Chunk]]:
    """The scene description, the binary chunk (None without one) and the chunks after it that the format does not define.

    Raises ValueError for a file that is not a complete GLB 2.0.
    """
    in_memory = isinstance(source, (bytes, bytearray, memoryview))
    size = len(source) if in_memory else Path(source).stat().st_size
    if size < 20:
        raise ValueError(f"Invalid GLB file (too short: {size} bytes)")
    with _open(source) as file:
        magic, version, total = struct.unpack("<4sII", file.read(12))
        if magic != MAGIC:
            raise ValueError("Invalid GLB magic header (expected glTF)")
        if version != VERSION:
            raise ValueError(f"Unsupported GLB version {version} (expected {VERSION})")
        if not 20 <= total <= size:
            raise ValueError(f"Invalid GLB declared length {total} for {size} bytes")
        length, kind = struct.unpack("<I4s", file.read(8))
        if kind != JSON_CHUNK:
            raise ValueError("GLB first chunk is not a JSON chunk")
        at = 20 + length
        if at > total:
            raise ValueError("GLB JSON chunk exceeds file length")
        try:
            gltf = json.loads(file.read(length).decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"Invalid GLB JSON chunk: {exc}") from exc
        if not isinstance(gltf, dict):
            raise ValueError("GLB JSON root must be an object")
        data, extra = None, []
        while at < total:
            if at + 8 > total:
                raise ValueError("Truncated chunk header in GLB")
            length, kind = struct.unpack("<I4s", file.read(8))
            at += 8 + length
            if at > total:
                raise ValueError("GLB chunk length exceeds file length")
            payload = bytearray(length)
            if file.readinto(payload) != length:
                raise ValueError("GLB chunk length exceeds file length")
            if kind == BIN_CHUNK and data is None:
                data = payload
            else:
                extra.append((kind, payload))
    return gltf, data, extra


def _chunks(chunks: Sequence[Chunk]) -> Iterator[bytes | bytearray | memoryview]:
    total = 12 + sum(8 + len(data) + _padding(len(data)) for _, data in chunks)
    if total > MAX_BYTES:
        raise TooLarge(too_large(total))
    yield struct.pack("<4sII", MAGIC, VERSION, total)
    for kind, data in chunks:
        padding = _padding(len(data))
        yield struct.pack("<I4s", len(data) + padding, kind)
        yield data
        yield (b" " if kind == JSON_CHUNK else b"\0") * padding


def _parts(gltf: dict[str, Any], data, extra: Sequence[Chunk], allow_nan: bool):
    text = json.dumps(gltf, ensure_ascii=False, separators=(",", ":"), allow_nan=allow_nan).encode("utf-8")
    return _chunks([(JSON_CHUNK, text), *([] if data is None else [(BIN_CHUNK, data)]), *extra])


def dump(gltf: dict[str, Any], data=None, extra: Sequence[Chunk] = (), *, allow_nan=False) -> bytes:
    return b"".join(_parts(gltf, data, extra, allow_nan))


def write(path: Path, gltf: dict[str, Any], data=None, extra: Sequence[Chunk] = (), *, allow_nan=False) -> Path:
    """The same file as `dump`, straight to disk."""
    with Path(path).open("wb") as file:
        for part in _parts(gltf, data, extra, allow_nan):
            file.write(part)
    return Path(path)


class Spool:
    """Binary data that grows on disk instead of in memory, for a GLB put together from many parts.

    It takes the place of the bytearray of `multiview_glb._GLB`: `len`, `extend` and, at the end, `finish`.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.file = self.path.open("xb+")
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()

    def extend(self, data) -> None:
        if self.size + len(data) > MAX_BYTES:
            raise TooLarge(too_large(self.size + len(data)))
        self.file.write(data)
        self.size += len(data)

    def finish(self, gltf: dict[str, Any]) -> Path:
        """Turn the file into a GLB with this scene description. The data moves up behind it, in place."""
        text = json.dumps(gltf, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        text += b" " * _padding(len(text))
        self.extend(b"\0" * _padding(self.size))
        shift = 20 + len(text) + 8
        total = shift + self.size
        if total > MAX_BYTES:
            raise TooLarge(too_large(total))
        block = 16 * 1024 * 1024
        for start in range((self.size - 1) // block * block, -1, -block) if self.size else ():
            self.file.seek(start)
            part = self.file.read(min(block, self.size - start))
            self.file.seek(start + shift)
            self.file.write(part)
        self.file.seek(0)
        self.file.write(struct.pack("<4sII", MAGIC, VERSION, total) + struct.pack("<I4s", len(text), JSON_CHUNK) + text
                        + struct.pack("<I4s", self.size, BIN_CHUNK))
        self.file.flush()
        os.fsync(self.file.fileno())
        return self.path
