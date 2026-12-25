"""External references inside a glTF model an agent hands to Blender.

Blender's glTF importer follows `images[].uri` and `buffers[].uri` to any file on disk, relative to the model
or absolute, and its exporter then embeds what it read in the GLB the agent can fetch (measured: a .gltf
pointing at ../outside/secret.png and secret.bin came back as a GLB holding that image and those vertices).
It does so for a JSON glTF with a .glb name too, so the content is sniffed, not the suffix.

`check_model_uris` accepts only data: URIs and files that resolve inside the allowed roots.
"""
from __future__ import annotations

import json
import re
import struct
import urllib.parse
from pathlib import Path

from .store import Problem

_SCHEME = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*):")


def _document(path: Path) -> dict:
    size = path.stat().st_size
    with path.open("rb") as stream:
        head = stream.read(12)
        if head[:4] == b"glTF":
            if len(head) < 12:
                raise ValueError("truncated GLB header")
            chunk = stream.read(8)
            if len(chunk) < 8:
                raise ValueError("GLB has no JSON chunk")
            length, kind = struct.unpack("<I4s", chunk)
            if kind != b"JSON" or length > size - 20:
                raise ValueError("GLB JSON chunk missing or longer than the file")
            raw = stream.read(length)
        elif head.lstrip(b"\xef\xbb\xbf \t\r\n")[:1] in (b"{", b""):
            raw = head + stream.read()
        else:
            raise ValueError("neither a GLB nor JSON")
    doc = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(doc, dict):
        raise ValueError("not a glTF document")
    return doc


def _target(uri: str, base: Path) -> Path | None:
    """The file a URI names, or None when it is not a plain file reference (data: handled by the caller)."""
    match = _SCHEME.match(uri)
    if match and len(match.group(1)) > 1:  # a one-letter scheme is a Windows drive
        if match.group(1).lower() != "file":
            return None
        parsed = urllib.parse.urlsplit(uri)
        text = urllib.parse.unquote(parsed.path)
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            return None
        if re.match(r"^/[A-Za-z]:", text):
            text = text[1:]
    else:
        text = urllib.parse.unquote(uri)
    candidate = Path(text)
    return (candidate if candidate.is_absolute() else base / candidate).resolve()


def check_model_uris(store, path: Path, field: str) -> None:
    """Raise 422 PATH_OUTSIDE_JOB_DIR when `path` (a .gltf or .glb) refers to a file outside the allowed folders."""
    from .agent_files import file_roots

    try:
        doc = _document(path)
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        raise Problem(422, f"{field}: {path.name} is not a readable glTF/GLB model ({exc}).", code="MODEL_NOT_READABLE") from exc
    roots = file_roots(store, assets=True)
    base = path.resolve().parent
    for section in ("buffers", "images"):
        for index, item in enumerate(doc.get(section) or []):
            uri = item.get("uri") if isinstance(item, dict) else None
            if not isinstance(uri, str) or not uri or uri.lower().startswith("data:"):
                continue
            target = _target(uri, base)
            if target is None or not any(target.is_relative_to(root) for root in roots):
                shown = uri if len(uri) <= 80 else uri[:77] + "..."
                raise Problem(
                    422,
                    f"{field}: {path.name} reads {section}[{index}] from \"{shown}\", which is outside your job directory "
                    "and the AssetStudio asset store. Embed it as a data: URI, or copy the file next to the model in your "
                    "working directory and refer to it by its relative name.",
                    code="PATH_OUTSIDE_JOB_DIR",
                )
