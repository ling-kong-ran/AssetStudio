"""Session-local UTF-8 originals and line edits. The caller still validates the complete resulting script."""

from __future__ import annotations

import hashlib
import io
import threading
import uuid
from pathlib import Path

from .storage import need_room


def _lines(text: str) -> list[str]:
    # Only CR, LF and CRLF delimit source lines. Keep each ending, including the absence of one.
    return list(io.StringIO(text, newline=""))


def _utf8(text: str) -> bytes:
    if not isinstance(text, str):
        raise ValueError("Expected UTF-8 source text.")
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Expected UTF-8 source text.") from exc


class Sources:
    """Create one of these per live session. Only record originals that this session is allowed to read."""

    def __init__(self, folder: Path, *, max_bytes: int | None = None):
        self.folder = folder.resolve(strict=True)
        self.max_bytes = max_bytes
        self._files: dict[str, Path] = {}
        self._lock = threading.RLock()

    def _check_size(self, size: int):
        if self.max_bytes is not None and size > self.max_bytes:
            raise ValueError(f"The script takes {size} UTF-8 bytes. The limit is {self.max_bytes} bytes.")

    def record(self, text: str) -> dict:
        """Return a receipt and a readable file, without giving callers a way to select paths."""
        raw = _utf8(text)
        self._check_size(len(raw))
        digest = hashlib.sha256(raw).hexdigest()
        with self._lock:
            path = self._files.get(digest)
            if path is None:
                need_room(self.folder, len(raw))
                path = self.folder / f"source_{uuid.uuid4().hex[:16]}.txt"
                with path.open("xb") as out:
                    out.write(raw)
                self._files[digest] = path
            else:
                self.read(digest)
        return {"sha256": digest, "file": path.name, "lines": len(_lines(text)),
                "finalNewline": text.endswith(("\r", "\n"))}

    def read(self, sha256: str) -> str:
        """Read the trusted receipt's exact original. A changed or absent file is an error."""
        with self._lock:
            path = self._files.get(sha256) if isinstance(sha256, str) else None
            if path is None:
                raise ValueError("baseSha256 must identify a source recorded in this session.")
            try:
                if path.is_symlink() or not path.is_file() or path.resolve(strict=True) != path:
                    raise ValueError("The recorded source file is missing or was replaced.")
                self._check_size(path.stat().st_size)
                raw = path.read_bytes()
            except OSError as exc:
                raise ValueError("The recorded source could not be read.") from exc
        self._check_size(len(raw))
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("The recorded source changed. Its SHA-256 no longer matches.")
        return raw.decode("utf-8")

    def excerpt(self, request: dict) -> dict:
        """Numbering used by apply. No filesystem path or other session can be selected."""
        if not isinstance(request, dict) or set(request) - {"sha256", "line", "count"} or "sha256" not in request:
            raise ValueError("Use sha256 and optional line and count.")
        original = self.read(request["sha256"])
        lines = _lines(original)
        start = request.get("line", 1)
        if type(start) is not int or start < 1 or start > len(lines):
            raise ValueError(f"line must be an integer from 1 to {len(lines)}.")
        count = request.get("count", len(lines) - start + 1)
        if type(count) is not int or count < 1:
            raise ValueError("count must be a positive integer.")
        selected = lines[start - 1:start - 1 + count]
        return {"sha256": request["sha256"], "lines": len(lines), "line": start, "count": len(selected),
                "text": "".join(selected)}

    def apply(self, patch: dict) -> str:
        """Apply all edits to the same original. Never mutate it or implicitly approve the result."""
        if not isinstance(patch, dict) or patch.keys() != {"baseSha256", "edits"}:
            raise ValueError("Expected exactly baseSha256 and edits.")
        original = self.read(patch["baseSha256"])
        lines = _lines(original)
        edits = patch["edits"]
        if not isinstance(edits, list) or not edits:
            raise ValueError("edits must be a non-empty array.")
        result: list[str] = []
        cursor = 0
        previous = 0
        for i, edit in enumerate(edits):
            if not isinstance(edit, dict) or edit.keys() != {"line", "remove", "text"}:
                raise ValueError(f"edits[{i}] must contain exactly line, remove and text.")
            line, remove, text = edit["line"], edit["remove"], edit["text"]
            if type(line) is not int or not 1 <= line <= len(lines) + 1:
                raise ValueError(f"edits[{i}].line must be an integer in 1..{len(lines) + 1}.")
            at = line - 1
            if line <= previous or at < cursor:
                raise ValueError(f"edits[{i}].line must increase without overlapping a previous edit.")
            if type(remove) is not int or not 0 <= remove <= len(lines) - at:
                raise ValueError(f"edits[{i}].remove must be an integer in 0..{len(lines) - at}.")
            if not isinstance(text, str) or not (text or remove):
                raise ValueError(f"edits[{i}].text must be a string. An empty string only deletes lines.")
            result.extend(lines[cursor:at])
            if text:
                if result and not result[-1].endswith(("\n", "\r")):
                    raise ValueError(f"edits[{i}]: the previous line lacks a newline. Replace it with the new lines.")
                result.append(text)
            cursor = at + remove
            if cursor < len(lines) and text and not text.endswith(("\n", "\r")):
                raise ValueError(f"edits[{i}].text needs a newline before the next original line.")
            previous = line
        result.extend(lines[cursor:])
        script = "".join(result)
        self._check_size(len(_utf8(script)))
        if not script.strip() or script == original:
            raise ValueError("The edited script must be non-empty and different from its source.")
        return script

    def instructions(self) -> str:
        size = f" The complete script must fit in {self.max_bytes} UTF-8 bytes." if self.max_bytes is not None else ""
        return (
            'A source receipt names the exact UTF-8 file in this session. Read it for the original lines. '
            'Patch format: {"baseSha256":"<receipt sha256>","edits":[{"line":1,"remove":0,"text":"..."}]}. '
            'Use increasing, non-overlapping original line numbers starting at 1. Remove whole lines from line, '
            'then insert text verbatim. Zero removes nothing. Empty text deletes. Include newline characters '
            'before following lines. To append use lines+1, or replace the last line if finalNewline is false. '
            'The resulting script must be non-empty and changed. It gets the same checks as a complete script.' + size
        )
