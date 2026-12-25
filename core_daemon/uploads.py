"""The body of a request as a file. It is written as it arrives, so nothing but the free space of the disk says how large
it may be."""

from __future__ import annotations

import errno
import hashlib
import secrets
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator

from fastapi import Request

from .i18n import tr
from .storage import disk_full, need_room
from .store import Problem, Store


@dataclass(frozen=True)
class Received:
    size: int
    sha256: str


async def receive(request: Request, target: Path) -> Received:
    """Writes the body to `target`. Nothing is left there when the body is empty, breaks off, or does not fit on the disk."""
    said = int(request.headers.get("content-length") or 0)
    digest, size, body = hashlib.sha256(), 0, request.stream()
    try:
        need_room(target.parent, said)
        with target.open("wb") as file:
            async for block in body:
                file.write(block)
                digest.update(block)
                size += len(block)
    except BaseException as exc:
        target.unlink(missing_ok=True)
        full = isinstance(exc, OSError) and exc.errno == errno.ENOSPC
        if full or isinstance(exc, Problem):
            async for _ in body:  # a sender that is cut off while it still writes never reads the answer
                pass
        if full:
            raise disk_full(target.parent, max(said, size)) from exc
        raise
    if not size:
        target.unlink(missing_ok=True)
        raise Problem(422, tr("收到的文件是空的，请重新选择"), code="FILE_EMPTY")
    return Received(size, digest.hexdigest())


@asynccontextmanager
async def staged(request: Request, store: Store) -> AsyncIterator[Path]:
    """The body in a file that is gone afterwards."""
    path = Path(store.stage) / f"upload_{secrets.token_hex(8)}"
    try:
        await receive(request, path)
        yield path
    finally:
        path.unlink(missing_ok=True)
