"""Bind all three LODs to the bytes measured before a workflow checkpoint."""

from __future__ import annotations

import os
import shutil
import tempfile
from functools import wraps
from pathlib import Path

from ... import shared_files, storage
from ...i18n import tr
from ...store import Problem, file_digest
from .. import gates
from . import master_source


def _invalid():
    return Problem(409, tr("交付模型文件校验失败，请重新生成 LOD"), code="LOD_INTEGRITY")


def _incomplete():
    return Problem(422, tr("交付必须包含完整的 LOD0、LOD1、LOD2，请重新生成缺失的层级"),
                   code="INCOMPLETE_LOD_CHAIN")


def _original(state):
    baked = state.get("baked") or {}
    if (state.get("low") or {}).get("method") == "analytic" and baked.get("pendingPaint") is False:
        return baked.get("sha256")
    return None


def check_input(state, source):
    """A broken bake must never be silently fed into the mesh fallback."""
    baked = state.get("baked") or {}
    if baked.get("sha256") and (
        not source or source != Path(baked.get("path") or "") or file_digest(source) != baked["sha256"]
    ):
        raise _invalid()


def copy_level(source, destination, expected=None):
    """Only new, private outputs may be written. Commit before publishing a digest."""
    with source.open("rb") as src, destination.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
        dst.flush()
        os.fsync(dst.fileno())
    digest = file_digest(destination)
    if digest != (expected or file_digest(source)):
        raise _invalid()
    return digest


def confirm_inspection(qa, hashes):
    """Protect old single-file receipts too, even for GLB-only packages."""
    if (qa.get("modelSha256") and qa["modelSha256"] != hashes[0]) or (
        "lodSha256" in qa and qa["lodSha256"] != hashes
    ):
        raise _invalid()


def archived_file(store, base, digest):
    """A content address below the same immutable catalogue as the master, never a request path."""
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise _invalid()
    root = master_source.source_root(store, base)
    path = root / "levels" / (digest + ".glb")
    if any(p.is_symlink() for p in (root.parent, root, path.parent, path)):
        raise _invalid()
    if not path.resolve().is_relative_to(root.parent.parent.resolve()):
        raise _invalid()
    return path


def archive(ctx, paths, hashes, levels):
    """Retain the reviewed lower levels across run cleanup. LOD0 itself is a library asset."""
    if len(levels) != 3 or [row.get("level") for row in levels] != [0, 1, 2]:
        raise _incomplete()
    files = []
    for index, (path, digest, level) in enumerate(zip(paths, hashes, levels, strict=True)):
        ctx.check_cancelled()
        size = path.stat().st_size
        if index:
            target = archived_file(ctx.store, hashes[0], digest)
            if not target.exists():
                storage.need_room(ctx.store.stage, size)
                target.parent.mkdir(parents=True, exist_ok=True)
                # A workflow file can be replaced later. Do not hard-link
                # it into a surviving library version.
                with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                    verified = Path(temp) / "level.glb"
                    copy_level(path, verified, digest)
                    shared_files.replace(verified, target)
            elif file_digest(target) != digest:
                raise _invalid()
        files.append({"level": index, "triangles": level["triangles"], "bytes": size, "sha256": digest})
    return files


def _restore(ctx, state, lods, paths, expected, damaged):
    # An older analytic checkpoint has a receipt for LOD0 only. Its original
    # bake is byte-identical. Unattested far levels still require full QA.
    sources = list(paths)
    baked = state.get("baked") or {}
    for i in damaged:
        candidates = []
        if i == 0 and baked.get("path"):
            candidates.append(Path(baked["path"]))
        if lods.get("dir"):
            candidates.append(Path(lods["dir"]) / "_base" / f"lod{i}.glb")
        for candidate in candidates:
            if candidate.is_file() and file_digest(candidate) == expected[i]:
                sources[i] = candidate
                break
        else:
            raise _invalid()

    out = ctx.new_dir() / "restored"
    out.mkdir()
    levels = []
    for i, source in enumerate(sources):
        ctx.check_cancelled()
        dest = out / f"lod{i}.glb"
        digest = copy_level(source, dest, expected[i])
        levels.append({**lods["levels"][i], "path": str(dest), "sha256": digest})
    ctx.log(f"lod: recovered levels {damaged} from verified copies")
    return {**lods, "levels": levels, "dir": str(out), "lod0Path": levels[0]["path"],
            "paths": [level["path"] for level in levels], "recoveredLevels": damaged}


def verified(fn):
    """Never choose a lower-priority file if a recorded LOD has disappeared."""

    @wraps(fn)
    def run(state):
        ctx = gates.context()
        ctx.check_cancelled()
        lods = state.get("lods") or {}
        levels = lods.get("levels") or []
        expected = [level.get("sha256") for level in levels]
        original = _original(state)
        if not any(expected) and not (original and lods):
            if lods.get("lod0Path") and not Path(lods["lod0Path"]).is_file():
                raise _incomplete()
            return fn(state)  # Unversioned, imported model or pre-LOD check.

        if any(expected) and not all(expected):
            raise _invalid()
        paths = [Path(p) for p in lods.get("paths") or [] if p]
        if (len(paths) != 3 or [lv.get("level") for lv in levels] != [0, 1, 2]
                or len({p.resolve() for p in paths}) != 3
                or paths[0].resolve() != Path(lods.get("lod0Path") or "").resolve()
                or any(Path(lv.get("path") or "").resolve() != p.resolve() for lv, p in zip(levels, paths))):
            raise _incomplete()
        if not any(expected):
            expected[0] = original
        damaged = []
        for i, path in enumerate(paths):
            if not path.is_file():
                # Missing members of an unbound chain must be reported, even
                # when an old temporary export still exists next to it.
                if not (original and expected[i]):
                    raise _incomplete()
                damaged.append(i)
            elif expected[i] and file_digest(path) != expected[i]:
                damaged.append(i)
        if not damaged:
            return fn(state)
        restored = _restore(ctx, state, lods, paths, expected, damaged)
        result = fn({**state, "lods": restored})
        return {**result, "lods": restored, "history": [
            {"node": "lod", "recoveredLevels": damaged}, *(result.get("history") or [])
        ]}

    return run
