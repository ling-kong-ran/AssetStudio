"""Bind the binary FBX that survived Blender re-import to this run's LOD0."""

import shutil
from pathlib import Path

from ...i18n import tr
from ...store import Problem, file_digest


def _failure():
    return Problem(409, tr("FBX 回读文件与本轮体检记录不符，请重新运行交付体检"), code="FBX_INTEGRITY")


def _source(directory: Path, engine: str) -> Path:
    if engine not in ("unity", "unreal"):
        raise _failure()
    path = directory / "roundtrip" / "probe_work" / (engine + "_fbx") / "lod0.fbx"
    if not path.is_file() or path.resolve() != directory.resolve() / path.relative_to(directory):
        raise _failure()
    with path.open("rb") as stream:
        if stream.read(23) != b"Kaydara FBX Binary  \x00\x1a\x00":
            raise _failure()
    return path


def record(directory: Path, row: dict, report: dict) -> None:
    """Only after a successful probe. Persist a sequence number, never a user-supplied path."""
    if not (row.get("format") == "fbx" and report.get("passed") and row["expected"].get("mounts")):
        return
    path = _source(directory, row["engine"])
    if not directory.name.isdecimal() or file_digest(path) != row.get("exportSha256"):
        raise _failure()
    report["file"] = {
        "qaDirectory": int(directory.name),
        "sha256": row["exportSha256"],
        "bytes": path.stat().st_size,
        "materials": row["materials"],
    }


def stage(ctx, qa: dict, engine: str, digest: str, destination: Path) -> dict:
    if engine not in ("unity", "unreal"):
        return {}
    summary = (qa.get("checks") or {}).get("export_roundtrip") or {}
    reports = [r for r in summary.get("reports", ()) if r.get("engine") == engine and r.get("format") == "fbx"]
    if not any("file" in r for r in reports):
        if summary.get("artifactVersion") and summary.get("status") == "passed":
            raise _failure()
        return {}
    if len(reports) != 1 or not reports[0].get("passed") or qa.get("modelSha256") != digest:
        raise _failure()
    receipt = reports[0].get("file") or {}
    number = receipt.get("qaDirectory")
    if type(number) is not int or number < 1:
        raise _failure()
    tree = ctx.runtime.tree_dir(ctx.root_run_id).resolve()
    directory = tree / "qa" / "_" / str(number)
    if directory.resolve() != directory:
        raise _failure()
    source = _source(directory, engine)
    if source.stat().st_size != receipt.get("bytes") or file_digest(source) != receipt.get("sha256"):
        raise _failure()
    target = destination / "lod0.fbx"
    shutil.copyfile(source, target)
    if file_digest(target) != receipt["sha256"]:
        raise _failure()
    # {a material of the FBX: its index in LOD0}. A check from before this was written down does not say it.
    return {"fbx": str(target), "fbxSha256": receipt["sha256"], "fbxMaterials": receipt.get("materials")}
