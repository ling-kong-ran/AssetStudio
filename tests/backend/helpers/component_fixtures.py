"""Parts to put together: a box that is a whole model, a sheet of drawings, and the contracts of a set of parts."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from core_daemon import component_contracts, delivery_diagnostics
from core_daemon.store import file_digest


def small_uv_pictures(monkeypatch) -> None:
    """An audit draws the UVs at a quarter of the size. That is most of the time of a build; test_delivery_audit has them whole."""
    monkeypatch.setattr(delivery_diagnostics, "DIAG_SIZE", 256)


def make_box_glb(
    path: Path,
    *,
    size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    color: tuple[int, int, int, int] = (110, 155, 215, 255),
) -> Path:
    """Create a clean watertight, UV-mapped, PBR-textured unit box GLB (~12 tris, fast for tests)."""
    sx, sy, sz = (float(size[0]), float(size[1]), float(size[2]))
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    mesh = trimesh.creation.box(extents=[sx, sy, sz])
    mesh.apply_translation([cx, cy, cz])
    # Assign clean per-face non-degenerate UVs by unwelding vertices per face
    mesh = mesh.copy()
    verts = mesh.vertices[mesh.faces].reshape(-1, 3)
    faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    uvs = np.tile(np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], dtype=np.float32), (len(faces), 1))
    tex_img = Image.new("RGBA", (32, 32), color)
    mat = trimesh.visual.material.PBRMaterial(
        name="PartMat",
        baseColorTexture=tex_img,
        metallicFactor=0.2,
        roughnessFactor=0.6,
    )
    textured = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=mat),
        process=False,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(textured.export(file_type="glb"))
    return path


def make_dummy_sheet(path: Path, color: tuple[int, int, int] = (90, 140, 210)) -> Path:
    im = Image.new("RGB", (256, 256), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    for ox, oy in ((0, 0), (128, 0), (0, 128), (128, 128)):
        dr.rectangle([ox + 28, oy + 28, ox + 100, oy + 100], fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def make_manifest(
    job_id: str,
    tmp_path: Path,
    specs: list[dict[str, Any]],
    *,
    target_length: float = 2.0,
    overall_budget: int = 12000,
) -> dict[str, Any]:
    raw_components = []
    for idx, sp in enumerate(specs):
        cid = sp["id"]
        sheet = make_dummy_sheet(tmp_path / f"sheet_{cid}.png", color=(60 + (idx * 30) % 160, 110, 180))
        row: dict[str, Any] = {
            "id": cid,
            "label": sp.get("label", cid),
            "description": sp.get("description", f"Isolated component {cid}"),
            "details": sp.get("details", [f"detail_{cid}_a", f"detail_{cid}_b"]),
            "centerYUp": sp.get("centerYUp", [idx * 0.5, 0.5, 0.0]),
            "sizeYUp": sp.get("sizeYUp", [0.5, 0.5, 0.5]),
            "sheetPath": str(sheet),
            "sheetSha256": file_digest(sheet),
            "method": sp.get("method", "auto"),
        }
        for opt in ("placements", "interfaces", "mirrorOf", "instanceOf", "rotationYDeg"):
            if opt in sp:
                row[opt] = sp[opt]
        raw_components.append(row)
    comp_set = {
        "id": None,
        "targetLength": target_length,
        "components": raw_components,
        "specs": [],
    }
    return component_contracts.build_contracts_from_component_set(
        comp_set,
        job_id=job_id,
        overall_budget=overall_budget,
        platform="pc",
        category="medium_prop",
    )
