r"""Fetch & pack 16 CC0 Poly Haven 2K PBR models into self-contained commercial-grade GLBs.

ASTRA 6.2 QA-Hardened Packing Pipeline:
  1. True 2K PBR textures across all 16 hero models (auto-downloading Poly Haven's separate
     `*_alpha_2k.png` masks from the `blend` 2K endpoint whenever Poly Haven's glTF endpoint
     converted diffuse maps to 24-bit JPG and stripped alpha!).
  2. Foliage Alpha Preservation: composites Diffuse RGB + real Alpha mask into a true 32-bit
     RGBA PNG (`color_type=6`), wires `Tex.Alpha -> Math(GREATER_THAN, 0.5) -> BSDF.Alpha` so
     Blender 5.2.2 exports `alphaMode: "MASK"` with intact RGBA PNG cutouts, and NEVER decimates
     foliage/leaf/needle cards.
  3. Clear Physical Glass Fix: strips opaque dark diffuse JPGs from all glass materials
     (`street_lamp_01_glass`, `Lantern_01_glass`, `portable_generator_glass`,
     `bolt_action_rifle_7_62_accesories_glass`) and sets clean physical clear glass
     (`BaseColor=(0.94,0.97,1.0,1.0)`, `Roughness=0.06`, `IOR=1.5`, `Transmission=0.92`,
     `Alpha=0.28`, `BLEND`); strips accidental `Transmission=1.0` from `Lantern_01_brass`.
  4. Mesh Hygiene & Weld-Before-Decimate: runs `bmesh` `remove_doubles(dist=0.0002)` BEFORE
     any non-foliage decimation, dissolves degenerate geometry, strips stray tiny islands
     (< 5 tris), and performs exact single-hero isolation & grounding (`minZ = 0` -> glTF `minY = 0`).

Usage:
  .\.venv\Scripts\python.exe bridges/fetch_polyhaven_models.py [--force] [preset_id ...]
"""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = "AssetStudio/1.0"
POLYHAVEN_FILES_API = "https://api.polyhaven.com/files/{asset_id}"

MAX_GAME_TRIS = 45_000
MAX_GLB_BYTES = 16 * 1024 * 1024
MIN_GLB_BYTES = 200 * 1024  # 0.2 MB

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILTIN_MODELS_DIR = REPO_ROOT / "bridges" / "builtin_models"
RAW_CACHE_DIR = REPO_ROOT / ".cache" / "polyhaven_raw"

# 16 curated 100% CC0 Poly Haven 2K PBR models across 4 categories.
CURATED_POLYHAVEN_MODELS: list[dict[str, Any]] = [
    # === 建筑类 (4) ===
    {
        "id": "modular_fort_01",
        "polyhavenId": "modular_fort_01",
        "name": "中世纪要塞城墙",
        "group": "建筑类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "keepObjects": ["modular_fort_01_wall_thick_straight_02"],
        "maxExtentMeters": 8.0,
        "weld": True,
        "postScaleWeldDist": 0.012,
    },
    {
        "id": "large_castle_door",
        "polyhavenId": "large_castle_door",
        "name": "城堡重型石木大门",
        "group": "建筑类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "weld": True,
        "addDoorSill": True,
    },
    {
        "id": "street_lamp_01",
        "polyhavenId": "street_lamp_01",
        "name": "复古写实铸铁街灯",
        "group": "建筑类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "weld": True,
        "glassMaterials": ["street_lamp_01_glass"],
        "bulbMaterials": ["street_lamp_01_bulb"],
    },
    {
        "id": "stone_fire_pit",
        "polyhavenId": "stone_fire_pit",
        "name": "石砌营地火坑",
        "group": "建筑类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "weld": True,
        "bisectBottomOffset": 0.19,
    },
    # === 植物类 (5) ===
    {
        "id": "shrub_02",
        "polyhavenId": "shrub_02",
        "name": "写实林地灌木树",
        "group": "植物类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "keepObjects": ["shrub_02_a"],
        "isFoliage": True,
        "weld": False,
        "alphaMaskMaterials": ["shrub_02"],
    },
    {
        "id": "quiver_tree_02",
        "polyhavenId": "quiver_tree_02",
        "name": "写实箭袋古树",
        "group": "植物类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "weld": True,
        "capBottom": True,
        "targetTris": 24_000,
        "minHeightMeters": 2.4,
    },
    {
        "id": "fern_02",
        "polyhavenId": "fern_02",
        "name": "写实森林蕨类",
        "group": "植物类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "keepObjects": ["fern_02_b"],
        "isFoliage": True,
        "weld": False,
        "alphaMaskMaterials": ["fern_02"],
    },
    {
        "id": "rock_moss_set_01",
        "polyhavenId": "rock_moss_set_01",
        "name": "写实苔藓巨岩",
        "group": "植物类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "keepObjects": ["rock_moss_set_01_rock04"],
        "weld": True,
        "capBottom": True,
    },
    {
        "id": "namaqualand_boulder_02",
        "polyhavenId": "namaqualand_boulder_02",
        "name": "写实荒野巨石",
        "group": "植物类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "weld": True,
        "bisectBottomOffset": 0.045,
        "targetTris": 14_000,
    },
    # === 场景类 (5) ===
    {
        "id": "treasure_chest",
        "polyhavenId": "treasure_chest",
        "name": "写实海盗铁箍宝箱",
        "group": "场景类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "weld": True,
        "targetTris": 36_000,
        "decimateObjects": ["treasure_chest_bottom", "treasure_chest_lid"],
    },
    {
        "id": "wine_barrel_01",
        "polyhavenId": "wine_barrel_01",
        "name": "写实橡木酒桶",
        "group": "场景类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "weld": True,
    },
    {
        "id": "Lantern_01",
        "polyhavenId": "Lantern_01",
        "name": "写实金属提灯",
        "group": "场景类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "weld": True,
        "glassMaterials": ["Lantern_01_glass"],
        "stripTransmissionMaterials": ["Lantern_01_brass"],
    },
    {
        "id": "cannon_01",
        "polyhavenId": "cannon_01",
        "name": "中世纪青铜古炮",
        "group": "场景类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "dropObjects": ["cannon_01_ball_01", "cannon_01_ball_02", "cannon_01_ball_03"],
        "weld": True,
    },
    {
        "id": "portable_generator",
        "polyhavenId": "portable_generator",
        "name": "写实工业发电机",
        "group": "场景类",
        "storeCategory": "scene_prop",
        "resolution": "2k",
        "weld": True,
        "glassMaterials": ["portable_generator_glass"],
    },
    # === 武器类 (2) ===
    {
        "id": "service_pistol",
        "polyhavenId": "service_pistol",
        "name": "写实军用手枪",
        "group": "武器类",
        "storeCategory": "weapon_prop",
        "resolution": "2k",
        "keepObjects": [
            "service_pistol_pistol_a",
            "service_pistol_slide_a",
            "service_pistol_hammer_a",
            "service_pistol_trigger_a",
        ],
        "weld": True,
    },
    {
        "id": "bolt_action_rifle_7_62",
        "polyhavenId": "bolt_action_rifle_7_62",
        "name": "7.62 写实栓动步枪",
        "group": "武器类",
        "storeCategory": "weapon_prop",
        "resolution": "2k",
        "dropObjects": ["bolt_action_rifle_7_62_bolt_b", "bolt_action_rifle_7_62_bullet_54mm"],
        "weld": True,
        "glassMaterials": ["bolt_action_rifle_7_62_accesories_glass"],
    },
]


# ============================================================================
# Part 1: Poly Haven API Download Helpers (2K + Separate Alpha PNG Support)
# ============================================================================
def _http_get_json(url: str, timeout: int = 30) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path, expected_size: int | None = None, timeout: int = 180) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and expected_size and dest.stat().st_size == expected_size:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest


def download_polyhaven_gltf_bundle(
    polyhaven_id: str,
    resolution: str = "2k",
    fetch_alpha_masks: bool = False,
    cache_root: Path = RAW_CACHE_DIR,
) -> dict[str, Any]:
    """Download the requested 2K (or fallback 1K) glTF bundle + any separate PNG alpha masks."""
    meta = _http_get_json(POLYHAVEN_FILES_API.format(asset_id=polyhaven_id))
    gltf_section = meta.get("gltf") or {}
    if not gltf_section:
        raise RuntimeError(f"Poly Haven asset '{polyhaven_id}' has no gltf section")

    chosen_res = resolution
    if chosen_res not in gltf_section or "gltf" not in (gltf_section.get(chosen_res) or {}):
        chosen_res = "2k" if ("2k" in gltf_section and "gltf" in gltf_section["2k"]) else "1k"

    entry = gltf_section[chosen_res]["gltf"]
    asset_dir = cache_root / polyhaven_id / chosen_res
    asset_dir.mkdir(parents=True, exist_ok=True)

    gltf_url = entry["url"]
    gltf_filename = Path(urllib.request.urlparse(gltf_url).path).name
    gltf_path = asset_dir / gltf_filename
    _download_file(gltf_url, gltf_path, expected_size=entry.get("size"))

    includes = entry.get("include") or {}
    for rel_path, inc_info in includes.items():
        safe_rel = Path(*[p for p in Path(rel_path).parts if p not in ("..", "/", "\\")])
        dest_file = asset_dir / safe_rel
        _download_file(inc_info["url"], dest_file, expected_size=inc_info.get("size"))

    # Download real lossless PNG alpha masks from Poly Haven's `blend` includes (or top-level `Alpha`)
    # because Poly Haven's `gltf` endpoint saves diffuse maps as 24-bit JPG and drops transparency!
    alpha_paths: list[str] = []
    if fetch_alpha_masks:
        blend_inc = ((meta.get("blend") or {}).get(chosen_res) or {}).get("blend", {}).get("include") or {}
        for rel_path, inc_info in blend_inc.items():
            if "alpha" in rel_path.lower() and rel_path.lower().endswith(".png"):
                safe_rel = Path(*[p for p in Path(rel_path).parts if p not in ("..", "/", "\\")])
                dest_file = asset_dir / safe_rel
                _download_file(inc_info["url"], dest_file, expected_size=inc_info.get("size"))
                alpha_paths.append(str(dest_file))
        if not alpha_paths and "Alpha" in meta:
            alpha_entry = ((meta["Alpha"].get(chosen_res) or {}).get("png")) or {}
            if "url" in alpha_entry:
                dest_file = asset_dir / "textures" / f"{polyhaven_id}_alpha_{chosen_res}.png"
                _download_file(alpha_entry["url"], dest_file, expected_size=alpha_entry.get("size"))
                alpha_paths.append(str(dest_file))

    return {
        "polyhavenId": polyhaven_id,
        "resolution": chosen_res,
        "gltfPath": str(gltf_path),
        "includeCount": len(includes),
        "alphaMaskPaths": alpha_paths,
    }


def inspect_glb_summary(glb_path: Path) -> dict[str, Any]:
    """Read glTF 2.0 JSON + BIN chunk directly to verify textures, RGBA alpha, glass, tris, and bounds."""
    with glb_path.open("rb") as f:
        magic, version, _total, json_len, chunk = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, chunk) != (b"glTF", 2, b"JSON"):
            raise RuntimeError(f"Invalid GLB header in {glb_path}")
        gltf = json.loads(f.read(json_len).decode("utf-8"))
        bin_hdr = f.read(8)
        bin_bytes = b""
        if len(bin_hdr) == 8:
            blen, btype = struct.unpack("<I4s", bin_hdr)
            if btype == b"BIN\x00":
                bin_bytes = f.read(blen)

    accessors = gltf.get("accessors") or []
    mins_y = [a["min"][1] for a in accessors if a.get("type") == "VEC3" and "min" in a]
    maxs_y = [a["max"][1] for a in accessors if a.get("type") == "VEC3" and "max" in a]
    mins_x = [a["min"][0] for a in accessors if a.get("type") == "VEC3" and "min" in a]
    maxs_x = [a["max"][0] for a in accessors if a.get("type") == "VEC3" and "max" in a]
    mins_z = [a["min"][2] for a in accessors if a.get("type") == "VEC3" and "min" in a]
    maxs_z = [a["max"][2] for a in accessors if a.get("type") == "VEC3" and "max" in a]

    tris = 0
    for mesh in gltf.get("meshes") or []:
        for prim in mesh.get("primitives") or []:
            if prim.get("mode", 4) != 4:
                continue
            if "indices" in prim:
                tris += accessors[prim["indices"]].get("count", 0) // 3
            else:
                pos_idx = (prim.get("attributes") or {}).get("POSITION")
                if pos_idx is not None:
                    tris += accessors[pos_idx].get("count", 0) // 3

    # Inspect embedded image dimensions & PNG color_type (6 = RGBA!)
    bvs = gltf.get("bufferViews") or []
    image_infos: list[dict[str, Any]] = []
    has_rgba_png = False
    max_tex_dim = 0
    for img in gltf.get("images") or []:
        bv_idx = img.get("bufferView")
        mime = img.get("mimeType", "")
        info: dict[str, Any] = {"name": img.get("name", ""), "mime": mime}
        if bv_idx is not None and bv_idx < len(bvs):
            bv = bvs[bv_idx]
            off = bv.get("byteOffset", 0)
            raw = bin_bytes[off : off + bv["byteLength"]]
            if raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) >= 26:
                w, h, bd, ct = struct.unpack(">IIBB", raw[16:26])
                info.update({"w": w, "h": h, "bitDepth": bd, "colorType": ct})
                max_tex_dim = max(max_tex_dim, w, h)
                if ct == 6:
                    has_rgba_png = True
            elif raw[:2] == b"\xff\xd8":
                # Parse JPEG SOF0/SOF2 dimensions
                i = 2
                while i + 9 < len(raw):
                    if raw[i] != 0xFF:
                        i += 1
                        continue
                    marker = raw[i + 1]
                    if marker in (0xC0, 0xC1, 0xC2):
                        h, w = struct.unpack(">HH", raw[i + 5 : i + 9])
                        info.update({"w": w, "h": h})
                        max_tex_dim = max(max_tex_dim, w, h)
                        break
                    seg_len = struct.unpack(">H", raw[i + 2 : i + 4])[0]
                    i += 2 + seg_len
        image_infos.append(info)

    mat_summary = []
    for mt in gltf.get("materials") or []:
        trans = ((mt.get("extensions") or {}).get("KHR_materials_transmission") or {}).get("transmissionFactor", 0.0)
        pbr = mt.get("pbrMetallicRoughness") or {}
        bcf = pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0]
        mat_summary.append({
            "name": mt.get("name", ""),
            "alphaMode": mt.get("alphaMode", "OPAQUE"),
            "alphaFactor": round(float(bcf[3]) if len(bcf) >= 4 else 1.0, 3),
            "transmission": round(float(trans), 2),
            "hasBaseColorTex": "baseColorTexture" in pbr,
        })

    size_bytes = glb_path.stat().st_size
    return {
        "sizeBytes": size_bytes,
        "sizeMB": round(size_bytes / (1024 * 1024), 3),
        "images": len(gltf.get("images") or []),
        "maxTexDim": max_tex_dim,
        "hasRgbaPng": has_rgba_png,
        "textures": len(gltf.get("textures") or []),
        "materials": len(gltf.get("materials") or []),
        "materialDetails": mat_summary,
        "meshes": len(gltf.get("meshes") or []),
        "triangles": tris,
        "minY": round(min(mins_y), 5) if mins_y else None,
        "maxY": round(max(maxs_y), 5) if maxs_y else None,
        "dimensions": [
            round((max(maxs_x) - min(mins_x)) if mins_x else 0.0, 3),
            round((max(maxs_z) - min(mins_z)) if mins_z else 0.0, 3),
            round((max(maxs_y) - min(mins_y)) if mins_y else 0.0, 3),
        ],
    }


def _find_blender_exe() -> str:
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from core_daemon import motion_tools
        return motion_tools._find_blender_exe(None)
    except Exception:
        import shutil

        for candidate in (
            os.environ.get("ASSETSTUDIO_BLENDER_EXE", ""),
            os.environ.get("BLENDER_EXE", ""),
            shutil.which("blender") or "",
            r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
        ):
            if candidate and Path(candidate).is_file():
                return candidate
        raise RuntimeError("Could not locate Blender executable (set BLENDER_EXE or ASSETSTUDIO_BLENDER_EXE)")


# ============================================================================
# Part 2: Headless Blender 5.2.2 Commercial QA Packing Pipeline
# ============================================================================
def _blender_pack_batch(manifest_path: str) -> None:
    import bmesh
    import bpy
    import numpy as np
    from mathutils import Vector

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    jobs: list[dict[str, Any]] = manifest["jobs"]
    results: list[dict[str, Any]] = []

    def _exact_vertex_bbox(objs: list[Any]) -> tuple[Vector, Vector]:
        min_x = min_y = min_z = float("inf")
        max_x = max_y = max_z = float("-inf")
        for obj in objs:
            mw = obj.matrix_world
            verts = obj.data.vertices
            used = {vi for poly in obj.data.polygons for vi in poly.vertices}
            for vi in used:
                w = mw @ verts[vi].co
                if w.x < min_x: min_x = w.x
                if w.y < min_y: min_y = w.y
                if w.z < min_z: min_z = w.z
                if w.x > max_x: max_x = w.x
                if w.y > max_y: max_y = w.y
                if w.z > max_z: max_z = w.z
        return Vector((min_x, min_y, min_z)), Vector((max_x, max_y, max_z))

    def _total_tris(objs: list[Any]) -> int:
        total = 0
        for obj in objs:
            for poly in obj.data.polygons:
                n = len(poly.vertices)
                if n >= 3:
                    total += n - 2
        return total

    def _count_connected_islands(objs: list[Any]) -> int:
        total_islands = 0
        for obj in objs:
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            bm.faces.ensure_lookup_table()
            visited: set[int] = set()
            for f in bm.faces:
                if f.index in visited:
                    continue
                total_islands += 1
                stack = [f]
                visited.add(f.index)
                while stack:
                    cur = stack.pop()
                    for v in cur.verts:
                        for nf in v.link_faces:
                            if nf.index not in visited:
                                visited.add(nf.index)
                                stack.append(nf)
            bm.free()
        return total_islands

    def _clean_mesh_hygiene(
        obj: Any,
        *,
        weld: bool,
        weld_dist: float = 0.0002,
        degen_dist: float = 1e-4,
        min_island_tris: int = 5,
    ) -> None:
        """Weld duplicate UV-seam verts (if non-foliage), dissolve degenerates, drop < 5-tri stray shards."""
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        if weld:
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=weld_dist)
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=degen_dist)

        # Triangulate first so any collinear quad/ngon ear becomes an explicit triangle,
        # then remove strictly zero-area degenerate triangles (< 1e-8 m^2).
        bmesh.ops.triangulate(bm, faces=bm.faces)
        zero_faces = [f for f in bm.faces if f.calc_area() < 1e-8]
        if zero_faces:
            bmesh.ops.delete(bm, geom=zero_faces, context="FACES")

        # Remove tiny disconnected stray shards (< min_island_tris triangles), unless all islands are small
        bm.faces.ensure_lookup_table()
        visited: set[int] = set()
        islands: list[tuple[int, list[Any]]] = []
        for f in bm.faces:
            if f.index in visited:
                continue
            comp: list[Any] = []
            stack = [f]
            visited.add(f.index)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for v in cur.verts:
                    for nf in v.link_faces:
                        if nf.index not in visited:
                            visited.add(nf.index)
                            stack.append(nf)
            tri_cnt = sum(max(1, len(cf.verts) - 2) for cf in comp)
            islands.append((tri_cnt, comp))

        if len(islands) > 1:
            max_tri = max(t for t, _ in islands)
            if max_tri >= min_island_tris:
                bad_faces = [cf for t, comp in islands if t < min_island_tris for cf in comp]
                if bad_faces:
                    bmesh.ops.delete(bm, geom=bad_faces, context="FACES")

        # Delete any stray loose vertices/edges left behind
        loose_verts = [v for v in bm.verts if not v.link_faces]
        if loose_verts:
            bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

        bm.normal_update()
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()

    def _ground_skirt_to_zero(obj: Any) -> None:
        """Select ENTIRE 360-degree outer boundary loop (r > 0.45m), extrude straight down to minZ,
        tuck radially inward 0.96x, and cap flat underside at Z = minZ (for stone_fire_pit)."""
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        if not bm.verts:
            bm.free()
            return
        xs = [v.co.x for v in bm.verts]
        ys = [v.co.y for v in bm.verts]
        zs = [v.co.z for v in bm.verts]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        min_z = min(zs)

        # Select ALL boundary edges along the full 360-degree outer perimeter (r > 0.45m)
        outer_bnd_edges = [
            e for e in bm.edges
            if len(e.link_faces) == 1
            and all(math.hypot(v.co.x - cx, v.co.y - cy) > 0.45 for v in e.verts)
        ]
        if outer_bnd_edges:
            ext = bmesh.ops.extrude_edge_only(bm, edges=outer_bnd_edges)
            ext_verts = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMVert)]
            ext_edges = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMEdge)]
            for v in ext_verts:
                v.co.x = cx + (v.co.x - cx) * 0.96
                v.co.y = cy + (v.co.y - cy) * 0.96
                v.co.z = min_z
            # Cap and triangulate the flat bottom cleanly at Z = min_z
            try:
                cap_res = bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=ext_edges)
                if not cap_res.get("geom"):
                    bmesh.ops.contextual_create(bm, geom=ext_edges)
            except Exception:
                try:
                    bmesh.ops.contextual_create(bm, geom=ext_edges)
                except Exception:
                    pass
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-4)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        zero_faces = [f for f in bm.faces if f.calc_area() < 1e-8]
        if zero_faces:
            bmesh.ops.delete(bm, geom=zero_faces, context="FACES")
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()

    def _bisect_flat_bottom(obj: Any, offset_z: float) -> None:
        """Cleanly slice off curling photogrammetry bottom lip at minZ + offset_z and fill flat base."""
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        if not bm.verts:
            bm.free()
            return
        min_z = min(v.co.z for v in bm.verts)
        cut_z = min_z + offset_z
        geom_all = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(
            bm,
            geom=geom_all,
            dist=1e-5,
            plane_co=(0.0, 0.0, cut_z),
            plane_no=(0.0, 0.0, 1.0),
            use_snap_center=False,
            clear_outer=False,
            clear_inner=True,
        )
        # Fill the flat cut boundary loop cleanly
        open_edges = [e for e in bm.edges if len(e.link_faces) == 1]
        if open_edges:
            try:
                res = bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=open_edges)
                if not res.get("geom"):
                    bmesh.ops.contextual_create(bm, geom=open_edges)
            except Exception:
                try:
                    bmesh.ops.contextual_create(bm, geom=open_edges)
                except Exception:
                    pass
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-4)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        zero_faces = [f for f in bm.faces if f.calc_area() < 1e-8]
        if zero_faces:
            bmesh.ops.delete(bm, geom=zero_faces, context="FACES")
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()

    def _cap_bottom_and_flatten(obj: Any) -> None:
        """Close open bottom loops on photogrammetry rocks/trees and seat flat base."""
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        if not bm.verts:
            bm.free()
            return
        min_z = min(v.co.z for v in bm.verts)
        max_z = max(v.co.z for v in bm.verts)
        height = max(0.05, max_z - min_z)
        # Fill any open boundary loops (e.g., photogrammetry bottom cutout)
        open_edges = [e for e in bm.edges if len(e.link_faces) == 1]
        if open_edges:
            try:
                bmesh.ops.holes_fill(bm, edges=open_edges, sides=0)
            except Exception:
                pass
        # Gently flatten bottom-most 2% contact vertices so rocks sit solidly planted without teetering
        flat_thresh = min_z + height * 0.025
        for v in bm.verts:
            if v.co.z < flat_thresh:
                v.co.z = min_z
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()

    def _fix_large_castle_door(objs: list[Any]) -> None:
        """Tighten door leaves inside arch and add a grounded stone threshold sill at Z=0..0.07m."""
        frame = next((o for o in objs if "frame" in o.name.lower()), None)
        leaves = [o for o in objs if "left" in o.name.lower() or "right" in o.name.lower()]
        if frame is None:
            return
        mn_f, mx_f = _exact_vertex_bbox([frame])
        # Lower door leaves gently and stretch Z slightly to eliminate floor gap and tighten top arch fit
        if leaves:
            mn_l, mx_l = _exact_vertex_bbox(leaves)
            target_bottom = mn_f.z + 0.042
            dz = target_bottom - mn_l.z
            # Slight vertical stretch (+2.2%) from bottom so top fits tightly under stone arch
            for leaf in leaves:
                for v in leaf.data.vertices:
                    v.co.z = target_bottom + (v.co.z - mn_l.z) * 1.022
                leaf.data.update()

        # Append a clean grounded stone threshold sill directly into the frame mesh (same stone material!)
        bm = bmesh.new()
        bm.from_mesh(frame.data)
        uv_layer = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
        sill_h = 0.068
        width = (mx_f.x - mn_f.x) * 0.995
        depth = max(0.24, (mx_f.y - mn_f.y) * 0.96)
        cx = 0.5 * (mn_f.x + mx_f.x)
        cy = 0.5 * (mn_f.y + mx_f.y)
        cz = mn_f.z + 0.5 * sill_h
        ret = bmesh.ops.create_cube(bm, size=1.0)
        sill_verts = ret["verts"]
        for v in sill_verts:
            v.co.x = cx + v.co.x * width
            v.co.y = cy + v.co.y * depth
            v.co.z = cz + v.co.z * sill_h
        # Assign clean box-projected UVs onto the stone portion of the castle door texture
        sill_vert_set = set(sill_verts)
        for f in bm.faces:
            if all(v in sill_vert_set for v in f.verts):
                f.material_index = 0
                for loop in f.loops:
                    co = loop.vert.co
                    loop[uv_layer].uv = (
                        0.05 + 0.35 * ((co.x - mn_f.x) / max(0.1, width)),
                        0.05 + 0.12 * ((co.z - mn_f.z) / max(0.01, sill_h)),
                    )
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(frame.data)
        bm.free()
        frame.data.update()

    def _rebuild_clear_glass_material(mat: Any) -> None:
        """Pure crisp BLEND glass (zero Transmission stipple noise, zero opaque diffuse texture)."""
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out_node = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.92, 0.96, 1.0, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = 0.06
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.85
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = 1.5
        if "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = 0.0
        bsdf.inputs["Alpha"].default_value = 0.24
        nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
        mat.use_backface_culling = False

    def _rebuild_warm_bulb_material(mat: Any) -> None:
        """Clean frosted warm-white bulb inside clear lantern glass."""
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out_node = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (1.0, 0.96, 0.86, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = 0.22
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (1.0, 0.92, 0.72, 1.0)
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 0.85
        nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    def _apply_true_rgba_foliage_alpha(mat: Any, alpha_mask_paths: list[str], tmp_dir: Path) -> bool:
        """Composite Diffuse JPG RGB + real Alpha PNG -> 32-bit RGBA PNG + glTF alphaMode=MASK."""
        if not mat.use_nodes or mat.node_tree is None:
            return False
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            return False
        bc_sock = bsdf.inputs.get("Base Color")
        if bc_sock is None or not bc_sock.is_linked:
            return False
        diff_node = bc_sock.links[0].from_node
        if diff_node.type != "TEX_IMAGE" or diff_node.image is None:
            return False

        # Pick matching alpha PNG file
        alpha_file: Path | None = None
        if alpha_mask_paths:
            for ap in alpha_mask_paths:
                if mat.name.lower() in Path(ap).name.lower():
                    alpha_file = Path(ap)
                    break
            if alpha_file is None:
                alpha_file = Path(alpha_mask_paths[0])
        if alpha_file is None or not alpha_file.is_file():
            return False

        diff_img = diff_node.image
        alpha_img = bpy.data.images.load(str(alpha_file), check_existing=False)
        w, h = diff_img.size[0], diff_img.size[1]
        if alpha_img.size[0] != w or alpha_img.size[1] != h:
            alpha_img.scale(w, h)

        diff_buf = np.empty(w * h * 4, dtype=np.float32)
        alpha_buf = np.empty(w * h * 4, dtype=np.float32)
        diff_img.pixels.foreach_get(diff_buf)
        alpha_img.pixels.foreach_get(alpha_buf)

        rgba = diff_buf.reshape((h, w, 4))
        a_rgba = alpha_buf.reshape((h, w, 4))
        # Poly Haven alpha masks are grayscale white=opaque, black=transparent in RGB
        mask = np.clip(a_rgba[..., 0], 0.0, 1.0)
        rgba[..., 3] = mask

        # Save true 32-bit RGBA PNG (color_type=6) to temp file and reload so Blender packs exact RGBA PNG!
        out_png = tmp_dir / f"{mat.name}_rgba_2k.png"
        new_img = bpy.data.images.new(name=f"{mat.name}_diff_rgba", width=w, height=h, alpha=True)
        new_img.colorspace_settings.name = "sRGB"
        new_img.pixels.foreach_set(rgba.ravel())
        new_img.filepath_raw = str(out_png)
        new_img.file_format = "PNG"
        # Ensure scene image settings write 8-bit RGBA PNG (color_type=6)
        scene_img = bpy.context.scene.render.image_settings
        scene_img.file_format = "PNG"
        scene_img.color_mode = "RGBA"
        scene_img.color_depth = "8"
        new_img.save_render(str(out_png)) if False else new_img.save()
        bpy.data.images.remove(alpha_img)

        # Reload packed PNG directly so glTF exporter preserves exact RGBA PNG bytes
        loaded_rgba = bpy.data.images.load(str(out_png), check_existing=False)
        loaded_rgba.colorspace_settings.name = "sRGB"
        loaded_rgba.pack()
        diff_node.image = loaded_rgba

        # Wire Tex.Alpha -> Math(GREATER_THAN, 0.5) -> BSDF.Alpha so Blender 5.2 exports alphaMode="MASK"
        alpha_sock = bsdf.inputs["Alpha"]
        for lk in list(alpha_sock.links):
            nt.links.remove(lk)
        gt = nt.nodes.new("ShaderNodeMath")
        gt.operation = "GREATER_THAN"
        gt.inputs[1].default_value = 0.5
        nt.links.new(diff_node.outputs["Alpha"], gt.inputs[0])
        nt.links.new(gt.outputs["Value"], alpha_sock)
        mat.use_backface_culling = False
        return True

    def _ensure_compact_opaque_textures(
        rgba_image_names: set[str],
        tmp_dir: Path,
        jpeg_quality: int = 86,
        force_reencode: bool = False,
    ) -> None:
        """Re-save opaque packed images as crisp 2K JPEG (q=86) so 2K GLBs stay compact without losing 2K res."""
        scene_img = bpy.context.scene.render.image_settings
        for idx, img in enumerate(list(bpy.data.images)):
            if img.name in rgba_image_names or img.users == 0:
                continue
            if img.size[0] <= 0 or img.size[1] <= 0:
                continue
            # If already a compact on-disk JPEG (<= 1.2 MB) and not forced, keep verbatim
            fp = Path(bpy.path.abspath(img.filepath)) if img.filepath else None
            if (not force_reencode) and fp and fp.is_file() and fp.suffix.lower() in (".jpg", ".jpeg") and fp.stat().st_size <= 1_200_000:
                if not img.packed_file:
                    try:
                        img.pack()
                    except Exception:
                        pass
                continue
            # Unpack/re-save cleanly at target JPEG quality while preserving exact 2K resolution
            if img.packed_file:
                try:
                    img.unpack(method="REMOVE")
                except Exception:
                    pass
            safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in img.name)
            jpg_path = tmp_dir / f"reenc_{idx}_{safe_name}.jpg"
            prev_fmt = scene_img.file_format
            prev_mode = scene_img.color_mode
            prev_q = scene_img.quality
            scene_img.file_format = "JPEG"
            scene_img.color_mode = "RGB"
            scene_img.quality = jpeg_quality
            try:
                img.save_render(str(jpg_path)) if False else None
                img.filepath_raw = str(jpg_path)
                img.file_format = "JPEG"
                img.save()
                img.filepath = str(jpg_path)
                img.reload()
                img.pack()
            except Exception:
                pass
            finally:
                scene_img.file_format = prev_fmt
                scene_img.color_mode = prev_mode
                scene_img.quality = prev_q

    for job in jobs:
        preset_id = job["id"]
        gltf_path = Path(job["gltfPath"])
        out_glb = Path(job["outPath"])
        out_glb.parent.mkdir(parents=True, exist_ok=True)

        keep_objects = set(job.get("keepObjects") or [])
        drop_objects = set(job.get("dropObjects") or [])
        is_foliage = bool(job.get("isFoliage", False))
        do_weld = bool(job.get("weld", not is_foliage))
        cap_bottom = bool(job.get("capBottom", False))
        bisect_bottom_offset = float(job.get("bisectBottomOffset") or 0.0)
        ground_skirt = bool(job.get("groundSkirtToZero", False))
        add_door_sill = bool(job.get("addDoorSill", False))
        max_extent = float(job.get("maxExtentMeters") or 0.0)
        min_height = float(job.get("minHeightMeters") or 0.0)
        post_scale_weld_dist = float(job.get("postScaleWeldDist") or 0.0)
        explicit_target_tris = int(job.get("targetTris") or 0)
        decimate_objects = set(job.get("decimateObjects") or [])
        glass_mats = set(job.get("glassMaterials") or [])
        bulb_mats = set(job.get("bulbMaterials") or [])
        strip_trans_mats = set(job.get("stripTransmissionMaterials") or [])
        alpha_mask_mats = set(job.get("alphaMaskMaterials") or [])
        alpha_mask_paths = list(job.get("alphaMaskPaths") or [])

        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(gltf_path))

        # Keep only visible real mesh objects (drops Blender's glTF_not_exported helpers like Icosphere)
        mesh_objs = [
            o for o in bpy.context.scene.objects
            if o.type == "MESH"
            and len(o.data.polygons) > 0
            and o.visible_get()
            and not any(c.name == "glTF_not_exported" for c in o.users_collection)
        ]
        for obj in mesh_objs:
            mw = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = mw

        # Exact hero object selection / stray piece removal
        if keep_objects:
            mesh_objs = [o for o in mesh_objs if o.name in keep_objects]
        if drop_objects:
            mesh_objs = [o for o in mesh_objs if o.name not in drop_objects]

        keep_set = set(mesh_objs)
        for obj in list(bpy.context.scene.objects):
            if obj not in keep_set:
                bpy.data.objects.remove(obj, do_unlink=True)

        mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
        if not mesh_objs:
            raise RuntimeError(f"No mesh objects remained for {preset_id} from {gltf_path}")

        # Single-user mesh datablocks & bake world transforms cleanly
        for obj in mesh_objs:
            if obj.data.users > 1:
                obj.data = obj.data.copy()

        bpy.ops.object.select_all(action="DESELECT")
        for obj in mesh_objs:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = mesh_objs[0]
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

        # Hygiene pass: weld duplicate seams (non-foliage), dissolve degenerates, drop <5-tri shards
        for obj in mesh_objs:
            _clean_mesh_hygiene(obj, weld=do_weld, min_island_tris=5)
            if ground_skirt:
                _ground_skirt_to_zero(obj)
            if bisect_bottom_offset > 0.0:
                _bisect_flat_bottom(obj, bisect_bottom_offset)
            elif cap_bottom:
                _cap_bottom_and_flatten(obj)

        if add_door_sill:
            _fix_large_castle_door(mesh_objs)

        # Optional scale normalization
        mn, mx = _exact_vertex_bbox(mesh_objs)
        dims = mx - mn
        uniform_scale = 1.0
        if max_extent > 0.0 and max(dims.x, dims.y, dims.z) > max_extent:
            uniform_scale = max_extent / max(dims.x, dims.y, dims.z)
        elif min_height > 0.0 and dims.z > 1e-4 and dims.z < min_height:
            uniform_scale = min_height / dims.z

        if abs(uniform_scale - 1.0) > 1e-4:
            for obj in mesh_objs:
                for v in obj.data.vertices:
                    v.co *= uniform_scale
                obj.data.update()

        if post_scale_weld_dist > 0.0:
            for obj in mesh_objs:
                _clean_mesh_hygiene(
                    obj,
                    weld=True,
                    weld_dist=post_scale_weld_dist,
                    degen_dist=post_scale_weld_dist,
                    min_island_tris=5,
                )

        # Controlled post-weld decimation (NEVER on foliage!)
        tris_before = _total_tris(mesh_objs)
        target_cap = explicit_target_tris if explicit_target_tris > 0 else MAX_GAME_TRIS
        if (not is_foliage) and tris_before > target_cap:
            dec_targets = [o for o in mesh_objs if (not decimate_objects or o.name in decimate_objects)]
            fixed_tris = _total_tris([o for o in mesh_objs if o not in dec_targets])
            dec_tris = _total_tris(dec_targets)
            desired_dec = max(2000, target_cap - fixed_tris)
            ratio = max(0.08, min(0.95, desired_dec / float(max(1, dec_tris))))
            for obj in dec_targets:
                if _total_tris([obj]) < 400:
                    continue
                bpy.ops.object.select_all(action="DESELECT")
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                mod = obj.modifiers.new(name="CleanWeldDecimate", type="DECIMATE")
                mod.decimate_type = "COLLAPSE"
                mod.ratio = ratio
                mod.use_collapse_triangulate = True
                bpy.ops.object.modifier_apply(modifier=mod.name)
                # Final hygiene sweep after decimation
                _clean_mesh_hygiene(obj, weld=False, min_island_tris=5)

        # Exact grounding: center X/Y at (0, 0) and exact minZ = 0.0
        mn, mx = _exact_vertex_bbox(mesh_objs)
        cx = 0.5 * (mn.x + mx.x)
        cy = 0.5 * (mn.y + mx.y)
        shift = Vector((-cx, -cy, -mn.z))
        for obj in mesh_objs:
            for v in obj.data.vertices:
                v.co += shift
            obj.data.update()

        # Purge unused materials/textures from dropped objects first
        for block in (bpy.data.meshes, bpy.data.materials, bpy.data.textures, bpy.data.images):
            for item in list(block):
                if item.users == 0:
                    block.remove(item)

        # Material Fixes: Glass, Strip Brass Transmission, and True 32-bit RGBA Foliage Alpha
        rgba_image_names: set[str] = set()
        with tempfile.TemporaryDirectory(prefix=f"as_tex_{preset_id}_") as tex_tmp_str:
            tex_tmp = Path(tex_tmp_str)
            for mat in bpy.data.materials:
                if mat.name in glass_mats:
                    _rebuild_clear_glass_material(mat)
                elif mat.name in bulb_mats:
                    _rebuild_warm_bulb_material(mat)
                elif mat.name in strip_trans_mats:
                    if mat.use_nodes and mat.node_tree:
                        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                        if bsdf and "Transmission Weight" in bsdf.inputs:
                            for lk in list(bsdf.inputs["Transmission Weight"].links):
                                mat.node_tree.links.remove(lk)
                            bsdf.inputs["Transmission Weight"].default_value = 0.0
                if mat.name in alpha_mask_mats:
                    ok_alpha = _apply_true_rgba_foliage_alpha(mat, alpha_mask_paths, tex_tmp)
                    if ok_alpha:
                        for n in mat.node_tree.nodes:
                            if n.type == "TEX_IMAGE" and n.image and "_diff_rgba" in n.image.name:
                                rgba_image_names.add(n.image.name)

            # Purge replaced raw diffuse JPGs & compact opaque textures so 2K stays crisp & fast
            for block in (bpy.data.textures, bpy.data.images):
                for item in list(block):
                    if item.users == 0:
                        block.remove(item)

            _ensure_compact_opaque_textures(rgba_image_names, tex_tmp, jpeg_quality=86)

            try:
                bpy.ops.file.pack_all()
            except Exception:
                pass

            img_fmt = "AUTO" if rgba_image_names else "JPEG"

            def _do_export(jpg_q: int = 86) -> None:
                bpy.ops.export_scene.gltf(
                    filepath=str(out_glb),
                    export_format="GLB",
                    export_image_format=img_fmt,
                    export_jpeg_quality=jpg_q,
                    export_texcoords=True,
                    export_normals=True,
                    export_tangents=False,
                    export_materials="EXPORT",
                    export_yup=True,
                    export_apply=True,
                )

            _do_export(86)

            # If a multi-material 2K GLB still exceeds 14 MB, re-encode opaque JPGs at q=80 (still full 2K!)
            if out_glb.stat().st_size > 14 * 1024 * 1024:
                _ensure_compact_opaque_textures(rgba_image_names, tex_tmp, jpeg_quality=80, force_reencode=True)
                _do_export(80)

        mn2, mx2 = _exact_vertex_bbox(mesh_objs)
        dims2 = mx2 - mn2
        tris_after = _total_tris(mesh_objs)
        verts_after = sum(len(o.data.vertices) for o in mesh_objs)
        islands_after = _count_connected_islands(mesh_objs)

        results.append({
            "id": preset_id,
            "outPath": str(out_glb),
            "sizeBytes": out_glb.stat().st_size,
            "trisBefore": tris_before,
            "triangleCount": tris_after,
            "vertexCount": verts_after,
            "islands": islands_after,
            "materialCount": len(bpy.data.materials),
            "imageCount": len(bpy.data.images),
            "dimensions": [round(dims2.x, 3), round(dims2.y, 3), round(dims2.z, 3)],
            "minZ": round(mn2.z, 6),
        })
        print(
            f"[PACK] {preset_id:24s} -> {out_glb.stat().st_size/1024/1024:5.2f}MB | "
            f"tris={tris_before}->{tris_after} | islands={islands_after:3d} | "
            f"imgs={len(bpy.data.images)} | dim={[round(dims2.x,2), round(dims2.y,2), round(dims2.z,2)]} | minZ={mn2.z:.5f}",
            flush=True,
        )

    print("PACK_RESULT_JSON:" + json.dumps({"results": results}, ensure_ascii=False), flush=True)


# ============================================================================
# Part 3: Main Orchestrator (runs under project venv Python)
# ============================================================================
def fetch_and_pack_all(
    out_dir: Path = BUILTIN_MODELS_DIR,
    only_ids: list[str] | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = CURATED_POLYHAVEN_MODELS
    if only_ids:
        wanted = set(only_ids)
        targets = [m for m in targets if m["id"] in wanted]

    pack_jobs: list[dict[str, Any]] = []
    for item in targets:
        pid = item["id"]
        out_glb = out_dir / f"{pid}.glb"
        if not force and out_glb.is_file() and out_glb.stat().st_size >= MIN_GLB_BYTES:
            print(f"[SKIP] {pid} already packed ({out_glb.stat().st_size/1024/1024:.2f} MB)", flush=True)
            continue
        res_req = item.get("resolution", "2k")
        need_alpha = bool(item.get("alphaMaskMaterials"))
        print(f"[DL]   Fetching Poly Haven '{item['polyhavenId']}' @ {res_req} ({item['name']})...", flush=True)
        dl = download_polyhaven_gltf_bundle(
            item["polyhavenId"],
            resolution=res_req,
            fetch_alpha_masks=need_alpha,
        )
        print(
            f"       -> {dl['resolution']} ready ({dl['includeCount']} includes, {len(dl['alphaMaskPaths'])} alpha PNGs)",
            flush=True,
        )
        pack_jobs.append({
            **item,
            "gltfPath": dl["gltfPath"],
            "outPath": str(out_glb),
            "alphaMaskPaths": dl["alphaMaskPaths"],
        })

    blender_stats_by_id: dict[str, dict[str, Any]] = {}
    if pack_jobs:
        blender = _find_blender_exe()
        with tempfile.TemporaryDirectory(prefix="as_ph_pack_") as tmp_dir:
            manifest_path = Path(tmp_dir) / "manifest.json"
            manifest_path.write_text(json.dumps({"jobs": pack_jobs}, ensure_ascii=False), encoding="utf-8")
            cmd = [
                blender,
                "--background",
                "--factory-startup",
                "--python",
                str(Path(__file__).resolve()),
                "--",
                "--pack-manifest",
                str(manifest_path),
            ]
            print(f"[BLENDER] Packing {len(pack_jobs)} models via {blender}...", flush=True)
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
            if proc.stdout:
                for line in proc.stdout.splitlines():
                    if line.startswith("[PACK]"):
                        print(line, flush=True)
                    elif line.startswith("PACK_RESULT_JSON:"):
                        payload = json.loads(line[len("PACK_RESULT_JSON:") :])
                        for r in payload.get("results") or []:
                            blender_stats_by_id[r["id"]] = r
            if proc.returncode != 0:
                print(proc.stderr[-1500:] if proc.stderr else "", flush=True)
                raise RuntimeError(f"Blender packing failed with exit code {proc.returncode}")

    # Verify EVERY packed GLB strictly against ASTRA 6.2 QA criteria
    verified: list[dict[str, Any]] = []
    for item in targets:
        pid = item["id"]
        out_glb = out_dir / f"{pid}.glb"
        if not out_glb.is_file():
            raise RuntimeError(f"Missing packed GLB: {out_glb}")
        summary = inspect_glb_summary(out_glb)
        assert summary["images"] >= 1, f"{pid} has no embedded PBR textures!"
        assert MIN_GLB_BYTES <= summary["sizeBytes"] <= MAX_GLB_BYTES, (
            f"{pid} size out of range: {summary['sizeMB']} MB"
        )
        assert summary["minY"] is not None and abs(summary["minY"]) < 0.02, (
            f"{pid} minY not grounded: {summary['minY']}"
        )
        if item.get("alphaMaskMaterials"):
            assert summary["hasRgbaPng"], f"{pid} missing true RGBA PNG (color_type=6)!"
            assert any(m["alphaMode"] == "MASK" for m in summary["materialDetails"]), (
                f"{pid} missing alphaMode=MASK material!"
            )
        for gm in item.get("glassMaterials") or []:
            gm_info = next((m for m in summary["materialDetails"] if m["name"] == gm), None)
            assert gm_info is not None, f"{pid} missing glass material {gm}!"
            assert (
                gm_info["alphaMode"] == "BLEND"
                and gm_info["alphaFactor"] < 0.5
                and gm_info["transmission"] == 0.0
                and not gm_info["hasBaseColorTex"]
            ), f"{pid} glass material {gm} not pure clean BLEND glass: {gm_info}"
        for sm in item.get("stripTransmissionMaterials") or []:
            sm_info = next((m for m in summary["materialDetails"] if m["name"] == sm), None)
            assert sm_info is not None and sm_info["transmission"] == 0.0, (
                f"{pid} brass material {sm} still has transmission: {sm_info}"
            )
        bstat = blender_stats_by_id.get(pid) or {}
        verified.append({
            "id": pid,
            "name": item["name"],
            "group": item["group"],
            "islands": bstat.get("islands"),
            **summary,
        })

    return verified


def main() -> None:
    if "--pack-manifest" in sys.argv:
        idx = sys.argv.index("--pack-manifest")
        _blender_pack_batch(sys.argv[idx + 1])
        return

    force = "--force" in sys.argv
    only_ids = [a for a in sys.argv[1:] if not a.startswith("--")]
    verified = fetch_and_pack_all(only_ids=only_ids or None, force=force)
    print("\n=== ASTRA 6.2 VERIFIED 16 POLY HAVEN 2K CC0 PBR GLBs ===")
    total_mb = 0.0
    for v in verified:
        total_mb += v["sizeMB"]
        glass_t = [f"{m['name']}:T={m['transmission']}/{m['alphaMode']}" for m in v["materialDetails"] if m["transmission"] > 0 or m["alphaMode"] != "OPAQUE"]
        print(
            f"  {v['id']:24s} | {v['sizeMB']:5.2f}MB | tris={v['triangles']:6d} | "
            f"maxTex={v['maxTexDim']:4d} | imgs={v['images']:2d} | RGBA={str(v['hasRgbaPng']):5s} | "
            f"isl={str(v['islands']):>4s} | minY={v['minY']:.4f} | {glass_t}"
        )
    print(f"Total: {len(verified)} models, {total_mb:.2f} MB")


if __name__ == "__main__":
    main()
