"""AssetStudio 3D model presets: three bundled samples, the cloud catalogue, and the PBR variant engine.

  - The samples ``treasure_chest``, ``cannon_01`` and ``large_castle_door`` ship as plain GLBs in
    ``bridges/builtin_models`` with their joint declarations and work without an account.
  - Every other model preset (the Poly Haven CC0 scans, the official drops) comes from the cloud catalogue through
    ``preset_store``: it needs a login, is cached encrypted, and is decrypted in memory when used.
  - ``list_model_presets(group=None)``: samples plus catalogue entries with access and download state.
  - ``generate_builtin_model(store, preset_id, params=None, name=None)``: default params import the preset as is;
    other params compile a PBR-preserving variant with Blender (on a private temporary copy, removed afterwards).
  - ``generate_asset_variant`` tweaks any GLB in the store; ``reset_and_seed_workspace`` resets a demo workspace.
"""
from __future__ import annotations

import json
import struct
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from . import motion_library, motion_tools, preset_store, scenes
from .i18n import display_tags, tr
from .store import Problem, Store


_REPO_ROOT = Path(__file__).resolve().parent.parent
BUILTIN_MODELS_DIR = _REPO_ROOT / "bridges" / "builtin_models"
_VARIANT_SCRIPT = _REPO_ROOT / "bridges" / "blender_pbr_variant.py"

POLYHAVEN_CREDIT = "CC0 · Poly Haven"

# Matches ProceduralModelDrawer.tsx filter tabs cleanly.
MODEL_GROUPS: tuple[str, ...] = ("建筑类", "植物类", "场景类", "武器类")

# Demo workspace motions. They come from the catalogue, so a logged-out reset seeds none of them.
DEFAULT_SEED_MOTION_IDS: tuple[str, ...] = (
    "casual_idle_breath",
    "walk_cycle",
    "run_cycle",
    "jump_land",
    "sword_slash",
    "staff_idle_breath",
)


def _num_param(
    key: str,
    label: str,
    default: float,
    lo: float,
    hi: float,
    step: float = 0.05,
    unit: str = "",
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "type": "number",
        "min": lo,
        "max": hi,
        "step": step,
        "default": round(float(default), 4),
        "unit": unit,
    }


def _int_param(
    key: str,
    label: str,
    default: int,
    lo: int,
    hi: int,
    step: int = 1,
    unit: str = "",
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "type": "integer",
        "min": int(lo),
        "max": int(hi),
        "step": int(step),
        "default": int(default),
        "unit": unit,
    }


def build_pbr_variant_schema() -> list[dict[str, Any]]:
    """Standardized 11-control PBR-preserving parametric schema (UI-renderable sliders)."""
    return [
        _num_param("scale", "整体尺寸", 1.0, 0.4, 2.5, 0.05, "×"),
        _num_param("heightScale", "高度比例", 1.0, 0.5, 2.0, 0.05, "×"),
        _num_param("widthScale", "宽厚比例", 1.0, 0.5, 2.0, 0.05, "×"),
        _num_param("hueShift", "色相偏移", 0.0, -0.5, 0.5, 0.02, ""),
        _num_param("saturation", "色彩饱和度", 1.0, 0.0, 2.0, 0.05, "×"),
        _num_param("brightness", "明暗亮度", 1.0, 0.3, 1.8, 0.05, "×"),
        _num_param("roughnessDelta", "粗糙度微调", 0.0, -0.5, 0.5, 0.05, ""),
        _num_param("metallicDelta", "金属度微调", 0.0, -0.5, 0.5, 0.05, ""),
        _num_param("normalStrength", "法线凹凸强度", 1.0, 0.0, 2.5, 0.1, "×"),
        _num_param("displaceStrength", "表面风化置换强度", 0.0, 0.0, 0.08, 0.005, "m"),
        _int_param("targetTris", "目标游戏面数 LOD (0=原模)", 0, 0, 40000, 1000, "面"),
    ]


PBR_VARIANT_PARAM_SCHEMA: list[dict[str, Any]] = build_pbr_variant_schema()
_DEFAULT_VARIANT_PARAMS: dict[str, Any] = {s["key"]: s["default"] for s in PBR_VARIANT_PARAM_SCHEMA}


def _preset(
    preset_id: str,
    polyhaven_id: str,
    name: str,
    group: str,
    store_category: str,
    tags: list[str],
    description: str,
    dimensions: list[float],
    joints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """joints: a declaration in glTF world (see core_daemon/joints.py), checked and stored on every import."""
    return {
        **({"joints": joints} if joints else {}),
        "id": preset_id,
        "polyhavenId": polyhaven_id,
        "name": name,
        "filename": f"{name}.glb",
        "group": group,
        "category": group,
        "storeCategory": store_category,
        "tags": ["内置模型", "PBR", "Poly Haven", group, *tags],
        "description": description,
        "credit": POLYHAVEN_CREDIT,
        "dimensions": list(dimensions),
        "paramSchema": build_pbr_variant_schema(),
    }

# ---------------------------------------------------------------------------
# The three bundled samples: part-split, with joint declarations, usable logged out
# ---------------------------------------------------------------------------
_SAMPLE_LIST: list[dict[str, Any]] = [
    _preset(
        "large_castle_door",
        "large_castle_door",
        "城堡重型石木大门",
        "建筑类",
        "scene_prop",
        ["城堡", "大门", "中世纪", "建筑"],
        "Poly Haven CC0 城堡重型拱券石木大门与铸铁门环，含高精度木纹与风化石材 PBR 贴图",
        [2.01, 0.34, 2.96],
        # Each leaf turns on the three pintles of its jamb. The posts behind the leaves stop them, so both open to +Z.
        # Axes point so that opening reads as a positive angle.
        joints={
            "large_castle_door_left": {"type": "hinge", "axis": [0, -1, 0], "range": [0, 90],
                                       "origin": [-0.9418, 0, -0.0155]},
            "large_castle_door_right": {"type": "hinge", "axis": "Y", "range": [0, 90], "origin": [0.94, 0, -0.0155]},
        },
    ),
    _preset(
        "treasure_chest",
        "treasure_chest",
        "写实海盗铁箍宝箱",
        "场景类",
        "scene_prop",
        ["场景道具", "宝箱", "海盗", "道具"],
        "Poly Haven CC0 做旧海盗木质铁箍宝箱，含精细铆钉、锈蚀金属与旧木纹 PBR 贴图",
        [0.96, 0.52, 0.62],
        # Lid on the rear edge where it meets the box, side bails on the staples through their eyes, opening positive.
        # The lock is on the box.
        joints={
            "treasure_chest_lid": {"type": "hinge", "axis": [-1, 0, 0], "range": [0, 110], "origin": [0, 0.423, -0.2613]},
            "treasure_chest_handle_left": {"type": "hinge", "axis": [0, 0, -1], "range": [0, 90],
                                           "origin": [-0.4682, 0.2957, 0]},
            "treasure_chest_handle_right": {"type": "hinge", "axis": "Z", "range": [0, 90], "origin": [0.4682, 0.2957, 0]},
        },
    ),
    _preset(
        "cannon_01",
        "cannon_01",
        "中世纪青铜古炮",
        "场景类",
        "scene_prop",
        ["场景道具", "古炮", "青铜", "军事"],
        "Poly Haven CC0 战舰/要塞青铜古炮与重型木轮炮架，含铸铜氧化与木架 PBR 贴图",
        [0.94, 2.30, 0.78],
        # Barrel pitches on its trunnions, positive raising the muzzle: the quoin under the breech stops it past 5 degrees
        # up, the carriage bed past 2 down. The quoin slides on the stool; each truck turns on its axle.
        joints={
            "cannon_01_barrel": {"type": "hinge", "axis": [-1, 0, 0], "range": [-2, 5], "origin": [0, 0.6072, -0.0438]},
            "cannon_01_pusherblock": {"type": "slide", "axis": "Z", "range": [-0.05, 0.1]},
            "cannon_01_wheel_01": {"type": "spin", "axis": "X", "origin": [-0.374, 0.1508, 0.0033]},
            "cannon_01_wheel_02": {"type": "spin", "axis": "X", "origin": [-0.374, 0.1507, -0.9291]},
            "cannon_01_wheel_03": {"type": "spin", "axis": "X", "origin": [0.374, 0.1507, 0.0036]},
            "cannon_01_wheel_04": {"type": "spin", "axis": "X", "origin": [0.374, 0.1509, -0.9283]},
        },
    ),
]

SAMPLE_MODEL_PRESETS: dict[str, dict[str, Any]] = {p["id"]: p for p in _SAMPLE_LIST}


def _bundled_entry(p: dict[str, Any]) -> dict[str, Any]:
    path = BUILTIN_MODELS_DIR / f"{p['id']}.glb"
    meta = {k: p[k] for k in ("polyhavenId", "group", "storeCategory", "credit", "dimensions", "tags", "paramSchema")}
    if p.get("joints"):
        meta["joints"] = p["joints"]
    return {"id": f"model.{p['id']}", "family": "model", "slug": p["id"], "version": 0, "versionId": None, "meta": meta,
            "i18n": {"zh-CN": {"name": p["name"], "description": p["description"]}}, "keywords": [],
            "size": 0, "plainSize": path.stat().st_size if path.is_file() else 0}


for _sample in _SAMPLE_LIST:
    preset_store.register_bundled(_bundled_entry(_sample), BUILTIN_MODELS_DIR / f"{_sample['id']}.glb")


def _preset_from_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """A catalogue entry in the shape this module and the UI use. `name` is the canonical Chinese name, stored on
    imported assets; `i18n` carries the per-locale display text."""
    meta = entry.get("meta") or {}
    zh = (entry.get("i18n") or {}).get("zh-CN") or {}
    name = str(zh.get("name") or entry["slug"])
    group = str(meta.get("group") or "")
    return {
        **({"joints": meta["joints"]} if meta.get("joints") else {}),
        "id": entry["slug"],
        "assetId": entry["id"],
        "polyhavenId": meta.get("polyhavenId") or entry["slug"],
        "name": name,
        "filename": f"{name}.glb",
        "group": group,
        "category": group,
        "storeCategory": meta.get("storeCategory") or "scene_prop",
        "tags": list(meta.get("tags") or []),
        "description": str(zh.get("description") or ""),
        "credit": meta.get("credit") or POLYHAVEN_CREDIT,
        "dimensions": list(meta.get("dimensions") or []),
        "paramSchema": build_pbr_variant_schema(),
        "i18n": entry.get("i18n") or {},
        "tier": entry.get("tier", "free"),
        "price": int(entry.get("price") or 0),
        "yourPrice": int(entry["yourPrice"]) if entry.get("yourPrice") is not None else int(entry.get("price") or 0),
        "access": entry.get("access", "granted"),
        "state": entry.get("state", "ready"),
        "unlocked": bool(entry.get("unlocked")),
        "subscriptionRequired": bool(entry.get("subscriptionRequired")),
        "subscriptionLapsed": bool(entry.get("subscriptionLapsed")),
        "bundled": bool(entry.get("bundled")),
        "progress": entry.get("progress"),
        "planFree": bool(entry.get("planFree")),
        "drop": meta.get("drop"),
        "thumb": bool(entry.get("thumbUrl")),
        "plainSize": int(entry.get("plainSize") or 0),
    }


# ---------------------------------------------------------------------------
# Fast GLB Inspection Helper (No Blender Required for Pre-Packed GLBs)
# ---------------------------------------------------------------------------
def _inspect_glb_quick(glb: Path | bytes) -> dict[str, Any]:
    raw = bytes(glb) if isinstance(glb, (bytes, bytearray)) else Path(glb).read_bytes()
    if len(raw) < 20:
        raise RuntimeError("损坏的 GLB 文件")
    magic, version, _total, json_len, chunk = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, chunk) != (b"glTF", 2, b"JSON"):
        raise RuntimeError("无效的 glTF 2.0 GLB")
    gltf = json.loads(raw[20:20 + json_len].decode("utf-8"))
    accessors = gltf.get("accessors") or []
    mins_x = [a["min"][0] for a in accessors if a.get("type") == "VEC3" and "min" in a]
    maxs_x = [a["max"][0] for a in accessors if a.get("type") == "VEC3" and "max" in a]
    mins_y = [a["min"][1] for a in accessors if a.get("type") == "VEC3" and "min" in a]
    maxs_y = [a["max"][1] for a in accessors if a.get("type") == "VEC3" and "max" in a]
    mins_z = [a["min"][2] for a in accessors if a.get("type") == "VEC3" and "min" in a]
    maxs_z = [a["max"][2] for a in accessors if a.get("type") == "VEC3" and "max" in a]

    tris = 0
    verts = 0
    for mesh in gltf.get("meshes") or []:
        for prim in mesh.get("primitives") or []:
            attrs = prim.get("attributes") or {}
            pos_idx = attrs.get("POSITION")
            if pos_idx is not None and pos_idx < len(accessors):
                verts += int(accessors[pos_idx].get("count", 0))
            if prim.get("mode", 4) == 4:
                if "indices" in prim and prim["indices"] < len(accessors):
                    tris += int(accessors[prim["indices"]].get("count", 0)) // 3
                elif pos_idx is not None and pos_idx < len(accessors):
                    tris += int(accessors[pos_idx].get("count", 0)) // 3

    dims = [
        round((max(maxs_x) - min(mins_x)) if mins_x else 0.0, 3),
        round((max(maxs_z) - min(mins_z)) if mins_z else 0.0, 3),
        round((max(maxs_y) - min(mins_y)) if mins_y else 0.0, 3),
    ]
    return {
        "sizeBytes": len(raw),
        "vertexCount": verts,
        "triangleCount": tris,
        "materialCount": len(gltf.get("materials") or []),
        "imageCount": len(gltf.get("images") or []),
        "dimensions": dims,
        "minZ": round(min(mins_y), 6) if mins_y else 0.0,
    }

# ---------------------------------------------------------------------------
# Catalog & Parameter Validation
# ---------------------------------------------------------------------------
def list_model_presets(group: str | None = None) -> list[dict[str, Any]]:
    """Samples plus the model catalogue (logged out: samples + read-only public catalogue marked login)."""
    target = group.strip() if isinstance(group, str) and group.strip() and group.strip() != "all" else None
    entries = list(preset_store.catalog("model"))
    if not preset_store.signed_in():
        seen = {e["id"] for e in entries}
        entries.extend(e for e in preset_store.public_catalog("model") if e["id"] not in seen)
    out: list[dict[str, Any]] = []
    for entry in entries:
        p = _preset_from_entry(entry)
        if target and p["group"] != target:
            continue
        p["packedReady"] = p["bundled"] or p["state"] == "ready"
        p["sizeBytes"] = p.pop("plainSize")
        p["tagLabels"] = display_tags(p.get("i18n"), p["tags"])
        out.append(p)
    return out


def get_model_preset(preset_id: str) -> dict[str, Any]:
    """Raises AUTH_REQUIRED / OFFLINE_NOT_CACHED / PRESET_NOT_FOUND the way preset_store does."""
    return _preset_from_entry(preset_store.get(f"model.{preset_id}"))


@contextmanager
def _source_file(preset: dict[str, Any], directory: Path) -> Iterator[Path]:
    """A file Blender can read: the bundled sample itself, or a private temporary copy of a catalogue preset."""
    if preset["bundled"]:
        yield BUILTIN_MODELS_DIR / f"{preset['id']}.glb"
        return
    with preset_store.temp_file(preset["assetId"], directory=directory) as path:
        yield path


def resolve_pbr_variant_params(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate, clamp, and merge user parameter overrides with PBR variant schema defaults."""
    raw = params if isinstance(params, dict) else {}
    resolved: dict[str, Any] = {}
    for spec in PBR_VARIANT_PARAM_SCHEMA:
        key = spec["key"]
        ptype = spec["type"]
        default = spec["default"]
        val = raw.get(key, default)
        if val is None:
            val = default
        if ptype == "integer":
            try:
                num = int(round(float(val)))
            except (TypeError, ValueError):
                num = int(default)
            if key == "targetTris":
                if num <= 0:
                    num = 0
                else:
                    num = max(3000, min(40000, num))
            else:
                if spec.get("min") is not None:
                    num = max(int(spec["min"]), num)
                if spec.get("max") is not None:
                    num = min(int(spec["max"]), num)
            resolved[key] = num
        else:
            try:
                num_f = float(val)
            except (TypeError, ValueError):
                num_f = float(default)
            if spec.get("min") is not None:
                num_f = max(float(spec["min"]), num_f)
            if spec.get("max") is not None:
                num_f = min(float(spec["max"]), num_f)
            resolved[key] = round(num_f, 4)
    return resolved


def resolve_preset_params(preset_id: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate and resolve parameters for a built-in model preset."""
    get_model_preset(preset_id)
    return resolve_pbr_variant_params(params)


def is_default_variant_params(resolved: dict[str, Any]) -> bool:
    """Return True when every resolved PBR variant parameter matches its identity default."""
    for key, default in _DEFAULT_VARIANT_PARAMS.items():
        val = resolved.get(key, default)
        if isinstance(default, int):
            if int(val) != default:
                return False
        else:
            if abs(float(val) - float(default)) > 1e-4:
                return False
    return True


# ---------------------------------------------------------------------------
# Headless Blender 5.2.2 PBR Variant Execution
# ---------------------------------------------------------------------------
def _invoke_pbr_variant_blender(
    source_glb: Path,
    out_glb: Path,
    params: dict[str, Any],
    *,
    store: Store | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    if not _VARIANT_SCRIPT.is_file():
        raise RuntimeError(f"缺少 Blender PBR 变体编译脚本：{_VARIANT_SCRIPT}")
    if not source_glb.is_file():
        raise Problem(404, tr("找不到源 PBR 模型文件：{source_glb}", source_glb=source_glb))

    blender = motion_tools._find_blender_exe(store)
    stage_dir = store.stage if store is not None else None
    with tempfile.TemporaryDirectory(prefix="as_pbrvar_", dir=stage_dir) as tmp_str:
        cfg_path = Path(tmp_str) / "variant_cfg.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "sourcePath": str(source_glb),
                    "outPath": str(out_glb),
                    "params": params,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [blender, "--background", "--factory-startup", "--python", str(_VARIANT_SCRIPT), "--", str(cfg_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-900:]
            raise RuntimeError(f"Blender PBR 参数变体编译失败: {tail}")

        for line in reversed((proc.stdout or "").splitlines()):
            if line.startswith("VARIANT_RESULT_JSON:"):
                return json.loads(line[len("VARIANT_RESULT_JSON:") :])
        raise RuntimeError(f"Blender 未返回 PBR 变体结果: {(proc.stdout or '')[-400:]}")


# ---------------------------------------------------------------------------
# Preset import and variants
# ---------------------------------------------------------------------------
def _stats(stats: dict[str, Any], fallback_dims: list[float], size: int) -> dict[str, Any]:
    return {
        "sizeBytes": stats.get("sizeBytes", size),
        "vertexCount": stats.get("vertexCount", 0),
        "triangleCount": stats.get("triangleCount", 0),
        "materialCount": stats.get("materialCount", 0),
        "imageCount": stats.get("imageCount", 0),
        "dimensions": stats.get("dimensions", fallback_dims),
        "minZ": stats.get("minZ", 0.0),
    }


def generate_builtin_model(
    store: Store,
    preset_id: str,
    params: dict[str, Any] | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Import a model preset into the library (from then on the user's asset) or compile a PBR-preserving variant."""
    preset = get_model_preset(preset_id)
    merged = resolve_pbr_variant_params(params)
    out_name = (name or preset["filename"]).strip()
    if not out_name.lower().endswith(".glb"):
        out_name += ".glb"
    operation = {"presetId": preset_id, "polyhavenId": preset["polyhavenId"], "credit": preset["credit"], "params": merged}

    is_paid = (not preset["bundled"]) and preset_store.is_paid_tier(preset.get("tier"))

    if is_default_variant_params(merged):
        data = preset_store.open(preset["assetId"])
        if is_paid:
            archived = store.add_protected_preset_ref(
                preset["assetId"],
                data,
                out_name,
                source="builtin",
                operation={"kind": "polyhaven_pbr_model", **operation},
                category=preset["storeCategory"],
                tags=list(preset["tags"]),
            )
        else:
            archived = store.import_bytes(
                data,
                out_name,
                source="builtin",
                operation={"kind": "polyhaven_pbr_model", **operation},
                category=preset["storeCategory"],
                tags=list(preset["tags"]),
            )
        return {
            "ok": True,
            "presetId": preset_id,
            "group": preset["group"],
            "credit": preset["credit"],
            "variantApplied": False,
            "params": merged,
            "stats": _inspect_glb_quick(data),
            "asset": archived,
            **_preset_joints(store, preset, archived["id"]),
        }

    with tempfile.TemporaryDirectory(prefix="as_gen3d_", dir=store.stage) as tmp_str:
        tmp = Path(tmp_str)
        out_glb = tmp / f"{preset_id}_variant.glb"
        with _source_file(preset, tmp) as src_glb:
            stats = _invoke_pbr_variant_blender(src_glb, out_glb, merged, store=store, timeout=180)
            if not out_glb.is_file():
                raise RuntimeError(f"未能生成 PBR 参数变体 GLB：{preset_id}")
            archived = store.import_path(
                out_glb,
                source="builtin",
                operation={"kind": "pbr_variant", **operation},
                name=out_name,
                category=preset["storeCategory"],
                tags=list(dict.fromkeys([*preset["tags"], "PBR变体"])),
                origin_presets=[preset["assetId"]] if is_paid else None,
            )
            joints = _preset_joints(store, preset, archived["id"], merged, src_glb)
        return {
            "ok": True,
            "presetId": preset_id,
            "group": preset["group"],
            "credit": preset["credit"],
            "variantApplied": True,
            "params": merged,
            "stats": _stats(stats, preset["dimensions"], out_glb.stat().st_size),
            "asset": archived,
            **joints,
        }


def _preset_joints(
    store: Store, preset: dict[str, Any], asset_id: str, params: dict[str, Any] | None = None, source: Path | None = None
) -> dict[str, Any]:
    """Check a preset's joint declaration on the imported model and keep it on the asset. A resized variant takes the
    declaration through the same resize (see bridges/blender_pbr_variant.py: X and Z by scale x width, Y by scale x
    height, then recentred on the ground), and loses the turns a non-uniform resize would shear."""
    if not preset.get("joints"):
        return {}
    from .joints import apply, bounds, resized, _pivots

    raw, extra = preset["joints"], {}
    if params and source is not None:
        width, height = params["scale"] * params["widthScale"], params["scale"] * params["heightScale"]
        if max(abs(width - 1), abs(height - 1)) > 1e-5:
            with store.open_asset_path(asset_id) as dst_path:
                raw, dropped = resized(raw, (width, height, width), bounds(source), bounds(dst_path),
                                       _pivots(source))
            if dropped:
                extra["jointsDropped"] = dropped
    try:
        checked = apply(store, asset_id, raw)
    except Problem as exc:
        return {"joints": [], "jointsError": str(exc), **extra}
    return {"joints": checked["joints"], "jointsStatus": checked["status"], **extra}


def generate_asset_variant(
    store: Store,
    source_asset_id: str,
    params: dict[str, Any] | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Apply PBR-preserving parametric adjustments to ANY existing GLB model in `store`."""
    source_asset = store.asset(source_asset_id)
    if not source_asset:
        raise Problem(404, tr("未找到源资产：{source_asset_id}", source_asset_id=source_asset_id))
    merged = resolve_pbr_variant_params(params)
    base_stem = Path(source_asset.get("name") or source_asset_id).stem
    out_name = (name or tr("{base_stem}_变体.glb", base_stem=base_stem)).strip()
    if not out_name.lower().endswith(".glb"):
        out_name += ".glb"

    existing_tags = list(source_asset.get("tags") or [])
    tags = list(dict.fromkeys([*existing_tags, "PBR变体"]))
    category = source_asset.get("category") or "scene_prop"

    if is_default_variant_params(merged):
        data = store.read_asset_bytes(source_asset_id)
        stats = _inspect_glb_quick(data)
        archived = store.import_bytes(
            data,
            out_name,
            source="pbr_variant",
            parent_id=source_asset_id,
            operation={
                "kind": "pbr_asset_variant",
                "sourceAssetId": source_asset_id,
                "params": merged,
            },
            category=category,
            tags=tags,
        )
        return {
            "ok": True,
            "sourceAssetId": source_asset_id,
            "variantApplied": False,
            "params": merged,
            "stats": stats,
            "asset": archived,
        }

    with tempfile.TemporaryDirectory(prefix="as_assetvar_", dir=store.stage) as tmp_str:
        out_glb = Path(tmp_str) / f"{source_asset_id}_variant.glb"
        with store.open_asset_path(source_asset_id) as source_glb:
            if not source_glb.is_file() or source_glb.suffix.lower() != ".glb":
                raise Problem(400, tr("仅支持对 GLB 3D 模型生成 PBR 参数变体：{source_asset_id}", source_asset_id=source_asset_id))
            stats = _invoke_pbr_variant_blender(source_glb, out_glb, merged, store=store, timeout=180)
        if not out_glb.is_file():
            raise RuntimeError(f"未能生成资产 PBR 变体：{source_asset_id}")

        archived = store.import_path(
            out_glb,
            source="pbr_variant",
            parent_id=source_asset_id,
            operation={
                "kind": "pbr_asset_variant",
                "sourceAssetId": source_asset_id,
                "params": merged,
            },
            name=out_name,
            category=category,
            tags=tags,
        )
        return {
            "ok": True,
            "sourceAssetId": source_asset_id,
            "variantApplied": True,
            "params": merged,
            "stats": {
                "sizeBytes": stats.get("sizeBytes", out_glb.stat().st_size),
                "vertexCount": stats.get("vertexCount", 0),
                "triangleCount": stats.get("triangleCount", 0),
                "materialCount": stats.get("materialCount", 0),
                "imageCount": stats.get("imageCount", 0),
                "dimensions": stats.get("dimensions", [0.0, 0.0, 0.0]),
                "minZ": stats.get("minZ", 0.0),
            },
            "asset": archived,
        }


# ---------------------------------------------------------------------------
# Clean workspace reset & seed (samples, then the catalogue presets this account can use)
# ---------------------------------------------------------------------------
def reset_and_seed_workspace(
    store: Store,
    *,
    keep_demo_char_id: str | None = None,
    seed_motion_ids: Sequence[str] | None = None,
    seed_model_ids: Sequence[str] | None = None,
    clear_scenes: bool = True,
) -> dict[str, Any]:
    """Reset workspace store & scenes, optionally preserving a demo character, then seed presets. By default the
    models are every entitled model preset (logged out: the samples). Presets this account or this offline cache
    cannot provide are listed in `skipped` with their code."""
    cleared_scenes: list[str] = []
    if clear_scenes:
        for sc in scenes.list_scenes(store):
            scenes.delete_scene(store, sc["id"])
            cleared_scenes.append(sc["id"])

    keep_id = (keep_demo_char_id or "").strip() or None
    kept_demo_char = False
    to_delete: list[str] = []
    for asset in store.list_assets():
        if keep_id and asset["id"] == keep_id:
            kept_demo_char = True
            continue
        to_delete.append(asset["id"])

    deleted_assets: list[str] = []
    freed_bytes = 0
    if to_delete:
        del_res = store.delete_assets(to_delete)
        deleted_assets = list(del_res.get("deleted") or [])
        freed_bytes = int(del_res.get("freedBytes") or 0)

    if seed_model_ids is None:
        model_ids = [p["id"] for p in list_model_presets() if p["access"] == "granted" and not p.get("drop")]
    else:
        model_ids = list(seed_model_ids)
    skipped: list[dict[str, Any]] = []
    seeded_models: list[dict[str, Any]] = []
    for pid in model_ids:
        try:
            res = generate_builtin_model(store, pid)
        except Problem as exc:
            skipped.append({"presetId": pid, "family": "model", "code": exc.code, "detail": str(exc)})
            continue
        archived = res["asset"]
        seeded_models.append({
            "presetId": pid,
            "group": res["group"],
            "credit": res["credit"],
            "assetId": archived["id"],
            "name": archived["name"],
        })

    motion_ids = list(DEFAULT_SEED_MOTION_IDS) if seed_motion_ids is None else list(seed_motion_ids)
    seeded_motions: list[dict[str, Any]] = []
    for mid in motion_ids:
        try:
            res = motion_library.generate_preset_motion(store, mid)
        except Problem as exc:
            skipped.append({"presetId": mid, "family": "motion", "code": exc.code, "detail": str(exc)})
            continue
        seeded_motions.append({
            "presetId": mid,
            "assetId": res["asset"]["id"],
            "name": res["asset"]["name"],
        })

    return {
        "ok": True,
        "clearedScenes": cleared_scenes,
        "deletedAssetsCount": len(deleted_assets),
        "freedBytes": freed_bytes,
        "keptDemoCharId": keep_id if kept_demo_char else None,
        "seededModelsCount": len(seeded_models),
        "seededModels": seeded_models,
        "seededMotionsCount": len(seeded_motions),
        "seededMotions": seeded_motions,
        "skipped": skipped,
    }
