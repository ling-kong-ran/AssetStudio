"""GLB 2.0 compression inspection and transparent decompression (Draco / Meshopt).

Provides an O(1) JSON-chunk inspection fast path for uncompressed GLBs and a
deterministic decompression pipeline (optional native DracoPy + headless
Blender glTF roundtrip with compression disabled) for compressed assets.
"""
from __future__ import annotations

import json
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

GLB_MAGIC = 0x46546C67
GLB_VERSION = 2
CHUNK_TYPE_JSON = 0x4E4F534A
CHUNK_TYPE_BIN = 0x004E4942

COMPRESSION_EXT_TOKENS: tuple[str, ...] = ("meshopt", "draco", "compress")


class GlbCompressionError(ValueError):
    """Raised when a compressed GLB cannot be decoded by any available decoder."""

    def __init__(self, message: str, *, extensions: list[str] | None = None):
        super().__init__(message)
        self.extensions = list(extensions or [])


def is_compression_extension(name: str) -> bool:
    lower = name.lower()
    return any(tok in lower for tok in COMPRESSION_EXT_TOKENS)


def _read_glb_json(raw: bytes) -> dict[str, Any]:
    if len(raw) < 20:
        raise ValueError(f"Invalid GLB data (too short: {len(raw)} bytes)")
    magic, version, declared_len = struct.unpack_from("<3I", raw, 0)
    if magic != GLB_MAGIC:
        raise ValueError("Invalid GLB magic header (expected glTF)")
    if version != GLB_VERSION:
        raise ValueError(f"Unsupported GLB version {version} (expected 2)")
    if declared_len < 20 or declared_len > len(raw):
        raise ValueError(f"Invalid GLB declared length {declared_len} for {len(raw)} bytes")
    json_len, json_type = struct.unpack_from("<2I", raw, 12)
    if json_type != CHUNK_TYPE_JSON:
        raise ValueError("GLB first chunk is not a JSON chunk")
    if 20 + json_len > declared_len:
        raise ValueError("GLB JSON chunk exceeds file length")
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    if not isinstance(gltf, dict):
        raise ValueError("GLB JSON root must be an object")
    return gltf


def inspect_glb_compression(raw: bytes) -> dict[str, Any]:
    """Inspect a GLB header/JSON chunk for Draco/Meshopt compression extensions."""
    gltf = _read_glb_json(raw)
    required: set[str] = set()
    used: set[str] = set()

    for ext in gltf.get("extensionsRequired", []):
        if isinstance(ext, str) and is_compression_extension(ext):
            required.add(ext)
            used.add(ext)
    for ext in gltf.get("extensionsUsed", []):
        if isinstance(ext, str) and is_compression_extension(ext):
            used.add(ext)

    def _scan_ext_dict(obj: Any) -> None:
        if not isinstance(obj, dict):
            return
        exts = obj.get("extensions")
        if isinstance(exts, dict):
            for name in exts:
                if isinstance(name, str) and is_compression_extension(name):
                    used.add(name)

    for section in ("buffers", "bufferViews", "accessors", "animations"):
        items = gltf.get(section)
        if isinstance(items, list):
            for entry in items:
                _scan_ext_dict(entry)

    meshes = gltf.get("meshes")
    if isinstance(meshes, list):
        for mesh in meshes:
            if isinstance(mesh, dict):
                _scan_ext_dict(mesh)
                for prim in mesh.get("primitives") or []:
                    _scan_ext_dict(prim)

    return {
        "compressed": bool(used),
        "extensions": sorted(used),
        "required": sorted(required),
    }


_BLENDER_DECOMPRESS_SCRIPT = r"""
import json, sys
from pathlib import Path
import bpy

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=cfg["srcPath"])
bpy.ops.export_scene.gltf(
    filepath=cfg["outPath"],
    export_format="GLB",
    export_draco_mesh_compression_enable=False,
    export_materials="EXPORT",
    export_skins=True,
    export_animations=True,
    export_force_sampling=True,
)
print("GLB_DECOMPRESS_OK", flush=True)
"""


def _try_native_draco(raw: bytes, extensions: list[str]) -> bytes | None:
    """Decode KHR_draco_mesh_compression in-process when DracoPy is installed."""
    if extensions != ["KHR_draco_mesh_compression"]:
        return None
    try:
        import DracoPy  # type: ignore[import-not-found]
        import numpy as np
    except ImportError:
        return None

    gltf = _read_glb_json(raw)
    json_len, _ = struct.unpack_from("<2I", raw, 12)
    bin_offset = 20 + json_len
    declared_len = struct.unpack_from("<I", raw, 8)[0]
    bin_bytes = b""
    if bin_offset + 8 <= declared_len:
        b_len, b_type = struct.unpack_from("<2I", raw, bin_offset)
        if b_type == CHUNK_TYPE_BIN and bin_offset + 8 + b_len <= declared_len:
            bin_bytes = raw[bin_offset + 8 : bin_offset + 8 + b_len]

    buf = bytearray(bin_bytes)
    buffer_views = list(gltf.get("bufferViews") or [])
    accessors = list(gltf.get("accessors") or [])

    def _append_array(arr: np.ndarray, target: int | None = None) -> tuple[int, int]:
        while len(buf) % 4 != 0:
            buf.append(0)
        start = len(buf)
        payload = arr.tobytes()
        buf.extend(payload)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": start, "byteLength": len(payload)}
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        return bv_idx, len(payload)

    decoded_any = False
    for mesh in gltf.get("meshes") or []:
        if not isinstance(mesh, dict):
            continue
        for prim in mesh.get("primitives") or []:
            if not isinstance(prim, dict):
                continue
            exts = prim.get("extensions")
            if not isinstance(exts, dict) or "KHR_draco_mesh_compression" not in exts:
                continue
            draco_ext = exts["KHR_draco_mesh_compression"]
            bv_idx = draco_ext.get("bufferView")
            if not isinstance(bv_idx, int) or not (0 <= bv_idx < len(buffer_views)):
                return None
            bv = buffer_views[bv_idx]
            bo = int(bv.get("byteOffset", 0))
            bl = int(bv["byteLength"])
            mesh_obj = DracoPy.decode(bytes(bin_bytes[bo : bo + bl]))
            if mesh_obj is None:
                return None

            # Update POSITION / NORMAL / TEXCOORD_0 / indices if present
            attrs = prim.get("attributes") or {}
            points = np.asarray(getattr(mesh_obj, "points", []), dtype=np.float32)
            if "POSITION" in attrs and len(points):
                acc_i = int(attrs["POSITION"])
                nbv, _ = _append_array(points, 34962)
                accessors[acc_i] = {
                    "bufferView": nbv,
                    "componentType": 5126,
                    "count": int(points.shape[0]),
                    "type": "VEC3",
                    "min": [float(v) for v in points.min(axis=0)],
                    "max": [float(v) for v in points.max(axis=0)],
                }
            normals = np.asarray(getattr(mesh_obj, "normals", []), dtype=np.float32)
            if "NORMAL" in attrs and len(normals) == len(points):
                acc_i = int(attrs["NORMAL"])
                nbv, _ = _append_array(normals, 34962)
                accessors[acc_i] = {
                    "bufferView": nbv,
                    "componentType": 5126,
                    "count": int(normals.shape[0]),
                    "type": "VEC3",
                }
            tex = np.asarray(getattr(mesh_obj, "tex_coord", []), dtype=np.float32)
            if "TEXCOORD_0" in attrs and len(tex) == len(points):
                acc_i = int(attrs["TEXCOORD_0"])
                nbv, _ = _append_array(tex, 34962)
                accessors[acc_i] = {
                    "bufferView": nbv,
                    "componentType": 5126,
                    "count": int(tex.shape[0]),
                    "type": "VEC2",
                }
            # Any remaining Draco-only attributes (e.g. JOINTS_0 / WEIGHTS_0) are safer via Blender
            handled = {"POSITION", "NORMAL", "TEXCOORD_0"}
            draco_attrs = set((draco_ext.get("attributes") or {}).keys())
            if draco_attrs - handled:
                return None

            faces = np.asarray(getattr(mesh_obj, "faces", []), dtype=np.uint32).reshape(-1)
            if "indices" in prim and len(faces):
                idx_acc = int(prim["indices"])
                nbv, _ = _append_array(faces, 34963)
                accessors[idx_acc] = {
                    "bufferView": nbv,
                    "componentType": 5125,
                    "count": int(faces.shape[0]),
                    "type": "SCALAR",
                }
            del exts["KHR_draco_mesh_compression"]
            if not exts:
                prim.pop("extensions", None)
            decoded_any = True

    if not decoded_any:
        return None

    gltf["bufferViews"] = buffer_views
    gltf["accessors"] = accessors
    if gltf.get("buffers"):
        gltf["buffers"][0]["byteLength"] = len(buf)
    else:
        gltf["buffers"] = [{"byteLength": len(buf)}]
    for key in ("extensionsUsed", "extensionsRequired"):
        if isinstance(gltf.get(key), list):
            cleaned = [e for e in gltf[key] if e != "KHR_draco_mesh_compression"]
            if cleaned:
                gltf[key] = cleaned
            else:
                gltf.pop(key, None)

    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    while len(buf) % 4 != 0:
        buf.append(0)
    total = 12 + 8 + len(json_bytes) + 8 + len(buf)
    return (
        struct.pack("<3I", GLB_MAGIC, GLB_VERSION, total)
        + struct.pack("<2I", len(json_bytes), CHUNK_TYPE_JSON)
        + json_bytes
        + struct.pack("<2I", len(buf), CHUNK_TYPE_BIN)
        + bytes(buf)
    )


def _decompress_via_blender(
    raw: bytes,
    *,
    extensions: list[str],
    store: Any = None,
    blender_exe: str | None = None,
) -> bytes:
    exe = blender_exe
    if not exe:
        try:
            from . import motion_tools

            exe = motion_tools._find_blender_exe(store)
        except Exception as exc:
            raise GlbCompressionError(
                f"Compressed GLB requires decompression for {extensions}, "
                f"but Blender executable is unavailable: {exc}",
                extensions=extensions,
            ) from exc

    with tempfile.TemporaryDirectory(prefix="as_glb_decompress_") as tmp_str:
        tmp = Path(tmp_str)
        src_path = tmp / "input.glb"
        out_path = tmp / "output.glb"
        script_path = tmp / "decompress.py"
        cfg_path = tmp / "cfg.json"
        src_path.write_bytes(raw)
        script_path.write_text(_BLENDER_DECOMPRESS_SCRIPT, encoding="utf-8")
        cfg_path.write_text(
            json.dumps({"srcPath": str(src_path), "outPath": str(out_path)}),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [exe, "--background", "--factory-startup", "--python", str(script_path), "--", str(cfg_path)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0 or not out_path.is_file():
            tail = (proc.stderr or proc.stdout or "")[-600:]
            raise GlbCompressionError(
                f"Blender decompression failed for compressed GLB ({extensions}): {tail}",
                extensions=extensions,
            )
        out_bytes = out_path.read_bytes()

    after = inspect_glb_compression(out_bytes)
    if after["compressed"]:
        raise GlbCompressionError(
            f"Decompressed GLB still declares compressed extensions: {after['extensions']}",
            extensions=after["extensions"],
        )
    return out_bytes


def decompress_glb_bytes(
    raw: bytes,
    *,
    store: Any = None,
    blender_exe: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Decompress Draco/Meshopt GLB bytes into standard uncompressed GLB 2.0.

    Returns ``(glb_bytes, report)``. Uncompressed GLBs return immediately without copying.
    """
    info = inspect_glb_compression(raw)
    if not info["compressed"]:
        return raw, {"decompressed": False, "extensions": []}

    extensions = info["extensions"]
    native = _try_native_draco(raw, extensions)
    if native is not None:
        return native, {
            "decompressed": True,
            "decoder": "dracopy",
            "extensions": extensions,
        }

    decoded = _decompress_via_blender(
        raw,
        extensions=extensions,
        store=store,
        blender_exe=blender_exe,
    )
    return decoded, {
        "decompressed": True,
        "decoder": "blender",
        "extensions": extensions,
    }
