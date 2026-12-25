"""Self-contained GLB 2.0 motion editing and humanoid rig retargeting."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np

from . import motion_doc, motion_keys
from .i18n import tr
from .motion_doc import ContactInterval, MotionDocumentModel, PoseKeyOverride
from .store import Problem

GLB_MAGIC = 0x46546C67
GLB_VERSION = 2
CHUNK_TYPE_JSON = 0x4E4F534A
CHUNK_TYPE_BIN = 0x004E4942

DEFAULT_FPS = 30.0
MIN_RETARGET_JOINTS = 3

_COMPONENT_INFO: dict[int, tuple[str, int, float | None, bool]] = {
    5120: ("<i1", 1, 127.0, True),
    5121: ("<u1", 1, 255.0, False),
    5122: ("<i2", 2, 32767.0, True),
    5123: ("<u2", 2, 65535.0, False),
    5125: ("<u4", 4, None, False),
    5126: ("<f4", 4, None, True),
}

_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

_UNSUPPORTED_EXT_TOKENS = (
    "meshopt",
    "draco",
    "compress",
)

_VRM_TO_CANONICAL: dict[str, str] = {
    "hips": "hips",
    "spine": "spine",
    "chest": "chest",
    "upperchest": "upper_chest",
    "neck": "neck",
    "head": "head",
    "jaw": "jaw",
    "lefteye": "left_eye",
    "righteye": "right_eye",
    "leftshoulder": "left_shoulder",
    "leftupperarm": "left_upper_arm",
    "leftlowerarm": "left_lower_arm",
    "lefthand": "left_hand",
    "rightshoulder": "right_shoulder",
    "rightupperarm": "right_upper_arm",
    "rightlowerarm": "right_lower_arm",
    "righthand": "right_hand",
    "leftupperleg": "left_upper_leg",
    "leftlowerleg": "left_lower_leg",
    "leftfoot": "left_foot",
    "lefttoes": "left_toes",
    "rightupperleg": "right_upper_leg",
    "rightlowerleg": "right_lower_leg",
    "rightfoot": "right_foot",
    "righttoes": "right_toes",
    "leftthumbmetacarpal": "left_thumb_1",
    "leftthumbproximal": "left_thumb_1",
    "leftthumbintermediate": "left_thumb_2",
    "leftthumbdistal": "left_thumb_3",
    "leftindexproximal": "left_index_1",
    "leftindexintermediate": "left_index_2",
    "leftindexdistal": "left_index_3",
    "leftmiddleproximal": "left_middle_1",
    "leftmiddleintermediate": "left_middle_2",
    "leftmiddledistal": "left_middle_3",
    "leftringproximal": "left_ring_1",
    "leftringintermediate": "left_ring_2",
    "leftringdistal": "left_ring_3",
    "leftlittleproximal": "left_little_1",
    "leftlittleintermediate": "left_little_2",
    "leftlittledistal": "left_little_3",
    "rightthumbmetacarpal": "right_thumb_1",
    "rightthumbproximal": "right_thumb_1",
    "rightthumbintermediate": "right_thumb_2",
    "rightthumbdistal": "right_thumb_3",
    "rightindexproximal": "right_index_1",
    "rightindexintermediate": "right_index_2",
    "rightindexdistal": "right_index_3",
    "rightmiddleproximal": "right_middle_1",
    "rightmiddleintermediate": "right_middle_2",
    "rightmiddledistal": "right_middle_3",
    "rightringproximal": "right_ring_1",
    "rightringintermediate": "right_ring_2",
    "rightringdistal": "right_ring_3",
    "rightlittleproximal": "right_little_1",
    "rightlittleintermediate": "right_little_2",
    "rightlittledistal": "right_little_3",
}


def _ue5_finger_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for side, suf in (("left", "l"), ("right", "r")):
        for slot_f, bone_f in (("thumb", "thumb"), ("index", "index"), ("middle", "middle"), ("ring", "ring"), ("little", "pinky")):
            for idx in (1, 2, 3):
                out[f"{side}_{slot_f}_{idx}"] = f"{bone_f}_0{idx}_{suf}"
    return out


def _unity_finger_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for side, pfx in (("left", "Left"), ("right", "Right")):
        for slot_f, bone_f in (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("little", "Little")):
            for idx, phal in ((1, "Proximal"), (2, "Intermediate"), (3, "Distal")):
                out[f"{side}_{slot_f}_{idx}"] = f"{pfx}{bone_f}{phal}"
    return out


def _mixamo_finger_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for side, pfx in (("left", "mixamorig:LeftHand"), ("right", "mixamorig:RightHand")):
        for slot_f, bone_f in (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("little", "Pinky")):
            for idx in (1, 2, 3):
                out[f"{side}_{slot_f}_{idx}"] = f"{pfx}{bone_f}{idx}"
    return out


def _mannequin_finger_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for side, suf in (("left", "L"), ("right", "R")):
        for idx in (1, 2, 3):
            out[f"{side}_thumb_{idx}"] = f"thumb.0{idx}.{suf}"
        for slot_f, bone_f in (("index", "f_index"), ("middle", "f_middle"), ("ring", "f_ring"), ("little", "f_pinky")):
            for idx in (1, 2, 3):
                out[f"{side}_{slot_f}_{idx}"] = f"{bone_f}.0{idx}.{suf}"
    return out


SKELETON_STANDARD_MAPS: dict[str, dict[str, str]] = {
    "ue5": {
        "hips": "pelvis",
        "spine": "spine_01",
        "chest": "spine_02",
        "upper_chest": "spine_03",
        "neck": "neck_01",
        "head": "head",
        "left_shoulder": "clavicle_l",
        "left_upper_arm": "upperarm_l",
        "left_lower_arm": "lowerarm_l",
        "left_hand": "hand_l",
        "right_shoulder": "clavicle_r",
        "right_upper_arm": "upperarm_r",
        "right_lower_arm": "lowerarm_r",
        "right_hand": "hand_r",
        "left_upper_leg": "thigh_l",
        "left_lower_leg": "calf_l",
        "left_foot": "foot_l",
        "left_toes": "ball_l",
        "right_upper_leg": "thigh_r",
        "right_lower_leg": "calf_r",
        "right_foot": "foot_r",
        "right_toes": "ball_r",
        **_ue5_finger_map(),
    },
    "unity": {
        "hips": "Hips",
        "spine": "Spine",
        "chest": "Chest",
        "upper_chest": "UpperChest",
        "neck": "Neck",
        "head": "Head",
        "left_shoulder": "LeftShoulder",
        "left_upper_arm": "LeftUpperArm",
        "left_lower_arm": "LeftLowerArm",
        "left_hand": "LeftHand",
        "right_shoulder": "RightShoulder",
        "right_upper_arm": "RightUpperArm",
        "right_lower_arm": "RightLowerArm",
        "right_hand": "RightHand",
        "left_upper_leg": "LeftUpperLeg",
        "left_lower_leg": "LeftLowerLeg",
        "left_foot": "LeftFoot",
        "left_toes": "LeftToes",
        "right_upper_leg": "RightUpperLeg",
        "right_lower_leg": "RightLowerLeg",
        "right_foot": "RightFoot",
        "right_toes": "RightToes",
        **_unity_finger_map(),
    },
    "mixamo": {
        "hips": "mixamorig:Hips",
        "spine": "mixamorig:Spine",
        "chest": "mixamorig:Spine1",
        "upper_chest": "mixamorig:Spine2",
        "neck": "mixamorig:Neck",
        "head": "mixamorig:Head",
        "left_shoulder": "mixamorig:LeftShoulder",
        "left_upper_arm": "mixamorig:LeftArm",
        "left_lower_arm": "mixamorig:LeftForeArm",
        "left_hand": "mixamorig:LeftHand",
        "right_shoulder": "mixamorig:RightShoulder",
        "right_upper_arm": "mixamorig:RightArm",
        "right_lower_arm": "mixamorig:RightForeArm",
        "right_hand": "mixamorig:RightHand",
        "left_upper_leg": "mixamorig:LeftUpLeg",
        "left_lower_leg": "mixamorig:LeftLeg",
        "left_foot": "mixamorig:LeftFoot",
        "left_toes": "mixamorig:LeftToeBase",
        "right_upper_leg": "mixamorig:RightUpLeg",
        "right_lower_leg": "mixamorig:RightLeg",
        "right_foot": "mixamorig:RightFoot",
        "right_toes": "mixamorig:RightToeBase",
        **_mixamo_finger_map(),
    },
    "assetstudio_engine": {
        "hips": "Hips",
        "spine": "Spine",
        "chest": "Chest",
        "neck": "Neck",
        "head": "Head",
        "left_upper_arm": "LeftUpperArm",
        "left_lower_arm": "LeftLowerArm",
        "left_hand": "LeftHand",
        "right_upper_arm": "RightUpperArm",
        "right_lower_arm": "RightLowerArm",
        "right_hand": "RightHand",
        "left_upper_leg": "LeftUpperLeg",
        "left_lower_leg": "LeftLowerLeg",
        "left_foot": "LeftFoot",
        "right_upper_leg": "RightUpperLeg",
        "right_lower_leg": "RightLowerLeg",
        "right_foot": "RightFoot",
    },
    "assetstudio_mannequin": {
        "hips": "Hips",
        "spine": "Spine",
        "chest": "Spine1",
        "upper_chest": "Spine2",
        "neck": "Neck",
        "head": "Head",
        "jaw": "jaw",
        "left_shoulder": "LeftShoulder",
        "left_upper_arm": "LeftArm",
        "left_lower_arm": "LeftForeArm",
        "left_hand": "LeftHand",
        "right_shoulder": "RightShoulder",
        "right_upper_arm": "RightArm",
        "right_lower_arm": "RightForeArm",
        "right_hand": "RightHand",
        "left_upper_leg": "LeftUpLeg",
        "left_lower_leg": "LeftLeg",
        "left_foot": "LeftFoot",
        "left_toes": "LeftToeBase",
        "right_upper_leg": "RightUpLeg",
        "right_lower_leg": "RightLeg",
        "right_foot": "RightFoot",
        "right_toes": "RightToeBase",
        **_mannequin_finger_map(),
    },
    "quaternius_ual": {
        "hips": "Hips",
        "spine": "Spine",
        "chest": "Spine1",
        "upper_chest": "Spine2",
        "neck": "Neck",
        "head": "Head",
        "left_shoulder": "LeftShoulder",
        "left_upper_arm": "LeftUpperArm",
        "left_lower_arm": "LeftLowerArm",
        "left_hand": "LeftHand",
        "right_shoulder": "RightShoulder",
        "right_upper_arm": "RightUpperArm",
        "right_lower_arm": "RightLowerArm",
        "right_hand": "RightHand",
        "left_upper_leg": "LeftUpperLeg",
        "left_lower_leg": "LeftLowerLeg",
        "left_foot": "LeftFoot",
        "left_toes": "LeftToeBase",
        "right_upper_leg": "RightUpperLeg",
        "right_lower_leg": "RightLowerLeg",
        "right_foot": "RightFoot",
        "right_toes": "RightToeBase",
        **_ue5_finger_map(),
    },
}

KNOWN_SKELETON_STANDARDS: frozenset[str] = frozenset(SKELETON_STANDARD_MAPS.keys())

_ENGINE_JOINT_TO_CANONICAL: dict[str, str] = {
    bone: slot for slot, bone in SKELETON_STANDARD_MAPS["assetstudio_engine"].items()
}


@dataclass
class ResolvedRigMap:
    slot_map: dict[str, int]
    direct_pairs: dict[str, str]
    root_bone: str | None
    chains: list[list[str]]
    rig_type: str
    skeleton_standard: str | None
    source: str
    vrm_detected: bool


def raise_rig_map_required(
    asset_id: str | None = None,
    missing_slots: list[str] | tuple[str, ...] | None = None,
    *,
    reason: str | None = None,
) -> Any:
    missing = list(dict.fromkeys(str(s) for s in (missing_slots or []) if s))
    aid = str(asset_id or "<unknown>")
    if missing:
        detail = tr(
            "资产 {asset_id} 缺少骨架映射槽位：{slots}。请保存骨架映射或选择骨架标准。",
            asset_id=aid,
            slots=", ".join(missing),
        )
    elif reason:
        detail = tr(
            "资产 {asset_id} 需要骨架映射：{reason}。请保存骨架映射或选择骨架标准。",
            asset_id=aid,
            reason=reason,
        )
    else:
        detail = tr(
            "资产 {asset_id} 尚未配置骨架映射或骨架标准，请先保存骨架映射或选择骨架标准。",
            asset_id=aid,
        )
    raise Problem(
        422,
        detail,
        code="RIG_MAP_REQUIRED",
        extra={"assetId": asset_id, "missingSlots": missing},
    )


@dataclass
class _GLBDocument:
    gltf: dict[str, Any]
    bin_data: bytearray
    has_bin_chunk: bool
    extra_chunks: list[tuple[int, bytes]]


# ---------------------------------------------------------------------------
# GLB 2.0 parsing and serialization
# ---------------------------------------------------------------------------


def _is_compression_extension(name: str) -> bool:
    lower = name.lower()
    return any(tok in lower for tok in _UNSUPPORTED_EXT_TOKENS)


def _check_root_extensions(gltf: dict[str, Any]) -> None:
    for ext in gltf.get("extensionsRequired", []):
        if isinstance(ext, str) and _is_compression_extension(ext):
            raise ValueError(f"Unsupported compressed glTF extension required: {ext}")


def _check_object_compression(obj: dict[str, Any], context: str) -> None:
    extensions = obj.get("extensions")
    if isinstance(extensions, dict):
        for ext_name in extensions:
            if isinstance(ext_name, str) and _is_compression_extension(ext_name):
                raise ValueError(
                    f"Unsupported compressed extension {ext_name!r} on {context}"
                )


class GlbBytes(bytes):
    """A GLB held in memory with an optional stem label."""

    def __new__(cls, data: bytes, stem: str = ""):
        obj = super().__new__(cls, data)
        obj.stem = stem
        return obj


def _load_glb(path: Path | bytes, *, allow_decompress: bool = True) -> _GLBDocument:
    # Catalogue presets arrive as decrypted bytes and are never written to disk (core_daemon/presets/store.py).
    raw, path = (bytes(path), "<memory>") if isinstance(path, (bytes, bytearray, memoryview)) else (Path(path).read_bytes(), path)
    if len(raw) < 12:
        raise ValueError(f"Invalid GLB file (too short: {len(raw)} bytes): {path}")

    magic, version, declared_length = struct.unpack_from("<3I", raw, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic header (expected glTF): {path}")
    if version != GLB_VERSION:
        raise ValueError(f"Unsupported GLB version {version} (expected 2): {path}")
    if declared_length < 12 or declared_length > len(raw):
        raise ValueError(
            f"Invalid GLB declared length {declared_length} for {len(raw)} bytes: {path}"
        )

    offset = 12
    if offset + 8 > declared_length:
        raise ValueError("GLB missing mandatory JSON chunk")

    json_len, json_type = struct.unpack_from("<2I", raw, offset)
    offset += 8
    if json_type != CHUNK_TYPE_JSON:
        raise ValueError("GLB first chunk is not a JSON chunk")
    if offset + json_len > declared_length:
        raise ValueError("GLB JSON chunk exceeds file length")

    json_bytes = raw[offset : offset + json_len]
    offset += json_len
    try:
        gltf = json.loads(json_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid GLB JSON chunk: {exc}") from exc

    if not isinstance(gltf, dict):
        raise ValueError("GLB JSON root must be an object")

    if allow_decompress:
        from . import glb_codec

        comp = glb_codec.inspect_glb_compression(raw)
        if comp["compressed"]:
            raw, _ = glb_codec.decompress_glb_bytes(raw)
            return _load_glb(raw, allow_decompress=False)

    _check_root_extensions(gltf)

    bin_data = bytearray()
    has_bin_chunk = False
    extra_chunks: list[tuple[int, bytes]] = []

    while offset < declared_length:
        if offset + 8 > declared_length:
            raise ValueError("Truncated chunk header in GLB")
        chunk_len, chunk_type = struct.unpack_from("<2I", raw, offset)
        offset += 8
        if offset + chunk_len > declared_length:
            raise ValueError("GLB chunk length exceeds file length")
        chunk_bytes = raw[offset : offset + chunk_len]
        offset += chunk_len

        if chunk_type == CHUNK_TYPE_BIN and not has_bin_chunk:
            bin_data = bytearray(chunk_bytes)
            has_bin_chunk = True
        else:
            extra_chunks.append((chunk_type, chunk_bytes))

    return _GLBDocument(
        gltf=gltf,
        bin_data=bin_data,
        has_bin_chunk=has_bin_chunk,
        extra_chunks=extra_chunks,
    )


def _pad_bytes(data: bytes | bytearray, pad_byte: bytes) -> bytes:
    rem = len(data) % 4
    if rem == 0:
        return bytes(data)
    return bytes(data) + pad_byte * (4 - rem)


def _dump_glb(doc: _GLBDocument) -> bytes:
    json_raw = json.dumps(
        doc.gltf, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    json_padded = _pad_bytes(json_raw, b" ")

    chunks: list[tuple[int, bytes]] = [(CHUNK_TYPE_JSON, json_padded)]

    if doc.has_bin_chunk or len(doc.bin_data) > 0:
        bin_padded = _pad_bytes(doc.bin_data, b"\x00")
        buffers = doc.gltf.get("buffers")
        if isinstance(buffers, list) and buffers and "uri" not in buffers[0]:
            buffers[0]["byteLength"] = len(bin_padded)
        chunks.append((CHUNK_TYPE_BIN, bin_padded))

    for chunk_type, chunk_bytes in doc.extra_chunks:
        chunks.append((chunk_type, _pad_bytes(chunk_bytes, b"\x00")))

    total_length = 12 + sum(8 + len(payload) for _, payload in chunks)
    out = bytearray(total_length)
    struct.pack_into("<3I", out, 0, GLB_MAGIC, GLB_VERSION, total_length)

    pos = 12
    for chunk_type, payload in chunks:
        struct.pack_into("<2I", out, pos, len(payload), chunk_type)
        pos += 8
        out[pos : pos + len(payload)] = payload
        pos += len(payload)

    return bytes(out)


# ---------------------------------------------------------------------------
# Buffer & accessor reading / append-only float32 writing
# ---------------------------------------------------------------------------


def _get_buffer_bytes(doc: _GLBDocument, buffer_index: int) -> bytes | bytearray:
    buffers = doc.gltf.get("buffers", [])
    if not (0 <= buffer_index < len(buffers)):
        raise ValueError(f"Buffer index {buffer_index} out of range")
    buf_def = buffers[buffer_index]
    _check_object_compression(buf_def, f"buffers[{buffer_index}]")
    uri = buf_def.get("uri")
    if uri is None:
        if buffer_index != 0 or not doc.has_bin_chunk:
            raise ValueError(
                f"Buffer {buffer_index} references GLB BIN chunk which is unavailable"
            )
        return doc.bin_data
    if isinstance(uri, str) and uri.startswith("data:"):
        comma = uri.find(",")
        if comma == -1:
            raise ValueError(f"Malformed data URI in buffers[{buffer_index}]")
        return base64.b64decode(uri[comma + 1 :])
    raise ValueError(
        f"External buffer URI is not supported in self-contained GLB: {uri!r}"
    )


def _read_accessor(
    doc: _GLBDocument,
    accessor_index: int,
    expected_type: str | None = None,
) -> np.ndarray:
    accessors = doc.gltf.get("accessors", [])
    if not (0 <= accessor_index < len(accessors)):
        raise ValueError(f"Accessor index {accessor_index} out of range")
    acc = accessors[accessor_index]
    _check_object_compression(acc, f"accessors[{accessor_index}]")

    if "sparse" in acc:
        raise ValueError(
            f"Unsupported sparse accessor at accessors[{accessor_index}]"
        )

    acc_type = acc.get("type")
    if acc_type not in _TYPE_COUNTS:
        raise ValueError(
            f"Unsupported accessor type {acc_type!r} at accessors[{accessor_index}]"
        )
    if expected_type is not None and acc_type != expected_type:
        raise ValueError(
            f"Accessor {accessor_index} has type {acc_type!r}, expected {expected_type!r}"
        )

    comp_type = acc.get("componentType")
    if comp_type not in _COMPONENT_INFO:
        raise ValueError(
            f"Unsupported componentType {comp_type!r} at accessors[{accessor_index}]"
        )
    dtype_str, comp_size, norm_div, is_signed = _COMPONENT_INFO[comp_type]
    dtype = np.dtype(dtype_str)
    num_comps = _TYPE_COUNTS[acc_type]
    count = int(acc.get("count", 0))
    if count <= 0:
        raise ValueError(
            f"Accessor {accessor_index} has invalid count {count} (must be >= 1)"
        )

    if "bufferView" not in acc:
        raise ValueError(
            f"Accessor {accessor_index} has no bufferView (implicit zero accessors unsupported)"
        )

    bv_index = int(acc["bufferView"])
    buffer_views = doc.gltf.get("bufferViews", [])
    if not (0 <= bv_index < len(buffer_views)):
        raise ValueError(
            f"bufferView index {bv_index} out of range for accessors[{accessor_index}]"
        )
    bv = buffer_views[bv_index]
    _check_object_compression(bv, f"bufferViews[{bv_index}]")
    if "buffer" not in bv:
        raise ValueError(
            f"bufferViews[{bv_index}] is missing 'buffer' (possibly compressed)"
        )

    buf_bytes = _get_buffer_bytes(doc, int(bv["buffer"]))
    bv_offset = int(bv.get("byteOffset", 0))
    bv_length = int(bv["byteLength"])
    acc_offset = int(acc.get("byteOffset", 0))
    elem_size = comp_size * num_comps
    stride = int(bv.get("byteStride") or elem_size)

    if bv_offset < 0 or acc_offset < 0 or bv_length < 0:
        raise ValueError(
            f"Negative byte offset/length on accessors[{accessor_index}] / bufferViews[{bv_index}]"
        )
    if stride < elem_size:
        raise ValueError(
            f"Invalid byteStride {stride} < element size {elem_size} on bufferViews[{bv_index}]"
        )

    required_in_bv = acc_offset + (count - 1) * stride + elem_size
    if required_in_bv > bv_length:
        raise ValueError(
            f"Accessor {accessor_index} exceeds bufferViews[{bv_index}] bounds "
            f"({required_in_bv} > {bv_length})"
        )
    start = bv_offset + acc_offset
    span = (count - 1) * stride + elem_size
    if start + span > len(buf_bytes):
        raise ValueError(
            f"Accessor {accessor_index} exceeds buffer bounds "
            f"({start + span} > {len(buf_bytes)})"
        )

    if stride == elem_size:
        raw = np.frombuffer(
            buf_bytes, dtype=dtype, count=count * num_comps, offset=start
        ).copy()
        arr = raw.reshape((count, num_comps)) if num_comps > 1 else raw
    else:
        byte_arr = np.frombuffer(buf_bytes, dtype=np.uint8, count=span, offset=start)
        strided = np.lib.stride_tricks.as_strided(
            byte_arr, shape=(count, elem_size), strides=(stride, 1)
        )
        packed = np.ascontiguousarray(strided)
        arr = packed.view(dtype).reshape((count, num_comps))
        if num_comps == 1:
            arr = arr.reshape((count,))

    result = arr.astype(np.float64)
    if acc.get("normalized", False) and norm_div is not None:
        result = result / norm_div
        if is_signed:
            result = np.maximum(result, -1.0)

    if not np.all(np.isfinite(result)):
        raise ValueError(f"Accessor {accessor_index} contains non-finite values")
    return result


def _ensure_bin_buffer(doc: _GLBDocument) -> None:
    buffers = doc.gltf.setdefault("buffers", [])
    if not buffers:
        buffers.append({"byteLength": len(doc.bin_data)})
        doc.has_bin_chunk = True
        return

    if "uri" in buffers[0]:
        # Insert a GLB BIN chunk at buffer index 0 while preserving existing data-URI buffers.
        for bv in doc.gltf.get("bufferViews", []):
            if "buffer" in bv:
                bv["buffer"] = int(bv["buffer"]) + 1
        buffers.insert(0, {"byteLength": len(doc.bin_data)})
        doc.has_bin_chunk = True
    else:
        doc.has_bin_chunk = True


def _append_float32_accessor(
    doc: _GLBDocument, data: np.ndarray, acc_type: str
) -> int:
    if acc_type not in _TYPE_COUNTS:
        raise ValueError(f"Unsupported accessor type: {acc_type}")
    num_comps = _TYPE_COUNTS[acc_type]

    arr = np.asarray(data, dtype="<f4")
    if num_comps == 1:
        arr = arr.reshape((-1,))
    else:
        arr = arr.reshape((-1, num_comps))
    count = int(arr.shape[0])
    if count <= 0:
        raise ValueError("Cannot write empty accessor")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Cannot write accessor containing NaN or Inf values")

    arr = np.ascontiguousarray(arr, dtype="<f4")
    _ensure_bin_buffer(doc)

    pad = (-len(doc.bin_data)) % 4
    if pad:
        doc.bin_data.extend(b"\x00" * pad)

    byte_offset = len(doc.bin_data)
    raw_bytes = arr.tobytes()
    doc.bin_data.extend(raw_bytes)
    doc.gltf["buffers"][0]["byteLength"] = len(doc.bin_data)

    buffer_views = doc.gltf.setdefault("bufferViews", [])
    bv_index = len(buffer_views)
    buffer_views.append(
        {
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": len(raw_bytes),
        }
    )

    if num_comps == 1:
        min_vals = [float(np.min(arr))]
        max_vals = [float(np.max(arr))]
    else:
        min_vals = [float(v) for v in np.min(arr, axis=0)]
        max_vals = [float(v) for v in np.max(arr, axis=0)]

    accessors = doc.gltf.setdefault("accessors", [])
    acc_index = len(accessors)
    accessors.append(
        {
            "bufferView": bv_index,
            "componentType": 5126,
            "count": count,
            "type": acc_type,
            "min": min_vals,
            "max": max_vals,
        }
    )
    return acc_index


# ---------------------------------------------------------------------------
# Quaternion, Euler, and transform hierarchy math (glTF [x, y, z, w])
# ---------------------------------------------------------------------------


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    q_arr = np.asarray(q, dtype=np.float64)
    norm = float(np.linalg.norm(q_arr))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q_arr / norm


def _quat_normalize_batch(qs: np.ndarray) -> np.ndarray:
    arr = np.asarray(qs, dtype=np.float64).reshape((-1, 4))
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    bad = norms[:, 0] < 1e-12
    safe_norms = np.where(norms < 1e-12, 1.0, norms)
    out = arr / safe_norms
    if np.any(bad):
        out[bad] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return out


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    x2, y2, z2, w2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def _quat_mul_batch(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    x1, y1, z1, w1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    x2, y2, z2, w2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )


def _euler_xyz_deg_to_quat(rx: float, ry: float, rz: float) -> np.ndarray:
    hx = math.radians(rx) * 0.5
    hy = math.radians(ry) * 0.5
    hz = math.radians(rz) * 0.5
    sx, cx = math.sin(hx), math.cos(hx)
    sy, cy = math.sin(hy), math.cos(hy)
    sz, cz = math.sin(hz), math.cos(hz)
    # Extrinsic XYZ: Rz(z) * Ry(y) * Rx(x) = qz * qy * qx
    q = np.array(
        [
            cz * cy * sx - sz * sy * cx,
            cz * sy * cx + sz * cy * sx,
            sz * cy * cx - cz * sy * sx,
            cz * cy * cx + sz * sy * sx,
        ],
        dtype=np.float64,
    )
    return _quat_normalize(q)


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    a = _quat_normalize(q0)
    b = _quat_normalize(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.999995:
        return _quat_normalize((1.0 - alpha) * a + alpha * b)
    theta_0 = math.acos(min(1.0, max(-1.0, dot)))
    sin_theta_0 = math.sin(theta_0)
    s0 = math.sin((1.0 - alpha) * theta_0) / sin_theta_0
    s1 = math.sin(alpha * theta_0) / sin_theta_0
    return _quat_normalize(s0 * a + s1 * b)


def _quat_to_mat3(q: np.ndarray) -> np.ndarray:
    u = _quat_normalize(q)
    x, y, z, w = float(u[0]), float(u[1]), float(u[2]), float(u[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _mat3_to_quat(rot: np.ndarray) -> np.ndarray:
    m = np.asarray(rot, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m[0, 0] - m[1, 1] - m[2, 2]))
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m[1, 1] - m[0, 0] - m[2, 2]))
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m[2, 2] - m[0, 0] - m[1, 1]))
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return _quat_normalize(np.array([x, y, z, w], dtype=np.float64))


def _decompose_trs_matrix(
    mat_col_major: list[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = np.asarray(mat_col_major, dtype=np.float64).reshape((4, 4), order="F")
    t = m[:3, 3].copy()
    linear = m[:3, :3].copy()
    sx = float(np.linalg.norm(linear[:, 0]))
    sy = float(np.linalg.norm(linear[:, 1]))
    sz = float(np.linalg.norm(linear[:, 2]))
    if float(np.linalg.det(linear)) < 0.0:
        sx = -sx
    s = np.array([sx, sy, sz], dtype=np.float64)

    rot = np.eye(3, dtype=np.float64)
    if abs(sx) > 1e-12 and abs(sy) > 1e-12 and abs(sz) > 1e-12:
        rot[:, 0] = linear[:, 0] / sx
        rot[:, 1] = linear[:, 1] / sy
        rot[:, 2] = linear[:, 2] / sz
        u, _, vt = np.linalg.svd(rot)
        rot = u @ vt
        if float(np.linalg.det(rot)) < 0.0:
            u[:, -1] *= -1.0
            rot = u @ vt
    q = _mat3_to_quat(rot)
    return t, q, s


def _node_local_trs(node: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "matrix" in node:
        return _decompose_trs_matrix(node["matrix"])
    t = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    q = _quat_normalize(
        np.asarray(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
    )
    s = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    return t, q, s


def _trs_to_mat4(t: np.ndarray, q: np.ndarray, s: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    rot = _quat_to_mat3(q)
    m[:3, 0] = rot[:, 0] * s[0]
    m[:3, 1] = rot[:, 1] * s[1]
    m[:3, 2] = rot[:, 2] * s[2]
    m[:3, 3] = t
    return m


def _ensure_node_trs(node: dict[str, Any]) -> None:
    """Convert a glTF node with 'matrix' to TRS so animation channels are spec-valid."""
    if "matrix" not in node:
        return
    t, q, s = _decompose_trs_matrix(node["matrix"])
    del node["matrix"]
    node["translation"] = [float(v) for v in t]
    node["rotation"] = [float(v) for v in q]
    node["scale"] = [float(v) for v in s]


def _build_hierarchy(
    nodes: list[dict[str, Any]],
) -> tuple[
    dict[int, int],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
]:
    num_nodes = len(nodes)
    parent_of: dict[int, int] = {}
    for parent_idx, node in enumerate(nodes):
        for child_idx in node.get("children", []):
            if 0 <= child_idx < num_nodes:
                parent_of[child_idx] = parent_idx

    local_ts: list[np.ndarray] = []
    local_qs: list[np.ndarray] = []
    local_mats: list[np.ndarray] = []
    for node in nodes:
        t, q, s = _node_local_trs(node)
        local_ts.append(t)
        local_qs.append(q)
        local_mats.append(_trs_to_mat4(t, q, s))

    world_qs: list[np.ndarray | None] = [None] * num_nodes
    world_mats: list[np.ndarray | None] = [None] * num_nodes

    def _compute(idx: int, visiting: set[int]) -> tuple[np.ndarray, np.ndarray]:
        if world_qs[idx] is not None and world_mats[idx] is not None:
            return world_qs[idx], world_mats[idx]  # type: ignore[return-value]
        if idx in visiting:
            raise ValueError(f"Cycle detected in glTF node hierarchy at node {idx}")
        visiting.add(idx)
        parent_idx = parent_of.get(idx)
        if parent_idx is None:
            wq = local_qs[idx]
            wm = local_mats[idx]
        else:
            pq, pm = _compute(parent_idx, visiting)
            wq = _quat_normalize(_quat_mul(pq, local_qs[idx]))
            wm = pm @ local_mats[idx]
        visiting.remove(idx)
        world_qs[idx] = wq
        world_mats[idx] = wm
        return wq, wm

    for idx in range(num_nodes):
        _compute(idx, set())

    return (
        parent_of,
        local_ts,
        local_qs,
        [q for q in world_qs if q is not None],
        [m for m in world_mats if m is not None],
    )


# ---------------------------------------------------------------------------
# Sampler validation & reading helpers
# ---------------------------------------------------------------------------


def _validate_sampler(
    sampler: dict[str, Any], context: str
) -> str:
    _check_object_compression(sampler, context)
    interp = sampler.get("interpolation", "LINEAR")
    if interp == "CUBICSPLINE":
        raise ValueError(
            f"Unsupported CUBICSPLINE sampler interpolation at {context}"
        )
    if interp not in ("LINEAR", "STEP"):
        raise ValueError(
            f"Unsupported sampler interpolation {interp!r} at {context}"
        )
    if "input" not in sampler or "output" not in sampler:
        raise ValueError(f"Sampler missing input or output accessor at {context}")
    return str(interp)


def _read_sampler_track(
    doc: _GLBDocument,
    sampler: dict[str, Any],
    expected_output_type: str,
    context: str,
) -> tuple[np.ndarray, np.ndarray, str]:
    interp = _validate_sampler(sampler, context)
    times = _read_accessor(doc, int(sampler["input"]), expected_type="SCALAR")
    values = _read_accessor(
        doc, int(sampler["output"]), expected_type=expected_output_type
    )
    if len(times) != len(values):
        raise ValueError(
            f"Sampler keyframe count mismatch at {context}: "
            f"{len(times)} timestamps vs {len(values)} values"
        )
    if expected_output_type == "VEC4":
        values = _quat_normalize_batch(values)
    return times, values, interp


def _sample_rotation_track(
    times: np.ndarray,
    quats: np.ndarray,
    interp: str,
    query_times: np.ndarray,
) -> np.ndarray:
    n_keys = len(times)
    out = np.empty((len(query_times), 4), dtype=np.float64)
    for i, t_val in enumerate(query_times):
        t = float(t_val)
        if n_keys == 1 or t <= float(times[0]):
            out[i] = quats[0]
            continue
        if t >= float(times[-1]):
            out[i] = quats[-1]
            continue
        idx = int(np.searchsorted(times, t, side="right")) - 1
        idx = max(0, min(n_keys - 2, idx))
        if interp == "STEP":
            out[i] = quats[idx]
            continue
        dt = float(times[idx + 1] - times[idx])
        if dt <= 1e-12:
            out[i] = quats[idx + 1]
        else:
            alpha = (t - float(times[idx])) / dt
            out[i] = _quat_slerp(quats[idx], quats[idx + 1], alpha)
    return out


# ---------------------------------------------------------------------------
# edit_motion
# ---------------------------------------------------------------------------


def _parse_euler_param(rotation: Any) -> tuple[float, float, float]:
    if isinstance(rotation, dict):
        try:
            vals = [rotation["x"], rotation["y"], rotation["z"]]
        except KeyError as exc:
            raise ValueError(
                "rotation dict must contain 'x', 'y', and 'z' degree values"
            ) from exc
    elif isinstance(rotation, (list, tuple, np.ndarray)):
        if len(rotation) != 3:
            raise ValueError(
                f"rotation must have exactly 3 Euler xyz degree values, got {len(rotation)}"
            )
        vals = list(rotation)
    else:
        raise ValueError("rotation must be a 3-element sequence or {x, y, z} dict")

    parsed: list[float] = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float, np.number)):
            raise ValueError(f"Invalid non-numeric Euler rotation component: {v!r}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite Euler rotation component: {v!r}")
        parsed.append(fv)
    return parsed[0], parsed[1], parsed[2]


def _parse_frame_param(frame: Any) -> int:
    if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
        raise ValueError(f"frame must be a non-negative integer, got {frame!r}")
    frame_int = int(frame)
    if frame_int < 0:
        raise ValueError(f"frame must be a non-negative integer, got {frame_int}")
    return frame_int


def _parse_speed_param(speed: Any) -> float:
    if isinstance(speed, bool) or not isinstance(speed, (int, float, np.number)):
        raise ValueError(f"speed must be a positive finite number, got {speed!r}")
    val = float(speed)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"speed must be a positive finite number, got {speed!r}")
    return val


def _select_animation(gltf: dict[str, Any], clip_index: int) -> dict[str, Any]:
    clips = gltf.get("animations", [])
    if type(clip_index) is not int or not 0 <= clip_index < len(clips):
        raise ValueError(f"clip_index {clip_index!r} out of range for {len(clips)} animations")
    return clips[clip_index]


def _find_joint_node(
    gltf: dict[str, Any],
    joint_name: str,
    primary_anim: dict[str, Any] | None,
    *,
    rig_map: dict[str, int] | None = None,
    asset_id: str | None = None,
) -> int:
    nodes = gltf.get("nodes", [])
    matches = [i for i, node in enumerate(nodes) if node.get("name") == joint_name]
    if not matches:
        if rig_map and joint_name in rig_map:
            return rig_map[joint_name]
        skin_joints = _collect_skin_joints(gltf)
        pool = skin_joints if skin_joints else list(range(len(nodes)))
        available = [
            str(nodes[i].get("name"))
            for i in pool
            if 0 <= i < len(nodes) and isinstance(nodes[i].get("name"), str) and nodes[i].get("name")
        ]
        raise Problem(
            422,
            tr(
                "在骨骼中找不到 {joint}；可用骨骼：{bones}",
                joint=joint_name,
                bones=", ".join(available[:40]) or "<none>",
            ),
            code="BONE_NOT_FOUND",
            extra={"assetId": asset_id, "bone": joint_name, "availableBones": available},
        )
    if len(matches) == 1:
        return matches[0]

    if primary_anim is not None:
        animated_nodes = {
            ch["target"]["node"]
            for ch in primary_anim.get("channels", [])
            if isinstance(ch.get("target"), dict)
            and "node" in ch["target"]
            and ch["target"].get("path") == "rotation"
        }
        for idx in matches:
            if idx in animated_nodes:
                return idx

    skin_joints_set: set[int] = set()
    for skin in gltf.get("skins", []):
        skin_joints_set.update(skin.get("joints", []))
    for idx in matches:
        if idx in skin_joints_set:
            return idx

    return matches[0]


def edit_motion(
    source: Path | bytes,
    params: dict[str, Any],
    clip_index: int = 0,
    *,
    store: Any | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
) -> bytes:
    """Edit keyframe rotation and/or playback speed on a selected GLB2 animation.

    Parameters in ``params``:
      - ``joint`` (str, optional): Target bone/node name. When non-empty,
        inserts or replaces a rotation keyframe on that node.
      - ``frame`` (int): Frame index at 30 fps (required when ``joint`` is non-empty).
      - ``rotation`` (sequence[3] | dict): Local Euler XYZ rotation in degrees
        (required when ``joint`` is non-empty).
      - ``speed`` (float, optional): Positive speed multiplier for the entire
        primary animation (times are divided by ``speed``).
    """
    if not isinstance(params, dict):
        raise ValueError("params must be a dict")

    doc = _load_glb(source)

    raw_joint = params.get("joint")
    if raw_joint is None:
        joint_name = ""
    elif isinstance(raw_joint, str):
        joint_name = raw_joint.strip()
    else:
        raise ValueError(f"joint must be a string, got {type(raw_joint).__name__}")

    speed: float | None = None
    if "speed" in params and params["speed"] is not None:
        speed = _parse_speed_param(params["speed"])

    frame_idx: int | None = None
    new_quat: np.ndarray | None = None
    if joint_name:
        if "frame" not in params or params["frame"] is None:
            raise ValueError("frame is required when joint is specified")
        if "rotation" not in params or params["rotation"] is None:
            raise ValueError("rotation is required when joint is specified")
        frame_idx = _parse_frame_param(params["frame"])
        rx, ry, rz = _parse_euler_param(params["rotation"])
        new_quat = _euler_xyz_deg_to_quat(rx, ry, rz)

    animations = doc.gltf.get("animations")
    if not animations:
        if clip_index != 0:
            raise ValueError(f"clip_index {clip_index!r} out of range for empty animation list")
        if not joint_name:
            if speed is not None:
                raise ValueError("GLB contains no animations to scale speed")
            return _dump_glb(doc)
        animations = [{"name": "EditedMotion", "channels": [], "samplers": []}]
        doc.gltf["animations"] = animations

    primary_anim = _select_animation(doc.gltf, clip_index)
    _check_object_compression(primary_anim, f"animations[{clip_index}]")
    channels: list[dict[str, Any]] = primary_anim.setdefault("channels", [])
    samplers: list[dict[str, Any]] = primary_anim.setdefault("samplers", [])

    edited_sampler_idx: int | None = None
    edited_times: np.ndarray | None = None
    edited_quats: np.ndarray | None = None

    if joint_name and frame_idx is not None and new_quat is not None:
        resolved = resolve_rig_map(
            doc.gltf,
            store=store,
            asset_id=asset_id,
            rig_profile=rig_profile,
            bone_map=bone_map,
            skeleton_standard=skeleton_standard,
            allow_empty=True,
        )
        node_idx = _find_joint_node(
            doc.gltf,
            joint_name,
            primary_anim,
            rig_map=resolved.slot_map,
            asset_id=asset_id,
        )
        _ensure_node_trs(doc.gltf["nodes"][node_idx])
        key_time = float(frame_idx) / DEFAULT_FPS

        target_channel: dict[str, Any] | None = None
        for ch in channels:
            target = ch.get("target")
            if (
                isinstance(target, dict)
                and target.get("node") == node_idx
                and target.get("path") == "rotation"
            ):
                target_channel = ch
                break

        if target_channel is not None:
            orig_sampler_idx = int(target_channel["sampler"])
            if not (0 <= orig_sampler_idx < len(samplers)):
                raise ValueError(
                    f"Sampler index {orig_sampler_idx} out of range in animations[{clip_index}]"
                )
            orig_sampler = samplers[orig_sampler_idx]
            times, quats, interp = _read_sampler_track(
                doc,
                orig_sampler,
                "VEC4",
                f"animations[{clip_index}].samplers[{orig_sampler_idx}]",
            )

            tol = max(1e-4, abs(key_time) * 1e-5)
            diffs = np.abs(times - key_time)
            closest = int(np.argmin(diffs))
            if float(diffs[closest]) <= tol:
                times = times.copy()
                quats = quats.copy()
                times[closest] = key_time
                quats[closest] = new_quat
            else:
                insert_pos = int(np.searchsorted(times, key_time))
                times = np.insert(times, insert_pos, key_time)
                quats = np.insert(quats, insert_pos, new_quat, axis=0)

            # Copy-on-write sampler if shared by another channel.
            ref_count = sum(
                1 for ch in channels if ch.get("sampler") == orig_sampler_idx
            )
            if ref_count > 1:
                new_sampler = dict(orig_sampler)
                new_sampler["interpolation"] = interp
                edited_sampler_idx = len(samplers)
                samplers.append(new_sampler)
                target_channel["sampler"] = edited_sampler_idx
            else:
                edited_sampler_idx = orig_sampler_idx

            edited_times = times
            edited_quats = quats
        else:
            edited_sampler_idx = len(samplers)
            samplers.append({"input": -1, "output": -1, "interpolation": "LINEAR"})
            channels.append(
                {
                    "sampler": edited_sampler_idx,
                    "target": {"node": node_idx, "path": "rotation"},
                }
            )
            edited_times = np.array([key_time], dtype=np.float64)
            edited_quats = new_quat.reshape((1, 4))

    if speed is not None:
        # Validate every sampler in the primary animation before scaling.
        for s_idx, sampler in enumerate(samplers):
            if s_idx == edited_sampler_idx:
                continue
            _validate_sampler(sampler, f"animations[{clip_index}].samplers[{s_idx}]")

        if speed != 1.0:
            scaled_input_map: dict[int, int] = {}
            for s_idx, sampler in enumerate(samplers):
                if s_idx == edited_sampler_idx:
                    continue
                old_input = int(sampler["input"])
                if old_input not in scaled_input_map:
                    old_times = _read_accessor(
                        doc, old_input, expected_type="SCALAR"
                    )
                    new_times = old_times / speed
                    scaled_input_map[old_input] = _append_float32_accessor(
                        doc, new_times, "SCALAR"
                    )
                sampler["input"] = scaled_input_map[old_input]

            if edited_times is not None:
                edited_times = edited_times / speed

    if (
        edited_sampler_idx is not None
        and edited_times is not None
        and edited_quats is not None
    ):
        in_acc = _append_float32_accessor(doc, edited_times, "SCALAR")
        out_acc = _append_float32_accessor(doc, edited_quats, "VEC4")
        samplers[edited_sampler_idx]["input"] = in_acc
        samplers[edited_sampler_idx]["output"] = out_acc

    return _dump_glb(doc)


# ---------------------------------------------------------------------------
# Explicit rig map resolution (profile -> VRM -> explicit skeleton standard)
# ---------------------------------------------------------------------------


def _extract_vrm_humanoid_map(gltf: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    extensions = gltf.get("extensions")
    if not isinstance(extensions, dict):
        return out

    num_nodes = len(gltf.get("nodes", []))

    # VRM 1.0: extensions.VRMC_vrm.humanoid.humanBones
    vrmc = extensions.get("VRMC_vrm")
    if isinstance(vrmc, dict):
        humanoid = vrmc.get("humanoid")
        if isinstance(humanoid, dict):
            hb = humanoid.get("humanBones")
            if isinstance(hb, dict):
                has_left_meta = "leftThumbMetacarpal" in hb
                has_right_meta = "rightThumbMetacarpal" in hb
                for vrm_name, entry in hb.items():
                    if not isinstance(entry, dict) or "node" not in entry:
                        continue
                    node_idx = int(entry["node"])
                    if not (0 <= node_idx < num_nodes):
                        continue
                    key = vrm_name.lower()
                    if key == "leftthumbproximal" and has_left_meta:
                        canon = "left_thumb_2"
                    elif key == "rightthumbproximal" and has_right_meta:
                        canon = "right_thumb_2"
                    else:
                        canon = _VRM_TO_CANONICAL.get(key)
                    if canon and canon not in out:
                        out[canon] = node_idx

    # VRM 0.x: extensions.VRM.humanoid.humanBones
    vrm0 = extensions.get("VRM")
    if isinstance(vrm0, dict):
        humanoid = vrm0.get("humanoid")
        if isinstance(humanoid, dict):
            hb_list = humanoid.get("humanBones")
            if isinstance(hb_list, list):
                for entry in hb_list:
                    if not isinstance(entry, dict):
                        continue
                    bone = entry.get("bone")
                    node_val = entry.get("node")
                    if not isinstance(bone, str) or not isinstance(node_val, int):
                        continue
                    if not (0 <= node_val < num_nodes):
                        continue
                    canon = _VRM_TO_CANONICAL.get(bone.lower())
                    if canon and canon not in out:
                        out[canon] = node_val

    return out


def _match_standard_exact(
    gltf: dict[str, Any],
    standard: str,
    candidate_nodes: list[int],
    preferred_nodes: set[int] | None = None,
) -> dict[str, int]:
    """Match bone names using the exact-name table for an explicit skeleton standard."""
    std_table = SKELETON_STANDARD_MAPS.get(standard)
    if std_table is None:
        raise Problem(
            422,
            tr(
                "未知的骨架标准 {standard}，可选值：{allowed}",
                standard=standard,
                allowed=", ".join(sorted(KNOWN_SKELETON_STANDARDS)),
            ),
            code="INVALID_SKELETON_STANDARD",
            extra={"skeletonStandard": standard, "allowed": sorted(KNOWN_SKELETON_STANDARDS)},
        )
    nodes = gltf.get("nodes", [])
    preferred = preferred_nodes or set()
    ordered = sorted(candidate_nodes, key=lambda idx: (0 if idx in preferred else 1, idx))
    name_to_idx: dict[str, int] = {}
    for idx in ordered:
        if not (0 <= idx < len(nodes)):
            continue
        nm = nodes[idx].get("name")
        if isinstance(nm, str) and nm and nm not in name_to_idx:
            name_to_idx[nm] = idx

    result: dict[str, int] = {}
    used_nodes: set[int] = set()
    for canon, exact_bone in std_table.items():
        node_idx = name_to_idx.get(exact_bone)
        if node_idx is not None and node_idx not in used_nodes:
            result[canon] = node_idx
            used_nodes.add(node_idx)
    return result


def resolve_rig_map(
    gltf: dict[str, Any],
    *,
    candidate_nodes: list[int] | None = None,
    preferred_nodes: set[int] | None = None,
    store: Any | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
    required_slots: list[str] | tuple[str, ...] | None = None,
    allow_empty: bool = False,
) -> ResolvedRigMap:
    """Resolve canonical slot -> node index in strict order:
    1. saved / explicit rig profile (`RigProfileModel`),
    2. glTF VRM humanoid extension,
    3. explicit `skeletonStandard` exact-name table,
    4. otherwise raise `RIG_MAP_REQUIRED`.
    """
    from . import motion_doc

    nodes = gltf.get("nodes", [])
    skin_joints = _collect_skin_joints(gltf)
    candidates = list(candidate_nodes) if candidate_nodes is not None else (skin_joints or list(range(len(nodes))))
    candidate_set = set(candidates)

    saved_profile: dict[str, Any] | None = None
    asset_standard: str | None = None
    if store is not None and asset_id:
        saved_profile = motion_doc.load_rig_profile(store, asset_id)
        try:
            meta = store.asset(asset_id)
            asset_standard = str(meta.get("skeletonStandard") or "").strip() or None
        except Problem as exc:
            # Detached/unregistered asset IDs may still have a saved rig profile or explicit standard.
            if exc.status != 404:
                raise
            asset_standard = None

    # Merge saved profile with any explicit request-level bone_map / rig_profile overrides.
    slot_overrides, direct_pairs, root_bone, chains, profile_rig_type, profile_standard = _extract_rig_profile_full(
        saved_profile, bone_map, rig_profile
    )
    eff_standard = str(skeleton_standard or "").strip() or profile_standard or asset_standard or None

    # Validate explicit skeleton standard before applying.
    if eff_standard is not None and eff_standard not in SKELETON_STANDARD_MAPS:
        raise Problem(
            422,
            tr(
                "未知的骨架标准 {standard}，可选值：{allowed}",
                standard=eff_standard,
                allowed=", ".join(sorted(KNOWN_SKELETON_STANDARDS)),
            ),
            code="INVALID_SKELETON_STANDARD",
            extra={"assetId": asset_id, "skeletonStandard": eff_standard, "allowed": sorted(KNOWN_SKELETON_STANDARDS)},
        )

    slot_map: dict[str, int] = {}
    source = "none"

    # Priority 3: explicit skeletonStandard exact-name table.
    if eff_standard:
        std_map = _match_standard_exact(gltf, eff_standard, candidates, preferred_nodes=preferred_nodes)
        if std_map:
            slot_map.update(std_map)
            source = f"standard:{eff_standard}"

    # Priority 2: glTF VRM humanoid protocol extension.
    vrm_map = _extract_vrm_humanoid_map(gltf)
    vrm_detected = bool(vrm_map)
    if vrm_map:
        for canon, node_idx in vrm_map.items():
            if node_idx in candidate_set:
                for k in [k for k, v in slot_map.items() if v == node_idx and k != canon]:
                    del slot_map[k]
                slot_map[canon] = node_idx
        source = "vrm"

    # Priority 1: saved / explicit rig profile overrides.
    if slot_overrides:
        slot_map = _apply_bone_map_overrides(gltf, slot_map, slot_overrides, allowed_nodes=candidate_set)
        source = "profile"
    elif direct_pairs or root_bone or chains:
        source = "profile"

    rig_type = profile_rig_type or ("humanoid" if vrm_detected else "unknown")

    if not allow_empty:
        if not slot_map and not direct_pairs:
            raise_rig_map_required(asset_id, list(required_slots or ()))
        if required_slots:
            missing = [s for s in required_slots if s not in slot_map]
            if missing:
                raise_rig_map_required(asset_id, missing)

    return ResolvedRigMap(
        slot_map=slot_map,
        direct_pairs=direct_pairs,
        root_bone=root_bone,
        chains=chains,
        rig_type=rig_type,
        skeleton_standard=eff_standard,
        source=source,
        vrm_detected=vrm_detected,
    )


def _compute_height_ratio(
    src_world_mats: list[np.ndarray],
    src_map: dict[str, int],
    src_all_joints: list[int],
    dst_world_mats: list[np.ndarray],
    dst_map: dict[str, int],
    dst_all_joints: list[int],
) -> float:
    foot_keys = ("left_foot", "right_foot", "left_toes", "right_toes")

    def _hips_to_feet(mats: list[np.ndarray], cmap: dict[str, int]) -> float | None:
        if "hips" not in cmap:
            return None
        feet = [cmap[k] for k in foot_keys if k in cmap]
        if not feet:
            return None
        hips_y = float(mats[cmap["hips"]][1, 3])
        min_foot_y = min(float(mats[idx][1, 3]) for idx in feet)
        height = hips_y - min_foot_y
        return height if height > 1e-4 else None

    sh = _hips_to_feet(src_world_mats, src_map)
    dh = _hips_to_feet(dst_world_mats, dst_map)
    if sh is not None and dh is not None:
        return dh / sh

    def _y_span(mats: list[np.ndarray], indices: list[int]) -> float | None:
        if len(indices) < 2:
            return None
        ys = [float(mats[i][1, 3]) for i in indices]
        span = max(ys) - min(ys)
        return span if span > 1e-4 else None

    shared_keys = [k for k in src_map if k in dst_map]
    sh = _y_span(src_world_mats, [src_map[k] for k in shared_keys])
    dh = _y_span(dst_world_mats, [dst_map[k] for k in shared_keys])
    if sh is not None and dh is not None:
        return dh / sh

    sh = _y_span(src_world_mats, src_all_joints)
    dh = _y_span(dst_world_mats, dst_all_joints)
    if sh is not None and dh is not None:
        return dh / sh

    if "hips" in src_map and "hips" in dst_map:
        sy = abs(float(src_world_mats[src_map["hips"]][1, 3]))
        dy = abs(float(dst_world_mats[dst_map["hips"]][1, 3]))
        if sy > 1e-4 and dy > 1e-4:
            return dy / sy

    return 1.0


def _body_size(world_mats: list[np.ndarray], rig_map: dict[str, int]) -> float:
    """How big a body is at rest, 1.0 for a person: lengths in metres in this file are meant for one. By how high its hips are over
    its feet; without those, or lying down, by its two joints farthest from each other. Fewer than two joints have no size."""
    feet = [float(world_mats[rig_map[k]][1, 3]) for k in ("left_foot", "right_foot", "left_toes", "right_toes") if k in rig_map]
    if feet and "hips" in rig_map and (height := float(world_mats[rig_map["hips"]][1, 3]) - min(feet)) > 1e-4:
        return height / 0.9
    if len(rig_map) < 2:
        return 1.0
    points = np.array([world_mats[node][:3, 3] for node in rig_map.values()])
    widest = float(np.linalg.norm(points[:, None] - points[None], axis=2).max())
    return widest / 1.65 if widest > 1e-4 else 1.0


def _to_person(world_mats: list[np.ndarray], rig_map: dict[str, int]) -> np.ndarray:
    """The scaling that makes a body as big as a person."""
    return np.diag([1.0 / _body_size(world_mats, rig_map)] * 3 + [1.0])


def _collect_skin_joints(gltf: dict[str, Any]) -> list[int]:
    num_nodes = len(gltf.get("nodes", []))
    seen: set[int] = set()
    joints: list[int] = []
    for skin in gltf.get("skins", []):
        for j_idx in skin.get("joints", []):
            if isinstance(j_idx, int) and 0 <= j_idx < num_nodes and j_idx not in seen:
                seen.add(j_idx)
                joints.append(j_idx)
    return joints


_LIMB_ALIGNMENT_CHAINS: tuple[tuple[str, str, float], ...] = (
    ("left_shoulder", "left_upper_arm", 18.0),
    ("right_shoulder", "right_upper_arm", 18.0),
    ("left_upper_arm", "left_lower_arm", 70.0),
    ("left_lower_arm", "left_hand", 55.0),
    ("right_upper_arm", "right_lower_arm", 70.0),
    ("right_lower_arm", "right_hand", 55.0),
    ("left_upper_leg", "left_lower_leg", 35.0),
    ("left_lower_leg", "left_foot", 35.0),
    ("left_foot", "left_toes", 35.0),
    ("right_upper_leg", "right_lower_leg", 35.0),
    ("right_lower_leg", "right_foot", 35.0),
    ("right_foot", "right_toes", 35.0),
)


def _quat_from_to(u: np.ndarray, v: np.ndarray, max_deg: float = 180.0) -> np.ndarray:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-6 or nv < 1e-6:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    a = u / nu
    b = v / nv
    dot = max(-1.0, min(1.0, float(np.dot(a, b))))
    if dot > 0.9999:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    angle = math.acos(dot)
    if angle < math.radians(2.0):
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    clamped = min(angle, math.radians(max_deg))
    axis = np.cross(a, b)
    ax_norm = float(np.linalg.norm(axis))
    if ax_norm < 1e-6:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    axis = axis / ax_norm
    half = 0.5 * clamped
    return _quat_normalize(
        np.array(
            [axis[0] * math.sin(half), axis[1] * math.sin(half), axis[2] * math.sin(half), math.cos(half)],
            dtype=np.float64,
        )
    )


def _axis_angle_quat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(ax))
    if norm < 1e-8 or abs(angle_rad) < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    u = ax / norm
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    return _quat_normalize(np.array([u[0] * s, u[1] * s, u[2] * s, math.cos(half)], dtype=np.float64))


def _quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    u = _quat_normalize(q)
    if u[3] < 0.0:
        u = -u
    sin_half = float(np.linalg.norm(u[:3]))
    if sin_half < 1e-8:
        return np.zeros(3, dtype=np.float64)
    half_angle = math.atan2(sin_half, max(-1.0, min(1.0, float(u[3]))))
    return (u[:3] / sin_half) * (2.0 * half_angle)


def _rotvec_to_quat(rv: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(rv))
    if ang < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return _axis_angle_quat(rv / ang, ang)


def _compute_hand_basis(
    world_mats: list[np.ndarray],
    rig_map: dict[str, int],
    side: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute anatomical rest-pose hand frame ``(fwd, palm_in, curl_axis, ulnar)`` in world space.

    - ``fwd``: from wrist toward middle knuckle (along fingers)
    - ``ulnar``: across knuckles from index toward pinky (orthogonalized to ``fwd``)
    - ``palm_in``: inward normal pointing into the palm (verified by anatomical chirality
      and thumb/rest geometry — curl around ``curl_axis`` ALWAYS flexes fingers inward!)
    - ``curl_axis``: ``normalize(cross(fwd, palm_in))`` so right-hand rotation by ``+theta``
      rotates ``fwd`` strictly toward ``palm_in``.
    """
    hand_idx = rig_map.get(f"{side}_hand")
    if hand_idx is None:
        return None
    h_pos = world_mats[hand_idx][:3, 3]

    # Forward direction along fingers
    m1_idx = rig_map.get(f"{side}_middle_1")
    prox_indices = [
        rig_map[k]
        for k in (f"{side}_index_1", f"{side}_middle_1", f"{side}_ring_1", f"{side}_little_1")
        if k in rig_map
    ]
    fwd_raw: np.ndarray | None = None
    if m1_idx is not None:
        v = world_mats[m1_idx][:3, 3] - h_pos
        if float(np.linalg.norm(v)) > 1e-4:
            fwd_raw = v
    if fwd_raw is None and prox_indices:
        center = np.mean([world_mats[i][:3, 3] for i in prox_indices], axis=0)
        v = center - h_pos
        if float(np.linalg.norm(v)) > 1e-4:
            fwd_raw = v
    if fwd_raw is None:
        fore_idx = rig_map.get(f"{side}_lower_arm")
        if fore_idx is not None:
            v = h_pos - world_mats[fore_idx][:3, 3]
            if float(np.linalg.norm(v)) > 1e-4:
                fwd_raw = v
    if fwd_raw is None:
        return None
    fwd = fwd_raw / float(np.linalg.norm(fwd_raw))

    # Across-knuckle direction (radial/index -> ulnar/pinky)
    i1_idx = rig_map.get(f"{side}_index_1")
    p1_idx = rig_map.get(f"{side}_little_1")
    r1_idx = rig_map.get(f"{side}_ring_1")
    across_raw: np.ndarray | None = None
    has_knuckle_span = False
    for a_idx, b_idx in ((i1_idx, p1_idx), (i1_idx, r1_idx), (m1_idx, p1_idx)):
        if a_idx is not None and b_idx is not None:
            v = world_mats[b_idx][:3, 3] - world_mats[a_idx][:3, 3]
            v_perp = v - float(np.dot(v, fwd)) * fwd
            if float(np.linalg.norm(v_perp)) > 1e-4:
                across_raw = v_perp
                has_knuckle_span = True
                break
    if across_raw is None:
        t1_idx = rig_map.get(f"{side}_thumb_1")
        if t1_idx is not None and m1_idx is not None:
            v = world_mats[m1_idx][:3, 3] - world_mats[t1_idx][:3, 3]
            v_perp = v - float(np.dot(v, fwd)) * fwd
            if float(np.linalg.norm(v_perp)) > 1e-4:
                across_raw = v_perp
    if across_raw is None:
        ref = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        v_perp = ref - float(np.dot(ref, fwd)) * fwd
        if float(np.linalg.norm(v_perp)) < 1e-4:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            v_perp = ref - float(np.dot(ref, fwd)) * fwd
        across_raw = v_perp

    ulnar = across_raw / float(np.linalg.norm(across_raw))

    # Anatomical SO(3)-invariant chirality of human hands:
    #   Left hand:  cross(ulnar, fwd) points into the palm
    #   Right hand: cross(fwd, ulnar) points into the palm
    palm_raw = np.cross(ulnar, fwd) if side == "left" else np.cross(fwd, ulnar)
    p_norm = float(np.linalg.norm(palm_raw))
    if p_norm < 1e-6:
        return None
    palm_in = palm_raw / p_norm

    # Fallback sign sanity when knuckle span was unavailable: orient toward thumb/world -Y
    if not has_knuckle_span:
        t2_idx = rig_map.get(f"{side}_thumb_2") or rig_map.get(f"{side}_thumb_1")
        if t2_idx is not None and m1_idx is not None:
            thumb_off = world_mats[t2_idx][:3, 3] - world_mats[m1_idx][:3, 3]
            if float(np.dot(palm_in, thumb_off)) < -1e-4:
                palm_in = -palm_in
        elif float(np.dot(palm_in, np.array([0.0, -1.0, 0.0]))) < 0.0:
            palm_in = -palm_in

    # Orthogonalize palm_in and derive exact right-hand curl axis (fwd -> palm_in under +angle)
    palm_in = palm_in - float(np.dot(palm_in, fwd)) * fwd
    p_norm = float(np.linalg.norm(palm_in))
    if p_norm < 1e-6:
        return None
    palm_in = palm_in / p_norm
    curl_axis = np.cross(fwd, palm_in)
    c_norm = float(np.linalg.norm(curl_axis))
    if c_norm < 1e-6:
        return None
    curl_axis = curl_axis / c_norm
    return fwd, palm_in, curl_axis, ulnar


def _collect_descendants(parent_of: dict[int, int], root_idx: int) -> list[int]:
    children_of: dict[int, list[int]] = {}
    for ch, pa in parent_of.items():
        children_of.setdefault(pa, []).append(ch)
    out: list[int] = []
    stack = list(children_of.get(root_idx, ()))
    seen: set[int] = {root_idx}
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        out.append(cur)
        stack.extend(children_of.get(cur, ()))
    return out


def _compute_aligned_dst_world_qs(
    src_world_mats: list[np.ndarray],
    src_map: dict[str, int],
    dst_world_mats: list[np.ndarray],
    dst_world_qs: list[np.ndarray],
    dst_map: dict[str, int],
    dst_parent_of: dict[int, int] | None = None,
    *,
    mapped_pairs: list[tuple[str, int, int]] | None = None,
    src_parent_of: dict[int, int] | None = None,
) -> list[np.ndarray]:
    """Calibrate target limb, 52-bone hand/finger, and generalized non-humanoid rest orientations."""
    aligned = [q.copy() for q in dst_world_qs]
    q_align_by_canon: dict[str, np.ndarray] = {}
    aligned_dst_nodes: set[int] = set()
    for parent_canon, child_canon, max_deg in _LIMB_ALIGNMENT_CHAINS:
        if (
            parent_canon not in src_map
            or child_canon not in src_map
            or parent_canon not in dst_map
            or child_canon not in dst_map
        ):
            continue
        sp, sc = src_map[parent_canon], src_map[child_canon]
        dp, dc = dst_map[parent_canon], dst_map[child_canon]
        src_dir = src_world_mats[sc][:3, 3] - src_world_mats[sp][:3, 3]
        dst_dir = dst_world_mats[dc][:3, 3] - dst_world_mats[dp][:3, 3]
        q_align = _quat_from_to(dst_dir, src_dir, max_deg=max_deg)
        q_align_by_canon[parent_canon] = q_align
        aligned[dp] = _quat_normalize(_quat_mul(q_align, dst_world_qs[dp]))
        aligned_dst_nodes.add(dp)

    # Generalized parent->child alignment for non-humanoid chains (tails, wings, quadruped legs, directPairs)
    if mapped_pairs and src_parent_of is not None and dst_parent_of is not None:
        src_to_dst = {s_i: d_i for _, s_i, d_i in mapped_pairs}
        dst_to_src = {d_i: s_i for _, s_i, d_i in mapped_pairs}
        humanoid_skip = {
            dst_map[k]
            for k in (
                "hips", "spine", "chest", "upper_chest", "neck", "head",
                "left_hand", "right_hand",
            )
            if k in dst_map
        }
        for _, sc, dc in mapped_pairs:
            # Find nearest mapped ancestor on both rigs
            cur_s = src_parent_of.get(sc)
            while cur_s is not None and cur_s not in src_to_dst:
                cur_s = src_parent_of.get(cur_s)
            cur_d = dst_parent_of.get(dc)
            while cur_d is not None and cur_d not in dst_to_src:
                cur_d = dst_parent_of.get(cur_d)
            if cur_s is None or cur_d is None:
                continue
            if src_to_dst.get(cur_s) != cur_d:
                continue
            if cur_d in aligned_dst_nodes or cur_d in humanoid_skip:
                continue
            src_dir = src_world_mats[sc][:3, 3] - src_world_mats[cur_s][:3, 3]
            dst_dir = dst_world_mats[dc][:3, 3] - dst_world_mats[cur_d][:3, 3]
            if float(np.linalg.norm(src_dir)) < 1e-4 or float(np.linalg.norm(dst_dir)) < 1e-4:
                continue
            q_align = _quat_from_to(dst_dir, src_dir, max_deg=45.0)
            aligned[cur_d] = _quat_normalize(_quat_mul(q_align, dst_world_qs[cur_d]))
            aligned_dst_nodes.add(cur_d)

    # Propagate foot alignment to toe descendants so toes align cleanly with the aligned foot
    for side in ("left", "right"):
        foot_canon = f"{side}_foot"
        if foot_canon in q_align_by_canon and foot_canon in dst_map and dst_parent_of is not None:
            q_fa = q_align_by_canon[foot_canon]
            for desc in _collect_descendants(dst_parent_of, dst_map[foot_canon]):
                aligned[desc] = _quat_normalize(_quat_mul(q_fa, dst_world_qs[desc]))

    # Align each hand using full 3D anatomical hand basis (fwd + palm_in + curl_axis) when
    # finger knuckles exist on both rigs, and rigidly propagate that alignment to EVERY
    # descendant of the hand (including unmapped metacarpals like palm.01..04 and all 30 fingers)!
    for side in ("left", "right"):
        hand_canon = f"{side}_hand"
        fore_canon = f"{side}_lower_arm"
        if hand_canon not in dst_map:
            continue
        dh = dst_map[hand_canon]
        q_hand_align: np.ndarray | None = None
        src_has_fingers = any(f"{side}_{f}_1" in src_map for f in ("index", "middle", "ring", "little"))
        dst_has_fingers = any(f"{side}_{f}_1" in dst_map for f in ("index", "middle", "ring", "little"))
        if src_has_fingers and dst_has_fingers:
            src_basis = _compute_hand_basis(src_world_mats, src_map, side)
            dst_basis = _compute_hand_basis(dst_world_mats, dst_map, side)
            if src_basis is not None and dst_basis is not None:
                r_src = np.column_stack([src_basis[0], src_basis[1], src_basis[2]])
                r_dst = np.column_stack([dst_basis[0], dst_basis[1], dst_basis[2]])
                q_cand = _mat3_to_quat(r_src @ r_dst.T)
                # Sanity-check angle (< 120 deg) so degenerate finger geometry can't flip wrists
                if abs(float(q_cand[3])) >= math.cos(math.radians(60.0)):
                    q_hand_align = q_cand
        if q_hand_align is None and fore_canon in q_align_by_canon:
            q_hand_align = q_align_by_canon[fore_canon]
        if q_hand_align is not None:
            aligned[dh] = _quat_normalize(_quat_mul(q_hand_align, dst_world_qs[dh]))
            if dst_parent_of is not None:
                for desc in _collect_descendants(dst_parent_of, dh):
                    aligned[desc] = _quat_normalize(_quat_mul(q_hand_align, dst_world_qs[desc]))
    return aligned


# ---------------------------------------------------------------------------
# Rest-Pose-Aware 30-Finger Hand Pose Engine & Torso-Capsule Anti-Clipping
# ---------------------------------------------------------------------------

HAND_POSE_PRESETS: tuple[str, ...] = (
    "source",
    "relaxed",
    "fist",
    "weapon_grip",
    "open_wave",
    "cast_claw",
    "point",
    "bow_draw",
    "gun_trigger",
)


def validate_hand_pose(pose: str | None, field_name: str = "handPose") -> str | None:
    """Validate an explicit hand pose preset. None/empty/'source' means leave fingers untouched."""
    if pose is None:
        return None
    if not isinstance(pose, str):
        raise Problem(
            422,
            tr("无效的手势参数 {field}，可选值：{allowed}", field=field_name, allowed=", ".join(HAND_POSE_PRESETS)),
            code="INVALID_HAND_POSE",
            extra={"field": field_name, "value": pose, "allowed": list(HAND_POSE_PRESETS)},
        )
    cleaned = pose.strip()
    if not cleaned or cleaned == "source":
        return None
    if cleaned not in HAND_POSE_PRESETS:
        raise Problem(
            422,
            tr(
                "不支持的手势预设 {pose}（字段 {field}），可选值：{allowed}",
                pose=cleaned,
                field=field_name,
                allowed=", ".join(HAND_POSE_PRESETS),
            ),
            code="INVALID_HAND_POSE",
            extra={"field": field_name, "value": cleaned, "allowed": list(HAND_POSE_PRESETS)},
        )
    return cleaned

# Per-preset anatomical finger curl targets (degrees from flat open hand):
#   fingers: dict[finger -> (curl_1_deg, curl_2_deg, curl_3_deg, splay_deg)]
#   thumb:   (w_ulnar, w_palm, w_fwd, max_t1_deg, flex2_deg, flex3_deg)
_HAND_POSE_SPECS: dict[str, dict[str, Any]] = {
    "relaxed": {
        "fingers": {
            "index":  (16.0, 24.0, 14.0, -3.5),
            "middle": (20.0, 28.0, 18.0, -0.5),
            "ring":   (24.0, 34.0, 20.0,  2.0),
            "little": (28.0, 38.0, 22.0,  4.0),
        },
        "thumb": (0.22, 0.32, 0.92, 18.0, 14.0, 12.0),
    },
    "fist": {
        "fingers": {
            "index":  (94.0, 106.0, 78.0,  1.5),
            "middle": (96.0, 108.0, 80.0,  0.0),
            "ring":   (98.0, 111.0, 83.0, -1.5),
            "little": (100.0, 114.0, 86.0, -3.5),
        },
        "thumb": (0.28, 0.52, 0.81, 72.0, 48.0, 44.0),
    },
    "weapon_grip": {
        "fingers": {
            "index":  (76.0, 90.0, 66.0,  1.0),
            "middle": (79.0, 93.0, 69.0,  0.0),
            "ring":   (82.0, 96.0, 72.0, -1.0),
            "little": (84.0, 98.0, 74.0, -2.5),
        },
        "thumb": (0.26, 0.48, 0.84, 62.0, 38.0, 36.0),
    },
    "open_wave": {
        "fingers": {
            "index":  (-3.0, -2.0, 0.0, -8.0),
            "middle": (-3.0, -2.0, 0.0, -2.0),
            "ring":   (-2.0, -1.0, 0.0,  4.0),
            "little": (-1.0,  0.0, 0.0, 10.0),
        },
        "thumb": (-0.35, 0.12, 0.93, 16.0, 4.0, 2.0),
    },
    "cast_claw": {
        "fingers": {
            "index":  (14.0, 58.0, 46.0, -12.0),
            "middle": (16.0, 62.0, 50.0,  -4.0),
            "ring":   (20.0, 66.0, 52.0,   5.0),
            "little": (24.0, 68.0, 54.0,  13.0),
        },
        "thumb": (0.28, 0.52, 0.81, 32.0, 34.0, 38.0),
    },
    "point": {
        "fingers": {
            "index":  (-3.0, -2.0, 0.0,  0.0),
            "middle": (94.0, 108.0, 80.0, 0.0),
            "ring":   (96.0, 111.0, 82.0, -1.0),
            "little": (98.0, 114.0, 84.0, -3.0),
        },
        "thumb": (0.68, 0.48, 0.55, 62.0, 40.0, 44.0),
    },
    "bow_draw": {
        "fingers": {
            "index":  (24.0, 70.0, 56.0, -2.0),
            "middle": (26.0, 74.0, 58.0,  0.0),
            "ring":   (28.0, 76.0, 60.0,  2.0),
            "little": (84.0, 98.0, 72.0, -2.0),
        },
        "thumb": (0.36, 0.44, 0.82, 30.0, 20.0, 22.0),
    },
    "gun_trigger": {
        "fingers": {
            "index":  (22.0, 40.0, 24.0, -2.0),
            "middle": (82.0, 96.0, 70.0,  0.0),
            "ring":   (84.0, 98.0, 72.0, -1.0),
            "little": (86.0, 100.0, 74.0, -2.5),
        },
        "thumb": (0.34, 0.40, 0.85, 28.0, 16.0, 14.0),
    },
}


def _compute_side_hand_pose_quats(
    nodes: list[dict[str, Any]],
    parent_of: dict[int, int],
    local_qs: list[np.ndarray],
    world_qs: list[np.ndarray],
    world_mats: list[np.ndarray],
    rig_map: dict[str, int],
    side: str,
    pose_name: str,
) -> dict[int, np.ndarray]:
    """Compute exact rest-pose-aware local rotation quaternions for all 15 finger bones on ``side``."""
    spec = _HAND_POSE_SPECS.get(pose_name)
    if spec is None:
        return {}
    basis = _compute_hand_basis(world_mats, rig_map, side)
    if basis is None:
        return {}
    fwd, palm_in, curl_axis, ulnar = basis

    # Pre-index direct children so we can measure distal leaf tip direction when available
    children_of: dict[int, list[int]] = {}
    for ch, pa in parent_of.items():
        children_of.setdefault(pa, []).append(ch)

    def _local_from_world_delta(node_idx: int, q_world_delta: np.ndarray) -> np.ndarray:
        p_idx = parent_of.get(node_idx)
        q_p = world_qs[p_idx] if p_idx is not None else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        q_local_pre = _quat_normalize(_quat_mul(_quat_mul(_quat_conj(q_p), q_world_delta), q_p))
        return _quat_normalize(_quat_mul(q_local_pre, local_qs[node_idx]))

    def _curl_angle_deg(vec: np.ndarray) -> float:
        norm = float(np.linalg.norm(vec))
        if norm < 1e-5:
            return 0.0
        u = vec / norm
        return math.degrees(math.atan2(float(np.dot(u, palm_in)), float(np.dot(u, fwd))))

    def _splay_angle_deg(vec: np.ndarray) -> float:
        """Signed lateral splay toward +ulnar (pinky side) relative to the (fwd, palm_in) plane."""
        norm = float(np.linalg.norm(vec))
        if norm < 1e-5:
            return 0.0
        u = vec / norm
        in_plane = math.hypot(float(np.dot(u, fwd)), float(np.dot(u, palm_in)))
        return math.degrees(math.atan2(float(np.dot(u, ulnar)), max(1e-6, in_plane)))

    # Right-hand rotation axis taking fwd -> +ulnar (pinky side) under positive angle:
    # equals +palm_in on right hand and -palm_in on left hand!
    splay_axis_raw = np.cross(fwd, ulnar)
    sa_norm = float(np.linalg.norm(splay_axis_raw))
    ulnar_splay_axis = (splay_axis_raw / sa_norm) if sa_norm > 1e-6 else palm_in

    out: dict[int, np.ndarray] = {}

    # 1) Four fingers (index, middle, ring, little) — cancel rest ulnar splay AND rest curl!
    for finger, (t1_deg, t2_deg, t3_deg, splay_deg) in spec["fingers"].items():
        n1 = rig_map.get(f"{side}_{finger}_1")
        n2 = rig_map.get(f"{side}_{finger}_2")
        n3 = rig_map.get(f"{side}_{finger}_3")
        if n1 is None and n2 is None and n3 is None:
            continue

        # Measure existing rest-pose curl AND ulnar splay of this rig's phalanges
        r1_deg = 0.0
        r2_deg = 0.0
        r3_deg = 0.0
        rsplay1_deg = 0.0
        rsplay2_rel_deg = 0.0
        rsplay3_rel_deg = 0.0
        if n1 is not None and n2 is not None:
            v1 = world_mats[n2][:3, 3] - world_mats[n1][:3, 3]
            ang1 = _curl_angle_deg(v1)
            r1_deg = max(-15.0, min(55.0, ang1))
            rsplay1_deg = max(-35.0, min(35.0, _splay_angle_deg(v1)))
            if n3 is not None:
                v2 = world_mats[n3][:3, 3] - world_mats[n2][:3, 3]
                ang2 = _curl_angle_deg(v2)
                r2_deg = max(-15.0, min(55.0, ang2 - ang1))
                sp2 = max(-35.0, min(35.0, _splay_angle_deg(v2)))
                rsplay2_rel_deg = max(-25.0, min(25.0, sp2 - rsplay1_deg))

                # Measure distal phalanx direction via leaf child if present, else infer exact bone
                # axis on n3 by matching whichever local axis (+/-X/Y/Z) of n2 aligns with v2!
                v3: np.ndarray | None = None
                leaf_children = children_of.get(n3, [])
                if leaf_children:
                    cand = world_mats[leaf_children[0]][:3, 3] - world_mats[n3][:3, 3]
                    if float(np.linalg.norm(cand)) > 1e-4:
                        v3 = cand
                if v3 is None and float(np.linalg.norm(v2)) > 1e-5:
                    v2_u = v2 / float(np.linalg.norm(v2))
                    r2_mat = world_mats[n2][:3, :3]
                    best_axis_idx, best_sign, best_dot = 1, 1.0, -1.0
                    for ax_i in range(3):
                        col = r2_mat[:, ax_i]
                        cn = float(np.linalg.norm(col))
                        if cn < 1e-6:
                            continue
                        d = float(np.dot(col / cn, v2_u))
                        if abs(d) > best_dot:
                            best_dot = abs(d)
                            best_axis_idx = ax_i
                            best_sign = 1.0 if d >= 0.0 else -1.0
                    r3_mat = world_mats[n3][:3, :3]
                    col3 = r3_mat[:, best_axis_idx]
                    c3n = float(np.linalg.norm(col3))
                    if c3n > 1e-6:
                        v3 = best_sign * (col3 / c3n)
                if v3 is not None:
                    ang3 = _curl_angle_deg(v3)
                    r3_deg = max(-15.0, min(50.0, ang3 - ang2))
                    sp3 = max(-35.0, min(35.0, _splay_angle_deg(v3)))
                    rsplay3_rel_deg = max(-20.0, min(20.0, sp3 - sp2))
                else:
                    r3_deg = max(-10.0, min(40.0, 0.55 * r2_deg))

        q_splay1 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        if n1 is not None:
            # First cancel rest-pose ulnar splay into desired splay, then curl cleanly in-plane!
            d_splay1 = math.radians(splay_deg - rsplay1_deg)
            q_splay1 = _axis_angle_quat(ulnar_splay_axis, d_splay1)
            d1_rad = math.radians(t1_deg - r1_deg)
            q_curl1 = _axis_angle_quat(curl_axis, d1_rad)
            q_w1 = _quat_normalize(_quat_mul(q_curl1, q_splay1))
            out[n1] = _local_from_world_delta(n1, q_w1)
        # Conjugate child curls by conj(q_splay1) so PIP & DIP curl around the TRUE post-splay
        # world curl_axis (preventing any 25 deg tilted curl plane on splayed pinky/ring bones!).
        q_splay1_inv = _quat_conj(q_splay1)
        r_splay1_inv = _quat_to_mat3(q_splay1_inv)
        curl_axis_child = r_splay1_inv @ curl_axis
        if n2 is not None:
            q_splay2 = _axis_angle_quat(ulnar_splay_axis, math.radians(-rsplay2_rel_deg))
            d2_rad = math.radians(t2_deg - r2_deg)
            q_curl2 = _axis_angle_quat(curl_axis_child, d2_rad)
            out[n2] = _local_from_world_delta(n2, _quat_normalize(_quat_mul(q_curl2, q_splay2)))
        if n3 is not None:
            q_splay3 = _axis_angle_quat(ulnar_splay_axis, math.radians(-rsplay3_rel_deg))
            d3_rad = math.radians(t3_deg - r3_deg)
            q_curl3 = _axis_angle_quat(curl_axis_child, d3_rad)
            out[n3] = _local_from_world_delta(n3, _quat_normalize(_quat_mul(q_curl3, q_splay3)))

    # 2) Thumb (CMC opposition + adduction across front of curled index/middle + inward MCP/IP clamp)
    tn1 = rig_map.get(f"{side}_thumb_1")
    tn2 = rig_map.get(f"{side}_thumb_2")
    tn3 = rig_map.get(f"{side}_thumb_3")
    if tn1 is not None or tn2 is not None or tn3 is not None:
        w_ulnar, w_palm, w_fwd, max_t1_deg, flex2_deg, flex3_deg = spec["thumb"]
        desired_t1 = w_ulnar * ulnar + w_palm * palm_in + w_fwd * fwd
        dt1_norm = float(np.linalg.norm(desired_t1))
        if dt1_norm > 1e-6:
            desired_t1 = desired_t1 / dt1_norm
        else:
            desired_t1 = fwd

        t1_dir = fwd
        if tn1 is not None and tn2 is not None:
            v = world_mats[tn2][:3, 3] - world_mats[tn1][:3, 3]
            if float(np.linalg.norm(v)) > 1e-5:
                t1_dir = v / float(np.linalg.norm(v))
        t2_dir = t1_dir
        if tn2 is not None and tn3 is not None:
            v = world_mats[tn3][:3, 3] - world_mats[tn2][:3, 3]
            if float(np.linalg.norm(v)) > 1e-5:
                t2_dir = v / float(np.linalg.norm(v))

        q_t1_world = _quat_from_to(t1_dir, desired_t1, max_deg=max_t1_deg)
        if tn1 is not None:
            out[tn1] = _local_from_world_delta(tn1, q_t1_world)

        # Thumb MCP/IP sweeps ACROSS the outside of curled f_index.02 -> f_middle.02 so the
        # thumb tip locks snugly over the curled index/middle knuckles!
        r_t1_inv = _quat_to_mat3(_quat_conj(q_t1_world))
        clamp_dir_world = 0.85 * ulnar + 0.45 * fwd + 0.26 * palm_in
        palm_pocket_in_rest = r_t1_inv @ clamp_dir_world
        pn = float(np.linalg.norm(palm_pocket_in_rest))
        if pn > 1e-6:
            palm_pocket_in_rest = palm_pocket_in_rest / pn
        thumb_flex_axis = np.cross(t2_dir, palm_pocket_in_rest)
        tf_norm = float(np.linalg.norm(thumb_flex_axis))
        if tf_norm < 1e-5:
            thumb_flex_axis = curl_axis
        else:
            thumb_flex_axis = thumb_flex_axis / tf_norm

        # Subtract existing rest bend between t1_dir and t2_dir along thumb_flex_axis
        rest_t2_deg = 0.0
        if tn1 is not None and tn2 is not None and tn3 is not None:
            sin_a = float(np.dot(np.cross(t1_dir, t2_dir), thumb_flex_axis))
            cos_a = float(np.dot(t1_dir, t2_dir))
            rest_t2_deg = max(-10.0, min(40.0, math.degrees(math.atan2(sin_a, cos_a))))

        if tn2 is not None:
            q_t2_world = _axis_angle_quat(thumb_flex_axis, math.radians(flex2_deg - rest_t2_deg))
            out[tn2] = _local_from_world_delta(tn2, q_t2_world)
        if tn3 is not None:
            q_t3_world = _axis_angle_quat(thumb_flex_axis, math.radians(flex3_deg - 0.5 * rest_t2_deg))
            out[tn3] = _local_from_world_delta(tn3, q_t3_world)

    return out


def apply_hand_poses(
    nodes: list[dict[str, Any]],
    parent_of: dict[int, int],
    local_qs: list[np.ndarray],
    world_qs: list[np.ndarray],
    world_mats: list[np.ndarray],
    rig_map: dict[str, int],
    rot_tracks_by_node: dict[int, tuple[np.ndarray, np.ndarray, str]],
    default_times: np.ndarray,
    *,
    left_pose: str | None = None,
    right_pose: str | None = None,
) -> int:
    """Apply rest-pose-aware hand poses to finger tracks in-place. Returns count of finger bones posed."""
    eff_l = validate_hand_pose(left_pose, "left_hand_pose")
    eff_r = validate_hand_pose(right_pose, "right_hand_pose")

    posed = 0
    for side, pose_name in (("left", eff_l), ("right", eff_r)):
        if not pose_name:
            continue
        quats_by_node = _compute_side_hand_pose_quats(
            nodes, parent_of, local_qs, world_qs, world_mats, rig_map, side, pose_name
        )
        for node_idx, target_q in quats_by_node.items():
            if node_idx in rot_tracks_by_node:
                ts, _, interp = rot_tracks_by_node[node_idx]
                times = ts
            else:
                times = default_times
                interp = "LINEAR"
            tiled = np.tile(target_q, (len(times), 1))
            rot_tracks_by_node[node_idx] = (times, tiled, interp)
            posed += 1
    return posed


def apply_hand_pose_to_glb(
    glb_path: Path | bytes,
    left_pose: str | None = None,
    right_pose: str | None = None,
    *,
    clip_index: int = 0,
    store: Any | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
) -> bytes:
    """Standalone helper: apply explicit rest-pose-aware hand poses onto an animated (or static) GLB."""
    eff_l = validate_hand_pose(left_pose, "left_pose")
    eff_r = validate_hand_pose(right_pose, "right_pose")
    if not eff_l and not eff_r:
        raise Problem(
            422,
            tr(
                "无效的手势参数 {field}，可选值：{allowed}",
                field="left_pose/right_pose",
                allowed=", ".join(HAND_POSE_PRESETS),
            ),
            code="INVALID_HAND_POSE",
        )

    doc = _load_glb(glb_path)
    nodes = doc.gltf.get("nodes", [])
    if not nodes:
        return _dump_glb(doc)

    parent_of, _, local_qs, world_qs, world_mats = _build_hierarchy(nodes)
    skin_joints = _collect_skin_joints(doc.gltf)
    candidates = skin_joints or list(range(len(nodes)))
    req_hands: list[str] = []
    if eff_l:
        req_hands.append("left_hand")
    if eff_r:
        req_hands.append("right_hand")
    resolved = resolve_rig_map(
        doc.gltf,
        candidate_nodes=candidates,
        preferred_nodes=set(skin_joints),
        store=store,
        asset_id=asset_id,
        rig_profile=rig_profile,
        bone_map=bone_map,
        skeleton_standard=skeleton_standard,
        required_slots=req_hands,
    )
    rig_map = resolved.slot_map

    animations = doc.gltf.get("animations") or []
    anim = _select_animation(doc.gltf, clip_index) if animations else None

    if anim is None:
        # Static rigged GLB: pose rest nodes directly
        for side, p_name in (("left", eff_l), ("right", eff_r)):
            if not p_name:
                continue
            quats_by_node = _compute_side_hand_pose_quats(
                nodes, parent_of, local_qs, world_qs, world_mats, rig_map, side, p_name
            )
            for node_idx, q in quats_by_node.items():
                _ensure_node_trs(nodes[node_idx])
                nodes[node_idx]["rotation"] = [float(v) for v in q]
        return _dump_glb(doc)

    # Animated GLB: update or append rotation channels on all posed finger bones
    channels = anim.setdefault("channels", [])
    samplers = anim.setdefault("samplers", [])
    keys = _animation_times(doc, anim) if channels else np.array([0.0, 1.0], dtype=np.float64)
    default_times = np.array([float(keys[0]), float(keys[-1])], dtype=np.float64) if len(keys) >= 2 else np.array([0.0], dtype=np.float64)
    time_acc: int | None = None

    ch_by_node: dict[int, dict[str, Any]] = {
        int(ch["target"]["node"]): ch
        for ch in channels
        if isinstance(ch.get("target"), dict)
        and "node" in ch["target"]
        and ch["target"].get("path") == "rotation"
    }

    for side, p_name in (("left", eff_l), ("right", eff_r)):
        if not p_name:
            continue
        quats_by_node = _compute_side_hand_pose_quats(
            nodes, parent_of, local_qs, world_qs, world_mats, rig_map, side, p_name
        )
        for node_idx, q in quats_by_node.items():
            _ensure_node_trs(nodes[node_idx])
            if time_acc is None:
                time_acc = _append_float32_accessor(doc, default_times, "SCALAR")
            out_acc = _append_float32_accessor(doc, np.tile(q, (len(default_times), 1)), "VEC4")
            new_smp_idx = len(samplers)
            samplers.append({"input": time_acc, "output": out_acc, "interpolation": "LINEAR"})
            if node_idx in ch_by_node:
                ch_by_node[node_idx]["sampler"] = new_smp_idx
            else:
                ch = {"sampler": new_smp_idx, "target": {"node": node_idx, "path": "rotation"}}
                channels.append(ch)
                ch_by_node[node_idx] = ch

    return _dump_glb(doc)


def _enforce_anti_clipping(
    dst_nodes: list[dict[str, Any]],
    dst_parent_of: dict[int, int],
    dst_local_ts: list[np.ndarray],
    dst_local_qs: list[np.ndarray],
    dst_world_mats: list[np.ndarray],
    dst_map: dict[str, int],
    rot_tracks_by_dst_node: dict[int, tuple[np.ndarray, np.ndarray, str]],
    hips_trans_track: tuple[np.ndarray, np.ndarray, str] | None = None,
    weapon_probes_by_bone: dict[int, list[tuple[np.ndarray, float]]] | None = None,
) -> int:
    """Full-body torso + pelvis + upper-thigh anti-clipping solver.

    Deflects upper arms smoothly outward/forward whenever forearms, wrists, or fingertips
    penetrate the target rig's anatomical torso ellipsoid, pelvis ellipsoid, or left/right
    tapered upper-thigh capsules.

    Returns the number of (side, frame) penetrations corrected.
    """
    hips_idx = dst_map.get("hips")
    top_torso_idx = dst_map.get("upper_chest") or dst_map.get("chest") or dst_map.get("spine")
    l_sh = dst_map.get("left_upper_arm")
    r_sh = dst_map.get("right_upper_arm")
    if hips_idx is None or top_torso_idx is None or l_sh is None or r_sh is None:
        return 0

    to_person = _to_person(dst_world_mats, dst_map)
    dst_world_mats = [to_person @ m for m in dst_world_mats]
    # Derive torso ellipsoid radii directly from target rest-pose proportions
    rest_sh_width = float(np.linalg.norm(dst_world_mats[l_sh][:3, 3] - dst_world_mats[r_sh][:3, 3]))
    rest_torso_h = float(np.linalg.norm(dst_world_mats[top_torso_idx][:3, 3] - dst_world_mats[hips_idx][:3, 3]))
    if rest_sh_width < 0.08 or rest_torso_h < 0.08:
        return 0
    sw = 0.5 * rest_sh_width
    rx = 0.78 * sw
    rz = 0.68 * sw
    ry = 0.52 * rest_torso_h + 0.04

    # Derive pelvis & upper-thigh capsule radii from target hip width
    l_ul = dst_map.get("left_upper_leg")
    l_ll = dst_map.get("left_lower_leg")
    r_ul = dst_map.get("right_upper_leg")
    r_ll = dst_map.get("right_lower_leg")
    has_thighs = l_ul is not None and l_ll is not None and r_ul is not None and r_ll is not None
    hip_width = (
        float(np.linalg.norm(dst_world_mats[l_ul][:3, 3] - dst_world_mats[r_ul][:3, 3]))
        if (l_ul is not None and r_ul is not None)
        else rest_sh_width * 0.52
    )
    hip_half_w = max(0.05, 0.5 * hip_width)
    pelvis_rx = max(rx * 0.92, 1.48 * hip_half_w)
    pelvis_rz = max(rz * 0.90, 1.15 * hip_half_w)
    pelvis_ry = 0.13
    thigh_r0 = 0.58 * hip_width  # trochanter/upper-thigh flesh radius
    thigh_r1 = 0.42 * hip_width  # mid-thigh tapered radius

    arm_sides: list[tuple[str, float, int, int, int, int | None, int | None]] = []
    for side, sign in (("left", 1.0), ("right", -1.0)):
        ua = dst_map.get(f"{side}_upper_arm")
        la = dst_map.get(f"{side}_lower_arm")
        ha = dst_map.get(f"{side}_hand")
        m2 = dst_map.get(f"{side}_middle_2")
        m3 = dst_map.get(f"{side}_middle_3")
        if ua is not None and la is not None and ha is not None and ua in rot_tracks_by_dst_node:
            arm_sides.append((side, sign, ua, la, ha, m2, m3))
    if not arm_sides:
        return 0

    local_scales = [np.asarray(_node_local_trs(n)[2], dtype=np.float64) for n in dst_nodes]
    relevant_leaves = {hips_idx, top_torso_idx, l_sh, r_sh}
    if has_thighs:
        relevant_leaves.update((l_ul, l_ll, r_ul, r_ll))
    for _, _, ua, la, ha, m2, m3 in arm_sides:
        relevant_leaves.update((ua, la, ha))
        if m2 is not None:
            relevant_leaves.add(m2)
        if m3 is not None:
            relevant_leaves.add(m3)

    # Build topological ancestor set for FK evaluation
    needed: set[int] = set()
    for leaf in relevant_leaves:
        cur: int | None = leaf
        while cur is not None and cur not in needed:
            needed.add(cur)
            cur = dst_parent_of.get(cur)

    topo: list[int] = []
    visited: set[int] = set()

    def _visit(idx: int) -> None:
        if idx in visited or idx not in needed:
            return
        p = dst_parent_of.get(idx)
        if p is not None:
            _visit(p)
        visited.add(idx)
        topo.append(idx)

    for idx in sorted(needed):
        _visit(idx)

    total_corrected = 0

    for _side, sign, ua_idx, la_idx, ha_idx, m2_idx, m3_idx in arm_sides:
        times, ua_quats, ua_interp = rot_tracks_by_dst_node[ua_idx]
        n_frames = len(times)
        if n_frames == 0:
            continue

        # Pre-sample needed node tracks on this arm's exact timestamp grid
        sampled_qs: dict[int, np.ndarray] = {}
        for idx in topo:
            if idx in rot_tracks_by_dst_node:
                rt, rq, ri = rot_tracks_by_dst_node[idx]
                if len(rt) == n_frames and np.allclose(rt, times, atol=1e-6):
                    sampled_qs[idx] = rq.copy()
                else:
                    sampled_qs[idx] = _sample_rotation_track(rt, rq, ri, times)
            else:
                sampled_qs[idx] = np.tile(dst_local_qs[idx], (n_frames, 1))

        sampled_hips_t: np.ndarray | None = None
        if hips_trans_track is not None:
            ht_t, ht_v, ht_i = hips_trans_track
            sampled_hips_t = _sample_vec3_track(ht_t, ht_v, ht_i, times)

        rvecs = np.zeros((n_frames, 3), dtype=np.float64)
        had_clip = False

        for fi in range(n_frames):
            # Forward kinematics for this frame
            wm: dict[int, np.ndarray] = {}
            for idx in topo:
                tv = sampled_hips_t[fi] if (idx == hips_idx and sampled_hips_t is not None) else dst_local_ts[idx]
                m_loc = _trs_to_mat4(tv, sampled_qs[idx][fi], local_scales[idx])
                p = dst_parent_of.get(idx)
                wm[idx] = (to_person if p is None else wm[p]) @ m_loc

            p_hips = wm[hips_idx][:3, 3]
            p_top = wm[top_torso_idx][:3, 3]
            p_lsh = wm[l_sh][:3, 3]
            p_rsh = wm[r_sh][:3, 3]

            up_vec = p_top - p_hips
            up_n = float(np.linalg.norm(up_vec))
            if up_n < 1e-4:
                continue
            up_vec = up_vec / up_n

            left_raw = p_lsh - p_rsh
            left_raw = left_raw - float(np.dot(left_raw, up_vec)) * up_vec
            ln = float(np.linalg.norm(left_raw))
            if ln < 1e-4:
                continue
            left_vec = left_raw / ln
            fwd_vec = np.cross(left_vec, up_vec)
            fn = float(np.linalg.norm(fwd_vec))
            if fn < 1e-4:
                continue
            fwd_vec = fwd_vec / fn

            torso_ctr = 0.5 * (p_hips + p_top)
            p_sh = wm[ua_idx][:3, 3]
            p_el = wm[la_idx][:3, 3]
            p_ha = wm[ha_idx][:3, 3]

            # Build arm probe points (pt, extra_radius): elbow, forearm, wrist, fingertips, and attached weapon probes!
            fore_dir = p_ha - p_el
            fd_n = float(np.linalg.norm(fore_dir))
            fore_u = (fore_dir / fd_n) if fd_n > 1e-5 else -up_vec
            probes: list[tuple[np.ndarray, float]] = [
                (p_el, 0.0),
                (0.5 * (p_el + p_ha), 0.0),
                (0.25 * p_el + 0.75 * p_ha, 0.0),
                (p_ha, 0.0),
            ]
            if m2_idx is not None:
                probes.append((wm[m2_idx][:3, 3], 0.0))
            if m3_idx is not None:
                p_m3 = wm[m3_idx][:3, 3]
                probes.append((p_m3, 0.0))
                # Extrapolate distal fingertip ~2cm past DIP joint
                tip_dir = p_m3 - p_ha
                td_n = float(np.linalg.norm(tip_dir))
                if td_n > 1e-4:
                    probes.append((p_m3 + 0.022 * (tip_dir / td_n), 0.0))
            else:
                probes.append((p_ha + 0.10 * fore_u, 0.0))

            if weapon_probes_by_bone:
                for bone_i in (ha_idx, la_idx):
                    w_list = weapon_probes_by_bone.get(bone_i)
                    if w_list and bone_i in wm:
                        bm = wm[bone_i]
                        rot_b = bm[:3, :3]
                        pos_b = bm[:3, 3]
                        for lp, rad in w_list:
                            probes.append((pos_b + rot_b @ lp, float(rad) * to_person[0, 0]))

            thigh_segs: list[tuple[np.ndarray, np.ndarray]] = []
            if has_thighs:
                thigh_segs.append((wm[l_ul][:3, 3], wm[l_ll][:3, 3]))
                thigh_segs.append((wm[r_ul][:3, 3], wm[r_ll][:3, 3]))

            # Evaluate torso + pelvis + thigh clearance (iterate up to 3 passes if deep clip)
            q_accum = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            cur_probes = [(pt.copy(), rad) for pt, rad in probes]
            for _pass in range(3):
                worst_ratio = 1.0
                worst_pt: np.ndarray | None = None
                worst_clear: np.ndarray | None = None

                for pt, extra_r in cur_probes:
                    # 1) Torso ellipsoid check (inflated by weapon capsule radius when applicable)
                    erx = rx + extra_r
                    ery = ry + extra_r
                    erz = rz + extra_r
                    d = pt - torso_ctr
                    lx = float(np.dot(d, left_vec))
                    ly = float(np.dot(d, up_vec))
                    lz = float(np.dot(d, fwd_vec))
                    e_torso = math.sqrt((lx / erx) ** 2 + (ly / ery) ** 2 + (lz / erz) ** 2)
                    if e_torso < worst_ratio:
                        worst_ratio = e_torso
                        worst_pt = pt
                        target_e = 1.05
                        out_x = sign * max(abs(lx), 0.35 * erx)
                        out_z = (max(lz, 0.25 * erz) if lz >= -0.02 else min(lz, -0.25 * erz))
                        ly_term = min(0.85, (ly / ery) ** 2)
                        rem_sq = max(0.20, target_e * target_e - ly_term)
                        scale_xz = math.sqrt(rem_sq / max(1e-6, (out_x / erx) ** 2 + (out_z / erz) ** 2))
                        worst_clear = (
                            torso_ctr + (out_x * scale_xz) * left_vec + ly * up_vec + (out_z * scale_xz) * fwd_vec
                        )

                    # 2) Pelvis ellipsoid check (prevents hands/weapons grazing hips/glutes)
                    prx = pelvis_rx + extra_r
                    pry = pelvis_ry + extra_r
                    prz = pelvis_rz + extra_r
                    dp = pt - p_hips
                    px = float(np.dot(dp, left_vec))
                    py = float(np.dot(dp, up_vec))
                    pz = float(np.dot(dp, fwd_vec))
                    e_pelvis = math.sqrt((px / prx) ** 2 + (py / pry) ** 2 + (pz / prz) ** 2)
                    if e_pelvis < worst_ratio:
                        worst_ratio = e_pelvis
                        worst_pt = pt
                        target_e = 1.06
                        out_x = sign * max(abs(px), 0.55 * prx)
                        out_z = pz
                        py_term = min(0.85, (py / pry) ** 2)
                        rem_sq = max(0.20, target_e * target_e - py_term)
                        scale_xz = math.sqrt(
                            rem_sq / max(1e-6, (out_x / prx) ** 2 + (out_z / prz) ** 2)
                        )
                        worst_clear = (
                            p_hips + (out_x * scale_xz) * left_vec + py * up_vec + (out_z * scale_xz) * fwd_vec
                        )

                    # 3) Left & right tapered upper-thigh capsule checks (prevents walk/combo thigh grazing!)
                    for seg_a, seg_b in thigh_segs:
                        ab = seg_b - seg_a
                        ab_len_sq = float(np.dot(ab, ab))
                        if ab_len_sq < 1e-6:
                            continue
                        t_proj = float(np.clip(np.dot(pt - seg_a, ab) / ab_len_sq, 0.0, 0.72))
                        closest = seg_a + t_proj * ab
                        cap_r = thigh_r0 + (thigh_r1 - thigh_r0) * (t_proj / 0.72)
                        diff = pt - closest
                        dist = float(np.linalg.norm(diff))
                        ratio = dist / max(1e-5, cap_r)
                        if ratio < worst_ratio:
                            worst_ratio = ratio
                            worst_pt = pt
                            # Push laterally outward away from thigh centerline (never across midline)
                            push = diff.copy()
                            lat = float(np.dot(push, sign * left_vec))
                            if lat < 0.03:
                                push = push + (0.045 - lat) * (sign * left_vec)
                            p_n = float(np.linalg.norm(push))
                            push_u = (push / p_n) if p_n > 1e-5 else (sign * left_vec)
                            worst_clear = closest + (cap_r * 1.08) * push_u

                if worst_pt is None or worst_clear is None or worst_ratio >= 1.0:
                    break

                q_step = _quat_from_to(worst_pt - p_sh, worst_clear - p_sh, max_deg=42.0)
                if abs(float(q_step[3])) > 0.99999:
                    break
                r_step = _quat_to_mat3(q_step)
                cur_probes = [(p_sh + r_step @ (pt - p_sh), rad) for pt, rad in cur_probes]
                q_accum = _quat_normalize(_quat_mul(q_step, q_accum))

            rv = _quat_to_rotvec(q_accum)
            if float(np.linalg.norm(rv)) > 1e-4:
                rvecs[fi] = rv
                had_clip = True
                total_corrected += 1

        if not had_clip:
            continue

        # Temporal smoothing across frames (zero pop/jitter) while preserving peak clearance
        if n_frames >= 3:
            sm = rvecs.copy()
            for _ in range(2):
                nxt = sm.copy()
                nxt[1:-1] = 0.25 * sm[:-2] + 0.5 * sm[1:-1] + 0.25 * sm[2:]
                sm = nxt
            for fi in range(n_frames):
                raw_n = float(np.linalg.norm(rvecs[fi]))
                sm_n = float(np.linalg.norm(sm[fi]))
                if raw_n > 1e-4 and sm_n < raw_n:
                    rvecs[fi] = 0.5 * rvecs[fi] + 0.5 * (sm[fi] * (raw_n / max(1e-6, sm_n)))
                else:
                    rvecs[fi] = sm[fi]

        # Apply smoothed world-space deflection to upper_arm local rotation track
        ua_parent = dst_parent_of.get(ua_idx)
        updated_ua = ua_quats.copy()
        for fi in range(n_frames):
            if float(np.linalg.norm(rvecs[fi])) < 1e-5:
                continue
            q_defl_world = _rotvec_to_quat(rvecs[fi])
            if ua_parent is not None:
                chain_p: list[int] = []
                cur_p: int | None = ua_parent
                while cur_p is not None:
                    chain_p.append(cur_p)
                    cur_p = dst_parent_of.get(cur_p)
                chain_p.reverse()
                q_pw = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
                for idx in chain_p:
                    q_pw = _quat_normalize(_quat_mul(q_pw, sampled_qs[idx][fi]))
            else:
                q_pw = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            q_local_pre = _quat_normalize(_quat_mul(_quat_mul(_quat_conj(q_pw), q_defl_world), q_pw))
            updated_ua[fi] = _quat_normalize(_quat_mul(q_local_pre, updated_ua[fi]))

        updated_ua = _align_quat_hemisphere(updated_ua)
        rot_tracks_by_dst_node[ua_idx] = (times, updated_ua, ua_interp)

    return total_corrected


def _compute_source_foot_heights(
    src_nodes: list[dict[str, Any]],
    src_parent_of: dict[int, int],
    src_local_ts: list[np.ndarray],
    src_local_qs: list[np.ndarray],
    src_world_mats: list[np.ndarray],
    src_map: dict[str, int],
    src_rot_sampler_by_node: dict[int, int],
    get_src_rot_track: Any,
    src_hips: int,
    src_trans: np.ndarray,
    t_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None:
    """Per-frame left/right/min foot-sole heights above the rest floor, as they are on a body as big as a person."""
    left_nodes = [src_map[k] for k in ("left_foot", "left_toes") if k in src_map]
    right_nodes = [src_map[k] for k in ("right_foot", "right_toes") if k in src_map]
    all_feet = left_nodes + right_nodes
    if not all_feet:
        return None

    to_person = _to_person(src_world_mats, src_map)
    rest_floor = min(float((to_person @ src_world_mats[fn])[1, 3]) for fn in all_feet)
    needed: set[int] = set()
    for fn in all_feet:
        cur: int | None = fn
        while cur is not None and cur not in needed:
            needed.add(cur)
            cur = src_parent_of.get(cur)

    topo: list[int] = []
    visited: set[int] = set()

    def _visit(idx: int) -> None:
        if idx in visited or idx not in needed:
            return
        p = src_parent_of.get(idx)
        if p is not None:
            _visit(p)
        visited.add(idx)
        topo.append(idx)

    for idx in sorted(needed):
        _visit(idx)

    n_frames = len(t_times)
    sampled_qs: dict[int, np.ndarray] = {}
    for idx in topo:
        if idx in src_rot_sampler_by_node:
            rt, rq, ri = get_src_rot_track(idx)
            sampled_qs[idx] = _sample_rotation_track(rt, rq, ri, t_times)
        else:
            sampled_qs[idx] = np.broadcast_to(src_local_qs[idx], (n_frames, 4))

    local_scales = [np.asarray(_node_local_trs(n)[2], dtype=np.float64) for n in src_nodes]
    min_h = np.full(n_frames, np.inf, dtype=np.float64)
    left_h = np.full(n_frames, np.inf, dtype=np.float64) if left_nodes else None
    right_h = np.full(n_frames, np.inf, dtype=np.float64) if right_nodes else None

    for fi in range(n_frames):
        wm: dict[int, np.ndarray] = {}
        for idx in topo:
            tv = src_trans[fi] if idx == src_hips else src_local_ts[idx]
            m_loc = _trs_to_mat4(tv, sampled_qs[idx][fi], local_scales[idx])
            p = src_parent_of.get(idx)
            wm[idx] = (to_person if p is None else wm[p]) @ m_loc
        if left_h is not None:
            left_h[fi] = min(float(wm[fn][1, 3]) for fn in left_nodes) - rest_floor
        if right_h is not None:
            right_h[fi] = min(float(wm[fn][1, 3]) for fn in right_nodes) - rest_floor
        min_h[fi] = min(float(wm[fn][1, 3]) for fn in all_feet) - rest_floor

    return min_h, left_h, right_h


def _solve_2bone_leg_deltas(
    p_hip: np.ndarray,
    p_knee: np.ndarray,
    p_ankle: np.ndarray,
    target_ankle: np.ndarray,
    *,
    max_upper_deg: float = 35.0,
    max_lower_deg: float = 45.0,
    pole_hint: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Analytical 2-bone limb IK returning world-space delta rotations ``(dq_upper, dq_lower)``."""
    v1 = p_knee - p_hip
    v2 = p_ankle - p_knee
    l1 = float(np.linalg.norm(v1))
    l2 = float(np.linalg.norm(v2))
    if l1 < 1e-4 or l2 < 1e-4:
        return None
    d_vec = target_ankle - p_hip
    d = float(np.linalg.norm(d_vec))
    if d < 1e-4:
        return None
    max_reach = 0.985 * (l1 + l2)
    min_reach = max(0.06 * (l1 + l2), abs(l1 - l2) + 0.02 * (l1 + l2))
    d_clamped = max(min_reach, min(max_reach, d))
    dir_t = d_vec / d

    # Bend plane normal (explicit pole_hint, else current limb bend plane, else fallback ref)
    cur_vec = p_ankle - p_hip
    cur_n = float(np.linalg.norm(cur_vec))
    if cur_n < 1e-4:
        return None
    cur_u = cur_vec / cur_n
    if pole_hint is not None:
        bend_vec = np.asarray(pole_hint, dtype=np.float64) - float(np.dot(pole_hint, dir_t)) * dir_t
    else:
        bend_vec = v1 - float(np.dot(v1, cur_u)) * cur_u
    bn = float(np.linalg.norm(bend_vec))
    if bn < 1e-4:
        for ref in (np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])):
            bend_vec = ref - float(np.dot(ref, dir_t)) * dir_t
            bn = float(np.linalg.norm(bend_vec))
            if bn >= 1e-4:
                break
        if bn < 1e-4:
            return None
    pole_u = bend_vec / bn
    # Orthogonalize pole_u against target direction
    pole_t = pole_u - float(np.dot(pole_u, dir_t)) * dir_t
    ptn = float(np.linalg.norm(pole_t))
    if ptn < 1e-4:
        return None
    pole_t = pole_t / ptn

    # Law of cosines for exact desired mid-joint position in the target plane
    cos_a = max(-1.0, min(1.0, (l1 * l1 + d_clamped * d_clamped - l2 * l2) / (2.0 * l1 * d_clamped)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    desired_v1_dir = cos_a * dir_t + sin_a * pole_t
    desired_knee = p_hip + l1 * desired_v1_dir
    desired_ankle = p_hip + d_clamped * dir_t
    desired_v2_dir = desired_ankle - desired_knee
    dv2n = float(np.linalg.norm(desired_v2_dir))
    if dv2n < 1e-4:
        return None
    desired_v2_dir = desired_v2_dir / dv2n

    dq_hip = _quat_from_to(v1 / l1, desired_v1_dir, max_deg=max_upper_deg)
    r_hip = _quat_to_mat3(dq_hip)
    v2_after_hip = r_hip @ (v2 / l2)
    dq_knee = _quat_from_to(v2_after_hip, desired_v2_dir, max_deg=max_lower_deg)
    return dq_hip, dq_knee


def _apply_retarget_foot_grounding(
    dst_nodes: list[dict[str, Any]],
    dst_parent_of: dict[int, int],
    dst_local_ts: list[np.ndarray],
    dst_local_qs: list[np.ndarray],
    dst_world_mats: list[np.ndarray],
    dst_map: dict[str, int],
    rot_tracks_by_dst_node: dict[int, tuple[np.ndarray, np.ndarray, str]],
    t_times: np.ndarray,
    dst_trans: np.ndarray,
    dst_parent_linear_inv: np.ndarray,
    *,
    src_foot_heights: tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None = None,
) -> np.ndarray:
    """Source-driven foot grounding + full-body floor collision clamp + dual-foot analytical 2-bone leg IK."""
    hips_idx = dst_map.get("hips")
    left_foot_nodes = [dst_map[k] for k in ("left_foot", "left_toes") if k in dst_map]
    right_foot_nodes = [dst_map[k] for k in ("right_foot", "right_toes") if k in dst_map]
    foot_nodes = left_foot_nodes + right_foot_nodes
    if hips_idx is None or not foot_nodes:
        return dst_trans
    to_person = _to_person(dst_world_mats, dst_map)
    dst_world_mats = [to_person @ m for m in dst_world_mats]
    up = dst_parent_linear_inv @ np.array([0.0, 1.0 / to_person[1, 1], 0.0])  # one metre of a person

    # Orientation-aware full-body clearance nodes + dorsal/joint radii above rest_floor_y
    body_floor_margins: list[tuple[int, float]] = []
    for canon, margin in (
        ("head", 0.085),
        ("neck", 0.075),
        ("upper_chest", 0.085),
        ("chest", 0.085),
        ("hips", 0.075),
        ("left_hand", 0.035),
        ("right_hand", 0.035),
    ):
        idx = dst_map.get(canon)
        if idx is not None:
            body_floor_margins.append((idx, margin))

    head_idx = dst_map.get("head")
    neck_idx = dst_map.get("neck")
    foot_toe_pairs: list[tuple[int, int]] = []
    for side in ("left", "right"):
        fi_n = dst_map.get(f"{side}_foot")
        ti_n = dst_map.get(f"{side}_toes")
        if fi_n is not None and ti_n is not None:
            foot_toe_pairs.append((fi_n, ti_n))

    # Build topological evaluation order covering hips, feet, knees, thighs, and body floor-check joints
    eval_leaves: set[int] = set(foot_nodes) | {idx for idx, _ in body_floor_margins}
    for k in ("left_upper_leg", "left_lower_leg", "right_upper_leg", "right_lower_leg"):
        if k in dst_map:
            eval_leaves.add(dst_map[k])

    needed: set[int] = set()
    for leaf in eval_leaves:
        cur: int | None = leaf
        while cur is not None and cur not in needed:
            needed.add(cur)
            cur = dst_parent_of.get(cur)

    topo: list[int] = []
    visited: set[int] = set()

    def _visit(idx: int) -> None:
        if idx in visited or idx not in needed:
            return
        p = dst_parent_of.get(idx)
        if p is not None:
            _visit(p)
        visited.add(idx)
        topo.append(idx)

    for idx in sorted(needed):
        _visit(idx)

    rest_floor_y = min(float(dst_world_mats[fn][1, 3]) for fn in foot_nodes)
    n_frames = len(t_times)

    # Pre-sample rotation tracks on all needed nodes at t_times
    sampled_qs: dict[int, np.ndarray] = {}
    for n in topo:
        if n in rot_tracks_by_dst_node:
            rt, rq, ri = rot_tracks_by_dst_node[n]
            sampled_qs[n] = _sample_rotation_track(rt, rq, ri, t_times)
        else:
            sampled_qs[n] = np.broadcast_to(dst_local_qs[n], (n_frames, 4))

    local_scales = [np.asarray(_node_local_trs(node)[2], dtype=np.float64) for node in dst_nodes]

    def _eval_frame_world(fi: int, hips_t_local: np.ndarray) -> dict[int, np.ndarray]:
        wm: dict[int, np.ndarray] = {}
        for idx in topo:
            t_vec = hips_t_local if idx == hips_idx else dst_local_ts[idx]
            m_loc = _trs_to_mat4(t_vec, sampled_qs[idx][fi], local_scales[idx])
            p = dst_parent_of.get(idx)
            wm[idx] = (to_person if p is None else wm[p]) @ m_loc
        return wm

    # Pass 1: Source-driven foot grounding (preserves genuine jumps while eliminating leg-ratio hover!)
    src_min_h = src_foot_heights[0] if src_foot_heights is not None else None
    src_left_h = src_foot_heights[1] if src_foot_heights is not None else None
    src_right_h = src_foot_heights[2] if src_foot_heights is not None else None

    # Precompute rest-pose foot->toe Y slope so flat feet receive 0.0 extra offset, while
    # steep push-off / tiptoe plantarflexion adds exact distal toe-tip clearance (~2-3cm)!
    foot_toe_rest_dy: dict[tuple[int, int], float] = {}
    for fi_n, ti_n in foot_toe_pairs:
        rdv = dst_world_mats[ti_n][:3, 3] - dst_world_mats[fi_n][:3, 3]
        rn = float(np.linalg.norm(rdv))
        foot_toe_rest_dy[(fi_n, ti_n)] = float(rdv[1] / rn) if rn > 1e-4 else 0.0

    def _min_foot_y_with_toe_tip(wm: dict[int, np.ndarray]) -> float:
        y_min = min(float(wm[fn][1, 3]) for fn in foot_nodes)
        for fi_n, ti_n in foot_toe_pairs:
            p_ft = wm[fi_n][:3, 3]
            p_to = wm[ti_n][:3, 3]
            dv = p_to - p_ft
            dn = float(np.linalg.norm(dv))
            if dn > 1e-4:
                cur_sin = float(dv[1] / dn)
                rest_sin = foot_toe_rest_dy[(fi_n, ti_n)]
                extra_down = max(0.0, rest_sin - cur_sin)
                if extra_down > 0.05:
                    p_tip_y = float(p_to[1] - 0.055 * extra_down)
                    y_min = min(y_min, p_tip_y)
        return y_min

    dy_corr = np.zeros(n_frames, dtype=np.float64)
    for fi in range(n_frames):
        wm = _eval_frame_world(fi, dst_trans[fi])
        min_foot_y = _min_foot_y_with_toe_tip(wm)
        dst_height = min_foot_y - rest_floor_y

        if src_min_h is not None and fi < len(src_min_h) and math.isfinite(float(src_min_h[fi])):
            sh = float(src_min_h[fi])
            # When source is grounded (< 4.5cm), pull target lowest foot firmly to rest_floor_y
            # even if leg-ratio differences elevated dst_height to 9-15cm; fade cleanly to 0 at 8.5cm.
            u = float(np.clip((sh - 0.045) / 0.040, 0.0, 1.0))
            w_ground = 1.0 - u * u * (3.0 - 2.0 * u)
            corr = -dst_height * w_ground
            if dst_height < 0.0:
                corr = max(corr, -dst_height)
            dy_corr[fi] = corr
        else:
            # Fallback when source foot heights unavailable
            u = float(np.clip((dst_height - 0.04) / 0.04, 0.0, 1.0))
            dy_corr[fi] = -dst_height * (1.0 - u * u * (3.0 - 2.0 * u))

    out = dst_trans + dy_corr[:, None] * up

    # Pass 2: Orientation-aware full-body floor collision clamp (skull crown + dorsal torso/pelvis!)
    if body_floor_margins:
        floor_lift = np.zeros(n_frames, dtype=np.float64)
        for fi in range(n_frames):
            wm = _eval_frame_world(fi, out[fi])
            needed_lift = 0.0
            for node_idx, margin in body_floor_margins:
                min_allowed = rest_floor_y + margin
                jy = float(wm[node_idx][1, 3])
                if jy < min_allowed:
                    needed_lift = max(needed_lift, min_allowed - jy)
            # Orientation-aware skull crown probe (~22cm along neck -> head axis + 4cm scalp margin)
            if head_idx is not None and neck_idx is not None:
                p_h = wm[head_idx][:3, 3]
                p_n = wm[neck_idx][:3, 3]
                hv = p_h - p_n
                hn = float(np.linalg.norm(hv))
                if hn > 1e-4:
                    crown_y = float(p_h[1] + 0.22 * (hv[1] / hn))
                    crown_min = rest_floor_y + 0.045
                    if crown_y < crown_min:
                        needed_lift = max(needed_lift, crown_min - crown_y)
            floor_lift[fi] = needed_lift

        if float(floor_lift.max()) > 1e-4:
            sm_lift = floor_lift.copy()
            if n_frames >= 3:
                for _ in range(2):
                    nxt = sm_lift.copy()
                    nxt[1:-1] = 0.25 * sm_lift[:-2] + 0.5 * sm_lift[1:-1] + 0.25 * sm_lift[2:]
                    sm_lift = nxt
                # Preserve peak clearance so smoothing never lets head/back sink back below floor
                sm_lift = np.maximum(sm_lift, floor_lift)
            out += np.where(sm_lift > 1e-5, sm_lift, 0.0)[:, None] * up

    # Pass 3: Dual-foot planted analytical 2-bone leg IK (when BOTH source feet are on the floor
    # yet one target foot hovers > 1.5cm above the other, smoothly extend the hovering leg to floor!)
    if (
        src_left_h is not None
        and src_right_h is not None
        and len(src_left_h) == n_frames
        and len(src_right_h) == n_frames
    ):
        for side, side_feet, src_side_h, src_other_h in (
            ("left", left_foot_nodes, src_left_h, src_right_h),
            ("right", right_foot_nodes, src_right_h, src_left_h),
        ):
            ul_idx = dst_map.get(f"{side}_upper_leg")
            ll_idx = dst_map.get(f"{side}_lower_leg")
            ft_idx = dst_map.get(f"{side}_foot")
            if (
                ul_idx is None
                or ll_idx is None
                or ft_idx is None
                or ul_idx not in rot_tracks_by_dst_node
                or ll_idx not in rot_tracks_by_dst_node
                or not side_feet
            ):
                continue
            ul_t, ul_q, ul_interp = rot_tracks_by_dst_node[ul_idx]
            ll_t, ll_q, ll_interp = rot_tracks_by_dst_node[ll_idx]
            if len(ul_t) != n_frames or len(ll_t) != n_frames:
                continue

            hip_rvecs = np.zeros((n_frames, 3), dtype=np.float64)
            knee_rvecs = np.zeros((n_frames, 3), dtype=np.float64)
            any_ik = False

            for fi in range(n_frames):
                # Trigger only when BOTH source feet are simultaneously grounded (< 3.5 cm)
                if float(src_side_h[fi]) >= 0.035 or float(src_other_h[fi]) >= 0.035:
                    continue
                wm = _eval_frame_world(fi, out[fi])
                sole_y = min(float(wm[fn][1, 3]) for fn in side_feet)
                hover = sole_y - rest_floor_y
                if hover <= 0.015:
                    continue
                # Smooth blend factor as source dual-stance transitions near 3.5cm threshold
                s_max = max(float(src_side_h[fi]), float(src_other_h[fi]))
                blend = float(np.clip((0.035 - s_max) / 0.015, 0.0, 1.0))
                p_hip = wm[ul_idx][:3, 3]
                p_knee = wm[ll_idx][:3, 3]
                p_ankle = wm[ft_idx][:3, 3]
                target_ankle = p_ankle.copy()
                target_ankle[1] -= hover * blend
                ik_res = _solve_2bone_leg_deltas(p_hip, p_knee, p_ankle, target_ankle)
                if ik_res is None:
                    continue
                dq_hip, dq_knee = ik_res
                hip_rvecs[fi] = _quat_to_rotvec(dq_hip)
                knee_rvecs[fi] = _quat_to_rotvec(dq_knee)
                any_ik = True

            if not any_ik:
                continue

            # Gentle temporal smoothing on leg IK deltas
            if n_frames >= 3:
                for arr in (hip_rvecs, knee_rvecs):
                    sm = arr.copy()
                    sm[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
                    arr[:] = sm

            ul_parent = dst_parent_of.get(ul_idx)
            ll_parent = dst_parent_of.get(ll_idx)
            new_ul_q = ul_q.copy()
            new_ll_q = ll_q.copy()

            def _world_q_of(node_i: int | None, fi_i: int, overrides: dict[int, np.ndarray]) -> np.ndarray:
                if node_i is None:
                    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
                ch_p: list[int] = []
                cp: int | None = node_i
                while cp is not None:
                    ch_p.append(cp)
                    cp = dst_parent_of.get(cp)
                ch_p.reverse()
                qw = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
                for idx in ch_p:
                    q_loc = overrides.get(idx, sampled_qs[idx][fi_i])
                    qw = _quat_normalize(_quat_mul(qw, q_loc))
                return qw

            for fi in range(n_frames):
                if float(np.linalg.norm(hip_rvecs[fi])) < 1e-5 and float(np.linalg.norm(knee_rvecs[fi])) < 1e-5:
                    continue
                dq_h = _rotvec_to_quat(hip_rvecs[fi])
                dq_k = _rotvec_to_quat(knee_rvecs[fi])
                q_ul_pw = _world_q_of(ul_parent, fi, {})
                q_ul_pre = _quat_normalize(_quat_mul(_quat_mul(_quat_conj(q_ul_pw), dq_h), q_ul_pw))
                new_ul_q[fi] = _quat_normalize(_quat_mul(q_ul_pre, new_ul_q[fi]))

                q_ll_pw = _world_q_of(ll_parent, fi, {ul_idx: new_ul_q[fi]})
                q_ll_pre = _quat_normalize(_quat_mul(_quat_mul(_quat_conj(q_ll_pw), dq_k), q_ll_pw))
                new_ll_q[fi] = _quat_normalize(_quat_mul(q_ll_pre, new_ll_q[fi]))

            rot_tracks_by_dst_node[ul_idx] = (ul_t, _align_quat_hemisphere(new_ul_q), ul_interp)
            rot_tracks_by_dst_node[ll_idx] = (ll_t, _align_quat_hemisphere(new_ll_q), ll_interp)

    return out


# ---------------------------------------------------------------------------
# Foot-Contact IK (single & dual stance, XZ/Y locking, ankle pitch/roll leveling)
# and Weapon Socket Constraints (secondary-hand 2-bone arm IK + capsule probes)
# ---------------------------------------------------------------------------


def _euler_deg_to_mat3(deg: Sequence[float]) -> np.ndarray:
    rx, ry, rz = [math.radians(float(v)) for v in deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz @ my @ mx


def _build_weapon_probes_by_bone(
    dst_nodes: list[dict[str, Any]],
    dst_map: dict[str, int],
    socket_constraints: Sequence[Any] | None,
) -> dict[int, list[tuple[np.ndarray, float]]]:
    """Convert explicit SocketConstraint collisionCapsules into bone-local sample probes."""
    if not socket_constraints:
        return {}
    name_to_idx = {
        str(n.get("name")): idx
        for idx, n in enumerate(dst_nodes)
        if isinstance(n.get("name"), str) and n.get("name")
    }
    probes: dict[int, list[tuple[np.ndarray, float]]] = {}
    for raw in socket_constraints:
        item = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
        primary = str(item.get("primaryBone") or "").strip()
        bone_idx = dst_map.get(primary) if primary in dst_map else name_to_idx.get(primary)
        if bone_idx is None:
            continue
        capsules = item.get("collisionCapsules") or []
        if not capsules:
            continue
        loc_off = np.asarray(item.get("localOffset") or [0.0, 0.0, 0.0], dtype=np.float64)
        loc_rot = _euler_deg_to_mat3(item.get("localRotationDeg") or [0.0, 0.0, 0.0])
        bone_probes = probes.setdefault(bone_idx, [])
        for cap in capsules:
            c_dict = cap.model_dump() if hasattr(cap, "model_dump") else dict(cap)
            a = np.asarray(c_dict["start"], dtype=np.float64)
            b = np.asarray(c_dict["end"], dtype=np.float64)
            rad = max(0.005, float(c_dict.get("radius", 0.035)))
            for k in range(7):
                t = k / 6.0
                p_sock = (1.0 - t) * a + t * b
                bone_probes.append((loc_off + loc_rot @ p_sock, rad))
    return probes


def _apply_socket_constraints(
    dst_nodes: list[dict[str, Any]],
    dst_parent_of: dict[int, int],
    dst_local_ts: list[np.ndarray],
    dst_local_qs: list[np.ndarray],
    dst_map: dict[str, int],
    rot_tracks_by_dst_node: dict[int, tuple[np.ndarray, np.ndarray, str]],
    hips_trans_track: tuple[np.ndarray, np.ndarray, str] | None,
    socket_constraints: Sequence[Any] | None,
    *,
    root_node_idx: int | None = None,
) -> int:
    """Solve explicit secondary-hand 2-bone arm IK onto primary-bone weapon sockets.

    Never infers sockets from clip or prompt names; operates strictly on explicit
    ``SocketConstraint`` specs.
    """
    if not socket_constraints:
        return 0
    name_to_idx = {
        str(n.get("name")): idx
        for idx, n in enumerate(dst_nodes)
        if isinstance(n.get("name"), str) and n.get("name")
    }
    local_scales = [np.asarray(_node_local_trs(n)[2], dtype=np.float64) for n in dst_nodes]
    hips_idx = root_node_idx if root_node_idx is not None else dst_map.get("hips")
    solved_total = 0

    for raw in socket_constraints:
        item = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
        sec = item.get("secondaryHand")
        if not sec:
            continue
        sec_d = sec.model_dump() if hasattr(sec, "model_dump") else dict(sec)
        weight = float(np.clip(sec_d.get("weight", 1.0), 0.0, 1.0))
        if weight <= 1e-4:
            continue

        primary_key = str(item.get("primaryBone") or "").strip()
        primary_idx = dst_map.get(primary_key) if primary_key in dst_map else name_to_idx.get(primary_key)
        if primary_idx is None:
            continue

        sec_key = str(sec_d.get("bone") or "").strip()
        sec_hand_idx = dst_map.get(sec_key) if sec_key in dst_map else name_to_idx.get(sec_key)
        if sec_hand_idx is None:
            continue

        # Derive 2-bone arm chain (upper_arm -> lower_arm -> hand) from parent hierarchy
        la_idx = dst_parent_of.get(sec_hand_idx)
        ua_idx = dst_parent_of.get(la_idx) if la_idx is not None else None
        if ua_idx is None or la_idx is None:
            continue
        if ua_idx not in rot_tracks_by_dst_node and la_idx not in rot_tracks_by_dst_node:
            continue

        ref_track = rot_tracks_by_dst_node.get(ua_idx) or rot_tracks_by_dst_node.get(la_idx)
        assert ref_track is not None
        times = ref_track[0]
        n_frames = len(times)
        if n_frames == 0:
            continue

        if ua_idx in rot_tracks_by_dst_node:
            ua_t, ua_q, ua_interp = rot_tracks_by_dst_node[ua_idx]
            ua_q_s = _sample_rotation_track(ua_t, ua_q, ua_interp, times)
        else:
            ua_interp = "LINEAR"
            ua_q_s = np.tile(dst_local_qs[ua_idx], (n_frames, 1))
        if la_idx in rot_tracks_by_dst_node:
            la_t, la_q, la_interp = rot_tracks_by_dst_node[la_idx]
            la_q_s = _sample_rotation_track(la_t, la_q, la_interp, times)
        else:
            la_interp = "LINEAR"
            la_q_s = np.tile(dst_local_qs[la_idx], (n_frames, 1))

        # Build topological FK order for primary bone and secondary arm
        needed: set[int] = set()
        for leaf in (primary_idx, sec_hand_idx):
            cur: int | None = leaf
            while cur is not None and cur not in needed:
                needed.add(cur)
                cur = dst_parent_of.get(cur)
        topo: list[int] = []
        visited: set[int] = set()

        def _visit(idx: int) -> None:
            if idx in visited or idx not in needed:
                return
            p = dst_parent_of.get(idx)
            if p is not None:
                _visit(p)
            visited.add(idx)
            topo.append(idx)

        for idx in sorted(needed):
            _visit(idx)

        sampled_qs: dict[int, np.ndarray] = {}
        for idx in topo:
            if idx == ua_idx:
                sampled_qs[idx] = ua_q_s
            elif idx == la_idx:
                sampled_qs[idx] = la_q_s
            elif idx in rot_tracks_by_dst_node:
                rt, rq, ri = rot_tracks_by_dst_node[idx]
                sampled_qs[idx] = _sample_rotation_track(rt, rq, ri, times)
            else:
                sampled_qs[idx] = np.tile(dst_local_qs[idx], (n_frames, 1))

        sampled_hips_t: np.ndarray | None = None
        if hips_idx is not None and hips_trans_track is not None:
            ht, hv, hi = hips_trans_track
            sampled_hips_t = _sample_vec3_track(ht, hv, hi, times)

        loc_off = np.asarray(item.get("localOffset") or [0.0, 0.0, 0.0], dtype=np.float64)
        loc_rot = _euler_deg_to_mat3(item.get("localRotationDeg") or [0.0, 0.0, 0.0])
        grip_off = np.asarray(sec_d.get("gripOffset") or [0.0, 0.0, 0.0], dtype=np.float64)
        grip_local_in_primary = loc_off + loc_rot @ grip_off

        sf = max(0, int(sec_d["startFrame"])) if sec_d.get("startFrame") is not None else 0
        ef = min(n_frames - 1, int(sec_d["endFrame"])) if sec_d.get("endFrame") is not None else (n_frames - 1)
        if ef < sf:
            continue

        ua_rvecs = np.zeros((n_frames, 3), dtype=np.float64)
        la_rvecs = np.zeros((n_frames, 3), dtype=np.float64)
        any_solved = False
        blend_margin = min(3, max(1, (ef - sf) // 4))

        for fi in range(sf, ef + 1):
            wm: dict[int, np.ndarray] = {}
            for idx in topo:
                t_vec = sampled_hips_t[fi] if (idx == hips_idx and sampled_hips_t is not None) else dst_local_ts[idx]
                m_loc = _trs_to_mat4(t_vec, sampled_qs[idx][fi], local_scales[idx])
                p = dst_parent_of.get(idx)
                wm[idx] = m_loc if p is None else wm[p] @ m_loc

            m_pri = wm[primary_idx]
            target_world = m_pri[:3, 3] + m_pri[:3, :3] @ grip_local_in_primary
            p_sh = wm[ua_idx][:3, 3]
            p_el = wm[la_idx][:3, 3]
            p_ha = wm[sec_hand_idx][:3, 3]

            # Ease envelope at range boundaries
            env = weight
            if sf > 0 and fi - sf < blend_margin:
                env *= float(fi - sf + 1) / float(blend_margin + 1)
            if ef < n_frames - 1 and ef - fi < blend_margin:
                env *= float(ef - fi + 1) / float(blend_margin + 1)

            blended_target = p_ha + env * (target_world - p_ha)
            raw_pole = sec_d.get("poleHint")
            pole_hint_vec = (
                np.asarray(raw_pole, dtype=np.float64)
                if raw_pole is not None
                else np.array([0.0, -0.7, -0.7], dtype=np.float64)
            )
            ik_res = _solve_2bone_leg_deltas(
                p_sh,
                p_el,
                p_ha,
                blended_target,
                max_upper_deg=155.0,
                max_lower_deg=155.0,
                pole_hint=pole_hint_vec,
            )
            if ik_res is None:
                continue
            dq_ua, dq_la = ik_res
            ua_rvecs[fi] = _quat_to_rotvec(dq_ua)
            la_rvecs[fi] = _quat_to_rotvec(dq_la)
            any_solved = True

        if not any_solved:
            continue

        if n_frames >= 3:
            for arr in (ua_rvecs, la_rvecs):
                sm = arr.copy()
                sm[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
                arr[:] = sm

        ua_parent = dst_parent_of.get(ua_idx)
        la_parent = dst_parent_of.get(la_idx)
        new_ua_q = ua_q_s.copy()
        new_la_q = la_q_s.copy()

        def _world_q(node_i: int | None, fi_i: int, ov: dict[int, np.ndarray]) -> np.ndarray:
            if node_i is None:
                return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            chain: list[int] = []
            cp: int | None = node_i
            while cp is not None:
                chain.append(cp)
                cp = dst_parent_of.get(cp)
            chain.reverse()
            qw = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            for idx in chain:
                qw = _quat_normalize(_quat_mul(qw, ov.get(idx, sampled_qs[idx][fi_i])))
            return qw

        for fi in range(n_frames):
            if float(np.linalg.norm(ua_rvecs[fi])) < 1e-5 and float(np.linalg.norm(la_rvecs[fi])) < 1e-5:
                continue
            dq_u = _rotvec_to_quat(ua_rvecs[fi])
            dq_l = _rotvec_to_quat(la_rvecs[fi])
            q_upw = _world_q(ua_parent, fi, {})
            q_upre = _quat_normalize(_quat_mul(_quat_mul(_quat_conj(q_upw), dq_u), q_upw))
            new_ua_q[fi] = _quat_normalize(_quat_mul(q_upre, new_ua_q[fi]))

            q_lpw = _world_q(la_parent, fi, {ua_idx: new_ua_q[fi]})
            q_lpre = _quat_normalize(_quat_mul(_quat_mul(_quat_conj(q_lpw), dq_l), q_lpw))
            new_la_q[fi] = _quat_normalize(_quat_mul(q_lpre, new_la_q[fi]))

        rot_tracks_by_dst_node[ua_idx] = (times, _align_quat_hemisphere(new_ua_q), ua_interp)
        rot_tracks_by_dst_node[la_idx] = (times, _align_quat_hemisphere(new_la_q), la_interp)
        solved_total += 1

    return solved_total


def _apply_foot_contact_ik(
    clip: _SampledClip,
    contacts: Sequence[ContactInterval],
    *,
    blend: float = 1.0,
    blend_frames: int = 3,
    stabilize_ankle: bool = True,
) -> int:
    """Single & dual-stance analytical 2-bone leg IK + ankle leveling on a ``_SampledClip``.

    - Locks stance feet to the contact anchor. In a walk on the spot the planted foot glides back under the body, so
      there only its height is locked.
    - Stabilizes ankle orientation by compensating the world-space pitch/roll induced by leg IK.
    """
    n_frames = len(clip.times)
    if n_frames == 0 or blend <= 1e-4:
        return 0
    world = clip.world()
    positions = _positions(clip, world)
    treadmill = _is_treadmill_locomotion(positions, clip.size)
    lock_xz = not treadmill

    rest_foot_ys = [
        float(clip.rest_world[clip.rig[k]][1, 3])
        for k in ("left_foot", "right_foot", "left_toes", "right_toes")
        if k in clip.rig
    ]
    if not rest_foot_ys:
        return 0
    rest_floor_y = min(rest_foot_ys)

    locked_spans = 0
    for side in ("left", "right"):
        eff = f"{side}_foot"
        ul = clip.rig.get(f"{side}_upper_leg")
        ll = clip.rig.get(f"{side}_lower_leg")
        ft = clip.rig.get(eff)
        toe = clip.rig.get(f"{side}_toes")
        if ul is None or ll is None or ft is None:
            continue
        side_contacts = [c for c in contacts if c.effector == eff and c.locked]
        if not side_contacts:
            continue

        # Target world ankle position and blend envelope per frame
        targets: dict[int, tuple[np.ndarray, float]] = {}
        for c in side_contacts:
            sf = max(0, min(n_frames - 1, int(c.startFrame)))
            ef = max(sf, min(n_frames - 1, int(c.endFrame)))
            ankle_span = world[ft][sf : ef + 1, :3, 3]
            if not len(ankle_span):
                continue
            # Contact anchor: heel-strike / early-stance XZ, rest floor Y (accounting for toe drop)
            anchor_xz = ankle_span[0, [0, 2]].copy()
            if toe is not None:
                sole_drop = float(clip.rest_world[ft][1, 3]) - float(clip.rest_world[toe][1, 3])
                ankle_floor_y = rest_floor_y + max(0.0, sole_drop)
            else:
                ankle_floor_y = rest_floor_y

            span_len = ef - sf + 1
            margin = min(blend_frames, max(0, (span_len - 1) // 2))
            for fi in range(sf, ef + 1):
                w = float(blend)
                if margin > 0:
                    if fi - sf < margin:
                        w *= float(fi - sf + 1) / float(margin + 1)
                    if ef - fi < margin:
                        w *= float(ef - fi + 1) / float(margin + 1)
                cur_a = world[ft][fi, :3, 3].copy()
                tgt = cur_a.copy()
                if lock_xz:
                    tgt[0] = cur_a[0] + w * (anchor_xz[0] - cur_a[0])
                    tgt[2] = cur_a[2] + w * (anchor_xz[1] - cur_a[2])
                tgt[1] = cur_a[1] + w * (ankle_floor_y - cur_a[1])
                targets[fi] = (tgt, w)
            locked_spans += 1

        if not targets:
            continue

        hip_rvecs = np.zeros((n_frames, 3), dtype=np.float64)
        knee_rvecs = np.zeros((n_frames, 3), dtype=np.float64)
        ankle_rvecs = np.zeros((n_frames, 3), dtype=np.float64)
        any_ik = False

        for fi, (tgt, w) in targets.items():
            p_hip = world[ul][fi, :3, 3]
            p_knee = world[ll][fi, :3, 3]
            p_ankle = world[ft][fi, :3, 3]
            if float(np.linalg.norm(tgt - p_ankle)) < 1e-4:
                continue
            ik_res = _solve_2bone_leg_deltas(
                p_hip, p_knee, p_ankle, tgt, max_upper_deg=60.0, max_lower_deg=70.0
            )
            if ik_res is None:
                continue
            dq_hip, dq_knee = ik_res
            hip_rvecs[fi] = _quat_to_rotvec(dq_hip)
            knee_rvecs[fi] = _quat_to_rotvec(dq_knee)
            if stabilize_ankle:
                # Compensate world rotation induced on the foot so sole remains flat
                dq_total = _quat_normalize(_quat_mul(dq_knee, dq_hip))
                dq_inv = _quat_conj(dq_total)
                # Keep yaw untouched (zero Y component of compensating rotvec), cancel pitch/roll
                rv_comp = _quat_to_rotvec(dq_inv) * w
                rv_comp[1] = 0.0
                ankle_rvecs[fi] = rv_comp
            any_ik = True

        if not any_ik:
            continue

        if n_frames >= 3:
            for arr in (hip_rvecs, knee_rvecs, ankle_rvecs):
                sm = arr.copy()
                sm[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
                arr[:] = sm

        ul_q = clip.track(ul, "rotation").copy()
        ll_q = clip.track(ll, "rotation").copy()
        ft_q = clip.track(ft, "rotation").copy()

        ul_parent = clip.parents.get(ul)
        ll_parent = clip.parents.get(ll)
        ft_parent = clip.parents.get(ft)

        def _clip_world_q(node_i: int | None, fi_i: int, ov: dict[int, np.ndarray]) -> np.ndarray:
            if node_i is None:
                return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            chain: list[int] = []
            cp: int | None = node_i
            while cp is not None:
                chain.append(cp)
                cp = clip.parents.get(cp)
            chain.reverse()
            qw = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            for idx in chain:
                ql = ov.get(idx)
                if ql is None:
                    ql = clip.track(idx, "rotation")[fi_i] if (idx, "rotation") in clip.channels else clip.local_q[idx]
                qw = _quat_normalize(_quat_mul(qw, ql))
            return qw

        for fi in range(n_frames):
            if (
                float(np.linalg.norm(hip_rvecs[fi])) < 1e-5
                and float(np.linalg.norm(knee_rvecs[fi])) < 1e-5
                and float(np.linalg.norm(ankle_rvecs[fi])) < 1e-5
            ):
                continue
            dq_h = _rotvec_to_quat(hip_rvecs[fi])
            dq_k = _rotvec_to_quat(knee_rvecs[fi])
            dq_a = _rotvec_to_quat(ankle_rvecs[fi])

            q_upw = _clip_world_q(ul_parent, fi, {})
            q_upre = _quat_normalize(_quat_mul(_quat_mul(_quat_conj(q_upw), dq_h), q_upw))
            ul_q[fi] = _quat_normalize(_quat_mul(q_upre, ul_q[fi]))

            q_lpw = _clip_world_q(ll_parent, fi, {ul: ul_q[fi]})
            q_lpre = _quat_normalize(_quat_mul(_quat_mul(_quat_conj(q_lpw), dq_k), q_lpw))
            ll_q[fi] = _quat_normalize(_quat_mul(q_lpre, ll_q[fi]))

            if stabilize_ankle and float(np.linalg.norm(ankle_rvecs[fi])) >= 1e-5:
                q_fpw = _clip_world_q(ft_parent, fi, {ul: ul_q[fi], ll: ll_q[fi]})
                q_fpre = _quat_normalize(_quat_mul(_quat_mul(_quat_conj(q_fpw), dq_a), q_fpw))
                ft_q[fi] = _quat_normalize(_quat_mul(q_fpre, ft_q[fi]))

        clip.set_track(ul, "rotation", _align_quat_hemisphere(ul_q))
        clip.set_track(ll, "rotation", _align_quat_hemisphere(ll_q))
        if stabilize_ankle and np.any(ankle_rvecs):
            clip.set_track(ft, "rotation", _align_quat_hemisphere(ft_q))
        # Refresh world matrices for subsequent side if needed
        world = clip.world()

    return locked_spans


# ---------------------------------------------------------------------------
# retarget_motion
# ---------------------------------------------------------------------------


CORE_HUMANOID_SLOTS: tuple[dict[str, str], ...] = (
    {"canonical": "hips", "label": "骨盆 (Hips)", "group": "躯干"},
    {"canonical": "spine", "label": "脊柱 (Spine)", "group": "躯干"},
    {"canonical": "chest", "label": "胸腔 (Chest)", "group": "躯干"},
    {"canonical": "neck", "label": "颈部 (Neck)", "group": "躯干"},
    {"canonical": "head", "label": "头部 (Head)", "group": "躯干"},
    {"canonical": "left_upper_arm", "label": "左大臂 (L UpperArm)", "group": "左臂"},
    {"canonical": "left_lower_arm", "label": "左小臂 (L LowerArm)", "group": "左臂"},
    {"canonical": "left_hand", "label": "左手掌 (L Hand)", "group": "左臂"},
    {"canonical": "right_upper_arm", "label": "右大臂 (R UpperArm)", "group": "右臂"},
    {"canonical": "right_lower_arm", "label": "右小臂 (R LowerArm)", "group": "右臂"},
    {"canonical": "right_hand", "label": "右手掌 (R Hand)", "group": "右臂"},
    {"canonical": "left_upper_leg", "label": "左大腿 (L UpperLeg)", "group": "左腿"},
    {"canonical": "left_lower_leg", "label": "左小腿 (L LowerLeg)", "group": "左腿"},
    {"canonical": "left_foot", "label": "左脚踝 (L Foot)", "group": "左腿"},
    {"canonical": "right_upper_leg", "label": "右大腿 (R UpperLeg)", "group": "右腿"},
    {"canonical": "right_lower_leg", "label": "右小腿 (R LowerLeg)", "group": "右腿"},
    {"canonical": "right_foot", "label": "右脚踝 (R Foot)", "group": "右腿"},
)


def _infer_spatial_rig_map(
    gltf: dict[str, Any],
    candidate_nodes: list[int],
    existing_map: dict[str, int],
) -> tuple[dict[str, int], list[str]]:
    """Infer missing core humanoid bone slots from 3D rest-pose joint positions and tree topology.

    Enables one-click retargeting even on custom/unfamiliar rigs whose bone names
    do not follow Mixamo / VRM / UE / Rigify naming conventions.
    """
    nodes = gltf.get("nodes", [])
    cand_set = {i for i in candidate_nodes if 0 <= i < len(nodes)}
    if len(cand_set) < 5:
        return dict(existing_map), []

    parent_of, _, _, _, world_mats = _build_hierarchy(nodes)
    pos = {i: world_mats[i][:3, 3] for i in cand_set}
    ys = np.array([pos[i][1] for i in cand_set], dtype=np.float64)
    xs = np.array([pos[i][0] for i in cand_set], dtype=np.float64)
    y_min, y_max = float(ys.min()), float(ys.max())
    height = max(1e-3, y_max - y_min)
    x_mid = float(np.median(xs))

    # Effective parent inside cand_set
    c_parent: dict[int, int | None] = {}
    c_children: dict[int, list[int]] = {i: [] for i in cand_set}
    for i in cand_set:
        p = parent_of.get(i)
        while p is not None and p not in cand_set:
            p = parent_of.get(p)
        c_parent[i] = p
        if p is not None:
            c_children[p].append(i)

    sub_size: dict[int, int] = {}

    def _count_sub(u: int) -> int:
        if u in sub_size:
            return sub_size[u]
        total = 1 + sum(_count_sub(ch) for ch in c_children[u])
        sub_size[u] = total
        return total

    for i in cand_set:
        _count_sub(i)

    def _path_between(anc: int, desc: int) -> list[int]:
        chain = []
        cur: int | None = desc
        while cur is not None:
            chain.append(cur)
            if cur == anc:
                return list(reversed(chain))
            cur = c_parent.get(cur)
        return []

    out = dict(existing_map)
    used_nodes = set(out.values())
    added_slots: list[str] = []

    def _assign(slot: str, node_idx: int | None) -> None:
        if slot in out or node_idx is None or node_idx in used_nodes:
            return
        out[slot] = node_idx
        used_nodes.add(node_idx)
        added_slots.append(slot)

    # 1) Hips: central node near mid-height with largest descendant tree
    hips_idx = out.get("hips")
    if hips_idx is None:
        mid_cands = [
            i for i in cand_set
            if 0.28 <= (pos[i][1] - y_min) / height <= 0.72
            and abs(pos[i][0] - x_mid) <= 0.18 * height
        ]
        pool = mid_cands or list(cand_set)
        hips_idx = max(pool, key=lambda i: (sub_size[i], -abs((pos[i][1] - y_min) / height - 0.52)))
        _assign("hips", hips_idx)

    hips_y = float(pos[hips_idx][1]) if hips_idx in pos else (y_min + 0.5 * height)

    # 2) Central torso chain from hips up to highest centerline node (head)
    center_up = [
        i for i in cand_set
        if abs(pos[i][0] - x_mid) <= 0.16 * height and pos[i][1] >= hips_y - 0.02 * height
    ]
    if center_up:
        head_cand = max(center_up, key=lambda i: float(pos[i][1]))
        torso_path = _path_between(hips_idx, head_cand) if hips_idx is not None else []
        if len(torso_path) >= 2:
            # Trim tiny head-top tip if distance is very small and path >= 6
            if len(torso_path) >= 6 and float(np.linalg.norm(pos[torso_path[-1]] - pos[torso_path[-2]])) < 0.06 * height:
                torso_path = torso_path[:-1]
            inner = torso_path[1:]
            _assign("head", inner[-1])
            if len(inner) >= 4:
                _assign("neck", inner[-2])
                _assign("spine", inner[0])
                _assign("chest", inner[1])
            elif len(inner) == 3:
                _assign("spine", inner[0])
                _assign("chest", inner[1])
            elif len(inner) == 2:
                _assign("spine", inner[0])

    # 3) Legs: lowest nodes on left (+X) and right (-X) below hips
    for side, sign in (("left", 1.0), ("right", -1.0)):
        leg_pool = [
            i for i in cand_set
            if sign * (pos[i][0] - x_mid) > 0.015 * height
            and pos[i][1] < hips_y - 0.10 * height
        ]
        if not leg_pool:
            continue
        lowest = min(leg_pool, key=lambda i: float(pos[i][1]))
        full_chain = _path_between(hips_idx, lowest) if hips_idx is not None else []
        side_chain = [n for n in full_chain[1:] if sign * (pos[n][0] - x_mid) > 0.005 * height]
        # Drop toe tip if ankle + toe both sit near the floor
        while len(side_chain) > 3 and abs(pos[side_chain[-1]][1] - pos[side_chain[-2]][1]) < 0.06 * height:
            side_chain = side_chain[:-1]
        if len(side_chain) >= 3:
            _assign(f"{side}_upper_leg", side_chain[0])
            _assign(f"{side}_lower_leg", side_chain[1])
            _assign(f"{side}_foot", side_chain[2])
        elif len(side_chain) == 2:
            _assign(f"{side}_upper_leg", side_chain[0])
            _assign(f"{side}_lower_leg", side_chain[1])

    # 4) Arms: furthest lateral chains on left (+X) and right (-X) in upper body
    torso_nodes = {out.get(k) for k in ("hips", "spine", "chest", "upper_chest", "neck", "head") if k in out}
    for side, sign in (("left", 1.0), ("right", -1.0)):
        arm_pool = [
            i for i in cand_set
            if i not in torso_nodes
            and sign * (pos[i][0] - x_mid) > 0.05 * height
            and pos[i][1] > hips_y - 0.05 * height
        ]
        if not arm_pool:
            continue
        # Prefer joint with highest lateral reach that is NOT a tiny finger leaf
        # Compute chain from nearest torso ancestor to each arm candidate
        best_chain: list[int] = []
        best_score = -1e9
        for cand in arm_pool:
            # Walk up until torso or root
            rev: list[int] = []
            cur: int | None = cand
            while cur is not None and cur not in torso_nodes:
                rev.append(cur)
                cur = c_parent.get(cur)
            chain = list(reversed(rev))
            # Filter out tiny finger twigs (< 6% height segments at the end)
            while len(chain) > 3 and float(np.linalg.norm(pos[chain[-1]] - pos[chain[-2]])) < 0.055 * height:
                chain = chain[:-1]
            if len(chain) < 3:
                continue
            reach = float(sign * (pos[chain[-1]][0] - x_mid))
            # Prefer 3- or 4-joint clean limb chains with large lateral span
            score = reach - 0.02 * abs(len(chain) - 3.5)
            if score > best_score:
                best_score = score
                best_chain = chain
        if len(best_chain) >= 4:
            # 4-bone chain: clavicle/shoulder -> upper_arm -> lower_arm -> hand
            _assign(f"{side}_shoulder", best_chain[0])
            _assign(f"{side}_upper_arm", best_chain[1])
            _assign(f"{side}_lower_arm", best_chain[2])
            _assign(f"{side}_hand", best_chain[3])
        elif len(best_chain) == 3:
            _assign(f"{side}_upper_arm", best_chain[0])
            _assign(f"{side}_lower_arm", best_chain[1])
            _assign(f"{side}_hand", best_chain[2])

    return out, added_slots


def _apply_bone_map_overrides(
    gltf: dict[str, Any],
    base_map: dict[str, int],
    bone_map: dict[str, str] | None,
    allowed_nodes: set[int] | None = None,
) -> dict[str, int]:
    if not bone_map:
        return base_map
    nodes = gltf.get("nodes", [])
    name_to_idx: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        nm = node.get("name")
        if not isinstance(nm, str) or not nm:
            continue
        if allowed_nodes is not None and idx not in allowed_nodes:
            if nm not in name_to_idx:
                name_to_idx[nm] = idx
            continue
        name_to_idx[nm] = idx
    out = dict(base_map)
    for raw_slot, target_name in bone_map.items():
        slot = str(raw_slot).strip()
        tname = str(target_name).strip()
        if not slot or not tname:
            continue
        idx = name_to_idx.get(tname)
        if idx is not None:
            # Remove any conflicting slot pointing to the same node so each target bone maps cleanly
            for k in [k for k, v in out.items() if v == idx and k != slot]:
                del out[k]
            out[slot] = idx
    return out


def _extract_rig_profile_full(
    *sources: dict[str, Any] | None,
) -> tuple[dict[str, str], dict[str, str], str | None, list[list[str]], str | None, str | None]:
    """Normalize flat bone_map and/or v2 rig_profile(s) into (slot_map, direct_pairs, root_bone, chains, rig_type, skeleton_standard)."""
    slot_map: dict[str, str] = {}
    direct_pairs: dict[str, str] = {}
    root_bone: str | None = None
    chains: list[list[str]] = []
    rig_type: str | None = None
    skeleton_standard: str | None = None

    for src in sources:
        if not isinstance(src, dict) or not src:
            continue
        if src.get("version") == 2 or any(
            k in src for k in ("slotMap", "directPairs", "rootBone", "chains", "skeletonStandard", "rigType")
        ):
            if isinstance(src.get("rigType"), str) and src["rigType"].strip():
                rig_type = src["rigType"].strip()
            if isinstance(src.get("skeletonStandard"), str) and src["skeletonStandard"].strip():
                skeleton_standard = src["skeletonStandard"].strip()
            if isinstance(src.get("rootBone"), str) and src["rootBone"].strip():
                root_bone = src["rootBone"].strip()
            if isinstance(src.get("slotMap"), dict):
                for k, v in src["slotMap"].items():
                    if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                        slot_map[k.strip()] = v.strip()
            if isinstance(src.get("directPairs"), dict):
                for k, v in src["directPairs"].items():
                    if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                        direct_pairs[k.strip()] = v.strip()
            if isinstance(src.get("chains"), list):
                for ch in src["chains"]:
                    if isinstance(ch, list) and len(ch) >= 2:
                        cleaned = [str(b).strip() for b in ch if str(b).strip()]
                        if len(cleaned) >= 2:
                            chains.append(cleaned)
        else:
            for k, v in src.items():
                if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                    slot_map[k.strip()] = v.strip()
    return slot_map, direct_pairs, root_bone, chains, rig_type, skeleton_standard


def inspect_target_rig(
    glb_path: Path | bytes,
    saved_map: dict[str, Any] | None = None,
    *,
    store: Any | None = None,
    asset_id: str | None = None,
    skeleton_standard: str | None = None,
) -> dict[str, Any]:
    """Inspect a target rigged GLB using its explicit rig profile, VRM extension, or skeleton standard.

    Geometric spatial inference is returned strictly as a UI proposal (`spatialProposal` / `spatialSlots`)
    and is never applied to `effectiveMap` without user confirmation.
    """
    doc = _load_glb(glb_path)
    nodes = doc.gltf.get("nodes", [])
    skins = doc.gltf.get("skins", [])
    skin_joints = _collect_skin_joints(doc.gltf)
    primary_joints = set(skins[0].get("joints", [])) if skins else set(skin_joints)
    candidates = skin_joints or list(range(len(nodes)))

    resolved = resolve_rig_map(
        doc.gltf,
        candidate_nodes=candidates,
        preferred_nodes=primary_joints,
        store=store,
        asset_id=asset_id,
        rig_profile=saved_map,
        skeleton_standard=skeleton_standard,
        allow_empty=True,
    )
    effective_idx = resolved.slot_map

    # Spatial proposal for UI display only (never merged into effectiveMap).
    spatial_full_idx, spatial_slots = _infer_spatial_rig_map(doc.gltf, candidates, effective_idx)

    def _name_of(idx: int) -> str:
        return str(nodes[idx].get("name") or f"Node_{idx}")

    parent_of, _, _, _, _ = _build_hierarchy(nodes)
    children_of: dict[int, list[int]] = {}
    for idx in candidates:
        p = parent_of.get(idx)
        if p is not None:
            children_of.setdefault(p, []).append(idx)

    def _depth(idx: int) -> int:
        d = 0
        cur = parent_of.get(idx)
        while cur is not None and d < 64:
            d += 1
            cur = parent_of.get(cur)
        return d

    hierarchy = [
        {
            "name": _name_of(i),
            "parent": _name_of(parent_of[i]) if parent_of.get(i) is not None else None,
            "children": [_name_of(c) for c in children_of.get(i, [])],
            "depth": _depth(i),
        }
        for i in candidates
        if 0 <= i < len(nodes)
    ]

    target_bones = [_name_of(i) for i in candidates if 0 <= i < len(nodes)]
    effective_map = {k: _name_of(v) for k, v in effective_idx.items()}
    spatial_proposal = {k: _name_of(spatial_full_idx[k]) for k in spatial_slots if k in spatial_full_idx}

    slot_overrides, direct_pairs, root_bone, chains, saved_rig_type, _ = _extract_rig_profile_full(saved_map)
    if store is not None and asset_id and saved_map is None:
        from . import motion_doc
        loaded_prof = motion_doc.load_rig_profile(store, asset_id)
        if loaded_prof:
            slot_overrides, direct_pairs, root_bone, chains, saved_rig_type, _ = _extract_rig_profile_full(loaded_prof)

    core_keys = [s["canonical"] for s in CORE_HUMANOID_SLOTS]
    core_set = set(core_keys)
    aux_slots = sorted(k for k in effective_map if k not in core_set)
    matched = [k for k in core_keys if k in effective_map]
    missing = [k for k in core_keys if k not in effective_map]
    rig_type = saved_rig_type or ("humanoid" if resolved.vrm_detected else "unknown")

    return {
        "rigType": rig_type,
        "skeletonStandard": resolved.skeleton_standard,
        "availableStandards": sorted(KNOWN_SKELETON_STANDARDS),
        "vrmDetected": resolved.vrm_detected,
        "needsRigMap": not bool(effective_map or direct_pairs),
        "jointCount": len(target_bones),
        "targetBones": target_bones,
        "hierarchy": hierarchy,
        "slots": list(CORE_HUMANOID_SLOTS),
        "auxiliarySlots": aux_slots,
        "spatialProposal": spatial_proposal,
        "spatialSlots": spatial_slots,
        "savedMap": dict(slot_overrides),
        "directPairs": dict(direct_pairs),
        "rootBone": root_bone,
        "chains": chains,
        "effectiveMap": effective_map,
        "coverage": {
            "matched": len(matched),
            "total": len(core_keys),
            "missing": missing,
        },
    }


class _Calibration:
    """How the turns and places of the joints of one clip read on another skeleton: `retarget_motion` moves a whole clip
    through it, `key_onto` single poses, in both directions.

    A joint's turn on the target is `left(t) * turn(t) * right`; `left` depends on the time only where joints that no slot
    maps move above it. The root's place is `rest + linear * (place(t) - rest there) + lift(t)`; `lift` puts the feet on the ground."""

    def __init__(self, src_doc: _GLBDocument, dst_doc: _GLBDocument, *, align_rest_pose: bool = True, ground_feet: bool = True, bone_map: dict[str, Any] | None = None,
                 rig_profile: dict[str, Any] | None = None, store: Any | None = None, source_asset_id: str | None = None,
                 target_asset_id: str | None = None, source_rig_profile: dict[str, Any] | None = None,
                 source_skeleton_standard: str | None = None, target_skeleton_standard: str | None = None):
        src_animations = src_doc.gltf.get("animations")
        if not src_animations:
            raise ValueError("Source GLB contains no animations to retarget")
        src_anim = src_animations[0]
        _check_object_compression(src_anim, "source.animations[0]")
        src_channels = src_anim.get("channels", [])
        src_samplers = src_anim.get("samplers", [])
        if not src_channels or not src_samplers:
            raise ValueError("Source GLB primary animation has no channels or samplers")

        dst_skins = dst_doc.gltf.get("skins")
        if not dst_skins:
            raise ValueError(
                "Target GLB has no skins; cannot retarget without an existing skinned rig"
            )
        dst_skin_joints = _collect_skin_joints(dst_doc.gltf)
        if not dst_skin_joints:
            raise ValueError(
                "Target GLB skin defines no valid joints; cannot retarget without a skeleton"
            )

        src_nodes = src_doc.gltf.get("nodes", [])
        dst_nodes = dst_doc.gltf.get("nodes", [])
        if not src_nodes or not dst_nodes:
            raise ValueError("Source and target GLBs must both contain nodes")

        # Index source primary animation rotation and translation channels by node.
        src_rot_sampler_by_node: dict[int, int] = {}
        src_trans_sampler_by_node: dict[int, int] = {}
        for ch_idx, ch in enumerate(src_channels):
            target = ch.get("target")
            if not isinstance(target, dict) or "node" not in target:
                continue
            node_idx = int(target["node"])
            path = target.get("path")
            sampler_idx = int(ch["sampler"])
            if not (0 <= sampler_idx < len(src_samplers)):
                raise ValueError(
                    f"Source channel {ch_idx} references out-of-range sampler {sampler_idx}"
                )
            if path == "rotation":
                if node_idx in src_rot_sampler_by_node:
                    raise ValueError(
                        f"Source animation has duplicate rotation channels for node {node_idx}"
                    )
                src_rot_sampler_by_node[node_idx] = sampler_idx
            elif path == "translation":
                if node_idx in src_trans_sampler_by_node:
                    raise ValueError(
                        f"Source animation has duplicate translation channels for node {node_idx}"
                    )
                src_trans_sampler_by_node[node_idx] = sampler_idx

        if not src_rot_sampler_by_node:
            raise ValueError(
                "Source primary animation contains no rotation channels to retarget"
            )

        primary_skin_joints = set(dst_skins[0].get("joints", []))
        dst_resolved = resolve_rig_map(
            dst_doc.gltf,
            candidate_nodes=dst_skin_joints,
            preferred_nodes=primary_skin_joints,
            store=store,
            asset_id=target_asset_id,
            rig_profile=rig_profile,
            bone_map=bone_map,
            skeleton_standard=target_skeleton_standard,
            allow_empty=False,
        )
        dst_map = dst_resolved.slot_map
        direct_pairs = dst_resolved.direct_pairs
        explicit_root_bone = dst_resolved.root_bone
        profile_rig_type = dst_resolved.rig_type
        is_non_humanoid_profile = bool(
            direct_pairs or (profile_rig_type not in ("humanoid", "unknown"))
        )

        src_skin_joints = _collect_skin_joints(src_doc.gltf)
        src_candidate_nodes = list(
            dict.fromkeys(
                list(src_rot_sampler_by_node.keys())
                + src_skin_joints
                + list(range(len(src_nodes)))
            )
        )
        src_resolved = resolve_rig_map(
            src_doc.gltf,
            candidate_nodes=src_candidate_nodes,
            preferred_nodes=set(src_rot_sampler_by_node.keys()),
            store=store,
            asset_id=source_asset_id,
            rig_profile=source_rig_profile,
            skeleton_standard=source_skeleton_standard,
            allow_empty=bool(direct_pairs),
        )
        src_map = src_resolved.slot_map

        src_name_to_idx = {
            str(n.get("name")): idx
            for idx, n in enumerate(src_nodes)
            if isinstance(n.get("name"), str) and n.get("name")
        }
        dst_skin_set = set(dst_skin_joints)
        dst_name_to_idx: dict[str, int] = {}
        for idx, n in enumerate(dst_nodes):
            nm = n.get("name")
            if isinstance(nm, str) and nm:
                if idx in dst_skin_set or nm not in dst_name_to_idx:
                    dst_name_to_idx[nm] = idx

        mapped_pairs: list[tuple[str, int, int]] = []
        used_src_nodes: set[int] = set()
        used_dst_nodes: set[int] = set()

        # Layer 1 (highest priority): explicit directPairs (src_bone_name -> dst_bone_name)
        for src_name, dst_name in direct_pairs.items():
            s_idx = src_name_to_idx.get(src_name)
            d_idx = dst_name_to_idx.get(dst_name)
            if s_idx is None or d_idx is None or s_idx not in src_rot_sampler_by_node:
                continue
            if s_idx in used_src_nodes or d_idx in used_dst_nodes:
                continue
            mapped_pairs.append((f"direct:{src_name}", s_idx, d_idx))
            used_src_nodes.add(s_idx)
            used_dst_nodes.add(d_idx)

        # Layer 2: explicit canonical slot matching
        for canon, src_idx in src_map.items():
            if src_idx not in src_rot_sampler_by_node:
                continue
            dst_idx = dst_map.get(canon)
            if dst_idx is None:
                continue
            if src_idx in used_src_nodes or dst_idx in used_dst_nodes:
                continue
            mapped_pairs.append((canon, src_idx, dst_idx))
            used_src_nodes.add(src_idx)
            used_dst_nodes.add(dst_idx)

        min_required = 1 if direct_pairs else (
            min(3, len(src_rot_sampler_by_node))
            if is_non_humanoid_profile
            else MIN_RETARGET_JOINTS
        )
        if len(mapped_pairs) < min_required:
            mapped_names = [canon for canon, _, _ in mapped_pairs]
            src_found = sorted(src_map.keys())
            dst_found = sorted(dst_map.keys())
            raise ValueError(
                f"Insufficient mapped joints for retargeting: "
                f"matched {len(mapped_pairs)} ({mapped_names}), "
                f"minimum required is {min_required}. "
                f"Source canonical joints: {src_found}; target skin canonical joints: {dst_found}"
            )

        (
            src_parent_of,
            src_local_ts,
            src_local_qs,
            src_world_qs,
            src_world_mats,
        ) = _build_hierarchy(src_nodes)
        (
            dst_parent_of,
            dst_local_ts,
            dst_local_qs,
            dst_world_qs_raw,
            dst_world_mats,
        ) = _build_hierarchy(dst_nodes)

        dst_world_qs = (
            _compute_aligned_dst_world_qs(
                src_world_mats,
                src_map,
                dst_world_mats,
                dst_world_qs_raw,
                dst_map,
                dst_parent_of,
                mapped_pairs=mapped_pairs,
                src_parent_of=src_parent_of,
            )
            if align_rest_pose
            else dst_world_qs_raw
        )

        # Resolve root translation pair: explicit rootBone -> canonical "hips" -> highest mapped ancestor with translation
        root_pair: tuple[int, int] | None = None
        if explicit_root_bone:
            d_root = dst_map.get(explicit_root_bone) if explicit_root_bone in dst_map else dst_name_to_idx.get(explicit_root_bone)
            if d_root is not None:
                s_root = next((s_i for _, s_i, d_i in mapped_pairs if d_i == d_root), None)
                if s_root is None and explicit_root_bone in src_name_to_idx:
                    s_root = src_name_to_idx[explicit_root_bone]
                if s_root is not None:
                    root_pair = (s_root, d_root)
        if root_pair is None and "hips" in src_map and "hips" in dst_map:
            root_pair = (src_map["hips"], dst_map["hips"])
        if root_pair is None:
            # Non-humanoid fallback: pick shallowest mapped bone that carries a translation track
            def _src_depth(n_i: int) -> int:
                d, cur = 0, src_parent_of.get(n_i)
                while cur is not None and d < 64:
                    d += 1
                    cur = src_parent_of.get(cur)
                return d

            trans_candidates = [
                (_src_depth(s_i), s_i, d_i)
                for _, s_i, d_i in mapped_pairs
                if s_i in src_trans_sampler_by_node
            ]
            if trans_candidates:
                trans_candidates.sort(key=lambda item: item[0])
                root_pair = (trans_candidates[0][1], trans_candidates[0][2])

        self.src_doc = src_doc
        self.dst_doc = dst_doc
        self.src_anim = src_anim
        self.src_samplers = src_samplers
        self.src_rot_sampler_by_node = src_rot_sampler_by_node
        self.src_trans_sampler_by_node = src_trans_sampler_by_node
        self.src_skin_joints = src_skin_joints
        self.dst_skin_joints = dst_skin_joints
        self.src_map = src_map
        self.dst_map = dst_map
        self.mapped_pairs = mapped_pairs
        self.src_parent_of = src_parent_of
        self.src_local_ts = src_local_ts
        self.src_local_qs = src_local_qs
        self.src_world_qs = src_world_qs
        self.src_world_mats = src_world_mats
        self.dst_parent_of = dst_parent_of
        self.dst_local_ts = dst_local_ts
        self.dst_local_qs = dst_local_qs
        self.dst_world_qs_raw = dst_world_qs_raw
        self.dst_world_mats = dst_world_mats
        self.dst_world_qs = dst_world_qs
        self.root_pair = root_pair
        self.mapped_src = {src_idx for _, src_idx, _ in mapped_pairs}
        self.ground_feet = ground_feet and "hips" in dst_map and any(k in dst_map for k in ("left_foot", "right_foot", "left_toes", "right_toes"))
        self._tracks: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}
        self._lift: tuple[np.ndarray, np.ndarray, str] | None = None

    def rot_track(self, node_idx: int) -> tuple[np.ndarray, np.ndarray, str]:
        if node_idx not in self._tracks:
            s_idx = self.src_rot_sampler_by_node[node_idx]
            self._tracks[node_idx] = _read_sampler_track(
                self.src_doc, self.src_samplers[s_idx], "VEC4", f"source.animations[0].samplers[{s_idx}]")
        return self._tracks[node_idx]

    def left(self, src_idx: int, dst_idx: int, times: np.ndarray) -> np.ndarray:
        """One rotation, or one for each of `times`."""
        dst_parent_idx = self.dst_parent_of.get(dst_idx)
        to_dst_parent = _quat_conj(self.dst_world_qs[dst_parent_idx]) if dst_parent_idx is not None else np.array([0.0, 0.0, 0.0, 1.0])
        # Unmapped source ancestors up to the nearest mapped one or the root.
        chain: list[int] = []
        cur = self.src_parent_of.get(src_idx)
        while cur is not None and cur not in self.mapped_src:
            chain.append(cur)
            cur = self.src_parent_of.get(cur)
        chain.reverse()
        if not any(node in self.src_rot_sampler_by_node for node in chain):
            src_parent_idx = self.src_parent_of.get(src_idx)
            if src_parent_idx is None:
                return _quat_normalize(to_dst_parent)
            return _quat_normalize(_quat_mul(to_dst_parent, self.src_world_qs[src_parent_idx]))
        above = self.src_parent_of.get(chain[0])
        turned = np.tile(self.src_world_qs[above] if above is not None else np.array([0.0, 0.0, 0.0, 1.0]), (len(times), 1))
        for node in chain:
            turned = _quat_mul_batch(turned, _sample_rotation_track(*self.rot_track(node), times) if node in self.src_rot_sampler_by_node
                                     else np.broadcast_to(self.src_local_qs[node], (len(times), 4)))
        return _quat_normalize_batch(_quat_mul_batch(to_dst_parent, turned))

    def right(self, src_idx: int, dst_idx: int) -> np.ndarray:
        return _quat_normalize(_quat_mul(_quat_conj(self.src_world_qs[src_idx]), self.dst_world_qs[dst_idx]))

    def root_linear(self) -> tuple[np.ndarray, np.ndarray]:
        """(what turns a step of the source's root, in its parent, into one of the target's root, in its parent; the inverse of
        the target parent's matrix)."""
        src_root, dst_root = self.root_pair
        height_ratio = _compute_height_ratio(self.src_world_mats, self.src_map, self.src_skin_joints or list(self.src_map.values()),
                                             self.dst_world_mats, self.dst_map, self.dst_skin_joints)
        src_parent_idx, dst_parent_idx = self.src_parent_of.get(src_root), self.dst_parent_of.get(dst_root)
        src_linear = self.src_world_mats[src_parent_idx][:3, :3] if src_parent_idx is not None else np.eye(3)
        dst_linear = self.dst_world_mats[dst_parent_idx][:3, :3] if dst_parent_idx is not None else np.eye(3)
        if abs(float(np.linalg.det(dst_linear))) < 1e-12:
            raise ValueError("Target root parent transform has singular linear matrix; cannot map root translation")
        inverse = np.linalg.inv(dst_linear)
        return inverse @ (src_linear * height_ratio), inverse

    def turns(self, src_idx: int, dst_idx: int) -> tuple[np.ndarray, np.ndarray, str]:
        times, turns, interp = self.rot_track(src_idx)
        return times, _quat_normalize_batch(_quat_mul_batch(_quat_mul_batch(self.left(src_idx, dst_idx, times), turns), self.right(src_idx, dst_idx))), interp

    def root_track(self, rot_tracks: dict[int, tuple[np.ndarray, np.ndarray, str]]) -> tuple[int | None, np.ndarray, np.ndarray, str] | None:
        """(the source's sampler, times, places of the target's root, interpolation); None if nothing moves it. `rot_tracks`:
        the turns by joint of the target; legs that would hover are stretched in it."""
        if self.root_pair is None or not (self.root_pair[0] in self.src_trans_sampler_by_node or (self.ground_feet and rot_tracks)):
            return None
        src_root, dst_root = self.root_pair
        sampler = self.src_trans_sampler_by_node.get(src_root)
        if sampler is not None:
            times, places, interp = _read_sampler_track(self.src_doc, self.src_samplers[sampler], "VEC3", f"source.animations[0].samplers[{sampler}]")
        else:
            times = next(iter(rot_tracks.values()))[0].copy()
            places, interp = np.tile(self.src_local_ts[src_root], (len(times), 1)), "LINEAR"
        dst_nodes = self.dst_doc.gltf["nodes"]
        _ensure_node_trs(dst_nodes[dst_root])
        linear, dst_parent_linear_inv = self.root_linear()
        plain = self.dst_local_ts[dst_root] + (linear @ (places - self.src_local_ts[src_root]).T).T
        out = plain
        if self.ground_feet and dst_root == self.dst_map["hips"]:
            heights = _compute_source_foot_heights(
                self.src_doc.gltf["nodes"], self.src_parent_of, self.src_local_ts, self.src_local_qs, self.src_world_mats, self.src_map,
                self.src_rot_sampler_by_node, self.rot_track, src_root, places, times)
            out = _apply_retarget_foot_grounding(
                dst_nodes, self.dst_parent_of, self.dst_local_ts, self.dst_local_qs, self.dst_world_mats, self.dst_map, rot_tracks, times,
                plain, dst_parent_linear_inv, src_foot_heights=heights)
        self._lift = times, out - plain, interp
        return sampler, times, out, interp

    def lift(self, seconds: float) -> np.ndarray:
        if not self.ground_feet:
            return np.zeros(3)
        if self._lift is None:
            turns: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}
            for _, src, dst in self.mapped_pairs:
                if dst not in turns:
                    turns[dst] = self.turns(src, dst)
            self.root_track(turns)
        return _sample_vec3_track(*self._lift, np.array([seconds]))[0]

    def key_onto(self, bone: str, seconds: float, rotation: Sequence[float] | None, translation: Sequence[float] | None, *,
                 back: bool = False) -> tuple[int, list[float] | None, list[float] | None] | None:
        """A pose of a joint of the source on the target, or with `back` one of the target on the source: the joint there, its
        turn and its place, as far from the motion there as here. None where the other skeleton has no such joint; only the root has a place there."""
        doc, anim, rig, side = (self.dst_doc, None, self.dst_map, 2) if back else (self.src_doc, self.src_anim, self.src_map, 1)
        node = _find_joint_node(doc.gltf, bone, anim, rig_map=rig)
        pair = next((row for row in self.mapped_pairs if row[side] == node), None)
        if pair is None:
            return None
        _, src, dst = pair
        if rotation is not None:
            left = self.left(src, dst, np.array([seconds], dtype=np.float64)).reshape(-1, 4)[0]
            right = self.right(src, dst)
            if back:
                left, right = _quat_conj(left), _quat_conj(right)
            rotation = _quat_normalize(_quat_mul(_quat_mul(left, _quat_normalize(rotation)), right)).tolist()
        if translation is not None and (src, dst) == self.root_pair:
            linear = self.root_linear()[0]
            here, there = self.src_local_ts[src], self.dst_local_ts[dst] + self.lift(seconds)
            if back:
                linear, here, there = np.linalg.inv(linear), there, here
            translation = (there + linear @ (np.asarray(translation, dtype=np.float64) - here)).tolist()
        else:
            translation = None
        return (src if back else dst), rotation, translation


def _keys_of_asset(store: Any | None, asset_id: str | None, source: Path | bytes) -> MotionDocumentModel | None:
    """The document of a clip whose keys lie on top of a clip without them, while `source` still is that clip."""
    kept = motion_doc.kept_keys(store, asset_id) if store is not None and asset_id else None
    if kept is None:
        return None
    data = source.read_bytes() if isinstance(source, Path) else source
    return kept if hashlib.sha256(data).hexdigest() == store.asset(asset_id)["sha256"] else None


def retarget_motion(
    source: Path | bytes,
    model: Path | bytes,
    *,
    align_rest_pose: bool = True,
    ground_feet: bool = True,
    loop_blend_frames: int = 0,
    bone_map: dict[str, Any] | None = None,
    left_hand_pose: str | None = None,
    right_hand_pose: str | None = None,
    anti_clip: bool = True,
    socket_constraints: Sequence[Any] | None = None,
    rig_profile: dict[str, Any] | None = None,
    store: Any | None = None,
    source_asset_id: str | None = None,
    target_asset_id: str | None = None,
    source_rig_profile: dict[str, Any] | None = None,
    source_skeleton_standard: str | None = None,
    target_skeleton_standard: str | None = None,
) -> bytes:
    """Retarget primary animation onto target GLB using explicit rig maps for both source and target.

    - ``align_rest_pose=True``: calibrates T-pose <-> A-pose limb & full 3D hand/finger alignment.
    - ``ground_feet=True``: keeps lowest foot/toe planted at rest floor while preserving jumps.
    - ``left_hand_pose`` / ``right_hand_pose``: explicit preset in ``HAND_POSE_PRESETS``, or
      ``None``/``"source"`` to leave fingers untouched.
    - ``anti_clip=True``: smoothly deflects arms clear of the target rig's torso ellipsoid.

    Pose keys of ``source_asset_id`` are laid on last, so that they give the same pose here as on the stage they were set on.
    """
    eff_left_hand = validate_hand_pose(left_hand_pose, "left_hand_pose")
    eff_right_hand = validate_hand_pose(right_hand_pose, "right_hand_pose")
    kept = _keys_of_asset(store, source_asset_id, source)
    if kept is not None:
        source = GlbBytes(store.read_asset_bytes(kept.baseAssetId, purpose="internal"), kept.baseAssetId)
    src_doc = _load_glb(source)
    dst_doc = _load_glb(model)
    c = _Calibration(
        src_doc, dst_doc, align_rest_pose=align_rest_pose, ground_feet=ground_feet, bone_map=bone_map, rig_profile=rig_profile, store=store,
        source_asset_id=source_asset_id, target_asset_id=target_asset_id, source_rig_profile=source_rig_profile,
        source_skeleton_standard=source_skeleton_standard, target_skeleton_standard=target_skeleton_standard)
    dst_nodes = dst_doc.gltf["nodes"]
    src_anim, src_samplers, mapped_pairs = c.src_anim, c.src_samplers, c.mapped_pairs
    dst_map, dst_parent_of, dst_local_ts, dst_local_qs, dst_world_mats = c.dst_map, c.dst_parent_of, c.dst_local_ts, c.dst_local_qs, c.dst_world_mats

    new_channels: list[dict[str, Any]] = []
    new_samplers: list[dict[str, Any]] = []
    emitted_targets: set[tuple[int, str]] = set()
    time_accessor_cache: dict[int, int] = {}

    def _get_or_copy_time_accessor(src_sampler_idx: int, times: np.ndarray) -> int:
        src_in_idx = int(src_samplers[src_sampler_idx]["input"])
        if src_in_idx not in time_accessor_cache:
            time_accessor_cache[src_in_idx] = _append_float32_accessor(
                dst_doc, times, "SCALAR"
            )
        return time_accessor_cache[src_in_idx]

    rot_tracks_by_dst_node: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}
    src_sampler_by_dst_node: dict[int, int] = {}
    first_times: np.ndarray | None = None

    for _canon, src_idx, dst_idx in mapped_pairs:
        if dst_idx in rot_tracks_by_dst_node:
            continue
        src_sampler_idx = c.src_rot_sampler_by_node[src_idx]
        times, dst_quats, interp = c.turns(src_idx, dst_idx)
        if first_times is None:
            first_times = times

        # Ensure target node uses TRS (never 'matrix') when animated.
        _ensure_node_trs(dst_nodes[dst_idx])

        # Optional seamless loop blend (fade last N keys smoothly toward key 0)
        if loop_blend_frames > 0 and len(dst_quats) > loop_blend_frames + 2:
            n_q = len(dst_quats)
            b_count = min(loop_blend_frames, n_q // 3)
            for k in range(b_count):
                t_norm = float(k + 1) / float(b_count)
                s_w = t_norm * t_norm * (3.0 - 2.0 * t_norm)
                idx_tail = n_q - b_count + k
                dst_quats[idx_tail] = _quat_slerp(dst_quats[idx_tail], dst_quats[0], s_w)

        # Enforce shortest-path hemisphere continuity for clean SLERP playback.
        for k in range(1, len(dst_quats)):
            if float(np.dot(dst_quats[k], dst_quats[k - 1])) < 0.0:
                dst_quats[k] = -dst_quats[k]

        rot_tracks_by_dst_node[dst_idx] = (times, dst_quats, interp)
        src_sampler_by_dst_node[dst_idx] = src_sampler_idx

    # Apply explicit hand poses when requested; absent leaves fingers untouched.
    if eff_left_hand or eff_right_hand:
        if first_times is not None and len(first_times) >= 2:
            hand_times = np.array([float(first_times[0]), float(first_times[-1])], dtype=np.float64)
        else:
            hand_times = np.array([0.0], dtype=np.float64)
        apply_hand_poses(
            dst_nodes,
            dst_parent_of,
            dst_local_qs,
            c.dst_world_qs_raw,
            dst_world_mats,
            dst_map,
            rot_tracks_by_dst_node,
            hand_times,
            left_pose=eff_left_hand,
            right_pose=eff_right_hand,
        )

    # Prepare normalized root translation motion BEFORE anti-clipping so FK uses true root pos
    hips_trans_payload: tuple[int, int | None, np.ndarray, np.ndarray, str] | None = None
    root = c.root_track(rot_tracks_by_dst_node)
    if root is not None:
        src_t_sampler_idx, t_times, dst_trans, t_interp = root
        if loop_blend_frames > 0 and len(dst_trans) > loop_blend_frames + 2:
            n_t = len(dst_trans)
            b_count = min(loop_blend_frames, n_t // 3)
            for k in range(b_count):
                t_norm = float(k + 1) / float(b_count)
                s_w = t_norm * t_norm * (3.0 - 2.0 * t_norm)
                idx_tail = n_t - b_count + k
                dst_trans[idx_tail] = (1.0 - s_w) * dst_trans[idx_tail] + s_w * dst_trans[0]

        hips_trans_payload = (c.root_pair[1], src_t_sampler_idx, t_times, dst_trans, t_interp)

    # Torso-capsule + optional weapon-capsule anti-clipping solver (humanoid torso only)
    weapon_probes = _build_weapon_probes_by_bone(dst_nodes, dst_map, socket_constraints)
    if anti_clip:
        _enforce_anti_clipping(
            dst_nodes,
            dst_parent_of,
            dst_local_ts,
            dst_local_qs,
            dst_world_mats,
            dst_map,
            rot_tracks_by_dst_node,
            hips_trans_track=(hips_trans_payload[2], hips_trans_payload[3], hips_trans_payload[4])
            if hips_trans_payload is not None
            else None,
            weapon_probes_by_bone=weapon_probes or None,
        )

    # Explicit secondary-hand weapon socket constraint 2-bone arm IK (after primary anti-clipping)
    if socket_constraints:
        _apply_socket_constraints(
            dst_nodes,
            dst_parent_of,
            dst_local_ts,
            dst_local_qs,
            dst_map,
            rot_tracks_by_dst_node,
            hips_trans_track=(hips_trans_payload[2], hips_trans_payload[3], hips_trans_payload[4])
            if hips_trans_payload is not None
            else None,
            socket_constraints=socket_constraints,
            root_node_idx=hips_trans_payload[0] if hips_trans_payload is not None else dst_map.get("hips"),
        )

    # Serialize all finalized rotation channels
    custom_time_acc_cache: dict[tuple[int, float, float], int] = {}
    for dst_idx, (times, dst_quats, interp) in rot_tracks_by_dst_node.items():
        if (dst_idx, "rotation") in emitted_targets:
            continue
        _ensure_node_trs(dst_nodes[dst_idx])
        if dst_idx in src_sampler_by_dst_node:
            in_acc = _get_or_copy_time_accessor(src_sampler_by_dst_node[dst_idx], times)
        else:
            t_key = (len(times), float(times[0]), float(times[-1]))
            if t_key not in custom_time_acc_cache:
                custom_time_acc_cache[t_key] = _append_float32_accessor(dst_doc, times, "SCALAR")
            in_acc = custom_time_acc_cache[t_key]
        out_acc = _append_float32_accessor(dst_doc, dst_quats, "VEC4")
        new_sampler_idx = len(new_samplers)
        new_samplers.append(
            {
                "input": in_acc,
                "output": out_acc,
                "interpolation": interp,
            }
        )
        new_channels.append(
            {
                "sampler": new_sampler_idx,
                "target": {"node": dst_idx, "path": "rotation"},
            }
        )
        emitted_targets.add((dst_idx, "rotation"))

    # Serialize root (hips) translation channel
    if hips_trans_payload is not None:
        dst_hips, src_t_sampler_idx, t_times, dst_trans, t_interp = hips_trans_payload
        if (dst_hips, "translation") not in emitted_targets:
            if src_t_sampler_idx is not None:
                t_in_acc = _get_or_copy_time_accessor(src_t_sampler_idx, t_times)
            else:
                t_key = (len(t_times), float(t_times[0]), float(t_times[-1]))
                if t_key not in custom_time_acc_cache:
                    custom_time_acc_cache[t_key] = _append_float32_accessor(dst_doc, t_times, "SCALAR")
                t_in_acc = custom_time_acc_cache[t_key]
            t_out_acc = _append_float32_accessor(dst_doc, dst_trans, "VEC3")
            t_sampler_idx = len(new_samplers)
            new_samplers.append(
                {
                    "input": t_in_acc,
                    "output": t_out_acc,
                    "interpolation": t_interp,
                }
            )
            new_channels.append(
                {
                    "sampler": t_sampler_idx,
                    "target": {"node": dst_hips, "path": "translation"},
                }
            )
            emitted_targets.add((dst_hips, "translation"))

    existing_anims = dst_doc.gltf.get("animations")
    if not isinstance(existing_anims, list):
        existing_anims = []

    existing_names = {
        a.get("name") for a in existing_anims if isinstance(a, dict) and a.get("name")
    }
    base_name = str(src_anim.get("name") or "RetargetedMotion")
    clip_name = base_name
    if clip_name in existing_names:
        suffix = 1
        clip_name = f"{base_name}_retargeted"
        while clip_name in existing_names:
            suffix += 1
            clip_name = f"{base_name}_retargeted_{suffix}"

    retargeted_anim: dict[str, Any] = {
        "name": clip_name,
        "channels": new_channels,
        "samplers": new_samplers,
    }
    dst_doc.gltf["animations"] = [retargeted_anim, *existing_anims]
    if kept is None:
        return _dump_glb(dst_doc)
    clip = _SampledClip(dst_doc, 0, kept.fps, allow_empty=True)
    keys = []
    for key in kept.overrides:
        found = c.key_onto(key.bone, clip.seconds(key.frame), key.rotation, key.translation)
        if found is not None:
            keys.append((found[0], key.model_copy(update={"rotation": found[1], "translation": found[2]})))
    _lay_keys(clip, keys, motion_doc.recorded_loop(store.operation(source_asset_id)) is True)
    return clip.bake()


def _sample_vec3_track(
    times: np.ndarray,
    values: np.ndarray,
    interp: str,
    query_times: np.ndarray,
) -> np.ndarray:
    n_keys = len(times)
    out = np.empty((len(query_times), 3), dtype=np.float64)
    for i, t_val in enumerate(query_times):
        t = float(t_val)
        if n_keys == 1 or t <= float(times[0]):
            out[i] = values[0]
            continue
        if t >= float(times[-1]):
            out[i] = values[-1]
            continue
        idx = int(np.searchsorted(times, t, side="right")) - 1
        idx = max(0, min(n_keys - 2, idx))
        if interp == "STEP":
            out[i] = values[idx]
            continue
        dt = float(times[idx + 1] - times[idx])
        if dt <= 1e-12:
            out[i] = values[idx + 1]
        else:
            alpha = (t - float(times[idx])) / dt
            out[i] = (1.0 - alpha) * values[idx] + alpha * values[idx + 1]
    return out


_CHANNEL_TYPES = {"rotation": "VEC4", "translation": "VEC3", "scale": "VEC3", "weights": "SCALAR"}


def _sample_channel(doc: _GLBDocument, sampler: dict, path: str, query: np.ndarray) -> np.ndarray:
    """Sample glTF TRS or packed morph weights, including Hermite spline tracks."""
    times = _read_accessor(doc, sampler["input"], "SCALAR")
    values = _read_accessor(doc, sampler["output"], _CHANNEL_TYPES[path])
    mode = sampler.get("interpolation", "LINEAR")
    if mode not in ("CUBICSPLINE", "LINEAR", "STEP"):
        raise ValueError(f"Unsupported interpolation {mode!r}")
    blocks = 3 if mode == "CUBICSPLINE" else 1
    keys = values.reshape(len(times), blocks, -1)
    if path != "weights" and keys.shape[2] != _TYPE_COUNTS[_CHANNEL_TYPES[path]]:
        raise ValueError(f"Incorrect number of values for {path} track")
    if path == "rotation" and mode != "CUBICSPLINE":
        return _sample_rotation_track(times, _quat_normalize_batch(keys[:, 0]), mode, query)
    lo = np.clip(times.searchsorted(query, side="right") - 1, 0, len(times) - 1)
    hi = np.minimum(lo + 1, len(times) - 1)
    dt = times[hi] - times[lo]
    u = np.clip((query - times[lo]) / np.where(dt > 0, dt, 1.0), 0.0, 1.0)[:, None]
    if mode == "STEP":
        return keys[lo, 0]
    if mode == "LINEAR":
        return (1 - u) * keys[lo, 0] + u * keys[hi, 0]
    smooth = u * u * (3 - 2 * u)
    result = ((1 - smooth) * keys[lo, 1] + smooth * keys[hi, 1]
              + dt[:, None] * u * (1 - u) * ((1 - u) * keys[lo, 2] - u * keys[hi, 0]))
    return _quat_normalize_batch(result) if path == "rotation" else result


def trim_and_loop_motion(
    source: Path | bytes,
    *,
    start_frame: int = 0,
    end_frame: int | None = None,
    loop_blend_frames: int = 0,
    fps: float = DEFAULT_FPS,
    clip_index: int = 0,
    preserve_root_motion: bool = False,
    store: Any | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
) -> bytes:
    """Trim the selected animation and optionally blend its tail into the first pose."""
    doc = _load_glb(source)
    animations = doc.gltf.get("animations")
    if not animations:
        raise ValueError("GLB contains no animations to trim")
    anim = _select_animation(doc.gltf, clip_index)
    channels = anim.get("channels", [])
    samplers = anim.get("samplers", [])
    if not channels or not samplers:
        raise ValueError("Primary animation has no channels or samplers")

    max_time = 0.0
    for s_idx, smp in enumerate(samplers):
        ts = _read_accessor(doc, int(smp["input"]), expected_type="SCALAR")
        if len(ts):
            max_time = max(max_time, float(ts[-1]))
    if max_time <= 1e-6:
        return _dump_glb(doc)

    t0 = max(0.0, float(start_frame) / fps)
    t1 = max_time if end_frame is None else min(max_time, float(end_frame) / fps)
    if t1 <= t0 + (1.0 / fps):
        raise ValueError(f"Invalid trim range: start_frame={start_frame}, end_frame={end_frame} (max={int(round(max_time * fps))})")

    n_frames = max(2, int(round((t1 - t0) * fps)) + 1)
    query_times = np.linspace(t0, t1, n_frames, dtype=np.float64)
    out_times = query_times - t0
    time_acc = _append_float32_accessor(doc, out_times, "SCALAR")

    b_count = min(max(0, int(loop_blend_frames)), max(0, n_frames // 3))
    new_samplers: list[dict[str, Any]] = []
    new_channels: list[dict[str, Any]] = []

    nodes = doc.gltf["nodes"]
    parents, _, _, _, rest = _build_hierarchy(nodes)
    animated_nodes = {ch["target"]["node"] for ch in channels if isinstance(ch.get("target"), dict) and "node" in ch["target"]}
    resolved = resolve_rig_map(
        doc.gltf,
        candidate_nodes=list(range(len(nodes))),
        preferred_nodes=animated_nodes,
        store=store,
        asset_id=asset_id,
        rig_profile=rig_profile,
        bone_map=bone_map,
        skeleton_standard=skeleton_standard,
        required_slots=("hips",),
    )
    hips: int | None = resolved.slot_map["hips"]
    roots: set[int] = set()
    while hips is not None:
        roots.add(hips)
        hips = parents.get(hips)

    tracks = []
    for ch in channels:
        target = ch.get("target")
        if not isinstance(target, dict) or "node" not in target:
            continue
        path = target.get("path")
        s_idx = int(ch["sampler"])
        if path not in _CHANNEL_TYPES:
            continue
        sampled = _sample_channel(doc, samplers[s_idx], path, query_times)
        basis = None
        if path == "translation" and target["node"] in roots:
            parent = parents.get(target["node"])
            basis = rest[parent][:3, :3] if parent is not None else np.eye(3)
            displacement = basis @ (sampled[-1] - sampled[0])
            if np.linalg.norm(displacement[[0, 2]]) > 0.25:
                preserve_root_motion = True
        tracks.append((target, sampled, basis, samplers[s_idx].get("interpolation")))

    for target, sampled, basis, interpolation in tracks:
        path = target["path"]
        for k in range(b_count):
            u = (k + 1) / b_count
            w = u * u * (3 - 2 * u)
            tail = n_frames - b_count + k
            if path == "rotation":
                sampled[tail] = _quat_slerp(sampled[tail], sampled[0], w)
            elif basis is not None and preserve_root_motion:
                dy = (basis @ (sampled[0] - sampled[tail]))[1]
                sampled[tail] += w * np.linalg.pinv(basis) @ [0, dy, 0]
            elif not preserve_root_motion and path != "weights":
                sampled[tail] += w * (sampled[0] - sampled[tail])
        out_acc = _append_float32_accessor(doc, sampled, _CHANNEL_TYPES[path])
        mode = "STEP" if interpolation == "STEP" else "LINEAR"
        new_samplers.append({"input": time_acc, "output": out_acc, "interpolation": mode})
        new_channels.append({"sampler": len(new_samplers) - 1, "target": target})

    anim["samplers"] = new_samplers
    anim["channels"] = new_channels
    return _dump_glb(doc)


def _mirror_world_delta_quat(dq: np.ndarray) -> np.ndarray:
    """Reflect a world-space rotation delta across the sagittal YZ plane (X -> -X)."""
    out = dq.copy()
    out[..., 1] = -out[..., 1]
    out[..., 2] = -out[..., 2]
    return _quat_normalize_batch(out) if out.ndim == 2 else _quat_normalize(out)


def _mirror_canonical_name(canon: str) -> str:
    if canon.startswith("left_"):
        return "right_" + canon[5:]
    if canon.startswith("right_"):
        return "left_" + canon[6:]
    return canon


def mirror_motion(
    source: Path | bytes,
    *,
    fps: float = DEFAULT_FPS,
    store: Any | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
) -> bytes:
    """Mirror primary humanoid animation left<->right across the sagittal YZ plane in world space."""
    doc = _load_glb(source)
    animations = doc.gltf.get("animations")
    if not animations:
        raise ValueError("GLB contains no animations to mirror")
    anim = animations[0]
    channels = anim.get("channels", [])
    samplers = anim.get("samplers", [])
    if not channels or not samplers:
        raise ValueError("Primary animation has no channels or samplers")

    nodes = doc.gltf.get("nodes", [])
    num_nodes = len(nodes)
    parent_of, local_ts, local_qs, rest_world_qs, rest_world_mats = _build_hierarchy(nodes)

    # Topological order (parents before children).
    topo_order: list[int] = []
    visited: set[int] = set()

    def _visit(idx: int) -> None:
        if idx in visited:
            return
        p = parent_of.get(idx)
        if p is not None:
            _visit(p)
        visited.add(idx)
        topo_order.append(idx)

    for i in range(num_nodes):
        _visit(i)

    # Read existing tracks and build a clean sample time grid.
    rot_tracks: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}
    trans_tracks: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}
    scale_tracks: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}
    max_time = 0.0
    for ch in channels:
        target = ch.get("target")
        if not isinstance(target, dict) or "node" not in target:
            continue
        node_idx = int(target["node"])
        if not (0 <= node_idx < num_nodes):
            continue
        path = target.get("path")
        s_idx = int(ch["sampler"])
        if path == "rotation":
            ts, qs, interp = _read_sampler_track(doc, samplers[s_idx], "VEC4", f"samplers[{s_idx}]")
            rot_tracks[node_idx] = (ts, qs, interp)
        elif path == "translation":
            ts, vs, interp = _read_sampler_track(doc, samplers[s_idx], "VEC3", f"samplers[{s_idx}]")
            trans_tracks[node_idx] = (ts, vs, interp)
        elif path == "scale":
            ts, vs, interp = _read_sampler_track(doc, samplers[s_idx], "VEC3", f"samplers[{s_idx}]")
            scale_tracks[node_idx] = (ts, vs, interp)
        else:
            continue
        if len(ts):
            max_time = max(max_time, float(ts[-1]))

    if max_time <= 1e-6:
        return _dump_glb(doc)

    n_frames = max(2, int(round(max_time * fps)) + 1)
    query_times = np.linspace(0.0, max_time, n_frames, dtype=np.float64)

    # Sample local rotations for every node across frames.
    src_local_qs: list[np.ndarray] = []
    for idx in range(num_nodes):
        if idx in rot_tracks:
            ts, qs, interp = rot_tracks[idx]
            src_local_qs.append(_sample_rotation_track(ts, qs, interp, query_times))
        else:
            src_local_qs.append(np.tile(local_qs[idx], (n_frames, 1)))

    # Compute source world rotations and world deltas relative to rest pose.
    src_world_qs: list[np.ndarray] = [np.empty((n_frames, 4), dtype=np.float64) for _ in range(num_nodes)]
    for idx in topo_order:
        p = parent_of.get(idx)
        if p is None:
            src_world_qs[idx] = src_local_qs[idx]
        else:
            src_world_qs[idx] = _quat_normalize_batch(_quat_mul_batch(src_world_qs[p], src_local_qs[idx]))

    src_world_deltas: list[np.ndarray] = []
    for idx in range(num_nodes):
        rest_inv = np.tile(_quat_conj(rest_world_qs[idx]), (n_frames, 1))
        src_world_deltas.append(_quat_normalize_batch(_quat_mul_batch(src_world_qs[idx], rest_inv)))

    # Build left<->right canonical pairing strictly from resolved rig map.
    animated_nodes = set(rot_tracks.keys()) | set(trans_tracks.keys()) | set(scale_tracks.keys())
    skin_joints = _collect_skin_joints(doc.gltf)
    candidate_nodes = sorted(set(skin_joints) | animated_nodes | set(range(num_nodes)))
    resolved = resolve_rig_map(
        doc.gltf,
        candidate_nodes=candidate_nodes,
        preferred_nodes=animated_nodes,
        store=store,
        asset_id=asset_id,
        rig_profile=rig_profile,
        bone_map=bone_map,
        skeleton_standard=skeleton_standard,
        allow_empty=False,
    )
    canon_map = resolved.slot_map
    node_to_canon = {node_idx: canon for canon, node_idx in canon_map.items()}

    missing_pairs: list[str] = []
    for canon in canon_map:
        if canon.startswith(("left_", "right_")):
            m_canon = _mirror_canonical_name(canon)
            if m_canon not in canon_map:
                missing_pairs.append(m_canon)
    if missing_pairs:
        raise_rig_map_required(asset_id, sorted(set(missing_pairs)))

    mirror_source_of: dict[int, int] = {}
    for idx in range(num_nodes):
        canon = node_to_canon.get(idx)
        if canon is not None:
            m_canon = _mirror_canonical_name(canon)
            mirror_source_of[idx] = canon_map[m_canon] if canon.startswith(("left_", "right_")) else idx
        else:
            mirror_source_of[idx] = idx

    # Reconstruct mirrored world rotations and convert back to local space.
    dst_world_qs: list[np.ndarray] = [np.empty((n_frames, 4), dtype=np.float64) for _ in range(num_nodes)]
    dst_local_qs: dict[int, np.ndarray] = {}
    animated_dst_rot = {
        idx for idx in range(num_nodes)
        if idx in rot_tracks or mirror_source_of[idx] in rot_tracks
    }
    for idx in topo_order:
        src_idx = mirror_source_of[idx]
        if idx in animated_dst_rot:
            mirrored_delta = _mirror_world_delta_quat(src_world_deltas[src_idx])
            rest_rep = np.tile(rest_world_qs[idx], (n_frames, 1))
            dst_world_qs[idx] = _quat_normalize_batch(_quat_mul_batch(mirrored_delta, rest_rep))
            p = parent_of.get(idx)
            if p is None:
                loc = dst_world_qs[idx].copy()
            else:
                p_inv = np.empty_like(dst_world_qs[p])
                p_inv[:, :3] = -dst_world_qs[p][:, :3]
                p_inv[:, 3] = dst_world_qs[p][:, 3]
                loc = _quat_normalize_batch(_quat_mul_batch(p_inv, dst_world_qs[idx]))
            for k in range(1, n_frames):
                if float(np.dot(loc[k], loc[k - 1])) < 0.0:
                    loc[k] = -loc[k]
            dst_local_qs[idx] = loc
        else:
            p = parent_of.get(idx)
            loc_rest = np.tile(local_qs[idx], (n_frames, 1))
            dst_world_qs[idx] = loc_rest if p is None else _quat_normalize_batch(_quat_mul_batch(dst_world_qs[p], loc_rest))

    # Write mirrored channels.
    time_acc = _append_float32_accessor(doc, query_times, "SCALAR")
    new_samplers: list[dict[str, Any]] = []
    new_channels: list[dict[str, Any]] = []

    for idx in sorted(dst_local_qs.keys()):
        out_acc = _append_float32_accessor(doc, dst_local_qs[idx], "VEC4")
        new_samplers.append({"input": time_acc, "output": out_acc, "interpolation": "LINEAR"})
        new_channels.append({"sampler": len(new_samplers) - 1, "target": {"node": idx, "path": "rotation"}})

    # Mirror translations in world space (X -> -X) and map back to parent space.
    animated_dst_trans = {
        idx for idx in range(num_nodes)
        if idx in trans_tracks or mirror_source_of[idx] in trans_tracks
    }
    for idx in sorted(animated_dst_trans):
        src_idx = mirror_source_of[idx]
        if src_idx not in trans_tracks:
            continue
        ts, vs, interp = trans_tracks[src_idx]
        sampled = _sample_vec3_track(ts, vs, interp, query_times)
        local_delta = sampled - local_ts[src_idx]
        src_p = parent_of.get(src_idx)
        dst_p = parent_of.get(idx)
        src_p_rot = rest_world_mats[src_p][:3, :3] if src_p is not None else np.eye(3, dtype=np.float64)
        world_delta = local_delta @ src_p_rot.T
        world_delta[:, 0] = -world_delta[:, 0]
        dst_p_rot = rest_world_mats[dst_p][:3, :3] if dst_p is not None else np.eye(3, dtype=np.float64)
        try:
            dst_p_inv = np.linalg.inv(dst_p_rot)
        except np.linalg.LinAlgError:
            dst_p_inv = dst_p_rot.T
        mirrored_local = local_ts[idx] + (world_delta @ dst_p_inv.T)
        out_acc = _append_float32_accessor(doc, mirrored_local, "VEC3")
        new_samplers.append({"input": time_acc, "output": out_acc, "interpolation": "LINEAR"})
        new_channels.append({"sampler": len(new_samplers) - 1, "target": {"node": idx, "path": "translation"}})

    for idx in sorted(scale_tracks.keys()):
        src_idx = mirror_source_of[idx]
        if src_idx not in scale_tracks:
            continue
        ts, vs, interp = scale_tracks[src_idx]
        sampled = _sample_vec3_track(ts, vs, interp, query_times)
        out_acc = _append_float32_accessor(doc, sampled, "VEC3")
        new_samplers.append({"input": time_acc, "output": out_acc, "interpolation": "LINEAR"})
        new_channels.append({"sampler": len(new_samplers) - 1, "target": {"node": idx, "path": "scale"}})

    anim["name"] = f"{anim.get('name') or 'Motion'}_mirrored"
    anim["samplers"] = new_samplers
    anim["channels"] = new_channels
    return _dump_glb(doc)


def _animation_times(doc: _GLBDocument, anim: dict) -> np.ndarray:
    inputs = {anim["samplers"][ch["sampler"]]["input"] for ch in anim["channels"]}
    if not inputs:
        raise ValueError("Animation has no keyed channels")
    return np.unique(np.concatenate([_read_accessor(doc, idx, "SCALAR") for idx in inputs]))


class _SampledClip:
    """Local tracks are sampled on demand. Only explicitly changed tracks are baked."""

    def __init__(
        self,
        doc: _GLBDocument,
        clip_index: int,
        fps: float,
        limit: int | None = None,
        *,
        store: Any | None = None,
        asset_id: str | None = None,
        rig_profile: dict[str, Any] | None = None,
        bone_map: dict[str, Any] | None = None,
        skeleton_standard: str | None = None,
        required_slots: list[str] | tuple[str, ...] | None = None,
        allow_empty: bool = False,
    ):
        self.doc = doc
        self.anim = _select_animation(doc.gltf, clip_index)
        self.nodes = doc.gltf["nodes"]
        self.asset_id = asset_id
        self.parents, self.local_t, self.local_q, _, self.rest_world = _build_hierarchy(self.nodes)
        animated = {
            ch["target"]["node"]
            for ch in self.anim.get("channels", [])
            if isinstance(ch.get("target"), dict) and "node" in ch["target"]
        }
        resolved = resolve_rig_map(
            doc.gltf,
            candidate_nodes=list(range(len(self.nodes))),
            preferred_nodes=animated,
            store=store,
            asset_id=asset_id,
            rig_profile=rig_profile,
            bone_map=bone_map,
            skeleton_standard=skeleton_standard,
            required_slots=required_slots,
            allow_empty=allow_empty,
        )
        self.resolved_rig = resolved
        self.rig = resolved.slot_map
        self.keys = _animation_times(doc, self.anim)
        self.duration = float(self.keys[-1])
        self.fps = fps
        last_frame = math.floor(self.duration * fps + 0.5)  # half a frame counts up, as `Math.round` does on the stage
        count = last_frame + 1 if limit is None else min(limit, last_frame + 1)
        self.times = np.arange(count, dtype=np.float64) / fps
        if count == last_frame + 1 and self.duration > 0:
            if count == 1:
                self.times = np.array([0.0, self.duration])
            else:
                self.times[-1] = self.duration
        self.channels = {
            (ch["target"]["node"], ch["target"]["path"]): ch for ch in self.anim["channels"]
            if "node" in ch["target"]
        }
        self.tracks: dict[tuple[int, str], np.ndarray] = {}
        self.changed: set[tuple[int, str]] = set()

    @property
    def size(self) -> float:
        return _body_size(self.rest_world, self.rig)

    def seconds(self, frame: int) -> float:
        return min(frame / self.fps, self.duration)

    def track(self, node: int, path: str) -> np.ndarray:
        key = (node, path)
        if key not in self.tracks:
            ch = self.channels.get(key)
            if ch is None:
                trs = _node_local_trs(self.nodes[node])
                rest = trs[("translation", "rotation", "scale").index(path)]
                values = np.broadcast_to(rest, (len(self.times), len(rest)))
            else:
                values = _sample_channel(self.doc, self.anim["samplers"][ch["sampler"]], path, self.times)
            self.tracks[key] = values
        return self.tracks[key]

    def set_track(self, node: int, path: str, values: np.ndarray) -> None:
        self.tracks[node, path] = values
        self.changed.add((node, path))

    def world(self) -> dict[int, np.ndarray]:
        world: dict[int, np.ndarray] = {}

        def visit(node: int) -> np.ndarray:
            if node not in world:
                tracks = [self.track(node, p) for p in ("translation", "rotation", "scale")]
                local = np.stack([_trs_to_mat4(*trs) for trs in zip(*tracks)])
                parent = self.parents.get(node)
                world[node] = local if parent is None else visit(parent) @ local
            return world[node]

        for node in self.rig.values():
            visit(node)
        return world

    def bake(self) -> bytes:
        if self.changed:
            time_acc = _append_float32_accessor(self.doc, self.times, "SCALAR")
            for node, path in sorted(self.changed):
                _ensure_node_trs(self.nodes[node])
                ch = self.channels.get((node, path))
                if ch is None:
                    ch = {"target": {"node": node, "path": path}}
                    self.anim["channels"].append(ch)
                ch["sampler"] = len(self.anim["samplers"])
                self.anim["samplers"].append({
                    "input": time_acc,
                    "output": _append_float32_accessor(self.doc, self.track(node, path), _CHANNEL_TYPES[path]),
                    "interpolation": "LINEAR",
                })
        return _dump_glb(self.doc)


_MASS_GROUPS = (
    (0.50, ("hips", "spine", "chest", "upper_chest")),
    (0.08, ("head",)),
    (0.10, tuple(f"{side}_{part}" for side in ("left", "right") for part in ("upper_arm", "lower_arm", "hand"))),
    (0.32, tuple(f"{side}_{part}" for side in ("left", "right") for part in ("upper_leg", "lower_leg", "foot"))),
)
_EFFECTORS = ("left_hand", "right_hand", "left_foot", "right_foot")


def _positions(clip: _SampledClip, world: dict[int, np.ndarray]) -> dict[str, np.ndarray]:
    pos = {name: world[idx][:, :3, 3].copy() for name, idx in clip.rig.items() if idx in world}
    # On rigs with toe/ball joints, foot ground-contact height is the sole (min of ankle & toes Y)
    for side in ("left", "right"):
        fk = f"{side}_foot"
        tk = f"{side}_toes"
        if fk in pos and tk in pos:
            pos[fk][:, 1] = np.minimum(pos[fk][:, 1], pos[tk][:, 1])
    return pos


def _center_of_mass(positions: dict[str, np.ndarray]) -> np.ndarray:
    centers, masses = [], []
    for mass, names in _MASS_GROUPS:
        group = [positions[name] for name in names if name in positions]
        if group:
            centers.append(np.mean(group, axis=0))
            masses.append(mass)
    if not centers:
        raise ValueError("Clip has no recognizable anatomical joints")
    return np.average(centers, axis=0, weights=masses)


def _spans(mask: np.ndarray):
    edges = np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0, append=0))
    return zip(edges[::2], edges[1::2])  # half-open intervals


def _is_treadmill_locomotion(positions: dict[str, np.ndarray], size: float) -> bool:
    """Detect in-place walk/run cycles where hips stay near origin while feet cycle in XZ."""
    hips = positions.get("hips")
    if hips is None or len(hips) < 2:
        return False
    hips_xz = float(np.ptp(hips[:, 0]) + np.ptp(hips[:, 2]))
    foot_xz = max(
        (float(np.ptp(positions[n][:, 0]) + np.ptp(positions[n][:, 2]))
         for n in ("left_foot", "right_foot") if n in positions),
        default=0.0,
    )
    return hips_xz < 0.18 * size and foot_xz > 0.25 * size


def _detect_contacts(clip: _SampledClip, positions: dict[str, np.ndarray]) -> list[ContactInterval]:
    contacts, size = [], clip.size
    treadmill = _is_treadmill_locomotion(positions, size)
    foot_heights: dict[str, np.ndarray] = {}
    for name in ("left_foot", "right_foot"):
        if name not in positions:
            continue
        foot = positions[name]
        # The ankle joint has a rest height above the sole on many rigs; use toes when present.
        rest_y = float(clip.rest_world[clip.rig[name]][1, 3])
        toe_name = "left_toes" if name == "left_foot" else "right_toes"
        if toe_name in clip.rig:
            rest_y = min(rest_y, float(clip.rest_world[clip.rig[toe_name]][1, 3]))
        floor = min(rest_y, float(np.percentile(foot[:, 1], 10)))
        foot_heights[name] = (foot[:, 1] - floor) / size

    for name in ("left_foot", "right_foot"):
        if name not in positions:
            continue
        foot = positions[name]
        heights = foot_heights[name]
        other_name = "right_foot" if name == "left_foot" else "left_foot"
        other_heights = foot_heights.get(other_name)
        velocity = np.linalg.norm(np.diff(foot[:, [0, 2]], axis=0), axis=1) / np.diff(clip.times) / size
        speed = np.r_[velocity[:1], velocity] if len(velocity) else [0.0]
        active = False
        stance = []
        for idx, (h, v) in enumerate(zip(heights, speed)):
            if treadmill:
                # On an in-place treadmill cycle the planted foot sweeps backward at walking speed,
                # so contact is determined by floor proximity relative to the swing foot.
                other_h = float(other_heights[idx]) if other_heights is not None else 1.0
                if active:
                    active = h <= 0.085 and (h <= other_h + 0.015 or h <= 0.045)
                else:
                    active = h <= 0.045
            else:
                active = h <= (0.08 if active else 0.045) and v <= (0.35 if active else 0.22)
            stance.append(active)
        for start, stop in _spans(np.asarray(stance)):
            contacts.append(ContactInterval(effector=name, startFrame=int(start), endFrame=int(stop - 1)))
    return contacts


def analyze_motion_clip(
    glb_path: Path | bytes,
    *,
    clip_index: int = 0,
    store: Any | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
) -> dict[str, Any]:
    clip = _SampledClip(
        _load_glb(glb_path),
        clip_index,
        DEFAULT_FPS,
        limit=360,
        store=store,
        asset_id=asset_id,
        rig_profile=rig_profile,
        bone_map=bone_map,
        skeleton_standard=skeleton_standard,
        allow_empty=True,
    )
    positions = _positions(clip, clip.world())
    # Without a rig map nothing says which bone is which: the clip itself is still readable, and `needsRigMap` tells the
    # caller why there is no centre of mass, no trajectory and no contact.
    com = _center_of_mass(positions) if clip.rig else np.zeros((0, 3))
    trajectories = {"com": com.tolist()}
    for name in ("hips", *_EFFECTORS):
        trajectories[name] = positions[name].tolist() if name in positions else []
    canonical = {node: name for name, node in clip.rig.items()}
    joint_ids = set(_collect_skin_joints(clip.doc.gltf)) | set(canonical)
    joint_ids.update(node for node, path in clip.channels if path in ("rotation", "translation", "scale"))

    def node_name(i: int) -> str:
        return clip.nodes[i].get("name") or f"Node {i}"

    joints = []
    for node in sorted(joint_ids):
        parent = clip.parents.get(node)
        while parent is not None and parent not in joint_ids:
            parent = clip.parents.get(parent)
        joints.append({"name": node_name(node), "canonical": canonical.get(node),
                       "parent": node_name(parent) if parent is not None else None})
    animations = clip.doc.gltf["animations"]
    frames = np.unique(np.rint(clip.keys * clip.fps).astype(np.int64))
    rig_map_names = {slot: node_name(idx) for slot, idx in clip.rig.items()}
    return {
        "clipIndex": clip_index, "clipCount": len(animations),
        "clipNames": [a.get("name") or f"Clip {i + 1}" for i, a in enumerate(animations)],
        "fps": clip.fps, "frameCount": len(clip.times), "duration": clip.duration,
        "joints": joints, "keyframes": frames[(frames >= 0) & (frames < len(clip.times))].tolist(),
        "trajectories": trajectories, "contacts": [c.model_dump() for c in _detect_contacts(clip, positions)] if clip.rig else [],
        "comGround": com[:, [0, 2]].tolist(),
        "rigMap": rig_map_names,
        "skeletonStandard": clip.resolved_rig.skeleton_standard,
        "needsRigMap": not bool(clip.rig),
    }


def default_motion_document(
    glb_path: Path | bytes,
    asset_id: str,
    clip_index: int,
    fps: float = DEFAULT_FPS,
    *,
    store: Any | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
) -> MotionDocumentModel:
    # Contacts used by the solver cover the complete clip, including beyond the preview window.
    clip = _SampledClip(
        _load_glb(glb_path),
        clip_index,
        fps,
        store=store,
        asset_id=asset_id,
        rig_profile=rig_profile,
        bone_map=bone_map,
        skeleton_standard=skeleton_standard,
        allow_empty=True,
    )
    return MotionDocumentModel(assetId=asset_id, clipIndex=clip_index, fps=fps,
                               contacts=_detect_contacts(clip, _positions(clip, clip.world())))


def _lay_keys(clip: _SampledClip, keys: Sequence[tuple[int, PoseKeyOverride]], loop: bool) -> None:
    """Bakes `keys`, each with its joint, by the rule of `motion_keys`."""
    tracks: dict[tuple[int, str], dict[int, tuple[motion_keys.Mark, list[float]]]] = {}
    for node, key in keys:
        if key.frame >= len(clip.times):
            raise Problem(422, tr("第 {frame} 帧的关键帧在动作结束之后，这段动作只到第 {last} 帧", frame=key.frame, last=len(clip.times) - 1),
                          code="KEY_AFTER_THE_END", extra={"bone": key.bone, "frame": key.frame, "lastFrame": len(clip.times) - 1})
        for path, pose in (("rotation", key.rotation), ("translation", key.translation)):
            if pose is not None:
                tracks.setdefault((node, path), {})[key.frame] = (motion_keys.Mark(key.frame, key.ease, *(key.reach or (None, None))), pose)
    for (node, path), rows in tracks.items():
        marks, poses = zip(*(rows[frame] for frame in sorted(rows)))
        clip.set_track(node, path, motion_keys.laid_on(clip.track(node, path), marks, poses, loop))


def _apply_physics(clip: _SampledClip, doc: MotionDocumentModel) -> None:
    required = ["hips"]
    missing = [s for s in required if s not in clip.rig]
    if not any(s in clip.rig for s in ("spine", "chest", "upper_chest", "head")):
        missing.append("spine")
    for contact in doc.contacts:
        if contact.effector in ("left_foot", "right_foot") and contact.effector not in clip.rig:
            missing.append(contact.effector)
    if missing:
        raise_rig_map_required(clip.asset_id or doc.assetId, missing)

    blend = doc.physicsBlend
    for name in ("spine", "chest", "upper_chest", "head"):
        node = clip.rig.get(name)
        if node is None:
            continue
        if (node, "rotation") not in clip.channels and (node, "rotation") not in clip.changed:
            continue
        source = clip.track(node, "rotation")
        out = source.copy()
        for i in range(1, len(out) - 1):
            out[i] = _quat_slerp(source[i], out[i - 1], 0.22 * blend)
        if not np.allclose(source, out, atol=1e-12, rtol=0):
            clip.set_track(node, "rotation", out)

    hips = clip.rig["hips"]
    world = clip.world()
    positions = _positions(clip, world)
    contacts = doc.contacts
    if "contacts" not in doc.model_fields_set:
        contacts = _detect_contacts(clip, positions)
    correction = np.zeros((len(clip.times), 3))
    stance = np.zeros(len(clip.times), dtype=bool)
    supports = np.zeros(len(clip.times))
    treadmill = _is_treadmill_locomotion(positions, clip.size)
    for contact in contacts:
        if contact.effector not in ("left_foot", "right_foot") or contact.effector not in positions:
            continue
        span = slice(contact.startFrame, contact.endFrame + 1)
        foot = positions[contact.effector][span]
        stance[span] = True
        if not contact.locked or not len(foot):
            continue
        drift = np.zeros_like(foot) if (treadmill and doc.rootMotionMode == "in_place") else (foot[0] - foot)
        floor = float(clip.rest_world[clip.rig[contact.effector]][1, 3])
        toe_key = "left_toes" if contact.effector == "left_foot" else "right_toes"
        if toe_key in clip.rig:
            floor = min(floor, float(clip.rest_world[clip.rig[toe_key]][1, 3]))
        drift[:, 1] = np.maximum(0, floor - foot[:, 1])
        correction[span] += drift
        supports[span] += 1
    correction *= 0.5 / np.maximum(1, supports[:, None])

    com_y, gravity = _center_of_mass(positions)[:, 1], 9.81 * clip.size
    for start, stop in _spans(~stance):
        # A ballistic arc requires both a takeoff support frame before `start`
        # and a landing support frame at `stop`; never hallucinate a jump across
        # an unbounded or contact-free clip.
        if start <= 0 or stop >= len(com_y):
            continue
        left, right = start - 1, stop
        duration = clip.times[right] - clip.times[left]
        if duration <= 0:
            continue
        y0 = com_y[left] + correction[left, 1]
        y1 = com_y[right] + correction[right, 1]
        v0 = (y1 - y0) / duration + 0.5 * gravity * duration
        t = clip.times[start:stop] - clip.times[left]
        correction[start:stop, 1] = y0 + v0 * t - 0.5 * gravity * t**2 - com_y[start:stop]

    parent = clip.parents.get(hips)
    if parent is not None:
        correction = (np.linalg.pinv(world[parent][:, :3, :3]) @ correction[:, :, None])[:, :, 0]
    if np.any(correction):
        clip.set_track(hips, "translation", clip.track(hips, "translation") + blend * correction)

    # Apply analytical 2-bone leg IK + ankle leveling on locked foot contact intervals
    _apply_foot_contact_ik(
        clip,
        contacts,
        blend=blend,
        stabilize_ankle=True,
    )


def apply_motion_document(
    glb_path: Path | bytes,
    doc_payload: dict[str, Any],
    *,
    store: Any | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
    loop: bool = False,
) -> bytes:
    """The clip with its document baked in. Keys have to be on the clip's own skeleton; `loop`: the clip repeats."""
    document = MotionDocumentModel.model_validate(doc_payload)
    eff_asset_id = asset_id or document.assetId
    needs_rig = bool((document.autoPhysics and document.physicsBlend) or document.socketConstraints)
    clip = _SampledClip(
        _load_glb(glb_path),
        document.clipIndex,
        document.fps,
        store=store,
        asset_id=eff_asset_id,
        rig_profile=rig_profile,
        bone_map=bone_map,
        skeleton_standard=skeleton_standard,
        allow_empty=not needs_rig,
    )
    if any(key.body for key in document.overrides):
        raise ValueError("A key set on another body has to be brought onto the clip first (motion_layer.commit)")
    _lay_keys(clip, [(_find_joint_node(clip.doc.gltf, key.bone, clip.anim, rig_map=clip.rig, asset_id=clip.asset_id), key)
                     for key in document.overrides], loop)
    if document.autoPhysics and document.physicsBlend:
        _apply_physics(clip, document)
    if document.socketConstraints:
        rot_tracks: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}
        for node_i, path in clip.channels:
            if path == "rotation":
                rot_tracks[node_i] = (clip.times, clip.track(node_i, "rotation"), "LINEAR")
        for node_i, path in clip.changed:
            if path == "rotation":
                rot_tracks[node_i] = (clip.times, clip.track(node_i, "rotation"), "LINEAR")
        hips_idx = clip.rig.get("hips")
        hips_track = (
            (clip.times, clip.track(hips_idx, "translation"), "LINEAR")
            if hips_idx is not None and ((hips_idx, "translation") in clip.channels or (hips_idx, "translation") in clip.changed)
            else None
        )
        before_ids = {k: v[1].copy() for k, v in rot_tracks.items()}
        _apply_socket_constraints(
            clip.doc.gltf.get("nodes", []),
            clip.parents,
            clip.local_t,
            clip.local_q,
            clip.rig,
            rot_tracks,
            hips_track,
            document.socketConstraints,
            root_node_idx=hips_idx,
        )
        for node_i, (_t, q_arr, _interp) in rot_tracks.items():
            prev = before_ids.get(node_i)
            if prev is None or not np.allclose(prev, q_arr, atol=1e-7):
                clip.set_track(node_i, "rotation", q_arr)
    return clip.bake()


# ---------------------------------------------------------------------------
# Phase 2: Multi-Clip Sequencer, Stylizer & Root-Motion Solver, FPS Resampler
# ---------------------------------------------------------------------------


def _align_quat_hemisphere(qs: np.ndarray) -> np.ndarray:
    out = _quat_normalize_batch(qs).copy()
    for i in range(1, len(out)):
        if float(np.dot(out[i], out[i - 1])) < 0.0:
            out[i] = -out[i]
    return out


def _geodesic_mean_quat(qs: np.ndarray) -> np.ndarray:
    aligned = _align_quat_hemisphere(qs)
    return _quat_normalize(np.mean(aligned, axis=0))


def _scale_quat_deltas(q_ref: np.ndarray, qs: np.ndarray, scale: float) -> np.ndarray:
    """Scale rotation deltas relative to `q_ref` via clamped axis-angle extrapolation."""
    ref = _quat_normalize(q_ref)
    ref_inv = _quat_conj(ref)
    out = np.empty((len(qs), 4), dtype=np.float64)
    max_half = math.pi * 0.46  # cap delta at ~165 deg to prevent wraparound
    for i in range(len(qs)):
        q = _quat_normalize(qs[i])
        if float(np.dot(q, ref)) < 0.0:
            q = -q
        dq = _quat_normalize(_quat_mul(ref_inv, q))
        if dq[3] < 0.0:
            dq = -dq
        w = max(-1.0, min(1.0, float(dq[3])))
        half_ang = math.acos(w)
        sin_half = math.sin(half_ang)
        if sin_half < 1e-7:
            out[i] = ref.copy()
        else:
            axis = dq[:3] / sin_half
            new_half = min(max_half, half_ang * scale)
            s = math.sin(new_half)
            scaled_dq = np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(new_half)], dtype=np.float64)
            out[i] = _quat_normalize(_quat_mul(ref, scaled_dq))
    return _align_quat_hemisphere(out)


def _apply_world_rot_offset_to_node(
    clip: _SampledClip,
    rest_world_qs: list[np.ndarray],
    node_idx: int,
    q_world_delta: np.ndarray,
) -> None:
    qs = clip.track(node_idx, "rotation").copy()
    p_idx = clip.parents.get(node_idx)
    q_p = rest_world_qs[p_idx] if p_idx is not None else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q_local_pre = _quat_normalize(_quat_mul(_quat_mul(_quat_conj(q_p), q_world_delta), q_p))
    pre_batch = np.broadcast_to(q_local_pre, qs.shape)
    updated = _align_quat_hemisphere(_quat_mul_batch(pre_batch, qs))
    clip.set_track(node_idx, "rotation", updated)


class SequencedMotionBytes(GlbBytes):
    """GLB bytes produced by `sequence_motions` with explicit sequencing mode metadata."""

    mode: str
    fingers_dropped: bool
    skeleton_standard: str | None

    def __new__(
        cls,
        data: bytes,
        stem: str = "",
        *,
        mode: str = "lossless",
        fingers_dropped: bool = False,
        skeleton_standard: str | None = None,
    ):
        obj = super().__new__(cls, data, stem)
        obj.mode = mode
        obj.fingers_dropped = fingers_dropped
        obj.skeleton_standard = skeleton_standard
        return obj


def _extract_canonical_tracks(
    glb_path: Path | bytes,
    clip_index: int = 0,
    speed: float = 1.0,
    fps: float = DEFAULT_FPS,
    *,
    store: Any | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Sample a humanoid GLB animation into canonical 17-joint motion_engine space at `fps`."""
    from . import motion_engine

    spd = _parse_speed_param(speed)
    doc = _load_glb(glb_path)
    required_slots = [_ENGINE_JOINT_TO_CANONICAL[j] for j in motion_engine.JOINT_ORDER]
    clip = _SampledClip(
        doc,
        clip_index,
        fps,
        store=store,
        asset_id=asset_id,
        rig_profile=rig_profile,
        bone_map=bone_map,
        skeleton_standard=skeleton_standard,
        required_slots=required_slots,
    )
    parents, local_ts, local_qs, rest_world_qs, rest_world_mats = _build_hierarchy(clip.nodes)

    eff_dur = max(1.0 / fps, clip.duration / spd)
    n_frames = max(2, int(round(eff_dur * fps)) + 1)
    src_query = np.linspace(0.0, clip.duration, n_frames, dtype=np.float64)

    def _sample_node_rot(node_idx: int) -> np.ndarray:
        ch = clip.channels.get((node_idx, "rotation"))
        if ch is None:
            return np.tile(local_qs[node_idx], (n_frames, 1))
        return _sample_channel(doc, clip.anim["samplers"][ch["sampler"]], "rotation", src_query)

    def _node_canon_delta(node_idx: int) -> np.ndarray:
        raw_q = _sample_node_rot(node_idx)
        rest_inv = np.broadcast_to(_quat_conj(local_qs[node_idx]), (n_frames, 4))
        w_q = np.broadcast_to(rest_world_qs[node_idx], (n_frames, 4))
        w_q_inv = np.broadcast_to(_quat_conj(rest_world_qs[node_idx]), (n_frames, 4))
        local_delta = _quat_mul_batch(rest_inv, raw_q)
        return _align_quat_hemisphere(_quat_mul_batch(_quat_mul_batch(w_q, local_delta), w_q_inv))

    quats: dict[str, np.ndarray] = {}
    for j_name in motion_engine.JOINT_ORDER:
        canon = _ENGINE_JOINT_TO_CANONICAL[j_name]
        node_idx = clip.rig[canon]
        q_track = _node_canon_delta(node_idx)
        # Fold upper_chest onto Chest if source rig splits chest into two spine joints
        if canon == "chest" and "upper_chest" in clip.rig:
            uc_track = _node_canon_delta(clip.rig["upper_chest"])
            q_track = _align_quat_hemisphere(_quat_mul_batch(q_track, uc_track))
        quats[j_name] = q_track

    # Extract canonical Hips root translation scaled to canonical 0.89m hip-to-foot height
    hips_idx = clip.rig["hips"]
    roots = np.tile(motion_engine._HIPS_REST, (n_frames, 1))
    ch_t = clip.channels.get((hips_idx, "translation"))
    if ch_t is not None:
        raw_t = _sample_channel(doc, clip.anim["samplers"][ch_t["sampler"]], "translation", src_query)
        p_idx = parents.get(hips_idx)
        p_lin = rest_world_mats[p_idx][:3, :3] if p_idx is not None else np.eye(3, dtype=np.float64)
        world_delta = (p_lin @ (raw_t - local_ts[hips_idx]).T).T

        # Compute height ratio against canonical hip-to-foot height (0.94 - 0.05 = 0.89m)
        foot_indices = [clip.rig["left_foot"], clip.rig["right_foot"]]
        height_ratio = 1.0
        hips_y = float(rest_world_mats[hips_idx][1, 3])
        min_foot_y = min(float(rest_world_mats[fi][1, 3]) for fi in foot_indices)
        span = hips_y - min_foot_y
        if span > 0.05:
            height_ratio = 0.89 / span
        roots = motion_engine._HIPS_REST + world_delta * height_ratio

    return roots, quats


def _try_sequence_matching_skeleton(
    items: list[tuple[Path | bytes, int, float, int]],
    *,
    loop_blend_frames: int,
    name: str,
    rig_specs: list[dict[str, Any]] | None = None,
) -> SequencedMotionBytes | None:
    """Losslessly crossfade clips that share the same full skeleton (e.g. 52-bone rigs)."""
    if not all(abs(float(speed) - 1.0) < 1e-4 for _, _, speed, _ in items):
        return None
    fps = DEFAULT_FPS
    spec0 = (rig_specs[0] if rig_specs and len(rig_specs) > 0 else {}) or {}
    sequence = _SampledClip(_load_glb(items[0][0]), int(items[0][1]), fps, required_slots=("hips",), **spec0)
    hips = (sequence.rig["hips"], "translation")
    if hips not in sequence.channels:
        return None
    tracks = {key: sequence.track(*key).copy() for key in sequence.channels}
    previous_length = len(sequence.times)
    for idx_i, (glb_path, clip_index, _speed, blend_frames) in enumerate(items[1:], start=1):
        spec_i = (rig_specs[idx_i] if rig_specs and len(rig_specs) > idx_i else {}) or {}
        clip = _SampledClip(_load_glb(glb_path), int(clip_index), fps, required_slots=("hips",), **spec_i)
        if clip.nodes != sequence.nodes or clip.channels.keys() != tracks.keys():
            return None
        overlap = min(max(0, int(blend_frames)), previous_length // 3, len(clip.times) // 3)
        u = np.arange(1, overlap + 1) / (overlap + 1)
        weights = u * u * (3.0 - 2.0 * u)
        for key, previous in tracks.items():
            incoming = clip.track(*key)
            if key == hips:
                incoming = incoming.copy()
                incoming[:, [0, 2]] += previous[-1, [0, 2]] - incoming[0, [0, 2]]
            if overlap and key[1] == "rotation":
                previous[-overlap:] = [
                    _quat_slerp(a, b, float(w))
                    for a, b, w in zip(previous[-overlap:], incoming[:overlap], weights)
                ]
            elif overlap:
                previous[-overlap:] += weights[:, None] * (incoming[:overlap] - previous[-overlap:])
            tracks[key] = np.concatenate((previous, incoming[overlap:]))
        previous_length = len(clip.times)
    total_frames = len(tracks[hips])
    if loop_blend_frames > 0 and total_frames > loop_blend_frames + 2:
        b_loop = min(int(loop_blend_frames), total_frames // 3)
        roots = tracks[hips]
        preserve_xz = float(np.linalg.norm(roots[-1, [0, 2]] - roots[0, [0, 2]])) > 0.25
        for k in range(b_loop):
            u = float(k + 1) / float(b_loop)
            w = u * u * (3.0 - 2.0 * u)
            pos = total_frames - b_loop + k
            for key, arr in tracks.items():
                if key[1] == "rotation":
                    arr[pos] = _quat_slerp(arr[pos], arr[0], w)
                elif key == hips and preserve_xz:
                    arr[pos, 1] = (1.0 - w) * arr[pos, 1] + w * arr[0, 1]
                else:
                    arr[pos] = (1.0 - w) * arr[pos] + w * arr[0]
    sequence.times = np.arange(total_frames, dtype=np.float64) / fps
    clean_name = str(name or "Sequenced_Motion").strip() or "Sequenced_Motion"
    sequence.anim["name"] = clean_name
    sequence.anim["samplers"] = []
    for (node, path), track in tracks.items():
        sequence.set_track(node, path, _align_quat_hemisphere(track) if path == "rotation" else track)
    return SequencedMotionBytes(
        sequence.bake(),
        clean_name,
        mode="lossless",
        fingers_dropped=False,
        skeleton_standard=sequence.resolved_rig.skeleton_standard,
    )


def sequence_motions(
    items: list[tuple[Path | bytes, int, float, int]],
    *,
    loop_blend_frames: int = 0,
    name: str = "Sequenced_Motion",
    rig_specs: list[dict[str, Any]] | None = None,
) -> SequencedMotionBytes:
    """Stitch multiple motion clips in sequence with smoothstep SLERP & hip continuity.

    Returns `SequencedMotionBytes` whose `.mode` is `"lossless"` when clips share a skeleton
    or `"proxy"` (with `.fingers_dropped = True`) when clips are normalized through the 17-joint proxy rig.
    """
    from . import motion_engine

    if not items:
        raise ValueError("sequence_motions requires at least one clip item")

    for idx, item in enumerate(items):
        if len(item) != 4:
            raise ValueError(f"Item {idx} must be (glb_path, clip_index, speed, blend_frames)")

    lossless = _try_sequence_matching_skeleton(
        items, loop_blend_frames=loop_blend_frames, name=name, rig_specs=rig_specs
    )
    if lossless is not None:
        return lossless

    fps = DEFAULT_FPS
    out_roots: np.ndarray | None = None
    out_quats: dict[str, np.ndarray] | None = None

    for idx, item in enumerate(items):
        glb_path, clip_index, speed, blend_frames = item
        spec_i = (rig_specs[idx] if rig_specs and len(rig_specs) > idx else {}) or {}
        c_roots, c_quats = _extract_canonical_tracks(glb_path, int(clip_index), float(speed), fps=fps, **spec_i)

        if out_roots is None or out_quats is None:
            out_roots = c_roots.copy()
            out_quats = {j: q.copy() for j, q in c_quats.items()}
            continue

        # Maintain horizontal XZ continuity from end of previous clip
        xz_shift = out_roots[-1, [0, 2]] - c_roots[0, [0, 2]]
        c_roots = c_roots.copy()
        c_roots[:, 0] += xz_shift[0]
        c_roots[:, 2] += xz_shift[1]

        b = min(max(0, int(blend_frames)), len(out_roots) - 1, len(c_roots) - 1)
        if b > 0:
            for k in range(b):
                u = float(k + 1) / float(b + 1)
                w = u * u * (3.0 - 2.0 * u)
                pos = len(out_roots) - b + k
                out_roots[pos] = (1.0 - w) * out_roots[pos] + w * c_roots[k]
                for j in motion_engine.JOINT_ORDER:
                    out_quats[j][pos] = _quat_slerp(out_quats[j][pos], c_quats[j][k], w)
            if b < len(c_roots):
                out_roots = np.concatenate([out_roots, c_roots[b:]], axis=0)
                for j in motion_engine.JOINT_ORDER:
                    out_quats[j] = np.concatenate([out_quats[j], c_quats[j][b:]], axis=0)
        else:
            start_i = 1 if len(c_roots) > 1 else 0
            out_roots = np.concatenate([out_roots, c_roots[start_i:]], axis=0)
            for j in motion_engine.JOINT_ORDER:
                out_quats[j] = np.concatenate([out_quats[j], c_quats[j][start_i:]], axis=0)

    assert out_roots is not None and out_quats is not None
    total_frames = len(out_roots)

    if loop_blend_frames > 0 and total_frames > loop_blend_frames + 2:
        b_loop = min(int(loop_blend_frames), total_frames // 3)
        net_xz = float(np.linalg.norm(out_roots[-1, [0, 2]] - out_roots[0, [0, 2]]))
        preserve_xz = net_xz > 0.25
        for k in range(b_loop):
            u = float(k + 1) / float(b_loop)
            w = u * u * (3.0 - 2.0 * u)
            pos = total_frames - b_loop + k
            for j in motion_engine.JOINT_ORDER:
                out_quats[j][pos] = _quat_slerp(out_quats[j][pos], out_quats[j][0], w)
            if preserve_xz:
                out_roots[pos, 1] = (1.0 - w) * out_roots[pos, 1] + w * out_roots[0, 1]
            else:
                out_roots[pos] = (1.0 - w) * out_roots[pos] + w * out_roots[0]

    for j in motion_engine.JOINT_ORDER:
        out_quats[j] = _align_quat_hemisphere(out_quats[j])

    times = np.arange(total_frames, dtype=np.float64) / fps
    clean_name = str(name or "Sequenced_Motion").strip() or "Sequenced_Motion"
    return SequencedMotionBytes(
        motion_engine._build_glb(clean_name, times, out_roots, out_quats),
        clean_name,
        mode="proxy",
        fingers_dropped=True,
        skeleton_standard="assetstudio_engine",
    )


def stylize_motion(
    glb_path: Path | bytes,
    *,
    speed: float = 1.0,
    amplitude: float = 1.0,
    arm_space: float = 0.0,
    posture: float = 0.0,
    root_motion_mode: str = "in_place",
    clip_index: int = 0,
    store: Any | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
) -> bytes:
    """Apply commercial style modifiers (speed, amplitude, arm space, posture, root motion) to a clip."""
    spd = _parse_speed_param(speed)
    spd = max(0.25, min(3.0, spd))
    amp = float(amplitude)
    if not math.isfinite(amp):
        raise ValueError(f"amplitude must be finite, got {amplitude!r}")
    amp = max(0.3, min(1.8, amp))
    arm_sp = float(arm_space)
    if not math.isfinite(arm_sp):
        raise ValueError(f"arm_space must be finite, got {arm_space!r}")
    arm_sp = max(-0.5, min(1.0, arm_sp))
    post = float(posture)
    if not math.isfinite(post):
        raise ValueError(f"posture must be finite, got {posture!r}")
    post = max(-0.5, min(0.5, post))
    if root_motion_mode not in ("in_place", "root_motion"):
        raise ValueError(f"root_motion_mode must be 'in_place' or 'root_motion', got {root_motion_mode!r}")

    req_slots: list[str] = ["hips"]
    if abs(arm_sp) > 1e-6:
        req_slots.extend(["left_upper_arm", "right_upper_arm"])
    if root_motion_mode == "root_motion":
        req_slots.extend(["left_foot", "right_foot"])

    doc = _load_glb(glb_path)
    clip = _SampledClip(
        doc,
        int(clip_index),
        DEFAULT_FPS,
        store=store,
        asset_id=asset_id,
        rig_profile=rig_profile,
        bone_map=bone_map,
        skeleton_standard=skeleton_standard,
        required_slots=req_slots,
    )
    if abs(post) > 1e-6:
        missing_post: list[str] = []
        if not any(k in clip.rig for k in ("spine", "chest", "upper_chest")):
            missing_post.append("spine")
        if not any(k in clip.rig for k in ("neck", "head")):
            missing_post.append("head")
        if missing_post:
            raise_rig_map_required(asset_id, missing_post)

    _, _, _, rest_world_qs, _ = _build_hierarchy(clip.nodes)

    # 1. Amplitude scaling on animated joint rotations (relative to geodesic mean pose)
    if abs(amp - 1.0) > 1e-6:
        rot_nodes = sorted({node for node, path in clip.channels if path == "rotation"})
        for node_idx in rot_nodes:
            qs = clip.track(node_idx, "rotation")
            q_mean = _geodesic_mean_quat(qs)
            scaled_qs = _scale_quat_deltas(q_mean, qs, amp)
            clip.set_track(node_idx, "rotation", scaled_qs)
        hips_idx = clip.rig["hips"]
        if (hips_idx, "translation") in clip.channels:
            ht = clip.track(hips_idx, "translation").copy()
            y_mean = float(np.mean(ht[:, 1]))
            ht[:, 1] = y_mean + amp * (ht[:, 1] - y_mean)
            clip.set_track(hips_idx, "translation", ht)

    # 2. Arm Space: outward Z-roll offset on upper arms so arms clear bulky armor/robes
    if abs(arm_sp) > 1e-6:
        for canon_name, sign in (("left_upper_arm", 1.0), ("right_upper_arm", -1.0)):
            node_idx = clip.rig[canon_name]
            q_delta = _euler_xyz_deg_to_quat(0.0, 0.0, sign * arm_sp * 22.0)
            _apply_world_rot_offset_to_node(clip, rest_world_qs, node_idx, q_delta)

    # 3. Posture: spine/chest forward pitch (+X) + subtle head counter-pitch + hip crouch
    if abs(post) > 1e-6:
        total_pitch = post * 18.0
        spine_chain = [k for k in ("spine", "chest", "upper_chest") if k in clip.rig]
        per_bone = total_pitch / float(len(spine_chain))
        for b_name in spine_chain:
            q_delta = _euler_xyz_deg_to_quat(per_bone, 0.0, 0.0)
            _apply_world_rot_offset_to_node(clip, rest_world_qs, clip.rig[b_name], q_delta)
        gaze_chain = [k for k in ("neck", "head") if k in clip.rig]
        counter = (-0.55 * total_pitch) / float(len(gaze_chain))
        for b_name in gaze_chain:
            q_delta = _euler_xyz_deg_to_quat(counter, 0.0, 0.0)
            _apply_world_rot_offset_to_node(clip, rest_world_qs, clip.rig[b_name], q_delta)
        hips_idx = clip.rig["hips"]
        ht = clip.track(hips_idx, "translation").copy()
        p_idx = clip.parents.get(hips_idx)
        p_mat = clip.rest_world[p_idx][:3, :3] if p_idx is not None else np.eye(3, dtype=np.float64)
        p_inv = np.linalg.pinv(p_mat)
        crouch_local = p_inv @ np.array([0.0, -post * 0.06, 0.0], dtype=np.float64)
        ht = ht + crouch_local
        clip.set_track(hips_idx, "translation", ht)

    # 4. Root Motion Mode ("in_place" vs "root_motion")
    from . import motion_quality

    hips_idx = clip.rig["hips"]
    world = clip.world()
    positions = _positions(clip, world)
    hips_local = clip.track(hips_idx, "translation").copy()
    p_idx = clip.parents.get(hips_idx)
    p_mat = clip.rest_world[p_idx][:3, :3] if p_idx is not None else np.eye(3, dtype=np.float64)
    p_inv = np.linalg.pinv(p_mat)
    w_hips = (p_mat @ hips_local.T).T

    if root_motion_mode == "in_place":
        if float(np.ptp(w_hips[:, 0]) + np.ptp(w_hips[:, 2])) > 1e-6:
            w_hips[:, 0] = w_hips[0, 0]
            w_hips[:, 2] = w_hips[0, 2]
            clip.set_track(hips_idx, "translation", (p_inv @ w_hips.T).T)
    else:
        net_xz = float(np.linalg.norm(w_hips[-1, [0, 2]] - w_hips[0, [0, 2]]))
        if net_xz <= 0.25 * clip.size and len(clip.times) >= 2:
            n_f = len(clip.times)
            dts = np.maximum(np.diff(clip.times), 1e-4)[:, None]
            hips_xz = positions["hips"][:, [0, 2]]
            # How fast each joint of the feet goes under the hips, and whether it is on the ground for more than an instant.
            speeds, low = [], []
            for key in ("left_foot", "right_foot", "left_toes", "right_toes"):
                if key in clip.rig:
                    place = world[clip.rig[key]][:, :3, 3]
                    down = place[:, 1] < float(clip.rest_world[clip.rig[key]][1, 3]) + motion_quality.NEAR * clip.size
                    held = np.zeros(n_f - 1, bool)
                    for a, b in _spans(down[1:] & down[:-1]):
                        held[a:b] = b - a >= 3
                    speeds.append(-np.diff(place[:, [0, 2]] - hips_xz, axis=0) / dts)
                    low.append(held)
            speeds, low = np.array(speeds), np.array(low)
            grounded = np.flatnonzero(low.any(axis=0))
            if len(grounded):
                # One joint carries the body at a time: of those on the ground, the one that goes with the walk as a whole.
                walk = np.median(speeds[low], axis=0)
                off = np.where(low, np.linalg.norm(speeds - walk, axis=2), np.inf)
                foot = speeds[off.argmin(axis=0), np.arange(n_f - 1)][grounded]
                # The steadiest speed of the body at which that joint does not slide; in the air it carries on.
                body = np.stack([np.interp(np.arange(n_f - 1), grounded, foot[:, k]) for k in (0, 1)], axis=1)
                room = motion_quality.SLIDE / 2 * clip.size
                for _ in range(24 if n_f > 3 else 0):
                    body[1:-1] = 0.25 * body[:-2] + 0.5 * body[1:-1] + 0.25 * body[2:]
                    apart = body[grounded] - foot
                    far = np.linalg.norm(apart, axis=1, keepdims=True)
                    body[grounded] = foot + apart * np.minimum(1.0, room / np.maximum(far, 1e-9))
                steps = np.concatenate([np.zeros((1, 2)), body * dts])
                accum = np.cumsum(steps, axis=0)
                w_hips[:, 0] = w_hips[0, 0] + accum[:, 0]
                w_hips[:, 2] = w_hips[0, 2] + accum[:, 1]
                clip.set_track(hips_idx, "translation", (p_inv @ w_hips.T).T)

    # 5. Speed scaling: divide timestamps for both edited tracks and untouched channels
    if abs(spd - 1.0) > 1e-6:
        clip.times = clip.times / spd
        scaled_inputs: dict[int, int] = {}
        samplers = clip.anim["samplers"]
        # Copy-on-write any untouched channel sampler whose input needs speed scaling
        untouched_sampler_indices = {
            int(ch["sampler"])
            for (node, path), ch in clip.channels.items()
            if (node, path) not in clip.changed
        }
        for s_idx in untouched_sampler_indices:
            smp = samplers[s_idx]
            old_in = int(smp["input"])
            if old_in not in scaled_inputs:
                old_ts = _read_accessor(doc, old_in, expected_type="SCALAR")
                scaled_inputs[old_in] = _append_float32_accessor(doc, old_ts / spd, "SCALAR")
            smp["input"] = scaled_inputs[old_in]

    return clip.bake()


def resample_motion_fps(glb_path: Path, target_fps: float = 30.0, clip_index: int = 0) -> bytes:
    """Cleanly resample every channel of the selected animation clip to `target_fps` (e.g. 30 or 60 FPS)."""
    fps = float(target_fps)
    if not math.isfinite(fps) or fps < 1.0 or fps > 240.0:
        raise ValueError(f"target_fps must be between 1 and 240, got {target_fps!r}")

    doc = _load_glb(glb_path)
    anim = _select_animation(doc.gltf, int(clip_index))
    channels = anim.get("channels", [])
    samplers = anim.get("samplers", [])
    if not channels or not samplers:
        return _dump_glb(doc)

    keys = _animation_times(doc, anim)
    duration = float(keys[-1])
    if duration <= 1e-6:
        return _dump_glb(doc)

    n_frames = max(2, int(round(duration * fps)) + 1)
    query_times = np.linspace(0.0, duration, n_frames, dtype=np.float64)
    time_acc = _append_float32_accessor(doc, query_times, "SCALAR")

    new_samplers: list[dict[str, Any]] = []
    new_channels: list[dict[str, Any]] = []
    for ch in channels:
        target = ch.get("target")
        if not isinstance(target, dict) or "node" not in target:
            continue
        path = target.get("path")
        if path not in _CHANNEL_TYPES:
            continue
        smp = samplers[int(ch["sampler"])]
        sampled = _sample_channel(doc, smp, path, query_times)
        if path == "rotation":
            sampled = _align_quat_hemisphere(sampled)
        out_acc = _append_float32_accessor(doc, sampled, _CHANNEL_TYPES[path])
        mode = "STEP" if smp.get("interpolation") == "STEP" else "LINEAR"
        new_samplers.append({"input": time_acc, "output": out_acc, "interpolation": mode})
        new_channels.append({"sampler": len(new_samplers) - 1, "target": target})

    anim["samplers"] = new_samplers
    anim["channels"] = new_channels
    return _dump_glb(doc)


def clean_motion_clip(
    source: Path | bytes,
    *,
    clip_index: int = 0,
    fps: float = 30.0,
    max_angular_vel_deg_s: float = 720.0,
    smooth_window: int = 5,
    foot_contact_ik: bool = True,
    root_motion_mode: str = "world",
    loop_blend_frames: int = 0,
    store: Any | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Deterministic post-mocap cleaning pipeline: spike filtering, smoothing, foot-contact IK, loop blend.

    Returns ``(cleaned_glb_bytes, report)`` where ``report`` includes ``before`` and ``after``
    kinematic quality evaluations from ``motion_quality.evaluate_glb_kinematics``.
    """
    from . import motion_quality

    if root_motion_mode not in ("world", "in_place", "root_motion"):
        raise ValueError(
            f"root_motion_mode must be 'world', 'in_place', or 'root_motion', got {root_motion_mode!r}"
        )

    rig_kwargs = {
        "store": store,
        "asset_id": asset_id,
        "rig_profile": rig_profile,
        "bone_map": bone_map,
        "skeleton_standard": skeleton_standard,
    }
    req_slots = ["hips", "left_foot", "right_foot"]
    if foot_contact_ik:
        req_slots.extend(["left_upper_leg", "left_lower_leg", "right_upper_leg", "right_lower_leg"])

    before = motion_quality.evaluate_glb_kinematics(_load_glb(source), clip_index=clip_index, fps=fps, **rig_kwargs)

    def attempt(smooth_legs: bool, lock: bool) -> tuple[bytes, dict[str, Any]]:
        clip = _SampledClip(_load_glb(source), clip_index=clip_index, fps=fps, required_slots=req_slots, **rig_kwargs)
        n_frames = len(clip.times)
        spikes_fixed = 0
        legs = {clip.rig[k] for k in ("hips", *(f"{side}_{part}" for side in ("left", "right")
                                                for part in ("upper_leg", "lower_leg", "foot"))) if k in clip.rig}

        if n_frames >= 3:
            dts = np.maximum(np.diff(clip.times), 1e-4)
            for node_idx, path in list(clip.channels):
                if path != "rotation":
                    continue
                qs = _align_quat_hemisphere(clip.track(node_idx, "rotation").copy())
                modified = False
                # 1) A frame that jumps away and back lies further from its neighbours than they from each other. A fast
                # movement passes through it and stays as it is.
                def turn(one: int, other: int) -> float:
                    return math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(qs[one], qs[other]))))))

                for fi in range(1, n_frames - 1):
                    to, on = turn(fi - 1, fi), turn(fi, fi + 1)
                    fast = min(to / float(dts[fi - 1]), on / float(dts[fi])) > max_angular_vel_deg_s
                    if fast and turn(fi - 1, fi + 1) < min(to, on):
                        qs[fi] = _quat_slerp(qs[fi - 1], qs[fi + 1], 0.5)
                        spikes_fixed += 1
                        modified = True
                # 2) Gentle binomial smoothing window when requested
                passes = max(0, (int(smooth_window) - 1) // 2) if smooth_legs or node_idx not in legs else 0
                if passes > 0:
                    sm = qs.copy()
                    for _ in range(passes):
                        nxt = sm.copy()
                        for fi in range(1, n_frames - 1):
                            mid = _quat_slerp(sm[fi - 1], sm[fi + 1], 0.5)
                            nxt[fi] = _quat_slerp(sm[fi], mid, 0.35)
                        sm = nxt
                    qs = _align_quat_hemisphere(sm)
                    modified = True
                if modified:
                    clip.set_track(node_idx, "rotation", qs)

        # 3) Root mode normalization + ground floor clamp + analytical 2-bone foot-contact IK
        contacts_locked = 0
        hips = clip.rig["hips"]
        if n_frames >= 2:
            if root_motion_mode == "in_place" and (hips, "translation") in clip.channels:
                ht = clip.track(hips, "translation").copy()
                ht[:, 0] = ht[0, 0]
                ht[:, 2] = ht[0, 2]
                clip.set_track(hips, "translation", ht)

            world = clip.world()
            positions = _positions(clip, world)
            foot_keys = [k for k in ("left_foot", "right_foot", "left_toes", "right_toes") if k in clip.rig]
            rest_floor = min(float(clip.rest_world[clip.rig[k]][1, 3]) for k in foot_keys)
            min_y = np.min(np.stack([world[clip.rig[k]][:, 1, 3] for k in foot_keys], axis=0), axis=0)
            pen_lift = np.maximum(0.0, rest_floor - min_y)
            if np.any(pen_lift > 1e-4):
                lift_w = np.zeros((n_frames, 3), dtype=np.float64)
                lift_w[:, 1] = pen_lift
                p = clip.parents.get(hips)
                if p is not None:
                    lift_local = (np.linalg.pinv(world[p][:, :3, :3]) @ lift_w[:, :, None])[:, :, 0]
                else:
                    lift_local = lift_w
                clip.set_track(hips, "translation", clip.track(hips, "translation") + lift_local)

            if lock:
                world = clip.world()
                positions = _positions(clip, world)
                detected = _detect_contacts(clip, positions)
                contacts_locked = _apply_foot_contact_ik(
                    clip,
                    detected,
                    blend=1.0,
                    stabilize_ankle=True,
                )

        cleaned = clip.bake()
        if loop_blend_frames > 0:
            cleaned = trim_and_loop_motion(
                cleaned,
                clip_index=clip_index,
                start_frame=0,
                end_frame=None,
                loop_blend_frames=loop_blend_frames,
                preserve_root_motion=(root_motion_mode in ("world", "root_motion")),
                **rig_kwargs,
            )
        return cleaned, {
            "before": before,
            "after": motion_quality.evaluate_glb_kinematics(cleaned, clip_index=clip_index, fps=fps, **rig_kwargs),
            "spikesFixed": spikes_fixed,
            "footContactsLocked": contacts_locked,
            "rootMotionMode": root_motion_mode,
        }

    # Smoothing the legs or locking a foot can make the feet slide more than they did: then the legs stay as they were.
    tried = []
    for smooth_legs, lock in dict.fromkeys(((True, foot_contact_ik), (False, foot_contact_ik), (False, False))):
        tried.append(attempt(smooth_legs, lock))
        if tried[-1][1]["after"]["totalFootSlipMeters"] <= before["totalFootSlipMeters"]:
            return tried[-1]
    return min(tried, key=lambda result: result[1]["after"]["totalFootSlipMeters"])


__all__ = [
    "HAND_POSE_PRESETS",
    "KNOWN_SKELETON_STANDARDS",
    "SKELETON_STANDARD_MAPS",
    "ResolvedRigMap",
    "SequencedMotionBytes",
    "validate_hand_pose",
    "resolve_rig_map",
    "raise_rig_map_required",
    "apply_hand_poses",
    "apply_hand_pose_to_glb",
    "edit_motion",
    "retarget_motion",
    "trim_and_loop_motion",
    "mirror_motion",
    "analyze_motion_clip",
    "apply_motion_document",
    "inspect_target_rig",
    "sequence_motions",
    "stylize_motion",
    "resample_motion_fps",
    "clean_motion_clip",
]
