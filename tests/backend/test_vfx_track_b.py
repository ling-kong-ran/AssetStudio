"""Track B (B1 + B2 + B3) contract, workflow, multi-engine packaging and counterexample tests.

Zero live provider calls or external network dependencies; follows AGENTS.md strictly.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import struct
import time
import zipfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon import (
    media,
    vfx_design,
    vfx_direction,
    vfx_materials,
    vfx_native,
    vfx_surface_native,
    vfx_textures,
)
from core_daemon.publish import bridge_scripts
from core_daemon.store import Problem, Store
from core_daemon.workflow import registry
from core_daemon.workflow.graphs import vfx as vfx_graph
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.vfx_steps import atlas, blocking, distinct, production, sheet, steps, tuning


# ---------------------------------------------------------------------------
# Helpers & synthetic fixtures (isolated test data only)
# ---------------------------------------------------------------------------


def _make_quadrant_png(seed: int, *, noisy: bool = False, size: int = 512) -> bytes:
    """Create a deterministic isolated square material tile on pure black."""
    rng = np.random.default_rng(seed)
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    pad = size // 6
    if noisy:
        arr[pad : size - pad, pad : size - pad] = rng.integers(32, 255, size=(size - 2 * pad, size - 2 * pad, 3), dtype=np.uint8)
    else:
        yy, xx = np.mgrid[0:size, 0:size]
        cx = size * (0.42 + 0.16 * ((seed % 5) / 4.0))
        cy = size * (0.45 + 0.12 * (((seed // 5) % 5) / 4.0))
        rx = size * 0.28
        ry = size * (0.11 if seed % 2 == 0 else 0.24)
        dist = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        mask = dist < 1.0
        base_r = 120 + (seed * 37) % 120
        base_g = 90 + (seed * 53) % 140
        base_b = 100 + (seed * 71) % 130
        arr[mask, 0] = np.clip(base_r * (1.0 - 0.5 * dist[mask]), 30, 255).astype(np.uint8)
        arr[mask, 1] = np.clip(base_g * (1.0 - 0.5 * dist[mask]), 30, 255).astype(np.uint8)
        arr[mask, 2] = np.clip(base_b * (1.0 - 0.5 * dist[mask]), 30, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def _make_sheet_png(seeds=(1, 2, 3, 4), *, noisy: bool = False) -> bytes:
    sheet_img = Image.new("RGB", (1024, 1024))
    for slot, s in zip(vfx_direction.SLOTS, seeds, strict=True):
        with Image.open(io.BytesIO(_make_quadrant_png(s, noisy=noisy, size=512))) as tile:
            sheet_img.paste(tile, atlas.SLOT_BOXES[slot])
    buf = io.BytesIO()
    sheet_img.save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def _base_medium(mode: str, *, start: int = 0, end: int = 24, rig: str | None = None, **extra) -> dict:
    m = {k: v[0] for k, v in vfx_materials.BOUNDS.items()}
    m.update(mode=mode, start=start, end=end, heading=0, reach=0.8, width=0.35, height=0.85, spread=0, x=0.0, z=0.0, bend=0.0, stagger=0.0)
    if rig is not None:
        m["rig"] = rig
    elif mode in vfx_materials.ARTICULATION:
        m["rig"] = vfx_materials.ARTICULATION[mode][0]
    m.update(extra)
    return m


def _surface_graph(layer_specs: list[dict], *, frames: int = 24, event: int = 8, loop: bool = False, atlas_data: dict | None = None) -> dict:
    design = {
        "version": 1,
        "surface": "flow",
        "spatial": True,
        "frames": frames,
        "radius": 2.0,
        "seed": 19,
        "loop": loop,
        "excludeParticles": False,
    }
    if not loop and event >= 0:
        design["event"] = event
    parts = []
    media_list = []
    for spec in layer_specs:
        mode = spec["mode"]
        shape, motion = vfx_materials.MEDIA[mode]
        parts.append(
            vfx_design.part(
                shape,
                "center",
                motion,
                spec.get("count", 1),
                size=1,
                opacity=spec.get("opacity", 0.9),
                tint=spec.get("tint", "#66bbff"),
            )
        )
        m = _base_medium(
            mode,
            start=spec.get("start", 0),
            end=spec.get("end", frames),
            rig=spec.get("rig"),
            **{k: v for k, v in spec.items() if k not in {"id", "name", "mode", "count", "opacity", "tint", "locked", "visible", "start", "end", "rig"}},
        )
        media_list.append(m)
    graph = vfx_design.assemble(design, parts)
    for layer, m, spec in zip(graph["layers"], media_list, layer_specs, strict=True):
        layer["medium"] = m
        layer["name"] = layer["nodes"][0]["name"] = spec["name"]
        layer["locked"] = bool(spec.get("locked", False))
        layer["visible"] = bool(spec.get("visible", True))
        if not loop:
            layer["nodes"][0]["keys"]["opacity"] = vfx_materials.opacity_gate(
                m["start"], m["end"], layer["nodes"][0]["params"]["opacity"]
            )
    if atlas_data is not None:
        graph["materialAtlas"] = atlas_data
    return graph


def _layer(lid: str, name: str, mode: str, *, count: int = 1, locked: bool = False, visible: bool = True, tint: str = "#66bbff", **m_extra) -> dict:
    return {
        "id": lid,
        "name": name,
        "mode": mode,
        "count": count,
        "locked": locked,
        "visible": visible,
        "tint": tint,
        **m_extra,
    }


def _atlas_dict(sheet_png: bytes, *, with_thickness: bool = True) -> dict:
    with Image.open(io.BytesIO(sheet_png)) as img:
        rgb = img.convert("RGB")
    raw = atlas._encode_portable(rgb)
    with Image.open(io.BytesIO(raw)) as enc:
        enc_samples = atlas._samples_from_rgb(enc)
    out = {
        "layout": atlas.VERSION,
        "id": hashlib.sha256(raw).hexdigest(),
        "url": vfx_textures.PNG_DATA_URL + base64.b64encode(raw).decode("ascii"),
        "features": atlas._features(enc_samples),
    }
    if with_thickness:
        out["thickness"] = base64.b64encode(atlas.thickness_field(enc_samples[1])).decode("ascii")
    return out


def _surface_item(layers: list[dict], *, frames: int = 24, event: int = 8, loop: bool = False, with_thickness: bool = True, seeds=(1, 2, 3, 4)) -> dict:
    graph = _surface_graph(
        layers,
        frames=frames,
        event=event,
        loop=loop,
        atlas_data=_atlas_dict(_make_sheet_png(seeds), with_thickness=with_thickness),
    )
    vfx_design.validate(graph)
    return {"id": "probe", "name": "ProbeFX", "kind": "flame", "color": "#66bbff", "graph": graph}


def _parse_exr_rgba16f(raw: bytes) -> tuple[dict, np.ndarray]:
    """Minimal strict OpenEXR 2.0 scanline parser for verifying exr_rgba16f() outputs."""
    magic, version = struct.unpack_from("<II", raw, 0)
    assert magic == 20000630 and version == 2
    pos = 8
    attrs: dict[str, tuple[str, bytes]] = {}
    while raw[pos] != 0:
        end_name = raw.index(0, pos)
        name = raw[pos:end_name].decode("ascii")
        pos = end_name + 1
        end_type = raw.index(0, pos)
        kind = raw[pos:end_type].decode("ascii")
        pos = end_type + 1
        (size,) = struct.unpack_from("<i", raw, pos)
        pos += 4
        attrs[name] = (kind, raw[pos : pos + size])
        pos += size
    pos += 1  # header terminator
    x0, y0, x1, y1 = struct.unpack("<iiii", attrs["dataWindow"][1])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    offsets = struct.unpack_from("<" + "Q" * h, raw, pos)
    out = np.zeros((h, w, 4), dtype="<f2")
    for y in range(h):
        off = offsets[y]
        sy, sz = struct.unpack_from("<ii", raw, off)
        assert sy == y and sz == w * 8
        planes = np.frombuffer(raw, dtype="<f2", count=4 * w, offset=off + 8).reshape(4, w)
        # Alphabetical A, B, G, R -> RGBA
        out[y, :, 3] = planes[0]
        out[y, :, 2] = planes[1]
        out[y, :, 1] = planes[2]
        out[y, :, 0] = planes[3]
    return attrs, out


class _DummyCtx:
    def __init__(self, root: Path):
        self.root = root
        self.run_id = "test-run"
        self._dir_idx = 0
        self.logs: list[str] = []
        self._once: dict[str, dict] = {}

        class _Records:
            def __init__(self, outer):
                self._outer = outer

            def once_get(self, run_id, key):
                return self._outer._once.get(f"{run_id}:{key}")

            def once_done(self, run_id, key, value):
                self._outer._once[f"{run_id}:{key}"] = {"state": "done", "value": value}

        self.records = _Records(self)

    def new_dir(self) -> Path:
        self._dir_idx += 1
        d = self.root / f"out_{self._dir_idx}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def log(self, msg: str) -> None:
        self.logs.append(msg)


# ---------------------------------------------------------------------------
# B1: Unreal materialAtlas native export, HLSL translation, EXR, importers
# ---------------------------------------------------------------------------


def test_b1_unreal_hlsl_translation_and_vertex_snippet_contract():
    ps = vfx_surface_native.unreal_shader()
    vs = vfx_surface_native.unreal_vertex_shader()
    code = re.sub(r"//.*", "", ps)

    assert ps.count("struct FAssetStudioSurface") == 1
    assert ps.count("{") == ps.count("}")
    for forbidden in ("texture2D(", "textureLod(", "mat2(", "dFdx(", "dFdy(", "gl_FragColor", "discard", "localSection("):
        assert forbidden not in code, f"Untranslated GLSL construct: {forbidden}"
    for reserved in ("vec2", "vec3", "vec4", "mix", "fract", "atan", "point", "line", "half", "sample", "noise", "hash"):
        assert re.search(r"\b" + reserved + r"\b", code) is None, f"HLSL reserved/GLSL token leaked: {reserved}"

    assert "Atlas.SampleLevel(AtlasSampler,S.flipUV(" in code
    assert "Atlas.Sample(AtlasSampler,S.flipUV(" in code
    assert "1.0-uv.y" in code
    assert code.count("ThicknessMap.SampleLevel(ThicknessMapSampler,") == 6
    assert code.count("ddx(") == 10 and code.count("(-ddy(") == 10
    assert "marchSteps" in code and "UseNiagaraClock" in code
    assert "return float4(color * Tint.rgb, a * Tint.a);" in code

    assert "Positions.SampleLevel(PositionsSampler" in vs
    assert "States.SampleLevel(StatesSampler" in vs
    assert "AttrXY" in vs and "AttrZW" in vs
    assert "float3(-pos.z, pos.x, pos.y)" in vs
    assert "UseNiagaraClock" in vs


def test_b1_exr_rgba16f_roundtrip_preserves_alpha_and_negatives():
    rng = np.random.default_rng(123)
    src = rng.uniform(-12.5, 12.5, size=(7, 11, 4)).astype("<f2")
    src[0, 0] = np.array([-3.25, 0.0, 4.5, 0.125], dtype="<f2")
    src[-1, -1] = np.array([1.0, -2.0, 3.0, 0.875], dtype="<f2")
    raw = vfx_surface_native.exr_rgba16f(src)
    attrs, decoded = _parse_exr_rgba16f(raw)
    assert attrs["compression"][1] == b"\x00"
    assert attrs["lineOrder"][1] == b"\x00"
    np.testing.assert_array_equal(decoded, src)


def test_b1_material_atlas_routes_to_unreal_surface_package():
    item = _surface_item(
        [
            _layer(
                "form0",
                "core",
                "apparition",
                rig="spirit",
                follow={"axis": 0, "delay": 0.12, "sweep": 0.3, "roll": 0.2},
            ),
            _layer("form1", "mist", "vapor", count=2, start=2, end=24),
            _layer("form2", "sparks", "spark", rig="dust", count=4, start=6, end=20),
        ]
    )
    archive_bytes = vfx_native.package(item, "unreal")
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as pack:
        assert pack.testzip() is None
        files = {name.partition("/")[2] or name: pack.read(name) for name in pack.namelist()}

    manifest = json.loads(files["manifest.json"])
    assert manifest["target"] == "unreal" and manifest["surface"] == "atlas"
    motion = json.loads(files["motion.json"])
    assert motion["fps"] == 30 and motion["frames"] == 24 and motion["event"] == 8
    assert [l["lodTier"] for l in motion["layers"]] == [0, 1, 2]

    # Verify raw bottom-up thickness.png matches base64 thickness exactly.
    assert "thickness.png" in files
    with Image.open(io.BytesIO(files["thickness.png"])) as timg:
        assert timg.size == (128, 128) and timg.mode == "L"
        assert timg.tobytes() == base64.b64decode(item["graph"]["materialAtlas"]["thickness"])

    # Verify per-layer .bytes and RGBA16F EXRs roundtrip exact float16 values.
    for layer in motion["layers"]:
        lid = layer["id"]
        assert f"{lid}.bytes" in files
        _, pos_exr = _parse_exr_rgba16f(files[f"{lid}_pos.exr"])
        _, st_exr = _parse_exr_rgba16f(files[f"{lid}_state.exr"])
        assert pos_exr.shape == (layer["h"], layer["w"], 4)
        assert st_exr.shape == (layer["h"], layer["w"], 4)
        assert np.isfinite(pos_exr).all() and np.isfinite(st_exr).all()

    # Importers & shaders & single-plugin C++ sources
    assert "VS_Surface.hlsl" in files and "Surface.hlsl" in files
    compile(files["import_effect.py"], "import_effect.py", "exec")
    compile(files["import_niagara.py"], "import_niagara.py", "exec")
    imp_fx = files["import_effect.py"].decode("utf8")
    imp_nia = files["import_niagara.py"].decode("utf8")
    assert "AssetStudioSurfaceEffect" in imp_fx and "DA_SurfaceClip" in imp_fx
    assert "MaterialInstanceConstant" in imp_fx and "MATUSAGE_NIAGARA_MESH_PARTICLES" in imp_fx
    assert "compression_none" in imp_fx and "NiagaraMeshRendererProperties" in imp_nia and "NS_Effect" in imp_nia
    for rel in (
        "Plugins/AssetStudioVFX/AssetStudioVFX.uplugin",
        "Plugins/AssetStudioVFX/Source/AssetStudioVFX/Public/AssetStudioEffect.h",
        "Plugins/AssetStudioVFX/Source/AssetStudioVFX/Private/AssetStudioEffect.cpp",
        "Plugins/AssetStudioVFX/Source/AssetStudioVFX/Public/AssetStudioSurfaceEffect.h",
        "Plugins/AssetStudioVFX/Source/AssetStudioVFX/Private/AssetStudioSurfaceEffect.cpp",
    ):
        assert rel in files


# ---------------------------------------------------------------------------
# B2: Single-slot 2x2 materialAtlas redraw & partial invalidation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("noisy", [False, True])
def test_b2_single_slot_redraw_preserves_other_three_slots_bit_exact(tmp_path, monkeypatch, noisy):
    ctx = _DummyCtx(tmp_path)
    sheet_path = tmp_path / "initial.png"
    sheet_path.write_bytes(_make_sheet_png((11, 12, 13, 14), noisy=noisy))
    tile_path = tmp_path / "new_vapor.png"
    tile_path.write_bytes(_make_quadrant_png(99, noisy=noisy, size=512))

    calls: list[tuple[str, str]] = []

    def fake_origin(ctx_, channel, prompt, refs, task):
        calls.append((task, prompt))
        return {"path": str(sheet_path if task.startswith("atlas:") else tile_path), "source": channel}

    monkeypatch.setattr(atlas, "_origin", fake_origin)
    graph = _surface_graph(
        [
            _layer("form0", "core", "apparition", rig="spirit", follow={"axis": 0, "delay": 0.12, "sweep": 0.3, "roll": 0.2}),
            _layer("form1", "mist", "vapor", count=2),
        ]
    )
    state = {
        "mediaChannel": "google_flow",
        "graph": graph,
        "plan": {"materials": {s: f"desc_{s}" for s in vfx_direction.SLOTS}},
    }

    art0, src0 = atlas.prepare(ctx, state)
    assert len(calls) == 1
    assert len(art0["url"]) <= 1_500_000
    before_hashes = atlas.slot_hashes_from_url(art0["url"])
    assert before_hashes == src0["slotIds"]

    state["graph"]["materialAtlas"] = art0
    state["textures"] = {"atlas": src0}
    vfx_design.validate(state["graph"])

    # Redraw ONLY 'vapor' -> exactly 1 slot media call, other 3 slots 100% bit-for-bit identical!
    art1, src1 = atlas.prepare_slots(ctx, state, {"vapor": "luminous emerald vapor wisps"})
    assert len(calls) == 2
    assert calls[1][0].startswith("atlas-slot:vapor:")
    assert len(art1["url"]) <= 1_500_000
    after_hashes = atlas.slot_hashes_from_url(art1["url"])
    assert after_hashes == src1["slotIds"]
    assert after_hashes["vapor"] != before_hashes["vapor"]
    for untouched in ("ground", "mantle", "wake"):
        assert after_hashes[untouched] == before_hashes[untouched], f"Slot {untouched} mutated (noisy={noisy})!"

    state["graph"]["materialAtlas"] = art1
    vfx_design.validate(state["graph"])

    # Re-running with the identical slot request hits idempotent cache: zero duplicate media calls!
    art1_repeat, _ = atlas.prepare_slots(ctx, state, {"vapor": "luminous emerald vapor wisps"})
    assert len(calls) == 2
    assert art1_repeat["id"] == art1["id"]


def test_b2_partial_invalidation_ground_mantle_wake_vapor(tmp_path, monkeypatch):
    ctx = _DummyCtx(tmp_path)
    item = _surface_item(
        [
            _layer("form0", "ground_base", "print"),
            _layer(
                "form1",
                "spirit_body",
                "apparition",
                rig="spirit",
                follow={"axis": 0, "delay": 0.12, "sweep": 0.3, "roll": 0.2},
            ),
            _layer("form2", "root_child", "crest", bind={"relation": "root", "source": "form0"}, x=0.25, z=0.05),
            _layer("form3", "arc_wake", "wake"),
            _layer("form4", "mist_tail", "vapor"),
        ],
        with_thickness=True,
    )
    old_atlas = deepcopy(item["graph"]["materialAtlas"])
    state = {
        "mediaChannel": "local",
        "graph": deepcopy(item["graph"]),
        "plan": {"materials": {s: f"desc_{s}" for s in vfx_direction.SLOTS}},
        "textures": {"atlas": {"materials": {s: f"desc_{s}" for s in vfx_direction.SLOTS}}},
    }

    thickness_calls = []
    real_thickness = atlas.thickness_field

    def spy_thickness(pixels):
        thickness_calls.append(1)
        return real_thickness(pixels)

    monkeypatch.setattr(atlas, "thickness_field", spy_thickness)

    # 1. Redraw 'wake': features, thickness, and layer coords must stay untouched; thickness_field NOT called!
    art_wake, _ = atlas.prepare_slots(ctx, state, {"wake": "new wake"}, local_images={"wake": _make_quadrant_png(77)})
    assert not thickness_calls
    assert art_wake["features"] == old_atlas["features"]
    assert art_wake["thickness"] == old_atlas["thickness"]

    # 2. Redraw 'ground': ONLY angle/elongation may change; mouth & thickness stay identical; thickness_field NOT called!
    # Paint a strongly anisotropic diagonal bar in ground.
    diag = np.zeros((512, 512, 3), dtype=np.uint8)
    for k in range(80, 430):
        diag[max(0, k - 14) : min(512, k + 14), max(0, k - 14) : min(512, k + 14)] = (240, 160, 80)
    buf = io.BytesIO()
    Image.fromarray(diag, mode="RGB").save(buf, format="PNG")
    art_ground, _ = atlas.prepare_slots(ctx, state, {"ground": "diagonal fissure"}, local_images={"ground": buf.getvalue()})
    assert not thickness_calls
    assert art_ground["features"]["mouth"] == old_atlas["features"]["mouth"]
    assert art_ground["thickness"] == old_atlas["thickness"]
    assert art_ground["features"]["elongation"] > 0.5

    # 3. Redraw 'mantle': ONLY mouth & thickness recompute; angle & elongation stay identical!
    shifted = np.zeros((512, 512, 3), dtype=np.uint8)
    shifted[120:490, 320:440] = (90, 210, 250)
    buf2 = io.BytesIO()
    Image.fromarray(shifted, mode="RGB").save(buf2, format="PNG")
    art_mantle, _ = atlas.prepare_slots(ctx, state, {"mantle": "offset pillar"}, local_images={"mantle": buf2.getvalue()})
    assert len(thickness_calls) == 1
    assert art_mantle["features"]["angle"] == old_atlas["features"]["angle"]
    assert art_mantle["features"]["elongation"] == old_atlas["features"]["elongation"]
    assert art_mantle["features"]["mouth"] != old_atlas["features"]["mouth"]
    assert art_mantle["thickness"] != old_atlas["thickness"]


def test_b2_slot_consumers_purely_structural_and_locked_slot_guard_counterexample(tmp_path, monkeypatch):
    # Counterexample: misleading layer names MUST NOT influence slot_consumers or lock checks!
    g1 = _surface_graph(
        [
            _layer("form0", "vapor_mantle_wake_fake_name", "print", locked=True),
            _layer("form1", "ground_only_fake_name", "wake", locked=False),
        ],
        atlas_data=_atlas_dict(_make_sheet_png()),
    )
    g2 = deepcopy(g1)
    g2["layers"][0]["name"] = "completely_unrelated_alpha"
    g2["layers"][1]["name"] = "completely_unrelated_beta"
    assert atlas.slot_consumers(g1) == atlas.slot_consumers(g2) == {
        "ground": ["form0"],
        "mantle": [],
        "wake": ["form1"],
        "vapor": [],
    }

    # Media provider must NEVER be called when a locked layer consumes the requested slot!
    media_called = []
    monkeypatch.setattr(atlas, "_origin", lambda *a, **kw: media_called.append(a))
    ctx = _DummyCtx(tmp_path)
    state = {"mediaChannel": "google_flow", "graph": g1, "plan": {"materials": {s: s for s in vfx_direction.SLOTS}}}

    with pytest.raises(Problem) as err:
        atlas.prepare_slots(ctx, state, {"ground": "new ground crack"})
    assert err.value.status == 422 and err.value.code == "VFX_SLOT_LOCKED"
    assert not media_called

    # Unlocked slot 'wake' succeeds even though 'form0' (consuming 'ground') is locked!
    art_ok, _ = atlas.prepare_slots(ctx, state, {"wake": "bright wake ribbon"}, local_images={"wake": _make_quadrant_png(42)})
    assert art_ok["id"] != g1["materialAtlas"]["id"]
    assert not media_called


def test_b2_workflow_runtime_single_slot_redraw_from_textures_and_confirm(tmp_path, monkeypatch):
    store = Store(tmp_path / "catalog")
    sheet_path = tmp_path / "sheet.png"
    sheet_path.write_bytes(_make_sheet_png((1, 2, 3, 4)))
    vapor_path = tmp_path / "vapor2.png"
    vapor_path.write_bytes(_make_quadrant_png(55))
    wake_path = tmp_path / "wake2.png"
    wake_path.write_bytes(_make_quadrant_png(88))

    media_calls: list[str] = []

    def fake_origin(ctx_, channel, prompt, refs, task):
        media_calls.append(task)
        if task.startswith("atlas:"):
            return {"path": str(sheet_path), "source": channel}
        if task.startswith("atlas-slot:vapor:"):
            return {"path": str(vapor_path), "source": channel}
        if task.startswith("atlas-slot:wake:"):
            return {"path": str(wake_path), "source": channel}
        raise AssertionError(f"Unexpected media task: {task}")

    def fake_plan(*args, **kwargs):
        graph = _surface_graph(
            [
                _layer("form0", "core", "print"),
                _layer("form1", "arc", "wake"),
                _layer("form2", "mist", "vapor"),
            ]
        )
        return {
            "graph": graph,
            "planner": "fixture",
            "notices": [],
            "name": "SlotTest",
            "kind": "flame",
            "color": "#44aaff",
            "category": "战斗特效",
            "materials": {s: f"init_{s}" for s in vfx_direction.SLOTS},
        }

    def fake_blockout(folder, graph, color):
        for nm in ("layout", "layoutTop"):
            (folder / (nm + ".webp")).write_text(nm, encoding="ascii")
        return {"layout": str(folder / "layout.webp"), "layoutTop": str(folder / "layoutTop.webp"), "frames": [0, 8, 23]}

    def fake_preview(ctx_, graph, color):
        d = ctx_.new_dir()
        paths = {}
        for nm in ("sheetPath", "anglesPath", "heroPath", "motionPath"):
            p = d / (nm + ".png")
            p.write_text(nm, encoding="ascii")
            paths[nm] = str(p)
        return {
            **paths,
            "render": "studio-webgl",
            "frames": [0, 8, 23],
            "technical": {
                "axes": dict.fromkeys(["coverage", "framing", "motion", "contrast", "lifecycle", "budget"], 5),
                "points": 30,
                "issues": [],
                "calls": 3,
                "blocked": False,
            },
        }

    monkeypatch.setattr(media, "image_route", lambda *a, **kw: "google_flow")
    monkeypatch.setattr(atlas, "_origin", fake_origin)
    monkeypatch.setattr(steps, "_plan", fake_plan)
    monkeypatch.setattr(blocking, "_save", fake_blockout)
    monkeypatch.setattr(sheet, "capture", fake_preview)
    monkeypatch.setattr(steps, "_bake_once", lambda *a: {"assetId": "baked-b2", "glbPath": "mock.glb"})

    registry.register(vfx_graph.DEFINITION)
    rt = WorkflowRuntime.for_store(store)
    try:
        run_id = rt.start("vfx", {"prompt": "test slot redraw"}, policy={"mode": "every", "maxRework": 2})["run_id"]
        seen_nodes: list[str] = []
        textures_stops = 0
        confirm_stops = 0
        hashes_after_initial = None
        hashes_after_vapor = None

        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            run = rt.records.run(run_id)
            if run["status"] in ("completed", "failed", "cancelled"):
                break
            pending = rt.records.pending_interrupts(run_id)
            if not pending:
                time.sleep(0.03)
                continue
            item = pending[0]
            payload = item["payload"]
            node = payload["nodeId"]
            seen_nodes.append(node)
            if node == "textures":
                textures_stops += 1
                assert len(payload["items"]) == 4
                assert {i["id"] for i in payload["items"]} == set(vfx_direction.SLOTS)
                assert "revise" in {o["action"] for o in payload["options"]}
                st = rt._graph("vfx", "main").get_state(rt._config(run_id)).values
                if textures_stops == 1:
                    hashes_after_initial = atlas.slot_hashes_from_url(st["graph"]["materialAtlas"]["url"])
                    decision = {
                        "action": "revise",
                        "itemDecisions": [{"id": "vapor", "accept": False, "note": "soft teal vapor clouds"}],
                    }
                elif textures_stops == 2:
                    hashes_after_vapor = atlas.slot_hashes_from_url(st["graph"]["materialAtlas"]["url"])
                    assert hashes_after_vapor["vapor"] != hashes_after_initial["vapor"]
                    for s in ("ground", "mantle", "wake"):
                        assert hashes_after_vapor[s] == hashes_after_initial[s]
                    decision = {"action": "approve"}
                else:
                    decision = {"action": "approve"}
            elif node == "confirm":
                confirm_stops += 1
                assert "atlasSlots" in payload["data"]
                if confirm_stops == 1:
                    st = rt._graph("vfx", "main").get_state(rt._config(run_id)).values
                    assert st["materialReport"]["invalidatedSlots"] == ["vapor"]
                    assert st["composition"]["invalidatedSlots"] == ["vapor"]
                    assert "form2" in st["composition"]["modifiedLayers"]
                    # Redraw 'wake' directly from confirm -> routes confirm -> textures!
                    decision = {"action": "revise", "formValues": {"atlasSlots": {"wake": "crisp electric wake"}}}
                elif confirm_stops == 2:
                    st = rt._graph("vfx", "main").get_state(rt._config(run_id)).values
                    hashes_after_wake = atlas.slot_hashes_from_url(st["graph"]["materialAtlas"]["url"])
                    assert hashes_after_wake["wake"] != hashes_after_vapor["wake"]
                    for s in ("ground", "mantle", "vapor"):
                        assert hashes_after_wake[s] == hashes_after_vapor[s]
                    assert st["composition"]["invalidatedSlots"] == ["wake"]
                    assert "form1" in st["composition"]["modifiedLayers"]
                    # Now a local numeric edit must NOT call media and must clear invalidatedSlots!
                    decision = {"action": "revise", "formValues": {"layers": {"form2": {"opacity": 0.55}}}}
                else:
                    st = rt._graph("vfx", "main").get_state(rt._config(run_id)).values
                    assert st["composition"]["invalidatedSlots"] == []
                    decision = {"action": "approve"}
            else:
                decision = {"action": "approve"}
            rt.resume(run_id, {"interruptId": item["interrupt_id"], **decision}, "in_app")
        run = rt.records.run(run_id)
        assert run["status"] == "completed", run.get("error")
        assert len(media_calls) == 3  # 1 initial 2x2 + 1 vapor slot + 1 wake slot (0 redundant calls)
        assert media_calls[0].startswith("atlas:")
        assert media_calls[1].startswith("atlas-slot:vapor:")
        assert media_calls[2].startswith("atlas-slot:wake:")
        # design & blockout ran ONLY ONCE (never re-run on slot redraw!)
        events = rt.records.timing_events(run_id)[1]
        assert sum(1 for e in events if e["kind"] == "node_start" and e["node_id"] == "design") == 1
        assert sum(1 for e in events if e["kind"] == "node_start" and e["node_id"] == "blockout") == 1
        assert sum(1 for e in events if e["kind"] == "node_start" and e["node_id"] == "textures") == 3
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# B3: Unified runtime gameplay API, LOD trimming, 5 distinct mechanisms
# ---------------------------------------------------------------------------


def test_b3_lod_tier_assignment_and_never_invisible_invariant():
    # Counterexample 1: effect with ONLY particle layers promotes them to tier 0 so Low quality is never invisible.
    only_particles = _surface_item(
        [
            _layer("form0", "debris", "spark", rig="dust", count=4),
            _layer("form1", "bits", "scatter", count=3),
        ],
        with_thickness=False,
    )
    data_p, _, _ = vfx_surface_native._animation(only_particles)
    assert all(layer["lodTier"] == 0 for layer in data_p["layers"])

    # Counterexample 2: renaming layers does NOT alter lodTier.
    mixed = _surface_item(
        [
            _layer("form0", "tiny_spark_name", "fault", rig="split"),
            _layer("form1", "main_boss_name", "vapor", count=2),
            _layer("form2", "hero_core_name", "spark", rig="dust", count=5),
        ],
        with_thickness=False,
    )
    renamed = deepcopy(mixed)
    for i, layer in enumerate(renamed["graph"]["layers"]):
        layer["name"] = f"renamed_{i}"
    d1, _, _ = vfx_surface_native._animation(mixed)
    d2, _, _ = vfx_surface_native._animation(renamed)
    assert [l["lodTier"] for l in d1["layers"]] == [0, 1, 2]
    assert [l["lodTier"] for l in d2["layers"]] == [0, 1, 2]


def test_b3_five_distinct_mechanisms_package_across_godot_unity_unreal():
    # 5 maximally distinct mechanisms: slash, fissure, surge/fluid, persistent seal area, countdown/apparition.
    mechanisms = [
        ("directional_slash", _surface_item([
            _layer("form0", "blade", "cut", rig="cleave", start=2, end=18),
            _layer("form1", "wake", "wake", start=4, end=22),
            _layer("form2", "sparks", "spark", rig="dust", count=4, start=6, end=20),
        ], event=8, loop=False, with_thickness=False)),
        ("propagating_fissure", _surface_item([
            _layer("form0", "rupture", "fault", rig="split", front={"travel": 0.35, "uplift": 0.6, "heat": 0.25}, start=0, end=24),
            _layer("form1", "chunks", "spall", count=5, start=4, end=22, bind={"relation": "surface", "source": "form0"}),
            _layer("form2", "smoke", "vapor", count=2, start=6, end=24),
        ], event=6, loop=False, with_thickness=False)),
        ("fluid_surge", _surface_item([
            _layer("form0", "jet", "surge", start=0, end=24),
            _layer("form1", "crest", "crest", start=2, end=22),
            _layer("form2", "spray", "vapor", count=2, start=4, end=24),
        ], event=7, loop=False, with_thickness=False)),
        ("persistent_area", _surface_item([
            _layer("form0", "ward", "seal", rig="ward", start=0, end=24),
            _layer("form1", "ground", "print", start=0, end=24),
            _layer("form2", "mist", "vapor", count=2, start=0, end=24),
        ], loop=True, with_thickness=False)),
        ("countdown_apparition", _surface_item([
            _layer("form0", "telegraph", "draw", start=0, end=10),
            _layer("form1", "entity", "apparition", rig="wings", start=8, end=24, follow={"axis": 0, "delay": 0.14, "sweep": 0.3, "roll": 0.15}),
            _layer("form2", "embers", "spark", rig="feather", count=4, start=10, end=24),
        ], event=10, loop=False, with_thickness=True)),
    ]

    # 100% mechanism deduplication (no homogenized apparition shells).
    sigs = [distinct.mechanism(item["graph"]) for _, item in mechanisms]
    assert len(set(sigs)) == 5, sigs

    for name, item in mechanisms:
        for target in ("godot", "unity", "unreal"):
            blob = vfx_native.package(item, target)
            with zipfile.ZipFile(io.BytesIO(blob)) as pack:
                assert pack.testzip() is None, (name, target)
                names = {n.partition("/")[2] or n for n in pack.namelist()}
                manifest = json.loads(pack.read(next(n for n in pack.namelist() if n.endswith("/manifest.json"))))
                assert manifest["target"] == target and manifest["surface"] == "atlas"
                if target == "godot":
                    assert {"Effect.tscn", "effect.gd", "atlas.png"} <= names
                    gd = pack.read(next(n for n in pack.namelist() if n.endswith("/effect.gd"))).decode("utf8")
                    for fn in ("func play(", "func trigger(", "func trigger_hit(", "func cancel(", "func stop(", "func set_quality(", "func reset_for_pool("):
                        assert fn in gd
                elif target == "unity":
                    assert {"motion.json", "Flow.shader", "atlas.png"} <= names
                    motion = json.loads(pack.read(next(n for n in pack.namelist() if n.endswith("/motion.json"))))
                    assert any(l["lodTier"] == 0 for l in motion["layers"])
                    cs = pack.read(next(n for n in pack.namelist() if n.endswith(".cs"))).decode("utf8")
                    for fn in ("void Play(", "void Trigger(", "void TriggerHit(", "void Cancel(", "void Stop(", "void SetQuality(", "void ResetForPool("):
                        assert fn in cs
                else:
                    assert {"motion.json", "Surface.hlsl", "VS_Surface.hlsl", "import_effect.py", "import_niagara.py", "atlas.png"} <= names
                    motion = json.loads(pack.read(next(n for n in pack.namelist() if n.endswith("/motion.json"))))
                    assert any(l["lodTier"] == 0 for l in motion["layers"])


def test_b3_runtime_api_and_lifecycle_fixes_across_all_engine_bridges():
    root = bridge_scripts() / "vfx"

    # Godot classic/flow + surface + volume
    for fname in ("effect.gd", "Surface.gd"):
        code = (root / fname).read_text("utf8")
        for token in ("QUALITY_LOW", "QUALITY_MEDIUM", "QUALITY_HIGH", "func play(", "func trigger(", "func trigger_hit(", "func cancel(", "func stop(", "func set_quality(", "func reset_for_pool(", "func attach_to("):
            assert token in code, (fname, token)
    vol_gd = (root / "volume.gd").read_text("utf8")
    assert "is_stopped" in vol_gd and "get_cancel_alpha" in vol_gd

    # Unity classic/flow + surface + volume (and OnDestroy pooling fix!)
    for fname in ("StudioEffect.cs", "Surface.cs"):
        code = (root / fname).read_text("utf8")
        for token in ("enum QualityTier", "void Play(", "void Trigger(", "void TriggerHit(", "void Cancel(", "void Stop(", "void SetQuality(", "void ResetForPool("):
            assert token in code, (fname, token)
    studio_cs = (root / "StudioEffect.cs").read_text("utf8")
    assert "void EnsureInitialized()" in studio_cs and "void OnDestroy()" in studio_cs
    on_disable_block = studio_cs.split("void OnDisable()", 1)[1].split("void OnDestroy()", 1)[0]
    assert "ClearArt()" not in on_disable_block and "Destroy(" not in on_disable_block
    vol_cs = (root / "StudioVolume.cs").read_text("utf8")
    assert "fx.IsStopped" in vol_cs and "fx.CancelAlpha" in vol_cs and "fx.VolumeQualityScale" in vol_cs and "void OnDestroy()" in vol_cs

    # Unreal classic/flow + surface + volume (and ArtPieces Stop() fix!)
    ue_dir = root / "AssetStudioVFX/Source/AssetStudioVFX"
    eff_h = (ue_dir / "Public/AssetStudioEffect.h").read_text("utf8")
    eff_cpp = (ue_dir / "Private/AssetStudioEffect.cpp").read_text("utf8")
    surf_h = (ue_dir / "Public/AssetStudioSurfaceEffect.h").read_text("utf8")
    surf_cpp = (ue_dir / "Private/AssetStudioSurfaceEffect.cpp").read_text("utf8")
    assert "enum class EAssetStudioQuality" in eff_h
    for hdr, name in ((eff_h, "AssetStudioEffect.h"), (surf_h, "AssetStudioSurfaceEffect.h")):
        for sig in ("void Play();", "void Trigger();", "void TriggerHit(", "void Cancel(", "void Stop();", "void SetQuality(", "void ResetForPool();"):
            assert sig in hdr, (name, sig)
    stop_block = eff_cpp.split("void AAssetStudioEffect::Stop()", 1)[1].split("void AAssetStudioEffect::SetQuality", 1)[0]
    assert "ArtPieces" in stop_block and "SetVisibility(false)" in stop_block
    assert "MarchStepsForQuality()" in surf_cpp
    vol_cpp = (root / "AssetStudioVolume/Source/AssetStudioVolume/Private/AssetStudioVolume.cpp").read_text("utf8")
    assert "IsStopped()" in vol_cpp and "GetCancelAlpha()" in vol_cpp and "GetVolumeQualityScale()" in vol_cpp
