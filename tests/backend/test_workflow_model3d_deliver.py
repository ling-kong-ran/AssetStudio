"""Behaviour tests for the 3D modelling delivery stage nodes (`deliver_steps.py`).

Uses small real GLBs built with numpy/struct (`stage_quality_helpers.write_glb_parts`),
a real `Store` under pytest `tmp_path`, and a fake `RunContext` bound via
`gates.set_context` / `gates.reset_context`. Only Blender subprocess calls and engine
editors are replaced by fakes.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
import pytest

from langgraph.checkpoint.memory import MemorySaver

from core_daemon import (
    blender,
    collider_decomp,
    deliver,
    delivery_audit,
    geometry_repair,
    material_process,
    publish as publish_mod,
    stage_quality,
)
from core_daemon.motion_edit import _dump_glb, _load_glb
from core_daemon.store import Problem, ProductionError, Store, file_digest
from core_daemon.workflow import gates
from core_daemon.workflow.model3d import deliver_steps as ds
from core_daemon.workflow.model3d.state import Model3DState
from core_daemon.workflow.types import (
    Doubt,
    GraphSpec,
    NodeSpec,
    StageSpec,
    WorkflowDefinition,
    WorkflowPolicy,
)

from stage_quality_helpers import make_box_mesh, make_checker_png, write_glb_parts


_VALID_STATE_KEYS = set(Model3DState.__annotations__.keys())
_ZH_RE = re.compile(r"[\u4e00-\u9fff]")


# ---------------------------------------------------------------------------
# Fake RunContext (bound through gates.set_context / gates.reset_context)
# ---------------------------------------------------------------------------

class _FakeRecords:
    """Minimal once-record store so `gates.Unsure` recovery can mark `once_done`."""

    def __init__(self) -> None:
        self.completed: dict[tuple[str, str], Any] = {}

    def once_done(self, run_id: str, key: str, value: Any) -> None:
        self.completed[(run_id, key)] = value


class FakeContext:
    """Test RunContext backed by pytest `tmp_path` and a real `Store`."""

    def __init__(
        self,
        root: Path,
        *,
        store: Store | None = None,
        run_id: str = "run-deliver-1",
        unattended: bool = True,
        unsure_keys: set[str] | None = None,
    ) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.store = store if store is not None else Store(root / "store")
        self.run_id = run_id
        self.root_run_id = run_id
        self.workflow_id = "model_3d.standard"
        self.domain = "model_3d"
        self.project_id: str | None = None
        self.component_id: str | None = None
        self.node_id = "deliver"
        self.cancel = threading.Event()
        self._policy: WorkflowPolicy = {"mode": "auto", "stops": {}, "maxRework": 2, "spendCap": {}}
        self.unattended = unattended
        self.logs: list[str] = []
        self.tools: list[tuple[str, str, dict[str, Any] | None]] = []
        self.doubts: list[Doubt] = []
        self.events: list[tuple[str, str, dict[str, Any]]] = []
        self.dirs: list[Path] = []
        self.records = _FakeRecords()
        self._once_cache: dict[str, Any] = {}
        self._unsure_keys = set(unsure_keys or ())
        self._marks: set[str] = set()
        self._dir_seq = 0
        self._spent: dict[str, float] = {}

    def policy(self) -> WorkflowPolicy:
        return self._policy

    def enter_node(self, node_id: str) -> None:
        self.node_id = node_id
        self.events.append(("node_start", node_id, {}))

    def emit(self, kind: str, payload: dict[str, Any], node_id: str = "") -> None:
        self.events.append((kind, node_id or self.node_id, payload))

    def marked(self, key: str) -> bool:
        return key in self._marks

    def mark(self, key: str) -> None:
        self._marks.add(key)

    def check_cancelled(self) -> None:
        if self.cancel.is_set():
            raise gates.Cancelled("cancelled")

    def log(self, message: str, *, level: str = "info") -> None:
        self.logs.append(f"[{level}] {message}")

    def tool(self, name: str, status: str, detail: dict[str, Any] | None = None) -> None:
        self.tools.append((name, status, detail))

    def doubt(self, item: Doubt) -> None:
        self.doubts.append(item)

    def spend(self, kind: str, amount: float) -> None:
        self._spent[kind] = self._spent.get(kind, 0.0) + float(amount)

    def spent(self, kind: str) -> float:
        return self._spent.get(kind, 0.0)

    def new_dir(self) -> Path:
        self._dir_seq += 1
        d = self.root / "work" / f"step_{self._dir_seq:03d}"
        d.mkdir(parents=True, exist_ok=True)
        self.dirs.append(d)
        return d

    def once(self, key: str, fn: Callable[[], Any]) -> Any:
        if key in self._unsure_keys:
            self._unsure_keys.remove(key)
            raise gates.Unsure(key)
        if key in self._once_cache:
            return self._once_cache[key]
        val = fn()
        self._once_cache[key] = val
        return val


def _with_ctx(ctx: FakeContext):
    class _Guard:
        def __enter__(self) -> FakeContext:
            self._tok = gates.set_context(ctx)
            return ctx

        def __exit__(self, *exc: Any) -> None:
            gates.reset_context(self._tok)

    return _Guard()


# ---------------------------------------------------------------------------
# Real GLB builders for test scenarios
# ---------------------------------------------------------------------------

def _solid_png(rgb: tuple[int, int, int], size: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), rgb).save(buf, format="PNG")
    return buf.getvalue()


def _assert_state_keys(update: dict[str, Any]) -> None:
    extra = set(update.keys()) - _VALID_STATE_KEYS
    assert not extra, f"Node returned undeclared Model3DState keys: {extra}"


def _assert_under(path: str | Path, dirs: list[Path]) -> None:
    p = Path(path).resolve()
    assert any(d.resolve() in p.parents or d.resolve() == p for d in dirs), (
        f"Output {p} was not written inside ctx.new_dir() ({dirs})"
    )


def _make_clean_box_glb(
    path: Path,
    *,
    size: tuple[float, float, float] = (0.8, 0.8, 0.8),
    subdiv: int = 1,
    name: str = "Crate",
    textured: bool = True,
    tex_size: int = 256,
) -> Path:
    """Grounded, unit-scale, outward-wound watertight box with clean UVs."""
    pos, faces, norms, uvs = make_box_mesh(size, center=(0.0, size[1] * 0.5, 0.0), subdiv=subdiv)
    images = [make_checker_png(tex_size, 8)] if textured else None
    return write_glb_parts(
        path,
        [{"name": name, "positions": pos, "faces": faces, "normals": norms, "uvs": uvs, "material": 0}],
        images_png=images,
    )


def _make_multi_box_glb(
    path: Path,
    count: int,
    *,
    scale: list[float] | None = None,
    tex_size: int = 512,
) -> Path:
    """Irreducible multi-part GLB of `count` boxes (12 * count tris; `engine_lods` cannot reduce a box below 12 tris)."""
    parts = []
    for i in range(count):
        x = (i % 5) * 0.14 - 0.28
        z = (i // 5) * 0.14 - 0.14
        pos, faces, norms, uvs = make_box_mesh((0.1, 0.1, 0.1), center=(0.0, 0.05, 0.0), subdiv=1)
        part: dict[str, Any] = {
            "name": f"Block_{i:02d}",
            "positions": pos,
            "faces": faces,
            "normals": norms,
            "uvs": uvs,
            "translation": [x, 0.0, z],
            "material": 0,
        }
        if scale is not None and i == 0:
            part["scale"] = scale
        parts.append(part)
    return write_glb_parts(path, parts, images_png=[make_checker_png(tex_size, 8)])


def _make_tetrahedron_glb(path: Path, *, name: str = "Tet") -> Path:
    """Closed 4-triangle tetrahedron (within triangle budget, but quadRatio == 0.0)."""
    # Equilateral base on y=0, apex at y=0.8
    v = np.array([
        [0.0, 0.0, 0.5],
        [0.433, 0.0, -0.25],
        [-0.433, 0.0, -0.25],
        [0.0, 0.8, 0.0],
    ], dtype=np.float32)
    # Outward CCW faces
    tris = np.array([
        [0, 2, 1],  # bottom (-Y)
        [0, 1, 3],
        [1, 2, 3],
        [2, 0, 3],
    ], dtype=np.uint32)
    pts = v[tris.ravel()]
    faces = np.arange(12, dtype=np.uint32).reshape(4, 3)
    norms = np.zeros_like(pts)
    for fi in range(4):
        p0, p1, p2 = pts[fi * 3 : fi * 3 + 3]
        n = np.cross(p1 - p0, p2 - p0)
        n /= max(float(np.linalg.norm(n)), 1e-8)
        norms[fi * 3 : fi * 3 + 3] = n
    uvs = np.tile(np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], dtype=np.float32), (4, 1))
    return write_glb_parts(
        path,
        [{"name": name, "positions": pts, "faces": faces, "normals": norms, "uvs": uvs}],
        images_png=[make_checker_png(128, 4)],
    )


def _make_thin_and_transparent_glb(path: Path) -> Path:
    """Multi-part GLB with opaque Body, transmissive GlassPane, and thin Antenna."""
    b_pos, b_faces, b_norms, b_uvs = make_box_mesh((0.8, 0.8, 0.8), center=(0.0, 0.4, 0.0), subdiv=4)
    g_pos, g_faces, g_norms, g_uvs = make_box_mesh((0.4, 0.4, 0.08), center=(0.0, 0.45, 0.45), subdiv=3)
    a_pos, a_faces, a_norms, a_uvs = make_box_mesh((0.02, 0.45, 0.02), center=(0.25, 1.025, 0.0), subdiv=3)

    alb_opaque = _solid_png((180, 140, 100), 64)
    alb_ice = _solid_png((170, 225, 245), 64)
    nrm_gl = _solid_png((128, 200, 255), 64)  # Distinct G=200 so DirectX flip -> 55 is verifiable!
    mr_png = _solid_png((255, 102, 204), 64)  # G=102 roughness, B=204 metallic

    materials = [
        {
            "name": "BodyWood",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 3},
                "metallicFactor": 0.2,
                "roughnessFactor": 0.6,
            },
            "normalTexture": {"index": 2},
        },
        {
            "name": "IceCrystal",
            "alphaMode": "BLEND",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 1},
                "baseColorFactor": [0.75, 0.92, 1.0, 0.45],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.08,
            },
            "extensions": {
                "KHR_materials_transmission": {"transmissionFactor": 0.85},
                "KHR_materials_volume": {"thicknessFactor": 0.12},
            },
        },
    ]
    return write_glb_parts(
        path,
        [
            {"name": "Body", "positions": b_pos, "faces": b_faces, "normals": b_norms, "uvs": b_uvs, "material": 0},
            {"name": "GlassPane", "positions": g_pos, "faces": g_faces, "normals": g_norms, "uvs": g_uvs, "material": 1},
            {"name": "Antenna", "positions": a_pos, "faces": a_faces, "normals": a_norms, "uvs": a_uvs, "material": 0},
        ],
        materials=materials,
        images_png=[alb_opaque, alb_ice, nrm_gl, mr_png],
    )


def _make_jointed_chest_glb(path: Path) -> Path:
    """Two-part chest with a hinged lid rotating about X at (0, 0.5, -0.3) without colliding."""
    # Base box: y in [0, 0.5], z in [-0.3, 0.3], x in [-0.4, 0.4]
    b_pos, b_faces, b_norms, b_uvs = make_box_mesh((0.8, 0.5, 0.6), center=(0.0, 0.25, 0.0), subdiv=1)
    # Lid node placed at hinge pivot (0, 0.52, -0.30); local mesh extends +Y [0, 0.12] and +Z [0.02, 0.60]
    l_pos, l_faces, l_norms, l_uvs = make_box_mesh((0.78, 0.12, 0.58), center=(0.0, 0.06, 0.31), subdiv=1)

    nrm_gl = _solid_png((128, 210, 255), 64)  # G=210 -> DirectX G=45
    alb_png = make_checker_png(128, 8)
    mr_png = _solid_png((255, 80, 190), 64)
    ice_png = _solid_png((160, 220, 250), 64)

    materials = [
        {
            "name": "ChestMetal",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 2},
                "metallicFactor": 0.7,
                "roughnessFactor": 0.35,
            },
            "normalTexture": {"index": 1},
        },
        {
            "name": "LidIceGem",
            "alphaMode": "BLEND",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 3},
                "baseColorFactor": [0.8, 0.95, 1.0, 0.5],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.1,
            },
            "extensions": {
                "KHR_materials_transmission": {"transmissionFactor": 0.9},
            },
        },
    ]
    return write_glb_parts(
        path,
        [
            {"name": "Base", "positions": b_pos, "faces": b_faces, "normals": b_norms, "uvs": b_uvs, "material": 0},
            {
                "name": "Lid",
                "positions": l_pos,
                "faces": l_faces,
                "normals": l_norms,
                "uvs": l_uvs,
                "translation": [0.0, 0.52, -0.30],
                "material": 1,
            },
        ],
        materials=materials,
        images_png=[alb_png, nrm_gl, mr_png, ice_png],
    )


def _matching_roundtrip_probe(glb_path: Path, work_dir: Path, engines: list[str], **kwargs: Any) -> list[dict[str, Any]]:
    """Fake Blender roundtrip probe that inspects the real GLB metrics and reports matching export/reimport."""
    stats = ds._measure_glb_mesh_stats(glb_path)
    doc = _load_glb(glb_path)
    names = sorted(str(n.get("name") or f"Node_{i}") for i, n in enumerate(doc.gltf.get("nodes") or []) if "mesh" in n)
    mats = sorted(str(m.get("name") or f"Mat_{i}") for i, m in enumerate(doc.gltf.get("materials") or []))
    tex_refs = len(doc.gltf.get("textures") or [])
    snap = {
        "triangles": stats["triangles"],
        "ngons": 0,
        "lodCount": 1,
        "longest": stats["longest"],
        "size": stats["size"],
        "names": names,
        "materialSlots": mats,
        "materialCount": len(mats),
        "textureRefCount": tex_refs,
        "nodeScales": [[1.0, 1.0, 1.0] for _ in names],
    }
    rows = []
    for eng in engines or ["generic"]:
        fmt = "fbx" if eng in ("unity", "unreal") else "glb"
        rows.append({"engine": eng, "format": fmt, "expected": dict(snap), "reimported": dict(snap)})
    return rows


# ---------------------------------------------------------------------------
# 1. arc — archive master v1 + crash idempotency via ctx.once
# ---------------------------------------------------------------------------

def test_arc_stores_v1_and_is_idempotent_across_crash(tmp_path: Path) -> None:
    master_src = _make_clean_box_glb(tmp_path / "inputs" / "assembled.glb")
    orig_sha = file_digest(master_src)
    ctx = FakeContext(tmp_path / "run")

    state: Model3DState = {
        "name": "HeroCrate",
        "assetType": "rigid_assembly",
        "bestAssembly": {"glbPath": str(master_src)},
    }

    with _with_ctx(ctx):
        out1 = ds.arc(state)
        _assert_state_keys(out1)
        m1 = out1["master"]
        assert m1["version"] == 1
        assert m1["sha256"] == orig_sha
        assert m1["assetId"] == f"glb-{orig_sha}"
        _assert_under(m1["path"], ctx.dirs)
        assert Path(m1["path"]).resolve() != master_src.resolve()
        assert file_digest(master_src) == orig_sha

        stored = ctx.store.asset(m1["assetId"])
        assert stored["sha256"] == orig_sha
        assert "v1" in stored["tags"]
        assert stored["workflowIntermediate"] is True
        assert ctx.store.list_assets() == []

        # Second call (normal retry after crash): ctx.once returns cached result, no second asset.
        out2 = ds.arc(state)
        assert out2["master"]["assetId"] == m1["assetId"]
        assert ctx.store.list_assets() == []
        assert len(ctx.store.history(m1["assetId"])) == 1

    # Simulate crash AFTER store.import_path succeeded and BEFORE once_done persisted -> gates.Unsure.
    ctx_crash = FakeContext(tmp_path / "run_crash", store=ctx.store, unsure_keys={f"arc:{orig_sha}"})
    with _with_ctx(ctx_crash):
        out3 = ds.arc(state)
        assert out3["master"]["assetId"] == m1["assetId"]
        assert ctx.store.list_assets() == []
        assert len(ctx.store.history(m1["assetId"])) == 1
        assert (ctx_crash.run_id, f"arc:{orig_sha}") in ctx_crash.records.completed

    # review_arc produces valid Chinese InterruptRequest
    req = ds.review_arc({**state, **out1})
    assert _ZH_RE.search(req["title"]) and _ZH_RE.search(req["summary"])


# ---------------------------------------------------------------------------
# 2. repair — skip when clean, fix blocking defect, revert + doubt on pivot/name change
# ---------------------------------------------------------------------------

def test_repair_skips_when_geometry_is_clean(tmp_path: Path) -> None:
    clean_glb = _make_clean_box_glb(tmp_path / "inputs" / "clean.glb")
    orig_sha = file_digest(clean_glb)
    ctx = FakeContext(tmp_path / "run")

    with _with_ctx(ctx):
        out = ds.repair({"master": {"path": str(clean_glb), "assetId": "glb-x"}})

    _assert_state_keys(out)
    rep = out["repaired"]
    assert rep["repaired"] is False
    assert rep["skipped"] is True
    assert Path(rep["path"]) == clean_glb and file_digest(Path(rep["path"])) == orig_sha
    assert len(ctx.dirs) == 0  # skipped without copying master into high_source.glb
    assert ctx.doubts == []
    assert file_digest(clean_glb) == orig_sha


def test_repair_fixes_blocking_scale_and_duplicate_faces_without_mutating_input(tmp_path: Path) -> None:
    pos, faces, norms, uvs = make_box_mesh((0.5, 0.5, 0.5), center=(0.0, 0.25, 0.0))
    # Inject a duplicate face AND non-unit scale [2, 2, 2]
    dup_faces = np.vstack([faces, faces[:1]])
    bad_glb = write_glb_parts(
        tmp_path / "inputs" / "defective.glb",
        [{
            "name": "Crate",
            "positions": pos,
            "faces": dup_faces,
            "normals": norms,
            "uvs": uvs,
            "scale": [2.0, 2.0, 2.0],
        }],
        images_png=[make_checker_png(128, 4)],
    )
    orig_sha = file_digest(bad_glb)
    pre_audit = delivery_audit.audit_delivery(bad_glb)
    assert pre_audit["scalePivots"]["metrics"]["nonUnitNodes"]
    assert pre_audit["topology"]["metrics"]["duplicateFaces"] >= 1

    ctx = FakeContext(tmp_path / "run")
    with _with_ctx(ctx):
        out = ds.repair({"master": {"path": str(bad_glb), "assetId": "glb-bad"}})

    _assert_state_keys(out)
    rep = out["repaired"]
    assert rep["repaired"] is True
    assert rep["skipped"] is False
    _assert_under(rep["path"], ctx.dirs)
    assert Path(rep["path"]).is_file()
    assert file_digest(bad_glb) == orig_sha  # original untouched

    post_audit = delivery_audit.audit_delivery(Path(rep["path"]))
    assert not post_audit["scalePivots"]["metrics"]["nonUnitNodes"]
    assert post_audit["topology"]["metrics"]["duplicateFaces"] == 0
    assert [n["name"] for n in post_audit["nodes"]] == [n["name"] for n in pre_audit["nodes"]]
    assert ctx.doubts == []


def test_repair_reverts_and_adds_chinese_doubt_when_pivots_or_names_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pos, faces, norms, uvs = make_box_mesh((0.5, 0.5, 0.5), center=(0.0, 0.25, 0.0))
    bad_glb = write_glb_parts(
        tmp_path / "inputs" / "scaled.glb",
        [{"name": "Chest", "positions": pos, "faces": faces, "normals": norms, "uvs": uvs, "scale": [2.0, 2.0, 2.0]}],
    )
    orig_sha = file_digest(bad_glb)

    # Simulate a repair output that renamed the node and shifted its pivot.
    def _renamed_repair(src: Path, dst: Path) -> dict[str, Any]:
        p2, f2, n2, u2 = make_box_mesh((1.0, 1.0, 1.0), center=(0.0, 0.5, 0.0))
        write_glb_parts(
            dst,
            [{"name": "RenamedMesh", "positions": p2, "faces": f2, "normals": n2, "uvs": u2, "translation": [0.5, 0.0, 0.0]}],
        )
        return {"repaired": True, "path": str(dst), "repairs": [{"kind": "scale"}], "notices": []}

    monkeypatch.setattr(geometry_repair, "repair_glb_geometry", _renamed_repair)
    ctx = FakeContext(tmp_path / "run")
    with _with_ctx(ctx):
        out = ds.repair({"master": {"path": str(bad_glb), "assetId": "glb-s"}})

    _assert_state_keys(out)
    rep = out["repaired"]
    assert rep["repaired"] is False
    assert rep["reverted"] is True
    assert Path(rep["path"]) != bad_glb and file_digest(Path(rep["path"])) == file_digest(bad_glb)
    assert file_digest(bad_glb) == orig_sha
    assert len(ctx.doubts) == 1
    assert _ZH_RE.search(ctx.doubts[0]["what"])


# ---------------------------------------------------------------------------
# 3. retopo — skip when within budget & quad ratio; run when over budget, low quads, or QA round > 0
# ---------------------------------------------------------------------------

def test_retopo_skips_clean_within_budget_quad_box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = _make_clean_box_glb(tmp_path / "inputs" / "box.glb", subdiv=1)  # 12 tris, quadRatio=1.0
    called = False

    def _forbid_blender(*args: Any, **kwargs: Any) -> None:
        nonlocal called
        called = True
        raise AssertionError("Blender should not be called when box is within budget and all quads")

    monkeypatch.setattr(blender, "run", _forbid_blender)
    ctx = FakeContext(tmp_path / "run")
    with _with_ctx(ctx):
        out = ds.retopo({
            "repaired": {"path": str(box), "repaired": False},
            "budget": {"category": "small_prop", "platform": "pc", "maxTriangles": 3000},
        })

    _assert_state_keys(out)
    assert not called
    assert out["low"]["retopo"] is False
    assert out["low"]["path"] == str(box)
    assert out["low"]["triangles"] == 12
    assert out["low"]["quadRatio"] >= 0.99


@pytest.mark.parametrize("exception,flag", [
    (blender.TimedOut("solve failed"), "timedOut"),
    (blender.BlenderError("solve failed", code="quad_solve_failed"), "solverFailed"),
])
def test_retopo_failure_keeps_source_for_failed_qa_without_larger_retry(tmp_path, monkeypatch, exception, flag):
    dense = _make_clean_box_glb(tmp_path / "input.glb", subdiv=14)
    targets = []

    def timeout(script, args, **kwargs):
        targets.append(json.loads(args[2])["targetFaces"])
        raise exception

    monkeypatch.setattr(blender, "run", timeout)
    with _with_ctx(FakeContext(tmp_path / "run")):
        out = ds.retopo({
            "assetType": "rigid_assembly",
            "repaired": {"path": str(dense)},
            "budget": {"category": "small_prop", "maxTriangles": 1600},
        })
    assert len(targets) == 1
    assert out["low"]["rejected"] and out["low"]["path"] == str(dense)
    assert out["low"]["attempts"][0][flag]
    decision = ds.judge_qa({**out, "qa": {"passed": False, "faults": [
        {"check": "topology", "what": "triangle_budget", "fix": "retopo"}]}})
    assert decision["action"] == "approve" and decision["formValues"]["passed"] is False


def test_retopo_stops_at_once_without_blender(tmp_path, monkeypatch):
    dense = _make_clean_box_glb(tmp_path / "input.glb", subdiv=14)
    started = []

    def missing(*args, **kwargs):
        started.append(args)
        raise blender.NotInstalled("no Blender here")

    monkeypatch.setattr(blender, "run", missing)
    with _with_ctx(FakeContext(tmp_path / "run")), pytest.raises(Problem, match="no Blender here"):
        ds.retopo({
            "assetType": "rigid_assembly",
            "repaired": {"path": str(dense)},
            "budget": {"category": "small_prop", "maxTriangles": 1600},
        })
    assert len(started) == 1


def test_retopo_rejects_overshoot_without_repeating_or_increasing_a_failed_target(tmp_path, monkeypatch):
    dense = _make_clean_box_glb(tmp_path / "input.glb", subdiv=14)
    targets = []

    def unchanged(script, args, **kwargs):
        targets.append(json.loads(args[2])["targetFaces"])
        Path(args[1]).write_bytes(Path(args[0]).read_bytes())

    monkeypatch.setattr(blender, "run", unchanged)
    with _with_ctx(FakeContext(tmp_path / "run")):
        out = ds.retopo({
            "assetType": "rigid_assembly",
            "repaired": {"path": str(dense)},
            "budget": {"category": "small_prop", "maxTriangles": 1600},
        })
    assert targets and max(targets) <= 800 and sorted(set(targets), reverse=True) == targets
    assert out["low"]["rejected"] and not out["low"]["retopo"]
    assert out["low"]["attempts"][0]["error"] == "triangle_budget"


def test_retopo_triggers_for_low_quad_ratio_and_for_over_budget_and_uses_qa_faults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Case A: a fake bridge replaces a tetrahedron by a box, preserving its name.
    tet = _make_tetrahedron_glb(tmp_path / "inputs" / "tet.glb")
    tet_sha = file_digest(tet)
    # Case B: the budget is large enough that tightening it stays above Blender's minimum.
    dense = _make_clean_box_glb(tmp_path / "inputs" / "dense.glb", subdiv=14)
    dense_sha = file_digest(dense)

    calls: list[dict[str, Any]] = []

    def _fake_blender_retopo(script: Path, args: list[Any], **kwargs: Any) -> str:
        assert script.name == "blender_refine.py"
        src_p, dst_p, cfg = Path(args[0]), Path(args[1]), json.loads(args[2])
        assert cfg["op"] == "quad_retopo"
        assert cfg["bakeMaps"] is False
        calls.append({"src": src_p, "dst": dst_p, "cfg": cfg})
        # Write a real clean reduced box GLB to dst_p
        _make_clean_box_glb(dst_p, name="Tet" if src_p == tet else "Crate", subdiv=2)
        return ""

    monkeypatch.setattr(blender, "run", _fake_blender_retopo)

    # A: low quad ratio triggers retopo
    ctx_a = FakeContext(tmp_path / "run_tet")
    with _with_ctx(ctx_a):
        out_a = ds.retopo({
            "repaired": {"path": str(tet)},
            "budget": {"category": "small_prop", "platform": "pc", "maxTriangles": 3000},
        })
    _assert_state_keys(out_a)
    assert out_a["low"]["retopo"] is False
    assert out_a["low"]["rejected"] is True
    assert out_a["low"]["path"] == str(tet)
    assert out_a["low"]["attempts"][0]["silhouetteIoUPct"]["front"] < 92
    assert file_digest(tet) == tet_sha

    # B: over budget at round 0, then QA faults at round 1 and round 2 tighten targetFaces & relax preserveSharp
    calls.clear()
    ctx_b = FakeContext(tmp_path / "run_dense")
    with _with_ctx(ctx_b):
        out_r0 = ds.retopo({
            "repaired": {"path": str(dense)},
            "budget": {"category": "small_prop", "platform": "pc", "maxTriangles": 1600},
            "qaRound": 0,
        })
        assert out_r0["low"]["retopo"] is True
        tf_r0 = calls[-1]["cfg"]["targetFaces"]
        assert calls[-1]["cfg"]["preserveSharp"] is True

        qa_faults_budget = [{"check": "topology", "part": "Crate", "what": "triangle_budget: 900 > 800", "fix": "retopo"}]
        out_r1 = ds.retopo({
            "repaired": {"path": str(dense)},
            "budget": {"category": "small_prop", "platform": "pc", "maxTriangles": 1600},
            "qaRound": 1,
            "qa": {"passed": False, "faults": qa_faults_budget},
        })
        tf_r1 = calls[-1]["cfg"]["targetFaces"]
        assert tf_r1 < tf_r0
        assert out_r1["low"]["usedFaults"] == qa_faults_budget
        assert any("tighten_budget" in a for a in out_r1["low"]["adjustments"])

        qa_faults_r2 = [
            {"check": "topology", "part": "Crate", "what": "triangle_budget: 850 > 800", "fix": "retopo"},
            {"check": "topology", "part": "Crate", "what": "non_manifold_edges: 2 edges", "fix": "retopo"},
        ]
        out_r2 = ds.retopo({
            "repaired": {"path": str(dense)},
            "budget": {"category": "small_prop", "platform": "pc", "maxTriangles": 1600},
            "qaRound": 2,
            "qa": {"passed": False, "faults": qa_faults_r2},
        })
        tf_r2 = calls[-1]["cfg"]["targetFaces"]
        assert tf_r2 < tf_r1
        assert calls[-1]["cfg"]["preserveSharp"] is False
        assert "relax_preserve_sharp" in out_r2["low"]["adjustments"]
        assert file_digest(dense) == dense_sha


# ---------------------------------------------------------------------------
# 4. bake — skip when no reduction; apply deliver.compute_texture_size rules when reduced
# ---------------------------------------------------------------------------

def test_bake_skips_when_not_reduced_and_bakes_at_deliver_resolution_when_reduced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    high_glb = _make_clean_box_glb(tmp_path / "inputs" / "high.glb", size=(2.0, 1.0, 1.0), subdiv=6)
    low_glb = _make_clean_box_glb(tmp_path / "inputs" / "low.glb", size=(2.0, 1.0, 1.0), subdiv=1)
    high_sha, low_sha = file_digest(high_glb), file_digest(low_glb)

    bake_calls: list[dict[str, Any]] = []

    def _fake_bake(high_p: Path, low_p: Path, out_glb: Path, resolution: int, work_dir: Path, **kwargs: Any) -> dict[str, Any]:
        bake_calls.append({"high": high_p, "low": low_p, "out": out_glb, "resolution": resolution})
        shutil.copyfile(low_p, out_glb)
        return {"ok": True, "resolution": resolution, "parts": [{"name": "Crate", "channels": ["baseColor", "normal", "ao"]}]}

    monkeypatch.setattr(ds, "_run_blender_high_to_low_bake", _fake_bake)

    # Not reduced -> skipped, source textures kept, no bake run
    ctx_skip = FakeContext(tmp_path / "run_skip")
    with _with_ctx(ctx_skip):
        out_skip = ds.bake({
            "repaired": {"path": str(high_glb)},
            "low": {"path": str(high_glb), "retopo": False},
            "budget": {"category": "medium_prop", "platform": "pc"},
        })
    _assert_state_keys(out_skip)
    assert out_skip["baked"]["baked"] is False
    assert out_skip["baked"]["skipped"] is True
    assert out_skip["baked"]["path"] == str(high_glb)
    assert bake_calls == []

    # Reduced on PC (2.0m * 1024 px/m = 2048, medium_prop pc texMax=2048 -> 2048)
    ctx_pc = FakeContext(tmp_path / "run_pc")
    with _with_ctx(ctx_pc):
        out_pc = ds.bake({
            "repaired": {"path": str(high_glb)},
            "low": {"path": str(low_glb), "retopo": True},
            "budget": {"category": "medium_prop", "platform": "pc"},
        })
    _assert_state_keys(out_pc)
    expected_pc = deliver.compute_texture_size(2.0, 1024, 2048)
    assert out_pc["baked"]["baked"] is True
    assert out_pc["baked"]["resolution"] == expected_pc == 2048
    assert bake_calls[-1]["resolution"] == 2048
    assert bake_calls[-1]["high"] == high_glb
    assert bake_calls[-1]["low"] == low_glb
    _assert_under(out_pc["baked"]["path"], ctx_pc.dirs)

    # Reduced on mobile small_prop (2.0m * 512 = 1024 clamped to small_prop mobile texMax=512 -> 512)
    ctx_mob = FakeContext(tmp_path / "run_mob")
    with _with_ctx(ctx_mob):
        out_mob = ds.bake({
            "repaired": {"path": str(high_glb)},
            "low": {"path": str(low_glb), "retopo": True},
            "budget": {"category": "small_prop", "platform": "mobile"},
        })
    expected_mob = deliver.compute_texture_size(2.0, 512, 512)
    assert out_mob["baked"]["resolution"] == expected_mob == 512
    assert bake_calls[-1]["resolution"] == 512
    assert file_digest(high_glb) == high_sha
    assert file_digest(low_glb) == low_sha


# ---------------------------------------------------------------------------
# 5. lod — real build_engine_lods, drop thin=True from LOD2 on, keep transparent separate
# ---------------------------------------------------------------------------

def test_lod_drops_thin_from_lod2_and_keeps_transparent_materials_separate(tmp_path: Path) -> None:
    src_glb = _make_thin_and_transparent_glb(tmp_path / "inputs" / "lantern.glb")
    orig_sha = file_digest(src_glb)
    ctx = FakeContext(tmp_path / "run")

    state: Model3DState = {
        "baked": {"path": str(src_glb), "baked": False},
        "budget": {"category": "small_prop", "platform": "pc", "maxTriangles": 3000},
        "components": {
            "body": {"thin": False, "placements": [{"id": "Body"}]},
            "glass": {"thin": False, "placements": [{"id": "GlassPane"}]},
            "antenna": {"thin": True, "placements": [{"id": "Antenna"}]},
        },
    }

    with _with_ctx(ctx):
        out = ds.lod(state)

    _assert_state_keys(out)
    lods = out["lods"]
    assert len(lods["paths"]) == 3
    for p in lods["paths"]:
        assert Path(p).is_file()
        _assert_under(p, ctx.dirs)
    assert file_digest(src_glb) == orig_sha

    # Inspect the REAL generated GLBs on disk
    def _mesh_node_names(p: str) -> set[str]:
        doc = _load_glb(Path(p))
        return {str(n.get("name") or "") for n in (doc.gltf.get("nodes") or []) if "mesh" in n}

    lod0_nodes = _mesh_node_names(lods["paths"][0])
    lod1_nodes = _mesh_node_names(lods["paths"][1])
    lod2_nodes = _mesh_node_names(lods["paths"][2])

    assert {"Body", "GlassPane", "Antenna"} == lod0_nodes
    assert {"Body", "GlassPane", "Antenna"} == lod1_nodes
    assert "Antenna" not in lod2_nodes
    assert {"Body", "GlassPane"} == lod2_nodes
    assert lods["droppedThinNodes"] == ["Antenna"]

    # Triangle counts monotonic
    tris = [lv["triangles"] for lv in lods["levels"]]
    assert tris[0] >= tris[1] >= tris[2] > 0

    # Transparent (IceCrystal) and opaque (BodyWood) stay strictly separated across every LOD
    assert lods["transparentSeparated"] is True
    assert "IceCrystal" in lods["transparentMaterials"]
    for lp in lods["paths"]:
        doc = _load_glb(Path(lp))
        mats = doc.gltf["materials"]
        by_node = {}
        for n in doc.gltf["nodes"]:
            if "mesh" not in n:
                continue
            prims = doc.gltf["meshes"][n["mesh"]]["primitives"]
            by_node[n["name"]] = [mats[pr["material"]]["name"] for pr in prims]
        assert by_node["Body"] == ["BodyWood"]
        assert by_node["GlassPane"] == ["IceCrystal"]
        assert ds._is_transparent_material(mats[1]) is True
        assert ds._is_transparent_material(mats[0]) is False


# ---------------------------------------------------------------------------
# 6. collider — real build_model_colliders, and no stand-in when it fails
# ---------------------------------------------------------------------------

def test_collider_runs_real_decomposition_and_stops_with_the_reason_when_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_glb = _make_jointed_chest_glb(tmp_path / "inputs" / "chest.glb")
    orig_sha = file_digest(src_glb)

    # Real decomposition path
    ctx_ok = FakeContext(tmp_path / "run_ok")
    with _with_ctx(ctx_ok):
        out_ok = ds.collider({"lods": {"lod0Path": str(src_glb), "paths": [str(src_glb)]}})
    _assert_state_keys(out_ok)
    col_ok = out_ok["colliders"]
    assert col_ok["pieceCount"] >= 2
    _assert_under(col_ok["path"], ctx_ok.dirs)
    assert json.loads(Path(col_ok["path"]).read_text(encoding="utf-8"))["colliders"] == col_ok["colliders"]
    assert col_ok["quality"]["passed"] is True
    assert ctx_ok.doubts == []
    assert file_digest(src_glb) == orig_sha

    def _boom(parts_info: list[dict[str, Any]]) -> Any:
        raise RuntimeError("qhull simplex failure")

    monkeypatch.setattr(collider_decomp, "build_model_colliders", _boom)
    ctx_bad = FakeContext(tmp_path / "run_bad")
    with _with_ctx(ctx_bad), pytest.raises(Problem) as error:
        ds.collider({"lods": {"lod0Path": str(src_glb), "paths": [str(src_glb)]}})
    assert error.value.code == "WORKFLOW_COLLIDER_FAILED" and "qhull simplex failure" in str(error.value)
    assert ctx_bad.doubts == [] and not list(tmp_path.glob("run_bad/**/colliders.json"))


# ---------------------------------------------------------------------------
# 7. qa / review_qa / judge_qa / apply_qa / route_qa
# ---------------------------------------------------------------------------

def test_qa_passes_on_clean_asset_and_fails_when_a_check_cannot_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 0.3m box with 1024px atlas meets PC 1024 px/m texel density budget cleanly.
    src_glb = _make_clean_box_glb(
        tmp_path / "inputs" / "crate.glb", size=(0.3, 0.3, 0.3), subdiv=2, tex_size=1024
    )
    ctx = FakeContext(tmp_path / "run")

    # Build real LODs and colliders first
    state: Model3DState = {
        "name": "Crate",
        "assetType": "rigid_assembly",
        "engines": ["generic"],
        "budget": {"category": "small_prop", "platform": "pc", "maxTriangles": 3000},
        "baked": {"path": str(src_glb)},
    }
    with _with_ctx(ctx):
        state = {**state, **ds.lod(state)}
        state = {**state, **ds.collider(state)}

    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", _matching_roundtrip_probe)
    monkeypatch.setattr(
        material_process,
        "run_light_check",
        lambda glb, out_d, **kw: {"passed": True, "failures": [], "untexturedParts": []},
    )

    with _with_ctx(ctx):
        out_ok = ds.qa(state)
    _assert_state_keys(out_ok)
    qa_ok = out_ok["qa"]
    assert qa_ok["passed"] is True, f"Expected clean crate to pass QA, got faults={qa_ok['faults']} notRun={qa_ok['notRun']}"
    assert qa_ok["faults"] == []
    assert qa_ok["notRun"] == []

    # A neutral normal map can hide missed rays. The projection pass must
    # independently confirm that the high mesh actually covered the atlas.
    quality = {"errorPixelRatio": 0, "activeUVPixels": 500, "projectionHitRatio": 0.7}
    bad_bake = {"baked": True, "path": str(src_glb), "parts": [{"name": "Crate", "bakeQuality": quality}]}
    with _with_ctx(ctx):
        rejected = ds.qa({**state, "baked": bad_bake})
    assert not rejected["qa"]["passed"]
    assert any("Crate" in f["what"] and f["fix"] == "none" for f in rejected["qa"]["faults"])
    assert ds.judge_qa(rejected)["action"] == "approve"

    # Pure judge_qa and route_qa work with NO context bound!
    state_ok = {**state, **out_ok}
    assert ds.judge_qa(state_ok)["action"] == "approve"
    assert ds.route_qa(state_ok) is None

    # Now make run_light_check raise (cannot run): MUST be listed in notRun and NEVER count as passed!
    def _no_blender_light(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Blender executable not installed")

    monkeypatch.setattr(material_process, "run_light_check", _no_blender_light)
    with _with_ctx(ctx):
        out_nr = ds.qa(state)
    qa_nr = out_nr["qa"]
    assert qa_nr["passed"] is False
    assert qa_nr["faults"] == []
    assert any(item["check"] == "light_check" for item in qa_nr["notRun"])
    assert qa_nr["checks"]["light_check"]["status"] == "not_run"

    # Judge must not loop to retopo when only a check could not run; continues with passed=False + Chinese doubt
    state_nr = {**state, **out_nr}
    dec = ds.judge_qa(state_nr)
    assert dec["action"] == "approve"
    assert dec["formValues"]["passed"] is False
    assert len(dec["formValues"]["doubts"]) == 1
    assert _ZH_RE.search(dec["formValues"]["doubts"][0]["what"])


def test_qa_detects_real_defects_and_judge_loops_at_most_twice_then_adds_chinese_doubts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 20 irreducible boxes (240 tris > 150 budget) + non-unit scale [2, 2, 2] on Block_00
    bad_glb = _make_multi_box_glb(tmp_path / "inputs" / "overbudget.glb", 20, scale=[2.0, 2.0, 2.0], tex_size=512)
    ctx = FakeContext(tmp_path / "run")
    state: Model3DState = {
        "name": "HeavyBox",
        "assetType": "rigid_assembly",
        "engines": ["generic"],
        "budget": {"category": "small_prop", "platform": "pc", "maxTriangles": 150},
        "baked": {"path": str(bad_glb)},
        "qaRound": 0,
    }
    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", _matching_roundtrip_probe)
    monkeypatch.setattr(
        material_process,
        "run_light_check",
        lambda glb, out_d, **kw: {"passed": True, "failures": [], "untexturedParts": []},
    )

    with _with_ctx(ctx):
        state = {**state, **ds.lod(state)}
        state = {**state, **ds.collider(state)}
        out_qa = ds.qa(state)

    qa_res = out_qa["qa"]
    assert qa_res["passed"] is False
    assert qa_res["faults"]
    for f in qa_res["faults"]:
        assert set(f.keys()) == {"check", "part", "what", "fix"}
        assert f["fix"] in ("retopo", "none")
    assert any(f["check"] == "topology" and f["fix"] == "retopo" for f in qa_res["faults"])
    assert any(f["check"] == "scale_pivots" and f["fix"] == "none" for f in qa_res["faults"])

    # Verify judge_qa & route_qa are strictly pure (NO context set) and loop at most 2 times (qaRound 0, 1 -> revise; 2 -> approve passed=False)
    cur: Model3DState = {**state, **out_qa, "qaRound": 0, "history": []}

    # Round 0 -> revise -> retopo, qaRound becomes 1
    d0 = ds.judge_qa(cur)
    assert d0["action"] == "revise"
    u0 = ds.apply_qa(cur, d0)
    _assert_state_keys(u0)
    assert u0["qaRound"] == 1
    cur = {**cur, "qaRound": u0["qaRound"], "history": cur["history"] + u0["history"]}
    assert ds.route_qa(cur) == "retopo"

    # Round 1 -> revise -> retopo, qaRound becomes 2
    d1 = ds.judge_qa(cur)
    assert d1["action"] == "revise"
    u1 = ds.apply_qa(cur, d1)
    assert u1["qaRound"] == 2
    cur = {**cur, "qaRound": u1["qaRound"], "history": cur["history"] + u1["history"]}
    assert ds.route_qa(cur) == "retopo"

    # Round 2 -> stop looping! approve with passed=False and one plain-Chinese Doubt per remaining fault
    d2 = ds.judge_qa(cur)
    assert d2["action"] == "approve"
    assert d2["formValues"]["passed"] is False
    doubts = d2["formValues"]["doubts"]
    assert len(doubts) == len(qa_res["faults"]) + len(qa_res["notRun"])
    for item in doubts:
        assert _ZH_RE.search(item["what"])
        assert item["tried"] == 2

    with _with_ctx(ctx):
        u2 = ds.apply_qa(cur, d2)
    _assert_state_keys(u2)
    assert u2["passed"] is False
    assert len(ctx.doubts) == len(doubts)
    cur = {**cur, "passed": u2["passed"], "history": cur["history"] + u2["history"]}
    assert ds.route_qa(cur) is None

    # review_qa renders Chinese summary and includes revise option
    rev = ds.review_qa(cur)
    assert _ZH_RE.search(rev["title"]) and _ZH_RE.search(rev["summary"])
    assert any(o["action"] == "revise" for o in rev["options"])


# ---------------------------------------------------------------------------
# 8. pack — per-engine outputs, joints.package, packed engine textures, material notes
# ---------------------------------------------------------------------------

def test_delivery_uses_instance_joint_parent_and_origin_without_hiding_collisions():
    joint = {"type": "hinge", "axis": "X", "origin": [1, 0, 0], "parent": "base", "range": [0, 85]}
    state = {"components": {"arm": {"joint": joint}}, "assembly": {"owners": {
        "arm1": "arm", "arm2": "arm", "base1": "base", "base2": "base"}},
        "interfaces": {"joints": {"joints": [
            {"name": "arm2", "type": "hinge", "origin": [7, 2, 0], "parent": "base2", "range": [0, 32]}]}}}
    actual = ds._collect_declared_joints(state)
    assert actual["arm2"] == {**joint, "origin": [7, 2, 0], "parent": "base2"}
    assert actual["arm1"]["origin"] == [1, 0, 0]


def test_pack_caps_each_atlas_at_source_resolution(tmp_path):
    sets = [{"sourceResolution": n, "files": {}} for n in (32, 256)]
    packed = deliver.pack_engine_textures({"sets": sets}, 128, tmp_path, ["generic"])
    for entry, size in zip(packed["generic"]["sets"], (32, 128), strict=True):
        assert entry["resolution"] == size
        with Image.open(entry["files"]["albedo"]) as image:
            assert image.size == (size, size)


def test_pack_outputs_per_engine_files_joints_textures_and_urp_material_note(tmp_path: Path) -> None:
    chest_glb = _make_jointed_chest_glb(tmp_path / "inputs" / "ice_chest.glb")
    orig_sha = file_digest(chest_glb)
    ctx = FakeContext(tmp_path / "run")

    state: Model3DState = {
        "name": "IceChest",
        "assetType": "rigid_assembly",
        "engines": ["unity", "unreal", "godot", "generic"],
        "budget": {"category": "small_prop", "platform": "pc", "maxTriangles": 3000},
        "components": {
            "Base": {"placements": [{"id": "Base"}]},
            "Lid": {
                "placements": [{"id": "Lid"}],
                "joint": {
                    "type": "hinge",
                    "parent": "Base",
                    "axis": "X",
                    "origin": [0.0, 0.52, -0.30],
                    "range": [-90.0, 0.0],
                },
            },
        },
        "baked": {"path": str(chest_glb)},
    }

    with _with_ctx(ctx):
        state = {**state, **ds.lod(state)}
        state = {**state, **ds.collider(state)}
        out = ds.pack(state)

    _assert_state_keys(out)
    pkg = out["package"]
    assert set(pkg["engines"]) == {"unity", "unreal", "godot", "generic"}
    _assert_under(pkg["dir"], ctx.dirs)
    assert Path(pkg["manifestPath"]).is_file()
    spec = pkg["deliverySpec"]
    assert (spec["category"], spec["platform"], spec["maxTriangles"]) == ("small_prop", "pc", 3000)
    assert len(spec["lodLevels"]) == len(state["lods"]["paths"]) == 3
    assert json.loads(Path(pkg["manifestPath"]).read_bytes())["deliverySpec"] == spec
    assert ctx.store.history(pkg["assetId"])[0]["operation"]["deliverySpec"] == spec
    from core_daemon.workflow.graphs import model_3d

    assert model_3d.digest({**state, **out})["deliverySpec"] == spec
    assert model_3d.digest({**state, "package": {"assetId": pkg["assetId"]}})["deliverySpec"] == spec
    assert "deliverySpec" not in model_3d.digest(state)
    assert file_digest(chest_glb) == orig_sha

    # Joints packaged via `joints.package`
    assert pkg["jointsPath"] and Path(pkg["jointsPath"]).is_file()
    joints_doc = json.loads(Path(pkg["jointsPath"]).read_text(encoding="utf-8"))
    assert len(joints_doc["joints"]) == 1
    j0 = joints_doc["joints"][0]
    assert j0["name"] == "Lid"
    assert j0["type"] == "hinge"
    assert j0["parent"] == "Base"
    assert j0["axis"] == [1.0, 0.0, 0.0]

    # Per-engine files, joints copy, bundles, and Chinese material notes
    for eng in ("unity", "unreal", "godot", "generic"):
        ef = pkg["files"][eng]
        assert len(ef["lods"]) == 3
        assert all(Path(p).is_file() for p in ef["lods"])
        assert Path(ef["colliders"]).is_file()
        assert ef["joints"] and Path(ef["joints"]).is_file()
        assert Path(ef["materialNotePath"]).is_file()
        assert _ZH_RE.search(ef["materialNote"])
    assert Path(pkg["files"]["godot"]["bundle"]).is_file()
    assert Path(pkg["files"]["unity"]["bundle"]).is_file()
    assert Path(pkg["files"]["unreal"]["bundle"]).is_file()
    root = Path(pkg["dir"])
    assert not list(root.glob("tex-*"))
    for eng in ("godot", "unity", "unreal"):
        assert pkg["files"][eng]["lods"] == [str(root / "model" / f"lod{i}.glb") for i in range(3)]
        assert not list((root / eng).glob("lod*.glb"))
    assert Path(pkg["files"]["generic"]["lod0"]).parent == root / "generic"
    assert not (root / "model" / "lod0.glb").samefile(state["lods"]["lod0Path"])

    # Unity URP material note specifically flags lack of transmission -> Alpha Blend fallback
    unity_note = pkg["materialNotes"]["unity"]
    assert "URP" in unity_note and ("透射" in unity_note or "transmission" in unity_note)
    assert "Alpha Blend" in unity_note or "透明混合" in unity_note

    # Verify real channel packing: Unreal DirectX normal G flipped vs OpenGL normal, Unity MetallicSmoothness RGBA, Godot ORM
    # Two texture sets (opaque ChestMetal + transparent LidIceGem) must be kept separate!
    assert len(pkg["textures"]["unity"]["sets"]) == 2
    u_nrm = np.asarray(Image.open(pkg["textures"]["unity"]["normal"]))
    ue_nrm = np.asarray(Image.open(pkg["textures"]["unreal"]["normal_dx"]))
    assert abs(int(u_nrm[0, 0, 1]) - 210) <= 2
    assert abs(int(ue_nrm[0, 0, 1]) - (255 - 210)) <= 2

    u_ms = Image.open(pkg["textures"]["unity"]["metallic_smoothness"])
    assert u_ms.mode == "RGBA"
    g_orm = Image.open(pkg["textures"]["godot"]["orm"])
    assert g_orm.mode == "RGB"

    # Delivered asset archived in store with joints stored
    assert ctx.store.asset(pkg["assetId"])["id"] == pkg["assetId"]
    assert len(ctx.store.joints(pkg["assetId"])) == 1

    # Another range on the same mesh reuses the import, and the library still gets the new joint.
    state["components"]["Lid"]["joint"]["range"] = [-120.0, 0.0]
    with _with_ctx(ctx):
        again = ds.pack(state)["package"]
    assert again["assetId"] == pkg["assetId"]
    assert ctx.store.joints(pkg["assetId"])[0]["range"] != j0["range"]
    del state["components"]["Lid"]["joint"]
    with _with_ctx(ctx):
        ds.pack(state)
    assert ctx.store.joints(pkg["assetId"]) == []


# ---------------------------------------------------------------------------
# 9. engine — throw-away project copy, skip when missing editor/project, never fails run
# ---------------------------------------------------------------------------

def test_engine_skips_without_project_or_editor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    publish_called = False

    def _forbid_publish(*args: Any, **kwargs: Any) -> Any:
        nonlocal publish_called
        publish_called = True
        raise AssertionError("publish.publish must not be called")

    monkeypatch.setattr(publish_mod, "publish", _forbid_publish)

    # 1. No projectPath
    ctx1 = FakeContext(tmp_path / "run_noproj")
    with _with_ctx(ctx1):
        out1 = ds.engine({"engines": ["unity"], "package": {"assetId": "glb-1"}})
    _assert_state_keys(out1)
    assert out1["engine"]["verified"] is False
    assert _ZH_RE.search(out1["engine"]["reason"])
    assert not publish_called
    assert ctx1.doubts == []  # no check was asked for

    # 2. projectPath set, editor NOT installed (`editor_path` raises)
    user_proj = tmp_path / "unity_proj"
    (user_proj / "ProjectSettings").mkdir(parents=True)
    (user_proj / "ProjectSettings" / "ProjectVersion.txt").write_text("m_EditorVersion: 2022.3\n", encoding="utf-8")

    def _no_editor(engine: str, store: Any = None) -> str:
        raise Problem(422, f"{engine} editor not found")

    monkeypatch.setattr(publish_mod, "editor_path", _no_editor)
    ctx2 = FakeContext(tmp_path / "run_noed")
    with _with_ctx(ctx2):
        out2 = ds.engine({
            "engines": ["unity"],
            "projectPath": str(user_proj),
            "package": {"assetId": "glb-1"},
        })
    _assert_state_keys(out2)
    assert out2["engine"]["verified"] is False
    assert _ZH_RE.search(out2["engine"]["reason"])
    assert not publish_called
    (doubt,) = ctx2.doubts
    assert doubt["nodeId"] == "engine" and "unity editor not found" in doubt["what"]


def test_an_import_check_that_was_configured_and_not_done_is_an_open_doubt(tmp_path, monkeypatch):
    unity, plain = tmp_path / "unity", tmp_path / "plain"
    (unity / "ProjectSettings").mkdir(parents=True)
    (unity / "ProjectSettings" / "ProjectVersion.txt").write_text("m_EditorVersion: 2022.3\n", encoding="utf-8")
    plain.mkdir()

    def editor(engine, store=None):
        if engine == "godot":
            raise Problem(422, "godot editor not found")
        return "fake-editor"

    monkeypatch.setattr(publish_mod, "editor_path", editor)
    monkeypatch.setattr(ds, "_project_copy_bytes", lambda path: ds.MAX_PROJECT_COPY_BYTES + 1)
    package = {"assetId": "glb-1"}
    for number, (state, told) in enumerate([
        ({"engines": ["unity"], "projectPath": str(tmp_path / "gone"), "package": package}, "工程路径不存在"),
        ({"engines": [], "projectPath": str(plain), "package": package}, "没有可本地验证的编辑器"),
        ({"engines": ["godot"], "projectPath": str(plain), "package": package}, "godot editor not found"),
        ({"engines": ["unity"], "projectPath": str(unity), "package": package}, "请在引擎中手动导入检查"),
    ]):
        ctx = FakeContext(tmp_path / f"run{number}")
        with _with_ctx(ctx):
            result = ds.engine(state)["engine"]
        assert result["verified"] is False and told in result["reason"]
        assert [d["what"] for d in ctx.doubts] == [result["reason"]] and ctx.doubts[0]["nodeId"] == "engine"


def test_an_editor_that_is_missing_among_several_is_not_passed_over(tmp_path, monkeypatch):
    project = tmp_path / "plain"
    project.mkdir()

    def editor(engine, store=None):
        if engine == "godot":
            raise Problem(422, "godot editor not found")
        return "fake-editor"

    monkeypatch.setattr(publish_mod, "editor_path", editor)
    monkeypatch.setattr(publish_mod, "publish", lambda store, ident, target, **kw: {"status": "succeeded"})
    monkeypatch.setattr(ds, "_verify_import_receipt", lambda *a: None)
    ctx = FakeContext(tmp_path / "run")
    with _with_ctx(ctx):
        result = ds.engine({"engines": ["unity", "godot"], "projectPath": str(project), "package": {"assetId": "a"}})["engine"]
    assert result["results"]["unity"]["verified"] and not result["verified"]
    assert "godot editor not found" in ctx.doubts[0]["what"]


def test_engine_imports_into_throwaway_copy_and_never_touches_user_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_proj = tmp_path / "user_godot_game"
    user_proj.mkdir(parents=True)
    (user_proj / "project.godot").write_text("[application]\nconfig/name=\"UserGame\"\n", encoding="utf-8")
    (user_proj / "main.gd").write_text("extends Node3D\n", encoding="utf-8")
    # Heavy cache dir that should be skipped when copying
    (user_proj / ".godot").mkdir()
    (user_proj / ".godot" / "cache.bin").write_bytes(b"\x01\x02\x03")

    def _snapshot(root: Path) -> dict[str, bytes]:
        return {
            str(p.relative_to(root)): p.read_bytes()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    before_snap = _snapshot(user_proj)

    seen_targets: list[Path] = []

    monkeypatch.setattr(publish_mod, "editor_path", lambda eng, store=None: f"/fake/{eng}")

    def _fake_publish(store: Any, asset_id: str, engine: str, **kwargs: Any) -> dict[str, Any]:
        target = Path(kwargs["project_path"]).resolve()
        seen_targets.append(target)
        assert target != user_proj.resolve(), "engine node MUST NOT publish into the user's project!"
        assert (target / "project.godot").is_file()
        assert not (target / ".godot").exists()
        # Simulate engine writing imported files into the copy
        out_asset = target / "assets" / "assetstudio" / "imported.tscn"
        out_asset.parent.mkdir(parents=True, exist_ok=True)
        out_asset.write_bytes(b"imported")
        return {"status": "succeeded", "target": engine, "assetId": asset_id, "path": str(out_asset), "meshes": 1,
                "files": {str(out_asset): file_digest(out_asset)}}

    monkeypatch.setattr(publish_mod, "publish", _fake_publish)

    ctx = FakeContext(tmp_path / "run_ok")
    with _with_ctx(ctx):
        out = ds.engine({
            "engines": ["godot"],
            "projectPath": str(user_proj),
            "package": {"assetId": "glb-delivered"},
        })

    _assert_state_keys(out)
    assert out["engine"]["verified"] is True
    assert out["engine"]["scope"] == "lod0_import"
    assert out["engine"]["packageVerified"] is False
    assert len(seen_targets) == 1
    _assert_under(seen_targets[0], ctx.dirs)
    # User project is 100% untouched
    assert _snapshot(user_proj) == before_snap
    assert ctx.doubts == []


def test_engine_failure_sets_verified_false_and_doubt_without_failing_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_proj = tmp_path / "user_unity"
    (user_proj / "ProjectSettings").mkdir(parents=True)
    (user_proj / "ProjectSettings" / "ProjectVersion.txt").write_text("m_EditorVersion: 6000.0\n", encoding="utf-8")

    monkeypatch.setattr(publish_mod, "editor_path", lambda eng, store=None: "/fake/Unity.exe")

    def _fail_publish(*args: Any, **kwargs: Any) -> Any:
        raise Problem(500, "Unity batchmode exited with code 1")

    monkeypatch.setattr(publish_mod, "publish", _fail_publish)

    ctx = FakeContext(tmp_path / "run_fail")
    with _with_ctx(ctx):
        out = ds.engine({
            "engines": ["unity"],
            "projectPath": str(user_proj),
            "package": {"assetId": "glb-delivered"},
        })

    _assert_state_keys(out)
    assert out["engine"]["verified"] is False
    assert _ZH_RE.search(out["engine"]["reason"])
    assert len(ctx.doubts) == 1
    assert _ZH_RE.search(ctx.doubts[0]["what"])


# ---------------------------------------------------------------------------
# 10. End-to-end LangGraph delivery pipeline (`gates.build`) incl. 2-rework QA cap
# ---------------------------------------------------------------------------

def _build_delivery_graph():
    nodes = (
        NodeSpec("arc", "归档高模", "delivery", fn=ds.arc, review=ds.review_arc, next="repair"),
        NodeSpec("repair", "几何修复", "delivery", fn=ds.repair, review=ds.review_repair, next="retopo"),
        NodeSpec("retopo", "四边面重拓扑", "delivery", fn=ds.retopo, review=ds.review_retopo, next="bake"),
        NodeSpec("bake", "贴图烘焙", "delivery", fn=ds.bake, review=ds.review_bake, next="lod"),
        NodeSpec("lod", "多级 LOD", "delivery", fn=ds.lod, review=ds.review_lod, next="collider"),
        NodeSpec("collider", "碰撞体", "delivery", fn=ds.collider, review=ds.review_collider, next="qa"),
        NodeSpec(
            "qa",
            "交付体检",
            "delivery",
            fn=ds.qa,
            review=ds.review_qa,
            judge=ds.judge_qa,
            apply=ds.apply_qa,
            route=ds.route_qa,
            next="pack",
            routes=("retopo",),
        ),
        NodeSpec("pack", "引擎打包", "delivery", fn=ds.pack, review=ds.review_pack, next="engine"),
        NodeSpec("engine", "引擎验证", "delivery", fn=ds.engine, review=ds.review_engine),
    )
    graph_spec = GraphSpec(name="main", state=Model3DState, entry="arc", nodes=nodes)
    defn = WorkflowDefinition(
        id="model_3d.standard", domain="model_3d",
        label="3D Delivery",
        graphs={"main": graph_spec},
        stages=(StageSpec("delivery", "交付"),),
        key_stops=frozenset(),
        every_stops=frozenset(),
        digest=lambda s: {"assetId": (s.get("package") or {}).get("assetId"), "passed": s.get("passed")},
    )
    return gates.build(graph_spec, defn).compile(checkpointer=MemorySaver())


def test_end_to_end_delivery_graph_never_replays_rejected_minimum_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A bridge which cannot reduce the 20 distinct boxes must not delete any of them.
    dense = _make_multi_box_glb(tmp_path / "inputs" / "stubborn.glb", 20, tex_size=512)
    retopo_targets: list[int] = []

    real = blender.run

    def _stubborn_retopo(script: Path, args: list[Any], **kwargs: Any) -> str:
        if script.name != "blender_refine.py":
            return real(script, args, **kwargs)
        cfg = json.loads(args[2])
        retopo_targets.append(int(cfg["targetFaces"]))
        shutil.copyfile(args[0], args[1])
        return ""

    def _pass_bake(high_p: Path, low_p: Path, out_glb: Path, resolution: int, work_dir: Path, **kwargs: Any) -> dict[str, Any]:
        shutil.copyfile(low_p, out_glb)
        return {"ok": True, "resolution": resolution, "parts": []}

    monkeypatch.setattr(blender, "run", _stubborn_retopo)
    monkeypatch.setattr(ds, "_run_blender_high_to_low_bake", _pass_bake)
    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", _matching_roundtrip_probe)
    monkeypatch.setattr(
        material_process,
        "run_light_check",
        lambda glb, out_d, **kw: {"passed": True, "failures": [], "untexturedParts": []},
    )

    app = _build_delivery_graph()
    ctx = FakeContext(tmp_path / "run_e2e")
    initial: Model3DState = {
        "name": "StubbornProp",
        "assetType": "rigid_assembly",
        "engines": ["generic", "unity"],
        "budget": {"category": "small_prop", "platform": "pc", "maxTriangles": 150},
        "bestAssembly": {"glbPath": str(dense)},
        "qaRound": 0,
        "history": [],
    }
    with _with_ctx(ctx):
        final = app.invoke(initial, config={"configurable": {"thread_id": "deliver-e2e-1"}})

    # The revised budget still clamps to the same Blender minimum.
    assert retopo_targets == [500]
    assert final["qaRound"] == 0
    assert final["passed"] is False
    assert any(f["check"] == "topology" and "triangle_budget" in f["what"] for f in final["qa"]["faults"])
    assert final["package"]["assetId"]
    assert ctx.store.list_assets() == []
    assert ctx.store.asset(final["package"]["assetId"])["workflowIntermediate"] is True
    assert final["engine"]["verified"] is False  # no projectPath configured
    # Plain-Chinese doubt recorded for remaining QA fault(s)
    assert any(d.get("nodeId") == "qa" and _ZH_RE.search(d.get("what") or "") for d in ctx.doubts)


def test_qa_surfaces_export_roundtrip_and_light_check_faults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_glb = _make_clean_box_glb(
        tmp_path / "inputs" / "crate.glb", size=(0.3, 0.3, 0.3), subdiv=2, tex_size=1024
    )
    ctx = FakeContext(tmp_path / "run_rt_light")
    state: Model3DState = {
        "name": "Crate",
        "assetType": "rigid_assembly",
        "engines": ["unity"],
        "budget": {"category": "small_prop", "platform": "pc", "maxTriangles": 3000},
        "baked": {"path": str(src_glb)},
    }
    with _with_ctx(ctx):
        state = {**state, **ds.lod(state)}
        state = {**state, **ds.collider(state)}

    def _broken_roundtrip(glb_path: Path, work_dir: Path, engines: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        rows = _matching_roundtrip_probe(glb_path, work_dir, engines)
        # Reimport lost half its triangles and renamed a part -> real stage_quality.check_export_roundtrip failure!
        rows[0]["reimported"]["triangles"] = max(1, rows[0]["expected"]["triangles"] // 2)
        rows[0]["reimported"]["names"] = ["WrongName"]
        return rows

    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", _broken_roundtrip)
    monkeypatch.setattr(
        material_process,
        "run_light_check",
        lambda glb, out_d, **kw: {
            "passed": False,
            "failures": ["uv seam visible under raking light"],
            "untexturedParts": ["Crate"],
        },
    )

    with _with_ctx(ctx):
        out = ds.qa(state)
    faults = out["qa"]["faults"]
    assert out["qa"]["passed"] is False
    assert any(f["check"] == "export_roundtrip" and "counts_preserved" in f["what"] for f in faults)
    assert any(f["check"] == "export_roundtrip" and "names_preserved" in f["what"] for f in faults)
    assert any(f["check"] == "light_check" and f["part"] == "Crate" and f["fix"] == "none" for f in faults)
    assert ds.judge_qa(out)["action"] == "approve"
    assert not any(o["action"] == "revise" for o in ds.review_qa(out)["options"])


def test_roundtrip_probe_stages_driver_and_rejects_partial_reply(tmp_path, monkeypatch):
    model = _make_clean_box_glb(tmp_path / "crate.glb")
    status = "ok"
    stages = []

    def fake_run(source, config, *, cwd, what, writes, **kwargs):
        compile(source, "probe", "exec")
        assert writes == [Path(config["out"])]
        assert config["pairs"] == [["unity", "fbx"], ["godot", "glb"]] and config["source"] == str(model)
        stage = Path(config["work"])
        stages.append(stage)
        assert stage == cwd and stage.parent == output.resolve()
        (stage / "base.blend").write_bytes(b"scratch")
        for engine, fmt in config["pairs"]:
            directory = stage / f"{engine}_{fmt}"
            directory.mkdir()
            (directory / f"lod0.{fmt}").write_bytes(fmt.encode())
        rows = [{"engine": e, "format": f} for e, f in config["pairs"]]
        if status == "timeout":
            raise blender.TimedOut(what)
        if status == "missing":
            raise blender.BlenderError(what)  # as `blender.run` answers when a file of `writes` is not there
        Path(config["out"]).write_text(json.dumps({"ok": True, "rows": rows[:1] if status == "partial" else rows}))
        return ""

    monkeypatch.setattr(blender, "run_source", fake_run)
    engines = ["unity", "godot"]
    output = tmp_path / "fresh" / "roundtrip"
    assert len(ds._run_export_roundtrip_probe(model, output, engines)) == 2
    assert (output / "probe_work" / "unity_fbx" / "lod0.fbx").read_bytes() == b"fbx"
    assert (output / "roundtrip_probe.json").is_file()
    assert not list(output.rglob("*.glb"))
    for status in ("partial", "timeout", "missing"):
        # A stale success receipt cannot make a failed attempt look good.
        with pytest.raises(ProductionError):
            ds._run_export_roundtrip_probe(model, output, engines)
    assert all(not directory.exists() for directory in stages)
    assert (output / "probe_work" / "unity_fbx" / "lod0.fbx").read_bytes() == b"fbx"


def test_bake_never_matches_parts_by_position(tmp_path, monkeypatch):
    high = _make_clean_box_glb(tmp_path / "high.glb", name="Frame")
    low = _make_clean_box_glb(tmp_path / "low.glb", name="Window")
    monkeypatch.setattr(ds, "_run_blender_high_to_low_bake", lambda *a, **k: pytest.fail("bad mesh pair"))
    with _with_ctx(FakeContext(tmp_path / "run")), pytest.raises(ValueError, match="Window"):
        ds.bake({
            "assetType": "rigid_assembly",
            "budget": {"category": "small_prop", "platform": "pc"},
            "master": {"path": str(high)},
            "low": {"path": str(low), "retopo": True},
        })


def test_shared_albedo_keeps_distinct_material_stacks_and_detects_lost_transmission(tmp_path):
    high = _make_thin_and_transparent_glb(tmp_path / "high.glb")
    doc = _load_glb(high)
    body, ice = doc.gltf["materials"]
    ice.pop("extensions")
    ice.pop("alphaMode")
    ice["pbrMetallicRoughness"] = dict(body["pbrMetallicRoughness"])
    low = tmp_path / "low.glb"
    low.write_bytes(_dump_glb(doc))
    raw, _ = ds._extract_glb_textures_for_pack(low, tmp_path / "textures")
    assert len(raw["sets"]) == 2
    assert "normal" in raw["sets"][0]["files"]
    assert "normal" not in raw["sets"][1]["files"]
    report = ds._inspect_transparent_separation(high, [low])
    assert not report["separated"]
    assert any("GlassPane" in issue and "transmission" in issue for issue in report["issues"])


def test_lod_and_collider_are_separate_steps_and_a_missing_level_is_not_duplicated(tmp_path, monkeypatch):
    model = _make_clean_box_glb(tmp_path / "box.glb", subdiv=4)
    state = {"assetType": "rigid_assembly", "budget": {"category": "small_prop", "platform": "pc"}, "baked": {"path": str(model)}}
    attempts = []
    real = collider_decomp.build_model_colliders
    monkeypatch.setattr(collider_decomp, "build_model_colliders", lambda parts: (attempts.append(parts), real(parts))[1])
    with _with_ctx(FakeContext(tmp_path / "run")):
        state.update(ds.lod(state))
        assert not attempts
        state.update(ds.collider(state))
        assert len(attempts) == 1 and state["colliders"]["colliders"]
        Path(state["lods"]["paths"][1]).unlink()
        with pytest.raises(Problem) as error:
            ds.pack(state)
        assert error.value.code == "INCOMPLETE_LOD_CHAIN"


def test_levels_that_cannot_be_rebuilt_from_the_recipe_stop_instead_of_being_decimated(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import module_lods

    model = _make_clean_box_glb(tmp_path / "box.glb", subdiv=4)
    state = {"assetType": "rigid_assembly", "budget": {"category": "small_prop", "platform": "pc"},
             "baked": {"path": str(model)}, "modulePlan": {"titles": {}}}

    def broken(*args):
        raise ValueError("missing LOD prototype")

    monkeypatch.setattr(module_lods, "build", broken)
    ctx = FakeContext(tmp_path / "run")
    with _with_ctx(ctx):
        with pytest.raises(Problem) as error:
            ds.lod(state)
        assert error.value.code == "WORKFLOW_LOD_FAILED" and "missing LOD prototype" in str(error.value)
        # A model that was not built from recipes has none to rebuild from: reducing its mesh is the way by design.
        monkeypatch.setattr(module_lods, "build", lambda *args: None)
        assert len(ds.lod(state)["lods"]["paths"]) == 3


def test_damaged_legacy_lod_reuses_bake_without_overwriting_any_input(tmp_path):
    model = _make_clean_box_glb(tmp_path / "box.glb", subdiv=2)
    digest = file_digest(model)
    state = {
        "assetType": "rigid_assembly",
        "budget": {"category": "small_prop", "platform": "pc"},
        "baked": {"path": str(model), "sha256": digest, "pendingPaint": False},
    }
    with _with_ctx(FakeContext(tmp_path / "run")):
        state.update(ds.lod(state))
        state["low"] = {"method": "analytic"}
        state["components"] = {"body": {"placements": []}}
        old = state["lods"]
        for level in old["levels"]:
            del level["sha256"]
        broken = Path(old["lod0Path"])
        (broken.parent / "_base" / broken.name).unlink()
        broken.write_bytes(b"\x00" * broken.stat().st_size)
        before = file_digest(broken)
        output = ds.collider(state)
        restored = output["lods"]
        assert restored["recoveredLevels"] == [0]
        assert restored["dir"] != old["dir"] and restored["lod0Path"] == restored["paths"][0]
        assert restored["levels"][0]["sha256"] == digest
        assert all(level["path"] == p and file_digest(Path(p)) == level["sha256"]
                   for p, level in zip(restored["paths"], restored["levels"], strict=True))
        assert file_digest(broken) == before and file_digest(model) == digest
        assert "sha256" not in old["levels"][0]
        model.write_bytes(b"\x00" * model.stat().st_size)
        with pytest.raises(Problem) as blocked:
            ds.qa(state)
        assert blocked.value.code == "LOD_INTEGRITY"
        with pytest.raises(Problem) as blocked:
            ds.lod(state)
        assert blocked.value.code == "LOD_INTEGRITY"


def test_signed_lods_recover_exact_far_level_and_reject_wrong_inspection(tmp_path):
    model = _make_clean_box_glb(tmp_path / "box.glb", subdiv=2)
    state = {"assetType": "rigid_assembly", "budget": {"category": "small_prop", "platform": "pc"}, "baked": {"path": str(model)}}
    with _with_ctx(FakeContext(tmp_path / "run")):
        state.update(ds.lod(state))
        lods = state["lods"]
        expected = [lv["sha256"] for lv in lods["levels"]]
        bad = Path(lods["paths"][2])
        bad.write_bytes(b"\x00" * bad.stat().st_size)
        restored = ds.collider(state)
        assert restored["lods"]["recoveredLevels"] == [2]
        assert [lv["sha256"] for lv in restored["lods"]["levels"]] == expected
        (bad.parent / "_base" / bad.name).write_bytes(bad.read_bytes())
        with pytest.raises(Problem) as blocked:
            ds.pack(state)
        assert blocked.value.code == "LOD_INTEGRITY"
        state.update(restored)
        state["qa"] = {"modelSha256": expected[0], "lodSha256": [*expected[:2], "0" * 64]}
        with pytest.raises(Problem) as blocked:
            ds.pack(state)
        assert blocked.value.code == "LOD_INTEGRITY"


def test_pack_promotes_same_lod0_only_after_acceptance(tmp_path):
    model = _make_clean_box_glb(tmp_path / "crate.glb", subdiv=2)
    state = {
        "name": "crate",
        "assetType": "rigid_assembly",
        "baked": {"path": str(model)},
        "budget": {"category": "small_prop", "platform": "pc", "texMax": 512},
    }
    ctx = FakeContext(tmp_path / "run")
    with _with_ctx(ctx):
        state.update(ds.lod(state))
        state.update(ds.collider(state))
        draft = ds.pack({**state, "passed": False})["package"]
        assert ctx.store.list_assets() == []
        final = ds.pack({**state, "passed": True})["package"]
    assert draft["assetId"] == final["assetId"]
    assert [asset["id"] for asset in ctx.store.list_assets()] == [final["assetId"]]


def test_the_reason_an_import_was_refused_for_is_told_with_the_run(tmp_path, monkeypatch):
    project = tmp_path / "game"
    project.mkdir()
    (project / "Game.uproject").write_text("{}")
    monkeypatch.setattr(publish_mod, "editor_path", lambda *a, **kw: "fake-editor")
    calls = []

    def refused(store, ident, target, **kw):
        calls.append(target)
        raise Problem(503, "the Unreal import plugin is not there")

    monkeypatch.setattr(publish_mod, "publish", refused)
    state = {"engines": ["unreal", "godot"], "projectPath": str(project), "package": {"assetId": "sample"}}
    ctx = FakeContext(tmp_path / "run")
    with _with_ctx(ctx):
        result = ds.engine(state)["engine"]
        assert not result["verified"] and not result["results"]["godot"]["verified"]
        assert "the Unreal import plugin is not there" in result["results"]["unreal"]["reason"]
        (doubt,) = ctx.doubts
        assert "the Unreal import plugin is not there" in doubt["what"] and doubt["nodeId"] == "engine"
        assert not ds.engine({**state, "passed": False})["engine"]["verified"]
    assert calls == ["unreal"]


def test_end_to_end_delivery_graph_clean_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean = _make_clean_box_glb(
        tmp_path / "inputs" / "clean_prop.glb", size=(0.3, 0.3, 0.3), subdiv=2, tex_size=1024
    )
    orig_sha = file_digest(clean)
    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", _matching_roundtrip_probe)
    monkeypatch.setattr(
        material_process,
        "run_light_check",
        lambda glb, out_d, **kw: {"passed": True, "failures": [], "untexturedParts": []},
    )

    app = _build_delivery_graph()
    ctx = FakeContext(tmp_path / "run_clean_e2e")
    initial: Model3DState = {
        "name": "CleanProp",
        "assetType": "rigid_assembly",
        "engines": ["generic", "godot"],
        "budget": {"category": "small_prop", "platform": "pc", "maxTriangles": 3000},
        "bestAssembly": {"glbPath": str(clean)},
        "qaRound": 0,
        "history": [],
    }
    with _with_ctx(ctx):
        final = app.invoke(initial, config={"configurable": {"thread_id": "deliver-e2e-clean"}})

    assert final["master"]["version"] == 1
    assert final["repaired"]["skipped"] is True
    assert final["low"]["retopo"] is False
    assert final["baked"]["skipped"] is True
    assert [asset["id"] for asset in ctx.store.list_assets()] == [final["package"]["assetId"]]
    assert len(final["lods"]["paths"]) == 3
    assert final["colliders"]["pieceCount"] >= 1
    assert final["qa"]["passed"] is True
    assert final["passed"] is True
    assert Path(final["package"]["files"]["godot"]["bundle"]).is_file()
    assert final["engine"]["verified"] is False
    assert file_digest(clean) == orig_sha
    assert ctx.doubts == []

