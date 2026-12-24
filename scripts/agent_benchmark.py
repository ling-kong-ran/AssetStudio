"""Agent 3D modeling benchmark suite (M7).

Compares four modeling rows on the same 4-view reference sheets:
  A: Overall voxel_carve (sdf_smooth_sigma=0) + direct held-out fidelity scoring
  B: Tripo single-image generation on its website, which the desktop app operates with the user's own login
  C: Local agent CLI modeling via M4 launcher WITHOUT modeling skills (include_skills=false)
  D: Local agent CLI modeling via M4 launcher WITH modeling skills (include_skills=true)

Reuses `core_daemon.fidelity_benchmark` for ground-truth reference rendering (studio + concept)
and bbox-normalized 3D surface error (`dense_mesh_metrics`).

Usage:
  python scripts/agent_benchmark.py --out docs/fidelity [--rows A,C,D] [--cases ...]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from core_daemon import agent_model_jobs, blender, fidelity, fidelity_benchmark as fb, provider_login
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store

REPO = Path(__file__).resolve().parent.parent
AI_FIXTURES_DIR = REPO / "tests" / "fixtures" / "agent_benchmark"
VALID_ROWS = ("A", "B", "C", "D")
SITE = "tripo"
SITE_WAIT_S = 900.0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


_MESH_SCRIPT = """
import json, sys
import bpy, bmesh
import numpy as np

cfg = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
if cfg["source"].lower().endswith(".blend"):
    bpy.ops.wm.open_mainfile(filepath=cfg["source"])
else:
    bpy.ops.import_scene.gltf(filepath=cfg["source"])
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
vs, fs, off = [], [], 0
for o in [x for x in bpy.context.scene.objects if x.type == "MESH" and not x.hide_render]:
    eo = o.evaluated_get(deps); me = eo.to_mesh(); bm = bmesh.new(); bm.from_mesh(me)
    bm.transform(o.matrix_world); bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bm.verts.ensure_lookup_table()
    vs.extend([(v.co.x, v.co.y, v.co.z) for v in bm.verts])
    fs.extend([(f.verts[0].index + off, f.verts[1].index + off, f.verts[2].index + off) for f in bm.faces])
    off += len(bm.verts); bm.free(); eo.to_mesh_clear()
np.savez_compressed(cfg["out"], verts=np.asarray(vs, dtype=np.float32), faces=np.asarray(fs, dtype=np.int32))
"""


def _extract_mesh_npz(blend_or_glb: Path, out_npz: Path, tmp_dir: Path) -> Path:
    """Export triangulated world-space verts & faces from a .blend or .glb into `.npz` for `dense_mesh_metrics`."""
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    blender.run_source(_MESH_SCRIPT, {"source": str(blend_or_glb), "out": str(out_npz)}, cwd=tmp_dir,
                       what="Mesh export", writes=[out_npz], timeout=120)
    return out_npz


def prepare_cases(out_dir: Path, case_filter: set[str] | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    """Build the 8 GT reference cases (reusing `fidelity_benchmark`) + any AI fixture sheets."""
    with fb.default_models() as defaults:
        return _prepare_cases(out_dir, case_filter, defaults)


def _prepare_cases(out_dir: Path, case_filter: set[str] | None, defaults: list[Path]) -> tuple[list[dict[str, Any]], list[str]]:
    refs_dir = out_dir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    notes: list[str] = []

    for glb in defaults:
        if not glb.is_file():
            notes.append(f"真值模型缺失，跳过：{glb.name}")
            continue
        want_styles = [
            st for st in fb.REFERENCE_STYLES
            if case_filter is None or f"{glb.stem}_{st}" in case_filter or glb.stem in case_filter
        ]
        if not want_styles:
            continue

        model_dir = refs_dir / glb.stem
        gt_mesh_npz = model_dir / "gt_mesh.npz"
        render_meta_p = model_dir / "renders" / "bench_meta.json"
        studio_sheet = model_dir / "ref_studio.png"
        concept_sheet = model_dir / "ref_concept.png"

        need_render = not (studio_sheet.is_file() and concept_sheet.is_file())
        if need_render:
            variants = [
                {"name": "gt", "label": "ground truth"},
                {"name": "ref_concept", "style": "concept", "points": False},
            ]
            meta = fb.run_blender(
                glb,
                model_dir / "renders",
                variants,
                width=512,
                height=384,
                samples=8,
                points=2000,
                timeout=240.0,
            )
            vmeta = meta["variants"]
            fb.compose_reference_sheet(vmeta["gt"]["renders"], studio_sheet)
            fb.compose_reference_sheet(vmeta["ref_concept"]["renders"], concept_sheet)

        if not gt_mesh_npz.is_file():
            fb.run_blender(
                glb,
                model_dir / "meshes",
                [{"name": "gt", "export_mesh": str(gt_mesh_npz), "render": False, "points": False}],
                width=256,
                height=256,
                samples=4,
                points=0,
                timeout=120.0,
            )

        for st in want_styles:
            sheet_p = studio_sheet if st == "studio" else concept_sheet
            cases.append({
                "id": f"{glb.stem}_{st}",
                "kind": "ground_truth",
                "model": glb.stem,
                "style": st,
                "refSheet": str(sheet_p),
                "gtMeshNpz": str(gt_mesh_npz) if gt_mesh_npz.is_file() else None,
            })

    # Discover optional AI-drawn 4-view fixtures
    ai_files: list[Path] = []
    if AI_FIXTURES_DIR.is_dir():
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
            ai_files.extend(sorted(AI_FIXTURES_DIR.glob(ext)))
    if not ai_files:
        notes.append("tests/fixtures/agent_benchmark/ 目录暂无 AI 四视图样本，AI 用例已跳过。")
    else:
        for p in ai_files:
            cid = f"ai_{p.stem}"
            if case_filter is None or cid in case_filter or p.stem in case_filter:
                cases.append({
                    "id": cid,
                    "kind": "ai_sheet",
                    "model": p.stem,
                    "style": "ai",
                    "refSheet": str(p.resolve()),
                    "gtMeshNpz": None,
                })

    return cases, notes


async def _call_mcp_tool(mcp, action: str, params: dict[str, Any]) -> dict[str, Any]:
    res = await mcp.call_tool("model_3d", {"action": action, "params": params})
    blocks = res[0] if isinstance(res, tuple) else res
    return json.loads(blocks[0].text)


def _compute_3d_error(gt_npz: str | None, cand_path: Path | None, work_dir: Path) -> dict[str, Any]:
    if not gt_npz or not Path(gt_npz).is_file() or cand_path is None or not cand_path.is_file():
        return {"chamfer3dPct": None, "fscore1Pct": None, "fscore2Pct": None}
    try:
        cand_npz = _extract_mesh_npz(cand_path, work_dir / "cand_mesh.npz", work_dir)
    except blender.BlenderError as exc:
        return {"chamfer3dPct": None, "fscore1Pct": None, "fscore2Pct": None, "error3d": exc.user_message}
    m = fb.dense_mesh_metrics(gt_npz, cand_npz, n=30000)
    return {
        "chamfer3dPct": m.get("chamferPct"),
        "fscore1Pct": m.get("fscore1"),
        "fscore2Pct": m.get("fscore2"),
    }


def run_row_a(store: Store, case: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Row A: overall voxel_carve (sdf_smooth_sigma=0) -> fit_iso_camera -> held-out audit_diff."""
    t0 = time.monotonic()
    mcp = create_compact_mcp(store)
    sid = f"bench_A_{case['id']}"
    ref_sheet = case["refSheet"]
    work_dir = out_dir / "runs" / "A" / case["id"]
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        r_carve = asyncio.run(
            _call_mcp_tool(
                mcp,
                "blender_session",
                {
                    "session_id": sid,
                    "op": "voxel_carve",
                    "ref_4view_path": ref_sheet,
                    "resolution": 80,
                    "sdf_smooth_sigma": 0.0,
                    "run_topo_audit": False,
                },
            )
        )
        if not r_carve.get("ok"):
            raise RuntimeError(f"voxel_carve failed: {r_carve}")

        r_iso = asyncio.run(
            _call_mcp_tool(
                mcp,
                "blender_session",
                {
                    "session_id": sid,
                    "op": "fit_iso_camera",
                    "ref_4view_path": ref_sheet,
                    "iso_max_evals": 24,
                },
            )
        )
        if not r_iso.get("ok"):
            raise RuntimeError(f"fit_iso_camera failed: {r_iso}")

        r_audit = asyncio.run(
            _call_mcp_tool(
                mcp,
                "blender_session",
                {
                    "session_id": sid,
                    "op": "audit_diff",
                    "ref_4view_path": ref_sheet,
                    "render_width": 512,
                    "render_height": 384,
                    "samples": 8,
                },
            )
        )
        if not r_audit.get("ok"):
            raise RuntimeError(f"audit_diff failed: {r_audit}")

        data = r_audit["data"]
        fid = data.get("fidelity") or {}
        iso_ov = float(((fid.get("perView") or {}).get("iso") or {}).get("overall") or 0.0)
        ortho_geo = float(fid.get("orthoGeometryScore") or 0.0)
        ceil = float(((fid.get("reference") or {}).get("geometryCeiling")) or 0.0)
        passed = bool(fid.get("isoScored") and iso_ov >= 90.0 and ortho_geo >= min(90.0, max(0.0, ceil - 2.0)))

        vc = r_carve["data"].get("voxelCarve") or {}
        scene_info = data.get("scene") or {}
        lod0_tris = int(
            scene_info.get("triangles")
            or scene_info.get("totalTriangles")
            or (int(vc.get("quadCount") or 0) * 2)
            or (int(vc.get("faces") or 0) * 2)
            or sum(int(o.get("triangles") or 0) for o in (scene_info.get("objects") or []) if isinstance(o, dict))
        )
        quad_ratio = float(vc.get("quadRatio") or 1.0)

        blend_p = Path(data.get("blendPath") or "")
        err3d = _compute_3d_error(case.get("gtMeshNpz"), blend_p if blend_p.is_file() else None, work_dir)
        return {
            "case": case["id"],
            "row": "A",
            "status": "ok",
            "isoOverall": round(iso_ov, 2),
            "orthoGeometry": round(ortho_geo, 2),
            "ceiling": round(ceil, 2),
            "passed": passed,
            "rounds": 1,
            "elapsedSec": round(time.monotonic() - t0, 1),
            "lod0Triangles": lod0_tris,
            "quadRatio": round(quad_ratio, 4),
            **err3d,
            "renders": data.get("captures") or {},
            "fidelitySheet": fid.get("sheetPath"),
        }
    except Exception as exc:
        return {
            "case": case["id"],
            "row": "A",
            "status": "failed",
            "reason": str(exc),
            "elapsedSec": round(time.monotonic() - t0, 1),
        }


def _iso_input(ref_sheet: str, out_path: Path) -> Path:
    """The sheet's iso panel as the image-to-3D input: cropped to the object, cast shadow and backdrop
    replaced by white (a generator would otherwise model the floor shadow as geometry)."""
    rgb, mask = fidelity.load_reference_views(ref_sheet)["iso"]
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0, 255)
    mask = np.asarray(mask, dtype=bool)
    if int(mask.sum()) < 64:
        raise RuntimeError("the iso panel of the reference sheet is empty")
    h, w = mask.shape
    keep = ndimage.binary_dilation(mask, iterations=max(2, int(round(0.006 * max(h, w)))))
    alpha = ndimage.gaussian_filter(keep.astype(np.float32), 1.2)[..., None]
    img = rgb * alpha + 255.0 * (1.0 - alpha)
    ys, xs = np.nonzero(keep)
    pad = int(round(0.06 * max(xs.max() - xs.min(), ys.max() - ys.min())))
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + 1 + pad)
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + 1 + pad)
    im = Image.fromarray(img[y0:y1, x0:x1].astype(np.uint8))
    if min(im.size) < 512:  # Tripo needs >= 256 px; give it some margin
        f = 512.0 / min(im.size)
        im = im.resize((int(round(im.width * f)), int(round(im.height * f))), Image.LANCZOS)
    im.save(out_path)
    return out_path


def _generate_on_site(store: Store, picture: Path) -> dict[str, Any]:
    """The desktop app's result for one picture (see desktop/main.cjs runProviderJob)."""
    ident = f"bench_B_{uuid.uuid4().hex}"
    store.submit(ident, {"type": "provider.automate", "provider": SITE, "prompt": "", "imagePath": str(picture.resolve())})
    deadline = time.monotonic() + SITE_WAIT_S
    while (job := store.job(ident))["status"] not in ("succeeded", "failed"):
        if time.monotonic() > deadline:
            # A generation spends the user's credits, so none stays in the queue for later.
            taken = not store.withdraw(ident, "基准测试已停止等待")
            raise RuntimeError(f"等待 {provider_login.SITES[SITE]['label']} 超时"
                               + ("，网站上的任务可能还在进行" if taken else "，桌面版没有接任务"))
        time.sleep(0.5)
    return job["result"]


def run_row_b(store: Store, case: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Row B: Tripo's website, operated by the desktop app like for every other generation.

    The desktop app only takes tasks from the library it has open, through the service it started itself. A benchmark in its
    own process with its own library is therefore not reached by it, and the row says so."""
    site = provider_login.SITES[SITE]["label"]

    def not_run(reason: str) -> dict[str, Any]:
        return {"case": case["id"], "row": "B", "status": "未运行", "reason": reason}

    if not store.provider_worker()["online"]:
        return not_run(f"桌面版没有连到基准测试的资料库：{site} 网页生成由桌面版在它自己打开的资料库里执行，单独运行的基准测试够不到它的任务队列")
    if provider_login.check(store, SITE) is False:
        return not_run(f"桌面版里没有登录 {site}")
    t0 = time.monotonic()
    work_dir = out_dir / "runs" / "B" / case["id"]
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        made = _generate_on_site(store, _iso_input(case["refSheet"], work_dir / "tripo_input.png"))
        if made.get("code") == "LOGIN_REQUIRED" and made.get("submitted") is not True:
            return not_run(made["error"])
        if made.get("ok") is not True:
            raise RuntimeError(made["error"])
        scored = asyncio.run(_call_mcp_tool(create_compact_mcp(store), "reference_to_3d", {
            "session_id": f"bench_B_{case['id']}",
            "ref_4view_path": case["refSheet"],
            "base_glb_path": str(store.asset_path(made["asset"]["id"])),
            "base_source": SITE,
            "target_length": 1.0,  # a sheet names no size, and the scores do not depend on it
            "construction_views": ["iso"],
            "bake_export": False,
        }))
        if not scored.get("ok"):
            raise RuntimeError(f"reference_to_3d failed: {scored}")
        data = scored["data"]
        fid = data["fidelity"]
        iso_ov = float(fid["perView"]["iso"]["overall"])
        ortho_geo = float(fid["orthoGeometryScore"])
        ceil = float(fid["reference"]["geometryCeiling"])
    except Exception as exc:
        return {
            "case": case["id"],
            "row": "B",
            "status": "failed",
            "reason": str(exc),
            "elapsedSec": round(time.monotonic() - t0, 1),
        }
    return {
        "case": case["id"],
        "row": "B",
        "status": "ok",
        "isoOverall": round(iso_ov, 2),
        "orthoGeometry": round(ortho_geo, 2),
        "ceiling": round(ceil, 2),
        "passed": bool(iso_ov >= 90.0 and ortho_geo >= min(90.0, max(0.0, ceil - 2.0))),
        "rounds": 1,
        "elapsedSec": round(time.monotonic() - t0, 1),
        "lod0Triangles": (data.get("baseImport") or {}).get("triangles"),
        "quadRatio": None,
        "chamfer3dPct": None,
        "renders": data.get("captures") or {},
        "fidelitySheet": fid.get("sheetPath"),
    }


def _start_ephemeral_mcp_server(store: Store) -> tuple[int, Any, threading.Thread]:
    """Start an ephemeral uvicorn server exposing `/mcp` so launched agent CLIs can connect."""
    import uvicorn
    from core_daemon.api import create_app

    port = _free_port()
    app = create_app(store, "bench-internal-token")
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(cfg)
    thread = threading.Thread(target=server.run, daemon=True, name="agent-bench-mcp")
    thread.start()
    deadline = time.monotonic() + 15.0
    while not getattr(server, "started", False) and time.monotonic() < deadline:
        time.sleep(0.1)
    return port, server, thread


def run_row_agent(
    store: Store,
    case: dict[str, Any],
    row: str,
    out_dir: Path,
    *,
    mcp_port: int,
    cli: str | None = None,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    """Rows C (include_skills=False) and D (include_skills=True) via M4 launcher."""
    caps = agent_model_jobs.capabilities(store)
    if not caps.get("available"):
        return {
            "case": case["id"],
            "row": row,
            "status": "未运行",
            "reason": "未找到已安装的 agent 命令行（claude / codex）",
        }
    t0 = time.monotonic()
    include_skills = row == "D"
    work_dir = out_dir / "runs" / row / case["id"]
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        job = agent_model_jobs.start_job(
            store,
            ref_image_path=case["refSheet"],
            prompt=f"根据四视图完成 3D 建模并交付（用例 {case['id']}）",
            name=f"bench_{row}_{case['id']}",
            cli=cli,
            mcp_port=mcp_port,
            timeout_s=timeout_s,
            run_async=False,
            include_skills=include_skills,
        )
        best = job.get("best") or {}
        ceil = float((job.get("referenceCheck") or {}).get("geometryCeiling") or 0.0)
        last_renders = (job.get("rounds") or [{}])[-1].get("renders") or {}
        if job.get("stage") != "completed":
            return {
                "case": case["id"],
                "row": row,
                "status": "failed",
                "reason": str(job.get("error") or job.get("message") or "agent 未完成任务"),
                "isoOverall": best.get("isoOverall") if (job.get("rounds") or []) else None,
                "orthoGeometry": best.get("orthoGeometry") if (job.get("rounds") or []) else None,
                "ceiling": round(ceil, 2) if ceil else None,
                "passed": bool(best.get("passed")) if (job.get("rounds") or []) else None,
                "rounds": len(job.get("rounds") or []),
                "elapsedSec": round(time.monotonic() - t0, 1),
                "renders": last_renders,
                "taskId": job.get("id"),
            }
        deliv = job.get("deliverables") or {}
        lod0 = deliv.get("lod0") or {}
        asset_id = job.get("assetId")
        cand_path = store.asset_path(asset_id) if (asset_id and case.get("gtMeshNpz")) else None
        err3d = _compute_3d_error(case.get("gtMeshNpz"), cand_path, work_dir)
        return {
            "case": case["id"],
            "row": row,
            "status": "ok",
            "isoOverall": best.get("isoOverall"),
            "orthoGeometry": best.get("orthoGeometry"),
            "ceiling": round(ceil, 2),
            "passed": bool(best.get("passed")),
            "rounds": len(job.get("rounds") or []),
            "elapsedSec": round(time.monotonic() - t0, 1),
            "lod0Triangles": lod0.get("triangles"),
            "quadRatio": lod0.get("quadRatio"),
            **err3d,
            "renders": last_renders,
            "taskId": job["id"],
        }
    except Exception as exc:
        return {
            "case": case["id"],
            "row": row,
            "status": "failed",
            "reason": str(exc),
            "elapsedSec": round(time.monotonic() - t0, 1),
        }


def write_report(out_dir: Path, payload: dict[str, Any]) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_p = out_dir / "agent_benchmark.json"
    md_p = out_dir / "agent_benchmark.md"
    json_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Agent 建模基准报告",
        "",
        f"- 生成时间：{payload['generatedAt']}",
        f"- 运行行：{', '.join(payload['rows'])}",
        "",
    ]
    if payload.get("notes"):
        lines.append("## 备注")
        for n in payload["notes"]:
            lines.append(f"- {n}")
        lines.append("")

    lines.extend([
        "## 结果汇总",
        "",
        "| 用例 | 行 | 状态 | 斜视综合 | 正交几何 | 参考上限 | 达标 | 轮数 | 耗时(s) | LOD0 三角面 | 四边面占比 | 3D 误差(%) | 备注 / 渲染图 |",
        "|---|---|---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in payload["results"]:
        st = r.get("status", "")
        if st != "ok":
            raw_reason = str(r.get("reason") or "").splitlines()[0] if r.get("reason") else ""
            reason = raw_reason.replace("|", "/")[:120]
            iso_s = str(r["isoOverall"]) if r.get("isoOverall") is not None else "—"
            ortho_s = str(r["orthoGeometry"]) if r.get("orthoGeometry") is not None else "—"
            ceil_s = str(r["ceiling"]) if r.get("ceiling") is not None else "—"
            pass_s = ("是" if r.get("passed") else "否") if r.get("passed") is not None else "—"
            renders_str = ", ".join(f"{k}:{Path(v).name}" for k, v in (r.get("renders") or {}).items() if v)
            note = f"{reason}" + (f" ({renders_str})" if renders_str else "")
            lines.append(
                f"| {r['case']} | {r['row']} | {st} | {iso_s} | {ortho_s} | {ceil_s} | {pass_s} | {r.get('rounds', '—')} | {r.get('elapsedSec', '—')} | — | — | — | {note} |"
            )
            continue
        renders_str = ", ".join(f"{k}:{Path(v).name}" for k, v in (r.get("renders") or {}).items() if v)
        ch = f"{r['chamfer3dPct']:.2f}" if r.get("chamfer3dPct") is not None else "—"
        qr = f"{r['quadRatio']:.4f}" if r.get("quadRatio") is not None else "—"
        lt = str(r["lod0Triangles"]) if r.get("lod0Triangles") is not None else "—"
        lines.append(
            f"| {r['case']} | {r['row']} | {st} | {r.get('isoOverall', '—')} | {r.get('orthoGeometry', '—')} | "
            f"{r.get('ceiling', '—')} | {'是' if r.get('passed') else '否'} | {r.get('rounds', '—')} | "
            f"{r.get('elapsedSec', '—')} | {lt} | {qr} | {ch} | {renders_str} |"
        )

    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_p, json_p


def run_benchmark(
    out_dir: Path,
    *,
    rows: list[str],
    cases_filter: set[str] | None = None,
    cli: str | None = None,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    store = Store(out_dir / "_bench_store")
    cases, notes = prepare_cases(out_dir, case_filter=cases_filter)
    results: list[dict[str, Any]] = []

    mcp_port = None
    mcp_server = None
    if any(r in ("C", "D") for r in rows):
        mcp_port, mcp_server, _ = _start_ephemeral_mcp_server(store)

    try:
        for case in cases:
            for row in rows:
                if row == "A":
                    results.append(run_row_a(store, case, out_dir))
                elif row == "B":
                    results.append(run_row_b(store, case, out_dir))
                elif row in ("C", "D"):
                    assert mcp_port is not None
                    results.append(run_row_agent(store, case, row, out_dir, mcp_port=mcp_port, cli=cli, timeout_s=timeout_s))
    finally:
        if mcp_server is not None:
            mcp_server.should_exit = True

    payload = {
        "generatedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": rows,
        "cases": [c["id"] for c in cases],
        "notes": notes,
        "results": results,
    }
    write_report(out_dir, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AssetStudio agent 3D modeling benchmark (M7).")
    parser.add_argument("--out", type=Path, default=REPO / "docs" / "fidelity", help="Output directory for report & artifacts")
    parser.add_argument("--rows", type=str, default="A,B,C,D", help="Comma-separated rows among A,B,C,D")
    parser.add_argument("--cases", type=str, default="", help="Optional comma-separated case IDs or model stems")
    parser.add_argument("--cli", type=str, default=None, help="Override agent CLI (claude|codex) for rows C/D")
    parser.add_argument("--timeout-s", type=float, default=900.0, help="Per-task agent timeout in seconds")
    args = parser.parse_args(argv)

    rows = [r.strip().upper() for r in args.rows.split(",") if r.strip()]
    bad = [r for r in rows if r not in VALID_ROWS]
    if bad:
        raise SystemExit(f"Unsupported rows: {bad} (expected subset of {VALID_ROWS})")
    cfilter = {c.strip() for c in args.cases.split(",") if c.strip()} or None

    payload = run_benchmark(args.out, rows=rows, cases_filter=cfilter, cli=args.cli, timeout_s=args.timeout_s)
    print(f"Benchmark complete: {len(payload['results'])} rows written to {args.out / 'agent_benchmark.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
