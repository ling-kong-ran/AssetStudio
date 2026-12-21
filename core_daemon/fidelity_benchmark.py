"""Ground-truth calibration benchmark for reference-fidelity scoring.

Question it answers: when a 4-view reference is turned into a 3D model, does the score track the real 3D error,
and what does a PERFECT model score? It takes ground-truth GLBs, renders the reference from the ground truth
itself (product capture lighting, and a "concept art" look with ink lines and flat light), then scores the
ground truth and controlled perturbations of it (proportion errors, missing / moved parts, noise, smoothing,
decimation) against that reference with:

  * the legacy score (blueprint_vision dual-layer diff + local CV critic, exactly as model_3d blender_session uses it)
  * the split score (core_daemon.fidelity: geometry / appearance / structure + reference ceiling)
  * exact 3D error against the ground truth (surface Chamfer, F-score at 1% / 2% of the diagonal, normal consistency)

Usage:
  python -m core_daemon.fidelity_benchmark --out <dir> [--glb a.glb --glb b.glb] [--quick]
Writes <dir>/benchmark.json and <dir>/benchmark.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image

from . import fidelity

REPO = Path(__file__).resolve().parent.parent
# Ground truth the weights were calibrated on (docs/FIDELITY.md). cannon_01 and treasure_chest are bundled samples;
# the other two are catalogue presets, so a full run needs a logged-in account.
DEFAULT_MODEL_IDS = ("portable_generator", "cannon_01", "treasure_chest", "street_lamp_01")


@contextmanager
def default_models() -> Iterator[list[Path]]:
    """The ground-truth GLBs as files named <id>.glb. Catalogue ones are private temporary copies for Blender,
    removed when the block ends."""
    from . import model_library, preset_store

    with tempfile.TemporaryDirectory(prefix="as_bench_gt_") as tmp:
        out = []
        for pid in DEFAULT_MODEL_IDS:
            if pid in model_library.SAMPLE_MODEL_PRESETS:
                out.append(model_library.BUILTIN_MODELS_DIR / f"{pid}.glb")
                continue
            path = Path(tmp) / f"{pid}.glb"
            data = preset_store.open(f"model.{pid}")
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as dst:
                dst.write(data)
            out.append(path)
        yield out

# Reference looks rendered from the ground truth; every candidate is rendered with product capture lighting.
REFERENCE_STYLES = ("studio", "concept")

DEFAULT_VARIANTS: list[dict[str, Any]] = [
    {"name": "gt", "label": "ground truth (identical)"},
    {"name": "gt_alt_light", "style": "alt_light", "points": False, "label": "ground truth, different lighting"},
    {"name": "len+2%", "op": "scale", "axis": "Y", "factor": 1.02, "label": "length +2%"},
    {"name": "len+5%", "op": "scale", "axis": "Y", "factor": 1.05, "label": "length +5%"},
    {"name": "height-5%", "op": "scale", "axis": "Z", "factor": 0.95, "label": "height -5%"},
    {"name": "width+10%", "op": "scale", "axis": "X", "factor": 1.10, "label": "width +10%"},
    {"name": "taper", "op": "taper", "factor": 0.25, "label": "taper 25% (wider top)"},
    {"name": "inflate1%", "op": "inflate", "amount": 0.01, "label": "surface offset +1%"},
    {"name": "noise", "op": "noise", "amount": 0.02, "scale": 0.10, "label": "surface noise 2%"},
    {"name": "smooth", "op": "smooth", "iterations": 30, "factor": 0.9, "label": "over-smoothed (lost detail)"},
    {"name": "decimate", "op": "decimate", "ratio": 0.02, "label": "decimated to 2%"},
    {"name": "drop_part1", "op": "drop_part", "rank": 1, "label": "2nd-largest part missing"},
    {"name": "drop_part3", "op": "drop_part", "rank": 3, "label": "4th-largest part missing"},
    {"name": "shift_part1", "op": "shift_part", "rank": 1, "axis": "Z", "amount": 0.04, "label": "2nd-largest part moved up 4%"},
]
QUICK_VARIANTS = ["gt", "gt_alt_light", "len+5%", "noise", "drop_part1"]


# ---------------------------------------------------------------------------
# Blender
# ---------------------------------------------------------------------------

def run_blender(glb: Path, out_dir: Path, variants: list[dict[str, Any]], *, width: int, height: int, samples: int, points: int, timeout: float) -> dict[str, Any]:
    from .production import find_blender_executable, find_bridge_script, run_subprocess_bounded

    out_dir.mkdir(parents=True, exist_ok=True)
    req = {"glb_path": str(glb), "out_dir": str(out_dir), "width": width, "height": height, "samples": samples, "points": points, "variants": variants}
    req_p, meta_p = out_dir / "bench_req.json", out_dir / "bench_meta.json"
    req_p.write_text(json.dumps(req, indent=2), encoding="utf-8")
    cmd = [str(find_blender_executable()), "--background", "--factory-startup", "--python-exit-code", "1",
           "--python", str(find_bridge_script("blender_fidelity_bench.py")), "--", str(req_p), str(meta_p)]
    rc, out, err, timed_out = run_subprocess_bounded(cmd, cwd=out_dir, stdin_bytes=None, timeout=timeout)
    if timed_out:
        raise RuntimeError(f"Blender benchmark timed out after {timeout:.0f}s for {glb.name}")
    if not meta_p.is_file():
        raise RuntimeError(f"Blender benchmark failed (rc={rc}): {(err or out).decode('utf-8', 'replace')[-800:]}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if not meta.get("ok"):
        raise RuntimeError(f"Blender benchmark error: {meta.get('error')}\n{meta.get('trace', '')}")
    return meta


def compose_reference_sheet(renders: dict[str, str], out_path: Path) -> Path:
    """2x2 sheet in the product's layout: TL iso, TR top, BL front, BR side."""
    ims = {k: fidelity._open_rgb(renders[k]) for k in ("iso", "top", "front", "side")}
    w, h = ims["top"].size
    sheet = Image.new("RGB", (w * 2, h * 2), (245, 246, 250))
    for k, (x, y) in {"iso": (0, 0), "top": (w, 0), "front": (0, h), "side": (w, h)}.items():
        sheet.paste(ims[k].resize((w, h), Image.LANCZOS), (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, compress_level=1)
    return out_path


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _nn(a: np.ndarray, b: np.ndarray, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    d_out = np.empty(len(a), dtype=np.float32)
    i_out = np.empty(len(a), dtype=np.int64)
    bb = (b * b).sum(1)
    for i in range(0, len(a), chunk):
        aa = a[i : i + chunk]
        d2 = (aa * aa).sum(1)[:, None] + bb[None, :] - 2.0 * aa @ b.T
        j = d2.argmin(1)
        i_out[i : i + chunk] = j
        d_out[i : i + chunk] = np.sqrt(np.maximum(d2[np.arange(len(aa)), j], 0.0))
    return d_out, i_out


def _scale_align(cp: np.ndarray, gp: np.ndarray) -> np.ndarray:
    """Map candidate points into the ground-truth frame by bbox centre + longest side.

    A 4-view reference has no absolute scale (the product sets it from target_length), so 3D error is scored
    up to a uniform scale and translation: proportions, shape and part placement still count in full."""
    c_lo, c_hi, g_lo, g_hi = cp.min(0), cp.max(0), gp.min(0), gp.max(0)
    s = float((g_hi - g_lo).max()) / max(1e-12, float((c_hi - c_lo).max()))
    return (cp - 0.5 * (c_lo + c_hi)) * s + 0.5 * (g_lo + g_hi)


def vertex_error(gt_mesh_npz: str | Path, cand_verts: np.ndarray) -> dict[str, float]:
    """Exact per-vertex error for same-topology meshes (perturbation / fit of the ground truth), after the best
    uniform scale + translation; % of the bbox diagonal. Free of the sampling noise of point Chamfer."""
    with np.load(gt_mesh_npz) as z:
        gv = z["verts"].astype(np.float64)
    v = np.asarray(cand_verts, dtype=np.float64)
    diag = float(np.linalg.norm(gv.max(0) - gv.min(0)))
    a, b = v - v.mean(0), gv - gv.mean(0)
    s = float((a * b).sum() / max(1e-12, float((a * a).sum())))
    e = np.linalg.norm(a * s - b, axis=1)
    return {"meanPct": round(100.0 * float(e.mean()) / diag, 3), "p95Pct": round(100.0 * float(np.percentile(e, 95)) / diag, 3)}


def _knn_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    try:
        from scipy.spatial import cKDTree  # type: ignore

        return cKDTree(b).query(a, k=1)[0]
    except Exception:
        return _nn(a, b)[0].astype(np.float64)


def _surface_samples(v: np.ndarray, f: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area-weighted (triangle index, barycentric) samples; reusable on any mesh with the same faces."""
    rng = np.random.default_rng(seed)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tri = rng.choice(len(f), size=n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    return tri, 1.0 - r1, r1 * (1.0 - r2)


def _apply_samples(v: np.ndarray, f: np.ndarray, smp: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    tri, u, w = smp
    t = f[tri]
    return u[:, None] * v[t[:, 0]] + w[:, None] * v[t[:, 1]] + (1.0 - u - w)[:, None] * v[t[:, 2]]


def dense_mesh_metrics(gt_mesh_npz: str | Path, cand_mesh_npz: str | Path, n: int = 60000, seed: int = 11) -> dict[str, Any]:
    """3D error from the meshes themselves, up to a uniform scale (bbox longest side).

    Same-topology candidates (scale / taper / offset / noise / smoothing / part moves of the ground truth) are
    sampled at the SAME (triangle, barycentric) positions as the ground truth, so the error has no sampling noise
    floor; others (decimation, removed parts) use independent dense samples (noise floor ~0.1-0.2% at 60k)."""
    with np.load(gt_mesh_npz) as zg, np.load(cand_mesh_npz) as zc:
        gv, gf = zg["verts"].astype(np.float64), zg["faces"].astype(np.int64)
        cv, cf = zc["verts"].astype(np.float64), zc["faces"].astype(np.int64)
    same = gv.shape == cv.shape and gf.shape == cf.shape and bool(np.array_equal(gf, cf))
    smp = _surface_samples(gv, gf, n, seed)
    gp = _apply_samples(gv, gf, smp)
    cp = _apply_samples(cv, cf, smp if same else _surface_samples(cv, cf, n, seed + 1))
    diag = float(np.linalg.norm(gp.max(0) - gp.min(0)))
    cp = _scale_align(cp, gp)
    d_gc, d_cg = _knn_dist(gp, cp), _knn_dist(cp, gp)
    out: dict[str, Any] = {"chamferPct": round(100.0 * 0.5 * (float(d_gc.mean()) + float(d_cg.mean())) / diag, 3), "sameTopology": same}
    for tag, tau in (("fscore1", 0.01), ("fscore2", 0.02)):
        pr, rc = float((d_cg <= tau * diag).mean()), float((d_gc <= tau * diag).mean())
        out[tag] = round(100.0 * 2 * pr * rc / max(1e-9, pr + rc), 2)
    return out


def mesh_metrics(gt_npz: str | Path, cand_npz: str | Path) -> dict[str, float]:
    g, c = np.load(gt_npz), np.load(cand_npz)
    gp, gn, cp, cn = g["points"].astype(np.float64), g["normals"], c["points"].astype(np.float64), c["normals"]
    diag = float(np.linalg.norm(gp.max(0) - gp.min(0)))
    d_raw = 0.5 * (float(_nn(gp, cp)[0].mean()) + float(_nn(cp, gp)[0].mean()))
    cp = _scale_align(cp, gp)
    d_gc, i_gc = _nn(gp, cp)
    d_cg, i_cg = _nn(cp, gp)
    out = {"chamferPct": round(100.0 * 0.5 * (float(d_gc.mean()) + float(d_cg.mean())) / diag, 3),
           "chamferRawPct": round(100.0 * d_raw / diag, 3)}
    for tag, tau in (("fscore1", 0.01), ("fscore2", 0.02)):
        p = float((d_cg <= tau * diag).mean())
        r = float((d_gc <= tau * diag).mean())
        out[tag] = round(100.0 * 2 * p * r / max(1e-9, p + r), 2)
    nc = 0.5 * (np.abs((gn * cn[i_gc]).sum(1)).mean() + np.abs((cn * gn[i_cg]).sum(1)).mean())
    out["normalConsistency"] = round(100.0 * float(nc), 2)
    return out


def legacy_scores(render_views: dict[str, str], ref_sheet: Path, work: Path) -> dict[str, Any]:
    from .blueprint_vision import build_microscope_audit_sheet, compute_dual_layer_diff, run_adversarial_critic_audit

    work.mkdir(parents=True, exist_ok=True)
    dd = compute_dual_layer_diff(render_views, str(ref_sheet), work / "legacy_dd.png")
    mic = build_microscope_audit_sheet(render_views, str(ref_sheet), work / "legacy_mic.png")
    crit = run_adversarial_critic_audit(mic["microscopeSheetPath"], dd["dualDiffSheetPath"], critic_provider="local_cv", dual_diff=dd, microscope=mic)
    return {
        "dualDiffScore": round(float(dd.get("overallScore", 0.0)), 2),
        "localCriticScore": round(float(crit.get("criticScore", 0.0)), 2),
        "silhouetteIoU": dd.get("orthoSilhouetteIoU"),
        "edgeScore": dd.get("orthoInteriorEdgeRecall"),
        "colorMatch": dd.get("orthoColorMatchPct"),
    }


def split_scores(render_views: dict[str, str], ref_sheet: Path, work: Path, with_ceiling: bool) -> dict[str, Any]:
    rep = fidelity.fidelity_report(ref_sheet, render_views, with_ceiling=with_ceiling, out_sheet_path=work / "fidelity_sheet.png")
    out = {
        "geometry": rep["geometryScore"],
        "appearance": rep["appearanceScore"],
        "structure": rep["structureScore"],
        "overall": rep["overallScore"],
        "perViewGeometry": {k: v["geometry"]["score"] for k, v in rep["perView"].items()},
    }
    if with_ceiling and (rep.get("reference") or {}).get("available"):
        out["ceiling"] = rep["reference"]["geometryCeiling"]
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def benchmark_model(glb: Path, out_dir: Path, variants: list[dict[str, Any]], *, width: int = 768, height: int = 576, samples: int = 10,
                    points: int = 6000, reuse_renders: bool = False) -> dict[str, Any]:
    t0 = time.time()
    model_dir = out_dir / glb.stem
    ref_variants = [{"name": f"ref_{s}", "style": s, "points": False} for s in REFERENCE_STYLES if s != "studio"]
    saved = model_dir / "renders" / "bench_meta.json"
    if reuse_renders and saved.is_file():
        meta = json.loads(saved.read_text(encoding="utf-8"))
    else:
        meta = run_blender(glb, model_dir / "renders", variants + ref_variants, width=width, height=height, samples=samples, points=points,
                           timeout=180.0 + 75.0 * (len(variants) + len(ref_variants)))
    vmeta = meta["variants"]
    # meshes of every variant for the dense 3D truth (no rendering; cheap)
    mesh_dir = model_dir / "meshes"
    mesh_p = {v["name"]: mesh_dir / f"{v['name'].replace('%', 'pct')}_mesh.npz" for v in variants}
    todo = [{**v, "export_mesh": str(mesh_p[v["name"]]), "render": False, "points": False} for v in variants if not mesh_p[v["name"]].is_file()]
    if todo:
        run_blender(glb, mesh_dir, todo, width=width, height=height, samples=samples, points=points, timeout=180.0 + 20.0 * len(todo))
    gt = vmeta["gt"]
    refs = {"studio": compose_reference_sheet(gt["renders"], model_dir / "ref_studio.png")}
    for s in REFERENCE_STYLES:
        if s != "studio" and f"ref_{s}" in vmeta:
            refs[s] = compose_reference_sheet(vmeta[f"ref_{s}"]["renders"], model_dir / f"ref_{s}.png")
    rows = []
    for v in variants:
        rec = vmeta.get(v["name"]) or {}
        if rec.get("info", {}).get("skipped") or "renders" not in rec:
            rows.append({"variant": v["name"], "label": v.get("label", v["name"]), "skipped": rec.get("info", {}).get("skipped", "not rendered")})
            continue
        row: dict[str, Any] = {"variant": v["name"], "label": v.get("label", v["name"])}
        if mesh_p[v["name"]].is_file() and mesh_p["gt"].is_file():
            row["mesh3d"] = dense_mesh_metrics(mesh_p["gt"], mesh_p[v["name"]])
        else:
            row["mesh3d"] = None
        views = {k: rec["renders"][k] for k in ("iso", "top", "front", "side")}
        for style, ref_p in refs.items():
            work = model_dir / "scores" / v["name"].replace("%", "pct") / style
            row[f"legacy_{style}"] = legacy_scores(views, ref_p, work)
            row[f"split_{style}"] = split_scores(views, ref_p, work, with_ceiling=(v["name"] == "gt"))
        rows.append(row)
    return {"model": glb.name, "seconds": round(time.time() - t0, 1), "rows": rows, "referenceSheets": {k: str(p) for k, p in refs.items()}}


def rescore(out_dir: Path) -> dict[str, Any]:
    """Recompute only the split scores of an existing benchmark from its saved renders (no Blender, legacy kept)."""
    report = json.loads((out_dir / "benchmark.json").read_text(encoding="utf-8"))
    for m in report.get("models", []):
        model_dir = out_dir / Path(m["model"]).stem
        vmeta = json.loads((model_dir / "renders" / "bench_meta.json").read_text(encoding="utf-8"))["variants"]
        for row in m["rows"]:
            rec = vmeta.get(row["variant"]) or {}
            if row.get("skipped") or "renders" not in rec:
                continue
            views = {k: rec["renders"][k] for k in ("iso", "top", "front", "side")}
            for style, ref_p in m["referenceSheets"].items():
                work = model_dir / "scores" / row["variant"].replace("%", "pct") / style
                row[f"split_{style}"] = split_scores(views, Path(ref_p), work, with_ceiling=(row["variant"] == "gt"))
    report["correlation"] = correlations(report["models"])
    (out_dir / "benchmark.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "benchmark.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def rescore_3d(out_dir: Path, glbs: list[Path], variants: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute only the dense 3D truth (exporting variant meshes with Blender, no rendering) and correlations."""
    report = json.loads((out_dir / "benchmark.json").read_text(encoding="utf-8"))
    by_name = {g.name: g for g in glbs}
    for m in report.get("models", []):
        glb = by_name.get(m["model"])
        if glb is None:
            continue
        mesh_dir = out_dir / glb.stem / "meshes"
        mesh_p = {v["name"]: mesh_dir / f"{v['name'].replace('%', 'pct')}_mesh.npz" for v in variants}
        todo = [{**v, "export_mesh": str(mesh_p[v["name"]]), "render": False, "points": False} for v in variants if not mesh_p[v["name"]].is_file()]
        if todo:
            run_blender(glb, mesh_dir, todo, width=256, height=192, samples=1, points=100, timeout=180.0 + 20.0 * len(todo))
        for row in m["rows"]:
            if not row.get("skipped") and mesh_p.get(row["variant"], Path("-")).is_file():
                row["mesh3d"] = dense_mesh_metrics(mesh_p["gt"], mesh_p[row["variant"]])
        print(f"[fidelity-bench] 3D truth {m['model']} done", flush=True)
    report["correlation"] = correlations(report["models"])
    (out_dir / "benchmark.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "benchmark.md").write_text(to_markdown(report), encoding="utf-8")
    return report


FIT_DEMO_VARIANTS: list[dict[str, Any]] = [
    {"name": "len+5%", "op": "scale", "axis": "Y", "factor": 1.05, "label": "length +5%"},
    {"name": "height-5%", "op": "scale", "axis": "Z", "factor": 0.95, "label": "height -5%"},
    {"name": "taper", "op": "taper", "factor": 0.25, "label": "taper 25%"},
    {"name": "inflate3%", "op": "inflate", "amount": 0.03, "label": "surface offset +3%"},
]


def fit_demo_model(glb: Path, out_dir: Path, variants: list[dict[str, Any]] | None = None, *, width: int = 768, height: int = 576,
                   samples: int = 10, points: int = 6000, iters: int = 240) -> dict[str, Any]:
    """Perturbed model -> silhouette_fit against the ground-truth reference -> fidelity + exact 3D error, before vs after."""
    from .silhouette_fit import fit_npz

    variants = variants or FIT_DEMO_VARIANTS
    t0 = time.time()
    d = out_dir / f"fit_{glb.stem}"
    rd = d / "renders"
    # 1. ground-truth reference + every perturbed model (rendered, sampled, mesh exported)
    first = [{"name": "gt", "export_mesh": str(rd / "gt_mesh.npz")}] + [{**v, "export_mesh": str(rd / f"{v['name'].replace('%', 'pct')}_mesh.npz")} for v in variants]
    meta1 = run_blender(glb, rd, first, width=width, height=height, samples=samples, points=points, timeout=240.0 + 90.0 * len(first))
    ref = compose_reference_sheet(meta1["variants"]["gt"]["renders"], d / "ref_studio.png")
    gt_pts = meta1["variants"]["gt"]["points"]
    # 2. fit each perturbed mesh to the reference
    fits = {}
    second = []
    for v in variants:
        mesh_npz = rd / f"{v['name'].replace('%', 'pct')}_mesh.npz"
        out_npz = rd / f"{v['name'].replace('%', 'pct')}_fitted.npz"
        fits[v["name"]] = fit_npz(str(mesh_npz), str(out_npz), str(ref), iters=iters, auto_orient=False)
        second.append({**v, "name": f"{v['name']}_fitted", "apply_verts": str(out_npz)})
    meta2 = run_blender(glb, rd, second, width=width, height=height, samples=samples, points=points, timeout=240.0 + 90.0 * len(second))
    rows = []
    for v in variants:
        before, after = meta1["variants"][v["name"]], meta2["variants"][f"{v['name']}_fitted"]
        row: dict[str, Any] = {"variant": v["name"], "label": v.get("label", v["name"]), "fit": {k: fits[v["name"]].get(k) for k in ("meanIoUBefore", "meanIoUAfter", "proportions", "deformationKept", "maxDisplacementRatio", "elapsedSec")}}
        stem = v["name"].replace("%", "pct")
        with np.load(rd / f"{stem}_mesh.npz") as z_b, np.load(rd / f"{stem}_fitted.npz") as z_a:
            row["vertexError"] = {"before": vertex_error(rd / "gt_mesh.npz", z_b["verts"]), "after": vertex_error(rd / "gt_mesh.npz", z_a["verts"])}
        for tag, rec in (("before", before), ("after", after)):
            views = {k: rec["renders"][k] for k in ("iso", "top", "front", "side")}
            rep = fidelity.fidelity_report(ref, views, with_ceiling=False, out_sheet_path=d / "scores" / f"{v['name'].replace('%', 'pct')}_{tag}.png")
            leg = legacy_scores(views, ref, d / "scores" / f"{v['name'].replace('%', 'pct')}_{tag}_legacy")
            row[tag] = {"geometry": rep["geometryScore"], "overall": rep["overallScore"], "legacyDualDiff": leg["dualDiffScore"],
                        "legacyCritic": leg["localCriticScore"], "mesh3d": mesh_metrics(gt_pts, rec["points"])}
        rows.append(row)
    return {"model": glb.name, "seconds": round(time.time() - t0, 1), "rows": rows, "reference": str(ref)}


def fit_demo_markdown(models: list[dict[str, Any]]) -> str:
    lines = ["# Silhouette fit on real meshes", "",
             "Perturbed ground-truth model fitted with core_daemon.silhouette_fit to the ground-truth 4-view reference (product capture lighting).",
             "The fitter never sees the ground-truth mesh.", "",
             "3D vertex error = exact per-vertex distance to the ground truth after the best uniform scale (mean / p95, % of bbox diagonal).", "",
             "| model | perturbation | silhouette IoU | split geometry | split overall | legacy critic | 3D vertex error mean / p95 % |",
             "|---|---|---|---|---|---|---|"]
    for m in models:
        if m.get("error"):
            lines.append(f"| {m['model']} | FAILED | {m['error']} | | | | |")
            continue
        for r in m["rows"]:
            b, a, f, ve = r["before"], r["after"], r["fit"], r["vertexError"]
            lines.append(f"| {m['model']} | {r['label']} | {f['meanIoUBefore']:.1f} -> {f['meanIoUAfter']:.1f} | {b['geometry']:.1f} -> {a['geometry']:.1f} | "
                         f"{b['overall']:.1f} -> {a['overall']:.1f} | {b['legacyCritic']:.1f} -> {a['legacyCritic']:.1f} | "
                         f"{ve['before']['meanPct']:.2f} / {ve['before']['p95Pct']:.2f} -> {ve['after']['meanPct']:.2f} / {ve['after']['p95Pct']:.2f} |")
    return "\n".join(lines) + "\n"


def _fmt(v: Any, nd: int = 1) -> str:
    if v is None:
        return "–"
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}"
    return str(v)


def to_markdown(report: dict[str, Any]) -> str:
    lines = ["# Fidelity benchmark", "",
             "Reference = 4-view renders of the ground-truth model itself. Every candidate is rendered with product capture lighting.",
             "Legacy = blueprint_vision dual-layer diff / local CV critic (what model_3d reports today). Split = core_daemon.fidelity.",
             "3D columns are errors of the candidate mesh against the ground-truth mesh (Chamfer as % of the bbox diagonal, F-score at 1% of it), up to a uniform scale (bbox longest side): a 4-view sheet has no absolute size. Same-topology variants are compared at identical surface sample positions (no sampling noise); others with 60k dense samples.", ""]
    for m in report["models"]:
        lines += [f"## {m['model']}  ({m['seconds']} s)", ""]
        for style in REFERENCE_STYLES:
            if not any(f"legacy_{style}" in r for r in m["rows"]):
                continue
            lines += [f"### reference look: {style}", "",
                      "| variant | 3D chamfer % | 3D F@1% | legacy dual-diff | legacy critic | split geometry | split appearance | split structure | split overall |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for r in m["rows"]:
                if r.get("skipped"):
                    lines.append(f"| {r['label']} | skipped: {r['skipped']} | | | | | | | |")
                    continue
                d3 = r.get("mesh3d") or {}
                lg, sp = r[f"legacy_{style}"], r[f"split_{style}"]
                lines.append(f"| {r['label']} | {_fmt(d3.get('chamferPct'), 2)} | {_fmt(d3.get('fscore1'))} | {_fmt(lg['dualDiffScore'])} | {_fmt(lg['localCriticScore'])} | "
                             f"{_fmt(sp['geometry'])} | {_fmt(sp['appearance'])} | {_fmt(sp['structure'])} | {_fmt(sp['overall'])} |")
            gt_row = next((r for r in m["rows"] if r["variant"] == "gt" and not r.get("skipped")), None)
            if gt_row and gt_row[f"split_{style}"].get("ceiling") is not None:
                lines.append(f"\nReference geometry ceiling (visual hull): {gt_row[f'split_{style}']['ceiling']:.1f}")
            lines.append("")
    if report.get("correlation"):
        lines += ["## Rank correlation with true 3D error (Spearman, higher = tracks the real error better)", "",
                  "Within-model = mean of the per-model correlations (does the score rank variants of one asset correctly); "
                  "pooled = all models' rows together (are scores comparable across assets).", "",
                  "| score | studio, within-model | concept, within-model | studio, pooled | concept, pooled |", "|---|---|---|---|---|"]
        for name, vals in report["correlation"].items():
            lines.append(f"| {name} | {_fmt(vals.get('studio_withinModel'), 3)} | {_fmt(vals.get('concept_withinModel'), 3)} | "
                         f"{_fmt(vals.get('studio'), 3)} | {_fmt(vals.get('concept'), 3)} |")
    if report.get("failed"):
        lines += ["", "## Failed models", ""]
        for m in report["failed"]:
            lines.append(f"- `{m['model']}`: {m.get('error') or 'unknown error'}")
    return "\n".join(lines) + "\n"


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 4:
        return None
    try:
        from scipy.stats import rankdata  # type: ignore  # average ranks for ties

        rx, ry = rankdata(x), rankdata(y)
    except Exception:
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    c = np.corrcoef(rx, ry)[0, 1]
    return None if math.isnan(c) else float(c)


def correlations(models: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """Spearman correlation of each score with -chamfer (so +1 = perfectly tracks the true error) across all rows."""
    out: dict[str, dict[str, float | None]] = {}
    keys = {"legacy dual-diff": ("legacy", "dualDiffScore"), "legacy critic": ("legacy", "localCriticScore"),
            "split geometry": ("split", "geometry"), "split overall": ("split", "overall")}
    for name, (fam, key) in keys.items():
        out[name] = {}
        for style in REFERENCE_STYLES:
            xs, ys, per_model = [], [], []
            for m in models:
                mx, my = [], []
                for r in m["rows"]:
                    d3 = r.get("mesh3d")
                    if r.get("skipped") or not d3 or f"{fam}_{style}" not in r:
                        continue
                    mx.append(float(r[f"{fam}_{style}"][key]))
                    my.append(-float(d3["chamferPct"]))
                xs += mx
                ys += my
                rho = _spearman(mx, my)
                if rho is not None:
                    per_model.append(rho)
            out[name][style] = _spearman(xs, ys)
            out[name][f"{style}_withinModel"] = round(float(np.mean(per_model)), 3) if per_model else None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--glb", action="append", help="ground-truth GLB (repeatable); default: 4 bundled Poly Haven props")
    ap.add_argument("--quick", action="store_true", help="5 variants instead of 14")
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=576)
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--fit-demo", action="store_true", help="instead: fit perturbed models back to the reference with silhouette_fit")
    ap.add_argument("--rescore", action="store_true", help="instead: recompute split scores of an existing --out from its saved renders")
    ap.add_argument("--reuse-renders", action="store_true", help="score the renders already in --out (skip Blender where they exist)")
    ap.add_argument("--rescore-3d", action="store_true", help="instead: recompute only the dense 3D truth + correlations of an existing --out")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = [v for v in DEFAULT_VARIANTS if (not args.quick or v["name"] in QUICK_VARIANTS)]
    with ExitStack() as stack:
        glbs = [Path(g).expanduser().resolve() for g in args.glb] if args.glb else stack.enter_context(default_models())
        return _run(args, out_dir, variants, glbs)


def _run(args: argparse.Namespace, out_dir: Path, variants: list[dict[str, Any]], glbs: list[Path]) -> int:
    if args.rescore_3d:
        rescore_3d(out_dir, glbs, variants)
        print(f"[fidelity-bench] wrote {out_dir / 'benchmark.md'}", flush=True)
        return 0
    if args.rescore:
        rescore(out_dir)
        print(f"[fidelity-bench] rescored {out_dir / 'benchmark.md'}", flush=True)
        return 0
    if args.fit_demo:
        done = []
        failed_count = 0
        for g in glbs:
            print(f"[fidelity-bench] fit demo {g.name} ...", flush=True)
            try:
                done.append(fit_demo_model(g, out_dir, width=args.width, height=args.height, samples=args.samples))
            except Exception as exc:
                failed_count += 1
                print(f"[fidelity-bench] {g.name} failed: {exc}", flush=True)
                done.append({"model": g.name, "error": str(exc), "rows": [], "seconds": 0})
            (out_dir / "fit_demo.json").write_text(json.dumps(done, indent=2, ensure_ascii=False), encoding="utf-8")
            (out_dir / "fit_demo.md").write_text(fit_demo_markdown(done), encoding="utf-8")
        print(f"[fidelity-bench] wrote {out_dir / 'fit_demo.md'}", flush=True)
        return 1 if failed_count else 0
    models = []
    for g in glbs:
        print(f"[fidelity-bench] {g.name} ...", flush=True)
        try:
            models.append(benchmark_model(g, out_dir, variants, width=args.width, height=args.height, samples=args.samples, reuse_renders=args.reuse_renders))
        except Exception as exc:  # keep going with the other models
            print(f"[fidelity-bench] {g.name} failed: {exc}", flush=True)
            models.append({"model": g.name, "error": str(exc), "rows": [], "seconds": 0})
        report = {"models": [m for m in models if not m.get("error")], "failed": [m for m in models if m.get("error")]}
        report["correlation"] = correlations(report["models"])
        (out_dir / "benchmark.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "benchmark.md").write_text(to_markdown(report), encoding="utf-8")
    print(f"[fidelity-bench] wrote {out_dir / 'benchmark.md'}", flush=True)
    return 1 if any(m.get("error") for m in models) else 0


if __name__ == "__main__":
    sys.exit(main())
