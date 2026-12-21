"""Stage 6 quality tests & sheet: Joints & parts (pivot on axis, limits, clearance, child follow, min/rest/max)."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from core_daemon import joints as _joints
from core_daemon.stage_quality import check_joints, load_stage_thresholds

from stage_quality_helpers import (
    REAL_MODELS,
    require_real_models,
    SHEETS_DIR,
    load_font,
    load_glb_world_parts,
    make_box_mesh,
    render_shaded_tile,
    save_sheet_jpg,
    write_glb_parts,
)

SHEET_PATH = SHEETS_DIR / "joints.jpg"

# Natural moving joints on the 3 real models (using their actual node pivots in glTF Y-up world).
REAL_MODEL_JOINTS: dict[str, dict[str, dict[str, Any]]] = {
    "robot": {
        "Arm_L": {"type": "hinge", "axis": "X", "range": [-45, 90]},
        "Arm_R": {"type": "hinge", "axis": "X", "range": [-45, 90]},
        "Antenna": {"type": "hinge", "axis": "Z", "range": [-25, 25]},
    },
    "boombox": {
        "Handle": {"type": "hinge", "axis": "X", "range": [-60, 60]},
        "Antenna": {"type": "hinge", "axis": "Z", "range": [-30, 30]},
    },
    "stall": {
        "HangingLantern": {"type": "hinge", "axis": "X", "range": [-20, 20]},
    },
}


def _make_articulated_chest(path: Path, *, lid_pivot: tuple[float, float, float] = (0.0, 0.42, -0.25)) -> Path:
    """Build a 3-part chest: Body (grounded at y=0), Lid hinged at back edge, and Handle seated on Lid."""
    # Body: 0.8w x 0.4h x 0.5d, y in [0.0, 0.4], z in [-0.25, +0.25]
    body_p, body_f, body_n, body_u = make_box_mesh((0.8, 0.4, 0.5), (0.0, 0.2, 0.0))
    # Lid: 0.8w x 0.08h x 0.5d, sitting just above Body (y in [0.42, 0.50]) so rest is clear
    # Placed in local space relative to lid_pivot
    lp = np.array(lid_pivot, dtype=np.float32)
    lid_center_local = tuple((np.array([0.0, 0.46, 0.0], dtype=np.float32) - lp).tolist())
    lid_p, lid_f, lid_n, lid_u = make_box_mesh((0.8, 0.08, 0.5), lid_center_local)
    # Handle: small grip bar on top-front of Lid, y in [0.51, 0.58], z in [0.08, 0.16]
    hdl_pivot = (0.0, 0.51, 0.12)
    hdl_p, hdl_f, hdl_n, hdl_u = make_box_mesh((0.24, 0.07, 0.08), (0.0, 0.035, 0.0))

    return write_glb_parts(
        path,
        [
            {"name": "Body", "positions": body_p, "faces": body_f, "normals": body_n, "uvs": body_u, "translation": [0.0, 0.0, 0.0]},
            {"name": "Lid", "positions": lid_p, "faces": lid_f, "normals": lid_n, "uvs": lid_u, "translation": list(lid_pivot)},
            {"name": "Handle", "positions": hdl_p, "faces": hdl_f, "normals": hdl_n, "uvs": hdl_u, "translation": list(hdl_pivot)},
        ],
    )


def _build_fixtures(tmp_dir: Path) -> list[dict[str, Any]]:
    clean_glb = _make_articulated_chest(tmp_dir / "clean_chest.glb")
    return [
        # 1. Clean: Lid lifts upward [-110, 0] around +X at back hinge, Handle follows as fixed child!
        {
            "id": "clean_chest",
            "label": "Clean: Lid + Child Handle",
            "path": clean_glb,
            "joints": {
                "Lid": {"type": "hinge", "axis": "X", "range": [-110, 0]},
                "Handle": {"type": "fixed", "parent": "Lid"},
            },
            "expected_children": {"Lid": ["Handle"]},
            "expect_pass": True,
            "expect_failed": [],
        },
        # 2. Colliding hinge: Lid rotates [0, 90] (downward straight into Body!)
        {
            "id": "defect_colliding",
            "label": "Defect: Colliding Hinge",
            "path": clean_glb,
            "joints": {
                "Lid": {"type": "hinge", "axis": "X", "range": [0, 90]},
                "Handle": {"type": "fixed", "parent": "Lid"},
            },
            "expected_children": {"Lid": ["Handle"]},
            "expect_pass": False,
            "expect_failed": ["limits_respected", "clearance_through_range"],
        },
        # 3. Off-axis pivot: joint origin shifted 0.30m behind/above Lid (off node pivot & outside box)
        {
            "id": "defect_off_axis",
            "label": "Defect: Off-Axis Origin",
            "path": clean_glb,
            "joints": {
                "Lid": {"type": "hinge", "axis": "X", "range": [-90, 0], "origin": [0.0, 0.72, -0.55]},
                "Handle": {"type": "fixed", "parent": "Lid"},
            },
            "expected_children": {"Lid": ["Handle"]},
            "expect_pass": False,
            "expect_failed": ["pivot_on_axis"],
        },
        # 4. Detached child: Handle missing parent="Lid", so Handle stays floating when Lid opens!
        {
            "id": "defect_detached_child",
            "label": "Defect: Detached Child",
            "path": clean_glb,
            "joints": {
                "Lid": {"type": "hinge", "axis": "X", "range": [-110, 0]},
            },
            "expected_children": {"Lid": ["Handle"]},
            "expect_pass": False,
            "expect_failed": ["child_parts_follow"],
        },
    ]


def _render_joint_pose(
    parts: list[dict[str, Any]],
    record: dict[str, Any],
    all_records: list[dict[str, Any]],
    value: float,
    bounds: tuple[np.ndarray, np.ndarray],
    panel_size: int = 166,
) -> Image.Image:
    """Render all parts with `record`'s moving group posed at `value`, highlighting mover, children, hits, and axis."""
    grp = _joints._group(record["name"], all_records)
    struck = {h["with"] for h in (record.get("hits") or [])}
    mat = _joints._matrix(record, value)

    meshes = []
    for p in parts:
        pts = p["points"]
        pname = p["name"]
        if pname in grp:
            pts = pts @ mat[:, :3].T + mat[:, 3]
            col = (74, 152, 242) if pname == record["name"] else (240, 198, 66)  # blue mover, gold child
        elif pname in struck:
            col = (228, 62, 62)  # red obstacle hit
        else:
            col = (118, 126, 140)  # muted static body
        meshes.append((pts, p["faces"], col))

    # Draw rotation/slide axis line & origin marker
    origin = np.asarray(record["origin"], dtype=np.float64)
    axis = np.asarray(record["axis"], dtype=np.float64)
    span = float(max((bounds[1] - bounds[0]).max(), 0.2))
    ax_half = span * 0.45
    lines = [
        (origin - axis * ax_half, origin + axis * ax_half, (250, 224, 58), 2),
    ]
    markers = [(origin, (238, 72, 220), 4, None)]

    # Pick an oblique viewing angle slightly off the axis so rotation is unmistakable
    az = 58.0 if abs(axis[0]) > 0.7 else 28.0
    return render_shaded_tile(meshes, panel_size, panel_size, azimuth_deg=az, elevation_deg=20.0, bounds=bounds, lines=lines, markers=markers)


def _compose_joints_sheet(
    rows: list[tuple[str, Path, dict[str, Any], dict[str, Any], list[dict[str, Any]]]],
    sheet_path: Path,
) -> None:
    """One row per joint: Minimum | Rest (0) | Maximum | Metrics Table."""
    width = 1280
    pad = 8
    panel = 166
    header_h = 74
    row_h = panel + 28
    footer_h = 26
    total_h = header_h + len(rows) * (row_h + pad) + pad + footer_h

    sheet = Image.new("RGB", (width, total_h), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    f_title = load_font(17)
    f_sub = load_font(12)
    f_lbl = load_font(12)
    f_tbl = load_font(11)

    cfg = load_stage_thresholds("joints")
    draw.text((pad, 8), "Stage 6: Joints & Parts — Minimum, Rest & Maximum Poses with Clearance Sweep", fill=(242, 246, 252), font=f_title)
    draw.text(
        (pad, 31),
        f"Thresholds: pivot-to-axis<={cfg['pivotOnAxisTolMeters']}m | origin-to-box<={cfg['originBoxRelTol']*100:.0f}%*L | "
        f"shortfall<={cfg['maxRangeShortfallPct']:.0f}% | graze<={cfg['maxGrazeVolumePct']}% | child drift<={cfg['childFollowTolMeters']}m",
        fill=(170, 180, 196),
        font=f_sub,
    )
    draw.line([(0, 50), (width, 50)], fill=(52, 58, 68), width=1)

    xs = [pad, pad + (panel + pad), pad + 2 * (panel + pad), pad + 3 * (panel + pad)]
    for x, ct in zip(xs, ["Minimum Pose", "Rest Pose (0)", "Maximum Pose", "Joint Checks vs Thresholds"]):
        draw.text((x, 55), ct, fill=(165, 182, 206), font=f_tbl)
    draw.line([(0, header_h - 2), (width, header_h - 2)], fill=(52, 58, 68), width=1)

    for ri, (label, glb_path, jrow, raw_rec, all_recs) in enumerate(rows):
        y0 = header_h + pad + ri * (row_h + pad)
        passed = bool(jrow["passed"])
        border = (52, 184, 104) if passed else (228, 66, 66)
        draw.rectangle([pad - 2, y0 - 1, width - pad + 2, y0 + row_h], fill=(24, 27, 33), outline=border, width=2)

        bcol = (44, 174, 96) if passed else (220, 58, 58)
        draw.rectangle([pad + 2, y0 + 3, pad + 44, y0 + 20], fill=bcol)
        draw.text((pad + 7, y0 + 4), "PASS" if passed else "FAIL", fill=(255, 255, 255), font=f_tbl)
        draw.text((pad + 50, y0 + 3), label, fill=(238, 242, 248), font=f_lbl)

        parts = load_glb_world_parts(glb_path)
        lo_val, hi_val = jrow["declaredRange"]
        unit = "m" if jrow["type"] == "slide" else "deg"
        # Compute shared bounding box across min, rest, max so all 3 frames align perfectly
        grp = _joints._group(raw_rec["name"], all_recs)
        all_pose_pts = []
        for val in (lo_val, 0.0, hi_val):
            m = _joints._matrix(raw_rec, val)
            for p in parts:
                pts = p["points"] @ m[:, :3].T + m[:, 3] if p["name"] in grp else p["points"]
                all_pose_pts.append(pts)
        all_pose_pts.append(np.asarray([raw_rec["origin"]], dtype=np.float64))
        stacked = np.vstack(all_pose_pts)
        bounds = (stacked.min(axis=0), stacked.max(axis=0))

        py = y0 + 24
        for pi, (ptitle, pval) in enumerate((("MIN", lo_val), ("REST", 0.0), ("MAX", hi_val))):
            im = _render_joint_pose(parts, raw_rec, all_recs, pval, bounds, panel_size=panel)
            ImageDraw.Draw(im).text((4, panel - 15), f"{ptitle}: {pval:g}{unit}", fill=(235, 240, 248), font=f_tbl)
            sheet.paste(im, (xs[pi], py))

        tx = xs[3] + 4
        ty = py + 4
        piv_ok = jrow["pivotToAxisDist"] <= cfg["pivotOnAxisTolMeters"] and jrow["originToBoxDist"] <= max(cfg["pivotOnAxisTolMeters"], 0.15)
        lim_ok = jrow["shortfallPct"] <= cfg["maxRangeShortfallPct"]
        clr_ok = jrow["verified"] and len(jrow["hits"]) == 0
        ch_ok = len(jrow["missingExpectedChildren"]) == 0

        hits = jrow["hits"]
        clr_detail = (
            "VERIFIED 0 hits"
            if clr_ok
            else (f"{len(hits)} hit(s): {hits[0]['with']} @ {hits[0]['at']}{unit}" if hits else "unverified")
        )
        status_rows = [
            (piv_ok, f"Pivot/Axis: axisDist={jrow['pivotToAxisDist']:.3f}m, boxDist={jrow['originToBoxDist']:.3f}m"),
            (lim_ok, f"Limits:     declared=[{lo_val:g}, {hi_val:g}]{unit} clear=[{jrow['clearRange'][0]:g}, {jrow['clearRange'][1]:g}]{unit} (-{jrow['shortfallPct']:.0f}%)"),
            (clr_ok, f"Clearance:  {clr_detail} ({jrow['method']})"),
            (ch_ok, f"Children:   following={jrow['children'] or 'none'}" + (f" MISSING={jrow['missingExpectedChildren']}" if not ch_ok else "")),
        ]
        for ok, txt in status_rows:
            draw.ellipse([tx, ty + 3, tx + 8, ty + 11], fill=(64, 212, 118) if ok else (244, 78, 78))
            draw.text((tx + 13, ty), txt[:88], fill=(224, 230, 240) if ok else (255, 168, 168), font=f_tbl)
            ty += 26
        ty += 4
        draw.text(
            (tx, ty),
            f"Axis={jrow['axis']}  Origin={[round(v, 3) for v in jrow['origin']]}",
            fill=(165, 178, 198),
            font=f_tbl,
        )

    draw.text(
        (pad, total_h - 20),
        "Colors: BLUE=Moving Part | GOLD=Following Child | RED=Obstacle Hit | YELLOW=Joint Axis | MAGENTA=Origin",
        fill=(170, 180, 196),
        font=f_tbl,
    )
    save_sheet_jpg(sheet, sheet_path)


def run_stage_joints(sheet_path: Path | None = SHEET_PATH) -> dict[str, Any]:
    sheet_rows: list[tuple[str, Path, dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = []
    results: dict[str, Any] = {"stage": "joints", "fixtures": {}, "real": {}}

    with TemporaryDirectory() as tmp:
        fixtures = _build_fixtures(Path(tmp))
        for fx in fixtures:
            rep = check_joints(fx["path"], fx["joints"], expected_children=fx["expected_children"])
            results["fixtures"][fx["id"]] = rep
            if sheet_path is not None:
                all_recs = rep["metrics"]["rawBlock"]["joints"]
                rec_by_name = {r["name"]: r for r in all_recs}
                for jr in rep["metrics"]["joints"]:
                    sheet_rows.append((f"{fx['label']} ({jr['name']})", fx["path"], jr, rec_by_name[jr["name"]], all_recs))

        for name, info in REAL_MODELS.items():
            p = info["path"]
            if not p.is_file() or name not in REAL_MODEL_JOINTS:
                continue
            rep = check_joints(p, REAL_MODEL_JOINTS[name])
            results["real"][name] = rep
            if sheet_path is not None:
                all_recs = rep["metrics"]["rawBlock"]["joints"]
                rec_by_name = {r["name"]: r for r in all_recs}
                for jr in rep["metrics"]["joints"]:
                    sheet_rows.append((f"Real: {name} · {jr['name']}", p, jr, rec_by_name[jr["name"]], all_recs))

        if sheet_path is not None and sheet_rows:
            _compose_joints_sheet(sheet_rows, sheet_path)
            results["sheetPath"] = str(sheet_path)

    return results


def test_stage_joints_fixtures_and_real_models():
    res = run_stage_joints(SHEET_PATH)
    assert SHEET_PATH.is_file() and SHEET_PATH.stat().st_size > 15_000

    # Clean articulated chest with child passes all 4 checks
    clean = res["fixtures"]["clean_chest"]
    assert clean["passed"] is True, clean["defects"]

    # Colliding hinge caught by limits + clearance
    col = res["fixtures"]["defect_colliding"]
    assert col["passed"] is False
    failed_col = {c["name"] for c in col["checks"] if not c["passed"]}
    assert {"limits_respected", "clearance_through_range"} <= failed_col

    # Off-axis origin caught by pivot_on_axis AND by joints.check() product pivotErrors!
    off = res["fixtures"]["defect_off_axis"]
    assert off["passed"] is False
    assert "pivot_on_axis" in {c["name"] for c in off["checks"] if not c["passed"]}
    assert len(off["metrics"]["rawBlock"]["pivotErrors"]) == 1
    assert off["metrics"]["rawBlock"]["ready"] is False

    # Detached child caught by child_parts_follow
    det = res["fixtures"]["defect_detached_child"]
    assert det["passed"] is False
    assert "child_parts_follow" in {c["name"] for c in det["checks"] if not c["passed"]}

    require_real_models()
    assert set(res["real"].keys()) == {"stall", "robot", "boombox"}
