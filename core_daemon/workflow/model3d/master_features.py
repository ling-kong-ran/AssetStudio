"""Complete an unresolved feature observation against the same isolated master, with optional close-ups."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from ... import ai, quality_render
from ...input_checks import validate_finite_float, validate_vec
from ...store import file_digest
from .. import procs
from . import material_views, surface, surface_map


def _observed(part, expected):
    """A material judgement is local to a revision. An uncertain or unbound answer is not positive evidence."""
    review = part.get("review") or {}
    if not part.get("sha256") or review.get("sha256") != part["sha256"]:
        return set()
    rows = review.get("checklist") or []
    if (not isinstance(rows, list) or not all(isinstance(r, dict) and isinstance(r.get("id"), str) for r in rows)
            or len(set(r["id"] for r in rows)) != len(rows)):
        return set()
    return {r["id"] for r in rows if r["id"] in expected and r.get("present") == "yes"
            and r.get("text") == expected[r["id"]]["text"] and r.get("kind") == expected[r["id"]]["kind"]
            and ("surface" not in expected[r["id"]] or (
                r.get("surface") == expected[r["id"]]["surface"] and isinstance(r.get("view"), str)
                and type(r.get("projectedPixels")) is int and r["projectedPixels"] > 0))
            and isinstance(r.get("note"), str) and r["note"].strip()}


def required(component, part):
    expected = {i["id"]: i for i in surface._checklist({"component": component, "best": part})}
    seen = _observed(part, expected)
    return [item for key, item in expected.items() if key not in seen]


def instruction(items):
    return """
For this master, also return "features" as a list. Each pending id needs separate visible evidence:
{"id":"...","view":"...","status":"match|change|unclear","note":"what is visible"}. Use a row name from the
comparison. For "change" add "fix":"shape" or "mat" and "priority" as in the views. An occluded or indistinct feature cannot be confirmed.
Only for "unclear" add "shot" to inspect that feature again on this exact mesh. A close-up uses
{"view":"row name","region":[left,top,right,bottom]} in that row's viewer square, coordinates 0..1 from the top left.
A new direction uses {"azimuth":degrees from +Z toward +X,"elevation":degrees above horizontal} in local axes.
The candidate can have an issue even when the main outline agrees. Pending features:
""" + json.dumps(items, ensure_ascii=False) + "\n"


def _camera(shot, views):
    if not isinstance(shot, dict):
        raise ValueError('unclear needs a "shot" for this feature (view and region, or azimuth and elevation)')
    if set(shot) == {"view", "region"} and shot["view"] in views:
        box = validate_vec(shot["region"], 4, 0, 1, "region")
        if box[0] >= box[2] or box[1] >= box[3] or max(box[2] - box[0], box[3] - box[1]) >= 1.:
            raise ValueError("a close-up needs positive width and height, smaller than the entire view")
        return {"view": shot["view"], "region": box}
    if set(shot) == {"azimuth", "elevation"}:
        return {"azimuth": validate_finite_float(shot["azimuth"], -math.inf, math.inf, "azimuth"),
                "elevation": validate_finite_float(shot["elevation"], -90, 90, "elevation")}
    raise ValueError("shot needs view and region, or azimuth and elevation")


def read(raw, items, views, *, initial):
    from . import part_views

    rows = raw.get("features") if isinstance(raw, dict) else None
    expected = {item["id"] for item in items}
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("Give one features entry per requested id: " + ", ".join(sorted(expected)))
    result = {}
    for row in rows:
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or key not in expected or key in result:
            raise ValueError("Use every requested id exactly once: " + ", ".join(sorted(expected)))
        view = row.get("view")
        if not isinstance(view, str) or view not in (views if initial else ("detail_" + key,)):
            raise ValueError(f"{key}: name its actual view")
        value = {k: v for k, v in row.items() if k not in ("id", "view", "shot")}
        if initial and value.get("status") == "unclear":
            if set(value) != {"note", "status"} or not isinstance(value["note"], str) or not value["note"].strip():
                raise ValueError(f"{key}: describe what prevents inspection in this view")
            value["shot"] = _camera(row.get("shot"), views)
        else:
            if "shot" in row or set(value) - {"status", "fix", "priority", "note"}:
                raise ValueError(f"{key}: shots are only requested for unclear features on the initial board")
            part_views.observation(key, value)
        result[key] = {"view": view, **value}
    return result


def _zoom(camera, box):
    left, top, right, bottom = box
    up = np.asarray(camera["up"])
    horizontal = np.cross(up, camera["eye"])
    shift = horizontal * ((left + right - 1) / 2) + up * ((1 - top - bottom) / 2)
    center = np.array(camera["center"]) + shift * camera["span"]
    return {**camera, "center": center.tolist(), "span": max(right - left, bottom - top) * camera["span"]}


@procs.span("render")
def _photograph(ctx, state, shots, cameras, folder, locator):
    from . import part_views

    cid, part = state["component"]["id"], state["part"]
    model = part_views.checked_mesh(cid, part)
    scene = None
    requested = {}
    for key, shot in shots.items():
        ctx.check_cancelled()
        if "view" in shot:
            camera = _zoom(cameras[shot["view"]], shot["region"])
        else:
            if scene is None:
                scene = quality_render.load_scene(model, geometry_only=True)[0]
            camera = quality_render.orbit_projection(scene, shot["azimuth"], shot["elevation"], size=part_views.SIDE)
        requested[key] = camera
    locate = locator is not None and any(key in locator.rows for key in requested)
    frames, _ = material_views.capture(ctx, model, None, part["sha256"], requested, part_views.SIDE,
                                       **({"locator": locator, "detail": True} if locate else {}))
    part_views.checked_mesh(cid, part)
    records = {}
    for key, shot in shots.items():
        rgb, _, grid = frames[key]
        path = folder / f"detail_{key}.png"
        panels = [rgb, grid] if grid is not None else [rgb]
        pixels = {}
        if locator is not None and key in locator.rows:
            panels.append(locator.panel("detail_" + key))
            pixels["projectedPixels"] = locator.rows[key]["pixels"]["detail_" + key]
        Image.fromarray(np.hstack(panels)).save(path)
        records[key] = {"shot": shot, "camera": requested[key], "path": str(path), "sha256": file_digest(path)}
        records[key].update(pixels)
        ctx.log(f"{cid} / {key}", picture=path)
    return records


def _fingerprint(report, data):
    sources = {key: report[key] for key in ("componentId", "modelSha256", "sheetSha256", "comparisonSha256")}
    binding = {**sources, "extra": report.get("extraSha256"), "features": data}
    if "surfaceMap" in report.get("studio", {}):
        binding["surfaceMap"] = report["studio"]["surfaceMap"]
    return hashlib.sha256(json.dumps(binding, sort_keys=True, allow_nan=False).encode()).hexdigest()


def finish(ctx, state, report, files, question, items, responses, folder, locator=None):
    """The second session (if needed) can only settle outstanding items, never the four angle verdicts."""
    from . import part_views

    cameras = report["studio"]["cameras"]
    requested = {k: r["shot"] for k, r in responses.items() if r["status"] == "unclear"}
    shots = {}
    if requested:
        shots = _photograph(ctx, state, requested, cameras, folder, locator)
        extra = {f"detail_{key}.png": Path(row["path"]) for key, row in shots.items()}
        remainder = [r for r in items if r["id"] in requested]
        text = ("comparison.png compares reference to the actual GLB in the viewer, followed by diagnostic images. "
                "Rows in order: " + ", ".join(cameras) + ". Only these details were still unclear. Each detail_ID.png "
                "shows that feature's requested camera, in the same viewer, on the same GLB. A checkerboard "
                "when present shows transmission. Return only "
                '{"features":[{"id":"...","view":"detail_ID","status":"match|change|unclear","note":"visible evidence"}]}. '
                'For "change" include "fix":"mat" or "shape" and "priority":"critical", "major" or "minor". An unclear item cannot pass. '
                "Previous viewing requests and features: " + json.dumps([requested, remainder], ensure_ascii=False))
        if locator is not None:
            text += (" When the item has a surface ID, the last panel is its locator. The location is projected "
                     "from the viewer's frontmost samples. Verify optical behaviour only in the rendered viewer columns. "
                     "An obscured surface cannot pass. " + json.dumps(locator.rows, ensure_ascii=False))

        def resolve(raw):
            result = read(raw, remainder, (), initial=False)
            for item in remainder:
                if "surface" in item:
                    key = item["id"]
                    surface_map.verify(item, result[key]["view"], locator.rows, shot=shots[key])
            return result

        result = ai.ask(ctx, question + "\n" + text, resolve,
                        files={**files, **extra}, review=True, agent=True).value
        responses = {**responses, **result}
    data = {"items": items, "responses": responses, "shots": shots}
    proof = {**data, "sha256": _fingerprint(report, data)}
    findings = check(report, proof, part_views.verdict(report, report.get("extraSha256", {})))
    return {**{k: v for k, v in report.items() if k not in ("minor", "later")}, **findings, "featureProof": proof}


def check(report, proof, findings):
    """Recover the exact findings from persisted data, validating close-ups and the original comparison."""
    from . import part_views

    data = {k: proof[k] for k in ("items", "responses", "shots")}
    if _fingerprint(report, data) != proof["sha256"]:
        raise ValueError("feature evidence changed")
    items, observations, shots = data["items"], data["responses"], data["shots"]
    ids = {i["id"] for i in items}
    if not items or len(ids) != len(items) or set(observations) != ids or set(shots) - ids:
        raise ValueError("incomplete feature evidence")
    faults = [*findings["faults"], *findings.get("minor", ()), *findings.get("later", ())]
    for item in items:
        key = item["id"]
        row = observations[key]
        surface_map.verify(item, row["view"], report.get("studio", {}).get("surfaceMap", {}), shot=shots.get(key))
        if key in shots:
            record = shots[key]
            if file_digest(Path(record["path"])) != record["sha256"]:
                raise ValueError("feature close-up changed")
        read({"features": [{"id": key, **row}]}, [item], tuple(findings["views"]), initial=key not in shots)
        if row["status"] == "unclear":
            raise ValueError("feature unresolved")
        if row["status"] == "change":
            faults.append(part_views.finding(row["view"], row, f"{item['text']}: {row['note']}"))
    return {"views": findings["views"], **part_views.sorted_out(faults, report.get("surfacesLater") is True)}


def unresolved(component, part):
    """Called only after checking the exact report and its supporting files again."""
    proof = (part.get("viewReview") or {}).get("featureProof") or {}
    shown = {i["id"]: i for i in proof.get("items", ())
             if proof["responses"][i["id"]]["status"] == "match" or proof["responses"][i["id"]].get("priority") == "minor"}
    return [item["id"] for item in required(component, part) if shown.get(item["id"]) != item]
