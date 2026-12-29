"""Read-only, counterbalanced review of an archived master and one of its material edits."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import TypedDict

from PIL import Image

from ... import ai, material_center
from ...i18n import current_locale, tr
from ...store import Problem, file_digest
from .. import gates, inputs, procs
from . import assemble, assembly_review, material_views
from .state import modelling_brief

ORDERS = {"forward": ("master", "current"), "reverse": ("current", "master")}
PREFERENCES = ("A", "B", "equal", "unclear")
CRITERIA = ("materials", "overall")


class PairState(TypedDict, total=False):
    brief: str
    files: dict
    views: list[str]
    report: dict


def _sources(ctx, state):
    run = ctx.runtime._need(state["reviewRunId"])
    if (run["project_id"] != ctx.project_id or run["workflow_id"] != ctx.workflow_id
            or run["graph"] != "main" or run["parent_run_id"] or run["status"] != "completed"):
        raise Problem(422, tr("找不到这个工作流运行"))
    source = ctx.runtime._graph(run).get_state(ctx.runtime._config(run["run_id"])).values
    master = source.get("master") or {}
    original = master.get("assetId")
    if (not original or original != run["final_asset_id"] or not master.get("sha256")
            or master["sha256"] != (source.get("masterReview") or {}).get("modelSha256")
            or not source.get("conceptSource") or not source.get("conceptPath")):
        raise assemble._review_changed()
    current = state["sourceAssetId"]
    paths = {"master": material_center.model(ctx.store, original, master["sha256"]),
             "current": material_center.model(ctx.store, current)}
    edits = material_center.edited_from(ctx.store, current, original)
    versions = {"master": {"assetId": original, "sha256": master["sha256"]},
                "current": {"assetId": current, "sha256": edits[-1]["sha256"]}}
    if file_digest(paths["current"]) != versions["current"]["sha256"]:
        raise assemble._review_changed()
    return source, paths, versions


def _file(ctx, path):
    return {"src": path.relative_to(ctx.run_dir).as_posix(), "sha256": file_digest(path)}


def _primary(source):
    return "concept" + Path(source["conceptPath"]).suffix


def _checked(ctx, files):
    paths = {}
    for name, item in files.items():
        path = (ctx.run_dir / item["src"]).resolve()
        if (not path.is_relative_to(ctx.run_dir.resolve()) or not path.is_file()
                or file_digest(path) != item["sha256"]):
            raise assemble._review_changed()
        paths[name] = path
    return paths


def review_frames(state):
    ctx = gates.context()
    source, paths, versions = _sources(ctx, state)
    return {"reviewFiles": capture_pair(ctx, source, paths, versions)}


def capture_pair(ctx, source, paths, versions):
    """Prepare a registered comparison from two caller-verified GLBs. Never writes either source."""
    cam = source.get("camera") or {}
    registered = material_views.fitted_camera(cam)
    if not registered:
        raise Problem(422, tr("缺少可对齐的概念图机位，请先复核母版"))
    out = ctx.new_dir()
    brief = modelling_brief(source)
    refs = {}
    brief += inputs.add_to_question(ctx.store, source.get("pictures"), refs)
    concept = Path(source["conceptPath"])
    primary = _primary(source)
    refs[primary] = concept
    references = {name: _file(ctx, Path(shutil.copyfile(path, out / name))) for name, path in refs.items()}
    if references[primary]["sha256"] != source["conceptSource"]["sha256"]:
        raise assemble._review_changed()

    with procs.span("render"):
        _, scene = assemble._view(paths["master"], True)
        # Establish framing and light once. Independent fits could hide a difference.
        opts = assemble.light_options(ctx, source, scene, True)
        cameras = {key: material_views.orthographic(scene, scene.orbit(*angles))
                   for key, angles in assemble.ANGLES.items()}
        del scene
        views = {}
        for role, model in paths.items():
            ctx.check_cancelled()
            folder = out / role
            folder.mkdir()
            lights = assemble.lit_views(ctx, model, folder, opts, required=True)
            images = {key: _file(ctx, Path(path)) for key, path in lights.items()}
            digest = versions[role]["sha256"]
            images["viewerPbr"] = _file(ctx, material_views.fitted_image(ctx, model, digest, cam, folder, 1024))
            frames, _ = material_views.capture(ctx, model, None, digest, cameras, 512)
            for name, (rgb, _, _) in frames.items():
                path = folder / f"{name}.png"
                Image.fromarray(rgb).save(path)
                images[name] = _file(ctx, path)
            if file_digest(model) != digest:
                raise assemble._review_changed()
            views[role] = images
    return {"brief": brief, "references": references, "versions": versions, "views": views}


def _input(evidence, order):
    views = evidence["views"]
    keys = ["viewerPbr", "conceptCamera", "studioLight", *assemble.ANGLES]
    files = dict(evidence["references"])
    for label, role in zip("AB", order, strict=True):
        if set(views[role]) != set(keys):
            raise assemble._review_changed()
        files.update({f"{label}_{name}.png": views[role][name] for name in keys})
    return {"brief": evidence["brief"], "files": files, "views": keys}


def _schema(views):
    def obj(props):
        return {"type": "object", "properties": props, "required": list(props)}

    number = {"type": "number", "minimum": 0, "maximum": 10}
    entry = obj({"score": number, "grades": obj({key: number for key in assembly_review.AXES}),
                 "assessment": assembly_review.assessment_schema(views)})
    preference = obj({"closer": {"type": "string", "enum": list(PREFERENCES)},
                      "note": {"type": "string"}, "view": {"type": "string", "enum": views}})
    return obj({"A": entry, "B": entry, **{key: preference for key in CRITERIA}})


def _validate(raw, views):
    if not isinstance(raw, dict) or set(raw) != {"A", "B", *CRITERIA}:
        raise ValueError("Expected A, B, materials, overall")
    for key in "AB":
        entry = raw[key]
        if not isinstance(entry, dict) or set(entry) != {"score", "grades", "assessment"}:
            raise ValueError(f"{key} requires score, grades, assessment")
        if type(entry["score"]) not in (int, float) or not 0 <= entry["score"] <= 10:
            raise ValueError(f"{key}.score must be a number in 0..10")
        assembly_review.checked_grades(entry)
        assembly_review.assessment(entry, views)
    for key in CRITERIA:
        vote = raw[key]
        if (not isinstance(vote, dict) or set(vote) != {"closer", "view", "note"}
                or vote["closer"] not in PREFERENCES or vote["view"] not in views
                or not isinstance(vote["note"], str) or not vote["note"].strip()):
            raise ValueError(f"{key} requires closer {PREFERENCES}, view {views} and a non-empty note")
    return raw


def assess_pair(state):
    ctx = gates.context()
    files = _checked(ctx, state["files"])
    views = state["views"]
    question = f"""Compare two rendered models A and B to the same concept and request. A_<view>.png and
B_<view>.png use identical framing and illumination for each view. viewerPbr is the workshop image.
conceptCamera and studioLight are two Blender lighting conditions from that same viewpoint. The six
other views show the same GLBs with the workshop lights. Use the render IDs without A_ or B_.
For EACH of A and B give an independent object containing score, grades and assessment.
{assembly_review.assessment_instructions(views)}
Also supply top-level materials and overall, each with "closer" (A or B for stronger correspondence
to the concept in this respect, equal for no discernible difference, unclear if insufficient evidence),
"view" and "note" (visible evidence in {current_locale()}). Compare the images themselves. Differences
in lighting between views are not changes between versions. Prior approvals and scores are not provided.
{state["brief"]}"""
    result = ai.ask(ctx, question, lambda raw: _validate(raw, views), files=files,
                    review=True, agent=True, schema=_schema(views)).value
    _checked(ctx, state["files"])
    return {"report": result}


def output(state):
    return state["report"]


def _combine(evidence, replies):
    if len(replies) != len(ORDERS) or {row["key"] for row in replies} != set(ORDERS):
        raise assemble._review_changed()
    rounds = []
    for row in replies:
        if row["status"] != "completed" or not row.get("output"):
            raise Problem(422, row.get("error") or tr("高模未完成整机复核"))
        order = ORDERS[row["key"]]
        result = _validate(row["output"], _input(evidence, order)["views"])
        labels = dict(zip("AB", order, strict=True))
        record = {"order": list(order), **{role: result[key] for key, role in labels.items()}}
        for key in CRITERIA:
            vote = result[key]
            record[key] = {**vote, "closer": labels.get(vote["closer"], vote["closer"])}
        rounds.append(record)
    summary = {}
    for key in CRITERIA:
        outcomes = {item[key]["closer"] for item in rounds}
        summary[key] = outcomes.pop() if len(outcomes) == 1 else "disagree"
    return {k: evidence[k] for k in ("versions", "references", "views")} | {"rounds": rounds, "summary": summary}


def review_versions(state):
    ctx = gates.context()
    evidence = state["reviewFiles"]
    specs = [{"graph": "pair", "key": key, "required": True, "title": tr("版本对照") + f" {i}",
              "input": _input(evidence, order)} for i, (key, order) in enumerate(ORDERS.items(), 1)]
    replies = gates.wait_children(specs)
    source, _, versions = _sources(ctx, state)
    concept = evidence["references"].get(_primary(source))
    if (versions != evidence["versions"] or not concept or concept["sha256"] != source["conceptSource"]["sha256"]
            or file_digest(Path(source["conceptPath"])) != concept["sha256"]):
        raise assemble._review_changed()
    _checked(ctx, specs[0]["input"]["files"])
    return {"visualReview": _combine(evidence, replies)}
