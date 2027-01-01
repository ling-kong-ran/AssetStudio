"""The ways through the workflows that test_workflow_every_step.py takes, on the smallest things that go all the way."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from core_daemon import designing, mcp_compact, motion_edit, motion_library, rig_linter, ui_vector
from core_daemon.motion_design.rig import STANDARD, Motion, read_clip, write_clip
from core_daemon.sound_design import make
from core_daemon.vfx import judge, parts, schema
from core_daemon.ui_design import design as ui_design, make as ui_make
from core_daemon.workflow import registry

import motion_designs
import scene_fixtures
import sound_designs
import ui_documents
import website_desktop
from _workflow_model3d_helpers import fake_sheet_png
from app_window import Window
from engine_clips import engine_character
from every_step import FakePage, Flow, Session, World, picture
from glb_fixture import sample_glb
from joint_fixtures import chest
from material_fixtures import build_fixture_part
from places import TESTS
from scripted_websites import Visit
from stage_quality_helpers import box_part, write_glb_parts
from test_workflow_motion_graph import FakeBlender, cast_clip, fault
from test_workflow_ui import postcards
from test_workflow_vfx_graph import FILMED, clip

registry.load_builtin()
FIXTURES = TESTS / "fixtures"
# How a finished work is looked at by who takes pictures but no film, and an answer that lets it pass.
WATCHED = "Review the work in moments-1.png"
ACCEPTED = {"decision": "accept", "observation": "it moves", "start": 0, "end": 0.1, "correction": ""}


def data_uri(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


# ------------------------------------------------------------------ an agent works in a workshop


def _breath(world: World, name: str) -> str:
    whole = read_clip(motion_library.load_preset_glb_bytes("casual_idle_breath"))
    clip = Motion({joint: turns[:8] for joint, turns in whole.turns.items()}, whole.hips[:8])
    return world.store.import_bytes(write_clip(clip, name), name, source="motion", skeleton_standard=STANDARD)["id"]


def _chest(world: World, name: str, **more: Any) -> str:
    return world.store.import_path(chest(world.folder / f"{name}.glb", **more), source="mcp", name=name)["id"]


def _in_a_workshop(world: World) -> None:
    """The model that designs leaves the request to the agent with the tools."""
    world.channels()
    world.model = lambda question: {"tools": "Rigging, not a design."}

    def agent(session: Session) -> str:
        if session.scope == "motion":
            _breath(world, "made")
        else:
            asyncio.run(mcp_compact.run_command(world.store, {"type": "item.update", "id": "a", "patch": {"x": 1}, "target": session.scope}))
        return "done"

    world.agent = agent
    world.page = _on_stage  # the marked effect is shown to whoever is asked first
    world.window = window = Window(scene_fixtures.scene(items=[scene_fixtures.effect("a")]))
    world.open = window.made_outside


def _change_model(world: World) -> None:
    """Retain one part using its original views and request a drawing of the replacement."""
    world.channels()
    world.draw = _drawn
    world.page = _on_stage

    def agent(session: Session) -> Any:
        told = session.told
        if "Choose the drawing method for the next attempt" in told:
            return {"drawingMethod": "picture"}
        if "Plan the requested model edit" in told:
            assert all((session.dir / f"original_{i}.png").is_file() for i in range(6))
            return {"goals": {
                "case": {"source": "original_0", "description": "retain the body", "draw": False, "details": []},
                "cover": {"source": "original_1", "description": "plain rectangular lid", "draw": True,
                          "details": ["flat top"], "sizeYUp": [.6, .06, .4], "drawingMethod": "picture"}},
                "remove": [f"original_{i}" for i in range(2, 6)]}
        if "Check a drawn four-view sheet" in told:
            return _sheet_review()
        if "Associate the verified goals with the resulting GLB" in told:
            assert all((session.dir / f"candidate_{i}.png").is_file() for i in range(2))
            return {"pairs": {"case": "candidate_0", "cover": "candidate_1"}, "missing": [], "extra": []}
        if "Review one component independently" in told:
            assert (session.dir / "comparison.png").is_file()
            return _view_review()
        assert session.scope == "model_3d", told[:270]
        _chest(world, "made")
        return "done"

    world.agent = agent


AGENTS = [
    Flow("an agent makes a motion", "motion.standard", "new", lambda w: {"prompt": "stand"}, _in_a_workshop),
    Flow("an agent changes a motion", "motion.standard", "change", lambda w: {"prompt": "slower", "context": {"assetId": _breath(w, "old")}}, _in_a_workshop),
    Flow("an agent changes a model", "model_3d.standard", "change",
         lambda w: {"prompt": "Keep the body, fit a plain rectangular lid and remove the four accessories.",
                    "context": {"assetId": _chest(w, "old", extra=True)}}, _change_model),
    Flow("an agent changes an effect", "vfx.standard", "change", lambda w: {"prompt": "larger", "context": {"itemId": "a"}}, _in_a_workshop),
    Flow("an agent works in the scene", "scene.standard", "new", lambda w: {"prompt": "a square"}, _in_a_workshop),
]

# ------------------------------------------------------------------ a model designs, the app makes and shows it


def _task(question: str) -> dict[str, Any]:
    """The request at the end of a question to the model that designs."""
    return json.loads(question.split("\n# Correction")[0].splitlines()[-1])


def _designs(new: dict[str, Any], changed: dict[str, Any]):
    """A design, nothing to change after a look at it, and another one when a person asks for a change."""
    def model(question: str) -> dict[str, Any]:
        job = _task(question)
        if "currentDesign" in job and "The user" not in job["change"] and job["change"] != "deeper":
            return designing.KEEP
        return {"title": "Made", "category": new["category"], "design": changed if "currentDesign" in job else new["design"]}

    return model


def _shown(model: Callable[[str], Any]) -> Callable[[str], Any]:
    """The same model, asked as well which pictures show what is wanted, and whether the finished work, moment by moment, is right."""
    def answer(question: str) -> Any:
        if "Say which pictures are drawn" in question:
            return {"pictures": [{"seconds": 0.1, "prompt": "it stands"}, {"seconds": 0.5, "prompt": "it goes"}]}
        if WATCHED in question:
            return dict(ACCEPTED)
        return model(question)

    return answer


def _sounds(world: World) -> None:
    world.channels()
    world.model = _designs({"category": "sfx", "design": sound_designs.one({"type": "tone", "pitch": 700}, seconds=0.3)},
                           sound_designs.one({"type": "tone", "pitch": 300}, seconds=0.3))


def _motions(world: World) -> None:
    world.channels()
    lean = [{"t": 0, "turn": [8, 0, 0]}, {"t": 0.3, "turn": [8, 0, 0]}]
    world.model = _shown(_designs({"category": "combat", "design": motion_designs.from_clip("casual_idle_breath", 0.3, chest=lean)},
                                  motion_designs.from_clip("casual_idle_breath", 0.3)))


def _sectioned_motions(world: World) -> None:
    """Two independent intervals and one waiting for the first interval's keys."""
    world.channels()
    jobs = [{"id": name, "from": start, "to": end, "goal": name, "needs": needs}
            for name, start, end, needs in (("lean", 0, .1, []), ("hold", .1, .2, []), ("return", .2, .3, ["lean"]))]

    def model(question: str) -> Any:
        task = _task(question)
        if "section" in task:
            job = task["section"]
            assert set(task.get("dependencies", {})) == set(job["needs"])
            t = (job["from"] + job["to"]) / 2
            return {"keys": {"chest": [{"t": t, "turn": [8 - 20 * t, 0, 0]}]}}
        return {"title": "Made", "category": "combat", "design": motion_designs.from_clip("casual_idle_breath", .3), "sections": jobs}

    world.model = _shown(model)


def _laid_out(page: FakePage, code: str, argument: Any) -> Any:
    """The page of the interfaces: every node below the one before it."""
    if "show(i)" in code:
        page.shown = argument
    elif "measure()" in code:
        return ui_documents.rows(page.shown["document"], page.shown["artboard"])
    return None


def _interfaces(world: World) -> None:
    """The first screen is drawn alone, the two others side by side."""
    world.channels()
    world.page = _laid_out
    _, plan, drawn = postcards()

    def model(question: str) -> Any:
        job = _task(question)
        if question.startswith("Decide"):
            return plan
        if question.startswith("Draw"):
            return drawn[job["screen"]["id"]]
        if job["change"] in (ui_design.LOOK, ui_design.LOOK_AT_CHANGE):
            return ui_design.KEEP
        board = job["currentDocument"]["artboards"][0]
        return {"operations": [{"on": "node", "op": "set", "artboardId": board["id"], "id": "heading", "fields": {"text": "Greetings"}}]}

    world.model = model


def _document(world: World) -> dict[str, Any]:
    """The interfaces of `_interfaces`, finished."""
    _, plan, drawn = postcards()
    document = {**ui_make.empty("Mail"), **{name: plan["layout"]["look"][name] for name in ("colors", "textStyles")}}
    for screen in plan["layout"]["screens"][:2]:
        one, wrong = ui_design._drawn(world.store, drawn[screen["id"]], {**document, "artboards": []}, screen, [])
        assert not wrong
        document = {**one, "artboards": [*document["artboards"], {**one["artboards"][0], "x": 700 * len(document["artboards"])}]}
    return document


def _artboard(world: World) -> dict[str, Any]:
    """One of them, marked in the document of a person."""
    return {"projectId": ui_vector.save_document(world.store, _document(world))["projectId"], "artboardId": "cards", "artboardName": "Postcards"}


def _shield() -> dict[str, Any]:
    """The design of an effect with one texture that is still to be drawn."""
    graph = json.loads((FIXTURES / "vfx/shield.json").read_text(encoding="utf-8"))["graph"]
    layer = next(row for row in graph["layers"] if (row.get("look") or {}).get("mask"))
    layer["look"]["mask"] = {"type": "image", "texture": "sign", "grid": [1, 1], "cycles": 1}
    graph["textures"] = {"sign": {"prompt": "a crack"}}
    return graph


def _effects(world: World) -> None:
    world.channels()
    graph = _shield()
    phase, change = graph["design"]["phases"][0]["id"], parts.between(scene_fixtures.effect("a")["vfx"], graph)
    world.model = _shown(lambda question: {"title": "Made", "category": schema.CATEGORIES[0], "graph": change if "currentDesign" in _task(question) else graph,
                                           "beats": [{"phase": phase, "frame": frame, "shows": "x"} for frame in (0, 2)]})
    world.page = _on_stage


def _effects_after_a_film(world: World) -> None:
    """An effect held against a video, with two parts changed after that. The page shows the same whatever the design is, so whoever compares two
    versions sees no difference and no round brings anything."""
    _effects(world)
    first = world.model

    def model(question: str) -> dict[str, Any]:
        if set(_task(question)) == {"request", "pictures"}:
            return {"compared": {name: {"seen": "nothing", "nearer": "same"} for name in judge.ORDER}, "nearer": "same", "why": "they are alike"}
        answer = {**first(question), **({"view": FILMED} if '"view": {"part"' in question else {}), **({"closer": []} if '"closer": [[' in question else {})}
        if "currentDesign" in _task(question):
            answer["graph"] = {"design": {"seed": 5}, "layers": [{**answer["graph"]["layers"][0], "name": "Again"}]}
        return answer

    world.model = _shown(model)


def _effect_of_parts(world: World) -> None:
    """An effect of two parts at work at the same time, each with a texture of its own."""
    _effects(world)
    whole = world.model("{}")  # a question about a new one
    shared, layer = whole["graph"]["design"], next(row for row in whole["graph"]["layers"] if (row.get("look") or {}).get("mask", {}).get("type") == "image")
    phase = shared["phases"][0]["id"]

    def model(question: str) -> dict[str, Any]:
        part = _task(question).get("componentContract")
        if part is None:
            return {"assembly": {"title": "Made", "category": schema.CATEGORIES[0], "design": shared, "outputs": [{"id": "alone", "components": ["left"]}],
                    "components": [{"id": name, "references": [], "goal": name, "layers": [name], "after": [], "locked": False} for name in ("left", "right")]}}
        name = part["id"]
        own = {**layer, "id": name, "name": name, "phase": phase, "look": {**layer["look"], "mask": {**layer["look"]["mask"], "texture": f"sign_{name}"}}}
        return {**whole, "title": name, "graph": {"version": schema.VERSION, "design": shared, "layers": [own], "textures": {f"sign_{name}": {"prompt": f"a crack on the {name}"}}}}

    world.model = _shown(model)


def _placed_effects(world: World) -> None:
    """The window with the scene in which the marked effect stands."""
    _effects(world)
    world.window = window = Window(scene_fixtures.scene(items=[scene_fixtures.effect("a")]))
    world.open = window.made_outside


def _on_stage(page: FakePage, code: str, argument: Any) -> Any:
    """The page of the effects and scenes: a square where something is to be seen."""
    if "ModelPage.open(i)" in code:
        page.size = {"width": argument["size"], "height": argument["size"]}
        page.surfaces = [row["index"] for row in argument.get("locator", [])]
    if "view.materials" in code:
        return [{"opacity": 1}]
    if "view.draw(i)" in code:
        image = picture("model", (page.size["width"], page.size["height"]), (255, 255, 255))
        data = "data:image/png;base64," + base64.b64encode(image).decode()
        result = {"color": data, "solid": data, "transmission": None}
        if page.surfaces:
            ids = np.resize(np.asarray(page.surfaces, dtype="<u4"), (page.size["height"], page.size["width"]))
            result["locator"] = "data:application/octet-stream;base64," + base64.b64encode(ids.tobytes()).decode()
        return result
    if "capture(i)" in code:
        size = (argument["width"], argument["height"])
        if argument["frame"] < 0 or argument["counting"]:
            return base64.b64encode(picture("stage", size, (20, 20, 20))).decode()
        return base64.b64encode(picture([argument["frame"], argument["only"]], size, (20, 20, 20))).decode()
    if "show(i)" in code:
        page.shown = argument
    if "around(i)" in code:
        return base64.b64encode(np.full((argument, 2 * argument, 4), 0.5, "<f4").tobytes()).decode()
    return None


DESIGNS = [
    Flow("a new sound", "sfx.standard", "new", lambda w: {"prompt": "a bell"}, _sounds),
    Flow("a changed sound", "sfx.standard", "change", lambda w: {"prompt": "deeper", "context": {"assetId": sound(w)}}, _sounds),
    Flow("a sound that is handed over", "sfx.standard", "deliver", lambda w: {
        "prompt": "a bell", "name": "Bell", "category": "sfx", "design": sound_designs.one({"type": "tone", "pitch": 500}, seconds=0.3)}, _sounds),
    Flow("a new motion", "motion.standard", "new", lambda w: {"prompt": "lean"}, _motions),
    Flow("a changed motion", "motion.standard", "change", lambda w: {"prompt": "deeper", "context": {"assetId": _breath(w, "old")}}, _motions),
    Flow("a new sectioned motion", "motion.standard", "new", lambda w: {"prompt": "lean in stages"}, _sectioned_motions),
    Flow("a changed sectioned motion", "motion.standard", "change", lambda w: {"prompt": "deeper in stages", "context": {"assetId": _breath(w, "old")}},
         _sectioned_motions),
    Flow("a new effect", "vfx.standard", "new", lambda w: {"prompt": "a shield"}, _effects),
    Flow("an effect after a video", "vfx.standard", "new", lambda w: {"prompt": "a shield", "attachments": clip(w.store, 6)}, _effects_after_a_film),
    Flow("an effect of two parts", "vfx.standard", "new", lambda w: {"prompt": "a shield"}, _effect_of_parts),
    Flow("a changed effect", "vfx.standard", "change", lambda w: {"prompt": "larger", "context": {"itemId": "a"}}, _placed_effects),
    Flow("an effect that is handed over", "vfx.standard", "deliver", lambda w: {
        "prompt": "a shield", "name": "Shield", "category": schema.CATEGORIES[0], "graph": _shield(), "engines": ["godot"]}, _effects),
    Flow("new interfaces", "ui.standard", "new", lambda w: {"prompt": "postcards"}, _interfaces),
    Flow("a changed interface", "ui.standard", "change", lambda w: {"prompt": "greet", "context": _artboard(w)}, _interfaces),
    Flow("interfaces that are handed over", "ui.standard", "deliver", lambda w: {"document": _document(w)}, _interfaces),
]


# ------------------------------------------------------------------ 3D modelling


PARTS = {"body": ([1.0, 0.6, 0.7], [0, 0.3, 0]), "lid": ([1.0, 0.2, 0.7], [0, 0.7, 0])}  # size and centre


def _seen(size: list[float], centre: list[float]) -> np.ndarray:
    """Where the eight corners of a box are in the concept picture, 0..1. Counted x, y, z from the lowest one."""
    corners = np.array([[centre[axis] + size[axis] * (at[axis] - 0.5) for axis in range(3)] for at in np.ndindex(2, 2, 2)])
    back, up = (corners[:, 0] + corners[:, 2]) * 0.707, corners[:, 1] - 0.4
    depth = 3 - 0.94 * back - 0.34 * up
    return 0.5 + 1.4 * np.stack([(corners[:, 0] - corners[:, 2]) * 0.707, 0.34 * back - 0.94 * up], axis=1) / depth[:, None]


def _inside(size: list[float], centre: list[float], face: tuple[int, ...]) -> list[float]:
    """A piece of one face, with nothing of the white paper around it."""
    x, y = _seen(size, centre)[list(face)].mean(axis=0)
    return [x - 0.05, y - 0.03, x + 0.05, y + 0.03]


def _plan() -> dict[str, Any]:
    """A box with a lid on it."""
    return {"category": "small_prop", "includeColliders": True,
            "title": "Chest", "visibleKinds": len(PARTS), "targetLength": 1.0, "notes": "", "assetType": "rigid_assembly", "parts": [
        {"id": name, "label": name.title(), "assembly": "main", "description": f"the {name} of a chest", "details": ["a plain front"],
         "material": "painted metal", "formType": "hard_surface", "drawingMethod": "picture", "backend": None, "embedIn": [], "thin": False, "inferred": [], "joint": None, "primitive": None,
         "cropBox": _inside(size, centre, (2, 3, 7, 6) if name == "lid" else (1, 3, 7, 5)),
         "placements": [{"id": f"{name}_1", "centerYUp": centre, "sizeYUp": size, "rotationYDeg": 0, "mirrorX": False,
                         "imageBox": [*_seen(size, centre).min(axis=0).tolist(), *_seen(size, centre).max(axis=0).tolist()]}]}
        for name, (size, centre) in PARTS.items()]}


def _modules() -> dict[str, Any]:
    """The same model for the two agents that each build a group of its parts at the same time."""
    return {"category": "small_prop", "includeColliders": True,
            "surfaces": {"skin": {"substance": "alloy", "finish": "satin", "tone": "blue gray"},
                         "rim": {"substance": "alloy", "finish": "polished", "tone": "gray"},
                         "coat": {"substance": "alloy", "finish": "brushed", "tone": "gray"}},
            "title": "Chest", "targetLength": 1.0, "assetType": "rigid_assembly", "style": "plain metal",
            "modules": {
        f"{part['id']}_group": {"title": part["label"], "members": [[
            part["id"], part["label"], part["description"], part["details"], {"body": "skin rim", "lid": "coat"}[part["id"]],
            [[*part["placements"][0]["centerYUp"], *part["placements"][0]["sizeYUp"], 0, part["placements"][0]["imageBox"]]], {"formType": "hard_surface", "drawingMethod": "picture"}]]}
        for part in _plan()["parts"]}}


def _studied() -> dict[str, Any]:
    """The surfaces of the same model, designed beside the plan under marks of their own."""
    return {"palette": {"one": ["5a5a64", 0.5, 0.3, {}], "two": ["717171", 0.4, 0.5, {}]},
            "materialSources": {"one": {"designation": {"substance": "alloy", "finish": "satin", "tone": "blue gray"}},
                                "two": {"designation": {"substance": "alloy", "finish": "brushed", "tone": "gray"}}}}


def _drawn(body: str) -> bytes:
    """What the image model draws for the modelling: the concept, a sheet with four views, or one part."""
    whole = "A 3D model of the object is built from this picture" in body
    if sides := re.search(r"width, height, depth\): \[([\d., ]+)\]", body):
        return fake_sheet_png([float(side) for side in sides[1].split(",")])
    im = Image.new("RGB", (512, 512), (255, 255, 255))
    pen = ImageDraw.Draw(im)
    for size, centre in PARTS.values() if whole else [PARTS["lid"]]:
        for face, shade in (((2, 3, 7, 6), 1.0), ((1, 3, 7, 5), 0.95), ((4, 5, 7, 6), 0.9)):  # top, front, right
            pen.polygon([tuple(spot * 512) for spot in _seen(size, centre)[list(face)]], fill=tuple(int(shade * part) for part in (106, 106, 114)))
    data = io.BytesIO()
    im.save(data, "PNG")
    return data.getvalue()


def _read(session: Session, name: str) -> Any:
    return json.loads((session.dir / name).read_text(encoding="utf-8"))


def _parts(session: Session) -> list[Any]:
    found = _read(session, "parts.json")
    return found["parts"] if isinstance(found, dict) else found


def _lid_from_a_website(request: dict[str, Any]) -> dict[str, Any]:
    return {"action": "approve", "itemDecisions": {item["id"]: {"backend": "tripo"} for item in request["items"] if item["id"] == "lid"}}


def _from_a_picture(world: World) -> dict[str, Any]:
    concept = world.folder / "concept.png"
    concept.write_bytes(_drawn("A 3D model of the object is built from this picture"))
    return {"conceptPath": str(concept), "name": "Chest"}


def _sheet_review() -> dict[str, Any]:
    good = {"status": "yes", "note": "single component"}
    return {"copies": dict(iso=1, top=1, front=1, right=1), "direction": good, "isolated": good,
            "cameras": {k: {"status": "yes", "note": f"observed {k} projection"} for k in ("iso", "top", "front", "right")},
            "details": [{"id": 1, "status": "yes", "note": "plain face in front"}]}


def _view_review() -> dict[str, Any]:
    return {"views": {k: {"status": "match", "note": "geometry verified"} for k in ("iso", "top", "front", "right")}}


def _feature_observations(question):
    data, _ = json.JSONDecoder().raw_decode(question.split("Feature checks per prototype (in order):", 1)[1].lstrip())
    return {cid: {"visualPass": True, "seen": 1, "note": "", "score": 9.5, "features": "Y" * request["flagCount"]}
            for cid, request in data.items()}


def _appearance(view):
    axes = ("silhouette", "spatial", "geometry", "materials", "lighting")
    note = {"view": view, "note": "the edges match the drawing"}
    return {"score": 9.5, "grades": dict.fromkeys(axes, 9.5),
            "assessment": {**dict.fromkeys((*axes, "score"), note), "brief": {**note, "status": "met"}}}


def _from_nothing(world: World, *, modules: bool = False) -> None:
    world.channels()
    world.page = _on_stage
    world.draw = _drawn
    _website(world, PARTS["lid"][0])
    site = world.agent

    def agent(session: Session) -> Any:
        told = session.told
        if session.scope == "website":
            return site(session)
        if "Choose the drawing method for the next attempt" in told:
            return {"drawingMethod": "picture"}
        if "Build the 3D part" in told:
            from _workflow_model3d_helpers import select_trial

            given = _read(session, "contract.json")["bounds"]
            mesh = write_glb_parts(session.dir / "trial.glb", [box_part("body", given["sizeYUp"], material=0)], materials=[{"name": "grey"}])
            select_trial(world.store, session.dir, mesh, "# a box")
            return "built"
        for start, answer in reversed({
            WATCHED: lambda: {**ACCEPTED, "changes": []},
            "You plan how a 3D model is built": lambda: _plan(),
            "Correct the placements that are wrong": lambda: {"changes": []},
            "Here is a concept image": lambda: {"missing": []},
            "Design reusable tiling PBR material sources": _studied,
            "Check a drawn four-view sheet": _sheet_review,
            "Review one component independently": _view_review,
            "Author the PBR material recipe": lambda: {"groups": [{
                "indices": list(range(len(_parts(session)))), "layers": build_fixture_part("metal_painted", color_overrides=["#5a5a64"] * 3)["layers"], "tags": []}]},
            "Review the 3D part": lambda: {"visualPass": True, "score": 9, "issues": [], **_view_review(),
                "checklist": [
                {"id": row["id"], "present": "yes", "note": "verified", "view": "front"}
                for row in _read(session, "checklist.json")["items"]]},
            "You review a finished 3D model": lambda: {"visualPass": True, "parts": {name: {"seen": 1, "note": ""} for name in PARTS}, "score": 9.5, "missing": [], "issues": []},
            "Feature checks per prototype": lambda: {
                "visualPass": True, "parts": {  # one that was accepted alone has no checks of its own here
                    **{name: {"seen": 1, "note": ""} for name in PARTS if f"- {name} (" in told}, **_feature_observations(told)},
                "missing": [], "issues": [], **_appearance("viewerPbr" if "viewerPbr.png" in told else "conceptCamera")},
            "This is the plan of the model of concept.png": lambda: {"details": {}, "missing": {}},
            "Return only the JSON inventory of the subject of concept.png": lambda: _modules() if modules else {"freeform": True},
            '{"module":': lambda: {"members": {
                name: [["box", {"body": "skin", "lid": "coat"}[name], 0, 0, 0, 100, 100, 100, {"bevel": 3}]] for name in PARTS if f'"{name}_group","required"' in told}},
        }.items()):
            if start in told:
                return answer()
        raise AssertionError(f"no stand-in for this question to the agent: {told[-3000:]}")

    world.agent = agent
    world.model = _told_by_the_channel


def _told_by_the_channel(question: str) -> dict[str, Any]:
    """The questions of these ways that the person's own channel answers."""
    if "samples.png shows PBR material samples, each under its mark. Each" in question:
        return {"surfaces": dict.fromkeys(("one", "two"), {"decision": "accept", "observation": "as in the picture"}), "palettePatch": {}}
    if "The plan of a model of concept.png names its surfaces" in question:
        return {"surfaces": {"skin": {"sample": "one"},  # none of the samples is one of the others
                             "rim": {"palette": ["717171", 0.2, 0.5, {}]}, "coat": {"palette": ["717171", 0.7, 0.5, {}]}}}
    assert "Is the visitor signed in" in question, f"no stand-in for this question to the model: {question[:300]}"
    return {"signedIn": True}


# ------------------------------------------------------------------ the scene, the check of a motion, a website


def _scene(world: World) -> dict[str, Any]:
    model = world.store.import_bytes(sample_glb(), "prop.glb", source="local")
    return {"deliver": {
        "name": "Altar", "target": "godot", "sampleFrames": [0, 20], "frame": {"width": 640, "height": 360},
        "actors": [{"id": "stone", "name": "Stone", "assetId": model["id"], "x": 1.0, "startFrame": 0, "speed": 1.0}],
        "items": [scene_fixtures.effect("light", startFrame=5)],
        "audioClips": [{"id": "bell", "audioId": sound(world), "name": "Bell", "startFrame": 3, "volume": 1.0}]}}


def _scenes(world: World) -> None:
    world.channels()
    world.page = _on_stage
    world.model = lambda question: {"patches": [{"targetId": "light", "field": "scale", "op": "set", "value": 0.5}]}


def _once_more(request: dict[str, Any]) -> dict[str, Any]:
    """The person wants the frames changed once."""
    if (request.get("data") or {}).get("reworkCount") == 0:
        return {"action": "revise", "note": "a smaller light", "itemDecisions": {request["items"][0]["id"]: {"note": "smaller"}}}
    return {"action": "approve"}


def _clip_on_a_figure(world: World) -> dict[str, Any]:
    clip = world.store.import_bytes(cast_clip(spike=True), "wave.glb", source="motion", skeleton_standard=STANDARD)
    model = world.store.import_bytes(engine_character(a_pose=True), "hero.glb", source="local", skeleton_standard=STANDARD)
    return {"deliver": {"assetId": clip["id"], "modelId": model["id"], "export": {"format": "glb", "skeletonStandard": "unity"}}}


def _figure_in_blender(world: World) -> None:
    """The clip is found to pull the skirt along until the figure is repaired."""
    def blender(script: str, argv: list[str]) -> str:
        given = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
        fake = FakeBlender()
        if script == rig_linter._BLENDER_DIAGNOSE_SCRIPT:
            repaired = motion_edit._load_glb(Path(given["glbPath"])).gltf["asset"].get("generator") == "fake repair"
            fake.faults = [[] if repaired else [fault("SKIRT_ARM_WEIGHT_BLEED")]]
        return fake(script, given)

    world.blender = blender


def _website_model(folder: Path, data: bytes) -> bytes:
    """Verify this simulator's unique download receipt, then compare the entire model without that serial."""
    from core_daemon import glb_file

    doc, payload, extra = glb_file.read(data)
    if "number" not in doc.get("extras", {}):
        return data
    number = doc["extras"]["number"]
    assert type(number) is int
    original, _, _ = glb_file.read(folder / f"website-{number}.glb")
    assert original["extras"] == {"number": number}
    del doc["extras"]["number"]
    return glb_file.dump(doc, payload, extra)


def _website(world: World, size: tuple[float, ...] = (1, 1, 1)) -> None:
    world.model = lambda question: {"signedIn": True}
    world.website_model = lambda data: _website_model(world.folder, data)

    def agent(session: Session) -> Any:
        number = len(list(world.folder.glob("website-*.glb")))  # another model every time, as from the real ones
        glb = write_glb_parts(world.folder / f"website-{number}.glb", [box_part("made", size, material=0)], materials=[{"name": "grey"}],
                              extras={"number": number})
        Visit(world.store, session.dir, session.told).make(glb)
        return ""

    world.agent = agent
    world.around.append(website_desktop.Desktop(world.store))


def _finished_model(world: World) -> dict[str, Any]:
    """The chest as a model that is there already, on its way to a game."""
    parts = [box_part(name, tuple(size), tuple(centre), material=0) for name, (size, centre) in PARTS.items()]
    made = write_glb_parts(world.folder / "finished.glb", parts, materials=[{"name": "grey"}])
    return {"inputKind": "model", "sourceAssetId": world.store.import_path(made, source="local", name="Chest")["id"],
            "assetType": "rigid_assembly", "name": "Chest", "engines": ["godot"], "budget": {"category": "medium_prop", "includeColliders": True}}


def _material_pair(world: World) -> dict[str, Any]:
    from core_daemon import material_center, projects
    from core_daemon.store import file_digest
    from core_daemon.workflow.runtime import WorkflowRuntime

    store = world.store
    original = _finished_model(world)["sourceAssetId"]
    master = {"assetId": original, "sha256": store.asset(original)["sha256"]}
    view = material_center.preview(store, surface={**master, "node": 0, "primitive": 0}, scope="instance",
                                   patch={"roughnessFactor": .25}, version_id=None, slots=[], snapshot=False)
    current = material_center.commit(store, view["id"], "Edit")["asset"]
    source = world.folder / "original.png"
    source.write_bytes(picture("reference"))
    runtime = WorkflowRuntime(store)
    try:
        definition = registry.get("model_3d.standard")
        base = runtime.records.create_run(project_id=projects.resolve_write_project(store),
                                          workflow_id=definition.id, workflow_version=definition.version,
                                          domain=definition.domain, status="completed", final_asset_id=original)
        runtime._graph(base).update_state(runtime._config(base["run_id"]), {
            "master": master, "masterOnly": True, "masterReview": {"modelSha256": master["sha256"]},
            "prompt": "a chest", "conceptPath": str(source),
            "conceptSource": {"origin": "supplied", "sha256": file_digest(source)},
            "camera": {"target": [0, 0, 0], "azimuthDeg": 5, "elevationDeg": 12, "distance": 4,
                       "image": {"scale": 1, "aspect": [1, 1], "offset": [.5, .5]}},
        }, as_node="arc")
    finally:
        runtime.close()
    return {"inputKind": "model", "reviewRunId": base["run_id"], "sourceAssetId": current["id"]}


def _review_pair(world: World):
    def answer(session):
        assert "Compare two rendered models" in session.told
        same = {"view": "viewerPbr", "note": "same contour", "closer": "equal"}
        return {"A": _appearance("viewerPbr"), "B": _appearance("viewerPbr"), "overall": same, "materials": same}

    world.page = _on_stage
    world.agent = answer


REST = [
    Flow("a model from a sentence", "model_3d.standard", "new", lambda w: {"prompt": "a chest", "assetType": "rigid_assembly", "name": "Chest"},
         _from_nothing, stops={"blueprint": True}, decide=_lid_from_a_website, needs_blender=True),
    Flow("a model in modules", "model_3d.standard", "new", _from_a_picture,
         lambda w: _from_nothing(w, modules=True), needs_blender=True),
    Flow("a finished model for a game", "model_3d.standard", "deliver", _finished_model, _from_nothing, needs_blender=True),
    Flow("compare material edits", "model_3d.standard", "deliver", _material_pair, _review_pair, needs_blender=True),
    Flow("a scene that is changed once", "scene.standard", "deliver", _scene, _scenes, stops={"review": True}, decide=_once_more),
    Flow("a clip on a figure", "motion.standard", "deliver", _clip_on_a_figure, _figure_in_blender, needs_blender=True),
]


def sound(world: World) -> str:
    return make.save(world.store, sound_designs.one({"type": "tone", "pitch": 800}, seconds=0.2), {}, name="old", category="sfx")[0]["id"]


# The usual way of a workshop goes first: the agent only adds the steps that are its own.
FLOWS = {flow.name: flow for flow in (*DESIGNS, *AGENTS, *REST)}
