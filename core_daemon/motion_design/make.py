"""A motion design as something to look at and as an entry of the library."""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from .. import designing, input_checks, motion_doc, motion_edit, motion_layer, production
from ..i18n import tr
from ..store import Problem, inspect_glb_bytes_meta
from . import clips as library
from . import design as planning
from . import limit, look, measure
from .rig import FPS, STANDARD, Motion, read_clip, write_clip
from .schema import problems
from .solve import Solved, closed_hand, solve

SHOWN = 8  # pictures of a motion with fewer beats
KIND = "motion_design"  # what made an asset that carries its design
# What made one of which only a part follows a design: the next change starts from the motion itself.
PARTLY = "motion_design_part"


def checked(design: Any, sources: dict[str, library.Source], store: Any) -> tuple[Solved, list[measure.Finding]]:
    """The design as a motion, and what the measurements say. `sources`: its clips beside those that ship with the app. A design that breaks the format is refused with every place."""
    clips = library.open_all(store, design, sources)
    wrong = problems(design, {name: {"seconds": (clip["motion"].frames - 1) / FPS, "loop": clip["loop"]} for name, clip in clips.items()})
    if wrong:
        raise Problem(422, tr("动作方案不符合格式：{problem}", problem="；".join(map(str, wrong[:20]))), code="MOTION_DESIGN")
    solved = solve(design, clips)
    return solved, measure.findings(design, solved)


def moments(design: dict | None, motion: Motion) -> list[tuple[float, str]]:
    """The beats, and between them further moments where the gaps are widest."""
    end = (motion.frames - 1) / FPS
    rows = {round(min(beat["t"], end), 3): beat["name"] for beat in (design or {}).get("beats") or []}
    for edge in (0.0, round(end, 3)):
        rows.setdefault(edge, "")
    while len(rows) < min(SHOWN, motion.frames):
        times = sorted(rows)
        wide, at = max((b - a, a) for a, b in zip(times, times[1:]))
        if wide < 2 / FPS:
            break
        rows[round(at + wide / 2, 3)] = ""
    return sorted(rows.items())


def pictures(design: dict | None, solved_or_motion: Solved | Motion, folder: Path, name: str) -> dict[str, Any]:
    """The motion as a film, its moments one by one for the model, and all of them on one sheet for a person."""
    solved = solved_or_motion if isinstance(solved_or_motion, Solved) else None
    motion = solved.motion if solved else solved_or_motion
    rods = look.lines(design, solved) if solved else None
    times = moments(design, motion)
    rows = []
    for i, ((seconds, said), image) in enumerate(zip(times, look.moments(motion, [at for at, _ in times], rods=rods))):
        path = folder / f"{name}_{i:02d}.png"
        image.save(path)
        rows.append({"seconds": seconds, "name": said, "path": str(path)})
    film, sheet = folder / f"{name}.webp", folder / f"{name}_sheet.png"
    film.write_bytes(look.film(motion, rods=rods))
    sheet.write_bytes(designing.sheet([designing.Picture(f"{row['seconds']:.2f} s {row['name']}", Path(row["path"]).read_bytes()) for row in rows]))
    return {"filmPath": str(film), "sheetPath": str(sheet), "moments": rows, "seconds": round((motion.frames - 1) / FPS, 2)}


def from_words(store: Any, prompt: str, *, sent: Sequence[dict[str, Any]] = (), in_place: bool = False) -> dict[str, Any]:
    """A new motion in one go: designed after what was sent along (`sent`, rows of references.workshop_pictures), looked at once by the
    model, and measured."""
    references = designing.references(sent)
    made = planning.plan(store, prompt, pictures=references)
    solved, found = checked(made["design"], {}, store)
    with tempfile.TemporaryDirectory(prefix="motion_") as folder:
        shown = pictures(made["design"], solved, Path(folder), "motion")
        looked = planning.plan(
            store, prompt, previous=made["design"], change=planning.LOOK, looking=True, found=[str(one) for one in found],
            pictures=[*references, *(designing.Picture(f"CURRENT at {row['seconds']:.2f} s {row['name']}", Path(row["path"]).read_bytes(), "current")
                                     for row in shown["moments"])])
    if not looked["kept"]:
        made = {**looked, "name": made["name"]}
    if in_place:
        made["design"] = {**made["design"], "inPlace": True}
    solved, found = checked(made["design"], {}, store)
    return {**made, "solved": solved, "found": found}


def operation(design: dict[str, Any], sources: dict[str, library.Source], *, prompt: str, title: str, **more: Any) -> dict[str, Any]:
    """The record of a designed motion, from which a later change goes on."""
    return {"kind": KIND, "prompt": prompt, "title": title, "design": design, "clips": library.used(design, sources), "loop": design["loop"], **more}


def save(store: Any, design: dict[str, Any], sources: dict[str, library.Source], *, solved: Solved, name: str, category: str | None,
         prompt: str = "", model_id: str | None = None, parent_id: str | None = None, mark: limit.Mark | None = None,
         made_by: dict[str, Any] | None = None, source: str = "motion", keyed: motion_doc.MotionDocumentModel | None = None) -> dict[str, Any]:
    """The motion in the library, on the skeleton of `model_id` when there is one. It carries its design, so that a later
    change goes on from there. `mark`: all that is taken from the design, the rest is that of `parent_id`. `keyed`: what a
    person changed by hand on `parent_id`, laid on this one too."""
    def put() -> dict[str, Any]:
        return _put(store, design, sources, solved=solved, name=name, category=category, prompt=prompt, model_id=model_id, parent_id=parent_id,
                    mark=mark, made_by=made_by, source=source, keyed=keyed)

    if keyed is None:
        return put()

    def document(base: dict[str, Any]) -> dict[str, Any] | None:
        on_it, _ = motion_layer.onto(store, keyed, store.read_asset_bytes(base["id"], purpose="internal"), target_asset_id=base["id"])
        return on_it.model_dump(exclude_unset=True) if motion_layer.adds(on_it) else None

    return motion_layer.commit_on_new(store, put, document)


def _put(store: Any, design: dict[str, Any], sources: dict[str, library.Source], *, solved: Solved, name: str, category: str | None, prompt: str,
         model_id: str | None, parent_id: str | None, mark: limit.Mark | None, made_by: dict[str, Any] | None, source: str,
         keyed: motion_doc.MotionDocumentModel | None) -> dict[str, Any]:
    rest = keyed.baseAssetId if keyed else parent_id  # the keys come on top of it again
    made = operation(design, sources, prompt=prompt, title=name, **({"modelId": model_id} if model_id else {}), **(made_by or {}))
    if mark:
        made.update(kind=PARTLY, mark={"joints": mark["joints"], "span": mark["span"]}, rest=rest,
                    loop=motion_doc.recorded_loop(store.operation(parent_id)) is True)
    data = write_clip(solved.motion, name)
    standard, own_name = STANDARD, name
    if model_id:
        target = store.asset(model_id)
        # Hips and feet fit the proportions of the character, arms keep clear of its body.
        with store.open_asset_path(model_id) as path:
            data = motion_edit.retarget_motion(data, path, store=store, target_asset_id=model_id, source_skeleton_standard=STANDARD)
        standard, own_name = target.get("skeletonStandard"), input_checks.sanitize_name(f"{Path(target['name']).stem}_{name}", name)
    if mark:
        data = limit.applied(store, rest, data, mark, loop=made["loop"], model_id=model_id, keyed=keyed)
    origins = store.combined_origin_presets(model_id, *([parent_id] if mark else []), *(row["assetId"] for row in made["clips"].values() if "assetId" in row))
    record = store.import_bytes(
        data, f"{own_name}.glb", source=source, parent_id=parent_id or model_id, operation=made,
        category="character_anim" if inspect_glb_bytes_meta(data)["mesh_count"] else "motion_clip", origin_presets=origins or None,
        skeleton_standard=standard, motion_category=category)
    motion_doc.copy_rig_profile(store, model_id, record["id"])
    return record


def with_keys(store: Any, doc: motion_doc.MotionDocumentModel, solved: Solved, *, loop: bool) -> tuple[Solved, list[motion_doc.PoseKeyOverride]]:
    """The motion with what a person changed on it by hand (`motion_layer`) laid on, and the keys it has no frame or joint for."""
    clip = write_clip(solved.motion, "design")
    on_it, left = motion_layer.onto(store, doc, clip, target_skeleton_standard=STANDARD)
    if not motion_layer.adds(on_it):
        return solved, left
    motion = read_clip(motion_layer.bake(clip, on_it, loop=loop, skeleton_standard=STANDARD))
    hands = {side: (middle + solved.shift, axes) for side in solved.hands for middle, axes in [closed_hand(motion, side)]}
    return replace(solved, motion=motion, hands=hands), left


def of_asset(store: Any, ident: str) -> dict[str, Any] | None:
    """The design an asset was made from, with its clips; None for one that does not follow a design throughout. Pose keys lie on top of it."""
    keyed = motion_doc.kept(store, ident)
    made = store.operation(keyed.baseAssetId if keyed else ident)
    return made if isinstance(made, dict) and made.get("kind") == KIND else None


def filmed(store: Any, video: Path, name: str) -> dict[str, Any]:
    """The movement of the person in a video as a clip of the library."""
    return production.import_video_motion(store, video, name=input_checks.sanitize_name(name, "video_motion"), foot_lock=True)
