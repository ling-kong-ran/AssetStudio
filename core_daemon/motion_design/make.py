"""A motion design as something to look at and as an entry of the library."""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass, replace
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
        raise Problem(422, tr("动作方案不符合格式：{problem}", problem="；".join(map(str, wrong))), code="MOTION_DESIGN")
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
    return gallery(folder, name, (motion.frames - 1) / FPS, look.film(motion, rods=rods), times,
                   look.moments(motion, [at for at, _ in times], rods=rods))


def gallery(folder: Path, name: str, seconds: float, thumbnail: bytes, times, images) -> dict[str, Any]:
    """The visible preview, individual moments for the planner, and a sheet for the confirmation gate."""
    rows = []
    for i, ((at, said), image) in enumerate(zip(times, images, strict=True)):
        path = folder / f"{name}_{i:02d}.png"
        image.save(path)
        rows.append({"seconds": at, "name": said, "path": str(path)})
    film, sheet = folder / f"{name}.webp", folder / f"{name}_sheet.png"
    film.write_bytes(thumbnail)
    sheet.write_bytes(designing.sheet([designing.Picture(f"{row['seconds']:.2f} s {row['name']}", Path(row["path"]).read_bytes()) for row in rows]))
    return {"filmPath": str(film), "sheetPath": str(sheet), "moments": rows, "seconds": round(seconds, 2)}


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


def target(store: Any, parent_id: str | None, model_id: str | None) -> str | None:
    """An existing animated character keeps its surface unless another model was explicitly selected."""
    if parent_id and not model_id and store.asset(parent_id).get("category") == "character_anim":
        return parent_id
    return model_id


def check_target(store, model_id):
    """Validate the exact retarget mapping before starting any design sessions."""
    source = motion_edit._load_glb(library.skeleton())
    try:
        with store.open_asset_path(model_id) as path:
            dest = motion_edit._load_glb(path)
        calibration = motion_edit._Calibration(source, dest, source_skeleton_standard=STANDARD,
                                               store=store, target_asset_id=model_id)
        if dest.gltf.get("meshes") and "hips" not in calibration.dst_map:
            motion_edit.raise_rig_map_required(model_id, ["hips"])
    except ValueError as exc:
        motion_edit.raise_rig_map_required(model_id, reason=str(exc))


@dataclass
class Candidate:
    """The exact clip before and after editable keys. Unapproved model bytes stay in memory."""
    base: bytes
    data: bytes
    name: str
    standard: str | None
    made: dict
    keys: motion_doc.MotionDocumentModel | None
    left: list[motion_doc.PoseKeyOverride]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


def build(store: Any, design: dict[str, Any], sources: dict[str, library.Source], *, solved: Solved, name: str,
          prompt: str = "", model_id: str | None = None, parent_id: str | None = None, mark: limit.Mark | None = None,
          made_by: dict[str, Any] | None = None, keyed: motion_doc.MotionDocumentModel | None = None) -> Candidate:
    """Apply the character mapping, local edit and hand keys in the same order for review and delivery."""
    rest = keyed.baseAssetId if keyed else parent_id  # the keys come on top of it again
    made = operation(design, sources, prompt=prompt, title=name, **({"modelId": model_id} if model_id else {}), **(made_by or {}))
    if mark:
        made.update(kind=PARTLY, mark={"joints": mark["joints"], "span": mark["span"]}, rest=rest,
                    loop=motion_doc.asset_loop(store, parent_id) is True)
    data = write_clip(solved.motion, name, loop=made["loop"])
    standard, own_name = STANDARD, name
    if model_id:
        target = store.asset(model_id)
        # Hips and feet fit the proportions of the character, arms keep clear of its body.
        with store.open_asset_path(model_id) as path:
            data = motion_edit.retarget_motion(data, path, store=store, target_asset_id=model_id, source_skeleton_standard=STANDARD)
        standard, own_name = target.get("skeletonStandard"), input_checks.sanitize_name(f"{Path(target['name']).stem}_{name}", name)
    if mark:
        data = limit.applied(store, rest, data, mark, loop=made["loop"], model_id=model_id, keyed=keyed)
    if inspect_glb_bytes_meta(data)["animation_count"] > 1:
        made["clipLoops"] = {}  # Never extend the designed clip's mark to other clips on this body.
    base, keys, left = data, None, []
    if keyed:
        onto = {"target_asset_id": model_id} if model_id else {"target_skeleton_standard": STANDARD}
        carried, left = motion_layer.onto(store, keyed, data, **onto)
        if motion_layer.adds(carried):
            keys = carried.model_copy(update={"assetId": model_id}) if model_id else carried
            rig = {"store": store} if model_id else {"skeleton_standard": STANDARD}
            data = motion_layer.bake(base, keys, loop=made["loop"], **rig)
    return Candidate(base, data, own_name, standard, made, keys, left)


def save(store: Any, design: dict[str, Any], sources: dict[str, library.Source], *, solved: Solved, name: str, category: str | None,
         prompt: str = "", model_id: str | None = None, parent_id: str | None = None, mark: limit.Mark | None = None,
         made_by: dict[str, Any] | None = None, source: str = "motion", keyed: motion_doc.MotionDocumentModel | None = None,
         reviewed: str | None = None) -> dict[str, Any]:
    """Publish the reviewed clip with its design and editable keys. Rebuild to detect changed inputs."""
    candidate = build(store, design, sources, solved=solved, name=name, prompt=prompt, model_id=model_id, parent_id=parent_id,
                      mark=mark, made_by=made_by, keyed=keyed)
    return publish(store, candidate, category=category, source=source, parent_id=parent_id, reviewed=reviewed)


def publish(store: Any, candidate: Candidate, *, category: str | None, source: str, parent_id: str | None, reviewed: str | None) -> dict[str, Any]:
    """Common publication boundary for the workflow and motion tool."""
    if reviewed is not None and reviewed != candidate.sha256:
        raise Problem(409, tr("当前动作和审片时不同，请重新预览并确认后入库"), code="MOTION_REVIEW_CHANGED")
    made, data = candidate.made, candidate.base
    model_id = made.get("modelId")
    origins = store.combined_origin_presets(model_id, *([parent_id] if "mark" in made else []), *(row["assetId"] for row in made["clips"].values() if "assetId" in row))

    def put() -> dict[str, Any]:
        record = store.import_bytes(
            data, f"{candidate.name}.glb", source=source, parent_id=parent_id or model_id, operation=made,
            category="character_anim" if inspect_glb_bytes_meta(data)["mesh_count"] else "motion_clip", origin_presets=origins or None,
            skeleton_standard=candidate.standard, motion_category=category)
        motion_doc.copy_rig_profile(store, model_id, record["id"])
        return record

    if candidate.keys is None:
        return put()
    document = candidate.keys.model_dump(exclude_unset=True)
    return motion_layer.commit_on_new(store, put, lambda _: document, reviewed=candidate.sha256)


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
