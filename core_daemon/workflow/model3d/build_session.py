"""The session of the agent program that builds one part with Blender. It leaves the model and the script that makes it."""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ... import agent_files, ai
from ...i18n import tr
from ...store import Problem, file_digest
from .. import procs
from . import build_choices

NOTES_FILE = "notes.md"
SCOPE = "model_3d"


@dataclass(frozen=True)
class GeometryReview:
    ctx: Any
    component_id: str
    sheet: dict
    previous_sha256: str | None = None
    previous_mesh_sha256: str | None = None
    choices: build_choices.Choices = field(default_factory=build_choices.Choices, init=False, repr=False, compare=False)

    def check_cancelled(self):
        procs.check_stop()
        self.ctx.check_cancelled()


def compare_build(store, info, asset_id):
    """Show the grey build against the approved drawings in its own current construction session."""
    from . import part_views, sheet_camera, view_contours

    owner = agent_files.tool_session(store, info, SCOPE)
    if owner is None:
        return None
    owner.check_cancelled()
    folder = agent_files.preview_folder(store)
    if folder is None:
        raise Problem(422, tr("工具无法将预览图交给当前工作目录"), code="PATH_OUTSIDE_JOB_DIR")
    model = {"glbPath": str(store.asset_path(asset_id)), "sha256": asset_id.removeprefix("glb-")}
    path = folder / f"geometry_{uuid.uuid4().hex}.png"
    measurements, contours = {}, {}
    part_views.compare(owner, owner.component_id, owner.sheet, model, path, measurements=measurements, clay=True,
                       contours=contours)
    comparison = {"file": path.name, "comparisonSha256": file_digest(path), "modelSha256": model["sha256"],
                  "sheetSha256": owner.sheet["sha256"], "extraSha256": part_views._extra_hashes(owner.sheet),
                  "componentId": owner.component_id, "measurements": measurements,
                  "rows": {key: sheet_camera.camera_description(key) for key in measurements}}
    comparison["contours"] = view_contours.save(owner, path, comparison, contours)
    owner.check_cancelled()
    if agent_files.tool_session(store, info, SCOPE) is not owner:
        raise Problem(422, tr("工具无法将预览图交给当前工作目录"), code="PATH_OUTSIDE_JOB_DIR")
    return comparison


def build(ctx: Any, instruction: str, folder: Path, *, title: str, files: Mapping[str, Path] = {}, earlier: Path | None = None,
          geometry_review: GeometryReview | None = None) -> dict[str, str]:
    """One session with the tools of the 3D workshop that must leave output.glb and build.py in `folder`.

    `files` are laid there first, and what is worth going on from of `earlier`, the folder of a session that broke off. `title` names the
    part to the person. An interrupted part session can deliver only the model and script it explicitly selected.
    """
    for name, source in files.items():
        target = folder / name
        if target.is_symlink() or not target.resolve().is_relative_to(folder.resolve()):
            raise Problem(409, "The build input leaves the session directory", code="INVALID_BUILD_RECEIPT")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    original = folder / "previous_build.py"
    revisions = []
    if geometry_review:
        if geometry_review.previous_mesh_sha256 is not None:
            prior = folder / "previous.glb"
            if not prior.is_file() or prior.is_symlink() or file_digest(prior) != geometry_review.previous_mesh_sha256:
                raise Problem(409, "Previous model checksum mismatch", code="INVALID_BUILD_RECEIPT")
        if geometry_review.previous_sha256 is not None:
            revisions.append(("Geometry source of previous.glb (previous_build.py)", original, geometry_review.previous_sha256))
        elif original.exists():
            raise Problem(409, "No registered source for previous_build.py", code="INVALID_BUILD_RECEIPT")
    if earlier is not None:
        source = earlier / "build.py"
        if not source.is_file() or source.is_symlink():
            raise Problem(409, "Missing interrupted build script", code="INVALID_BUILD_RECEIPT")
        expected = script_digest({"scriptPath": str(source)})
        instruction = f"{_handed_on(earlier, folder / 'previous')}\n\n{instruction}"
        revisions.append(("Interrupted work on this attempt (previous/build.py)", folder / "previous" / "build.py", expected))
    if not geometry_review:
        script = folder / "previous" / "build.py" if earlier is not None else original
        if script.is_file():
            instruction += "\nPrevious script (reference only):\n" + script.read_text(encoding="utf-8")
    if geometry_review:
        from . import part_views

        instruction += (
            "\nEach blender_build result includes geometryComparison.file in this folder. Read it before finishing. "
            "Columns: independent reference, the actual opaque grey mesh and depth edges, silhouette difference "
            "(red only in the reference, cyan only in the GLB). Each row has its own registered camera in rows. "
            "For coordinates, read the file for that view in geometryComparison.contours. It gives the reference "
            "and mesh boundaries, nested gaps and islands, and panel coordinates on the GLB camera centre plane. "
            "This projection cannot measure depth. "
            "Materials, cutouts and lighting are applied later. A geometric defect can be corrected in this session "
            "by another blender_build call before UV and material baking. "
            + part_views.MASK_FACTS
            + part_views.opposite_guidance({geometry_review.component_id: geometry_review.sheet}, explain_masks=False)
        )
    instruction += (
        "\n\nCall model_3d(action=\"blender_build\", params={\"script\": \"<inline Blender Python>\", "
        "\"preserve_parts\": true, \"render_4view\": false, \"bake_ao\": false, \"bake_pbr\": false}). "
        "The application saves build.py and output.glb together. Do not write or copy files, discover tools, "
        "load project context or start another workflow. "
        + ("The selection tool hands your chosen trial to the next step.\n" if geometry_review else "Return the successful asset ID.\n")
        + f"The current folder is {folder.resolve()}."
    )
    live = agent_files.bind_tool_session(ctx.store, folder, SCOPE, geometry_review) if geometry_review else nullcontext()
    try:
        with live as session:
            if session is not None:
                sources = session.sources("blender_build")
                pending = geometry_review.choices.start(ctx.store, geometry_review, sources)
                instruction += (
                    "\nEach trial returns data.buildChoice and data.scriptSource. To edit a registered original, replace "
                    "params.script with params.script_patch and keep the other build options. " + sources.instructions()
                    + pending
                    + '\nAfter reviewing the trials select exactly one, even for a single trial. Call '
                    'model_3d(action="blender_build", params={"select_build":"<data.buildChoice>"}) with no other '
                    'parameters. Only this selection saves the chosen build.py and output.glb and ends construction. '
                    'The asset ID or text in your answer cannot select a trial.'
                )
                for purpose, script, expected in revisions:
                    if not script.is_file() or script.is_symlink():
                        raise Problem(409, "Missing registered build script", code="INVALID_BUILD_RECEIPT")
                    try:
                        raw = script.read_bytes()
                        source_text = raw.decode("utf-8")
                    except (OSError, UnicodeError) as exc:
                        raise Problem(409, str(exc), code="INVALID_BUILD_RECEIPT") from exc
                    if hashlib.sha256(raw).hexdigest() != expected:
                        raise Problem(409, "Previous build script checksum mismatch", code="INVALID_BUILD_RECEIPT")
                    previous = sources.record(source_text)
                    instruction += f"\n{purpose}: " + json.dumps(previous)
            try:
                ai.run_session(ctx, "\n\n".join(filter(None, (ctx.guidance(), instruction))), folder, scope=SCOPE, documents=True,
                               models=ctx.models, patient=True)
            finally:
                if geometry_review:
                    geometry_review.choices.finish(folder)
    except Problem as exc:
        if exc.code != "AGENT_TIMEOUT" or not ((folder / "output.glb").is_file() and (folder / "build.py").is_file()):
            raise
        if geometry_review:
            interrupted(ctx, title, exc)
        else:
            ctx.log(tr("{name}：时间用完了，用已经建好的最后一版", name=title))
    result = last_build(ctx.store, folder, geometry_review)
    if not Path(result["glbPath"]).is_file():
        raise Problem(502, tr("{name}：AI 没有留下建好的模型文件", name=title), code="AGENT_NO_MODEL")
    if not Path(result["scriptPath"]).is_file():
        raise Problem(502, tr("{name}：AI 没有留下建模脚本", name=title), code="AGENT_NO_SCRIPT")
    return result


def interrupted(ctx, title, exc):
    ctx.log(tr("{name}：会话中断（{reason}），继续核对并使用已选稿件", name=title, reason=str(exc)))


def _chosen(choice: Path) -> str:
    chosen = json.loads(choice.read_text(encoding="utf-8"))
    if not isinstance(chosen, dict) or not chosen.get("assetId"):
        raise ValueError("output.json must contain a non-empty assetId")
    return str(chosen["assetId"])


def script_digest(part: dict, *, cid: str | None = None) -> str:
    """Carry the selected source across geometry, UV, finish and revisions. Older builds have file receipts."""
    try:
        script = Path(part["scriptPath"])
        if script.is_symlink():
            raise ValueError("A registered model source cannot be a symbolic link")
        actual = file_digest(script)
        if "selectedBuild" in part or build_choices.recorded(script.parent):
            chosen = build_choices.selected_source(script.parent, part.get("selectedBuild"), cid)
            if part.get("scriptSha256") != chosen:
                raise ValueError("The stored source checksum differs from the chosen build")
        if "scriptSha256" in part:
            expected = part["scriptSha256"]
        elif (script.parent / ".builds").is_dir():
            choice = script.parent / "output.json"
            receipt = agent_files.workflow_build_receipt(script.parent, _chosen(choice) if choice.is_file() else None)
            if receipt is None:
                raise ValueError("No matching workflow build receipt")
            expected = receipt[1]
        else:
            # A direct build or a legacy unversioned source. Bind these exact bytes from first registration onward.
            return actual
        if actual != expected:
            raise ValueError("Workflow script checksum mismatch")
        return actual
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise Problem(409, str(exc), code="INVALID_BUILD_RECEIPT") from exc


def last_build(store: Any, folder: Path, owner: GeometryReview | None = None) -> dict[str, str]:
    """Selected, verified build. Legacy tool sessions wrote a current receipt or named a revision in output.json."""
    if build_choices.recorded(folder):
        return build_choices.restore(store, owner, folder)
    glb = folder / "output.glb"
    versioned = (folder / ".builds" / "latest.json").is_file()
    choice = folder / "output.json"
    try:
        if versioned:
            agent_files.restore_workflow_build(store, folder)  # the agent may have edited build.py since
    except (OSError, KeyError, TypeError, ValueError, Problem) as exc:
        raise Problem(409, str(exc), code="INVALID_BUILD_RECEIPT") from exc
    if choice.is_file():
        try:
            selected = _chosen(choice)
            if versioned:
                if not agent_files.restore_workflow_build(store, folder, selected):
                    raise ValueError(f"{selected} is none of the models built here")
            else:
                shutil.copyfile(store.asset_path(selected), glb)
        except (OSError, KeyError, TypeError, ValueError, Problem) as exc:
            raise Problem(422, f"output.json in {folder.name} names no usable model: {exc}") from exc
    return {"dir": str(folder), "glbPath": str(glb), "scriptPath": str(folder / "build.py")}


def _handed_on(earlier: Path, previous: Path) -> str:
    """Lays what a session that broke off had made into `previous`, and says what is there."""
    previous.mkdir(exist_ok=True)
    said = ["An earlier attempt was interrupted. Continue from its work instead of starting over."]
    for path, text in ((earlier / "build.py", "Its last script is in previous/build.py ({size} bytes)."),
                       *((path, "Its last render is previous/{name}.") for path in sorted(earlier.glob("render*.png"))[-1:]),
                       (earlier / NOTES_FILE, "Its notes with the open items are in previous/notes.md.")):
        if path.is_file() and not path.is_symlink():
            shutil.copyfile(path, previous / path.name)
            said.append(text.format(name=path.name, size=path.stat().st_size))
    return " ".join(said)
