"""Independent, run-local surface assignments for the standard model graph."""
from __future__ import annotations

import io
import shutil
from pathlib import Path
from typing import TypedDict

from PIL import Image

from ... import material_center, material_nodes, material_tiles, solid_surfaces
from ...const import const
from ...i18n import tr
from ...store import Problem
from .. import gates, inputs
from ..types import Cancelled
from . import module_plan
from .state import CONCEPT_INPUTS

STUDY = "surfaces"  # the key of the one concept study in a run
THROUGH = """A sample that lets light through, by transmission, opacity or cutouts, has one more sphere after these two: the studio
light again, over a checkerboard in place of the dark background. Only this one shows what is seen through the surface."""


class MaterialState(TypedDict, total=False):
    sources: dict[str, dict]
    palette: dict[str, list]
    versions: dict[str, dict]


class StudyState(MaterialState, total=False):
    conceptPath: str
    conceptSource: dict
    pictures: list[dict]
    prompt: str
    assetType: str | None
    round: int
    revise: list[str]
    settled: dict  # palette, sources and versions of the last round that was looked at, while further ones are only for spare time
    over: bool  # the spare time has ended


class MatchState(TypedDict, total=False):
    conceptPath: str
    conceptSource: dict
    pictures: list[dict]
    prompt: str
    assetType: str | None
    surfaces: dict[str, dict]
    members: list[dict]
    request: str | None
    versions: dict[str, str]  # the sample of each mark of the study
    chosen: dict[str, str]
    own: dict[str, list]


def catalogue(ctx):
    if not (ctx.store.root / "materials").is_dir():
        return []
    options, skipped = material_tiles.available(ctx.store)
    if skipped:
        ctx.log(tr("跳过了 {n} 条损坏的材质记录", n=skipped))
    return options


def instruction(options):
    return """
Material sources for a modular inventory: a finish ID is only a temporary surface mark in this run.
Include materialSources with one entry per finish ID. Use {"designation":{"substance":"...","finish":"...","tone":"..."}}
for a new material. The three text fields name the material, its surface treatment and its colour in the user's language,
independently of the object using it. The library joins the three fields with ·. These fields do not determine the appearance.
Supply the complete palette values for each new source. For an accepted library source use {"version":"exact version ID"}
and omit its palette value. The program reads the version's exact parameters and maps. No matching by name.
Only eligible library versions are listed below; an empty list means there are none.
""" + material_nodes.canonical(options)


def study(store, concept, prompt, palette, current):
    """An independent concept study uses no mesh, run files, conversation history or geometry tools."""
    from ... import ai

    ctx = ai.here(store)
    files = {"concept.png": material_center.images_for(store, [concept])[concept]}
    existing = solid_surfaces.validate_palette(palette) if palette else {}
    if current is not None:
        files["current.png"] = material_center.images_for(store, [current])[current]
    colors, sources = _design(ctx, files, existing, material_nodes.canonical({"request": prompt, "existing": existing}))
    versions = material_tiles.prepare(ctx, colors, sources, module_plan.MASTER_TILE_SIZE, module_plan.MASTER_DENSITY)
    checked(store, sources, colors, versions)
    return {"versions": versions, "items": [material_center.version(store, key)
                                            for key in dict.fromkeys(item["version"] for item in versions.values())]}


def _design(ctx, files, existing, given):
    """Surfaces as reusable sources, from the pictures and the brief alone."""
    from ... import ai, designing

    store = ctx.store
    options = catalogue(ctx)
    shelf = ""
    if options:
        files["library.png"] = designing.numbered(
            [material_center.source_file(store, item["version"], "swatch") for item in options])
        shelf = ("\nlibrary.png shows the eligible library versions under the two lights, each under its number in the order "
                 "of the list above. " + THROUGH)
    question = """Design reusable tiling PBR material sources based on concept.png and the user's brief.
The reference includes illumination and shadows. The base colour field describes the surface before lighting.
Outputs are independent editable surface sources shown under two lighting environments, not placements or geometry.
The JSON response is {"palette":{"mark":["rrggbb",roughness,metallic,surface,emission,opacity,variation]},
"materialSources":{"mark":{"designation":{"substance":"...","finish":"...","tone":"..."}}}}.
The marks are only used to identify the selected surfaces during this study.
If existing marks are supplied, retain those exact keys. current.png, when supplied, is their current render.
""" + module_plan.PALETTE_GUIDE + instruction(options) + shelf + "\n" + given

    def check(raw):
        if not isinstance(raw, dict) or set(raw) - {"palette", "materialSources"} or "materialSources" not in raw:
            raise ValueError("Return palette and materialSources.")
        result = resolve(store, raw, options)
        colors = solid_surfaces.validate_palette(result["palette"])
        if existing and existing.keys() != colors.keys():
            raise ValueError("Supply the surfaces identified by " + str(list(existing)))
        return colors, result["materialSources"]

    return ai.ask(ctx, question, check, files=files, agent=True).value


def resolve(store, raw, options):
    """Expand exact library selections *before* the normal inventory, palette and dependency checks."""
    if "materialSources" not in raw:
        return raw
    sources = raw["materialSources"]
    if not isinstance(sources, dict) or not sources or not isinstance(raw.get("palette", {}), dict):
        raise ValueError("materialSources must map the surface marks of this inventory to their sources")
    allowed = {item["version"] for item in options}
    palette, result, ready = dict(raw.get("palette", {})), {}, {}
    for mark, spec in sources.items():
        if not isinstance(spec, dict):
            raise ValueError(f"{mark}: material source requires designation or version")
        if set(spec) == {"version"}:
            key = spec["version"]
            if not isinstance(key, str) or key not in allowed or mark in palette:
                raise ValueError(f"{mark}: name one offered library version, without a separate palette entry")
            row = material_tiles.accepted(store, key)
            if row["side"] != module_plan.MASTER_TILE_SIZE or row["tile"]["density"] != module_plan.MASTER_DENSITY:
                raise ValueError(f"{mark}: the stored source has a different UV scale or resolution")
            palette[mark] = row["tile"]["parameters"]
            result[mark] = spec
            ready[mark] = material_tiles.binding(row)
        elif set(spec) == {"designation"}:
            result[mark] = {"designation": material_tiles.designation(spec["designation"])}
        else:
            raise ValueError(f"{mark}: material source requires only designation or version")
    if set(palette) != set(result):
        raise ValueError("materialSources must describe exactly the palette marks; missing or extra: "
                         + str(sorted(palette.keys() ^ result.keys())))
    return {**raw, "palette": palette, "materialSources": result, "materialVersions": ready}


def children(state):
    """Batch surfaces with exactly the same consumers. Separate batches can finish in either order."""
    plan = state.get("modulePlan") or {}
    known = plan.get("materialVersions") or {}
    pending = (plan.get("materialSources") or {}).keys() - known.keys()
    if not pending:
        return {}
    consumers = {k: set() for k in pending}
    for cid, part in state["components"].items():
        for mark in pending.intersection(part["material"].split()):
            consumers[mark].add(cid)
    batches = {}
    for mark in sorted(pending):
        batches.setdefault(frozenset(consumers[mark]), {})[mark] = plan["materialSources"][mark]
    jobs = {}
    for batch, sources in enumerate(batches.values()):
        # Dots are outside the component id alphabet. A batch index is local to this one wait.
        key = f"materials.{batch}"
        jobs[key] = {"graph": "materials", "key": key, "title": tr("材质样片") + " · " + ", ".join(sources),
                     "required": True, "input": {"palette": {k: plan["palette"][k] for k in sources}, "sources": sources}}
    return jobs


def needs_samples(sample, components, assigned):
    """Only an explicit use of an unfinished surface holds up the corresponding worker."""
    pending = sample["input"]["sources"]
    return any(mark in pending for cid in assigned for mark in components[cid]["material"].split())


def sample_materials(state: MaterialState):
    return _samples(gates.context(), state)


def _samples(ctx, state):
    sources = state["sources"]
    palette = solid_surfaces.validate_palette(state["palette"])
    key = material_nodes.digest([sources, palette, module_plan.MASTER_TILE_SIZE, module_plan.MASTER_DENSITY])
    versions = ctx.kept("samples:" + key, lambda: material_tiles.prepare(
        ctx, palette, sources, module_plan.MASTER_TILE_SIZE, module_plan.MASTER_DENSITY))
    checked(ctx.store, sources, palette, versions)
    folder = ctx.new_dir()
    unique = {v["version"]: v for v in versions.values()}
    for index, item in enumerate(unique.values()):
        row = material_center.version(ctx.store, item["version"])
        # The full version stays in the binding. The nested run path can already be long on Windows.
        picture = folder / f"{index}.png"
        shutil.copyfile(material_center.source_file(ctx.store, row["id"], "swatch"), picture)
        ctx.log((tr("复用已验收材质") if item["accepted"] else tr("材质样片")) + " · " + row["name"],
                picture=picture)
    return {"versions": versions}


def output(state):
    return {"versions": state["versions"]}


def checked(store, sources, palette, versions):
    def invalid():
        raise Problem(422, tr("材质版本与本次表面参数不一致"), code="WORKFLOW_MATERIAL_SOURCE")
    if not isinstance(versions, dict) or versions.keys() != sources.keys():
        invalid()
    for mark, record in versions.items():
        source = sources[mark]
        if not isinstance(record, dict) or record.get("accepted") is not ("version" in source):
            invalid()
        if "version" in source:
            if record.get("version") != source["version"]:
                invalid()
        else:
            row = material_center.version(store, record.get("version"))
            if row.get("tile", {}).get("designation") != source["designation"]:
                invalid()
    maps = material_tiles.read_maps(store, versions, palette, module_plan.MASTER_TILE_SIZE, module_plan.MASTER_DENSITY)
    if maps.keys() != versions.keys():
        invalid()


def received(line, spec, result):
    versions = (result.get("output") or {}).get("versions")
    if result.get("key") != spec["key"] or result.get("status") != "completed":
        raise Problem(422, result.get("error") or tr("材质烘焙未完成"), code="WORKFLOW_MATERIAL_SOURCE")
    sources = spec["input"]["sources"]
    known = line.get("materialVersions") or {}
    if known.keys() & sources.keys() or any(line["materialSources"].get(k) != src for k, src in sources.items()):
        raise Problem(422, tr("材质版本与本次表面参数不一致"), code="WORKFLOW_MATERIAL_SOURCE")
    checked(gates.context().store, sources, line["palette"], versions)
    return {**line, "materialVersions": {**known, **versions}}


# ---------------------------------------------------------------- the branch that starts with the concept


def study_child(state):
    """The independent study of a new model made of modules, complete enough to start at any point of the run."""
    if (state.get("inputKind") not in CONCEPT_INPUTS or not state.get("conceptPath") or state.get("sheetPath")
            or state.get("context") or state.get("assetType") == "organic_character"):
        return None
    return {"graph": "study", "key": STUDY, "title": tr("材质制作"), "required": True,
            "input": {k: state[k] for k in ("conceptPath", "conceptSource", "pictures", "prompt", "assetType") if state.get(k)}}


def studying(state):
    """Whether the next plan only names its surfaces. A plan made after they were bound decides about them itself."""
    return study_child(state) is not None and not state.get("surfaceStudy") and "palette" not in (state.get("modulePlan") or {})


def _files(ctx, state):
    from .state import modelling_brief

    files = {"concept.png": Path(state["conceptPath"])}
    return files, modelling_brief(state) + inputs.add_to_question(ctx.store, state.get("pictures"), files)


def _shown():
    """How the samples of a study are drawn, for the one that designs them and the one that looks at them."""
    metres = module_plan.MASTER_TILE_SIZE / module_plan.MASTER_DENSITY
    return f"""Each sample is shown as spheres. The first and second have one tile of the material ({metres:g} m) from pole to pole,
under studio light and under soft light. {THROUGH}
The last sphere, under studio light, has {material_tiles.REPEATS} tiles ({metres * material_tiles.REPEATS:g} m), which is how a larger face of the model shows it: whatever
stands out within one tile is seen there {material_tiles.REPEATS} times in a row as a regular pattern. The renderer ends with ACES filmic tone mapping: the
brighter the light from a surface is beyond 1, the closer its colour comes to white."""


def study_surfaces(state: StudyState):
    ctx = gates.context()
    files, given = _files(ctx, state)
    given += ("\nA session that did not design the samples compares their pictures with concept.png and accepts them or sends them back. "
              + _shown())
    if state.get("assetType") == "cutout_foliage":
        given += ("\nOpen surfaces are accepted in this model. A finish is cut out by alphaMode='MASK' with alphaCutoff, and is "
                  "seen from behind with doubleSided=true.")
    palette, sources = _design(ctx, files, {}, given)
    return {"palette": palette, "sources": sources, "round": 0, "revise": []}


def study_samples(state: StudyState):
    return _in_time(state, lambda ctx: _samples(ctx, state))


def _in_time(state, work):
    """Rounds beyond the allowed rework end as soon as the run above waits for the study, which then hands over what was looked at last."""
    ctx = gates.context()
    if not state.get("settled"):
        return work(ctx)
    try:
        return work(gates.until(ctx, gates.awaited))
    except Cancelled:
        if ctx.cancel.is_set():
            raise
        ctx.log(tr("后面的步骤已经在等材质，停止继续修改，使用上一次验收过的样片"), level="notice")
        return {**state["settled"], "settled": {}, "over": True, "revise": []}


def _sheet(ctx, versions, palette=None):
    """The pictures of every sample (`_swatch`) and, with `palette`, the same as a face much larger than the tile."""
    from ... import designing

    pictures = []
    for mark, item in versions.items():
        path = material_center.source_file(ctx.store, item["version"], "swatch")
        if palette is None:
            pictures.append(designing.Picture(mark, path.read_bytes()))
            continue
        with Image.open(path) as near:
            near = near.convert("RGB")
        far = material_tiles.from_afar(ctx, palette[mark], module_plan.MASTER_TILE_SIZE, module_plan.MASTER_DENSITY)
        row = Image.new("RGB", (near.width + near.height, near.height))
        row.paste(near, (0, 0))
        row.paste(far.convert("RGB").resize((near.height, near.height)), (near.width, 0))
        data = io.BytesIO()
        row.save(data, "PNG")
        pictures.append(designing.Picture(mark, data.getvalue()))
    return designing.sheet(pictures)


def study_review(state: StudyState):
    """Somebody who did not design them compares the rendered samples with the concept. Only what passes enters the library."""
    if state.get("over"):
        return {"revise": []}
    return _in_time(state, lambda ctx: _reviewed(ctx, state))


def _reviewed(ctx, state):
    from ... import ai

    sources, palette, versions = dict(state["sources"]), dict(state["palette"]), dict(state["versions"])
    open_marks = {mark: item for mark, item in versions.items() if not item["accepted"]}
    if not open_marks:
        return {"revise": []}
    files, given = _files(ctx, state)
    files["samples.png"] = _sheet(ctx, open_marks, palette)
    question = "samples.png shows PBR material samples, each under its mark. " + _shown() + """
They were designed from concept.png and the brief, to be put on the surfaces of a model of it.
Lights, shadows and the shape of the sphere are not part of a material. Judge each sample on its own: whether colour, gloss,
metalness, pattern, transparency and emission are those of the surface it is named for.
Return {"surfaces":{"mark":{"decision":"accept or revise","observation":"what is visible in the pictures"}}} with every mark.
The object also has "palettePatch" with exactly the marks to revise. """ + solid_surfaces.patch_format() + "\n" + material_nodes.canonical({
        mark: {"designation": sources[mark]["designation"], "parameters": palette[mark]} for mark in open_marks}) + given

    def check(raw):
        rows = raw.get("surfaces") if isinstance(raw, dict) else None
        if not isinstance(rows, dict) or rows.keys() != open_marks.keys():
            raise ValueError("surfaces needs exactly the marks " + str(list(open_marks)))
        patch = raw.get("palettePatch", {})
        for mark, row in rows.items():
            if (not isinstance(row, dict) or row.get("decision") not in ("accept", "revise")
                    or not isinstance(row.get("observation"), str) or not row["observation"].strip()):
                raise ValueError(f"{mark}: give decision (accept or revise) and observation")
        revised = {mark for mark, row in rows.items() if row["decision"] == "revise"}
        if not isinstance(patch, dict) or patch.keys() != revised:
            raise ValueError(f"palettePatch needs exactly the marks to revise: {sorted(revised)}")
        changed = solid_surfaces.apply_palette_patch({k: palette[k] for k in open_marks}, patch)[0] if patch else {}
        if same := [mark for mark in patch if changed[mark] == solid_surfaces.validate_palette({mark: palette[mark]})[mark]]:
            raise ValueError(f"palettePatch changes nothing for {same}")
        return rows, {mark: changed[mark] for mark in patch}

    rows, changed = ai.ask(ctx, question, check, files=files, review=True).value
    for mark, row in rows.items():
        name = " · ".join(sources[mark]["designation"].values())
        if row["decision"] == "accept":
            versions[mark] = material_tiles.binding(material_center.accept(ctx.store, versions[mark]["version"]))
            sources[mark] = {"version": versions[mark]["version"]}
            ctx.log(tr("材质通过验收，已入库：{name}", name=name))
        else:
            ctx.log(tr("材质需要修改：{name}（{why}）", name=name, why=row["observation"]))
    allowed = int(ctx.policy()["maxRework"])
    spare = bool(changed and 0 < allowed <= state["round"] < const("model3d.study_rounds")) and not gates.awaited()
    again = bool(changed) and state["round"] < allowed or spare
    settled = {"palette": dict(palette), "sources": dict(sources), "versions": dict(versions)} if spare else {}
    if again:
        for mark, entry in changed.items():
            palette[mark] = entry
            sources[mark] = {**sources[mark], "parent": versions[mark]["version"]}
    elif changed:
        ctx.log(tr("这些材质没有通过验收，不入库，仍用于本次模型，由部件复核继续检查：{names}", names=", ".join(changed)), level="notice")
    return {"sources": sources, "palette": palette, "versions": versions, "round": state["round"] + 1,
            "revise": sorted(changed) if again else [], "settled": settled}


def route_study_review(state: StudyState):
    return "study_samples" if state.get("revise") else None


def study_output(state):
    return {k: state[k] for k in ("palette", "sources", "versions")}


def _unbound(state):
    return "surfaces" in (state.get("modulePlan") or {})


def _match_child(state, versions):
    """The independent question which sample each surface of the plan gets. Its key follows from what it is about, so that an answer
    for other surfaces or members is never taken for this one."""
    design = state["modulePlan"]
    about = {"surfaces": design["surfaces"], "request": design.get("surfaceRequest"),
             "members": [{"label": part["label"], "form": part["description"], "surfaces": part["material"].split()}
                         for part in (state["components"][cid] for cid in state["order"])]}
    return {"graph": "match", "key": "match." + material_nodes.digest(about)[:8], "title": tr("核对样片与表面"), "required": True,
            "input": {**study_child(state)["input"], **about, "versions": versions}}


def _sampled(versions):
    return {mark: item["version"] for mark, item in versions.items()}


def match_ahead(state):
    """Assign the samples while only the placements of a plan are corrected. The marks of a study stay the same in all its rounds, so
    the samples it has by now are enough."""
    if not _unbound(state) or state.get("surfaceStudy"):
        return {}
    versions = gates.peek_started("study", STUDY).get("versions")
    if not versions:
        return {}
    versions = _sampled(versions)
    child = _match_child(state, versions)
    gates.start_children([child])
    return {"surfaceMatching": {"key": child["key"], "versions": versions}}


def wait_materials(state):
    if not _unbound(state):
        if not state.get("surfaceStudy"):
            gates.stop_started("study", STUDY)  # the plan turned out to have no use for it
        return {}
    if state.get("surfaceStudy"):
        return {}
    done = {}
    key, begun = _match_child(state, {})["key"], state.get("surfaceMatching") or {}
    ready = begun.get("key") == key

    def make(name):
        return study_child(state) if name == STUDY else _match_child(
            state, begun["versions"] if ready else _sampled(done[STUDY]["versions"]))

    def receive(result):
        found = result["output"]
        if result["key"] == STUDY:
            checked(gates.context().store, found["sources"], found["palette"], found["versions"])
        done[result["key"]] = found
        return True

    gates.wait_plan({STUDY: [], key: [] if ready else [STUDY]}, done, make, receive, whole=True)
    return {"surfaceStudy": done[STUDY], "surfaceMatches": done[key]}


def match_surfaces(state: MatchState):
    """Put the samples on the surfaces of the plan. Both sides made their marks without knowing each other, so the pictures and
    the members that carry a surface decide, never its name."""
    from ... import ai

    ctx = gates.context()
    surfaces = state["surfaces"]
    files, given = _files(ctx, state)
    files["samples.png"] = _sheet(ctx, {mark: {"version": version} for mark, version in state["versions"].items()})
    if state.get("request"):
        given += "\nThe person said about the plan, after the samples were begun: " + material_nodes.canonical(state["request"])
    rows = {mark: material_center.version(ctx.store, version) for mark, version in state["versions"].items()}
    question = """The plan of a model of concept.png names its surfaces. samples.png shows PBR material samples made independently from
the same concept, each under its mark: on the left in studio light, then in soft light. """ + THROUGH + """
Say for every surface which sample it gets: {"surfaces":{"surface_id":{"sample":"mark"}}}. One sample can serve several surfaces.
A surface that none of the samples shows gets values of its own instead: {"surface_id":{"palette":[...]}}. It is then made as a
new sample, and the members that carry it wait for that.
""" + module_plan.PALETTE_GUIDE + "\n" + material_nodes.canonical({
        "samples": {mark: {"name": row["name"], "parameters": row["tile"]["parameters"]} for mark, row in rows.items()},
        "surfaces": surfaces, "members": state["members"]}) + given

    def check(raw):
        rows = raw.get("surfaces") if isinstance(raw, dict) else None
        if not isinstance(rows, dict) or rows.keys() != surfaces.keys():
            raise ValueError("surfaces needs exactly the IDs " + str(list(surfaces)))
        for key, row in rows.items():
            if not isinstance(row, dict) or set(row) not in ({"sample"}, {"palette"}):
                raise ValueError(f"{key}: give either sample or palette")
            if "sample" in row and (not isinstance(row["sample"], str) or row["sample"] not in state["versions"]):
                raise ValueError(f"{key}: sample is one of {list(state['versions'])}")
        own = {key: row["palette"] for key, row in rows.items() if "palette" in row}
        return {key: row["sample"] for key, row in rows.items() if "sample" in row}, solid_surfaces.validate_palette(own) if own else {}

    chosen, own = ai.ask(ctx, question, check, files=files).value
    for key, mark in chosen.items():
        ctx.log(tr("表面 {surface} 使用材质 {name}", surface=" · ".join(surfaces[key].values()), name=rows[mark]["name"]))
    return {"chosen": chosen, "own": own}


def match_output(state):
    return {k: state[k] for k in ("chosen", "own")}


def bind_materials(state):
    """The plan takes the values and versions of the samples its surfaces were given."""
    if not _unbound(state):
        return {}
    from ... import finish_layers

    design, studied = state["modulePlan"], state["surfaceStudy"]
    chosen, own, surfaces = state["surfaceMatches"]["chosen"], state["surfaceMatches"]["own"], design["surfaces"]
    bound = {**{k: v for k, v in design.items() if k not in ("surfaces", "surfaceRequest")},
             "palette": {key: studied["palette"][chosen[key]] if key in chosen else own[key] for key in surfaces},
             "materialSources": {key: studied["sources"][chosen[key]] if key in chosen else {"designation": surfaces[key]}
                                 for key in surfaces},
             "materialVersions": {key: studied["versions"][mark] for key, mark in chosen.items()}}
    return {"modulePlan": finish_layers.prepare(bound)}
