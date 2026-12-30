"""Independent, run-local surface assignments for the standard model graph."""
from __future__ import annotations

import shutil
from typing import TypedDict

from ... import material_center, material_nodes, material_tiles, solid_surfaces
from ...i18n import tr
from ...store import Problem
from .. import gates
from . import module_plan

class MaterialState(TypedDict, total=False):
    sources: dict[str, dict]
    palette: dict[str, list]
    versions: dict[str, dict]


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
    options = catalogue(ctx)
    files = {"concept.png": material_center.images_for(store, [concept])[concept]}
    existing = solid_surfaces.validate_palette(palette) if palette else {}
    if current is not None:
        files["current.png"] = material_center.images_for(store, [current])[current]
    question = """Design reusable tiling PBR material sources based on concept.png and the user's brief.
The reference includes illumination and shadows. The base colour field describes the surface before lighting.
Outputs are independent editable surface sources shown under two lighting environments, not placements or geometry.
The JSON response is {"palette":{"mark":["rrggbb",roughness,metallic,surface,emission,opacity,variation]},
"materialSources":{"mark":{"designation":{"substance":"...","finish":"...","tone":"..."}}}}.
The marks are only used to identify the selected surfaces during this study.
If existing marks are supplied, retain those exact keys. current.png, when supplied, is their current render.
""" + module_plan.PALETTE_GUIDE + instruction(options) + "\n" + material_nodes.canonical({
        "request": prompt, "existing": existing,
    })

    def check(raw):
        if not isinstance(raw, dict) or set(raw) - {"palette", "materialSources"} or "materialSources" not in raw:
            raise ValueError("Return palette and materialSources.")
        result = resolve(store, raw, options)
        colors = solid_surfaces.validate_palette(result["palette"])
        if existing and existing.keys() != colors.keys():
            raise ValueError("Supply the surfaces identified by " + str(list(existing)))
        return colors, result["materialSources"]

    colors, sources = ai.ask(ctx, question, check, files=files, agent=True).value
    versions = material_tiles.prepare(ctx, colors, sources, module_plan.MASTER_TILE_SIZE, module_plan.MASTER_DENSITY)
    checked(store, sources, colors, versions)
    return {"versions": versions, "items": [material_center.version(store, key)
                                            for key in dict.fromkeys(item["version"] for item in versions.values())]}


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
    ctx = gates.context()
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
