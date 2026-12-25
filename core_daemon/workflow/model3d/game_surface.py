"""Low-poly secondary UVs, true geometry baking, and PBR composition."""

from __future__ import annotations

import json
import os
import shutil
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import copy_context
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from ... import component_assembly, solid_bake, texture_plan
from ...solid_surfaces import export_glb
from ...store import file_digest
from .. import gates
from . import assemble, derivation_cache as cache
from . import game_mesh, master_source, module_lods


def link_or_copy(src: Path, dst: Path) -> str:
    """Hardlink an immutable file on the same volume, falling back to shutil.copy2."""
    src_p, dst_p = Path(src), Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if dst_p.exists():
        if src_p.resolve() == dst_p.resolve():
            return "same"
        dst_p.unlink()
    try:
        os.link(src_p, dst_p)
        return "hardlink"
    except OSError:
        shutil.copy2(src_p, dst_p)
        return "copy"


def prune_superseded_intermediates(
    paths: Iterable[str | Path],
    *,
    keep: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Safely remove superseded .npy/.glb intermediate files while protecting active/master artifacts."""
    protected: set[Path] = set()
    for p in keep:
        if p:
            try:
                protected.add(Path(p).resolve())
            except OSError:
                pass
    removed: list[str] = []
    skipped: list[str] = []
    freed = 0
    seen: set[Path] = set()
    for raw in paths:
        if not raw:
            continue
        p = Path(raw)
        try:
            resolved = p.resolve()
        except OSError:
            continue
        if resolved in seen or resolved in protected:
            skipped.append(str(p))
            continue
        seen.add(resolved)
        if p.suffix.lower() not in {".npy", ".glb"} or not p.is_file() or p.is_symlink():
            skipped.append(str(p))
            continue
        try:
            size = p.stat().st_size
            p.unlink()
            removed.append(str(p))
            freed += size
        except OSError:
            skipped.append(str(p))
    return {"removed": removed, "bytesFreed": freed, "skipped": skipped}


def _palette_digest(palette: dict[str, Any]) -> str:
    raw = json.dumps(palette, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(raw).hexdigest()


def _export_selective_parts(
    bundle: dict[str, Any],
    meshes: dict[str, Any],
    out: Path,
    destination: Path,
    check,
    *,
    phase: str = "shape",
    extras=None,
    reused_glbs: dict[str, Path] | None = None,
    volume_pages=None,
) -> dict[str, dict[str, str]]:
    """Export only changed prototypes and splice unchanged prototype GLBs directly into the assembly."""
    out.mkdir(parents=True, exist_ok=True)
    reused = reused_glbs or {}
    built: dict[str, dict[str, str]] = {}
    for i, cid in enumerate(bundle["order"]):
        check()
        if cid in reused:
            src = Path(reused[cid])
            built[cid] = {"glbPath": str(src), "sha256": file_digest(src)}
            continue
        recipe = bundle["recipes"][cid]
        path = out / f"prototype_{i}.glb"
        ext = extras(cid, meshes[cid]) if extras else {}
        data = export_glb(
            meshes[cid],
            recipe["palette"],
            stage=phase,
            texels_per_metre=recipe["density"],
            tile_size=recipe.get("tileSize", 256),
            **ext,
        )
        path.write_bytes(data)
        built[cid] = {"glbPath": str(path), "sha256": sha256(data).hexdigest()}
    items, owners, missing = assemble.assembly_items({**bundle, "built": built})
    if missing:
        raise ValueError("missing prototypes: " + str(missing))
    if all(r.get("constructionVersion", 1) >= 2 for r in bundle["recipes"].values()):
        module_lods.retain_frame(items, owners, bundle["recipes"], meshes)
    component_assembly.assemble_components(
        items, destination, joint_specs=bundle.get("joints"), authoring=phase == "maps"
    )
    if phase == "maps" and bundle.get("surfaceProfile"):
        from ... import finish_layers

        if bundle["surfaceProfile"] not in finish_layers.SUPPORTED:
            raise ValueError("unknown surface layer version")
        finish_layers.write(
            destination,
            destination,
            check,
            joints=bundle.get("joints"),
            authoring=True,
            profile=bundle["surfaceProfile"],
            volume_pages=volume_pages,
        )
    return built


def _atlas(ctx, shells, recipe, size, cap):
    from hashlib import sha256

    import xatlas

    # xatlas uses positions, corner shading and triangle order. Material values, world pose,
    # view and the number of copies cannot affect these UV coordinates.
    raw = sha256()
    for s in shells:
        raw.update(np.asarray((len(s.points), len(s.faces), s.smooth), dtype="<i4").tobytes())
        raw.update(np.ascontiguousarray(s.points, dtype="<f4"))
        raw.update(np.ascontiguousarray(s.faces, dtype="<i4"))
    key = cache.key("uv4", [raw.hexdigest(), size, cap, getattr(xatlas, "__version__", None)])
    entry = cache.read(ctx, key, ["atlas"])
    count = sum(2 * len(s.faces) for s in shells)
    if entry:
        result, data = entry
        if (
            result.get("triangles") == count
            and result.get("side") in (size, 512, 1024, 2048, 4096)
            and size <= result["side"] <= cap
            and len(data["atlas"]) == count * 6 * 4
        ):
            uv = np.frombuffer(data["atlas"], dtype="<f4").reshape(-1, 3, 2)
            if (
                np.isfinite(uv).all()
                and uv.min() >= 0
                and uv.max() <= 1
                and np.all(abs(solid_bake._det(uv)) > 1.0e-14)
            ):
                return uv, {**result, "cached": True}
    uv, report = solid_bake.unwrap(shells, recipe["palette"], size)
    for candidate in (512, 1024, 2048, 4096):
        if report["coverage"] >= 0.418 or candidate > cap:
            break
        if candidate > size:
            ctx.check_cancelled()
            alt, metrics = solid_bake.unwrap(shells, recipe["palette"], candidate)
            if metrics["coverage"] > report["coverage"]:
                uv, report = alt, metrics
    cache.put(ctx, key, report, {"atlas": uv.astype("<f4", copy=False).tobytes()})
    return uv, {**report, "cached": False}


def _projection(ctx, source, target, rec, row, folder, base):
    from ... import bake_backend
    from . import geometry_cache

    atlas = _chart(row)  # Validate the input again, including on a cache hit.
    size = row["side"]
    metres = rec.get("tileSize", 256) / rec["density"]
    omit = rec.get("bakeOnly") or ()
    names = sorted(rec["palette"])
    samples = 12
    texture = cache.key("albedo1", [rec["palette"], rec.get("texturePages"), row.get("plan"), row["coverage"]])
    inputs_key = [
        geometry_cache.mesh_digest(source),
        geometry_cache.mesh_digest(target),
        row["sha256"],
        size,
        samples,
        metres,
        omit,
        names,
        bool(base),
    ]
    key = cache.key("cuda2" if bake_backend.requested(size) == "cuda" else "embree4", inputs_key)
    fields = [*solid_bake.CHANNELS, *(("coords", "uv", "albedo") if base else ())]
    entry = cache.read(ctx, key, fields)
    if entry:
        result, blobs = entry
        if result.get("resolution") == size and result.get("finishes") == names:
            folder.mkdir(exist_ok=True, parents=True)
            maps = {}
            for channel in solid_bake.CHANNELS:
                p = folder / f"{channel}.png"
                p.write_bytes(blobs[channel])
                maps[channel] = str(p)
            if base:
                if result.get("albedoKey") == texture:
                    p = folder / "albedo.png"
                    p.write_bytes(blobs["albedo"])
                    maps["albedo"] = str(p)
                else:
                    # The hit coordinates and source IDs are independent of colour.
                    ctx.check_cancelled()
                    coords = np.frombuffer(blobs["coords"], "<u4")
                    lookup = np.frombuffer(blobs["uv"], "<f4").reshape(-1, 2)
                    with Image.open(maps["material_id"]) as image:
                        ids = np.asarray(image)
                    maps["albedo"] = solid_bake.albedo(coords, lookup, ids, base, folder)
            return {
                **result,
                "maps": maps,
                "cached": True,
                "albedoKey": texture,
                "recolored": bool(base and result.get("albedoKey") != texture),
            }
    inputs = {}

    def capture(coords, uv):
        if len(coords) * 12 < cache.MAX_PAYLOAD:
            inputs["coords"] = coords.astype("<u4", copy=False).tobytes()
            inputs["uv"] = uv.astype("<f4", copy=False).tobytes()

    data = solid_bake.maps(
        source,
        target,
        rec["palette"],
        atlas,
        size,
        folder,
        samples=samples,
        check=ctx.check_cancelled,
        bake_only=omit,
        base=base,
        metres=metres,
        on_projection=capture,
    )
    data["albedoKey"] = texture
    ctx.check_cancelled()
    if not base or inputs:
        header = {k: v for k, v in data.items() if k != "maps"}
        inputs.update({k: Path(p).read_bytes() for k, p in data["maps"].items()})
        actual = "cuda2" if data["bakeQuality"].get("backend") == "cuda" else "embree4"
        cache.put(ctx, cache.key(actual, inputs_key), header, inputs)
    return {**data, "cached": False, "recolored": False}


def _assert_file(path, digest):
    p = Path(path)
    if not p.is_file() or file_digest(p) != digest:
        raise master_source._failure()
    return p


def _chart(row):
    return np.load(_assert_file(row["path"], row["sha256"]), allow_pickle=False)


def _prototype_meshes(game):
    return {cid: module_lods.detail_shells(game["recipes"][cid]) for cid in game["order"]}


def _effective_changed_set(state: dict[str, Any], changed_prototypes: set[str] | None, prev_block: dict[str, Any]) -> set[str] | None:
    if changed_prototypes is not None:
        return set(changed_prototypes)
    low_changed = (state.get("low") or {}).get("changedPrototypes")
    if isinstance(low_changed, list) and low_changed and prev_block:
        return {str(c) for c in low_changed}
    return None


@master_source.preserved
def low_uv(state):
    from .deliver_steps import _effective_budget, _mesh_pivots, _verify_mesh_pair

    ctx = gates.context()
    game = game_mesh.load_game(state)
    if not game:
        # The general Blender path packs UVs as part of quad retopology.
        return {"lowUV": {"source": "mesh", "path": (state.get("low") or {}).get("path")}}
    limit = _effective_budget(state)
    folder = ctx.new_dir()
    meshes = _prototype_meshes(game)
    prev = state.get("lowUV") or {}
    prev_protos = prev.get("prototypes") or {}
    changed_set = _effective_changed_set(state, None, prev_protos)

    rows: dict[str, dict[str, Any]] = {}
    reused_glbs: dict[str, Path] = {}
    reused_ids: list[str] = []
    recomputed_ids: list[str] = []
    superseded: list[str] = []

    if changed_set is not None:
        for cid in game["order"]:
            if cid in changed_set:
                old_row = prev_protos.get(cid) or {}
                for k in ("path", "prototypeGlbPath"):
                    if old_row.get(k):
                        superseded.append(old_row[k])
                continue
            old_row = prev_protos.get(cid)
            if not isinstance(old_row, dict):
                continue
            atlas_p = Path(old_row.get("path") or "")
            proto_p = Path(old_row.get("prototypeGlbPath") or "")
            if (
                atlas_p.is_file()
                and old_row.get("sha256")
                and file_digest(atlas_p) == old_row["sha256"]
                and proto_p.is_file()
                and old_row.get("prototypeGlbSha256")
                and file_digest(proto_p) == old_row["prototypeGlbSha256"]
            ):
                rows[cid] = dict(old_row)
                reused_glbs[cid] = proto_p
                reused_ids.append(cid)

    def unwrap(cid, shells):
        r = game["recipes"][cid]
        plan = r.get("texturePlan") or texture_plan.assess(shells, game["components"][cid])
        cap = min(int(limit["texMax"]), plan["sourcePx"], 4096)
        size = texture_plan.for_platform(plan, cap, int(limit["texelDensity"]))
        uv, report = _atlas(ctx, shells, r, size, cap)
        path = folder / f"atlas_{len(rows)}.npy"
        np.save(path, uv, allow_pickle=False)
        rows[cid] = {**report, "plan": plan, "path": str(path), "sha256": file_digest(path)}
        recomputed_ids.append(cid)
        return {"bake_uv": uv}

    dst = folder / "low_uv.glb"
    built_protos = _export_selective_parts(
        game,
        meshes,
        folder / "prototypes",
        dst,
        ctx.check_cancelled,
        phase="uv",
        extras=unwrap,
        reused_glbs=reused_glbs,
    )
    for cid in game["order"]:
        rows[cid]["prototypeGlbPath"] = built_protos[cid]["glbPath"]
        rows[cid]["prototypeGlbSha256"] = built_protos[cid]["sha256"]

    _verify_mesh_pair(_mesh_pivots(Path(state["low"]["path"])), dst)
    if superseded:
        keep_paths = [
            dst,
            state["low"]["path"],
            (state.get("master") or {}).get("path"),
            *[r.get("path") for r in rows.values()],
            *[r.get("prototypeGlbPath") for r in rows.values()],
        ]
        prune_superseded_intermediates(superseded, keep=keep_paths)

    return {
        "lowUV": {
            "source": "analytic",
            "path": str(dst),
            "sha256": file_digest(dst),
            "geometrySha256": state["low"]["sha256"],
            "prototypes": rows,
            "reusedPrototypes": reused_ids,
            "recomputedPrototypes": recomputed_ids,
        },
        "history": [{"node": "low_uv", "prototypes": len(rows), "reused": len(reused_ids)}],
    }


def _run_projections(entries, prototypes, project, check):
    """Longest jobs first, using spare memory on small charts alongside large ones."""
    from ..runtime import available_memory_gb

    cores = getattr(os, "process_cpu_count", os.cpu_count)() or 2
    workers = min(len(entries), max(1, min(8, cores // 2)))

    def estimate(item):
        row = prototypes[item[1]]
        # UV raster, active samples and Embree, plus fixed work and per-face storage.
        return (row["side"] ** 2 * 116 + row["triangles"] * 640) / (1024**3) + 0.1

    queue = sorted(entries, key=estimate, reverse=True)
    active = {}
    results = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="asset-bake") as executor:
        try:
            while queue or active:
                check()
                free = available_memory_gb()
                headroom = 2.0 if free is None else max(0.0, free * 0.7)
                for job in list(queue):
                    if len(active) >= workers:
                        break
                    size = estimate(job)
                    if active and sum(active.values()) + size > headroom:
                        continue
                    queue.remove(job)
                    active[executor.submit(copy_context().run, project, job)] = size
                done, _ = wait(active, return_when=FIRST_COMPLETED, timeout=1)
                for future in done:
                    active.pop(future)
                    cid, record = future.result()
                    results[cid] = record
        except BaseException:
            for future in active:
                future.cancel()
            raise
    return {cid: results[cid] for _, cid in entries}


def _mips(levels, recipe, row, reduced=None):
    """Select the source mip appropriate to the atlas texel footprint."""
    from ...surface_detail import reduce_base
    from .material_source import material_key

    if not levels:
        return None
    plan = row["plan"]
    scale = recipe.get("tileSize", 256) / recipe["density"]
    local_area = plan.get("localAreaM2", plan["areaM2"])
    wanted = scale * row["side"] * (row["coverage"] / max(1.0e-8, local_area)) ** 0.5
    images = []
    for name, params in sorted(recipe["palette"].items()):
        key = material_key(params)
        if key not in levels or key not in recipe.get("texturePages", levels):
            images.append(None)  # a palette slot not used by this prototype
            continue
        with Image.open(BytesIO(levels[key])) as image:
            side = texture_plan._side(wanted, 16, image.width)
            slot = (key, side)
            if reduced is not None:
                if slot not in reduced:
                    reduced.setdefault(slot, reduce_base(np.asarray(image), side))
                images.append(reduced[slot])
            else:
                images.append(reduce_base(np.asarray(image), side))
    return images


def _reusable_bake_record(record: dict[str, Any] | None, atlas_row: dict[str, Any]) -> bool:
    if not isinstance(record, dict):
        return False
    if record.get("atlasSha256") and record["atlasSha256"] != atlas_row.get("sha256"):
        return False
    maps = record.get("maps")
    hashes = record.get("hashes")
    if not isinstance(maps, dict) or not isinstance(hashes, dict):
        return False
    for key in solid_bake.CHANNELS:
        p = Path(maps.get(key) or "")
        if not p.is_file() or not hashes.get(key) or file_digest(p) != hashes[key]:
            return False
    if "albedo" in maps:
        p = Path(maps["albedo"] or "")
        if not p.is_file() or not hashes.get("albedo") or file_digest(p) != hashes["albedo"]:
            return False
    return True


def project(
    state,
    ctx,
    high_path,
    *,
    changed_prototypes: set[str] | None = None,
):
    game = game_mesh.load_game(state)
    master = master_source.load_recipe(state["master"], high_path)
    atlas = state.get("lowUV") or {}
    if not game or not master or atlas.get("geometrySha256") != state["low"]["sha256"]:
        raise master_source._failure()
    _assert_file(atlas["path"], atlas["sha256"])
    out = ctx.new_dir()
    from . import material_source

    levels = material_source.base_levels(state["master"], game, ctx.check_cancelled, ctx=ctx)
    reduced = {}

    prev = state.get("baked") or {}
    prev_protos = prev.get("prototypes") or {}
    changed_set = _effective_changed_set(state, changed_prototypes, prev_protos)

    reused: dict[str, dict[str, Any]] = {}
    pending_entries: list[tuple[int, str]] = []
    for i, cid in enumerate(game["order"]):
        row = atlas["prototypes"][cid]
        if changed_set is not None and cid not in changed_set and _reusable_bake_record(prev_protos.get(cid), row):
            reused[cid] = dict(prev_protos[cid])
        else:
            pending_entries.append((i, cid))

    def one(entry):
        i, cid = entry
        ctx.check_cancelled()
        row = atlas["prototypes"][cid]
        rec = game["recipes"][cid]

        def bake():
            source = module_lods.detail_shells(master["recipes"][cid])
            target = module_lods.detail_shells(rec)
            data = _projection(ctx, source, target, rec, row, out / f"part_{i}", _mips(levels, rec, row, reduced))
            data["hashes"] = {k: file_digest(Path(v)) for k, v in data["maps"].items()}
            data["texturePlan"] = row.get("plan")
            data["atlasSha256"] = row["sha256"]
            return data

        # A try that fails or is stopped at a later part does not bake this one again.
        done = "bake:" + cache.key("part", [cid, master["recipes"][cid], rec, *(row.get(k) for k in ("sha256", "side", "plan", "coverage"))])
        data = ctx.kept(done, bake)
        if not _reusable_bake_record(data, row):  # a rework has removed its files since
            data = bake()
            ctx.records.once_done(ctx.run_id, done, data)
        return cid, data

    computed = _run_projections(pending_entries, atlas["prototypes"], one, ctx.check_cancelled) if pending_entries else {}
    baked = {cid: reused[cid] if cid in reused else computed[cid] for cid in game["order"]}
    parts = [
        {
            "name": p["id"],
            "prototype": cid,
            "resolution": report["resolution"],
            "channels": list(report["maps"]),
            "bakeQuality": report["bakeQuality"],
        }
        for cid, report in baked.items()
        for p in game["components"][cid]["placements"]
    ]
    return {
        "baked": {
            "path": atlas["path"],
            "highPath": str(high_path),
            "lowPath": state["low"]["path"],
            "baked": True,
            "skipped": False,
            "prototypes": baked,
            "parts": parts,
            "resolution": max(b["resolution"] for b in baked.values()),
            "atlasSha256": atlas["sha256"],
            "pendingPaint": True,
            "reusedPrototypes": sorted(reused),
            "recomputedPrototypes": sorted(computed),
            **({"paintedPrototypes": prev["paintedPrototypes"]} if isinstance(prev.get("paintedPrototypes"), dict) else {}),
        },
        "history": [
            {
                "node": "bake",
                "baked": True,
                "prototypes": len(baked),
                "reused": len(reused),
                "instances": len(parts),
            }
        ],
    }


@master_source.preserved
def paint(state):
    from .deliver_steps import _mesh_pivots, _verify_mesh_pair

    ctx = gates.context()
    baked = state.get("baked") or {}
    if not baked.get("prototypes"):
        return {"history": [{"node": "paint", "source": "mesh"}]}
    game = game_mesh.load_game(state)
    atlas = state["lowUV"]
    if not game or baked["atlasSha256"] != atlas["sha256"]:
        raise master_source._failure()
    _assert_file(atlas["path"], atlas["sha256"])
    out = ctx.new_dir()
    from . import material_source

    levels = material_source.base_levels(state["master"], game, ctx.check_cancelled, ctx=ctx)
    meshes = _prototype_meshes(game)
    bindings: dict[str, int] = {}
    pages: dict[str, Any] = {}

    prev_painted = baked.get("paintedPrototypes") or {}
    changed_set = _effective_changed_set(state, None, prev_painted)

    reused_glbs: dict[str, Path] = {}
    reused_ids: list[str] = []
    recomputed_ids: list[str] = []
    superseded: list[str] = []
    palette_digests = {cid: _palette_digest(game["recipes"][cid]["palette"]) for cid in game["order"]}

    for cid in game["order"]:
        data = baked["prototypes"][cid]
        for key in solid_bake.CHANNELS:
            _assert_file(data["maps"][key], data["hashes"][key])
        recipe = game["recipes"][cid]
        if game.get("surfaceProfile"):
            from ... import finish_layers, volume_maps

            if game.get("surfaceProfile") == finish_layers.PROFILE:
                uv = _chart(atlas["prototypes"][cid])
                pages.update(volume_maps.baked(
                    recipe, game["components"][cid]["placements"], meshes[cid], uv, data, ctx.check_cancelled
                ))
        if changed_set is not None and cid not in changed_set:
            prior_entry = prev_painted.get(cid)
            if (
                isinstance(prior_entry, dict)
                and prior_entry.get("glbPath")
                and Path(prior_entry["glbPath"]).is_file()
                and prior_entry.get("sha256")
                and file_digest(Path(prior_entry["glbPath"])) == prior_entry["sha256"]
                and prior_entry.get("bakeHashes") == data["hashes"]
                and prior_entry.get("paletteSha256") == palette_digests[cid]
            ):
                reused_glbs[cid] = Path(prior_entry["glbPath"])
                bindings[cid] = int(prior_entry.get("baseColorUV", 0))
                reused_ids.append(cid)
                continue
        elif changed_set is not None and cid in changed_set:
            old_glb = (prev_painted.get(cid) or {}).get("glbPath")
            if old_glb:
                superseded.append(old_glb)

    def layers(cid, shells):
        data = baked["prototypes"][cid]
        recipe = game["recipes"][cid]
        uv = _chart(atlas["prototypes"][cid])
        layer = solid_bake.paint(data, recipe["palette"])
        weathered_albedo = layer.pop("albedo", None)
        bindings[cid] = 0
        if "albedo" in data["maps"]:
            projected = _assert_file(data["maps"]["albedo"], data["hashes"]["albedo"])
            if texture_plan.color_binding(atlas["prototypes"][cid], recipe.get("targetDensity", recipe["density"])):
                layer["albedo"] = weathered_albedo if weathered_albedo is not None else projected.read_bytes()
                bindings[cid] = 1
        recomputed_ids.append(cid)
        return {"bake_uv": uv, "layer": {**layer, "baseLevels": levels}}

    path = out / "pbr.glb"
    built_painted = _export_selective_parts(
        game,
        meshes,
        out / "parts",
        path,
        ctx.check_cancelled,
        phase="maps",
        extras=layers,
        reused_glbs=reused_glbs,
        volume_pages=pages,
    )
    _verify_mesh_pair(_mesh_pivots(Path(state["master"]["path"])), path)

    painted_records = {
        cid: {
            "glbPath": built_painted[cid]["glbPath"],
            "sha256": built_painted[cid]["sha256"],
            "baseColorUV": bindings[cid],
            "bakeHashes": dict(baked["prototypes"][cid]["hashes"]),
            "paletteSha256": palette_digests[cid],
        }
        for cid in game["order"]
    }
    if superseded:
        keep_paths = [
            path,
            (state.get("master") or {}).get("path"),
            *[rec["glbPath"] for rec in painted_records.values()],
        ]
        prune_superseded_intermediates(superseded, keep=keep_paths)

    return {
        "baked": {
            **baked,
            "path": str(path),
            "sha256": file_digest(path),
            "pendingPaint": False,
            "baseColorUV": bindings,
            "volumeNodes": sorted(pages),
            "paintedPrototypes": painted_records,
            "reusedPrototypes": reused_ids,
            "recomputedPrototypes": recomputed_ids,
        },
        "history": [{"node": "paint", "source": "projection", "reused": len(reused_ids)}],
    }


def package(state, out):
    """Include source maps and their metre scale once, shared across engine packages."""
    baked = state.get("baked") or {}
    if not baked.get("prototypes"):
        return None
    if baked.get("pendingPaint"):
        raise master_source._failure()
    rows = {}
    for i, (cid, record) in enumerate(baked["prototypes"].items()):
        folder = out / "bakes" / f"part_{i}"
        folder.mkdir(parents=True, exist_ok=True)
        files = {}
        for key in (*solid_bake.CHANNELS, *(["albedo"] if "albedo" in record["maps"] else [])):
            src = _assert_file(record["maps"][key], record["hashes"][key])
            dst = folder / (key + ".png")
            link_or_copy(src, dst)
            files[key] = dst.relative_to(out).as_posix()
        rows[cid] = {
            **record,
            "maps": files,
            "baseColorUV": (baked.get("baseColorUV") or {}).get(cid, 0),
            "nodes": [p["name"] for p in baked["parts"] if p["prototype"] == cid],
        }
    uv = {row["baseColorUV"] for row in rows.values()}
    result = {
        "masterSha256": state["master"]["sha256"],
        "modelSha256": baked["sha256"],
        "uvChannels": {
            "baseColor": next(iter(uv)) if len(uv) == 1 else "per-prototype",
            "albedo": 1,
            "normal": 1,
            "occlusion": 1,
            "metallicRoughness": 1,
        },
        "prototypes": rows,
    }
    (out / "bakes" / "index.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return "bakes/index.json"
