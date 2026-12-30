"""Immutable high-poly inputs and reproducible, platform-independent modelling data."""

from __future__ import annotations

import json
import os
import tempfile
from functools import lru_cache, wraps
from hashlib import sha256
from pathlib import Path

from ...i18n import tr
from ...store import Problem, file_digest


def _failure():
    return Problem(409, tr("高模母版或构建数据校验失败，已停止派生"), code="MASTER_INTEGRITY")


def source_root(store, digest):
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise _failure()
    path = (store.root / "model_sources" / digest).absolute()
    if os.name == "nt" and len(str(path)) > 168 and not str(path).startswith("\\\\?\\"):
        text = str(path)
        return Path("\\\\?\\" + ("UNC\\" + text[2:] if text.startswith("\\\\") else text))
    return path


@lru_cache(maxsize=64)
def _verified_digest(path, identity):
    # The pair of project files may be several gigabytes. Avoid reading the
    # same immutable inode at every graph boundary. Recheck any file change.
    return file_digest(path)


def check_master(master):
    if not master or not master.get("sha256"):
        return  # Old runs without an archived digest.
    source = Path(master["path"])
    if not source.is_file() or file_digest(source) != master["sha256"]:
        raise _failure()
    for name in ("engineering", "exchange", "recipe", "preview"):
        if not master.get(name + "Path") and not master.get(name + "Sha256"):
            continue
        path = Path(master.get(name + "Path") or "")
        if not path.is_file():
            raise _failure()
        stat = path.stat()
        identity = (stat.st_ino, stat.st_dev, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if _verified_digest(path, identity) != master.get(name + "Sha256"):
            raise _failure()


def preserved(fn):
    """Guard the archive across every retry and individual delivery step."""

    @wraps(fn)
    def run(state, *args, **kwargs):
        master = state.get("master")
        check_master(master)
        try:
            result = fn(state, *args, **kwargs)
        finally:
            check_master(master)
        return result

    return run


def _claim(path, data):
    """What lies there now: `data`, or what another run has put there before."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            candidate = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            try:
                os.link(candidate, path)
            except FileExistsError:
                pass
            except OSError:
                # Filesystems without hard links. Exclusive creation still
                # protects an existing master on an external drive.
                try:
                    with path.open("xb") as dest:
                        dest.write(data)
                except FileExistsError:
                    pass
        finally:
            candidate.unlink(missing_ok=True)
    return path.read_bytes()


def _publish(path, data):
    """Concurrent runs may publish identical content, never replace content."""
    if _claim(path, data) != data:
        raise _failure()


def _edit_project(state, store, design):
    """Resolve the chosen revision, not the most recently exported project with the same model name."""
    if state.get("inputKind") != "edit" or not state.get("sourceAssetId"):
        return None
    from ... import model_masters
    from . import assemble

    pair = model_masters.lookup(store, state["sourceAssetId"], verify=True)
    if not pair or not pair["version"]:
        # An imported GLB has no original operation-to-mesh bindings.
        return None
    digest = pair["masterId"][4:]
    root = source_root(store, digest)
    manifest = root / (pair["version"] + ".json")
    if manifest.is_symlink() or not manifest.resolve().is_relative_to(root.resolve()):
        raise _failure()
    master = {**pair, "path": pair["previewPath"], "sha256": digest, "previewSha256": digest,
              "recipePath": str(manifest), "recipeSha256": pair["version"]}
    bundle = load_recipe(master, Path(master["path"]))
    if not bundle or bundle.get("schema") != 2 or set(bundle["recipes"]) != set(state["order"]):
        raise _failure()
    # The editor captures every pre-edit GLB, including parts that require a replacement drawing.
    keep = []
    mesh = ("geometrySha256", "solids", "size", "density", "tileSize", "constructionVersion", "resolutions")
    redraws = state.get("editBaselines") or {}
    for cid, recipe in bundle["recipes"].items():
        original = redraws[cid] if cid in redraws else (state.get("sheets") or {}).get(cid)
        if (not isinstance(original, dict) or original.get("componentId") != cid or not recipe.get("prototypeSha256")
                or original.get("baseline") != recipe["prototypeSha256"]):
            raise _failure()
        # The mesh includes UVs, operation masks and profile derivatives. Colour, optics and
        # texture pages are rebound separately and never determine the mesh's identity.
        before, after = bundle["components"][cid], design["components"][cid]
        # Without a separate pivot the mesh always has zero local offset. A moved copy
        # needs a new world matrix and contact colours, not a rebuilt mesh.
        same_origin = all(before.get(k) == after.get(k) for k in ("joint", "placements")) or all(
            assemble._placement_pivot(comp, p) is None for comp in (before, after) for p in comp["placements"]
        )
        if (recipe.get("geometrySha256")
                and all(recipe.get(k) == design["recipes"][cid].get(k) for k in mesh)
                and same_origin
                and bool(bundle.get("surfaceProfile")) == bool(design.get("surfaceProfile"))):
            keep.append(cid)
    return {"project": pair["engineeringPath"], "projectSha256": pair["engineeringSha256"],
            "previousMaster": digest, "previousIdentity": bundle["identity"], "reuse": keep}


def _replay_bindings(part, recipe):
    """A local material edit preserves the original primitive order and records each renamed slot.

    Replay that exact edit from the construction data. Neither the stored GLB nor
    its textures are accepted as a substitute for reproducing the stored bytes.
    """
    from ... import glb_file, solid_surfaces
    from . import module_lods

    try:
        doc, _, _ = glb_file.read(Path(part["glbPath"]))
        keys = solid_surfaces.bound_tiles(doc, recipe, part["finishIds"])
        origins = {}
        for key, mat in zip(keys, doc["materials"], strict=True):
            tile = mat["extras"]["studioTile"]
            if "shapeSlot" in tile:
                origins[key] = solid_surfaces.shape_slot(tile)
        if not origins:
            raise _failure()
        before = {
            **recipe,
            "solids": solid_surfaces.rebind_solids(recipe["solids"], origins),
            "palette": {origins.get(k, k): recipe["palette"][k] for k in keys},
        }
        original = solid_surfaces.export_glb(
            module_lods.detail_shells(before), before["palette"],
            texels_per_metre=recipe["density"], tile_size=recipe.get("tileSize", 256),
        )
        encoded = solid_surfaces.repaint_glb(
            original, before, recipe, list(before["palette"]), bindings={v: k for k, v in origins.items()},
        )
    except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
        raise _failure() from exc
    if sha256(encoded).hexdigest() != part["sha256"]:
        raise _failure()
    return keys


def archive(state, store, source, digest, check=lambda: None, *, version=None):
    """Keep the recipe beside the catalogue, independent of workflow retention.

    Only local, hash-verified procedural geometry can be reconstructed. Edits
    made directly to a GLB must continue through the general mesh pipeline.
    Recipes are JSON geometry data and contain no source paths or commands.
    """
    from ...solid_surfaces import export_glb
    from . import (
        deliver_steps,
        engineering,
        geometry_cache,
        material_source,
        module_lods,
    )

    root = source_root(store, digest)
    preview = root / "preview.glb"
    _publish(preview, source.read_bytes())
    result = {"previewPath": str(preview), "previewSha256": digest}
    candidates = sorted(root.glob("*.json"))
    if version is not None:
        candidates = [p for p in candidates if p.stem == version]
        if len(candidates) != 1:
            raise _failure()
    if module_lods._matches(state, source):
        components = {}
        recipes = {}
        for cid in state["order"]:
            part = state["built"][cid]
            data = Path(part["constructionPath"]).read_bytes()
            if sha256(data).hexdigest() != part["constructionSha256"]:
                raise _failure()
            raw = json.loads(data)
            recipes[cid] = {
                k: raw[k]
                for k in (
                    "size",
                    "palette",
                    "solids",
                    "purpose",
                    "density",
                    "resolutions",
                    "tileSize",
                    "constructionVersion",
                )
                if k in raw
            }
            c = state["components"][cid]
            shells = module_lods.detail_shells(raw)
            encoded = export_glb(
                shells, raw["palette"], texels_per_metre=raw["density"], tile_size=raw.get("tileSize", 256)
            )
            if sha256(encoded).hexdigest() != part["sha256"]:
                recipes[cid]["sourceFinishOrder"] = _replay_bindings(part, raw)
            recipes[cid]["geometrySha256"] = geometry_cache.mesh_digest(shells)
            recipes[cid].update(material_source.authoring_plan(state, c, recipes[cid], shells))
            recipes[cid]["prototypeSha256"] = part["sha256"]
            components[cid] = {
                k: c[k]
                for k in ("id", "label", "placements", "joint", "thin", "embedIn", "mountOn", "assembly")
                if k in c
            }
        design = {
            "schema": 2,
            "master": digest,
            "order": state["order"],
            "components": components,
            "recipes": recipes,
            "joints": deliver_steps._collect_declared_joints(state),
            "targetLength": state.get("targetLength"),
        }
        if state.get("modulePlan"):
            from . import delivery_checks

            design["assemblyContract"] = delivery_checks.contract(state)
        profile = (state["assembly"].get("surfaceLayers") or {}).get("version")
        if profile:
            design["surfaceProfile"] = profile
        identity = sha256(material_source._json(design)).hexdigest()
        snapshot = _edit_project(state, store, design)
        for old in candidates:
            if file_digest(old) != old.stem:
                raise _failure()
            previous = json.loads(old.read_bytes())
            if previous.get("identity") == identity and previous.get("master") == digest:
                return {
                    **result,
                    "recipePath": str(old),
                    "recipeSha256": old.stem,
                    **material_source.verify(root, previous["sourceAssets"]),
                }
        assets = engineering.publish(store, root, source, design, check, **({"snapshot": snapshot} if snapshot else {}))
        if snapshot and snapshot != _edit_project(state, store, design):
            raise _failure()
        data = material_source._json({**design, "sourceAssets": assets, "identity": identity})
        key = sha256(data).hexdigest()
        path = root / (key + ".json")
        _publish(path, data)
    elif not state.get("order") and candidates:
        # Reimporting a stored high-poly asset for a different target platform.
        # Never guess between two different native revisions of the same preview.
        if len(candidates) != 1:
            raise _failure()
        path = candidates[0]
        key = path.stem
        if file_digest(path) != key:
            raise _failure()
        assets = json.loads(path.read_bytes()).get("sourceAssets")
    else:
        return {**result, **engineering.imported(store, root, preview)}
    result.update(recipePath=str(path), recipeSha256=key)
    if assets:
        result.update(material_source.verify(root, assets))
    return result


def load_recipe(master, source):
    if not master or not master.get("recipePath"):
        return None
    check_master(master)
    if file_digest(source) != master["sha256"]:
        return None  # The mesh repair step made a real change.
    path = Path(master["recipePath"])
    if not path.is_file():
        raise _failure()
    data = path.read_bytes()
    if sha256(data).hexdigest() != master["recipeSha256"]:
        raise _failure()
    bundle = json.loads(data)
    if bundle.get("schema") not in (1, 2) or bundle.get("master") != master["sha256"]:
        raise _failure()
    if bundle["schema"] == 2:
        from . import material_source

        design = {k: v for k, v in bundle.items() if k not in ("identity", "sourceAssets")}
        files = bundle["sourceAssets"]
        if (
            sha256(material_source._json(design)).hexdigest() != bundle["identity"]
            or files["file"] != master.get("exchangeSha256", "") + ".glb"
            or files["project"] != master.get("engineeringSha256", "") + ".blend"
        ):
            raise _failure()
    return bundle
