"""Permanent high-resolution sources for a procedural master.

The glTF and all its resources are local, relative and content-addressed.
The catalogue's GLB remains self-contained for interactive viewing. Engines
derive independent levels from these images without updating the source.
"""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from ... import surface_detail, texture_plan
from ...motion_edit import _load_glb
from ...solid_surfaces import _png, validate_palette
from ...store import file_digest
from . import master_source

SLOTS = ("baseColor", "metallicRoughness", "normal")


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def material_key(params):
    return sha256(_json(params)).hexdigest()


def demands(recipe, shells):
    """Spend most of a part's texture budget on its dominant surface.

    A trim finish that only occupies 1% of the part must not force an 8K
    allocation. A finish shared by many parts uses the most demanding level.
    """
    px = recipe["texturePlan"]["sourcePx"]
    colors = validate_palette(recipe["palette"])
    fields = np.concatenate([s.finishes for s in shells])
    q = np.concatenate([s.points[s.faces] for s in shells])
    edges = q[:, 1:] - q[:, :1]
    area = np.linalg.norm(np.cross(edges[:, :-1], edges[:, 1:]), axis=2).sum(1)
    totals = {name: float(area[fields == name].sum()) for name in np.unique(fields)}
    largest = max(totals.values())
    return {
        material_key(colors[name]): px
        if count == largest
        else texture_plan._side(px * (count / sum(totals.values())) ** 0.5, 1024, px)
        for name, count in totals.items()
    }


def authoring_plan(state, component, recipe, shells):
    """One demand calculation for both the proposed and the approved assembly."""
    plan = texture_plan.assess(
        shells,
        component,
        state.get("camera"),
        target_length=state.get("targetLength"),
        view_distance=state.get("viewDistanceM"),
        importance=component.get("importance"),
    )
    plan = texture_plan.fitted(plan, texture_plan.fit_scale(component, recipe["size"]), authoring=True)
    return {"texturePlan": plan, "texturePages": demands({**recipe, "texturePlan": plan}, shells)}


def _geometry(doc):
    # Retain all accessors, names, node transforms, pivots and extensions.
    # The master is emitted by the procedural assembler, with packed views.
    gltf = doc.gltf
    data = bytearray()
    views = []
    indices = {}
    for acc in gltf["accessors"]:
        i = acc["bufferView"]
        if i not in indices:
            view = gltf["bufferViews"][i]
            offset = view.get("byteOffset", 0)
            data.extend(bytes(-len(data) % 4))
            indices[i] = len(views)
            views.append({**view, "byteOffset": len(data)})
            data.extend(doc.bin_data[offset : offset + view["byteLength"]])
        acc["bufferView"] = indices[i]
    gltf["bufferViews"] = views
    return data


def _stored(directory, data, suffix):
    digest = sha256(data).hexdigest()
    name = digest + "." + suffix
    master_source._publish(directory / name, data)
    return name


def _native_png(blob, side):
    """Check size, colour model and chunk CRCs without decoding an 8K buffer."""
    if not blob or not blob.startswith(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + side.to_bytes(4, "big") * 2):
        return False
    if blob[24:29] != b"\x08\x02\0\0\0" or not blob.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"):
        return False
    try:
        with Image.open(BytesIO(blob), formats=("PNG",)) as image:
            image.verify()
    except (OSError, SyntaxError, ValueError):
        return False
    return True


def _maps(directory, params, side, check, *, ctx=None):
    """Publish from verified source pixels. A speculative call only fills the cache."""
    from . import derivation_cache as cache

    # Include the procedural shader version, all PBR parameters and native
    # dimensions. Position, number of copies and geometry are irrelevant.
    keys = [cache.key("native-pbr1", [params, side, channel]) for channel in SLOTS]
    pending = []
    names = [None] * len(keys)
    for i, key in enumerate(keys):
        check()
        cached = cache.read(ctx, key, ["png"]) if ctx else None
        blob = cached[1]["png"] if cached else None
        if _native_png(blob, side):
            if directory is not None:
                names[i] = _stored(directory, blob, "png")
        else:
            pending.append(i)
        del cached, blob
    if not pending:
        return names
    layers = surface_detail.render(params[:7], side, check=check)
    check()

    def save(index):
        data = surface_detail.encode(layers[index])
        if directory is None:
            check()
            cache.put(ctx, keys[index], {}, {"png": data})
        else:
            names[index] = _stored(directory, data, "png")

    # PNG filtering is independent. Keep at most one page set resident.
    with ThreadPoolExecutor(max_workers=len(pending), thread_name_prefix="master-png") as pool:
        list(pool.map(save, pending))
    return names


class _StopPreview(Exception):
    pass


def _warm(state, ctx, stop):
    """Prepare materials while the independent reviewer reads the renders."""
    from ..runtime import available_memory_gb
    from . import module_lods

    def check():
        if stop.is_set():
            raise _StopPreview

    pages = {}
    colors = {}
    for cid in state["order"]:
        check()
        part = state["built"][cid]
        if part.get("failed") or not part.get("constructionPath"):
            continue
        data = Path(part["constructionPath"]).read_bytes()
        if sha256(data).hexdigest() != part.get("constructionSha256"):
            continue
        recipe = json.loads(data)
        if recipe.get("purpose") != "highpoly":
            continue
        shells = module_lods.detail_shells(recipe)
        fields = authoring_plan(state, state["components"][cid], recipe, shells)
        for params in validate_palette(recipe["palette"]).values():
            colors[material_key(params)] = params
        for key, side in fields["texturePages"].items():
            pages[key] = max(pages.get(key, 0), side)
    for key, side in sorted(pages.items(), key=lambda x: -x[1]):
        check()
        # Account for mip parents, pixel buffers and three concurrent encoders.
        if (available_memory_gb() or 0.0) < 2.0 + side**2 * 30 / 1024**3:
            continue
        _maps(None, colors[key], side, check, ctx=ctx)


@contextmanager
def during_review(state, ctx):
    """Never wait for the remaining pages or carry a worker into a revision."""
    from ..runtime import available_memory_gb

    if not ctx or not state.get("built") or (available_memory_gb() or 0.0) < 2.2:
        yield
        return
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="review-pbr") as pool:
        future = pool.submit(_warm, state, ctx, stop)
        try:
            yield
        finally:
            stop.set()
            try:
                future.result()
            except _StopPreview:
                pass
            except Exception:
                # A cache miss is cheap to recover. The approved design still
                # runs archive verification and renders any absent pages.
                logging.getLogger(__name__).warning("Material precomputation skipped", exc_info=True)


def publish(root, source, recipes, check, *, ctx=None):
    doc = _load_glb(source)
    model = doc.gltf
    directory = root / "source"
    resources = {}
    pages = {}
    for rec in recipes.values():
        for key, side in rec["texturePages"].items():
            pages[key] = max(pages.get(key, 0), side)
    data = _geometry(doc)
    model["buffers"] = [{"uri": _stored(directory, data, "bin"), "byteLength": len(data)}]
    model["images"] = []
    model["textures"] = []
    model["samplers"] = [{"wrapS": 10497, "wrapT": 10497, "minFilter": 9987, "magFilter": 9729}]
    bindings = {}
    for mat in model["materials"]:
        check()
        tile = mat["extras"].pop("studioTile")
        params = tile["parameters"]
        key = material_key(params)
        if key not in resources:
            side = pages[key]
            uris = _maps(directory, params, side, check, ctx=ctx)
            resources[key] = {"side": side, "maps": dict(zip(SLOTS, uris, strict=True))}
        pbr = mat["pbrMetallicRoughness"]
        slots = (pbr["baseColorTexture"], pbr["metallicRoughnessTexture"], mat["normalTexture"])
        for field, slot in zip(SLOTS, slots, strict=True):
            name = resources[key]["maps"][field]
            if name not in bindings:
                bindings[name] = index = len(model["images"])
                model["images"].append({"uri": name, "mimeType": "image/png"})
                model["textures"].append({"source": index, "sampler": 0})
            slot["index"] = bindings[name]
        mat["extras"]["studioSource"] = {"parameters": params, "metres": tile["metres"], "size": pages[key]}
    model["asset"]["generator"] = "AssetStudio High Poly"
    name = _stored(directory, _json(model), "gltf")
    return {"file": name, "geometry": model["buffers"][0]["uri"], "materials": resources}


def checked(directory, name):
    path = directory / name
    if path.parent != directory or len(path.stem) != 64 or not path.is_file() or file_digest(path) != path.stem:
        raise master_source._failure()
    return path


def verify(root, assets):
    directory = root / "source"
    path = checked(directory, assets["file"])
    if "project" in assets:
        project = checked(directory, assets["project"])
        return {
            "exchangePath": str(path),
            "exchangeSha256": path.stem,
            "engineeringPath": str(project),
            "engineeringSha256": project.stem,
        }
    checked(directory, assets["geometry"])
    for rec in assets["materials"].values():
        for name in rec["maps"].values():
            checked(directory, name)
    return {"sourcePath": str(path), "sourceSha256": path.stem}


def base_levels(master, game, check, *, ctx=None):
    """Derive actual mipmaps from the archived images, including after restart."""
    assets = game.get("sourceAssets")
    if not assets:
        return {}
    directory = Path(master["recipePath"]).parent / "source"
    side_by_material = {}
    for rec in game["recipes"].values():
        for key in rec.get("texturePages", {}):
            side_by_material[key] = max(side_by_material.get(key, 0), rec["tileSize"])
    levels = {}
    for key, record in assets["materials"].items():
        check()
        name = record["maps"]["baseColor"]
        side = side_by_material[key]
        if ctx is not None:
            from . import derivation_cache

            identity = derivation_cache.key("mip-rgb1", [name, record["side"], side])
            cached = derivation_cache.read(ctx, identity, ["base"])
            if cached:
                levels[key] = cached[1]["base"]
                continue
        if assets.get("views"):
            offset, length = assets["views"][name]
            with Path(master["exchangePath"]).open("rb") as stream:
                stream.seek(offset)
                raw = stream.read(length)
            if sha256(raw).hexdigest() + ".png" != name:
                raise master_source._failure()
            path = BytesIO(raw)
        else:
            path = checked(directory, name)
        with Image.open(path) as im:
            if im.size != (record["side"],) * 2 or im.mode != "RGB":
                raise master_source._failure()
            pixels = surface_detail.reduce_base(np.asarray(im), side)
        levels[key] = surface_detail.encode(pixels) if side >= 512 else _png(pixels)
        if ctx is not None:
            derivation_cache.put(ctx, identity, {}, {"base": levels[key]})
    return levels
