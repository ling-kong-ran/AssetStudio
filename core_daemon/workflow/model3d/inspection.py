"""Read-only, fixed-camera evidence from real GLBs. Never substitutes for delivery checks."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from ... import delivery_audit as audit, lod_visual, solid_surfaces
from ...i18n import tr
from ...inspection_rays import Inspector, Projection
from ...motion_edit import _load_glb
from ...store import Problem, file_digest
from .. import procs
from . import outline_review, reference_fit


def _area(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()) / 2


def inventory(path, owners):
    """Only the selected scene counts. Instance IDs are bindings from assemble_components."""
    doc = _load_glb(path)
    g = doc.gltf
    rows, sizes, found = {}, {}, set()
    total = 0
    for index, node, world, _ in audit._instances(g):
        name = node.get("name")
        bound = name in owners
        if bound:
            if name in found:
                raise ValueError(f"duplicate placement: {name}")
            found.add(name)
        key = owners[name] if bound else f"#{index}"
        row = rows.setdefault(key, {"triangles": 0, "instances": [], "slots": [], "bound": bound})
        row["instances"].append(name if bound else index)
        for prim in g["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) not in (4, 5, 6):
                continue
            points, faces = audit._geometry(doc, prim, world)
            row["triangles"] += len(faces)
            total += len(faces)
            slot = prim.get("material")
            mat = audit._get(g["materials"], slot) if slot is not None else {}
            maps = {}
            record = {"node": index, "slot": slot, "maps": maps,
                      "normalScale": mat["normalTexture"].get("scale", 1) if "normalTexture" in mat else None,
                      "emission": mat.get("emissiveFactor", [0, 0, 0]),
                      "strength": mat.get("extensions", {}).get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1)}
            row["slots"].append(record)
            uv_sets = {}
            area = _area(points[faces])
            pbr = mat.get("pbrMetallicRoughness", {})
            for role, parent, space in (("baseColorTexture", pbr, "sRGB"), ("normalTexture", mat, "linear"),
                                        ("emissiveTexture", mat, "sRGB"), ("metallicRoughnessTexture", pbr, "linear"),
                                        ("occlusionTexture", mat, "linear")):
                if role not in parent:
                    continue
                info = parent[role]
                texture = audit._get(g["textures"], info["index"])
                source = texture["source"]
                if source not in sizes:
                    sizes[source] = audit._image(doc, source)
                uv, _, scale, _, _ = audit._mapping(doc, prim, len(points), faces, info, uv_sets)
                a, b, c = uv[faces].transpose(1, 0, 2)
                du, dv = (b - a).T
                eu, ev = (c - a).T
                pixels = float(np.abs(du * ev - dv * eu).sum() * abs(np.prod(scale)) * np.prod(sizes[source]) / 2)
                maps[role] = {"image": source, "size": list(sizes[source]), "space": space,
                              "pxPerM": round((pixels / area) ** .5, 2) if area else None}
    if total == 0:
        raise ValueError("0 triangles")
    return {"parts": rows, "triangles": total, "missing": sorted(set(owners) - found),
            "texels": int(sum(w * h for w, h in sizes.values())), "bytes": path.stat().st_size}


def _projection(camera):
    return Projection(np.array(camera["basis"]), np.array(camera["centre"]), camera["span"])


def _shot(scene, camera, channels, side):
    channels.pbr = np.zeros((side**2, 5), np.float32)
    frame = scene.project(_projection(camera), size=side, surface=channels)
    return frame, channels.pbr.reshape(side, side, 5)


def neutral(frame, grey=None):
    """Show shape within a uniformly coloured material using the same light as the clay view."""
    if grey is None:
        grey = frame.clay()
    colour = np.uint8(frame.rgba[..., :3] * (grey[..., :1] / 255) ** (1 / 2.2))
    return np.dstack([colour, frame.rgba[..., 3]])


def _save_channels(shot, folder, key, ctx):
    frame, pbr = shot
    rgba = frame.rgba
    grey = frame.clay()
    emission = np.uint8((pbr[..., 2:].clip(0, 1) ** (1 / 2.2)) * 255)
    normal = np.uint8(np.rint((frame.normal.clip(-1, 1) + 1) * 127.5))
    images = {"clay": grey, "base": rgba, "neutral": neutral(frame, grey),
              "normal": np.dstack([normal, rgba[..., 3]]),
              "emission": np.dstack([emission, rgba[..., 3]])}
    for index, name in enumerate(("roughness", "metallic")):
        value = np.uint8(np.rint(pbr[..., index].clip(0, 1) * 255))
        images[name] = np.dstack([value, rgba[..., 3]])  # grayscale plus coverage
    paths = {}
    for channel, pixels in images.items():
        path = folder / f"{key}-{channel}.png"
        Image.fromarray(pixels).save(path)
        paths[channel] = path.relative_to(ctx.run_dir).as_posix()
    return paths


def _reference_pose(camera):
    return deepcopy({key: camera[key] for key in ("target", "azimuthDeg", "elevationDeg", "distance", "image")})


def _geometry(state, scene, folder, ctx):
    """Trace the same perspective as the assembly render on the original foreground grid."""
    b = state.get("blockout") or {}
    info = b.get("foreground")
    if not info or not b.get("box"):
        return None
    path = Path(info["path"])
    if file_digest(path) != info["sha256"]:
        raise ValueError("foreground SHA-256")
    with Image.open(path) as im:
        expected = np.asarray(im) > 0
    # A standalone blockout inspection has only its own camera. Once
    # assembly has fitted the mesh, even the world origin may have moved.
    camera = _reference_pose(state["camera"] if "camera" in state else b["projection"])
    eye, rays = reference_fit._rays(np.asarray(camera["target"]), reference_fit.camera_values(camera), info["size"])
    hit = scene._tree.hit(np.broadcast_to(eye - scene.anchor, rays.shape), rays)
    ids = hit["primID"]
    mask = (ids >= 0).reshape(expected.shape)
    target = folder / "geometry.png"
    evidence = outline_review.differences(expected, mask, target)
    evidence["difference"] = target.relative_to(ctx.run_dir).as_posix()
    evidence["differenceSha256"] = file_digest(target)
    evidence["projection"] = camera
    evidence["box"] = b["box"]
    evidence["placements"] = {}
    primitive = np.searchsorted(scene.offsets, ids, side="right") - 1
    labels = np.array([None, *scene.names], dtype=object)[primitive + 1].reshape(expected.shape)
    w, h = info["size"]
    for row in b["placements"]:
        if row.get("imageBox") and row["id"] in scene.names:
            x, y, r, d = np.rint(np.array(row["imageBox"]) * [w, h, w, h]).astype(int)
            window = np.zeros_like(expected)
            window[y:d, x:r] = expected[y:d, x:r]
            evidence["placements"][row["id"]] = outline_review.compare_masks(window, labels == row["id"])
    return evidence


def review_outline(ctx, state):
    """On resuming an old render, reproject stale box-camera evidence without regenerating the model."""
    assembly = state.get("assembly") or {}
    inspected = assembly.get("inspection") or {}
    outline = inspected.get("outline")
    if not outline:
        return None
    from . import assemble

    try:
        path = Path(assembly["glbPath"])
        if file_digest(path) != inspected["sha256"]:
            raise assemble._review_changed()
        if "projection" in outline:
            if (outline["projection"] != _reference_pose(state["camera"])
                    or file_digest(ctx.run_dir / outline["difference"]) != outline["differenceSha256"]):
                raise assemble._review_changed()
            return outline
        # Older inspections have neither a camera binding nor a checksum
        # for the difference image. Do not attach those bytes to a new review.
        ctx.check_cancelled()
        evidence = _geometry(state, Inspector(path), ctx.new_dir(), ctx)
        if not evidence or file_digest(path) != inspected["sha256"]:
            raise assemble._review_changed()
        return evidence
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
        raise assemble._review_changed() from exc


@procs.span("render")
def snapshot(ctx, path, folder, key, owners, cameras, *, state=None, scene=None, references=None):
    digest = file_digest(path)
    data = {"sha256": digest, **inventory(path, owners), "views": {}}
    ctx.check_cancelled()
    if scene is None:
        scene = Inspector(path, texture_side=1024)
    if state:
        data["outline"] = _geometry(state, scene, folder, ctx)
    channels = lod_visual._Channels(path, scene, 1024)
    lenses = dict(cameras)
    if not lenses:
        from .assemble import ANGLES
        for name, orientation in ANGLES.items():
            cam = scene.orbit(*orientation)
            lenses[name] = {"basis": cam.basis.tolist(), "centre": cam.centre.tolist(), "span": cam.span}
    pending = {}
    for name, camera in lenses.items():
        ctx.check_cancelled()
        shot = _shot(scene, camera, channels, 320)
        view = {"images": _save_channels(shot, folder, f"{key}-{name}", ctx)}
        data["views"][name] = view
        if references is None:
            continue
        first, previous = references.get(name, (None, None))
        for title, base in (("master", first), ("previous", previous)):
            if base is None:
                continue
            a, b = base[0].rgba[..., 3] > 0, shot[0].rgba[..., 3] > 0
            target = folder / f"{key}-{name}-{title}.png"
            delta = outline_review.differences(a, b, target)
            shared = a & b
            if shared.any():
                delta.update(lod_visual._measure(base, shot))
                shift = np.abs(base[1][shared] - shot[1][shared])
                delta.update(roughnessShift=round(float(shift[:, 0].mean()), 6),
                             metallicShift=round(float(shift[:, 1].mean()), 6),
                             emissionShift=round(float(shift[:, 2:].mean()), 6))
            view[title] = delta
            view["images"][title] = target.relative_to(ctx.run_dir).as_posix()
        pending[name] = (shot if key == "master" else first, shot)
    if digest != file_digest(path):
        raise ValueError("GLB SHA-256")
    # A partially read stage cannot supply a camera or any comparison frames.
    cameras.update(lenses)
    if references is not None:
        references.update(pending)
    return data


def _unavailable(ctx, node, exc):
    message = tr("表面测量失败：{reason}", reason=str(exc))
    ctx.doubt({"nodeId": node, "what": message})
    return {"error": message}


def preview(ctx, state, assembly, folder, scene):
    versions = state.get("inspectionVersions") or []
    cameras = next((dict(v["cameras"]) for v in versions if v.get("cameras")), {})
    try:
        shot = snapshot(ctx, Path(assembly["glbPath"]), folder, "assembly", assembly["owners"], cameras,
                        state=state, scene=scene)
        return {**shot, "cameras": cameras}
    except (OSError, KeyError, IndexError, ValueError, TypeError, ArithmeticError, RuntimeError) as exc:
        ctx.check_cancelled()
        return _unavailable(ctx, "render", exc)


def static_layout(path):
    """Fingerprint the actual static assembly independently of buffers, PBR slots and vertex paint."""
    from ...motion_edit import _load_glb, _read_accessor

    source = _load_glb(path)
    doc = source.gltf
    if doc.get("skins") or doc.get("animations") or doc.get("extensions"):
        raise ValueError("expected a static procedural assembly")
    digest = hashlib.sha256()

    def describe(value):
        digest.update(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())

    describe({k: doc[k] for k in ("nodes", "scene", "scenes")})
    for mesh in doc["meshes"]:
        describe(len(mesh["primitives"]))
        for primitive in mesh["primitives"]:
            if primitive.get("targets") or primitive.get("extensions"):
                raise ValueError("expected static, uncompressed geometry")
            attributes = primitive["attributes"]
            if not {"POSITION", "NORMAL", "TEXCOORD_0"} <= attributes.keys():
                raise ValueError("missing static geometry attributes")
            describe(primitive.get("mode", 4))
            for channel, index in sorted({**attributes, "indices": primitive["indices"]}.items()):
                if channel == "COLOR_0":
                    continue
                data = np.ascontiguousarray(_read_accessor(source, index))
                describe([channel, str(data.dtype), data.shape])
                digest.update(memoryview(data).cast("B"))
    return digest.hexdigest()


def version(state, verdict, built):
    shot = state["assembly"].get("inspection")
    if not shot:
        return None
    versions = state.get("inspectionVersions") or []
    if shot.get("error"):
        return [*versions, {**shot, "number": len(versions) + 1, "sources": {}}]
    current = {**shot, "number": len(versions) + 1, "issues": verdict["issues"], "score": verdict["score"],
               "missingReview": verdict["missing"], "grades": verdict.get("grades"),
               "sources": {key: {"part": {k: v for k, v in built[key].items() if k != "others"},
                                  "component": state["components"][key]}
                           for key in shot["parts"] if key in built and built[key].get("sha256")}}
    return [*versions, current]


def public_versions(state):
    return [{**{k: v for k, v in record.items() if k != "sources"}, "restorable": list(record["sources"])}
            for record in state.get("inspectionVersions") or []]


def read_recipe(cid, part, *, with_model=False):
    """Check the bytes we will consume, also when only a shape checkpoint exists."""
    try:
        if with_model or "glbPath" in part:
            if file_digest(Path(part["glbPath"])) != part["sha256"]:
                raise ValueError("model SHA-256")
        content = Path(part["constructionPath"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != part["constructionSha256"]:
            raise ValueError("construction SHA-256")
        recipe = json.loads(content)
        if not isinstance(recipe, dict) or not isinstance(recipe.get("solids"), list) or not recipe["solids"]:
            raise ValueError("empty construction")
        return recipe
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise Problem(422, tr("无法核对部件 {id} 的材质和建模记录，请重新生成该部件", id=cid),
                      code="WORKFLOW_BAD_SELECTION") from exc


def tile_facts(parts):
    """Measure each distinct explicitly bound tile once, including earlier masters with other UV scales."""
    rows, seen = [], {}
    for cid, part in parts.items():
        if not part or part.get("backend") != "procedural" or not part.get("finishIds"):
            continue
        palette = (part.get("materials") or {}).get("palette") or {}
        layered = [key for key in part["finishIds"] if key in palette and
                   (palette[key][3].get("layers") or palette[key][3].get("micro"))]
        if not layered:
            continue
        recipe = read_recipe(cid, part, with_model=True)
        side = recipe.get("tileSize", 256)
        for key in layered:
            params = recipe["palette"][key]
            if params != palette[key]:
                raise Problem(422, tr("无法核对部件 {id} 的材质和建模记录，请重新生成该部件", id=cid),
                              code="WORKFLOW_BAD_SELECTION")
            identity = (key, side, recipe["density"], json.dumps(params, sort_keys=True))
            if identity not in seen:
                facts = solid_surfaces.tile_metrics(params, side, recipe["density"])
                seen[identity] = {"finish": key, "members": [], **facts}
                rows.append(seen[identity])
            seen[identity]["members"].append(cid)
    if not rows:
        return ""
    return ("\nCurrent finish source measurements before mip filtering, lighting and instance scaling. "
            "tileMM is one tile in local UV millimetres. Divide by absolute nonzero u or v for nominal period. "
            "tilePixels is the compiled side. Layers are evaluated at layerSamples per side before refinement. "
            "samplesPerPeriodUV lists nominal samples per U and V period for each layer in order, before warp "
            "(null for a zero frequency). "
            "normalTiltDegP50P95 is median and 95th percentile angular departure from a flat tangent normal "
            "in the compiled normal map. These do not measure similarity to the reference. "
            + json.dumps(rows, separators=(",", ":")) + "\n")


def finish_recipe(cid, part):
    """Read a verified build record and the finish IDs on its actual faces."""
    from . import module_lods

    recipe = read_recipe(cid, part, with_model=True)
    try:
        if part.get("backend") == "procedural" and part.get("finishIds"):
            used = set(solid_surfaces.bound_tiles(_load_glb(Path(part["glbPath"])).gltf, recipe, part["finishIds"]))
        else:
            used = {finish for shell in module_lods.detail_shells(recipe) for finish in shell.finishes}
        if recipe.get("purpose") != "highpoly" or not used or not isinstance(recipe.get("palette"), dict) or not used.issubset(recipe["palette"]):
            raise ValueError("material bindings")
    except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
        raise Problem(422, tr("无法核对部件 {id} 的材质和建模记录，请重新生成该部件", id=cid),
                      code="WORKFLOW_BAD_SELECTION") from exc
    return recipe, used


def bound_finishes(state):
    """The plan describes intent. A later edit can assign a cap, face or entire shell to another finish."""
    from .assemble import _active

    built = state.get("built") or {}
    return {cid: finish_recipe(cid, part)[1] for cid in _active(state)
            if (part := built.get(cid)) and (part.get("backend") == "procedural" or part.get("constructionPath"))}


def local_finishes(state, owners, chosen, changes, *, independent=False):
    """Split an explicit subset of a finish's owners. Whole-group edits retain their original ID."""
    bindings, paint = {}, {}
    palette = state["modulePlan"]["palette"]
    for old, entry in changes.items():
        key = old
        if independent or any(old in used for cid, used in owners.items() if cid not in chosen):
            seed = json.dumps([old, sorted(chosen), entry, int(state.get("reviewRound") or 0) + 1],
                              sort_keys=True, allow_nan=False, ensure_ascii=False)
            key = "local_" + hashlib.sha256(seed.encode()).hexdigest()[:32]
            if key in palette or key in paint:
                raise Problem(422, tr("任务参数无效"))
            for cid in chosen:
                if old in owners[cid]:
                    bindings.setdefault(cid, {})[old] = key
        paint[key] = entry
    return bindings, paint


def proposed_finishes(state):
    """The shared finishes the review would change, for a person to take: `entry` is what the answer sends back for one
    (formValues.palettePatch), `changes` what differs in it, `parts` what would be painted again."""
    patch = (state.get("verdict") or {}).get("palettePatch")
    if not patch:
        return []
    painted = bound_finishes(state)
    rows = [{"id": finish, "entry": patch[finish], "changes": changes,
             "parts": [{"id": cid, "label": state["components"][cid].get("label") or cid} for cid, used in painted.items() if finish in used]}
            for finish, changes in solid_surfaces.palette_changes(state["modulePlan"]["palette"], patch).items()]
    return [row for row in rows if row["parts"]]


def restore(state, form):
    """Restore exactly one component, keeping the current world-space plan and joints."""
    number, key = form.get("version"), form.get("componentId")
    versions = state.get("inspectionVersions") or []
    if set(form) != {"version", "componentId"} or type(number) is not int or not (1 <= number < len(versions)) or not isinstance(key, str):
        raise Problem(422, tr("任务参数无效"))
    source = versions[number - 1]["sources"].get(key)
    if not source or key not in state["order"]:
        raise Problem(422, tr("任务参数无效"))
    part = source["part"]
    if source["component"] != state["components"][key]:
        raise Problem(422, tr("无法恢复部件 {id}，文件或依赖已变化", id=key))
    if part.get("constructionPath") or part.get("backend") == "procedural":
        recipe, used = finish_recipe(key, part)
        palette = state["modulePlan"]["palette"]
        if any(palette.get(f) != recipe["palette"][f] for f in used):
            raise Problem(422, tr("无法恢复部件 {id}，文件或依赖已变化", id=key))
    elif not Path(part["glbPath"]).is_file() or file_digest(Path(part["glbPath"])) != part.get("sha256"):
        raise Problem(422, tr("无法恢复部件 {id}，文件或依赖已变化", id=key))
    round_no = int(state.get("reviewRound") or 0) + 1
    return {"built": {key: {**part, "review": {}, "accepted": True}}, "reviewRound": round_no,
            "personRound": round_no, "bestAssembly": {}, "rebuild": [], "buildFeedback": {}, "orbitReview": {}, "repaint": {},
            "assembly": {}, "verdict": {}, "interfaces": {}, "renders": {},
            "low": {}, "lowUV": {}, "baked": {}, "lods": {}, "qa": {}, "engine": {}, "package": {},
            "history": [{"node": "highpoly", "decision": "reposition", "restored": key, "version": number}]}


def delivery(ctx, state, folder, levels):
    owners = (state.get("assembly") or {}).get("owners") or {}
    if not (state.get("master") or {}).get("path"):
        return {"cameras": {}, "stages": {"master": _unavailable(ctx, "lod", ValueError("master.path"))}}
    files = [(key, Path(record["path"])) for key in ("master", "low", "lowUV")
             if (record := state.get(key)) and record.get("path")]
    files.extend((f"LOD{i}", path) for i, path in enumerate(levels))
    # Versions and deliverables share a lens whenever the archive is the reviewed assembly.
    original = next((v for v in state.get("inspectionVersions") or []
                     if v.get("sha256") and v["sha256"] == state["master"].get("sha256")), None)
    cameras = dict(original["cameras"]) if original else {}
    references, results = {}, {}
    for name, path in files:
        try:
            results[name] = snapshot(ctx, path, folder, name, owners, cameras, references=references)
        except (OSError, KeyError, IndexError, ValueError, TypeError, ArithmeticError, RuntimeError) as exc:
            ctx.check_cancelled()
            results[name] = _unavailable(ctx, "lod", exc)
            # Never compare to another stage in place of a missing master or predecessor.
            references = {view: (first, None) for view, (first, _) in references.items()}
    return {"cameras": cameras, "stages": results}
