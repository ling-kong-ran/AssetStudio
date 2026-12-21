"""Export editable native effects directly from the validated source, without reading a GLB."""

import base64
import math
import hashlib
import io
import json
import re
import zipfile
from copy import deepcopy

from . import vfx_atmosphere, vfx_art, vfx_design, vfx_flow, vfx_forms, vfx_volume
from .i18n import tr
from .publish import bridge_scripts
from .store import Problem


def editable(item):
    """Normalize only after the caller has checked the vault entitlement."""
    if item.get("previewOnly"):
        raise Problem(402, tr("请先解锁正式特效"))
    if (item.get("graph") or {}).get("design"):
        return item
    from . import vfx_export

    # The scene and asset envelopes may use different keys for the same authored graph.
    return {**item, "graph": vfx_export.design_of(item)}


def scene(item, target=None):
    """Engine data of an effect. Art layers become real meshes for the engines in
    vfx_art.MESH_ENGINES; elsewhere they stay quads. Nothing is baked into a fixed-camera
    picture any more: art layers are meshes, the ambient particles of fire and smoke are
    sprite layers the engine computes (vfx_atmosphere)."""
    graph = editable(item)["graph"]
    design = vfx_design.validate(graph)["design"]
    raw_color = str(item.get("color") or "").strip()
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", raw_color):
        raise Problem(422, tr("特效颜色需要六位 RGB"))
    color = bytes.fromhex(raw_color[1:])
    linear = [
        (v / 255 / 12.92 if v < 11 else ((v / 255 + 0.055) / 1.055) ** 2.4)
        for v in color
    ]
    volumes = vfx_volume.tracks(graph, linear, item.get("intensity", 1))
    # Volume layers, including those that never draw (vfx_volume.silent): no quads either.
    marched = {v["id"] for v in volumes} | set(vfx_volume.silent(graph))
    layers = []
    meshes = set()
    for part in vfx_design.sample(graph, linear):
        if part["id"] in marched:
            continue
        frames = part.pop("frames")
        index, layer = next(
            (i, l) for i, l in enumerate(graph["layers"]) if l["id"] == part["id"]
        )
        part.update(
            form=part["shape"],
            motion=layer["motion"],
            lift=round(0.015 + 0.009 * index, 4),
            # Authored order: the engines sort each layer's pieces in four slots of it
            # (aura, art meshes, quads/glow/ribbon, the grains and sparkles it adds).
            order=index,
        )
        # How the layer is drawn (core_daemon/vfx_forms.py): `facing` is the quads' vertex
        # mode (0 world-fixed, 1 axial with the end-on disc, 2 sprite keeping the in-plane
        # angle), `face` turns the layer about Y toward the camera, `shells` adds the depth
        # shells and centre glow. Ribbons carry their polylines: per point x, y, z and half
        # width (`lines`), points per polyline (`runs`), polylines per frame (`frameRuns`).
        # A trail is the instance's own path over the previous frames, so when the count
        # never changes the engine rebuilds it from `samples` (vfx_forms.trail on the
        # sampled positions) and the polylines stay out of the package.
        part["shells"] = part["kind"] == "upright"
        lines = part.pop("lines", None)
        part.pop("owners", None)
        if lines is not None and part["path"] == "trail":
            from .vfx_export import curve

            counts = curve(layer["nodes"][0], "count", 1, 0)[: len(frames)]
            if len(set(counts)) == 1:
                part["strip"] = vfx_forms.strip_name(layer, part["path"])
                lines = None
        if lines is not None:
            flat, runs, per = [], [], []
            for frame in lines:
                per.append(len(frame))
                for points, width in frame:
                    runs.append(len(points))
                    for (x, y, z), w in zip(points, width):
                        flat += [round(x, 4), round(y, 4), round(z, 4), round(w / 2, 5)]
            part.update(
                lines=flat,
                runs=runs,
                frameRuns=per,
                strip=vfx_forms.strip_name(layer, part["path"]),
            )
        if layer["motion"] == "advect":
            part["azimuth"] = [round(a, 6) for a in part["azimuth"]]
            if layer.get("emitter", {}).get("followStream"):
                part["followStream"] = layer["emitter"]["followStream"]
        if layer.get("impactResponse"):
            part["impactResponse"] = layer["impactResponse"]
        if (
            design.get("spatial")
            and design.get("surface") == "flow"
            and layer["motion"] in ("fall", "splash")
        ):
            from .vfx_export import curve

            counts = curve(layer["nodes"][0], "count", 1, 0)[: len(frames)]
            if design["loop"]:
                counts[-1] = counts[0]
            if len(set(counts)) == 1:
                counts = counts[:1]
            ground = {**layer, "motion": "splash", "shape": "wave"}
            part["landing"] = [
                round(v - (0.015 if axis == 1 else 0), 5)
                for n in counts
                for i in range(len(frames[0]))
                for axis, v in enumerate(
                    vfx_design.pose(
                        ground,
                        design["seed"],
                        i,
                        n,
                        0,
                        0,
                        0,
                        1,
                        0.015,
                        design["loop"],
                        design,
                    )[:3]
                    if i < n
                    else (0, 0.015, 0)
                )
            ]
        # Flat row-major arrays are readable by Unity JsonUtility and Godot.
        part.update(
            count=len(frames[0]),
            samples=[round(val, 5) for frame in frames for row in frame for val in row],
        )
        part["opacity"] = min(1.0, part["opacity"] * item.get("intensity", 1))
        if "alpha" in part:
            part["alpha"] = [
                round(min(1.0, a * item.get("intensity", 1)), 5) for a in part["alpha"]
            ]
        layers.append(part)
        if "art" in part and target in vfx_art.MESH_ENGINES:
            from .vfx_export import curve

            sizes = curve(layer["nodes"][0], "size", 1, 0)[: len(frames)]
            # Unreal's plugin reads explicit samples and polylines for the particle sets.
            layers.extend(_art_mesh(part, layer, graph, design, frames, linear, meshes, sizes, derive=target != "unreal"))
        else:
            part.pop("art", None)
            part.pop("phases", None)
        if "atmosphere" in part:
            atmo = {key: part.pop(key) for key in list(part) if key.startswith("atmo")}
            if target in vfx_art.MESH_ENGINES:
                # The ambient particles take the layer's tone, as its own quads would.
                tint = vfx_design.tone_color(layer.get("tone", "base"), layer.get("tint", linear))
                layers.append(_atmosphere_layer(part, atmo, tint, derive=target != "unreal"))
    if meshes:
        # Shared geometry of the art meshes (core_daemon/vfx_art.py), welded and indexed:
        # little-endian float32 positions, uvs, details and int32 indices, base64.
        data_meshes = {}
        for name in sorted(meshes):
            positions, uvs, details, indices = vfx_art.geometry(name)
            data_meshes[name] = {
                "positions": _b64(positions, "f"),
                "uvs": _b64(uvs, "f"),
                "details": _b64(details, "f"),
                "indices": _b64(indices, "i"),
            }
    # Layer placement (vfx_design.PLACE): everything an authored layer draws, its art and
    # ambient particles and its volume boxes, is turned and lifted as one: `place` is the
    # quaternion x, y, z, w (design axes) and the lift in design radii.
    places = {
        l["id"]: [round(v, 6) for v in vfx_design.place_quaternion(l["place"])] + [l["place"].get("lift", 0)]
        for l in graph["layers"]
        if "place" in l
    }
    for entry in layers + volumes:
        source = entry.get("artOf", entry["id"])
        if source in places:
            entry["place"] = places[source]
    if not volumes and (not layers or not any(l["opacity"] for l in layers)):
        raise Problem(422, tr("没有可导出的可见组件"))
    data = {
        **design,
        "radius": design["radius"] * item.get("scale", 1),
        "layers": layers,
        "shellOffsets": [k for k, _ in vfx_forms.SHELLS],
        "shellFades": [f for _, f in vfx_forms.SHELLS],
        "shellStep": vfx_forms.SHELL_STEP,
        "glowScale": vfx_forms.GLOW_SCALE,
        "glowOpacity": vfx_forms.GLOW_OPACITY,
        "trailFrames": vfx_forms.TRAIL_FRAMES,
        "trailGap": vfx_forms.TRAIL_GAP,
    }
    if volumes:
        # Volume layers are ray-marched in the engine, never baked into cards or sheets.
        data["volumes"] = volumes
    if meshes:
        data["meshes"] = data_meshes
        data["materialFeatures"] = len(vfx_art.materials()["features"])
        data["materials"] = {
            name: dict(entry["settings"], field=entry["field"], weights=_material_weights(entry))
            for name, entry in vfx_art.materials()["passes"].items()
            if any(name == p["material"] for l in layers for p in l.get("mesh", []))
        }
        if target == "unity":
            _unity_tables(data)
    return data


def _unity_tables(data):
    """Unity's JsonUtility reads arrays of fixed records, not maps or nested lists: the
    meshes and materials become lists with every setting present, the throat shells
    two flat lists."""
    data["effectMeshes"] = [dict(name=name, **mesh) for name, mesh in data.pop("meshes").items()]
    data["effectMaterials"] = [
        dict(vfx_art.settings(name), name=name, field=entry["field"], weights=entry["weights"])
        for name, entry in data.pop("materials").items()
    ]
    for layer in data["layers"]:
        for entry in layer.get("mesh", []):
            shells = entry.pop("shells", [])
            entry["shellSteps"] = [k for k, _ in shells]
            entry["shellFades"] = [f for _, f in shells]


def _b64(values, kind):
    import struct

    return base64.b64encode(struct.pack("<" + kind * len(values), *values)).decode()


def _material_weights(entry):
    """Region weights packed as the shaders read them: per region the six feature
    vectors padded to whole vec4s, then (p2, l2, l3, d1) and (p1, l1, a1, 0); 4 regions."""
    features = len(vfx_art.materials()["features"])
    chunks = -(-features // 4)
    out = []
    for region in range(4):
        w = entry["regions"].get(str(region), entry["regions"]["0"])
        for m in range(6):
            v = w[m * features:(m + 1) * features] + [0] * (chunks * 4 - features)
            out += v
        p2, l2, l3, d1, p1, l1 = w[6 * features:6 * features + 6]
        a1 = w[6 * features + 6] if len(w) > 6 * features + 6 else 0
        out += [p2, l2, l3, d1, p1, l1, a1, 0]
    return [round(v, 6) for v in out]


def _atmosphere_layer(part, atmo, linear, derive=True):
    """Ambient particles of a fire or smoke design (embers, sparks, flash, dust) as an
    ordinary layer of streaks along their travel (`facing` 1, each turned by `azimuth`),
    with an opacity (`fades`) and heat (`hots`) per particle mixing `color` (cool) and
    `hotColor`. Godot and Unity compute the particles from the formula
    (core_daemon/vfx_atmosphere.py, src/vfxAtmosphereParticles.ts) and the per-frame
    clock, time since the hit, size and count; Unreal gets the rows. The authored layer's
    own quads are not drawn, as in the workshop."""
    role = atmo["atmosphere"]
    tint = list(linear)
    if role == "dust":
        cool, hot = [0.114, 0.084, 0.069], [t * 0.8 for t in tint]
    else:
        cool, hot = [t * t for t in tint], [t + k for t, k in zip(tint, (0.42, 0.18, 0.047))]
        if role == "flash":
            cool = hot = [t + 0.35 for t in hot]
    picture = "art_atmo_" + ("dust" if role == "dust" else "flash" if role == "flash" else "dot")
    per = vfx_atmosphere.PER[role]
    count = min(256, max(atmo["atmoCount"]) * per)
    out = dict(
        id=part["id"] + "_" + role, shape=picture, form=picture, artOf=part["id"], order=part["order"], kind="streak", facing=1, face=False, shells=False, vertical=True,
        layout="center", motion=part["motion"], lift=part["lift"], opacity=part["opacity"],
        color=[round(v, 6) for v in cool], hotColor=[round(v, 6) for v in hot], tint=[round(v, 6) for v in hot],
        additive=role != "dust", count=count,
        **({"alpha": part["alpha"]} if "alpha" in part else {}),
    )
    if derive:
        out.update(samples=[], derive="atmosphere", role=role, seed=atmo["atmoSeed"],
                   clock=[round(v, 6) for v in atmo["atmoClock"]], age=[round(v, 6) for v in atmo["atmoAge"]],
                   size=[round(v, 6) for v in atmo["atmoSize"]], counts=atmo["atmoCount"])
    else:
        rows = vfx_atmosphere.rows(role, atmo["atmoSeed"], atmo["atmoClock"], atmo["atmoAge"], atmo["atmoSize"],
                                   atmo["atmoCount"], count)
        out.update(samples=[round(v, 5) for r in rows["samples"] for v in r],
                   azimuth=[round(v, 5) for v in rows["azimuth"]], fades=[round(v, 4) for v in rows["fades"]],
                   hots=[round(v, 4) for v in rows["hots"]])
    # The workshop hides the authored layer entirely (quads, glow and ribbon).
    part["quads"] = False
    part["shells"] = False
    part.pop("cells", None)
    return out


def _art_clock(design, frames):
    """Hit pulse and closing fade per frame (vfxArt.update)."""
    total = design["frames"]
    event = design.get("event", 0)
    pulses, fades = [], []
    for f in range(frames):
        j = f % total if design["loop"] else min(f, total)
        since = (j - event + total) % total if design["loop"] else j - event
        duration = total * 0.52 if design["loop"] else min(total * 0.52, total - event)
        pulses.append(1.0 if "event" not in design or since < 0 else min(1.0, since / max(duration, 1e-9)))
        t = j / total
        x = min(1.0, max(0.0, (t - 0.77) / 0.23))
        fades.append(0.0 if design["loop"] else x * x * (3 - 2 * x))
    return pulses, fades


def _art_mesh(part, layer, graph, design, frames, linear, meshes, sizes, derive=True):
    """An art layer drawn as real meshes (docs/VFX_EFFECT_MATERIAL.md): per surface pass
    the geometry name, the material and per-frame instance transforms (x, y, z,
    quaternion x, y, z, w, scale x, y, z in design radii). The layer's quads are not
    drawn (a standing layer keeps its glow). Particle passes (grains, sparkles, dust,
    debris trails) become sprite or ribbon layers drawn by the ordinary forms."""
    role = part.pop("art")
    phases = part.pop("phases")
    # Sprite layers are posed flat (vfxDesign: only non-sprite upright layers stand up).
    vertical = part.get("vertical", False) and part.get("kind") != "sprite"
    paint = list(part["color"])
    if layer.get("tone") == "light":
        # vfxArt: a light layer's paint leans toward the design colour.
        paint = [p + (c - p) * 0.66 for p, c in zip(paint, linear)]
    deep_k = [a + (b - a) * min(1.0, max(0.0, paint[2] * 2)) for a, b in zip((0.59, 0.46, 0.43), (0.23, 0.32, 1.0))]
    deep = [p * k for p, k in zip(paint, deep_k)]
    count = len(frames[0])
    pulses, fades = _art_clock(design, len(frames))
    transforms_per_pass = {}

    def transforms(name):
        if name not in transforms_per_pass:
            rows = []
            for f, frame in enumerate(frames):
                for i, sample in enumerate(frame):
                    # The quad's turn about world Y (travel azimuth or volumetric fan, src/vfxDesign.ts).
                    direction = vfx_art.direction_of(part, f, i, count)
                    rows.append(vfx_art.instance(name, design, i, sample, vertical, size=sizes[f], phase=phases[f],
                                                 direction=direction))
            transforms_per_pass[name] = rows
        return transforms_per_pass[name]

    passes = []
    surfaces, particles = vfx_art.MESH_ROLES[role]
    for name in surfaces:
        geometry = name
        pieces = count
        if name == "plates":
            # One geodesic shell; its frequency follows the piece count (vfxArt).
            geometry = f"plates{max(1, math.floor(math.sqrt(count * 0.5) + 0.5))}"
            pieces = 1
        rows = transforms(name)
        entry = dict(
            name=name,
            material=name,
            geometry=geometry,
            pieces=pieces,
            transforms=[round(v, 5) for f in range(len(frames)) for position, q, scale in rows[f * count:f * count + pieces]
                        for v in (*position, *q, *scale)],
        )
        if name in ("aura", "air", "horizon"):
            # Drawn just before the layer's other pieces (renderOrder - 0.1 in vfxArt).
            entry["order"] = -1
        if name == "throat" and layer.get("motion") == "front":
            # Same depth shells as the workshop's throat (src/vfxArt.ts).
            entry["shells"] = [[k, f] for k, f in vfx_art.SHELLS]
        passes.append(entry)
        meshes.add(geometry)
    if passes:
        part.update(mesh=passes, quads=False)
    part.update(paint=[round(v, 6) for v in paint], phase=[round(v, 5) for v in phases],
                pulse=[round(v, 4) for v in pulses], fade=[round(v, 4) for v in fades])
    extra = []
    base = dict(artOf=part["id"], order=part["order"], opacity=part["opacity"], layout="center", vertical=False, face=False, shells=False,
                motion=part["motion"], lift=part["lift"], **({"alpha": part["alpha"]} if "alpha" in part else {}))
    mix = lambda a, b, k: [round(x + (y - x) * k, 6) for x, y in zip(a, b)]  # noqa: E731
    for name in particles:
        if name == "orbit":
            if not vfx_art.motes_visible(graph):
                continue
            colour, picture = mix(paint, (1, 1, 1), 0.64), "mote"
            if derive:
                # The engine computes the grains from the gate's transforms and clock
                # (vfx_art.mote_rows, the same formula as src/vfxArt/particles.ts).
                extra.append(dict(base, id=part["id"] + "_mote", shape="art_mote", form="art_mote", kind="sprite",
                                  facing=2, color=colour, count=vfx_art.MOTES * count,
                                  derive="motes", source=part["id"], samples=[]))
                continue
            rows = [vfx_art.mote_rows(phases[f], transforms("gate")[f * count:(f + 1) * count]) for f in range(len(frames))]
        elif name in ("star", "dust"):
            rows = []
            for f in range(len(frames)):
                sprites = vfx_art.piece_sprites(name, transforms(name)[f * count:(f + 1) * count], phases[f], design["seed"])
                # Engines have no per-sprite opacity: a sparkle's flicker scales its size.
                rows.append([(x, y, z, 0.0, w * math.sqrt(a), h * math.sqrt(a)) for x, y, z, w, h, a in sprites])
            colour = mix(paint, (1, 1, 1), 0.35) if name == "star" else mix(paint, deep, 0.5)
            picture = name
        else:  # trail: a ribbon per tumbling piece
            # The engine draws the polylines of vfx_art.debris_trail (same as the workshop)
            # from each piece's centre and size per frame: x, y, z, scale x.
            trail = dict(base, id=part["id"] + "_trail", shape="art_trail", form="art_trail", kind="ribbon",
                         facing=0, path="trail", strip="art_trail", white=0, color=mix(paint, deep, 0.5),
                         opacity=round(part["opacity"] * 0.34, 5), count=count,
                         **({"alpha": [round(a * 0.34, 5) for a in part["alpha"]]} if "alpha" in part else {}))
            if derive:
                pieces = [round(v, 5) for position, _q, scale in transforms("trail") for v in (*position, scale[0])]
                trail.update(samples=[], derive="trail", pieces=pieces, designRadius=design["radius"])
            else:
                flat, runs, per = [], [], []
                for f in range(len(frames)):
                    lines = [vfx_art.debris_trail(t, i, design["seed"], design["radius"])
                             for i, t in enumerate(transforms("trail")[f * count:(f + 1) * count])]
                    per.append(len(lines))
                    for points, width in lines:
                        runs.append(len(points))
                        for (x, y, z), w in zip(points, width):
                            flat += [round(x, 4), round(y, 4), round(z, 4), round(w / 2, 5)]
                trail.update(samples=[0.0] * (6 * count * len(frames)), lines=flat, runs=runs, frameRuns=per)
            extra.append(trail)
            continue
        layer_out = dict(base, id=part["id"] + "_" + picture, shape="art_" + picture, form="art_" + picture,
                         kind="sprite", facing=2, color=colour, count=len(rows[0]),
                         samples=[round(v, 4) for frame in rows for row in frame for v in row])
        extra.append(layer_out)
    if not passes:
        # Only particles (sparkles, dust): the layer itself is drawn by its sprite layer.
        part["quads"] = False
    # Its quads are not drawn: no colour atlas (the plain picture stays for the material).
    # Unreal keeps it for the legacy Niagara flipbooks, which draw the layer's quads.
    if derive:
        part.pop("cells", None)
    return extra


def _volume_payload(item, data, volumes):
    # The workshop draws every layer in authored order. Players re-rank the card
    # layers to 2 * index and volumes to 2 * order + 1, so both interleave the same way.
    cards = [l["order"] for l in data["layers"]]
    tracks = dict(frames=data["frames"], loop=data["loop"], cards=cards, layers=volumes)
    return json.dumps(tracks, separators=(",", ":"), allow_nan=False)


def package(item, target, *, licence: str = "non-commercial", licence_until: str | None = None, account_code: str | None = None, perpetual_after_months: int = 12):
    from .licence_mark import manifest_fields, normalize_licence, report_line

    mark = normalize_licence(licence)
    fields = manifest_fields(mark, licence_until, account_code=account_code)
    item = editable(item)
    if item["graph"].get("materialAtlas") and target in ("godot", "unity", "unreal"):
        from . import vfx_surface_native
        return vfx_surface_native.package(item, target, fields, mark, licence_until, perpetual_after_months)
    data = scene(item, target)
    data.update(fields)
    volumes = data.pop("volumes", [])
    gases = sorted({v["gas"] for v in volumes})
    counts = "/".join(str(n) for n in sorted({v["gasFrames"] for v in volumes}))
    original = deepcopy(data) if target == "unreal" else None
    buf = io.BytesIO()
    source = json.dumps(
        item, ensure_ascii=False, sort_keys=True, allow_nan=False
    ).encode("utf8")
    digest = hashlib.sha256(source)
    maps = {}
    ident = "FX_" + digest.hexdigest()[:12]
    for layer in data["layers"]:
        if layer.get("columns") or target == "unreal":
            continue
        custom = layer.get("texture")
        if (layer.get("strip") or "").startswith("art_"):
            # A debris trail: its strip picture (public/vfx/art).
            maps[layer["strip"]] = (vfx_art.ROOT / (layer["strip"][4:] + ".png")).read_bytes()
        elif layer.get("strip"):
            maps[layer["strip"]] = vfx_forms.strip_png(layer["strip"][6:])
        elif "lines" in layer and custom:
            # A custom picture is drawn along the ribbon, as in the workshop.
            layer["strip"] = layer["id"]
        if layer.get("shells"):
            maps["glow"] = base64.b64decode(vfx_design.textures()["glow"].split(",")[1])
        for mesh in layer.get("mesh", []):
            # The packed noise field of the effect material (public/vfx/art).
            field = "art_" + vfx_art.materials()["passes"][mesh["material"]]["field"]
            maps[field] = (vfx_art.ROOT / (field[4:] + ".png")).read_bytes()
        if layer["shape"].startswith("art_"):
            # Grains, sparkles, dust: their sprite picture (public/vfx/art).
            maps[layer["shape"]] = (vfx_art.ROOT / (layer["shape"][4:] + ".png")).read_bytes()
            continue
        if "cells" in layer:
            pixels = vfx_flow.atlas(layer["shape"], tuple(layer["color"]))
            # Ribbons and the glow keep the layer colour; the atlas already holds it.
            layer["tint"] = layer["color"]
            layer["shape"] = layer["id"] + "_flow"
            maps[layer["shape"]] = pixels
            layer["color"] = [1, 1, 1]
            layer.pop("texture", None)
            continue
        if custom:
            layer["shape"] = layer["id"]
        url = custom or vfx_design.textures()[layer["shape"]]
        maps[layer["shape"]] = base64.b64decode(url.split(",")[1])
        layer.pop("texture", None)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    template = bridge_scripts() / "vfx"
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as out:
        out.writestr(
            f"{ident}/manifest.json",
            json.dumps({"schemaVersion": 1, "id": ident, "target": target, **fields}, indent=2),
        )
        out.writestr(f"{ident}/source.json", source)
        sprites = sorted(maps)
        for shape in sprites:
            out.writestr(
                f"{ident}/{shape}.png",
                maps[shape],
            )
        if target == "godot":
            refs = [
                f'[ext_resource type="Texture2D" path="./{s}.png" id="{s}"]'
                for s in sprites
            ]
            icons = ", ".join(f'"{s}": ExtResource("{s}")' for s in sprites)
            if volumes:
                refs += [
                    '[ext_resource type="Script" path="./volume.gd" id="volume"]',
                    '[ext_resource type="Shader" path="./volume.gdshader" id="march"]',
                ] + [
                    f'[ext_resource type="Image" path="./volume_{g}.png" id="volume_{g}"]'
                    for g in gases
                ]
            text = (
                '[gd_scene format=3]\n[ext_resource type="Script" path="./effect.gd" id="logic"]\n'
                + "\n".join(refs)
                + '\n[node name="StudioEffect" type="Node3D"]\nscript = ExtResource("logic")\n'
                + f"radius = {data['radius']}\nsprites = {{{icons}}}\n"
            )
            if volumes:
                fields = ", ".join(f'"{g}": ExtResource("volume_{g}")' for g in gases)
                text += (
                    '\n[node name="Volume" type="Node3D" parent="."]\nscript = ExtResource("volume")\n'
                    + f'shader = ExtResource("march")\ngas = {{{fields}}}\n'
                )
                for g in gases:
                    # A plain Image import is lossless and never uploads a 2D texture.
                    out.writestr(f"{ident}/volume_{g}.png", vfx_volume.gas_png(g))
                    out.writestr(
                        f"{ident}/volume_{g}.png.import",
                        '[remap]\n\nimporter="image"\ntype="Image"\n\n[params]\n\n',
                    )
                out.write(template / "volume.gdshader", f"{ident}/volume.gdshader")
                out.writestr(
                    f"{ident}/volume.gd",
                    (template / "volume.gd")
                    .read_text(encoding="utf8")
                    .replace("__VOLUMES__", _volume_payload(item, data, volumes)),
                )
            out.writestr(f"{ident}/Effect.tscn", text)
            code = (
                (template / "effect.gd")
                .read_text(encoding="utf8")
                .replace("__SAMPLES__", payload)
            )
            out.writestr(f"{ident}/effect.gd", code)
            help_text = tr("Godot 4 · 复制整个 FX 目录到项目，实例化 Effect.tscn。调用 trigger() 重新触发，兼容 play()。attach_to(target, socket) 可挂到节点、相对路径或 Skeleton3D 的骨骼。")
        elif target == "unity":
            out.writestr(f"{ident}/motion.json", payload)
            shader = (template / "Flow.shader").read_text(encoding="utf8")
            out.writestr(f"{ident}/Flow.shader", shader.replace("StudioEffect", ident))
            code = (
                (template / "StudioEffect.cs")
                .read_text(encoding="utf8")
                .replace("StudioEffect", ident)
            )
            out.writestr(f"{ident}/{ident}.cs", code)
            if data.get("effectMaterials"):
                # The effect material of the art meshes (docs/VFX_EFFECT_MATERIAL.md).
                features = data["materialFeatures"]
                out.writestr(
                    f"{ident}/Effect.shader",
                    (template / "Effect.shader").read_text(encoding="utf8")
                    .replace("StudioEffect", ident)
                    .replace("#define FEATURES 34", f"#define FEATURES {features}")
                    .replace("#define CHUNKS 9", f"#define CHUNKS {-(-features // 4)}"),
                )
            help_text = tr("Unity 6 · 将 {ident} 文件夹复制到 Assets 中。编译后选择 Tools > AssetStudio > Build {ident}。拖入预制体，调用 Trigger() 重新触发，兼容 Play()。AttachTo(target, socket) 可传入骨骼 Transform 或指定相对路径。保留 Flow.shader，支持内置管线和 URP。", ident=ident)
            if volumes:
                out.writestr(f"{ident}/volume.json", _volume_payload(item, data, volumes))
                out.writestr(
                    f"{ident}/Volume.shader",
                    (template / "Volume.shader").read_text(encoding="utf8").replace("StudioEffect", ident),
                )
                out.write(template / "VolumeMarch.hlsl", f"{ident}/VolumeMarch.hlsl")
                out.writestr(
                    f"{ident}/{ident}Volume.cs",
                    (template / "StudioVolume.cs")
                    .read_text(encoding="utf8")
                    .replace("StudioVolume", ident + "Volume")
                    .replace("StudioEffect", ident),
                )
                for g in gases:
                    # .bytes keeps Unity's texture importer away from the lossless grid.
                    out.writestr(f"{ident}/volume_{g}.bytes", vfx_volume.gas_png(g))
                help_text = tr("Unity 6 · 将 {ident} 文件夹复制到 Assets 中。编译后选择 Tools > AssetStudio > Build {ident} with volume（含体积图层，会在 Volume 目录生成 {counts} 帧三维纹理）。拖入预制体，调用 Trigger() 重新触发，兼容 Play()。AttachTo(target, socket) 可传入骨骼 Transform 或指定相对路径。保留 Flow.shader，支持内置管线和 URP。", ident=ident, counts=counts)
        elif target == "unreal":
            from .vfx_unreal import write_package

            help_text = write_package(
                out,
                ident,
                data,
                template,
                original=original,
                volumes=volumes,
                payload=_volume_payload(item, data, volumes) if volumes else None,
            )
        else:
            raise Problem(422, tr("未知引擎"))
        if target != "unreal":
            help_text += "\n" + tr("每个实例可分别设置 radius（米）、speed（倍率）、duration（秒，0 沿用设计时长）、tint（颜色乘数）、intensity（透明度乘数）。轨迹按 30 Hz 采样后回放。")
        if volumes and target != "unreal":
            names = "、".join(v["id"] for v in volumes)
            if target == "godot":
                help_text += "\n" + tr("火焰和烟雾图层（{names}）导出为三维体积，不是面片：每个图层在若干盒体内逐像素步进，采样 {counts} 帧气体数据（温度、烟尘、预烘焙阴影），从任何机位看都是立体的，与工坊同一算法。受光方向和颜色取场景主方向光（可在 Volume 上指定 key light），没有方向光时沿用工坊的默认光。depth clip 默认开启，体积遇到不透明物体会在交界处自然变淡，不会画到物体前面。quality 调整步进数，1 与工坊一致，0.5 约省一半像素开销。volume_*.png 随包附带 .import，按 Image 无损导入，请勿改成纹理或开启压缩。", names=names, counts=counts)
            else:
                help_text += "\n" + tr("火焰和烟雾图层（{names}）导出为三维体积，不是面片：每个图层在若干盒体内逐像素步进，采样 {counts} 帧气体数据（温度、烟尘、预烘焙阴影），从任何机位看都是立体的，与工坊同一算法。受光方向和颜色取场景主方向光（可在 Volume 上指定 key light），没有方向光时沿用工坊的默认光。depth clip 默认开启，体积遇到不透明物体会在交界处自然变淡，不会画到物体前面。quality 调整步进数，1 与工坊一致，0.5 约省一半像素开销。内置管线会自动为摄像机打开深度纹理；URP 请在管线资源中勾选 Depth Texture，否则不做深度裁切。", names=names, counts=counts)
        if (
            target != "unreal"
            and data.get("spatial")
            and data.get("surface") == "flow"
            and any(l["motion"] in ("stream", "fall") for l in data["layers"])
        ):
            help_text += "\n" + tr("为实际场景中的物体添加 3D 碰撞体。通过场景碰撞开关及碰撞层掩码排除自身。")
        out.writestr(
            "README.txt",
            help_text
            + "\n"
            + tr("资源以局部坐标导出，保留半径、尺寸、强度、时间曲线，场景位置、朝向和触发时刻由游戏控制。源图层见 source.json。")
            + "\n"
            + report_line(mark, licence_until, perpetual_after_months=perpetual_after_months)
            + "\n",
        )
    return buf.getvalue()
