"""Native playback of material-atlas graphs in a local coordinate frame.

The vertex animation comes from the same buffers used for viewport drawing.
The material program is shared, not reconstructed from the legacy shape name.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import struct
import zipfile

import numpy as np
from PIL import Image

from . import vfx_materials, vfx_mesh_tracks
from .i18n import tr
from .licence_mark import report_line
from .publish import bridge_scripts
from .store import Problem
from .vfx_textures import decode_image_base64

SECONDARY_MODES = frozenset({"vapor", "wake", "draw", "crystal", "light"})
PRIMARY_MODES = frozenset(
    {"apparition", "cut", "fault", "seal", "print", "crest", "wall", "jet", "surge", "coil", "bolt"}
)


def _lod_tier(part: dict) -> int:
    """Data-driven structural LOD tier from authored medium.mode and explicit bind only."""
    medium = part.get("medium") or {}
    mode = medium.get("mode", "")
    if mode in vfx_materials.PARTICLES:
        return 2
    if mode in SECONDARY_MODES or ("bind" in medium and mode not in PRIMARY_MODES):
        return 1
    return 0


def _track(part, track, color):
    n = len(track.uv)
    lo, hi = min(track.frames), max(track.frames)
    # A frame occupies one or more complete rows, never a partial row of
    # another frame. RGBA16F preserves subpixel precision at meter scale.
    rows = math.ceil(n / 4096)
    w = math.ceil(n / rows)
    h = rows * (hi - lo + 1)
    if h > 8192 or w * h > vfx_mesh_tracks.MAX_SAMPLES:
        raise Problem(413, tr("特效网格动画超出容量，请减少粒子数量或缩短时长"))
    pos = np.zeros((hi - lo + 1, rows * w, 4), dtype="<f2")
    state = np.zeros_like(pos)
    for frame, sample in track.frames.items():
        size = len(sample.positions)
        if not size or size > n:
            raise ValueError(tr("特效网格数据无效"))
        pos[frame - lo, :size, :3] = sample.positions
        pos[frame - lo, :size, 3] = sample.opacity
        state[frame - lo, :size] = sample.state
    if not np.isfinite(pos).all() or not np.isfinite(state).all():
        raise ValueError(tr("特效网格数据无效"))
    buffer = b"".join(
        (
            track.uv.astype("<f4").tobytes(),
            track.indices.astype("<u4").tobytes(),
            pos.tobytes(),
            state.tobytes(),
        )
    )
    hue = vfx_mesh_tracks.linear(part.get("tint") or color)
    mode = part["medium"]["mode"]
    curve = part["medium"].get("flowPath")
    cue = part["medium"].get("gesture")
    edge = part["medium"].get("edge")
    accent_color = [*vfx_mesh_tracks.linear(edge), 1] if edge else [1, 1, 1, 0]

    def joint(i, keys):
        pair = part["medium"].get("joints")
        if not pair:
            return [0]*4
        return [pair[i][k] for k in keys]

    def accent(key):
        if not cue:
            return [.5, .5, .1, .1]
        spot = cue[key]
        return [spot["u"], 1 - spot["v"], spot["rx"], spot["ry"]]

    info = {
        "impulseA": joint(0, ("dx","dy","depth","gain")),
        "impulseB": joint(1, ("dx","dy","depth","gain")),
        "clockA": joint(0, ("peak","attack","relax","release")),
        "clockB": joint(1, ("peak","attack","relax","release")),
        "pulseCurve": [curve["u0"], 1-curve["v0"], curve["u1"], 1-curve["v1"]] if curve else [0]*4,
        "pulseTarget": [curve["u2"], 1-curve["v2"], curve["mirror"], curve["relief"]] if curve else [0]*4,
        "pulseAction": [curve[k] for k in ("onset","duration","radius","power")] if curve else [0,1,0,0],
        "glaze": [part["medium"].get("glaze", {}).get(k, 0) for k in ("shadow", "focus", "sweep", "hold")],
        "leadAccent": accent("a"),
        "echoAccent": accent("b"),
        "accentColor": [*vfx_mesh_tracks.linear(cue["color"]), cue["pulse"]] if cue else accent_color,
        "gesture": [cue[k] for k in ("opening", "exposure", "erosion", "linger")] if cue else [.86, 1, .65, .65],
        "id": part["id"],
        "mode": track.mode,
        "order": int(track.order),
        "lodTier": _lod_tier(part),
        "rig": vfx_materials.RIGS.index(part["medium"]["rig"]) if mode == "apparition" else 0,
        "drawIn": 1 if mode == "draw" else 2 if mode in {"cut", "wake"} else 0,
        "hue": hue,
        "luminous": min(1.0, sum(hue)),
        "start": lo,
        "end": hi,
        "vertices": n,
        "indices": track.indices.size,
        "rows": rows,
        "w": w,
        "h": h,
    }
    return info, buffer


def _animation(item):
    graph = item["graph"]
    d = graph["design"]
    color = str(item.get("color") or "").strip()
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise Problem(422, tr("特效颜色需要六位 RGB"))
    tracks = vfx_mesh_tracks.read(graph, color)
    atlas = graph["materialAtlas"]
    features = atlas.get("features", {})
    sources = {p["id"]: p.get("medium", {}) for p in graph["layers"] if p.get("visible")}
    radius = float(d["radius"]) * float(item.get("scale", 1.0))
    data = {
        "frames": d["frames"],
        "radius": radius,
        "intensity": float(item.get("intensity", 1)),
        "looped": int(d["loop"]),
        "event": d.get("event", -1),
        "thickness": atlas.get("thickness", ""),
        "angle": float(features.get("angle", 0)),
        "elongation": float(features.get("elongation", 0)),
        "ember": vfx_mesh_tracks.linear(color),
        "layers": [],
    }
    bins = []
    pixels = 0
    for track in tracks:
        part = graph["layers"][track.index]
        spec, buffer = _track(part, track, color)
        medium = part.get("medium") or {}
        parent = sources.get(medium.get("bind", {}).get("source"), {})
        owner = medium if medium.get("mode") == "apparition" else parent
        ghost = owner if owner.get("mode") == "apparition" else {}
        base = 4 if "rhythm" in ghost else 2
        spec["shaped"] = base + ghost["wake"]["reflect"] if "wake" in ghost else int(bool(ghost))
        spec["stageLight"] = [ghost.get("staging", {}).get(k, 0) for k in ("sustain", "rim", "imprint", "swirl")]
        spec["elasticPose"] = [ghost.get("follow", {}).get(k, 0) for k in ("axis", "delay", "sweep", "roll")]
        spec["bodyProfile"] = [ghost.get("profile", {}).get(k, 0) for k in ("body", "tip", "rake", "updraft")]
        pixels += spec["w"] * spec["h"]
        if pixels > vfx_mesh_tracks.MAX_SAMPLES * 1.5:
            raise Problem(413, tr("特效网格动画超出容量，请减少粒子数量或缩短时长"))
        bins.append(buffer)
        data["layers"].append(spec)
    # Guarantee no effect becomes completely invisible at Low quality.
    if data["layers"] and not any(layer["lodTier"] == 0 for layer in data["layers"]):
        floor_tier = min(layer["lodTier"] for layer in data["layers"])
        for layer in data["layers"]:
            if layer["lodTier"] == floor_tier:
                layer["lodTier"] = 0
    return data, bins, decode_image_base64(atlas["url"])


def _program():
    source = (
        (bridge_scripts() / "vfx" / "Surface.glsl")
        .read_text(encoding="utf8")
        .split("uniform int mode;", 1)[1]
    )
    return source.replace("#include <colorspace_fragment>", "").strip()


def _state(mode):
    return (
        "add" if mode in {2, 4, 7, 8} else "mix",
        "back" if mode in {3, 10} else "disabled",
        "always" if mode in {0, 5, 6, 9, 11, 12, 13} else "never",
    )


def godot_shader(mode):
    shader = (bridge_scripts() / "vfx" / "Surface.gdshader").read_text(encoding="utf8")
    blend, cull, depth = _state(mode)
    prefix = """
vec3 sample_at(vec2 point, float lod) {
    return textureLod(atlas,vec2(point.x,1.0-point.y),lod).rgb;
}
vec3 sample_filtered(vec2 point) {
    return texture(atlas,vec2(point.x,1.0-point.y)).rgb;
}
"""
    shared = _program().replace("void main()", "void fragment()")
    shared = shared.replace("gl_FragColor=vec4(color,a);", "ALBEDO=color*output_tint.rgb; ALPHA=a*output_tint.a;")
    shared = shared.replace(
        "mat2(groundAxis.x,groundAxis.y,-groundAxis.y,groundAxis.x)*p",
        "vec2(dot(p,vec2(groundAxis.x,-groundAxis.y)),dot(p,groundAxis.yx))",
    )
    shared = re.sub(r"textureLod\(atlas,(.*?)\)\.rgb", r"sample_at(\1)", shared)
    shared = re.sub(r"texture2D\(atlas,(.*?)\)\.rgb", r"sample_filtered(\1)", shared)
    shared = re.sub(r"(?<![a-zA-Z0-9_])\.(\d+)", r"0.\1", shared)
    shared = re.sub(r"(\d+)\.(?![a-zA-Z0-9_])", r"\1.0", shared)
    shared = re.sub(r"\bnoise\(", "noise_field(", shared)
    shared = shared.replace("vec2(1,0)", "vec2(1.0,0.0)").replace("vec2(0,1)", "vec2(0.0,1.0)")
    return (
        shader.replace("__BLEND__", "blend_" + blend)
        .replace("__CULL__", "cull_" + cull)
        .replace("__DEPTH__", "depth_draw_" + depth)
        .replace("__FRAGMENT__", prefix + shared)
    )


def _write_godot(out, ident, data, bins):
    shaders, tracks = [], []
    variants = {}
    for layer, stream in zip(data["layers"], bins, strict=True):
        filename = f"{layer['id']}.tres"
        encoded = base64.b64encode(stream).decode("ascii")
        out.writestr(
            f"{ident}/{filename}",
            '[gd_resource type="Resource" format=3]\n[resource]\nmetadata/stream = PackedByteArray("'
            + encoded
            + '")\n',
        )
        tracks.append(f'preload("{filename}")')
        mode = layer["mode"]
        key = _state(mode)
        if key not in variants:
            name = "surface_" + str(len(variants)) + ".gdshader"
            out.writestr(f"{ident}/{name}", godot_shader(mode))
            variants[key] = name
        shaders.append(f'preload("{variants[key]}")')
    script = (bridge_scripts() / "vfx" / "Surface.gd").read_text(encoding="utf8")
    script = (
        script.replace("__RADIUS__", str(data["radius"]))
        .replace("__INTENSITY__", str(data["intensity"]))
        .replace("__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":")))
        .replace("__TRACKS__", ",".join(tracks))
        .replace("__SHADERS__", ",".join(shaders))
    )
    out.writestr(f"{ident}/effect.gd", script)
    out.writestr(
        f"{ident}/Effect.tscn",
        '[gd_scene format=3]\n[ext_resource type="Script" path="./effect.gd" id="logic"]\n'
        '[node name="StudioEffect" type="Node3D"]\nscript = ExtResource("logic")\n',
    )
    return tr(
        "将 {ident} 整个目录放入 Godot 4 项目。实例化 Effect.tscn，用 trigger() 重播或 seek_frame(n) 定位。建议开启 Forward+ 和泛光。",
        ident=ident,
    )


def unity_shader(ident):
    template = (bridge_scripts() / "vfx" / "Surface.shader").read_text(encoding="utf8")
    program = _program().replace(
        "mat2(groundAxis.x,groundAxis.y,-groundAxis.y,groundAxis.x)*p",
        "vec2(dot(p,vec2(groundAxis.x,-groundAxis.y)),dot(p,groundAxis.yx))",
    )
    # Unity stores the atlas with its original GL UV orientation. Sampling
    # functions are explicit to avoid implicit LOD inside divergent loops.
    program = program.replace("textureLod(thicknessMap,", "_ThicknessMap.SampleLevel(sampler_ThicknessMap,")
    program = program.replace("texture2D(atlas,", "_Atlas.Sample(sampler_Atlas,")
    program = re.sub(r"textureLod\(atlas,(.*?)\)\.rgb", r"read_at(\1)", program)
    for name, substitute in {
        "mix": "lerp",
        "fract": "frac",
        "dFdx": "ddx",
        "dFdy": "ddy",
        "atan": "atan2",
        "noise": "ash_noise",
        "hash": "ash_hash",
        "line": "seamLine",
        "rig": "((int)_State.w)",
        "point": "samplePoint",
        "matrix": "basisMatrix",
        "half": "halfDistance",
    }.items():
        program = re.sub(r"\b" + name + r"\b", substitute, program)
    program = re.sub(r"\bvec([234])\(([^(),]+)\)", r"((float\1)(\2))", program)
    program = re.sub(r"\bvec([234])\b", r"float\1", program)
    functions, body = program.split("void main() {", 1)
    functions = re.sub(r"\blooped\b", "_State.y", functions)
    body = body.split("gl_FragColor=", 1)[0]
    return template.replace("__ID__", ident).replace("__FUNCTIONS__", functions).replace("__BODY__", body)


def _write_unity(out, ident, data, bins):
    out.writestr(f"{ident}/motion.json", json.dumps(data, allow_nan=False, ensure_ascii=False))
    for layer, stream in zip(data["layers"], bins, strict=True):
        out.writestr(f"{ident}/{layer['id']}.bytes", stream)
    script = (bridge_scripts() / "vfx" / "Surface.cs").read_text(encoding="utf8")
    out.writestr(f"{ident}/{ident}.cs", script.replace("StudioEffect", ident))
    out.writestr(f"{ident}/Flow.shader", unity_shader(ident))
    return tr(
        "将 {ident} 整个目录放入 Unity 的 Assets，等待编译后执行 Tools/AssetStudio/Build {ident}。把同名预制体拖入场景，调用 Trigger() 播放。使用线性色彩空间和支持顶点纹理的设备。",
        ident=ident,
    )


def _split_args(text: str) -> list[str]:
    args: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(text[start:i].strip())
            start = i + 1
    args.append(text[start:].strip())
    return args


def _rewrite_call(code: str, func: str, replacer) -> str:
    """Rewrite balanced function calls while skipping // line comments."""
    out: list[str] = []
    i = 0
    n = len(code)
    token = func + "("
    tlen = len(token)
    while i < n:
        if code[i : i + 2] == "//":
            nl = code.find("\n", i)
            end = n if nl == -1 else nl + 1
            out.append(code[i:end])
            i = end
            continue
        if (
            code.startswith(token, i)
            and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] in "_."))
        ):
            depth = 0
            j = i + tlen - 1
            while j < n:
                ch = code[j]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            inner = _rewrite_call(code[i + tlen : j], func, replacer)
            out.append(replacer(_split_args(inner)))
            i = j + 1
            continue
        out.append(code[i])
        i += 1
    return "".join(out)


def _strip_local_section(functions: str) -> str:
    return re.sub(
        r"float\s+localSection\s*\([^)]*\)\s*\{[^}]*\}\s*",
        "",
        functions,
        count=1,
    )


def unreal_vertex_shader() -> str:
    """UE 5.8 Custom node HLSL for RGBA16F VAT vertex displacement and CustomizedUVs."""
    return (
        "float sampleId = Anim.x;\n"
        "float active = 1.0;\n"
        "if (UseNiagaraClock > 0.5) {\n"
        "  float totalFrames = max(1.0, Timing.x);\n"
        "  float nf = State.y > 0.5 ? fmod(max(0.0, LocalSeconds * 30.0), totalFrames) : min(max(0.0, LocalSeconds * 30.0), totalFrames);\n"
        "  sampleId = clamp(floor(nf) - Timing.y, 0.0, max(0.0, Timing.z - Timing.y));\n"
        "  active = (nf >= Timing.y && nf <= Timing.z) ? 1.0 : 0.0;\n"
        "}\n"
        "float u = (VidXY.x + 0.5) / max(1.0, Config.y);\n"
        "float v = (sampleId * Config.x + VidXY.y + 0.5) / max(1.0, TexH);\n"
        "float4 pos = Positions.SampleLevel(PositionsSampler, float2(u, v), 0.0);\n"
        "float4 stv = States.SampleLevel(StatesSampler, float2(u, v), 0.0);\n"
        "AttrXY = float2(stv.x, stv.y * pos.w * active);\n"
        "AttrZW = float2(stv.z, stv.w);\n"
        "float3 ueLocal = float3(-pos.z, pos.x, pos.y) * (100.0 * max(0.01, Radius)) * active;\n"
        "return ueLocal - RestLocalPos;\n"
    )


def unreal_shader() -> str:
    """Translate shared Surface.glsl into UE 5.8 Custom-node HLSL inside struct FAssetStudioSurface."""
    program = _program().replace(
        "mat2(groundAxis.x,groundAxis.y,-groundAxis.y,groundAxis.x)*p",
        "vec2(dot(p,vec2(groundAxis.x,-groundAxis.y)),dot(p,groundAxis.yx))",
    )
    # Remove localSection wrapper and inline ThicknessMap sampling (bottom-up R8, no V-flip).
    program = _strip_local_section(program)
    program = _rewrite_call(
        program,
        "localSection",
        lambda args: f"ThicknessMap.SampleLevel(ThicknessMapSampler,clamp({args[0]},0.0,1.0),0.0).r",
    )
    # UE PNG V=0 is top; V-flip atlas lookups to match Studio GL orientation.
    program = _rewrite_call(
        program,
        "textureLod",
        lambda args: (
            f"Atlas.SampleLevel(AtlasSampler,S.flipUV({args[1]}),{args[2]})"
            if args[0] == "atlas"
            else f"ThicknessMap.SampleLevel(ThicknessMapSampler,{args[1]},{args[2]})"
        ),
    )
    program = _rewrite_call(
        program,
        "texture2D",
        lambda args: f"Atlas.Sample(AtlasSampler,S.flipUV({args[1]}))",
    )
    # UE screen-space Y runs top-to-bottom: negate ddy to keep cross-product normal orientation.
    program = _rewrite_call(program, "dFdx", lambda args: f"ddx({args[0]})")
    program = _rewrite_call(program, "dFdy", lambda args: f"(-ddy({args[0]}))")

    for name, substitute in {
        "mix": "lerp",
        "fract": "frac",
        "atan": "atan2",
        "noise": "ash_noise",
        "hash": "ash_hash",
        "line": "seamLine",
        "point": "samplePoint",
        "matrix": "basisMatrix",
        "half": "halfDistance",
        "sample": "sampleVal",
    }.items():
        program = re.sub(r"\b" + name + r"\b", substitute, program)

    for dim in ("2", "3", "4"):
        program = _rewrite_call(
            program,
            "vec" + dim,
            lambda args, d=dim: f"((float{d})({args[0]}))" if len(args) == 1 else f"float{d}({','.join(args)})",
        )
    program = re.sub(r"\bvec([234])\b", r"float\1", program)

    functions, body = program.split("void main() {", 1)
    body = body.split("gl_FragColor=", 1)[0]
    body = re.sub(r"if\s*\(\s*a\s*<\s*\.?0*002\s*\)\s*discard\s*;", "if(a<0.002) return float4(0.0,0.0,0.0,0.0);", body)
    helpers = (
        "ash_hash",
        "ash_noise",
        "sat",
        "travel",
        "localBeat",
        "jointWeights",
        "skinPads",
        "skinDepth",
        "unrollSection",
        "volumeFrame",
    )
    body = re.sub(r"(?<![A-Za-z0-9_.])\b(" + "|".join(helpers) + r")\(", r"S.\1(", body)

    struct_block = (
        "struct FAssetStudioSurface {\n"
        "  float hasThickness;\n"
        "  float looped;\n"
        "  int rig;\n"
        "  float4 leadAccent;\n"
        "  float4 echoAccent;\n"
        "  float4 accentColor;\n"
        "  float4 gesture;\n"
        "  float4 glaze;\n"
        "  float4 stageLight;\n"
        "  float4 bodyProfile;\n"
        "  float4 elasticPose;\n"
        "  float4 pulseCurve;\n"
        "  float4 pulseTarget;\n"
        "  float4 pulseAction;\n"
        "  float4 impulseA;\n"
        "  float4 impulseB;\n"
        "  float4 clockA;\n"
        "  float4 clockB;\n"
        "  float2 flipUV(float2 uv){return float2(uv.x,1.0-uv.y);}\n"
        + functions.strip()
        + "\n};\n"
    )
    preamble = (
        "FAssetStudioSurface S;\n"
        "S.hasThickness = HasThickness;\n"
        "S.looped = State.y;\n"
        "S.rig = (int)floor(State.w + 0.5);\n"
        "S.leadAccent = LeadAccent;\n"
        "S.echoAccent = EchoAccent;\n"
        "S.accentColor = AccentColor;\n"
        "S.gesture = Gesture;\n"
        "S.glaze = Glaze;\n"
        "S.stageLight = StageLight;\n"
        "S.bodyProfile = BodyProfile;\n"
        "S.elasticPose = ElasticPose;\n"
        "S.pulseCurve = PulseCurve;\n"
        "S.pulseTarget = PulseTarget;\n"
        "S.pulseAction = PulseAction;\n"
        "S.impulseA = ImpulseA;\n"
        "S.impulseB = ImpulseB;\n"
        "S.clockA = ClockA;\n"
        "S.clockB = ClockB;\n"
        "float2 st = ST;\n"
        "float4 attr = float4(AttrXY, AttrZW);\n"
        "float3 location = float3(WorldPos.y, WorldPos.z, -WorldPos.x) * 0.01;\n"
        "float3 cameraPosition = float3(CameraPos.y, CameraPos.z, -CameraPos.x) * 0.01;\n"
        "float3 viewVector = float3(LocalView.y, LocalView.z, -LocalView.x);\n"
        "float sphA = st.x * 6.283185;\n"
        "float sphB = (st.y - 0.5) * 3.141593;\n"
        "float3 sphere = float3(cos(sphA) * cos(sphB), sin(sphB), -sin(sphA) * cos(sphB));\n"
        "float2 groundAxis = Field.xy;\n"
        "float anisotropy = Field.z;\n"
        "float shaped = Field.w;\n"
        "float life = Anim.y;\n"
        "float phase = Anim.z;\n"
        "float time = Anim.w;\n"
        "float burst = State.x;\n"
        "float looped = State.y;\n"
        "float luminous = State.z;\n"
        "int rig = S.rig;\n"
        "int mode = (int)floor(Config.z + 0.5);\n"
        "float drawIn = Config.w;\n"
        "float hasThickness = HasThickness;\n"
        "float marchSteps = MarchSteps;\n"
        "float3 hue = Hue.xyz;\n"
        "float3 ember = Ember.xyz;\n"
        "float4 leadAccent = LeadAccent;\n"
        "float4 echoAccent = EchoAccent;\n"
        "float4 accentColor = AccentColor;\n"
        "float4 gesture = Gesture;\n"
        "float4 glaze = Glaze;\n"
        "float4 stageLight = StageLight;\n"
        "float4 bodyProfile = BodyProfile;\n"
        "float4 elasticPose = ElasticPose;\n"
        "float4 pulseCurve = PulseCurve;\n"
        "float4 pulseTarget = PulseTarget;\n"
        "float4 pulseAction = PulseAction;\n"
        "float4 impulseA = ImpulseA;\n"
        "float4 impulseB = ImpulseB;\n"
        "float4 clockA = ClockA;\n"
        "float4 clockB = ClockB;\n"
        "if (UseNiagaraClock > 0.5) {\n"
        "  float totalFrames = max(1.0, Timing.x);\n"
        "  float nf = looped > 0.5 ? fmod(max(0.0, LocalSeconds * 30.0), totalFrames) : min(max(0.0, LocalSeconds * 30.0), totalFrames);\n"
        "  phase = nf / totalFrames;\n"
        "  time = nf / 30.0;\n"
        "  if (Timing.w >= 0.0) {\n"
        "    float off = floor(nf) - Timing.w;\n"
        "    burst = (off == 0.0 || off == 1.0) ? 1.0 : 0.19 * exp(-abs(off) * 0.32);\n"
        "  }\n"
        "  if (nf < Timing.y || nf > Timing.z) return float4(0.0, 0.0, 0.0, 0.0);\n"
        "}\n"
    )
    epilogue = "\nreturn float4(color * Tint.rgb, a * Tint.a);\n"
    return struct_block + preamble + body + epilogue


def exr_rgba16f(arr: np.ndarray) -> bytes:
    """Encode a (H, W, 4) float16 array as an uncompressed scanline OpenEXR 2.0 RGBA file.

    Channels are written in alphabetical order (A, B, G, R) with NO_COMPRESSION so Unreal
    imports exact 16-bit half-float RGBA data including Alpha when compression_none=True.
    """
    rgba = np.ascontiguousarray(arr, dtype="<f2")
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError("Expected (H, W, 4) array for RGBA16F EXR")
    h, w, _ = rgba.shape

    def attr(name: str, kind: str, payload: bytes) -> bytes:
        return name.encode("ascii") + b"\x00" + kind.encode("ascii") + b"\x00" + struct.pack("<i", len(payload)) + payload

    chlist = b"".join(
        ch.encode("ascii") + b"\x00" + struct.pack("<iB3Bii", 1, 0, 0, 0, 0, 1, 1)
        for ch in ("A", "B", "G", "R")
    ) + b"\x00"
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    header = b"".join(
        (
            struct.pack("<II", 20000630, 2),
            attr("channels", "chlist", chlist),
            attr("compression", "compression", b"\x00"),
            attr("dataWindow", "box2i", box),
            attr("displayWindow", "box2i", box),
            attr("lineOrder", "lineOrder", b"\x00"),
            attr("pixelAspectRatio", "float", struct.pack("<f", 1.0)),
            attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0)),
            attr("screenWindowWidth", "float", struct.pack("<f", 1.0)),
            b"\x00",
        )
    )
    row_payload = w * 8
    block_size = 8 + row_payload
    data_start = len(header) + h * 8
    offsets = struct.pack("<" + "Q" * h, *(data_start + y * block_size for y in range(h)))
    planar = np.ascontiguousarray(
        np.stack((rgba[:, :, 3], rgba[:, :, 2], rgba[:, :, 1], rgba[:, :, 0]), axis=1),
        dtype="<f2",
    )
    chunks = [header, offsets]
    for y in range(h):
        chunks.append(struct.pack("<ii", y, row_payload))
        chunks.append(planar[y].tobytes())
    return b"".join(chunks)


def _write_unreal(out, ident, data, bins):
    template = bridge_scripts() / "vfx"
    motion = dict(data, fps=30)
    out.writestr(f"{ident}/motion.json", json.dumps(motion, allow_nan=False, ensure_ascii=False))
    if data.get("thickness"):
        raw_section = base64.b64decode(data["thickness"])
        if len(raw_section) != 128 * 128:
            raise ValueError(tr("材质图格式无效"))
        sec_buf = io.BytesIO()
        # Row 0 is the lower UV edge (V=0 in Unreal Texture2D), matching Godot and Unity.
        Image.frombytes("L", (128, 128), raw_section).save(sec_buf, format="PNG", compress_level=6)
        out.writestr(f"{ident}/thickness.png", sec_buf.getvalue())
    for layer, stream in zip(data["layers"], bins, strict=True):
        lid = layer["id"]
        out.writestr(f"{ident}/{lid}.bytes", stream)
        uv_end = int(layer["vertices"]) * 8
        idx_end = uv_end + int(layer["indices"]) * 4
        tex_bytes = int(layer["w"]) * int(layer["h"]) * 8
        pos = np.frombuffer(stream, dtype="<f2", count=int(layer["w"]) * int(layer["h"]) * 4, offset=idx_end).reshape(
            int(layer["h"]), int(layer["w"]), 4
        )
        state = np.frombuffer(
            stream, dtype="<f2", count=int(layer["w"]) * int(layer["h"]) * 4, offset=idx_end + tex_bytes
        ).reshape(int(layer["h"]), int(layer["w"]), 4)
        out.writestr(f"{ident}/{lid}_pos.exr", exr_rgba16f(pos))
        out.writestr(f"{ident}/{lid}_state.exr", exr_rgba16f(state))
    out.writestr(f"{ident}/VS_Surface.hlsl", unreal_vertex_shader())
    out.writestr(f"{ident}/Surface.hlsl", unreal_shader())
    out.write(template / "import_surface.py", f"{ident}/import_effect.py")
    out.write(template / "import_surface_niagara.py", f"{ident}/import_niagara.py")
    for name in (
        "AssetStudioVFX.uplugin",
        "Source/AssetStudioVFX/AssetStudioVFX.Build.cs",
        "Source/AssetStudioVFX/Public/AssetStudioEffect.h",
        "Source/AssetStudioVFX/Private/AssetStudioEffect.cpp",
        "Source/AssetStudioVFX/Public/AssetStudioSurfaceEffect.h",
        "Source/AssetStudioVFX/Private/AssetStudioSurfaceEffect.cpp",
    ):
        out.write(
            template / "AssetStudioVFX" / name,
            f"{ident}/Plugins/AssetStudioVFX/{name}",
        )
    return tr(
        "UE 5.8 · 空间材质特效（推荐）\n"
        "1. 解压整个包。将 {ident}/Plugins/AssetStudioVFX 复制到项目的 Plugins 目录并编译 Development Editor，启用 Python Editor Script Plugin。\n"
        "2. 执行 {ident}/import_effect.py 生成静态网格、材质实例、DA_SurfaceClip 与 BP_Effect（AAssetStudioSurfaceEffect）。"
        "支持 Play / Trigger / TriggerHit / Cancel / Stop / SetQuality / ResetForPool / SeekFrame / AttachAndTrigger。\n"
        "3. 可选执行 {ident}/import_niagara.py 生成基于 NiagaraMeshRendererProperties 的 NS_Effect。",
        ident=ident,
    )


def package(item, target, fields, mark, licence_until, perpetual_after_months):
    if target not in {"godot", "unity", "unreal"}:
        raise Problem(422, tr("未知引擎"))
    source = json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf8")
    ident = "FX_" + hashlib.sha256(source).hexdigest()[:12]
    data, bins, png = _animation(item)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as out:
        out.writestr(f"{ident}/source.json", source)
        out.writestr(
            f"{ident}/manifest.json",
            json.dumps(
                {
                    "schemaVersion": 1,
                    "id": ident,
                    "target": target,
                    "surface": "atlas",
                    "sampleRate": 30,
                    "frames": data["frames"],
                    **fields,
                },
                indent=2,
            ),
        )
        out.writestr(f"{ident}/atlas.png", png)
        writers = {"godot": _write_godot, "unity": _write_unity, "unreal": _write_unreal}
        help_text = writers[target](out, ident, data, bins)
        out.writestr(
            "README.txt",
            help_text
            + "\n"
            + tr(
                "资源以局部坐标导出，保留半径、尺寸、强度、时间曲线，场景位置、朝向和触发时刻由游戏控制。源图层见 source.json。"
            )
            + "\n"
            + report_line(mark, licence_until, perpetual_after_months=perpetual_after_months)
            + "\n",
        )
    return buf.getvalue()
