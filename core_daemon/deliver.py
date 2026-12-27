"""Game-ready asset delivery pipeline (M5): budget check, Quadriflow retopo + score guard,
LOD generation, convex hull colliders, engine texture packing, multi-format export & re-import QA.

All numeric budgets, LOD ratios, texel densities, and retry factors are read solely from
`core_daemon/data/game_budgets.json`.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import blender, materials_apart, texture_sets
from .i18n import tr
from .production import _import_asset, _make_stage_tempdir
from .publish import bridge_scripts
from .store import Problem, Store
from .unity import model as unity_model

VALID_ENGINES = ("generic", "unreal", "unity", "godot")
VALID_FORMATS = ("glb", "fbx", "obj", "usd", "blend")
_QUAD_RETOPO_MIN_FACES = 500  # blender_refine._op_quad_retopo targetFaces lower bound
VALID_PLATFORMS = ("pc", "mobile")

# What bridges/blender_deliver.py has to tell a person. It sends the name and the values.
TOLD = {
    "fbx-no-ao": lambda names: tr("FBX 文件放不下环境光遮蔽（AO）贴图，这些材质的 AO 没有写进去：{names}。贴图文件仍在交付文件夹里", names=names),
    "usd-ao-unchecked": lambda: tr("这个 Blender 里没有 OpenUSD 的 Python 模块（pxr），没有检查 USD 文件里的环境光遮蔽（AO）贴图"),
    "usd-ao-unwritten": lambda: tr("这个 Blender 里没有 OpenUSD 的 Python 模块（pxr），环境光遮蔽（AO）贴图写不进 USD 文件"),
    "not-written": lambda error: tr("没有导出成功：{error}", error=error),
    "no-file": lambda: tr("没有写出文件"),
    "no-pictures": lambda names: tr("缺少贴图文件：{names}", names=names),
    "not-read": lambda error: tr("重新导入时出错：{error}", error=error),
    "no-mesh": lambda: tr("重新导入后没有任何看得见的网格"),
    "triangles": lambda found, expected: tr("重新导入后有 {found} 个三角面，应有 {expected} 个", found=found, expected=expected),
    "size": lambda found, expected: tr("重新导入后最长的一边是 {found} 米，应是 {expected} 米", found=found, expected=expected),
    "axes": lambda found, expected: tr("重新导入后三个方向的尺寸是 {found} 米，应是 {expected} 米，朝向可能变了", found=found, expected=expected),
    "scaled": lambda off: tr("重新导入后部件带有缩放，与原大小相差 {off} 倍", off=off),
    "parts": lambda names: tr("重新导入后少了部件：{names}", names=names),
    "materials": lambda found, expected: tr("重新导入后有 {found} 种材质，应有 {expected} 种", found=found, expected=expected),
    "pictures": lambda found, expected: tr("重新导入后材质上有 {found} 处贴图，应有 {expected} 处", found=found, expected=expected),
    "lods": lambda found, expected: tr("重新导入后有 {found} 级细节（LOD），应有 {expected} 级", found=found, expected=expected),
    "ngons": lambda n: tr("网格里有 {n} 个面超过四条边", n=n),
}


def told(rows: list[list[Any]]) -> list[str]:
    return [TOLD[name](**values) for name, values in rows]


BUDGETS_FILE = Path(__file__).resolve().parent / "data" / "game_budgets.json"


def load_game_budgets() -> dict[str, Any]:
    if not BUDGETS_FILE.is_file():
        raise Problem(500, tr("缺少面数预算配置文件：{p}", p=BUDGETS_FILE))
    return json.loads(BUDGETS_FILE.read_text(encoding="utf-8"))


def resolve_budget(category: str | None, platform: str | None) -> dict[str, Any]:
    data = load_game_budgets()
    plat = str(platform or data.get("defaultPlatform") or "pc").strip().lower()
    if plat not in VALID_PLATFORMS:
        raise Problem(422, tr("不支持的目标平台：{platform}（可选 pc / mobile）", platform=platform))
    cats = data.get("categories") or {}
    cat_key = str(category or "").strip().lower()
    if not cat_key or cat_key not in cats:
        raise Problem(
            422,
            tr("不支持的资产类别：{category}（可选 {categories}）", category=category or "", categories=", ".join(cats.keys())),
        )
    cat = cats[cat_key]
    return {
        "category": cat_key,
        "label": cat.get("label", cat_key),
        "platform": plat,
        "maxTriangles": int(cat[plat]),
        "texMax": int((cat.get("texMax") or {})[plat]),
        "texelDensity": int((data.get("texelDensity") or {})[plat]),
        "lodLevels": [float(r) for r in (cat.get("lodLevels") or (data.get("lodRatios") or {}).get("default") or [1.0, 0.5, 0.25, 0.1])],
        "quadRatioMin": float(data.get("quadRatioMin", 0.99)),
        "maxRetopoRetries": int(data.get("maxRetopoRetries", 3)),
        "retopoBudgetBumpFactor": float(data.get("retopoBudgetBumpFactor", 1.25)),
        "maxIsoScoreDrop": float(data.get("maxIsoScoreDrop", 1.0)),
        "colliderMaxFaces": int(data.get("colliderMaxFaces", 64)),
    }


def compute_texture_size(longest_m: float, texel_density: int, tex_max: int) -> int:
    """Nearest power of 2 to `longest_m * texel_density`, clamped to `[256, tex_max]`."""
    raw = max(256.0, float(longest_m) * float(texel_density))
    exp = int(round(math.log2(raw)))
    size = 1 << max(8, exp)
    return int(min(tex_max, max(256, size)))


ENGINE_MATERIAL_CAPABILITIES: dict[str, dict[str, Any]] = {
    "generic": {
        "format": "glTF 2.0 (GLB) + separate PNG maps",
        "normalConvention": "OpenGL (+Y)",
        "maps": {
            "albedo": "pbrMetallicRoughness.baseColorTexture (sRGB)",
            "normal": "normalTexture (linear OpenGL +Y)",
            "roughness": "pbrMetallicRoughness.metallicRoughnessTexture.G (linear)",
            "metallic": "pbrMetallicRoughness.metallicRoughnessTexture.B (linear)",
            "ao": "occlusionTexture.R (linear)",
            "emission": "emissiveTexture (sRGB) + KHR_materials_emissive_strength",
            "transmission": "KHR_materials_transmission.transmissionTexture + KHR_materials_ior",
            "thickness": "KHR_materials_volume.thicknessTexture + attenuationColor/attenuationDistance",
        },
        "lacks": [],
    },
    "unreal": {
        "format": "Unreal Engine 5 (FBX / GLB + ORM + DirectX Normal)",
        "normalConvention": "DirectX (-Y)",
        "maps": {
            "albedo": "Base Color (sRGB)",
            "normal_dx": "Normal (linear DirectX -Y)",
            "orm": "R=Ambient Occlusion, G=Roughness, B=Metallic (linear)",
            "ao": "Ambient Occlusion (linear), only where it lies on the surface otherwise than orm",
            "emission": "Emissive Color * EmissiveStrength scalar (sRGB)",
            "transmission": "Opacity / Substrate Transmission weight (linear)",
            "thickness": "Subsurface / Absorption Thickness (linear)",
        },
        "lacks": [
            "FBX import does not auto-bind KHR_materials_transmission or KHR_materials_volume; bind the pictures of transmission and thickness in a Translucent or Substrate Material Instance (or import the glTF/GLB via Interchange).",
        ],
    },
    "unity": {
        "format": "Unity URP / Built-in (FBX / GLB + MetallicSmoothness RGBA)",
        "normalConvention": "OpenGL (+Y)",
        "maps": {
            "albedo": "Base Map (sRGB)",
            "normal": "Normal Map (linear OpenGL +Y)",
            "metallic_smoothness": "RGB=Metallic, A=Smoothness (1-Roughness)",
            "ao": "Occlusion Map (linear)",
            "emission": "Emission Map * Emission Intensity (sRGB)",
            "transmission": "HDRP Transmission / custom URP Shader Graph (linear)",
            "thickness": "HDRP Thickness Map (Diffusion Profile) / custom URP Shader Graph (linear)",
        },
        "lacks": [
            "Unity URP Lit lacks native transmission and volumetric absorption inputs; HDRP Lit supports the thickness picture via Subsurface/Transmission, while URP requires a custom Shader Graph wired to the pictures of transmission and thickness.",
        ],
    },
    "godot": {
        "format": "Godot 4 (GLB + ORM)",
        "normalConvention": "OpenGL (+Y)",
        "maps": {
            "albedo": "albedo_texture (sRGB)",
            "normal": "normal_texture (linear OpenGL +Y)",
            "orm": "R=AO, G=Roughness, B=Metallic (orm_texture, linear)",
            "ao": "ao_texture (linear), only where it lies on the surface otherwise than orm",
            "emission": "emission_texture * emission_energy_multiplier (sRGB)",
            "transmission": "Refraction / Transparency via glTF KHR_materials_transmission",
            "thickness": "Subsurface / custom volumetric ShaderMaterial input (linear)",
        },
        "lacks": [
            "Godot 4 StandardMaterial3D does not natively evaluate KHR_materials_volume Beer-Lambert volumetric absorption; use the thickness picture in a custom spatial ShaderMaterial for deep ice/glass volume attenuation.",
        ],
    },
    "blender": {
        "format": "Blender 4/5 (.blend / GLB)",
        "normalConvention": "OpenGL (+Y)",
        "maps": {
            "albedo": "Principled BSDF Base Color (sRGB)",
            "normal": "Normal Map (Tangent Space, OpenGL +Y)",
            "roughness": "Principled BSDF Roughness (linear)",
            "metallic": "Principled BSDF Metallic (linear)",
            "ao": "glTF Material Output Occlusion (linear)",
            "emission": "Principled BSDF Emission Color + Emission Strength (sRGB)",
            "transmission": "Principled BSDF Transmission Weight + IOR (linear)",
            "thickness": "glTF Material Output Thickness + Volume Absorption (linear)",
        },
        "lacks": [],
    },
}


def _to_light(values: np.ndarray) -> np.ndarray:
    """The numbers of a colour picture, 0 to 1, as amounts of light."""
    return np.where(values <= .04045, values / 12.92, ((values + .055) / 1.055) ** 2.4)


def _from_light(values: np.ndarray) -> np.ndarray:
    return np.where(values <= .0031308, values * 12.92, 1.055 * np.maximum(values, .0031308) ** (1 / 2.4) - .055)


def _in_eight_bits(im: Image.Image) -> Image.Image:
    """Pillow cuts a grey picture with 16 bits off at 255 when it changes it."""
    return Image.fromarray(np.rint(np.asarray(im) / 257).astype(np.uint8)) if im.mode.startswith("I;16") else im


def _load_or_solid_rgb(
    path: str | None, size: int, default_rgb: tuple[int, int, int], *, keep_alpha: bool = False
) -> np.ndarray:
    if path and Path(path).is_file():
        with Image.open(path) as im:
            mode = "RGBA" if keep_alpha and ("A" in im.getbands() or "transparency" in im.info) else "RGB"
            return np.asarray(_in_eight_bits(im).convert(mode).resize((size, size), Image.LANCZOS), dtype=np.uint8)
    arr = np.empty((size, size, 3), dtype=np.uint8)
    arr[:, :, 0] = default_rgb[0]
    arr[:, :, 1] = default_rgb[1]
    arr[:, :, 2] = default_rgb[2]
    return arr


def _load_or_solid_gray(
    path: str | None,
    size: int,
    default_val: int,
    *,
    channel: int | None = None,
) -> np.ndarray:
    if path and Path(path).is_file():
        with Image.open(path) as im:
            if channel is not None:
                rgb = np.asarray(_in_eight_bits(im).convert("RGB").resize((size, size), Image.LANCZOS), dtype=np.uint8)
                return rgb[:, :, int(np.clip(channel, 0, 2))].copy()
            return np.asarray(_in_eight_bits(im).convert("L").resize((size, size), Image.LANCZOS), dtype=np.uint8)
    return np.full((size, size), int(np.clip(default_val, 0, 255)), dtype=np.uint8)


def _pack_single_set_textures(
    files: dict[str, Any],
    scalars: dict[str, Any],
    tex_size: int,
    tex_root: Path,
    engines: list[str],
    *,
    channels: dict[str, int] | None = None,
    subdir: str | None = None,
    source_sides=None,
    encoded=None,
    lies: dict[str, Any] | None = None,
    glb: bool = False,
) -> dict[str, dict[str, str]]:
    """Encode a shared channel once, without merging distinct material assignments. The pictures show what the material shows: `scalars`,
    which glTF multiplies with a picture, are worked into them."""
    channels=channels or {}
    encoded=encoded if encoded is not None else {}
    sizes=source_sides or {}
    def byte(x):
        return int(np.clip(round(float(x)*255.),0,255))
    # What a picture that is not there would show, before the factor.
    defaults={"albedo":(255,255,255),"normal":(128,128,255),"roughness":255,"metallic":255,"ao":255,"emission":(255,255,255),"transmission":255,"thickness":255}
    factors={"albedo":tuple(scalars.get("albedo",(1.,1.,1.))),"emission":tuple(scalars.get("emission",(1.,1.,1.))),
             **{k:scalars.get(k,1.) for k in ("roughness","metallic","normal","ao")},"transmission":scalars.get("transmission",1.)}
    src={k:str(p) for k,p in files.items() if p and Path(p).is_file()}
    lies=lies or {}
    # Shade that lies otherwise on the surface than roughness and metal cannot share a picture with them.
    shade_apart="ao" in src and any(k in src and lies.get(k)!=lies.get("ao") for k in ("roughness","metallic"))
    alpha=float(np.clip(scalars.get("alpha",1.),0.,1.))
    dependencies={"orm":("ao","roughness","metallic"),"metallic_smoothness":("metallic","roughness"),
                  "normal_dx":("normal",)}
    special=[k for k in ("emission","transmission","thickness") if k in src and (k!="emission" or any(factors[k]))]
    if "emission" not in src and any(scalars.get("emission",())):
        special.insert(0,"emission")
    variants={
        "generic":["albedo","normal","roughness","metallic","ao"],
        "godot":["albedo","normal","orm"],
        "unreal":["albedo","normal_dx","orm"],
        "unity":["albedo","normal","metallic_smoothness","ao"],
    }
    variants["blender"]=variants["generic"]
    if glb:
        variants["unreal"].append("normal")
    if shade_apart:
        variants["unreal"].append("ao")
        variants["godot"].append("ao")
    packed={eng:{} for eng in engines if eng in variants}
    planes={}
    def plane(k,side):
        token=k,side
        if token not in planes:
            if isinstance(defaults[k],tuple):
                a=_load_or_solid_rgb(src.get(k),side,defaults[k],keep_alpha=k=="albedo")
            else:
                a=_load_or_solid_gray(src.get(k),side,defaults[k],channel=channels.get(k))
            planes[token]=worked_in(k,a)
        return planes[token]

    def plain(k):
        f=factors.get(k,1.)
        return all(c==1 for c in f) if isinstance(f,tuple) else f==1 or k not in src and k in ("normal","ao")

    def worked_in(k,a):
        if plain(k):
            return a
        full,f=np.arange(256)/255.,factors[k]
        if k=="normal":
            n=a/127.5-1.
            n[:,:,:2]*=f
            return np.rint((n/np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-6)*.5+.5)*255.).astype(np.uint8)
        if k=="ao":
            return np.rint(np.clip(1.+f*(full-1.),0.,1.)*255.).astype(np.uint8)[a]
        if not isinstance(f,tuple):
            return np.rint(np.clip(full*f,0.,1.)*255.).astype(np.uint8)[a]
        out=a.copy()
        for at,c in enumerate(f):
            out[:,:,at]=np.rint(np.clip(_from_light(_to_light(full)*c),0.,1.)*255.).astype(np.uint8)[a[:,:,at]]
        return out

    def texture(slot,side):
        if slot=="orm":
            return np.stack([np.full((side,side),255,np.uint8) if k=="ao" and shade_apart else plane(k,side) for k in dependencies[slot]],axis=-1)
        if slot=="metallic_smoothness":
            m=plane("metallic",side)
            return np.stack([m,m,m,255-plane("roughness",side)],axis=-1)
        if slot=="normal_dx":
            dx=plane("normal",side).copy()
            dx[:,:,1]=255-dx[:,:,1]
            return dx
        a=plane(slot,side)
        if slot=="albedo" and alpha<1.:
            if a.shape[2]==4:
                a=a.copy()
                a[:,:,3]=np.rint(a[:,:,3]*alpha).astype(np.uint8)
            else:
                a=np.dstack((a,np.full(a.shape[:2],byte(alpha),dtype=np.uint8)))
        return a

    def unchanged(slot,side):
        path=None
        if not all(map(plain,dependencies.get(slot,(slot,)))) or slot=="orm" and shade_apart:
            return None
        if slot in ("albedo","normal","emission") and (slot!="albedo" or alpha==1.):
            path=src.get(slot)
        elif slot=="orm":
            slots=dependencies[slot]
            if (len({src.get(k) for k in slots})==1 and [channels.get(k) for k in slots]==[0,1,2]):
                path=src.get("ao")
        if path:
            with Image.open(path) as im:
                modes={"RGB","RGBA"} if slot=="albedo" else {"RGB"}
                if im.size==(side,side) and im.mode in modes and im.format=="PNG" and "transparency" not in im.info:
                    return path
        return None

    for eng in packed:
        directory=tex_root/eng/subdir if subdir else tex_root/eng
        for slot in variants[eng]+special:
            deps=dependencies.get(slot,(slot,))
            # A metric tile and a unique normal atlas may be different sizes.
            # An absent channel contributes a scalar, never a larger extent.
            side=min(tex_size,max((sizes.get(k,tex_size) for k in deps if k in src),default=tex_size))
            sources=tuple((src.get(k),channels.get(k),factors.get(k)) for k in deps)+(slot=="orm" and shade_apart,)
            key=(slot,side,sources,alpha if slot=="albedo" else None)
            outputs=encoded.setdefault(key,{})
            if eng not in outputs:
                directory.mkdir(parents=True,exist_ok=True)
                dst=directory/(f"{subdir}_{slot}.png" if subdir else slot+".png")  # an FBX, a USD and most engines tell pictures apart by this name alone
                existing=next(iter(outputs.values()),None) or unchanged(slot,side)
                if existing:
                    shutil.copyfile(existing,dst)
                else:
                    Image.fromarray(texture(slot,side)).save(dst,format="PNG",compress_level=2)
                outputs[eng]=str(dst)
            packed[eng][slot]=outputs[eng]
    return packed


def pack_engine_textures(
    raw_tex_info: dict[str, Any],
    tex_size: int,
    out_dir: Path,
    engines: list[str],
    *,
    glb: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build power-of-two maps with a separate assignment for every material set. `glb`: they go into a GLB of each engine too, and
    the normals of one are those of OpenGL, also for Unreal."""
    tex_root = out_dir / "textures"
    raw_sets = list((raw_tex_info or {}).get("sets") or [])
    if len(raw_sets) <= 1:
        files = dict((raw_tex_info or {}).get("files") or (raw_sets[0].get("files") if raw_sets else {}) or {})
        scalars = dict((raw_tex_info or {}).get("scalars") or (raw_sets[0].get("scalars") if raw_sets else {}) or {})
        channels = dict((raw_tex_info or {}).get("channels") or (raw_sets[0].get("channels") if raw_sets else {}) or {})
        return _pack_single_set_textures(files, scalars, tex_size, tex_root, engines, channels=channels, subdir=None, lies=raw_sets[0].get("lies") if raw_sets else None, glb=glb)

    packed: dict[str, dict[str, Any]] = {eng: {"sets": []} for eng in engines}
    encoded={}
    for si, s_entry in enumerate(raw_sets):
        # Per-prototype atlases can be much smaller than the model-wide cap.
        size = min(tex_size, int(s_entry.get("sourceResolution") or tex_size))
        per_eng = _pack_single_set_textures(
            dict(s_entry.get("files") or {}),
            dict(s_entry.get("scalars") or {}),
            size,
            tex_root,
            engines,
            channels=dict(s_entry.get("channels") or {}),
            subdir=f"set{si}",source_sides=s_entry.get("sourceSides"),encoded=encoded,lies=s_entry.get("lies"),glb=glb,
        )
        for eng in engines:
            packed[eng]["sets"].append({
                "index": si,
                "name": s_entry.get("name") or f"set{si}",
                "resolution": size,
                "channelSizes":{k:min(size,side) for k,side in (s_entry.get("sourceSides") or {}).items()},
                "materials": list(s_entry.get("materials") or ()),
                "scalars": dict(s_entry.get("scalars") or {}),
                "files": per_eng[eng],
            })
            if si == 0:
                packed[eng].update(per_eng[eng])
    return packed


def _run_deliver_bridge(store: Store, src_path: Path, spec: dict[str, Any], tmp_dir: Path, tag: str) -> dict[str, Any]:
    spec_p = tmp_dir / f"deliver_spec_{tag}.json"
    meta_p = tmp_dir / f"deliver_meta_{tag}.json"
    spec_p.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    blender.run(
        bridge_scripts() / "blender_deliver.py",
        [src_path, spec_p, meta_p],
        cwd=tmp_dir,
        what=tr("Blender 资产交付({tag})", tag=tag),
        writes=[meta_p],
        reads=[src_path],
        store=store,
    )
    return json.loads(meta_p.read_text(encoding="utf-8"))


def _score_iso_blend(
    store: Store,
    blend_path: Path,
    ref_4view_path: str,
    iso_camera: dict[str, Any],
    sess_dir: Path,
    tmp_dir: Path,
    tag: str,
) -> float:
    """Render 4 views of `blend_path` using the session's recorded iso camera and return iso overall score.

    Raises on any failure: a guard that silently returns "no drop" would let a worse mesh through.
    """
    from . import fidelity as _fid

    shots_dir = tmp_dir / f"iso_score_{tag}"
    req_p = tmp_dir / f"iso_req_{tag}.json"
    meta_p = tmp_dir / f"iso_meta_{tag}.json"
    shots = [
        {"name": "top", "preset": "top", "width": 512, "height": 512, "samples": 8},
        {"name": "side", "preset": "side", "width": 512, "height": 512, "samples": 8},
        {"name": "front", "preset": "front", "width": 512, "height": 512, "samples": 8},
        {
            "name": "iso",
            "preset": "iso",
            "width": 512,
            "height": 512,
            "samples": 8,
            "azimuth_deg": iso_camera.get("isoAzimuthDeg", 42.0),
            "elevation_deg": iso_camera.get("isoElevationDeg", 28.0),
            "lens": iso_camera.get("isoLens", 52.0),
            "distance_mult": iso_camera.get("distanceMult", 1.65),
        },
    ]
    req_p.write_text(
        json.dumps({"op": "capture", "shots": shots, "shots_dir": str(shots_dir), "samples": 8}, ensure_ascii=False),
        encoding="utf-8",
    )
    blender.run(
        bridge_scripts() / "blender_session_runner.py",
        [blend_path, req_p, meta_p],
        cwd=tmp_dir,
        what=tr("重拓扑后评分({tag})", tag=tag),
        writes=[meta_p],
        reads=[blend_path],
        store=store,
    )
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    caps = meta.get("captures") or {}
    if not caps.get("iso"):
        raise RuntimeError(tr("斜视评分({tag})没有渲染出斜视图", tag=tag))
    cviews = _fid.load_construction_views(sess_dir)
    rep = _fid.fidelity_report(
        ref_4view_path,
        caps,
        iso_camera_fitted=True,
        construction_views=cviews or None,
        with_ceiling=False,
    )
    iso = (rep.get("perView") or {}).get("iso")
    if not isinstance(iso, dict):
        raise RuntimeError(tr("斜视评分({tag})没有斜视图成绩", tag=tag))
    return float(iso.get("overall") or 0.0)


def deliver_session(
    store: Store,
    session_id: str,
    *,
    source_path: Path | None = None,
    source_asset_id: str | None = None,
    origin_presets: list[str] | tuple[str, ...] | None = None,
    category: str | None = None,
    platform: str | None = None,
    engines: list[str] | None = None,
    formats: list[str] | None = None,
    collision: bool = True,
    target_length: float | None = None,
    ref_4view_path: str | None = None,
    source_views_path: Path | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Run full M5 game-ready delivery on a Blender session (or direct GLB/blend `source_path`)."""
    from .presets import paid_export

    budget = resolve_budget(category, platform)

    eng_list = [str(e).strip().lower() for e in (engines or ["generic"]) if str(e).strip()]
    if not eng_list or any(e not in VALID_ENGINES for e in eng_list):
        raise Problem(422, tr("engines 必须是 {engines} 的非空子集", engines=VALID_ENGINES))
    # Deduplicate preserving order
    eng_list = list(dict.fromkeys(eng_list))

    fmt_list = [str(f).strip().lower() for f in (formats or list(VALID_FORMATS)) if str(f).strip()]
    if not fmt_list or any(f not in VALID_FORMATS for f in fmt_list):
        raise Problem(422, tr("formats 必须是 {formats} 的非空子集", formats=VALID_FORMATS))
    fmt_list = list(dict.fromkeys(fmt_list))

    export_auth = paid_export.authorize_export(
        store,
        target=f"deliver_{'_'.join(eng_list)}",
        asset_ids=[source_asset_id] if source_asset_id else (),
        preset_ids=origin_presets or (),
    )

    sess_dir = store.root / "blender_sessions" / session_id
    src = Path(source_path) if source_path is not None else (sess_dir / "scene.blend")
    if not src.is_file():
        raise Problem(404, tr("找不到待交付的模型文件：{src}", src=src))

    safe_base = re.sub(r"[^A-Za-z0-9_-]", "_", str(name or session_id)).strip("_")[:48] or "Asset"
    ts = int(time.time())
    out_dir = store.root / "deliverables" / f"{safe_base}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = _make_stage_tempdir(store, f"deliver_{session_id}_")
    try:
        work_blend = tmp_dir / "lod0_work.blend"
        preview_glb = tmp_dir / "lod0_pre.glb"

        prep = _run_deliver_bridge(
            store,
            src,
            {
                "stage": "prepare",
                "target_length": target_length,
                "work_blend_path": str(work_blend),
                "preview_glb_path": str(preview_glb),
                "optimize_quads": False,
            },
            tmp_dir,
            "prepare",
        )
        lod0 = prep["lod0"]
        final_longest = float(prep["finalLongest"])

        # Load saved iso camera if present for post-retopo score guard
        iso_cam_file = sess_dir / "iso_camera.json"
        iso_camera = None
        if iso_cam_file.is_file():
            iso_camera = json.loads(iso_cam_file.read_text(encoding="utf-8"))

        retopo_log: dict[str, Any] = {
            "triggered": False,
            "attempts": [],
            "overBudgetPct": 0.0,
            "overBudgetReason": None,
        }

        needs_retopo = (
            int(lod0["triangles"]) > budget["maxTriangles"]
            or float(lod0["quadRatio"]) < budget["quadRatioMin"]
        )

        if needs_retopo:
            retopo_log["triggered"] = True
            baseline_iso = None
            if ref_4view_path and Path(ref_4view_path).is_file() and iso_camera:
                try:
                    baseline_iso = _score_iso_blend(store, work_blend, ref_4view_path, iso_camera, sess_dir, tmp_dir, "base")
                except Exception as exc:
                    raise Problem(500, tr("重拓扑前的斜视评分失败，无法做防掉分检查：{exc}", exc=exc)) from exc
                retopo_log["baselineIsoScore"] = baseline_iso
                retopo_log["isoGuard"] = {"ran": True}
            else:
                missing = tr("参考四视图") if not (ref_4view_path and Path(ref_4view_path).is_file()) else tr("会话里对齐过的斜视相机（先做 fit_iso_camera）")
                retopo_log["isoGuard"] = {"ran": False, "reason": tr("缺少{missing}，重拓扑后没有做斜视防掉分检查", missing=missing)}

            best_candidate: dict[str, Any] | None = None
            target_tris = min(int(lod0["triangles"]), budget["maxTriangles"]) if int(lod0["triangles"]) > budget["maxTriangles"] else max(400, int(lod0["triangles"]))

            for attempt in range(1, budget["maxRetopoRetries"] + 1):
                # blender_refine quad_retopo rejects targetFaces < 500; clamp so low-poly meshes still reach
                # Quadriflow. Over-budget results are reported through overBudgetPct.
                target_quads = max(_QUAD_RETOPO_MIN_FACES, int(round(target_tris / 2.0)))
                cand_glb = tmp_dir / f"retopo_a{attempt}.glb"
                cand_raw_blend = tmp_dir / f"retopo_raw_a{attempt}.blend"
                cand_blend = tmp_dir / f"retopo_a{attempt}.blend"
                cand_prep_glb = tmp_dir / f"lod0_a{attempt}.glb"
                refine_args = {
                    "op": "quad_retopo",
                    "targetFaces": target_quads,
                    "preserveSharp": True,
                    "bakeMaps": True,
                    "optimizeTopology": True,
                    # Bake at the size the engine textures are packed at: a 1024 bake enlarged afterwards
                    # throws away the detail the base colour was painted with.
                    "bakeResolution": max(512, min(4096, compute_texture_size(
                        final_longest, budget["texelDensity"], budget["texMax"]))),
                    "saveBlendPath": str(cand_raw_blend),
                }
                # Quadriflow only. A failed solve is recorded and retried at a larger target (the solver can
                # fail at one density and succeed at another); there is no silent switch to another method.
                try:
                    blender.run(
                        bridge_scripts() / "blender_refine.py",
                        [preview_glb, cand_glb, json.dumps(refine_args, ensure_ascii=False)],
                        cwd=tmp_dir,
                        what=tr("四边面重拓扑(第{attempt}次)", attempt=attempt),
                        writes=[cand_raw_blend],
                        limit="wait.blender_retopo",
                        reads=[preview_glb],
                        store=store,
                    )
                    cand_prep = _run_deliver_bridge(
                        store,
                        cand_raw_blend,
                        {
                            "stage": "prepare",
                            "target_length": final_longest,
                            "work_blend_path": str(cand_blend),
                            "preview_glb_path": str(cand_prep_glb),
                            "optimize_quads": False,
                        },
                        tmp_dir,
                        f"prep_a{attempt}",
                    )
                    cand_lod0 = cand_prep["lod0"]
                    cand_iso = None
                    if baseline_iso is not None and ref_4view_path and iso_camera:
                        cand_iso = _score_iso_blend(store, cand_blend, ref_4view_path, iso_camera, sess_dir, tmp_dir, f"a{attempt}")
                    drop = (baseline_iso - cand_iso) if (baseline_iso is not None and cand_iso is not None) else 0.0
                except Exception as exc:
                    retopo_log["attempts"].append({"attempt": attempt, "targetFaces": target_quads, "error": str(exc)})
                    if isinstance(exc, blender.TimedOut):  # more faces take longer still
                        break
                    target_tris = int(round(target_tris * budget["retopoBudgetBumpFactor"]))
                    continue

                retopo_log["attempts"].append(
                    {
                        "attempt": attempt,
                        "targetFaces": target_quads,
                        "triangles": int(cand_lod0["triangles"]),
                        "quadRatio": float(cand_lod0["quadRatio"]),
                        "isoScore": cand_iso,
                        "isoDrop": round(drop, 2),
                    }
                )
                cand_obj = {
                    "blend": cand_blend,
                    "glb": cand_prep_glb,
                    "lod0": cand_lod0,
                    "isoDrop": drop,
                    "isoScore": cand_iso,
                }
                if best_candidate is None or (
                    float(cand_lod0["quadRatio"]) >= budget["quadRatioMin"]
                    and (
                        float(best_candidate["lod0"]["quadRatio"]) < budget["quadRatioMin"]
                        or drop < best_candidate["isoDrop"] - 1e-4
                    )
                ):
                    best_candidate = cand_obj

                # Accept immediately if quadRatio meets target AND iso score drop <= maxIsoScoreDrop
                if float(cand_lod0["quadRatio"]) >= budget["quadRatioMin"] and drop <= budget["maxIsoScoreDrop"]:
                    break
                # Bump target face budget by +25% and retry
                target_tris = int(round(target_tris * budget["retopoBudgetBumpFactor"]))

            if best_candidate is None:
                errs = "；".join(tr("第{attempt}次（目标 {targetFaces} 面）：{error}", attempt=a.get('attempt'), targetFaces=a.get('targetFaces'), error=a.get('error')) for a in retopo_log["attempts"])
                raise Problem(500, tr("Quadriflow 四边面重拓扑全部失败，未交付：{errs}", errs=errs))
            if float(best_candidate["lod0"]["quadRatio"]) < budget["quadRatioMin"]:
                raise Problem(
                    500,
                    tr("四边面重拓扑后四边面占比只有 {ratio}，低于要求的 {quadRatioMin}，未交付", ratio=f"{float(best_candidate['lod0']['quadRatio']):.3f}", quadRatioMin=budget['quadRatioMin']),
                )
            work_blend, preview_glb = best_candidate["blend"], best_candidate["glb"]
            lod0 = best_candidate["lod0"]

        # Record over-budget percentage if LOD0 still exceeds budget
        if int(lod0["triangles"]) > budget["maxTriangles"]:
            over_pct = round(100.0 * (int(lod0["triangles"]) - budget["maxTriangles"]) / float(max(1, budget["maxTriangles"])), 2)
            retopo_log["overBudgetPct"] = over_pct
            retopo_log["overBudgetReason"] = (
                tr("LOD0 三角面数（{triangles}）超过 {label}（{platform}）预算 {maxTriangles} 约 {over_pct}%，已保留保真度最优结果", triangles=lod0['triangles'], label=budget['label'], platform=budget['platform'], maxTriangles=budget['maxTriangles'], over_pct=f"{over_pct:.1f}")
            )

        tex_size = compute_texture_size(final_longest, budget["texelDensity"], budget["texMax"])
        raw_tex_info, _ = texture_sets.of_glb(preview_glb, tmp_dir / "raw_textures", name or safe_base)
        packed_textures = pack_engine_textures(raw_tex_info, tex_size, out_dir, eng_list, glb="glb" in fmt_list)

        exp = _run_deliver_bridge(
            store,
            work_blend,
            {
                "stage": "export",
                "out_dir": str(out_dir),
                "base_name": safe_base,
                "engines": eng_list,
                "formats": fmt_list,
                "lod_ratios": budget["lodLevels"],
                "collision": bool(collision),
                "collider_max_faces": budget["colliderMaxFaces"],
                "packed_textures": packed_textures,
                "sets": [{"materials": row["materials"], "alphaMode": row["alphaMode"], "alphaCutoff": row.get("alphaCutoff"), "glow": row["scalars"]["emission_strength"]} for row in raw_tex_info["sets"]],
            },
            tmp_dir,
            "export",
        )

        files_out = list(exp.get("files") or [])
        failed_files = [f for f in files_out if not f.get("passed")]
        if failed_files:
            reasons = [f"{f['engine']}/{f['format']}: {'; '.join(told(f['check']['reasons']))}" for f in failed_files]
            raise Problem(500, tr("交付文件重导核验未通过：{reasons}", reasons=" | ".join(reasons)))

        for f in files_out:
            fp = Path(str(f.get("path") or ""))
            if not fp.is_file():
                continue
            if f.get("format") == "glb" or fp.suffix.lower() == ".glb":
                export_auth.stamp_glb_file(fp, asset_id=source_asset_id or "")
            elif f.get("format") == "gltf" or fp.suffix.lower() == ".gltf":
                export_auth.stamp_gltf_file(fp)
        format_notices: list[str] = []
        for f in files_out:
            f["notices"] = told(f["notices"])
            format_notices += [said for said in f["notices"] if said not in format_notices]

        primary = next((f for f in files_out if f["format"] == "glb"), None)
        primary_glb = Path(primary["path"]) if primary else preview_glb
        # Every file has a material for each texture set, in their order. Says for each which one of the stored GLB it is.
        stored = materials_apart.opened(primary_glb)
        stored_names = primary["materials"] if primary else [s["materials"][0] for s in raw_tex_info["sets"]]
        for f in files_out:
            own, f["materials"] = f["materials"], dict(zip(f["materials"], stored_names))
            if (f["engine"], f["format"]) == ("unity", "fbx"):
                names, unclear = unity_model.of_delivered(stored, f["materials"])
                made, said = unity_model.package(stored, dict.fromkeys(own, names[""]) if "" in names else names, Path(f["path"]), source_asset_id or session_id, title=name or safe_base)
                f["materialFiles"] = [str(file) for file in made]
                format_notices += [*unclear, *said]
        for kind in materials_apart.FILES:
            if any(f["format"] == kind and not f.get("materialFiles") for f in files_out):
                format_notices += materials_apart.unsaid(stored.gltf, name or safe_base, kind)

        licence_line = export_auth.report_line()
        licence_fields = export_auth.manifest_fields()
        (out_dir / "delivery_manifest.json").write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    **licence_fields,
                    "licenceNotice": licence_line,
                    "notices": format_notices,
                    "engines": eng_list,
                    "formats": fmt_list,
                    "files": [
                        {
                            "engine": f["engine"],
                            "format": f["format"],
                            "path": f["path"],
                            "triangles": f.get("triangles"),
                            **({"notices": f["notices"]} if f["notices"] else {}),
                        }
                        for f in files_out
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        # Import primary GLB into asset library for viewport preview & publish linkage
        paid_origins = [p["assetId"] for p in export_auth.paid_presets] or None
        asset_rec = _import_asset(
            store,
            primary_glb,
            source="agent_deliver",
            parent_id=source_asset_id,
            origin_presets=paid_origins,
            operation={
                "kind": "deliver",
                "sessionId": session_id,
                "category": budget["category"],
                "platform": budget["platform"],
                "deliverablesDir": str(out_dir),
                "files": [
                    {"engine": f["engine"], "format": f["format"], "path": f["path"], "triangles": f["triangles"], "lodCount": f["lodCount"],
                     "materials": f["materials"]}
                    for f in files_out
                ],
            },
            name=name or safe_base,
        )
        updated_asset = store.update_asset_meta(
            asset_rec["id"],
            name=name or safe_base,
            category="scene_prop",
            tags=["deliver", budget["category"], budget["platform"], *eng_list],
        )

        from . import material_process as _mat_proc

        texels_pm = None
        set_count = raw_tex_info["textureSets"]
        audit_checks = None
        uv_quality = None
        diagnostics_paths = None
        if primary_glb and primary_glb.is_file():
            dens = _mat_proc.measure_glb_texel_density(primary_glb)
            texels_pm = dens.get("texelsPerMetre")
            if dens.get("textureSets"):
                set_count = int(dens["textureSets"])
            from .delivery_audit import audit_delivery as _audit_delivery

            audit_rep = _audit_delivery(primary_glb, diagnostics_dir=out_dir / "diagnostics")
            audit_checks = audit_rep.get("colorChecks")
            uv_quality = audit_rep.get("uvQuality")
            diagnostics_paths = audit_rep.get("diagnostics")
        uv_notices = [f"UV: {d}" for d in (uv_quality.get("defects") or [])] if isinstance(uv_quality, dict) and not uv_quality.get("passed") else []
        notices = list(dict.fromkeys(
            n for n in ((retopo_log.get("isoGuard") or {}).get("reason"), licence_line, *format_notices, *uv_notices) if n
        ))
        engine_caps = {
            eng: ENGINE_MATERIAL_CAPABILITIES[eng]
            for eng in eng_list
            if eng in ENGINE_MATERIAL_CAPABILITIES
        }
        caps_path = out_dir / "material_capabilities.json"
        caps_path.write_text(json.dumps(engine_caps, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "ok": True,
            **licence_fields,
            "licenceNotice": licence_line,
            "outputDir": str(out_dir),
            "assetId": updated_asset["id"],
            "engineCapabilities": engine_caps,
            "engineCapabilitiesPath": str(caps_path),
            "budget": {
                "category": budget["category"],
                "label": budget["label"],
                "platform": budget["platform"],
                "maxTriangles": budget["maxTriangles"],
                "texSize": tex_size,
                "texelDensity": budget["texelDensity"],
            },
            "texelsPerMetre": texels_pm,
            "textureSets": set_count,
            "colorChecks": audit_checks,
            "uvQuality": uv_quality,
            "diagnostics": diagnostics_paths,
            "lod0": lod0,
            "retopo": retopo_log,
            "overBudgetPct": retopo_log["overBudgetPct"],
            "overBudgetReason": retopo_log["overBudgetReason"],
            "notices": notices,
            "files": files_out,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
