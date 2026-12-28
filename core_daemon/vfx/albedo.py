"""Freeze glTF base colour, metallic-roughness, tangent normals, occlusion and surface factors with a mesh.

Ranges are in the original triangle index stream. A separately drawn surface is
always a subset of its layer, with the same transform, timing and instance table.
"""
from __future__ import annotations

import base64
import math

import numpy as np
from PIL import Image

from .. import image_limits, materials_apart, texture_sets
from ..formats import SpecError, keys_of
from . import images


def requested(layer):
    if not isinstance(layer, dict) or not isinstance(layer.get("look"), dict):
        return False
    mask = layer["look"].get("mask")
    return isinstance(mask, dict) and mask.get("type") == "albedo"


def shape_of(layer):
    if layer.get("kind") == "mesh":
        return layer.get("shape")
    if layer.get("kind") == "particles":
        draw = layer.get("draw")
        if isinstance(draw, dict) and draw.get("type") == "solid":
            return draw.get("shape")
    return None


def _texture(doc, use, mode, title, role):
    data = doc.gltf
    index = use.get("index") if isinstance(use, dict) else None
    if type(index) is not int or not 0 <= index < len(data.get("textures", [])):
        raise ValueError(f"{role}.index 没有指向 glTF 中的贴图：{index}")
    source = data["textures"][index]
    uv, scale, offset, angle = materials_apart.lies(use)
    if uv != 0:
        raise ValueError(f"{role} 使用 TEXCOORD_{uv}，特效网格只保留 TEXCOORD_0，需要先烘焙到第一套 UV")
    if "sampler" in source:
        slot = source["sampler"]
        if type(slot) is not int or not 0 <= slot < len(data.get("samplers", [])):
            raise ValueError(f"{role} 的 sampler 索引无效：{slot}")
        sampler = data["samplers"][slot]
    else:
        sampler = {}
    # glTF defaults to REPEAT. The effect material has one wrap switch, for both directions.
    wrap = [sampler.get(k, 10497) for k in ("wrapS", "wrapT")]
    if not all(v in (10497, 33071, 33648) for v in wrap) or (33071 in wrap and wrap[0] != wrap[1]):
        raise ValueError(f"{role} 采样 {wrap} 无法用同一个平铺开关表示，请先将两个方向烘焙为相同的边界方式")
    raw, _ = materials_apart.picture(doc, materials_apart.image_of(source), title)
    with image_limits.open_texture(raw) as original:
        image = original.convert("RGBA")
    if mode == "OPAQUE":
        image.putalpha(255)
    if role == "occlusionTexture":
        image = image.getchannel("R").convert("RGBA")
    # Mirrored repeat has a period of two. Store one whole period, and halve that UV.
    period = [1, 1]
    for axis in range(2):
        if wrap[axis] == 33648:
            period[axis] = 2
            size = list(image.size)
            size[axis] *= 2
            if max(size) > image_limits.MAX_TEXTURE_SIDE:
                raise ValueError(f"镜像平铺展开为 {size}，超过显卡的 {image_limits.MAX_TEXTURE_SIDE} 像素上限")
            dest = Image.new("RGBA", tuple(size))
            dest.paste(image)
            dest.paste(image.transpose((Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM)[axis]),
                       (image.width, 0) if axis == 0 else (0, image.height))
            image = dest
    c, s = math.cos(angle), math.sin(angle)
    matrix = [c * scale[0] / period[0], -s * scale[1] / period[0], offset[0] / period[0],
              s * scale[0] / period[1], c * scale[1] / period[1], offset[1] / period[1]]
    return {"url": images.DATA_URL + base64.b64encode(materials_apart.png(image)).decode("ascii"),
            "repeat": wrap[0] != 33071, "matrix": matrix}


def _surface(doc, material, title):
    for key in ("normalTexture", "occlusionTexture"):
        if key in material and not isinstance(material[key], dict):
            raise ValueError(f"{key} 需要 glTF 贴图引用")
    factors = texture_sets.factors(material)
    mode, cutoff = material.get("alphaMode", "OPAQUE"), material.get("alphaCutoff", 0.5)
    if mode not in ("MASK", "OPAQUE", "BLEND"):
        raise ValueError(f"不认识的 alphaMode {mode}，可用值为 MASK、OPAQUE、BLEND")
    alpha = factors["alpha"]
    pbr = material.get("pbrMetallicRoughness", {})
    use = pbr.get("baseColorTexture")
    out = dict(color=factors["albedo"], roughness=factors["roughness"], metallic=factors["metallic"], spans=[])
    if use is not None:
        out.update(_texture(doc, use, mode, title, "baseColorTexture"))
        if mode == "MASK":
            out["cutout"] = [alpha, cutoff]
    if mode == "MASK":
        alpha = 1.0 if use is not None or alpha >= cutoff else 0.0
    if "metallicRoughnessTexture" in pbr:
        out["metalRough"] = _texture(doc, pbr["metallicRoughnessTexture"], "OPAQUE", title, "metallicRoughnessTexture")
    if "normalTexture" in material:
        out["detailNormal"] = dict(_texture(doc, material["normalTexture"], "OPAQUE", title, "normalTexture"), scale=factors["normal"])
    if "occlusionTexture" in material:
        out["occlusion"] = dict(_texture(doc, material["occlusionTexture"], "OPAQUE", title, "occlusionTexture"), strength=factors["ao"])
    out["alpha"] = alpha
    return out


def read(model, title):
    surfaces = {}
    offset = 0
    for primitive, _, faces in model.parts:
        if not faces.size:
            continue
        index = primitive.get("material")
        if index is not None and (type(index) is not int or index < 0):
            raise ValueError(f"底色材质索引无效：{index}")
        if index not in surfaces:
            # An unassigned primitive uses glTF's specified default material.
            material = model.doc.gltf["materials"][index] if index is not None else {}
            surfaces[index] = _surface(model.doc, material, title)
        part = surfaces[index]
        if part.keys() & {"url", "metalRough", "detailNormal", "occlusion"} and "TEXCOORD_0" not in primitive["attributes"]:
            raise ValueError(f"材质 {index} 的贴图所用的图元没有 TEXCOORD_0")
        part["spans"].append([offset, faces.size])
        offset += faces.size
    return list(surfaces.values())


def check(surfaces, path, count):
    def finite(v):
        return type(v) in (float, int) and abs(v) <= float(np.finfo("f8").max)

    def fits_float(v):
        return finite(v) and abs(v) <= float(np.finfo("f4").max) and (v == 0 or np.float32(v) != 0)

    if not isinstance(surfaces, list) or not surfaces:
        raise SpecError(path, "材质表需要非空列表")
    extra = ("url", "repeat", "matrix")

    def texture(entry, where):
        m = entry["matrix"]
        if type(entry["repeat"]) is not bool or not isinstance(m, list) or len(m) != 6 or not all(fits_float(v) for v in m):
            raise SpecError(where, "贴图需要平铺布尔值和六个在 32 位浮点范围内的 UV 变换系数")
        images.check_texture({"url": entry["url"]}, where)

    spans = []
    for i, surface in enumerate(surfaces):
        at = f"{path}[{i}]"
        keys = ("color", "alpha", "roughness", "metallic", "spans")
        allowed = (*keys, *extra, "cutout", "metalRough", "detailNormal", "occlusion")
        keys_of(surface, allowed, keys, at)
        if not isinstance(surface["color"], list) or len(surface["color"]) != 3:
            raise SpecError(f"{at}.color", "需要三个线性底色分量")
        if not all(finite(v) and 0 <= v <= 1 for v in (*surface["color"], surface["alpha"], surface["roughness"], surface["metallic"])):
            raise SpecError(at, "底色、透明度、粗糙度与金属度都需要 0 到 1 的数字")
        if "cutout" in surface:
            test = surface["cutout"]
            if (not isinstance(test, list) or len(test) != 2 or not all(finite(v) for v in test)
                    or not 0 <= test[0] <= 1 or test[1] < 0 or "url" not in surface):
                raise SpecError(f"{at}.cutout", "底色裁切需要贴图、0 到 1 的 alpha 系数和非负阈值")
        if surface.keys() & set(extra):
            keys_of(surface, allowed, extra, at)
            texture(surface, at)
        for key, controls in (("metalRough", ()), ("detailNormal", ("scale",)), ("occlusion", ("strength",))):
            if key not in surface:
                continue
            source, where = surface[key], f"{at}.{key}"
            fields = (*extra, *controls)
            keys_of(source, fields, fields, where)
            texture(source, where)
            if key == "occlusion" and (not fits_float(source["strength"]) or not 0 <= source["strength"] <= 1):
                raise SpecError(f"{where}.strength", "遮蔽强度应为 0 到 1 之间可用 32 位浮点数表示的数字")
            if key == "detailNormal" and not fits_float(source["scale"]):
                raise SpecError(f"{where}.scale", "法线贴图的比例需要能用 32 位浮点数表示的有限数字")
        if not isinstance(surface["spans"], list) or not surface["spans"]:
            raise SpecError(f"{at}.spans", "需要底色对应的三角面范围")
        for span in surface["spans"]:
            if not isinstance(span, list) or len(span) != 2 or not all(type(v) is int and v % 3 == 0 for v in span) or span[1] <= 0:
                raise SpecError(f"{at}.spans", "每段的起点和数量以索引为单位，需要完整的三角面")
            spans.append(span)
    end = 0
    for start, length in sorted(spans):
        if start != end:
            raise SpecError(path, "每个三角面必须恰有一种底色")
        end += length
    if end != count:
        raise SpecError(path, "底色范围与三角面数不符")


def finish_mapping(surface, key):
    """The vertices carry the base colour's transformed UV. Map to the requested
    image from that space, with V increasing down the picture as in glTF."""
    target = surface[key]["matrix"]
    if "matrix" not in surface:
        return target
    if surface["matrix"] == target:
        return [1, 0, 0, 0, 1, 0]

    def affine(m):
        return np.vstack([np.asarray(m, dtype=float).reshape(2, 3), [0, 0, 1]])

    try:
        relative = np.linalg.solve(affine(surface["matrix"]).T, affine(target).T).T[:2]
    except np.linalg.LinAlgError as exc:
        raise SpecError("look.mask", f"底色 UV 变换压扁了坐标，无法从它取样另一种 UV 变换的 {key} 贴图") from exc
    if not (np.abs(relative) <= float(np.finfo("f4").max)).all():
        raise SpecError("look.mask", f"{key} 的相对 UV 变换超出浮点范围")
    return relative.ravel().tolist()


def split(mesh, surface):
    """Extract after registration. Centring separate materials would break their shared pivot."""
    p, n, uv, indices = mesh
    which = np.concatenate([indices[start:start + count] for start, count in surface["spans"]])
    keep, local = np.unique(which, return_inverse=True)
    tex = uv[keep].copy()
    if "matrix" in surface:
        tex[:, 1] = 1 - tex[:, 1]
        matrix = np.asarray(surface["matrix"]).reshape(2, 3)
        tex[:] = tex @ matrix[:, :2].T + matrix[:, 2]
        tex[:, 1] = 1 - tex[:, 1]
        if not np.isfinite(tex).all():
            raise SpecError("look.mask", "底色 UV 变换结果超出浮点范围")
    return (p[keep], n[keep], tex, local.astype("<u4")), keep
