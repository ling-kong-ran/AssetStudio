"""The materials of a GLB as materials of Unity: those of URP or the Standard ones, and AssetStudio/Surface where these leave something
out, with their pictures in the channels that Unity reads."""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Any

import numpy as np
from PIL import Image

from ...i18n import tr
from ...store import Problem
from ...workflow.edits import _read_image_bytes
from ..glb import SHINES
from . import unity_parts as parts
from .unity_files import NONE, PICTURE, SURFACE, Flow, Ref, rgba, xyz

UNLIT, MOVED = "KHR_materials_unlit", "KHR_texture_transform"
KNOWN = {UNLIT, SHINES}
STORED = ("EXT_texture_webp", "EXT_texture_avif", "KHR_texture_basisu")  # where a texture names a picture of another kind
SIDES = {10497: 0, 33071: 1, 33648: 2}
AS_THEY_ARE = {b"\x89PNG": "png", b"\xff\xd8\xff": "jpg"}
ZERO, ONE = 8, 9
MOST_METAL = 2  # channel of a glTF picture: red occlusion, green roughness, blue metal
WAYS = {  # what a material is drawn like: its queue, how it is called for replacing shaders, and what else it sets
    "OPAQUE": (-1, "Opaque", {}, ()),
    "MASK": (2450, "TransparentCutout", {"_AlphaClip": 1, "_AlphaToMask": 1, "_Mode": 1}, ("_ALPHATEST_ON",)),
    "BLEND": (3000, "Transparent", {"_Surface": 1, "_Mode": 2, "_SrcBlend": 5, "_DstBlend": 10, "_SrcBlendAlpha": 1, "_DstBlendAlpha": 10, "_ZWrite": 0, "_BlendModePreserveSpecular": 0}, ()),
}
NAMES = {  # what the Standard shader calls otherwise than URP
    "_BaseMap": "_MainTex", "_BaseColor": "_Color", "_Smoothness": "_Glossiness", "_METALLICSPECGLOSSMAP": "_METALLICGLOSSMAP", "_SURFACE_TYPE_TRANSPARENT": "_ALPHABLEND_ON",
    "_EnvironmentReflections": "_GlossyReflections", "_ENVIRONMENTREFLECTIONS_OFF": "_GLOSSYREFLECTIONS_OFF",
}
OLD = {key: NAMES[key] for key in ("_BaseMap", "_BaseColor")}  # which the materials of URP say under both names
# What a Lit material of URP holds beside what is said here. Unity adds it when it saves one, and then nobody could tell that from a change.
LIT_PICTURES = ("_BaseMap", "_BumpMap", "_DetailAlbedoMap", "_DetailMask", "_DetailNormalMap", "_EmissionMap", "_MainTex", "_MetallicGlossMap", "_OcclusionMap", "_ParallaxMap", "_SpecGlossMap",
                "unity_Lightmaps", "unity_LightmapsInd", "unity_ShadowMasks")
LIT_VALUES = {
    **dict.fromkeys(("_AddPrecomputedVelocity", "_AlphaClip", "_AlphaToMask", "_Blend", "_ClearCoatMask", "_ClearCoatSmoothness", "_DstBlend", "_DstBlendAlpha", "_GlossMapScale", "_Glossiness",
                     "_GlossyReflections", "_QueueOffset", "_SmoothnessTextureChannel", "_Surface"), 0),
    **dict.fromkeys(("_BlendModePreserveSpecular", "_BumpScale", "_DetailAlbedoMapScale", "_DetailNormalMapScale", "_EnvironmentReflections", "_OcclusionStrength", "_ReceiveShadows",
                     "_SpecularHighlights", "_SrcBlend", "_SrcBlendAlpha", "_WorkflowMode", "_XRMotionVectorsPass", "_ZWrite"), 1), "_Parallax": 0.005}
LIT_SHINE = {"_SpecColor": rgba((0.19999996, 0.19999996, 0.19999996))}


class Materials:
    """The materials of one GLB. `put(path, content, settings)` writes a file and says its identity, `named(group, key, wanted)` gives
    names. `shines`: what the light that materials give off by themselves is multiplied by, by their index."""

    def __init__(self, doc, folder: str, title: str, *, urp: bool, surface: Ref, put: Callable[..., str], named: Callable[[str, str, str], str], shines: Callable[[int], float]):
        self.doc, self.gltf, self.folder, self.title, self.urp, self.surface, self.put, self.named, self.shines = doc, doc.gltf, folder, title, urp, surface, put, named, shines
        self.pictures: dict[tuple, Ref] = {}
        self.lost: dict[str, set[str]] = {}  # what Unity does not show, by material

    def all(self, wanted: dict[str, tuple[int, bool]]) -> dict[str, Ref]:
        """`wanted`: {name in the FBX: (index, whether the colours of the points count)}."""
        return {name: self.material(*one) for name, one in wanted.items()}

    def called(self, index: int, colored: bool = False) -> str:
        rows = self.gltf.get("materials", [])
        own = rows[index].get("name") if index < len(rows) else None
        name = own or f"{self.title}_{index}"
        return self.named(f"material of {self.title}", f"{index} {name}{' painted' * colored}", name)

    def material(self, index: int, colored: bool) -> Ref:
        rows, stem = self.gltf.get("materials", []), self.called(index, colored)
        about = rows[index] if index < len(rows) else {}
        metal, more = about.get("pbrMetallicRoughness", {}), about.get("extensions", {})
        self.lost.setdefault(about.get("name") or stem, set()).update(key for key in more if key not in KNOWN)
        twofold, unlit = bool(about.get("doubleSided")), UNLIT in more
        base, glow = metal.get("baseColorFactor", [1, 1, 1, 1]), np.array(about.get("emissiveFactor", [0, 0, 0]), float) * more.get(SHINES, {}).get("emissiveStrength", 1)
        queue, kind, floats, words = WAYS[about.get("alphaMode", "OPAQUE")]
        own = colored or twofold or self.urp and kind == "Transparent"  # which casts no shadow with the shader of URP
        floats = {"_Cull": 0 if twofold else 2, "_Cutoff": about.get("alphaCutoff", 0.5), "_Metallic": metal.get("metallicFactor", 1), "_Smoothness": 1 - metal.get("roughnessFactor", 1), **floats}
        words, textures = {*words, *(["_SURFACE_TYPE_TRANSPARENT"] if kind == "Transparent" else [])}, {}
        colors = {"_BaseColor": rgba(parts.written(base[:3]), base[3])}

        def use(prop: str, said: dict[str, Any] | None, role: str, **more: Any) -> bool:
            if said is not None:
                textures[prop] = (self.picture(said, stem, role, **more), *self.moved(said, about))
            return said is not None

        use("_BaseMap", metal.get("baseColorTexture"), "color")
        if unlit:
            glow, words, floats = np.array(base[:3], float), {*words, "_SPECULARHIGHLIGHTS_OFF", "_ENVIRONMENTREFLECTIONS_OFF"}, {**floats, "_SpecularHighlights": 0, "_EnvironmentReflections": 0, "_Metallic": 0}
            colors["_BaseColor"] = rgba((0, 0, 0), base[3])
            use("_EmissionMap", metal.get("baseColorTexture"), "color")
            words |= {"_PAINTED_EMISSION"} if colored else set()
        else:
            glow = glow * self.shines(index)
            if use("_MetallicGlossMap", metal.get("metallicRoughnessTexture"), "metal", factors=(floats["_Metallic"], 1 - floats["_Smoothness"])):
                words, floats = {*words, "_METALLICSPECGLOSSMAP"}, {**floats, "_Smoothness": 1, "_GlossMapScale": 1}
            shaded = about.get("occlusionTexture")
            if shaded and self.source(shaded) == self.source(metal.get("metallicRoughnessTexture")):
                textures["_OcclusionMap"] = textures["_MetallicGlossMap"]
            else:
                use("_OcclusionMap", shaded, "occlusion")
            if shaded:
                words, floats = {*words, "_OCCLUSIONMAP"}, {**floats, "_OcclusionStrength": shaded.get("strength", 1)}
            if use("_BumpMap", about.get("normalTexture"), "normal"):
                words, floats = {*words, "_NORMALMAP"}, {**floats, "_BumpScale": about["normalTexture"].get("scale", 1)}
            if glow.any():
                use("_EmissionMap", about.get("emissiveTexture"), "glow")
        if glow.any():
            words.add("_EMISSION")
        colors["_EmissionColor"] = rgba(glow)
        if self.urp or own:
            shader = self.surface if own else parts.URP_LIT
            floats = {key: value for key, value in floats.items() if key != "_Mode"}
            if not own:
                textures, colors = ({**row, **{OLD[key]: value for key, value in row.items() if key in OLD}} for row in (textures, colors))
                textures, floats, colors = dict.fromkeys(LIT_PICTURES, (NONE, None, None)) | textures, LIT_VALUES | floats, LIT_SHINE | colors
        else:
            shader = parts.STANDARD
            floats["_Metallic"] = float(parts.written(floats["_Metallic"]))
            textures, floats, colors = ({NAMES.get(key, key): value for key, value in row.items()} for row in (textures, floats, colors))
            words = {NAMES.get(word, word) for word in words} - {"_OCCLUSIONMAP"}
        content = parts.material(stem, shader, textures=textures, floats=floats, colors=colors, keywords=words, tags={"RenderType": kind}, queue=queue, glows=bool(glow.any()), both_sides=twofold,
                                 off=("MOTIONVECTORS", *(["DepthOnly"] if kind == "Transparent" else [])) if self.urp else (), versioned=self.urp and not own)
        return Ref(SURFACE, self.put(f"{self.folder}/{stem}.mat", content, parts.native(SURFACE)), 2)

    def moved(self, said: dict[str, Any], about: dict[str, Any]) -> tuple[Flow, Flow]:
        """The scale and the offset of a picture. Unity counts from the lower edge."""
        change = said.get("extensions", {}).get(MOVED, {})
        first = about.get("pbrMetallicRoughness", {}).get("baseColorTexture") or said
        if change.get("rotation") or change.get("texCoord", said.get("texCoord", 0)) or change != first.get("extensions", {}).get(MOVED, {}):
            self.lost[about.get("name") or self.called(self.gltf["materials"].index(about))].add(MOVED)
        scale, offset = change.get("scale", (1, 1)), change.get("offset", (0, 0))
        return xyz(scale), xyz((offset[0], 1 - offset[1] - scale[1]))

    # ------------------------------------------------------------------------------------------------------- pictures
    def source(self, said: dict[str, Any] | None) -> tuple | None:
        """(the picture of a texture, how it goes on at its edges)."""
        if said is None:
            return None
        row = self.gltf["textures"][said["index"]]
        sampler = self.gltf["samplers"][row["sampler"]] if "sampler" in row else {}
        image = next((row["extensions"][key]["source"] for key in STORED if key in row.get("extensions", {})), row.get("source"))
        return image, (SIDES[sampler.get("wrapS", 10497)], SIDES[sampler.get("wrapT", 10497)])

    def picture(self, said: dict[str, Any], stem: str, role: str, *, factors: tuple[float, float] = (1, 1)) -> Ref:
        image, repeat = self.source(said)
        key = (image, repeat, {"glow": "color"}.get(role, role), factors)
        if key not in self.pictures:
            raw, ending, channels = self.stored(image), None, parts.AS_IT_IS
            if role == "occlusion":
                channels = (ZERO, 0, ZERO, ONE)
            elif role == "metal":
                metal, rough = factors
                if metal in (0, 1) and rough == 1:  # as it is, with the channels in the order of Unity
                    channels = (MOST_METAL if metal else ZERO, *parts.METAL_FIRST[1:])
                else:
                    raw, channels = _with_factors(raw, metal, rough), parts.METAL_FIRST
            ending = next((end for begin, end in AS_THEY_ARE.items() if raw.startswith(begin)), None)
            if ending is None:
                raw, ending = _png(self.opened(raw)), "png"
            path = f"{self.folder}/{self.named(f'picture of {self.title}', f'{stem} {role}', f'{stem}_{role}')}.{ending}"
            self.pictures[key] = Ref(PICTURE, self.put(path, raw, parts.texture(color=role in ("color", "glow"), normal=role == "normal", repeat=repeat, channels=channels)), 3)
        return self.pictures[key]

    def stored(self, image: int) -> bytes:
        return bytes(_read_image_bytes(self.doc, image))

    def opened(self, raw: bytes) -> Image.Image:
        try:
            return Image.open(io.BytesIO(raw))
        except OSError as exc:
            raise Problem(422, tr("模型「{name}」里有一张贴图的格式 Unity 用不了，也没法转换。请先把它的贴图转成 PNG 或 JPEG。", name=PurePosixPath(self.folder).name), code="SCENE_PICTURE") from exc


def _with_factors(raw: bytes, metal: float, rough: float) -> bytes:
    with Image.open(io.BytesIO(raw)) as picture:
        rows = np.asarray(picture.convert("RGB")).astype(float)
    return _png(Image.fromarray(np.rint(rows * (1, rough, metal)).astype("u1")))


def _png(picture: Image.Image) -> bytes:
    out = io.BytesIO()
    picture.save(out, "PNG")
    return out.getvalue()
