"""The materials of a GLB as materials of Unity: those of URP or the Standard ones, and AssetStudio/Surface where these leave something
out, with their pictures in the channels that Unity reads."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from ..engine_place import SHARED, Shared, bridge_scripts, plain_name, unity_guid
from ..i18n import tr
from ..materials_apart import SETS, image_of, lies, light, picture as stored, png
from ..scene_design.glb import SHINES
from .files import MAIN_SCRIPT, NONE, PICTURE, SURFACE, Asset, Flow, Ref, behaviour, native, rgba, xyz

SHADERS = "Assets/AssetStudioMaterials"  # where the shader lies that everything of ours in a project shares
OWN = Ref(4800000, unity_guid(SHARED, SHADERS, "Surface.shader"))
URP_LIT = Ref(4800000, "933532a4fcc9baf4fa0491de14d08ed7", 3)
STANDARD = Ref(46, "0000000000000000f000000000000000", 0)
VERSIONED, VERSION = "d0353a89b1f911e48b9e16bdc9f2e058", 10  # of URP 17.3, or URP takes the material for an older one and rewrites it
UNLIT = "KHR_materials_unlit"
KNOWN = {UNLIT, SHINES}
SIDES = {10497: 0, 33071: 1, 33648: 2}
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


def shaders() -> Shared:
    root = bridge_scripts() / "materials" / "unity"
    return Shared(SHADERS, {name: root / name for name in ("Surface.shader", "Surface.hlsl")})


def written(linear) -> np.ndarray:
    """Light as Unity keeps it in most of its colours."""
    linear = np.maximum(np.asarray(linear, float), 0)
    return np.where(linear > 1, linear ** (1 / 2.2), np.where(linear <= 0.0031308, linear * 12.92, 1.055 * np.maximum(linear, 1e-9) ** (1 / 2.4) - 0.055))


def material(name: str, shader: Ref, *, textures: Mapping[str, tuple[Ref, Flow | None, Flow | None]] = {}, floats: Mapping[str, float] = {}, colors: Mapping[str, Flow] = {}, keywords: Iterable[str] = (),
             tags: Mapping[str, str] = {}, queue: int = -1, off: Iterable[str] = (), glows: bool = False, both_sides: bool = False, versioned: bool = False) -> bytes:
    """`textures`: {property: (picture, scale, offset)}. `off`: passes that are not drawn. `versioned`: a material of a shader of URP."""
    one, none = xyz((1, 1)), xyz((0, 0))
    asset = Asset()
    asset.put("Material", SURFACE, {
        "serializedVersion": 8, "m_ObjectHideFlags": 0, "m_Name": name, "m_Shader": shader, "m_Parent": NONE, "m_ModifiedSerializedProperties": 0, "m_ValidKeywords": sorted(keywords), "m_InvalidKeywords": [],
        "m_LightmapFlags": 2 if glows else 4, "m_EnableInstancingVariants": 1, "m_DoubleSidedGI": both_sides, "m_CustomRenderQueue": queue, "stringTagMap": dict(tags), "disabledShaderPasses": list(off),
        "m_LockedProperties": "", "m_SavedProperties": {
            "serializedVersion": 3, "m_TexEnvs": [{key: {"m_Texture": picture, "m_Scale": scale or one, "m_Offset": offset or none}} for key, (picture, scale, offset) in sorted(textures.items())],
            "m_Ints": [], "m_Floats": [{key: value} for key, value in sorted(floats.items())], "m_Colors": [{key: value} for key, value in sorted(colors.items())]},
        "m_BuildTextureStacks": [], "m_AllowLocking": 1})
    if versioned:
        asset.add("MonoBehaviour", "version", behaviour(Ref(MAIN_SCRIPT, VERSIONED), {"version": VERSION}, hidden=11))
    return asset.text()


def _by_themselves(size: int, compressed: bool) -> list[dict[str, Any]]:
    return [{"serializedVersion": 4, "buildTarget": "DefaultTexturePlatform", "maxTextureSize": size, "resizeAlgorithm": 0, "textureFormat": -1, "textureCompression": int(compressed), "compressionQuality": 50,
             "crunchedCompression": 0, "allowsAlphaSplitting": 0, "overridden": 0, "ignorePlatformSupport": 0, "androidETC2FallbackOverride": 0, "forceMaximumCompressionQuality_BC6H_BC7": 0}]


@dataclass(frozen=True)
class Place:
    """How a picture lies on a surface, counted from its lower edge as Unity does: `scale` and `offset`, what a turned one adds to them
    as in Surface.hlsl, and the UV set it lies on."""

    scale: tuple[float, float] = (1, 1)
    offset: tuple[float, float] = (0, 0)
    turn: tuple[float, float] = (0, 0)
    uv_set: int = 0


def place(said: dict[str, Any]) -> Place:
    uv_set, (x, y), (along, down), turn = lies(said)
    cos, sin = (math.cos(turn), math.sin(turn)) if turn else (1, 0)
    return Place((cos * x, cos * y), (along + sin * y, 1 - down - cos * y), (-sin * y, sin * x) if turn else (0, 0), uv_set)


AS_IT_IS = (0, 1, 2, 3)
METAL_FIRST = (2, 0, 8, 5)  # out of occlusion, roughness and metal: metal, occlusion, nothing, and 1 - roughness


def texture(*, color: bool = True, normal: bool = False, cube: bool = False, mips: bool = True, repeat: tuple[int, int] = (0, 0), channels: tuple[int, ...] = AS_IT_IS) -> tuple[str, dict[str, Any]]:
    """`repeat`: 0 over and over, 1 not at all, 2 mirrored, for each side. `channels`: where red, green, blue and alpha come from."""
    return "TextureImporter", {
        "externalObjects": {}, "serializedVersion": 13, "mipmaps": {"mipMapMode": 0, "enableMipMap": mips, "sRGBTexture": color, "linearTexture": 0, "fadeOut": 0, "borderMipMap": 0,
                                                                    "mipMapsPreserveCoverage": 0, "alphaTestReferenceValue": 0.5, "mipMapFadeDistanceStart": 1, "mipMapFadeDistanceEnd": 3},
        "bumpmap": {"convertToNormalMap": 0, "externalNormalMap": 0, "heightScale": 0.25, "normalMapFilter": 0, "flipGreenChannel": 0}, "isReadable": 0, "streamingMipmaps": 0,
        "generateCubemap": 2 if cube else 6, "cubemapConvolution": int(cube), "seamlessCubemap": 0, "textureFormat": 1, "maxTextureSize": 16384,
        "textureSettings": {"serializedVersion": 2, "filterMode": 2 if mips and not cube else 1, "aniso": 8 if mips and not cube else 1, "mipBias": 0, "wrapU": repeat[0], "wrapV": repeat[1], "wrapW": 0}, "nPOTScale": int(cube),
        "lightmap": 0, "compressionQuality": 50, "spriteMode": 0, "alphaUsage": 1, "alphaIsTransparency": 0, "textureType": int(normal), "textureShape": 2 if cube else 1, "singleChannelComponent": 0,
        "ignorePngGamma": 0, "applyGammaDecoding": 0, "swizzle": sum(channel << 8 * i for i, channel in enumerate(channels)), "platformSettings": _by_themselves(16384, True), "userData": ""}


class Materials:
    """The materials of one GLB. `put(path, content, settings)` writes a file and says its identity, `named(group, key, wanted)` gives
    names. `shines`: what the light that materials give off by themselves is multiplied by, by their index."""

    def __init__(self, doc, folder: str, title: str, *, urp: bool, put: Callable[..., str], named: Callable[[str, str, str], str], shines: Callable[[int], float]):
        self.doc, self.gltf, self.folder, self.title, self.urp, self.put, self.named, self.shines = doc, doc.gltf, folder, title, urp, put, named, shines
        self.pictures: dict[tuple, Ref] = {}
        self.lost: dict[str, set[str]] = {}  # what Unity does not show, by material
        self.shared: list[Shared] = []  # what these materials need beside themselves

    def all(self, wanted: dict[str, tuple[int, bool]]) -> dict[str, Ref]:
        """`wanted`: {name in the FBX: (index, whether the colours of the points count)}."""
        return {name: self.material(*one) for name, one in wanted.items()}

    def differences(self) -> list[str]:
        """What to say of the materials that look other than in the app."""
        lost = [f"{name} ({', '.join(sorted(kinds))})" for name, kinds in self.lost.items() if kinds]
        return [tr("{model} 的这些材质用到了 Unity 标准材质没有的效果，看起来会和应用里不同：{names}。", model=self.title, names="、".join(lost))] if lost else []

    def called(self, index: int, colored: bool = False) -> str:
        rows = self.gltf.get("materials", [])
        own = rows[index].get("name") if index < len(rows) else None
        name = own or f"{self.title}_{index}"
        # Not by the title where a name has no letters: the next version of a model may have another one, and has to find its files.
        return self.named(f"material of {self.title}", f"{index} {name}{' painted' * colored}", name if plain_name(name) else f"Material_{index}")

    def material(self, index: int, colored: bool) -> Ref:
        rows, stem = self.gltf.get("materials", []), self.called(index, colored)
        about = rows[index] if index < len(rows) else {}
        metal, more = about.get("pbrMetallicRoughness", {}), about.get("extensions", {})
        self.lost.setdefault(about.get("name") or stem, set()).update(key for key in more if key not in KNOWN)
        twofold, unlit = bool(about.get("doubleSided")), UNLIT in more
        base, glow = metal.get("baseColorFactor", [1, 1, 1, 1]), np.array(about.get("emissiveFactor", [0, 0, 0]), float) * more.get(SHINES, {}).get("emissiveStrength", 1)
        queue, kind, floats, words = WAYS[about.get("alphaMode", "OPAQUE")]
        floats = {"_Cull": 0 if twofold else 2, "_Cutoff": about.get("alphaCutoff", 0.5), "_Metallic": metal.get("metallicFactor", 1), "_Smoothness": 1 - metal.get("roughnessFactor", 1), **floats}
        words, textures, places = {*words, *(["_SURFACE_TYPE_TRANSPARENT"] if kind == "Transparent" else [])}, {}, {}
        colors = {"_BaseColor": rgba(written(base[:3]), base[3])}

        def use(prop: str, said: dict[str, Any] | None, role: str, **more: Any) -> bool:
            if said is not None:
                textures[prop], places[prop] = self.picture(said, stem, role, **more), place(said)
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
                textures["_OcclusionMap"], places["_OcclusionMap"] = textures["_MetallicGlossMap"], place(shaded)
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
        self.lost[about.get("name") or stem].update(f"TEXCOORD_{at.uv_set}" for at in places.values() if at.uv_set >= SETS)
        # The shaders of Unity lay all pictures as the first one, on the first UV set, and in URP what can be seen through casts no shadow.
        lies = next(iter(places.values()), Place())
        own = colored or twofold or self.urp and kind == "Transparent" or {*places.values(), lies} != {Place(lies.scale, lies.offset)}
        if own:
            colors |= {f"{prop}_Turn": rgba((*at.turn, min(at.uv_set, SETS - 1)), 0) for prop, at in places.items()}
        else:
            textures, places = {"_BaseMap": NONE, **textures}, {"_BaseMap": lies, **places}
        textures = {prop: (picture, xyz(places[prop].scale), xyz(places[prop].offset)) for prop, picture in textures.items()}
        if self.urp or own:
            shader = OWN if own else URP_LIT
            self.shared = [shaders()] if own else self.shared
            floats = {key: value for key, value in floats.items() if key != "_Mode"}
            if not own:
                textures, colors = ({**row, **{OLD[key]: value for key, value in row.items() if key in OLD}} for row in (textures, colors))
                textures, floats, colors = dict.fromkeys(LIT_PICTURES, (NONE, None, None)) | textures, LIT_VALUES | floats, LIT_SHINE | colors
        else:
            shader = STANDARD
            floats["_Metallic"] = float(written(floats["_Metallic"]))
            textures, floats, colors = ({NAMES.get(key, key): value for key, value in row.items()} for row in (textures, floats, colors))
            words = {NAMES.get(word, word) for word in words} - {"_OCCLUSIONMAP"}
        content = material(stem, shader, textures=textures, floats=floats, colors=colors, keywords=words, tags={"RenderType": kind}, queue=queue, glows=bool(glow.any()), both_sides=twofold,
                                 off=("MOTIONVECTORS", *(["DepthOnly"] if kind == "Transparent" else [])) if self.urp else (), versioned=self.urp and not own)
        return Ref(SURFACE, self.put(f"{self.folder}/{stem}.mat", content, native(SURFACE)), 2)

    # ------------------------------------------------------------------------------------------------------- pictures
    def source(self, said: dict[str, Any] | None) -> tuple | None:
        """(the picture of a texture, how it goes on at its edges)."""
        if said is None:
            return None
        row = self.gltf["textures"][said["index"]]
        sampler = self.gltf["samplers"][row["sampler"]] if "sampler" in row else {}
        return image_of(row), (SIDES[sampler.get("wrapS", 10497)], SIDES[sampler.get("wrapT", 10497)])

    def picture(self, said: dict[str, Any], stem: str, role: str, *, factors: tuple[float, float] = (1, 1)) -> Ref:
        image, repeat = self.source(said)
        key = (image, repeat, {"glow": "color"}.get(role, role), factors)
        if key not in self.pictures:
            (raw, ending), channels = stored(self.doc, image, self.title), AS_IT_IS
            if role == "occlusion":
                channels = (ZERO, 0, ZERO, ONE)
            elif role == "metal":
                metal, rough = factors
                if metal in (0, 1) and rough == 1:  # as it is, with the channels in the order of Unity
                    channels = (MOST_METAL if metal else ZERO, *METAL_FIRST[1:])
                else:
                    raw, ending, channels = png(Image.fromarray(np.rint(light(raw, self.title) * (1, rough, metal)).astype("u1"))), "png", METAL_FIRST
            path = f"{self.folder}/{self.named(f'picture of {self.title}', f'{stem} {role}', f'{stem}_{role}')}.{ending}"
            self.pictures[key] = Ref(PICTURE, self.put(path, raw, texture(color=role in ("color", "glow"), normal=role == "normal", repeat=repeat, channels=channels)), 3)
        return self.pictures[key]

