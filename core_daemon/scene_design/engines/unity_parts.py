"""The components, materials, looks and import settings of Unity that a scene is made of, as Unity 6000.3 writes them."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from .unity_files import MAIN, NONE, SURFACE, Asset, Flow, Ref, behaviour, rgba, straight, xyz
from .unity_timeline import MAIN_SCRIPT

URP = "com.unity.render-pipelines.universal"
SCRIPTS = {  # of URP and the packages it brings
    "Camera data": "a79441f348de89743a2939f4d699eac1", "Light data": "474bcb49853aa07438625e644c072ee6", "Volume": "172515602e62fb746b5d573b38a5fe58",
    "VolumeProfile": "d7fd9488000d3734a9e00ee676215985", "Tonemapping": "97c23e3b12dc18c42a140437e53d3951", "ColorAdjustments": "66f335fb1ffd8684294ad653bf1c7564",
    "Bloom": "0b2db86121404754db890f4c8dfe81b2", "MotionBlur": "ccf1aba9553839d41ae37dd52e9ebcce", "DepthOfField": "c01700fd266d6914ababb731e09af2eb", "Vignette": "899c54efeace73346a0a16faa3afe726", "Pipeline": "bf2edee5c58d82540a51f03df9d42094", "Renderer": "de640fe3d0db1804a85f9fc8f5cadab6",
    "Contact shadows": "f62c9c65cf3354c93be831c8bc075510", "Material version": "d0353a89b1f911e48b9e16bdc9f2e058",
}
URP_LIT = Ref(4800000, "933532a4fcc9baf4fa0491de14d08ed7", 3)
STANDARD, PANORAMA = (Ref(at, "0000000000000000f000000000000000", 0) for at in (46, 108))
MATERIAL_VERSION = 10  # of URP 17.3, or URP takes the material for an older one and rewrites it
EVERYTHING = {"serializedVersion": 2, "m_Bits": 4294967295}


def script(name: str) -> Ref:
    return Ref(MAIN_SCRIPT, SCRIPTS[name])


def written(linear) -> np.ndarray:
    """Light as Unity keeps it in most of its colours."""
    linear = np.maximum(np.asarray(linear, float), 0)
    return np.where(linear > 1, linear ** (1 / 2.2), np.where(linear <= 0.0031308, linear * 12.92, 1.055 * np.maximum(linear, 1e-9) ** (1 / 2.4) - 0.055))


# ---------------------------------------------------------------------------------------------------------- components
def component(guid: str, fields: Mapping[str, Any]) -> dict[str, Any]:
    """The fields of a script on a GameObject."""
    return {"m_EditorHideFlags": 0, "m_Script": Ref(MAIN_SCRIPT, guid), "m_Name": "", "m_EditorClassIdentifier": "", **fields}


def camera(*, fov: float, sensor: tuple[float, float], length: float, focus: float, aperture: float, near: float, far: float) -> dict[str, Any]:
    """A camera with a lens: millimetres for `sensor` and `length`, metres for the rest."""
    return {
        "serializedVersion": 2, "m_ClearFlags": 1, "m_BackGroundColor": rgba((0, 0, 0), 0), "m_projectionMatrixMode": 2, "m_GateFitMode": 1, "m_FOVAxisMode": 0, "m_Iso": 200, "m_ShutterSpeed": 0.005,
        "m_Aperture": aperture, "m_FocusDistance": focus, "m_FocalLength": length, "m_BladeCount": 5, "m_Curvature": xyz((2, 11)), "m_BarrelClipping": 0.25, "m_Anamorphism": 0,
        "m_SensorSize": xyz(sensor), "m_LensShift": xyz((0, 0)), "m_NormalizedViewPortRect": {"serializedVersion": 2, "x": 0, "y": 0, "width": 1, "height": 1}, "near clip plane": near,
        "far clip plane": far, "field of view": fov, "orthographic": 0, "orthographic size": 5, "m_Depth": 10, "m_CullingMask": EVERYTHING, "m_RenderingPath": -1, "m_TargetTexture": NONE,
        "m_TargetDisplay": 0, "m_TargetEye": 3, "m_HDR": 1, "m_AllowMSAA": 1, "m_AllowDynamicResolution": 0, "m_ForceIntoRT": 0, "m_OcclusionCulling": 1, "m_StereoConvergence": 10,
        "m_StereoSeparation": 0.022}


def camera_data() -> dict[str, Any]:
    """What URP keeps beside a camera: this one makes its light into a picture, with smooth edges."""
    return component(SCRIPTS["Camera data"], {
        "m_RenderShadows": 1, "m_RequiresDepthTextureOption": 2, "m_RequiresOpaqueTextureOption": 2, "m_CameraType": 0, "m_Cameras": [], "m_RendererIndex": -1,
        "m_VolumeLayerMask": EVERYTHING, "m_VolumeTrigger": NONE, "m_VolumeFrameworkUpdateModeOption": 2, "m_RenderPostProcessing": 1, "m_Antialiasing": 2, "m_AntialiasingQuality": 2,
        "m_StopNaN": 0, "m_Dithering": 1, "m_ClearDepth": 1, "m_AllowXRRendering": 1, "m_AllowHDROutput": 1, "m_Version": 2})


def light(kind: str, color: Iterable[float], intensity: float, *, shadow: bool, urp: bool, reach: float = 10, angle: float = 30, inner: float = 0, bias: float = 1) -> dict[str, Any]:
    """`color` as written, `kind`: sun, spot or point; `angle` and `inner` in degrees from side to side. `bias` for URP, which counts what keeps
    a surface out of its own shadow in pixels of the shadow; the built-in pipeline counts it in metres."""
    return {
        "serializedVersion": 12, "m_Type": {"spot": 0, "sun": 1, "point": 2}[kind], "m_Color": rgba(color), "m_Intensity": intensity, "m_Range": reach, "m_SpotAngle": angle, "m_InnerSpotAngle": inner,
        "m_CookieSize2D": xyz((10, 10)), "m_Shadows": {
            "m_Type": 2 if shadow else 0, "m_Resolution": -1, "m_CustomResolution": -1, "m_Strength": 1, "m_Bias": bias if urp else 0.05, "m_NormalBias": bias if urp else 0.4, "m_NearPlane": 0.2,
            "m_CullingMatrixOverride": {f"e{row}{column}": int(row == column) for row in range(4) for column in range(4)}, "m_UseCullingMatrixOverride": 0},
        "m_Cookie": NONE, "m_DrawHalo": 0, "m_Flare": NONE, "m_RenderMode": 1, "m_CullingMask": EVERYTHING, "m_RenderingLayerMask": 1, "m_Lightmapping": 4, "m_LightShadowCasterMode": 0,
        "m_AreaSize": xyz((1, 1)), "m_BounceIntensity": 1, "m_ColorTemperature": 6570, "m_UseColorTemperature": 0, "m_BoundingSphereOverride": xyz((0, 0, 0, 0)), "m_UseBoundingSphereOverride": 0,
        "m_UseViewFrustumForShadowCasterCull": 1, "m_ForceVisible": 0, "m_ShadowRadius": 0, "m_ShadowAngle": 0, "m_LightUnit": 1, "m_LuxAtDistance": 1, "m_EnableSpotReflector": 1}


def light_data() -> dict[str, Any]:
    """What URP keeps beside a lamp: this one has soft and fine shadows where the project has them, and a bias of its own."""
    layers = {"serializedVersion": 0, "m_Bits": 1}
    return component(SCRIPTS["Light data"], {
        "m_UsePipelineSettings": 0, "m_AdditionalLightsShadowResolutionTier": 2, "m_CustomShadowLayers": 0, "m_LightCookieSize": xyz((1, 1)), "m_LightCookieOffset": xyz((0, 0)), "m_SoftShadowQuality": 3,
        "m_RenderingLayersMask": layers, "m_ShadowRenderingLayersMask": layers, "m_Version": 4, "m_LightLayerMask": 1, "m_ShadowLayerMask": 1, "m_RenderingLayers": 1, "m_ShadowRenderingLayers": 1})


def voice() -> dict[str, Any]:
    """An AudioSource that is heard the same from everywhere."""
    flat, falling = straight((0,), (0,)), straight((0, 1), (1, 0))
    return {
        "serializedVersion": 4, "OutputAudioMixerGroup": NONE, "m_audioClip": NONE, "m_Resource": NONE, "m_PlayOnAwake": 0, "m_Volume": 1, "m_Pitch": 1, "Loop": 0, "Mute": 0, "Spatialize": 0,
        "SpatializePostEffects": 0, "Priority": 128, "DopplerLevel": 0, "MinDistance": 1, "MaxDistance": 500, "Pan2D": 0, "rolloffMode": 0, "BypassEffects": 0, "BypassListenerEffects": 0,
        "BypassReverbZones": 0, "rolloffCustomCurve": falling, "panLevelCustomCurve": flat, "spreadCustomCurve": flat, "reverbZoneMixCustomCurve": straight((0,), (1,))}


def animator() -> dict[str, Any]:
    return {"serializedVersion": 7, "m_Avatar": NONE, "m_Controller": NONE, "m_CullingMode": 0, "m_UpdateMode": 0, "m_ApplyRootMotion": 0, "m_LinearVelocityBlending": 0, "m_StabilizeFeet": 0,
            "m_AnimatePhysics": 0, "m_WarningMessage": "", "m_HasTransformHierarchy": 1, "m_AllowConstantClipSamplingOptimization": 1, "m_KeepAnimatorStateOnDisable": 0,
            "m_WriteDefaultValuesOnDisable": 0}


def follows(transform: int) -> dict[str, Any]:
    """A PositionConstraint: goes where another object goes, and keeps its own turn and size."""
    return {"serializedVersion": 2, "m_Weight": 1, "m_TranslationAtRest": xyz((0, 0, 0)), "m_TranslationOffset": xyz((0, 0, 0)), "m_AffectTranslationX": 1, "m_AffectTranslationY": 1,
            "m_AffectTranslationZ": 1, "m_Active": 1, "m_IsLocked": 1, "m_Sources": [{"sourceTransform": Ref(transform), "weight": 1}]}


def surroundings(sky: Ref, mirrored: Ref, *, haze: int, hazeColor: Flow, hazeDensity: float) -> dict[str, Any]:
    """The RenderSettings of a level. The light from all around on matt surfaces is not among them: StudioSet gives it."""
    return {"m_ObjectHideFlags": 0, "serializedVersion": 10, "m_Fog": haze, "m_FogColor": hazeColor, "m_FogMode": 2, "m_FogDensity": hazeDensity, "m_LinearFogStart": 0, "m_LinearFogEnd": 300,
            "m_AmbientSkyColor": rgba((0, 0, 0)), "m_AmbientEquatorColor": rgba((0, 0, 0)), "m_AmbientGroundColor": rgba((0, 0, 0)), "m_AmbientIntensity": 1, "m_AmbientMode": 4,
            "m_SubtractiveShadowColor": rgba((0, 0, 0)), "m_SkyboxMaterial": sky, "m_HaloStrength": 0.5, "m_FlareStrength": 1, "m_FlareFadeSpeed": 3, "m_HaloTexture": NONE,
            "m_SpotCookie": Ref(10001, "0000000000000000e000000000000000", 0), "m_DefaultReflectionMode": 1, "m_DefaultReflectionResolution": 128, "m_ReflectionBounces": 1, "m_ReflectionIntensity": 1,
            "m_CustomReflection": mirrored, "m_Sun": NONE, "m_UseRadianceAmbientProbe": 0}


NOTHING_BAKED = {"m_ObjectHideFlags": 0, "serializedVersion": 13, "m_BakeOnSceneLoad": 0, "m_GISettings": {
    "serializedVersion": 2, "m_BounceScale": 1, "m_IndirectOutputScale": 1, "m_AlbedoBoost": 1, "m_EnvironmentLightingMode": 0, "m_EnableBakedLightmaps": 0, "m_EnableRealtimeLightmaps": 0},
    "m_LightingDataAsset": NONE, "m_LightingSettings": NONE}


# ----------------------------------------------------------------------------------------------------------- materials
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
        asset.add("MonoBehaviour", "version", behaviour(script("Material version"), {"version": MATERIAL_VERSION}, hidden=11))
    return asset.text()


def look(name: str, parts: Mapping[str, Mapping[str, Any]]) -> bytes:
    """A VolumeProfile: {what it does: its values, all of which count}."""
    asset = Asset()
    rows = [asset.add("MonoBehaviour", kind, behaviour(script(kind), {"active": 1, **{key: {"m_OverrideState": 1, "m_Value": value} for key, value in values.items()}}, name=kind, hidden=3))
            for kind, values in parts.items()]
    asset.put("MonoBehaviour", MAIN, behaviour(script("VolumeProfile"), {"components": [Ref(at) for at in rows]}, name=name))
    return asset.text()


def picture(finish: Mapping[str, float], height: int) -> dict[str, dict[str, Any]]:
    """What makes light into the picture of the app in URP, for a picture that is `height` lines high. What the app does not do is
    said too: a project has these for all its scenes, and one that begins with the template of Unity has bloom and a vignette."""
    spread = finish["bloom"] * BLOOM
    parts: dict[str, dict[str, Any]] = {
        "Tonemapping": {"mode": 2, "acesPreset": 3}, "ColorAdjustments": {"postExposure": math.log2(CURVE * (1 - spread)), "contrast": 0, "colorFilter": rgba((1, 1, 1)), "hueShift": 0, "saturation": 0},
        "Bloom": {"intensity": 0}, "Vignette": {"intensity": 0}, "MotionBlur": {"intensity": 0}, "DepthOfField": {"mode": 0}}  # a lens that blurs says so itself
    if spread:  # URP adds what it spreads; the app has the picture lose as much
        parts["Bloom"] = {"threshold": 0, "intensity": spread / (1 - spread), "scatter": WIDE, "clamp": 65472, "tint": rgba((1, 1, 1)), "highQualityFiltering": 1, "filter": 0,
                          "downscale": int(height > FINE), "maxIterations": 6, "dirtIntensity": 0}
    if finish["vignette"]:
        parts["Vignette"] = {"color": rgba((0, 0, 0)), "center": xyz((0.5, 0.5)), "intensity": corners(finish["vignette"]), "smoothness": 1, "rounded": 0}
    return parts


CURVE = 1.63  # light before the filmic curve of URP that gives what the curve of the app gives
BLOOM = 0.24  # share of the light that bloom 1 spreads (BLOOM in src/scene/picture/finish.ts)
WIDE, FINE = 0.611, 810  # over circles as wide as in the app, which begin at a half of the picture up to so many lines, and else at a quarter


def corners(strength: float) -> float:
    """The vignette of URP that leaves as much light in the corners as that of the app, 1 / (1 + strength) ** 2, and nearly as much on the way."""
    return math.sqrt(1.5 * (1 - (1 + 2 * strength / 3) ** -0.4) / 4.5)


# ----------------------------------------------------------------------------------------------------- import settings
def _by_themselves(size: int, compressed: bool) -> list[dict[str, Any]]:
    return [{"serializedVersion": 4, "buildTarget": "DefaultTexturePlatform", "maxTextureSize": size, "resizeAlgorithm": 0, "textureFormat": -1, "textureCompression": int(compressed), "compressionQuality": 50,
             "crunchedCompression": 0, "allowsAlphaSplitting": 0, "overridden": 0, "ignorePlatformSupport": 0, "androidETC2FallbackOverride": 0, "forceMaximumCompressionQuality_BC6H_BC7": 0}]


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
        "ignorePngGamma": 0, "applyGammaDecoding": 0, "swizzle": sum(channel << 8 * i for i, channel in enumerate(channels)), "platformSettings": _by_themselves(8192, True), "userData": ""}


def model(materials: Mapping[str, Ref]) -> tuple[str, dict[str, Any]]:
    """`materials`: what the names of materials in the file stand for."""
    return "ModelImporter", {
        "serializedVersion": 24300, "externalObjects": [{"first": {"type": "UnityEngine:Material", "assembly": "UnityEngine.CoreModule", "name": name}, "second": at} for name, at in materials.items()] or {},
        "materials": {"materialImportMode": 2, "materialName": 0, "materialSearch": 1, "materialLocation": 1},
        "animations": {"resampleCurves": 1, "optimizeGameObjects": 0, "removeConstantScaleCurves": 0, "importAnimatedCustomProperties": 0, "importConstraints": 0, "animationCompression": 1,
                       "animationWrapMode": 0, "isReadable": 0},
        "meshes": {"globalScale": 1, "meshCompression": 0, "addColliders": 0, "useSRGBMaterialColor": 1, "sortHierarchyByName": 0, "importVisibility": 1, "importBlendShapes": 1, "importCameras": 0,
                   "importLights": 0, "nodeNameCollisionStrategy": 1, "fileIdsGeneration": 2, "swapUVChannels": 0, "generateSecondaryUV": 0, "useFileUnits": 1, "keepQuads": 0, "weldVertices": 1,
                   "bakeAxisConversion": 0, "preserveHierarchy": 1, "skinWeightsMode": 0, "maxBonesPerVertex": 4, "minBoneWeight": 0.001, "optimizeBones": 1, "indexFormat": 0, "useFileScale": 1},
        "tangentSpace": {"normalSmoothAngle": 60, "normalImportMode": 0, "tangentImportMode": 3, "normalCalculationMode": 4, "blendShapeNormalImportMode": 1, "normalSmoothingSource": 0},
        "importAnimation": 0, "animationType": 2, "avatarSetup": 0, "importBlendShapeDeformPercent": 1, "remapMaterialsIfMaterialImportModeIsNone": 0, "additionalBone": 0, "userData": ""}


PREFAB = "PrefabImporter", {"externalObjects": {}, "userData": ""}
OTHER = "DefaultImporter", {"externalObjects": {}, "userData": ""}
SOUNDS = "AudioImporter", {"externalObjects": {}, "serializedVersion": 8, "defaultSettings": {
    "serializedVersion": 2, "loadType": 0, "sampleRateSetting": 0, "sampleRateOverride": 44100, "compressionFormat": 1, "quality": 1, "conversionMode": 0, "preloadAudioData": 1},
    "platformSettingOverrides": {}, "forceToMono": 0, "normalize": 0, "loadInBackground": 0, "ambisonic": 0, "3D": 0, "userData": ""}


def native(main: int) -> tuple[str, dict[str, Any]]:
    """Of an asset that Unity writes itself."""
    return "NativeFormatImporter", {"externalObjects": {}, "mainObjectFileID": main, "userData": ""}
