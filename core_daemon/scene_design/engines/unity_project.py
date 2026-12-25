"""What a project of Unity is and has to have: which render pipeline it uses, what of its settings a scene misses, and the files that
make a project of its own out of a scene."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from ...editor_versions import series_of
from ...editors import discover_editor
from ...engine_place import NAME, unity_guid
from ...i18n import tr
from ...store import Problem
from . import unity_parts as parts
from .manifest import Scene
from .unity_files import MAIN, NONE, Asset, Flow, Ref, alone, behaviour, settings

OLDEST = (6000, 3)  # prefabs, materials and time lines are written as this version does
NEWEST_KNOWN = "6000.3.0f1"
TIMELINE = "com.unity.timeline"
PACKAGES = {parts.URP: "17.3.0", TIMELINE: "1.8.13", "com.unity.ugui": "2.0.0", **{f"com.unity.modules.{name}": "1.0.0" for name in (
    "ai", "animation", "assetbundle", "audio", "cloth", "director", "imageconversion", "imgui", "jsonserialize", "particlesystem", "physics", "physics2d", "screencapture", "terrain", "ui",
    "uielements", "unitywebrequest", "vectorgraphics", "vehicles", "video", "wind")}}
SETTINGS = "Assets/Settings"
FURTHEST = 150.0  # metres of shadows


def _text(folder: Path, name: str) -> str:
    """A file of the settings, or "" where there is none yet."""
    file = folder / "ProjectSettings" / name
    if not file.is_file():
        return ""
    raw = file.read_bytes()
    if name.endswith(".asset") and not raw.startswith(b"%YAML"):
        raise Problem(422, tr("工程的 {file} 是二进制的，读不出它用哪种渲染管线。请在 {place} 把 {option} 改成 {value}，保存工程后再发送。", file=f"`ProjectSettings/{name}`",
                              place="`Project Settings › Editor`", option="`Asset Serialization › Mode`", value="`Force Text`"), code="UNITY_SETTINGS_BINARY")
    return raw.decode("utf-8", "replace")


def _asset(folder: Path, guid: str) -> str | None:
    for place in ("Assets", "Packages"):
        for meta in (folder / place).rglob("*.asset.meta"):
            if guid in meta.read_text(encoding="utf-8", errors="replace"):
                return meta.with_suffix("").read_text(encoding="utf-8", errors="replace")
    return None


def pipeline(folder: Path) -> str | None:
    """The settings of URP in a project, None where it has the built-in pipeline. Others are refused."""
    used = re.findall(r"^ *(?:m_CustomRenderPipeline|customRenderPipeline): \{fileID: \d+, guid: (\w{32})", _text(folder, "GraphicsSettings.asset") + _text(folder, "QualitySettings.asset"), re.M)
    if not used:
        return None
    for guid in dict.fromkeys(used):
        found = _asset(folder, guid)
        if found and re.search(rf"^ *m_Script: \{{fileID: \d+, guid: {parts.SCRIPTS['Pipeline']}", found, re.M):
            return found
    raise Problem(422, tr("场景可以放进用 URP 或内置渲染管线的工程，这个工程用的是另一种渲染管线，材质和灯光在那里都不能用。"), code="UNITY_PIPELINE")


def linear_lamps(folder: Path) -> bool:
    return bool(re.search(r"^ *m_LightsUseLinearIntensity: 1", _text(folder, "GraphicsSettings.asset"), re.M))


def _packages(folder: Path) -> dict[str, Any]:
    for name in ("packages-lock.json", "manifest.json"):
        if (file := folder / "Packages" / name).is_file():
            return json.loads(file.read_text(encoding="utf-8")).get("dependencies", {})
    return {}


def check(store, folder: Path) -> None:
    """Refuses a project that cannot open the scene."""
    said = re.search(r"^m_EditorVersion: *(\S+)", _text(folder, "ProjectVersion.txt"), re.M)
    if said and (series_of(said[1], "unity") or (0, 0)) < OLDEST:
        raise Problem(422, tr("场景需要 Unity {oldest} 或更新的版本，这个工程是 {version} 的。请先升级工程。", oldest="%d.%d" % OLDEST, version=said[1]), code="UNITY_VERSION")
    try:
        packages = _packages(folder)
    except (OSError, ValueError, AttributeError) as exc:
        raise Problem(422, tr("工程的 {file} 读不出来，请先修好它。", file="`Packages/manifest.json`"), code="UNITY_PACKAGES") from exc
    if TIMELINE not in packages:
        raise Problem(422, tr("工程里没有 {package} 这个包，场景的时间轴需要它。请在 {window} 里安装后再发送。", package="`Timeline`", window="`Window › Package Manager`"), code="UNITY_TIMELINE")
    pipeline(folder)


def advice(made: Scene) -> list[str]:
    """What to change in the settings of a project so that the scene looks there as it does in the app."""
    folder, lamps, out = made.project, [light for light in made.about["set"]["lights"] if light["type"] != "sun"], []
    if re.search(r"^ *m_ActiveColorSpace: 0", _text(folder, "ProjectSettings.asset"), re.M):
        out.append(tr("工程的颜色空间是 {gamma}，明暗会和应用里差很多。请在 {place} 改成 {linear}。", gamma="`Gamma`", place="`Project Settings › Player › Color Space`", linear="`Linear`"))
    if (urp := pipeline(folder)) is None:
        return out
    wanted = [("m_SupportsHDR", 1, "HDR"), ("m_MainLightRenderingMode", 1, "Main Light"), ("m_MainLightShadowsSupported", 1, "Main Light › Cast Shadows"), ("m_SoftShadowsSupported", 1, "Soft Shadows")]
    if lamps:
        wanted += [("m_AdditionalLightsRenderingMode", 1, "Additional Lights › Per Pixel")]
        wanted += [("m_AdditionalLightShadowsSupported", 1, "Additional Lights › Cast Shadows")] if any(light["shadow"] for light in lamps) else []
    missing = [label for key, value, label in wanted if not re.search(rf"^ *{key}: {value}\s*$", urp, re.M)]
    if missing:
        out.append(tr("工程的 URP 资源里要打开这些选项，灯光、影子和亮处才会和应用里一样：{names}。", names="、".join(f"`{label}`" for label in missing)))
    if len(lamps) > (int(found[1]) if (found := re.search(r"^ *m_AdditionalLightsPerObjectLimit: (\d+)", urp, re.M)) else 8):
        out.append(tr("场景里有 {n} 盏灯，超过了 URP 资源里每个物体能接受的数量。请把渲染器的 {path} 改成 {plus}，或者提高 {limit}。", n=len(lamps), path="`Rendering Path`", plus="`Forward+`",
                      limit="`Additional Lights › Per Object Limit`"))
    return out


# ------------------------------------------------------------------------------------------------- a project of its own
def files(made: Scene) -> dict[str, str]:
    """`{scene}`: the folder of the scene."""
    def guid(name: str) -> str:
        return unity_guid("scene", f"{made.ident}/project", name)

    level = f"{{scene}}/{NAME}.unity"
    out = {
        "ProjectSettings/ProjectVersion.txt": f"m_EditorVersion: {_version(made)}\n",
        # Without its version Unity takes the file for an old one and goes back to Gamma.
        "ProjectSettings/ProjectSettings.asset": _setting("PlayerSettings", {
            "serializedVersion": 28, "companyName": "AssetStudio", "productName": made.title.replace("{", "(").replace("}", ")"), "defaultScreenWidth": made.about["width"], "defaultScreenHeight": made.about["height"],
            "m_ActiveColorSpace": 1, "runInBackground": 1, "activeInputHandler": 0}),
        "ProjectSettings/GraphicsSettings.asset": _setting("GraphicsSettings", {
            "serializedVersion": 16, "m_CustomRenderPipeline": Ref(MAIN, guid("Pipeline.asset"), 2), "m_LightsUseLinearIntensity": 1}),
        "ProjectSettings/EditorBuildSettings.asset": _setting("EditorBuildSettings", {"serializedVersion": 2, "m_Scenes": [
            {"enabled": 1, "path": level, "guid": Flow(unity_guid("scene", f"{made.ident}/unpacked", f"{NAME}.unity"))}]}),
        "Packages/manifest.json": json.dumps({"dependencies": PACKAGES}, indent=2) + "\n",
        # The scene that Unity opens with the project.
        "Library/LastSceneManagerSetup.txt": f"sceneSetups:\n- path: {level}\n  isLoaded: 1\n  isActive: 1\n  isSubScene: 0\n",
    }
    for name, content in (("Pipeline.asset", _pipeline(made, guid("Renderer.asset"))), ("Renderer.asset", _renderer())):
        out |= {f"{SETTINGS}/{name}": content.decode(), f"{SETTINGS}/{name}.meta": settings(*parts.native(MAIN), guid(name)).decode()}
    return out


def _version(made: Scene) -> str:
    """The editor of this computer, so that it opens the project without asking for another one."""
    found = discover_editor("unity", made.store, probe_version=True).get("version")
    return found if found and (series_of(found, "unity") or (0, 0)) >= OLDEST else NEWEST_KNOWN


def _setting(kind: str, fields: dict[str, Any]) -> str:
    return alone(kind, 1, fields).decode()


def _pipeline(made: Scene, renderer: str) -> bytes:
    widest = max(math.dist((0, 0, 0), corner) for corner in made.about["set"]["bounds"])
    return alone("MonoBehaviour", MAIN, behaviour(parts.script("Pipeline"), {
        "k_AssetVersion": 13, "k_AssetPreviousVersion": 13, "m_RendererType": 1, "m_RendererData": NONE, "m_RendererDataList": [Ref(MAIN, renderer, 2)], "m_DefaultRendererIndex": 0,
        "m_RequireDepthTexture": 1, "m_RequireOpaqueTexture": 0, "m_SupportsHDR": 1, "m_HDRColorBufferPrecision": 1, "m_MSAA": 4, "m_RenderScale": 1, "m_MainLightRenderingMode": 1,
        "m_MainLightShadowsSupported": 1, "m_MainLightShadowmapResolution": 4096, "m_AdditionalLightsRenderingMode": 1, "m_AdditionalLightsPerObjectLimit": 8, "m_AdditionalLightShadowsSupported": 1,
        "m_AdditionalLightsShadowmapResolution": 4096, "m_AdditionalLightsShadowResolutionTierLow": 512, "m_AdditionalLightsShadowResolutionTierMedium": 1024,
        "m_AdditionalLightsShadowResolutionTierHigh": 2048, "m_ShadowDistance": min(FURTHEST, 2 * widest), "m_ShadowCascadeCount": 4, "m_Cascade2Split": 0.25, "m_Cascade3Split": Flow("{x: 0.1, y: 0.3}"),
        "m_Cascade4Split": Flow("{x: 0.067, y: 0.2, z: 0.467}"), "m_CascadeBorder": 0.2, "m_ShadowDepthBias": 1, "m_ShadowNormalBias": 1, "m_AnyShadowsSupported": 1, "m_SoftShadowsSupported": 1,
        "m_SoftShadowQuality": 3, "m_UseSRPBatcher": 1, "m_MixedLightingSupported": 1, "m_SupportsLightCookies": 1, "m_ColorGradingMode": 0, "m_ColorGradingLutSize": 32, "m_VolumeProfile": NONE},
        name="Pipeline"))


def _renderer() -> bytes:
    asset, everything = Asset(), parts.EVERYTHING
    shade = asset.add("MonoBehaviour", "contact shadows", behaviour(parts.script("Contact shadows"), {"m_Active": 1, "m_Settings": {
        "AOMethod": 0, "Downsample": 0, "AfterOpaque": 0, "Source": 1, "NormalSamples": 1, "Intensity": 0.3, "DirectLightingStrength": 0, "Radius": 1, "Samples": 0, "BlurQuality": 0,
        "Falloff": 100, "SampleCount": -1}}, name="ScreenSpaceAmbientOcclusion"))
    asset.put("MonoBehaviour", MAIN, behaviour(parts.script("Renderer"), {
        "m_RendererFeatures": [Ref(shade)], "m_RendererFeatureMap": Flow(shade.to_bytes(8, "little").hex()), "m_UseNativeRenderPass": 0,
        "postProcessData": Ref(MAIN, "41439944d30ece34e96484bdb6645b55", 2), "m_AssetVersion": 3, "m_OpaqueLayerMask": everything, "m_TransparentLayerMask": everything,
        "m_PrepassLayerMask": everything, "m_ShadowTransparentReceive": 1, "m_RenderingMode": 2, "m_DepthPrimingMode": 0, "m_CopyDepthMode": 0, "m_IntermediateTextureMode": 1}, name="Renderer"))
    return asset.text()
