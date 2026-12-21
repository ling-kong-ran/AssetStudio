"""UE instanced 3D playback and the optional legacy Niagara flipbooks."""

import base64
import io
import json
from math import ceil, sqrt

from PIL import Image

from . import vfx_art, vfx_design, vfx_flow, vfx_forms, vfx_volume
from .i18n import tr
from .vfx_raster import render


def atlas(layer, duration, side):
    # Render each 30 Hz sample using the same transform as the live geometry.
    # Only rasterize the occupied rectangle of each instance.
    size = 256 if side <= 10 else 192
    rgb = "cells" in layer
    sheet = Image.new("RGBA" if rgb else "L", (side * size, side * size))
    p = layer["samples"]
    span = max(
        1.15,
        max(
            max(abs(x), abs(0.80 - y if layer.get("vertical") else z))
            + 0.5 * sqrt(w * w + h * h)
            for x, y, z, _, w, h in zip(*(iter(p),) * 6)
        ),
    )
    scale = (size - 4) / (2 * span)
    for f in range(duration):
        tile = render(layer, f, size, scale, rgb=rgb)
        if "alpha" in layer:
            a = layer["alpha"][f]
            if rgb:
                tile.putalpha(tile.getchannel("A").point(lambda b: round(b * a)))
            else:
                tile = tile.point(lambda b: round(b * a))
        sheet.paste(tile, (f % side * size, f // side * size))
    out = io.BytesIO()
    if rgb:
        rgba = sheet
    else:
        rgba = Image.new("RGBA", sheet.size, "white")
        rgba.putalpha(sheet)
    rgba.save(out, format="PNG", compress_level=2)
    return out.getvalue(), 2 * span * size / (size - 4)


def _volumes(out, ident, template, volumes, payload):
    """Gas strips, the detail lattice, the shared march and the volume plugin."""
    for gas in sorted({v["gas"] for v in volumes}):
        for f, strip in enumerate(vfx_volume.gas_frames(gas)):
            out.writestr(f"{ident}/Volume/{gas}_{f:02d}.png", strip)
    out.writestr(f"{ident}/Volume/noise.png", vfx_volume.noise_tiles())
    out.writestr(f"{ident}/volume.json", payload)
    out.write(template / "VolumeMarch.hlsl", f"{ident}/VolumeMarch.hlsl")
    for name in (
        "AssetStudioVolume.uplugin",
        "Source/AssetStudioVolume/AssetStudioVolume.Build.cs",
        "Source/AssetStudioVolume/Public/AssetStudioVolume.h",
        "Source/AssetStudioVolume/Private/AssetStudioVolume.cpp",
    ):
        out.write(
            template / "AssetStudioVolume" / name,
            f"{ident}/Plugins/AssetStudioVolume/{name}",
        )
    code = (template / "import_effect.py").read_text(encoding="utf8")
    for old, new in (
        ('hasattr(u, "AssetStudioEffect")', 'hasattr(u, "AssetStudioVolumeEffect")'),
        ("Install and compile the AssetStudioVFX plugin first.",
         "Install and compile the AssetStudioVFX and AssetStudioVolume plugins first."),
        ('"parent_class", u.AssetStudioEffect)', '"parent_class", u.AssetStudioVolumeEffect)'),
    ):
        if old not in code:
            raise ValueError("import_effect.py changed: " + old)
        code = code.replace(old, new)
    code += (template / "import_volume.py").read_text(encoding="utf8")
    out.writestr(f"{ident}/import_effect.py", code)


def _art(layer, data):
    """Art passes for the plugin (docs/VFX_EFFECT_MATERIAL.md): the effect material needs a
    custom shader per engine; Unreal gets the same nearest standard material as the GLB,
    the material baked into per-vertex colour and coverage (vfx_material, averaged over
    views at clock 0), on non-indexed triangles in design axes, with the per-frame piece
    transforms of the data. Flat passes are a 48 x 48 grid so their rings survive."""
    import numpy as np

    from . import vfx_art, vfx_material

    paint = np.array(layer["paint"], dtype=float)
    light = paint + (1 - paint) * 0.55
    deep = paint * (np.array([0.59, 0.46, 0.43]) + (np.array([0.23, 0.32, 1.0]) - np.array([0.59, 0.46, 0.43]))
                    * min(1.0, max(0.0, paint[2] * 2)))
    passes = []
    for entry in layer["mesh"]:
        surface = vfx_art.GEOMETRY[entry["geometry"]]()
        if len(surface.position) <= 6:
            n = 48
            f = vfx_material.plane_factors(entry["material"], n)
            g = [(i + 0.5) / n - 0.5 for i in range(n)]
            points, factors = [], []
            for r in range(n - 1):
                for c in range(n - 1):
                    quad = [(r, c), (r, c + 1), (r + 1, c + 1), (r, c), (r + 1, c + 1), (r + 1, c)]
                    for rr, cc in quad:
                        points.append((g[cc], g[rr], 0.0))
                        factors.append(f[rr, cc])
            factors = np.array(factors)
        else:
            points = surface.position
            factors = vfx_material.vertex_factors(entry["material"], entry["geometry"])
        rgb = np.clip(factors[:, 0:1] * deep + factors[:, 1:2] * paint + factors[:, 2:3] * light, 0, 1)
        colours = np.concatenate([rgb, np.clip(factors[:, 3:4], 0, 1)], 1)
        passes.append(dict(
            name=entry["name"], pieces=entry["pieces"], order=entry.get("order", 0),
            transforms=entry["transforms"],
            vertices=[round(float(v), 5) for p in points for v in p],
            colors=[round(float(v), 4) for c in colours for v in c],
        ))
    return passes


def _runtime(out, ident, data, template, volumes=(), payload=None):
    """The 3D playback data: every layer's tracks, art meshes and ambient particles."""
    layers = []
    data = {k: v for k, v in data.items() if k not in ("meshes", "materials", "materialFeatures")}
    for source in data["layers"]:
        layer = source.copy()
        if layer.get("mesh"):
            layer["art"] = _art(layer, data)
            del layer["mesh"]
        if "hotColor" in layer:
            # One colour per material here: halfway between cool and hot.
            layer["color"] = [(c + h) / 2 for c, h in zip(layer["color"], layer.pop("hotColor"))]
            layer.pop("hots", None)
        custom = layer.pop("texture", None)
        if "cells" in layer:
            pixels = vfx_flow.atlas(layer["form"], tuple(layer["color"]))
            layer["columns"] = 4
            # The atlas holds the colour; the glow, ribbon and end-on disc keep it here.
            layer["tint"] = layer["color"]
            layer["color"] = [1, 1, 1]
        elif layer["form"].startswith("art_"):
            # Grains, sparkles, dust, debris trails: their pictures (public/vfx/art).
            pixels = (vfx_art.ROOT / (layer["form"][4:] + ".png")).read_bytes()
        else:
            url = custom or vfx_design.textures()[layer["form"]]
            pixels = base64.b64decode(url.split(",")[1])
        layer["sprite"] = "T_" + layer["id"] + "_Sprite"
        out.writestr(f"{ident}/{layer['sprite']}.png", pixels)
        if layer.get("path"):
            # The ribbon's strip picture (core, edge, streak), or the custom texture.
            layer["stripSprite"] = "T_" + layer["id"] + "_Strip"
            strip = layer.get("strip")
            out.writestr(
                f"{ident}/{layer['stripSprite']}.png",
                (vfx_art.ROOT / (strip[4:] + ".png")).read_bytes()
                if strip and strip.startswith("art_")
                else vfx_forms.strip_png(strip[6:])
                if strip
                else base64.b64decode((custom or vfx_design.textures()[layer["form"]]).split(",")[1]),
            )
        if layer.get("shells") and "glow" not in data:
            data = dict(data, glow="T_Glow")
            out.writestr(
                f"{ident}/T_Glow.png", base64.b64decode(vfx_design.textures()["glow"].split(",")[1])
            )
        layers.append(layer)
    motion = dict(data, layers=layers, fps=30)
    out.writestr(
        f"{ident}/motion.json", json.dumps(motion, separators=(",", ":"), allow_nan=False)
    )
    if volumes:
        _volumes(out, ident, template, volumes, payload)
    else:
        out.write(template / "import_effect.py", f"{ident}/import_effect.py")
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


def write_package(out, ident, data, template, *, original=None, volumes=(), payload=None):
    _runtime(out, ident, original or data, template, volumes, payload)
    side = ceil(sqrt(data["frames"]))
    legacy = []
    for source in data["layers"]:
        if source.get("artOf"):
            # The legacy flipbooks draw an art layer as its own quads, without the
            # grains, sparkles and trails the 3D path adds.
            continue
        layer = {k: v for k, v in source.items() if k not in ("mesh", "paint", "phase", "pulse", "fade", "quads")}
        legacy.append(layer)
        if layer.get("columns"):
            layer["tintedAtlas"] = True
            for key in ("samples", "alpha", "cells"):
                del layer[key]
            continue
        pixels, width = atlas(layer, data["frames"], side)
        if layer.pop("alpha", None) is not None:
            layer["opacity"] = 1
        if layer.pop("cells", None) is not None:
            layer["color"] = [1, 1, 1]
            layer["tintedAtlas"] = True
        out.writestr(f"{ident}/{layer['id']}.png", pixels)
        layer["width"] = width
        layer["height"] = sum(layer["samples"][1::6]) / (len(layer["samples"]) // 6)
        if layer.get("vertical"):
            layer["height"] = 0.80
        layer.pop("texture", None)
        del layer["samples"]
    out.writestr(f"{ident}/layers.json", json.dumps(dict(data, layers=legacy, side=side)))
    out.write(template / "import_niagara.py", f"{ident}/import_niagara.py")
    if not volumes:
        return tr(
            "UE 5.8 · 三维播放（推荐）\n"
            "1. 解压整个包。在具备 UE C++ 编译环境的项目中启用 Python Editor Script Plugin，关闭编辑器。"
            "将 FX 目录中的 Plugins/AssetStudioVFX 复制到项目的 Plugins 目录下。每个项目只需安装一份。"
            "编译项目的 Development Editor 目标并重开编辑器，确认已启用 AssetStudio VFX。\n"
            "2. 在编辑器的 Execute Python Script 中执行 FX 目录里的 import_effect.py。"
            "在 /Game/AssetStudio 对应的新目录找到 BP_Effect，拖入关卡并运行游戏，或用 Spawn Actor from Class 创建。"
            "随蓝图保存的 DA_Clip 引用网格与材质。游戏运行只需该插件和导入的资产。\n"
            "3. 每个实例默认 Auto Play。取消勾选后可随时调用 Trigger，从头播放或重播。"
            "Attach And Trigger 的 Parent 接角色的 Mesh 组件，Socket Name 填骨骼或插槽名，留空则挂到组件原点。"
            "挂载失败返回 false。Stop 停止并隐藏，Seek Frame 按原始帧定位。\n"
            "4. Tint 的 RGBA 分别乘以原色和透明度，Intensity 乘以透明度。Radius 单位为米，"
            "Duration 是单次播放秒数，0 沿用设计时长。Speed 是速率，0 暂停，2 表示两倍速。\n"
            "每个图层使用独立的 Instanced Static Mesh 和动态材质。motion.json 保存合成前每个实例的三维位置、"
            "方向和尺寸，按 30 Hz 回放。Flow 动态贴图按轨迹切换 4×4 图集并应用透明度曲线。"
            "可从不同方向观察层间纵深。单个面片仍有朝向，侧视可能变薄。"
            "空间层沿用面片轨迹，不还原体积着色。\n"
            "5. 空间 Flow 降雨默认开启 Scene Contacts。请让屋顶等碰撞体阻挡 Rain Trace Channel"
            "（默认 Visibility）。雨丝沿风向落到设计地面或预设屋顶上方的首个阻挡面，水花贴合其法线。"
            "关闭此项或未命中时沿用原轨迹。跳帧时查询当前场景。其他特效和旧版 Niagara 不查询碰撞。\n\n"
            "兼容旧版 Niagara（可选，单独导入）\n"
            "只需启用 Niagara 和 Python Editor Script Plugin，执行 import_niagara.py 生成 NS_Effect。"
            "此路径使用 layers.json 和固定方向的图层序列图，水平层取平均高度，立面压缩纵深。"
            "若附有 spatial.png，仅此路径使用该合成图，可在材质中调整 SpatialEmission。"
            "仅旧版独立触发需要在 Niagara 组件上调用 Set Custom Primitive Data Float，"
            "将索引 0 设为当前 Get Game Time in Seconds（至少 0.0001），再调用 Activate 并勾选 Reset。"
        )
    names = "、".join(v["id"] for v in volumes)
    return (
        tr(
                "UE 5.8 · 三维播放（推荐）\n"
                "1. 解压整个包。在具备 UE C++ 编译环境的项目中启用 Python Editor Script Plugin，关闭编辑器。"
                "将 FX 目录中的 Plugins/AssetStudioVFX 和 Plugins/AssetStudioVolume 复制到项目的 Plugins 目录下。每个项目只需安装一份。"
                "编译项目的 Development Editor 目标并重开编辑器，确认已启用 AssetStudio VFX。\n"
                "2. 在编辑器的 Execute Python Script 中执行 FX 目录里的 import_effect.py。"
                "在 /Game/AssetStudio 对应的新目录找到 BP_Effect，拖入关卡并运行游戏，或用 Spawn Actor from Class 创建。"
                "随蓝图保存的 DA_Clip 引用网格与材质。游戏运行只需该插件和导入的资产。\n"
                "3. 每个实例默认 Auto Play。取消勾选后可随时调用 Trigger，从头播放或重播。"
                "Attach And Trigger 的 Parent 接角色的 Mesh 组件，Socket Name 填骨骼或插槽名，留空则挂到组件原点。"
                "挂载失败返回 false。Stop 停止并隐藏，Seek Frame 按原始帧定位。\n"
                "4. Tint 的 RGBA 分别乘以原色和透明度，Intensity 乘以透明度。Radius 单位为米，"
                "Duration 是单次播放秒数，0 沿用设计时长。Speed 是速率，0 暂停，2 表示两倍速。\n"
                "每个图层使用独立的 Instanced Static Mesh 和动态材质。motion.json 保存合成前每个实例的三维位置、"
                "方向和尺寸，按 30 Hz 回放。Flow 动态贴图按轨迹切换 4×4 图集并应用透明度曲线。"
                "可从不同方向观察层间纵深。单个面片仍有朝向，侧视可能变薄。"
                "体积以外的空间层沿用面片轨迹。\n"
                "5. 空间 Flow 降雨默认开启 Scene Contacts。请让屋顶等碰撞体阻挡 Rain Trace Channel"
                "（默认 Visibility）。雨丝沿风向落到设计地面或预设屋顶上方的首个阻挡面，水花贴合其法线。"
                "关闭此项或未命中时沿用原轨迹。跳帧时查询当前场景。其他特效和旧版 Niagara 不查询碰撞。\n\n"
                "兼容旧版 Niagara（可选，单独导入）\n"
                "只需启用 Niagara 和 Python Editor Script Plugin，执行 import_niagara.py 生成 NS_Effect。"
                "此路径使用 layers.json 和固定方向的图层序列图，水平层取平均高度，立面压缩纵深。"
                "若附有 spatial.png，仅此路径使用该合成图，可在材质中调整 SpatialEmission。"
                "仅旧版独立触发需要在 Niagara 组件上调用 Set Custom Primitive Data Float，"
                "将索引 0 设为当前 Get Game Time in Seconds（至少 0.0001），再调用 Activate 并勾选 Reset。"
        )
        + "\n\n"
        + tr(
                "火焰和烟雾图层（{names}）导出为三维体积，不是面片\n"
                "import_effect.py 会把 Volume 目录的气体切片导入为体积纹理（无压缩、线性、无 Mip），"
                "生成 M_Volume 材质（Custom 节点，与工坊同一步进算法）和 DA_Volume，BP_Effect 的父类为 AssetStudioVolumeEffect。"
                "受光方向和颜色取关卡里的大气太阳光或最亮的定向光（可在 Volume 组件上指定 Key Light），亮度沿用发光材质，不随光照强度变化。"
                "Depth Clip 默认开启，用场景深度在不透明物体处停止步进。Quality 调整步进数，1 与工坊一致。"
                "旧版 Niagara 路径不包含体积图层。",
            names=names,
        )
    )
