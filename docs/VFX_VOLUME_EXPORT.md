# 火焰和烟雾的体积导出

火焰和烟雾在工坊里是真正的体积：`src/vfxVolume.ts` 在盒体内逐像素步进，采样三维气体数据。以前导出时这一点丢了：Godot 和 Unity 拿到的是固定机位烘焙的 RGBA 序列图，UE 拿到的是面片轨迹。俯视或绕着看，引擎里是一张立着的图。

现在三个引擎包都带上气体数据、细节噪声和每个图层的参数与动画，并在引擎里运行与工坊同一个步进算法。从任何机位看都是同一团体积，受场景主方向光照明。

体积以外的图层（贴片、站立面、闪电、斩击、拖尾）在引擎和 GLB 里怎么画，见 [VFX_LAYER_FORMS.md](VFX_LAYER_FORMS.md)。

## 数据流

改动前：

1. 工坊：`vfxDesign.ts` 对 `volumeLayer()` 为真的图层（`flame` 的 billow 或 burn 且 center/radial/grid 布局，`mist` 的 billow/updraft/plume/drift，且没有自定义贴图）调用 `createVolume().update()`。它按图层算出盒体位置、尺寸、朝向、气体帧号、强度等，交给 `vfxVolume.ts` 的着色器。设计开启空间效果（`spatial`）且表面为 `flow` 时才这样画，否则仍是面片。
2. 导出：`VfxComposer.downloadVfxPackage` 先用 `bakeSpatial` 把所有空间图层（体积、美术层、粒子层）从一个固定机位渲成序列图，再连同设计发给 `/production/vfx/native/{engine}`。
3. 后端：`vfx_native.scene()` 用 `vfx_design.sample()` 把每个图层（包括体积图层）按 30 Hz 采样成面片轨迹；`_spatial_sheet()` 把序列图替换掉相应图层；`package()` 写 Godot/Unity/UE 包。UE 的 `vfx_unreal.py` 用面片轨迹回放，另附 Niagara 序列图路径。

改动后：

1. 工坊不变，只多了深度裁切（见下文）和两个默认值不变的灯光参数。
2. `bakeSpatial` 只烘焙体积以外的空间图层。设计里只有火焰和烟雾时，不再生成序列图。
3. `core_daemon/vfx_volume.py` 按 `vfxVolume.ts` 的 `update()` 逐帧计算体积轨迹。`vfx_native.scene()` 把这些图层从面片列表中移出，放到 `volumes`。后端也拒绝把体积图层放进序列图。
4. 每个引擎包加入气体数据、体积轨迹、步进着色器和播放脚本。没有体积图层的设计，导出内容与改动前逐字节相同（`tests/backend/test_vfx_volume_export.py` 用改动前 main 生成的摘要核对传送门、暴雨、闪电三款在三个引擎下的包）。

## 导出内容

### 体积轨迹

每个体积图层一条，格式与工坊一致：

- 静态参数：`gas`（体积名，见下文「体积清单」）、`grid`（体素数 X、Y、Z）、`gasFrames`（帧数）、`fire`、`burst`、`fogBank`、`band`、`tint`（线性颜色，已应用色调）、`order`（工坊的排序层号）、`groups`、`boxes`。
- `samples`：每 30 Hz 采样、每组依次是气体帧号、强度、密度系数 amount、步数、受火光照亮 ignition、烟尘遮挡 smoke cover，随后每个盒体 x、y、z、绕 Y 轴角度、宽、高、深（单位为设计半径）。
- 组是共用一对气体帧的若干盒体，最多 6 组、每组最多 3 个盒体（火圈）。循环效果的帧号不取模，结尾比开头整好多若干个周期（周期为该体积的帧数），引擎在两个采样之间线性插值也不会在接缝处跳动。
- `cards`：面片图层在原设计中的序号。工坊按图层顺序绘制，引擎把面片排序值改为 2 × 序号、体积改为 2 × 序号 + 1，两者交错的先后与工坊相同。

### 气体数据与细节噪声

气体数据是一张 PNG。两个基础体积 `rise.png` 和 `blast.png`（各 32 帧）在 `public/vfx/volume/`，随安装包附带；其余体积是云端预设（家族 `vfx_volume`），登录后下载、在内存里解密，导出时由 `core_daemon/vfx_volume.py` 取来放进包里（见 [PRESET_DELIVERY.md](PRESET_DELIVERY.md) 的「体积特效」）。每像素 RGB = 温度、烟尘、预烘焙的主光透射率。尺寸和帧数以 `manifest.json` 为准，见「体积清单」。噪声是工坊 `fineScale()` 生成的 32³ RGBA 格点，Godot 和 Unity 在运行时用同一个随机数公式生成，UE 随包附带图片。各引擎的格式：

| 引擎 | 包内文件 | 引擎内格式 | 理由 |
| --- | --- | --- | --- |
| Godot 4 | `volume_rise.png` 原文件，附 `.import` 指定 `image` 导入器 | 每帧一张 `ImageTexture3D`（64 × 64 × 高，RGB8），运行时从 Image 切片生成，同一张图的实例共用 | `image` 导入器无损，且不会先上传成一张 2D 纹理。三维纹理在 Forward+、Mobile 和 Compatibility 中都可用，硬件三线性过滤 |
| Unity 6 | `volume_rise.bytes`（PNG 原文件，改后缀避开纹理导入器） | 菜单构建时生成 32 个 `Texture3D` 资源（64 × 高 × 64，R8G8B8A8_UNorm，线性，无 Mip，Clamp，双线性） | 内置管线和 URP 都直接支持三维纹理；用代码写入像素，保证无损、无 sRGB 曲线 |
| UE 5 | `Volume/rise_00.png` … `rise_31.png`，每帧一条 4096 × 高的切片图；`Volume/noise.png` | 导入为 2D 源图后生成 32 个 `VolumeTexture`（`TC_VectorDisplacementmap` 即无压缩 BGRA8，非 sRGB，无 Mip） | 不压缩才没有 BC 块状误差；每帧一张体积纹理，最大边只有 96，移动端的三维纹理尺寸上限也够 |

三个引擎都用真正的三维纹理，不需要切片图集加手工三线性插值：三者都支持三维纹理，硬件过滤与工坊（WebGL2 `sampler3D`）一致，每次采样一次取样，比图集省一半以上的取样。

数据量（rise 每帧 64 × 64 × 96，blast 每帧 64 × 64 × 64，均 32 帧）：

| | rise | blast |
| --- | --- | --- |
| 包内 PNG（Godot、Unity） | 6.5 MiB | 2.9 MiB |
| UE 切片 PNG 合计 | 6.5 MiB | 2.9 MiB |
| GPU 显存（按 4 字节/体素，三个引擎及工坊相同） | 48 MiB | 32 MiB |
| Unity 磁盘上的 Texture3D 资源 | 48 MiB（文本序列化项目约为两倍） | 32 MiB |
| 细节噪声 | 128 KiB | 同左 |

campfire（rise）整包约 6.7 MB（Godot、Unity）、7.3 MB（UE）；爆炸（blast）约 5.7 MB、8.0 MB。

### 包内其他文件

- Godot：`volume.gd`（嵌入轨迹，挂在 `Effect.tscn` 的子节点 `Volume` 上）、`volume.gdshader`。`effect.gd` 不变。
- Unity：`<FX>Volume.cs`（与 `<FX>` 组件挂在同一个物体上）、`Volume.shader`、`VolumeMarch.hlsl`、`volume.json`。菜单 **Tools > AssetStudio > Build <FX> with volume** 先调用原来的 Build，再生成三维纹理、`Volume.mat` 并把体积组件加到预制体上。
- UE：独立插件 `Plugins/AssetStudioVolume`（依赖 AssetStudioVFX）、`VolumeMarch.hlsl`、`volume.json`。`import_effect.py` 把 BP_Effect 的父类换成 `AssetStudioVolumeEffect`，导入体积纹理，生成 `M_Volume` 和 `DA_Volume`。没有体积的包仍用原脚本和原插件。

旧的固定机位序列图（`spatial.png`）现在只用于体积以外的空间图层。UE 旧版 Niagara 路径不再包含体积图层。

## 体积清单与体积库

`public/vfx/volume/manifest.json` 只列两个基础体积（`rise`、`blast`）。云端体积的清单条目就是它们的 `meta`（没有 `file`，文件名固定为 `<名字>.png`），规则相同（`check_entry`）。每条：`file`（同目录的 PNG）、`size`（体素数 X、Y、Z）、`frames`、`fps`（解算时的帧率，只作记录；工坊仍按设计时长播放）、`burst`（单次或循环）、`fire`（有没有火焰数据，默认有）、`smoke`（烟的颜色，必填，见下）、`i18n`（基础体积的名称和简介，各语言；云端体积的放在资产的 `i18n` 里）。

工坊、守护进程和 AI 工具文字看到的是合并后的列表：基础体积加上目录里的云端体积，每项有 `state`（是否现在能用）。见 [PRESET_DELIVERY.md](PRESET_DELIVERY.md)。

**烟色 `smoke`**（每个条目必填）：三个乘数（R、G、B），每个在 0.05 到 3 之间（`core_daemon/vfx_volume.py` 的 `check_manifest` 校验）。四处步进着色器的烟都用同一条式子：底色 = mix((0.23, 0.285, 0.41), 图层颜色, 0.54) × `smoke`，再乘光照和阴影。以前的着色器在单次的烟（billow）和被火照亮的烟（ignition > 0）上另乘一个写死的 (0.31, 0.41, 0.55)，现在这个特例去掉了，颜色完全由体积数据决定。ignition 本身还在：它是火光照亮烟的那一项（烟里加上随热量变化的火色），与颜色无关。已有体积的值：三个爆炸 (0.24, 0.22, 0.21)，中性偏暖的深色烟灰；`rise`、`torch` 保留原来实际用到的 (0.31, 0.41, 0.55)，画面不变；`smoke_column` (1, 1, 1)，画面不变。(1, 1, 1) 就是不带色的循环烟亮度，浅色的烟和尘土用 2 到 2.6，乘数不同就是带颜色的烟，比如土黄的尘 (2.6, 2.0, 1.2)。颜色属于气体本身（烟灰、尘土、水汽），所以放在体积清单里，不放在图层上。它只乘烟的底色，光照、阴影和火光照亮的部分照旧，乘数够大时浅色烟会到白，没有上限问题。

四处运行时都按体积取这个值：工坊 `src/vfxVolume.ts` 的 uniform `smokeShade`；导出的每条体积轨迹带 `smoke` 字段；Godot `volume.gdshader` 的 `smoke_shade`（`volume.gd` 按轨迹设置）；Unity `Volume.shader`/`VolumeMarch.hlsl` 的 `SmokeShade`（`StudioVolume.cs` 每帧按轨迹设置）；UE 材质的向量参数 `SmokeShade`（插件按轨迹的 `SmokeShade` 设置，`import_volume.py` 填进轨迹）。各处的初始值都是 (1, 1, 1)，不再藏着别的颜色。`scripts/bake_vfx_volume.py` 从预设 `volume` 块的 `smoke` 取值（或 `--smoke R G B`，都没有时写 (1, 1, 1)），写进它输出的清单条目。`tests/backend/test_vfx_volume_export.py` 的常量测试检查四处着色器都是这条统一式子、不再有 `base *=` 的条件分支和旧常量。

工坊（`src/vfxVolume.ts`）、导出（`core_daemon/vfx_volume.py`）和三个引擎都从这里取尺寸和帧数，不再假定 64、96、32：

- 工坊按需读取合并列表（基础体积的清单是静态文件，其余来自本机守护进程），再按条目的尺寸切帧、建三维纹理；帧号按该体积的帧数循环或截止。云端体积加载不了时画同类的基础体积并提示，见 PRESET_DELIVERY.md。
- 导出把 `grid`、`gasFrames` 写进每条轨迹。Godot `volume.gd` 按它们切片；Unity 菜单按它们生成 `Texture3D`（组件上的 `gases` 列表按名字存每种体积的帧）；UE 导入脚本按它们设置切片尺寸和帧数，插件运行时用 `Frames` 的个数。
- 设计图层可选 `volume` 指定体积名（`core_daemon/vfx_design.py` 按合并列表校验：名字要存在（云端体积见过目录就算存在，没登录过的安装只认得基础体积，会得到 `AUTH_REQUIRED`），图层要是画成体积的火焰或烟雾，billow 图层配单次体积、其余配循环体积，火焰图层不能配没有火焰数据的体积）。不写时沿用原规则：billow 用 `blast`，其余用 `rise`。所以已有设计的画面和导出不变（见下）。

### 从解算到引擎

1. 解算：`node tools/vfx_sim/run.mjs --preset <预设> --size 64 --fields --no-bake --out <目录>`，得到 `fields/`（见 [VFX_SIM.md](VFX_SIM.md)）。
2. 烘焙：`python scripts/bake_vfx_volume.py <目录> <库>/<名字>.png [--grid X Y Z] [--frames N] [--no-crop] [--glow 火焰 温度]`，写出 PNG，打印清单条目。逻辑在 `core_daemon/vfx_volume_bake.py`：
   - 热量 = 火焰 × glowFlame + 温度 × glowTemperature（取场数据记录的解算预设权重，`--glow` 可改），烟尘 = 密度。
   - 先把场裁到气体到过的范围（X、Z 以中心对称取正方形，保留地面），再三线性重采样到目标网格（默认就是裁剪后的格数）。
   - 边缘淡出与 `scripts/build_vfx_volume.py` 相同（宽 64 格时侧面 7 格、顶部 14 格、地面 2 格，按宽度等比）。
   - 定标：每个通道按 `g × (v / 最大值)^k` 映射，使「存储值大于 1 的体素」的第 90 百分位和中位数落到参考资产的位置：循环体积对 `rise.png`（热量 41 / 158，烟尘 54 / 123），单次体积对 `blast.png`（热量 54 / 233，烟尘 71 / 186）。工坊着色器的常数是在这两张上调的，直方图一致，同样的着色器就有相近的分量。k 限制在 1 到 3，只会把过平的分布拉陡，不会抬高稀薄的尾巴。
   - 透射率与 `encode()` 相同的主光方向和积分，每格光学深度按 64 / 宽度缩放，宽 64 时与原脚本逐字节相同（有测试）。
   - 循环预设的接缝由解算器做好；改帧数时循环体积按周期重采样，接缝仍是普通的一步。
3. 看效果：`xvfb-run -a node tools/vfx_verify/workshop/library.mjs <库>/manifest.json [名字 ...]`，用工坊的步进着色器渲染平视、45°、俯视各四个时刻，写出 `<名字>_sheet.png`。库里的条目叠在产品清单上，所以也能拿 `rise`、`blast` 对照。
4. 加入产品：基础体积（只有 `rise`、`blast`）把 PNG 复制到 `public/vfx/volume/`、条目加进 `manifest.json`。其他体积是云端预设：烘焙时加 `--pack <内容包目录> --title-zh … --title-en … --about-zh … --about-en …`，直接写出内容包里的 `vfx_volume/<名字>/`（`payload.png`、`meta.json`、`thumb.png`；盒子切边的体积会被拒绝），在内容包仓库提交后用 `scripts/seed_cloud_assets.py` 灌库。不用改代码，AI 工具文字里的体积名也自动更新；设计图层写上 `volume` 即可使用，导出会带上这份数据。导出时设计用到的云端体积加载不了（未登录、离线没下载过）会拒绝导出，不用基础体积顶替。

引擎对照也可以换清单：`parity.mjs --cases <cases.json> --volumes <含 manifest.json 的目录>`，`compare.py --cases <cases.json>`。用候选库的 campfire（40 × 64 × 40，64 帧）和 explosion_small（64³，48 帧）替换两组示例的体积图层后，工坊与 Godot 的体积区平均差 0.48 到 0.94 级，重合度 0.945 到 0.998（`vfx-evidence/volume-export/library_parity.json`，示例图 [library_campfire_f41_high](vfx-evidence/volume-export/library_campfire_f41_high.png)）。

改成清单驱动后，`rise.png`、`blast.png` 未改动；两组示例的工坊截图和 Godot 截图与改动前逐字节相同，对照数字与 `parity.json` 完全一致。导出包里只有运行时代码和每条轨迹新增的 `grid`、`gasFrames` 两个字段不同，气体数据、切片、轨迹采样和说明文字都不变。

## 着色器移植

步进算法和全部常数与 `vfxVolume.ts` 相同：盒体正面光栅化，求出射距离，屏幕空间交错梯度噪声抖动起点，每单位盒长 `steps` 步（工坊值：火焰单盒 108、烟雾 78、多盒 60、火圈火墙 44），三层扭曲噪声，火焰的发光与收缩，烟雾的深阴影加两个朝光探针，比尔-朗伯积分，透射率低于 0.006 提前结束，火焰的色调压缩与不透明度修正。

| 引擎 | 文件 | 形式 |
| --- | --- | --- |
| Godot | `bridges/vfx/volume.gdshader` | spatial 着色器，unshaded，盒体 `BoxMesh` |
| Unity | `bridges/vfx/Volume.shader` + `VolumeMarch.hlsl` | 内置管线和 URP 两个 SubShader（与 Flow.shader 相同的做法），`Resources` 自带立方体 |
| UE | `VolumeMarch.hlsl` 放进材质的 Custom 节点 | 半透明 Unlit 材质，`/Engine/BasicShapes/Cube`，每个盒体一个 StaticMeshComponent 和动态材质实例 |

`VolumeMarch.hlsl` 是 Unity 和 UE 共用的函数体，只有三处取样宏由各自定义。Unity 和 UE 的设计坐标与引擎坐标手性相反（Unity 镜像 Z，UE 为 (−Z, X, Y)），着色器先把盒体局部坐标换回设计坐标再步进，所以体积不会被镜像。

一个统一的画质设置：Godot `quality`、Unity `quality`、UE `Quality`，是步数倍率，默认 1 即工坊步数，范围 0.25 到 2。引擎循环上限 384 步（工坊 192），默认步数下最多 187 步，从不触及上限。

### 灯光

工坊的主光是世界空间方向 (−0.54, 1, 0.68)，白色。体积着色用它做两个朝光探针和边缘光，预烘焙透射率按同一方向烘焙。引擎里改为场景主方向光：

- Godot：`key_light` 指定的 DirectionalLight3D，否则取场景中可见、能量最大的一盏。方向取其 +Z 轴（指向光源），颜色为 `light_color`（换成线性）乘 `light_energy`。
- Unity：`keyLight`，否则 `RenderSettings.sun`，否则强度最大的方向光。颜色为 `color.linear × intensity`。
- UE：`Key Light`，否则大气太阳光，否则强度最大的定向光。颜色取 `LightColor`，不乘强度（UE 的勒克斯与这里的发光材质没有直接换算，亮度沿用原插件的发光材质）。

光色只乘直射部分（深阴影与探针得到的 `shadow² × (1.48 + 0.59 × 边缘光)`，雾层是 `0.48 × shadow`），环境项、火焰发光和火光照亮烟雾不受影响。工坊同样增加了 `keyDirection`、`keyColor` 两个参数，默认值就是原来的常数，画面不变。场景里没有方向光时，引擎用工坊的默认方向和白光。

### 深度裁切

工坊原来没有深度裁切：盒体正面通过深度测试后，盒内位于墙体或地面背后的气体也会画到前面。现在四处都在步进前读取不透明物体的深度，把步进长度截到与物体相交处，体积在交界处自然变淡：

- 工坊：每帧在画第一个盒体前，用同一台相机把场景中不透明的物体渲染一次深度（隐藏半透明物体和体积本身），与 Three.js 自带的 Reflector 同样的嵌套渲染方式。
- Godot：`hint_depth_texture`，Forward+/Mobile 与 Compatibility 的 NDC 换算分别处理。已在 Compatibility 下实测。
- Unity：`_CameraDepthTexture`。内置管线由脚本自动给相机打开深度纹理；URP 需要在管线资源里勾选 Depth Texture，脚本检测到未开启时不裁切。
- UE：材质的 SceneDepth 与 PixelDepth。

都可以关闭：Godot `depth_clip`、Unity `depthClip`、UE `Depth Clip`。

## 本地验证结果

环境：无 GPU。工坊为 headless Chromium（Playwright 自带的 chrome-headless-shell 1254，WebGL2 跑在 SwiftShader 上，需在 Xvfb 下启动），Godot 4.7.2 的 Compatibility 渲染器（OpenGL 3，Mesa llvmpipe，Xvfb）。

两个例子都来自本地规划器：`rise` 是「橙色篝火」（循环，烟柱加两层燃烧核心），`blast` 是「爆炸」（单次，火球加烟团）。各取两个时刻（rise 第 12、41 帧，blast 第 16、30 帧），三个机位：平视（仰角 6°）、45°、俯视 75°，方位 25°，视角 40°，384 × 384。场景有地面和一根穿过体积的不透明方柱，用来检查深度裁切。两边只画体积图层。

平均绝对差（0 到 255，RGB 三通道平均）。「整幅」按整张图计；「体积区」只计两张图中任一张与空地面或背景不同的像素（含方柱）。重合度为两边都有画面的像素占任一边有画面的像素的比例。取景按相同相机参数对齐，另在 ±3 像素内搜索平移，结果都是 0。

| 画面 | 整幅 | 体积区 | 重合度 |
| --- | --- | --- | --- |
| rise 第 12 帧 平视 | 0.31 | 0.95 | 0.989 |
| rise 第 12 帧 45° | 0.41 | 0.88 | 0.971 |
| rise 第 12 帧 俯视 75° | 0.40 | 1.02 | 0.974 |
| rise 第 41 帧 平视 | 0.30 | 1.02 | 0.987 |
| rise 第 41 帧 45° | 0.40 | 0.92 | 0.980 |
| rise 第 41 帧 俯视 75° | 0.39 | 1.01 | 0.972 |
| blast 第 16 帧 平视 | 0.35 | 1.14 | 0.996 |
| blast 第 16 帧 45° | 0.45 | 0.97 | 0.996 |
| blast 第 16 帧 俯视 75° | 0.46 | 0.97 | 0.996 |
| blast 第 30 帧 平视 | 0.42 | 1.26 | 0.995 |
| blast 第 30 帧 45° | 0.48 | 0.96 | 0.997 |
| blast 第 30 帧 俯视 75° | 0.51 | 1.01 | 0.997 |

体积区的平均差约 1/255，差异集中在体积边缘的单个像素（两边的光栅化和插值精度不同），形状、明暗和深度裁切位置一致。Godot 加载导入后的 `Effect.tscn` 与按原始文件搭建节点得到的 12 张图逐像素相同。

左为工坊，中为 Godot 导出，右为差值放大 4 倍。俯视（75°）对照：

- [rise 第 12 帧俯视](vfx-evidence/volume-export/rise_f12_top.png)、[rise 第 41 帧俯视](vfx-evidence/volume-export/rise_f41_top.png)
- [blast 第 16 帧俯视](vfx-evidence/volume-export/blast_f16_top.png)、[blast 第 30 帧俯视](vfx-evidence/volume-export/blast_f30_top.png)

从上往下看是一团有厚度、有明暗的火焰和烟，不是一张立着的图。其余对照图在 `docs/vfx-evidence/volume-export/`，数字在同目录 `parity.json`。Godot 绕场一周的 48 帧（含面片图层）在 [orbit_rise](vfx-evidence/volume-export/orbit_rise.png) 和 [orbit_blast](vfx-evidence/volume-export/orbit_blast.png)（每张拼 12 帧，取每 4 帧一张）。

另外两项检查：

- HLSL 逻辑：`tools/vfx_verify/hlsl_check.py` 把 `VolumeMarch.hlsl` 逐词换成 Godot 着色语言（float3 → vec3、lerp → mix 等）放进 Godot 渲染，12 张图与手写的 GLSL 移植**逐像素相同**。这说明 Unity 和 UE 共用的函数体与工坊算法一致。HLSL 本身用 glslangValidator 11.7 的 HLSL 前端编译通过（Unity 部分用最小的 UnityCG 替身）。
- C#：`StudioVolume.cs` 和 Unity 验证脚本用 .NET 10 SDK 针对最小的 UnityEngine 替身编译通过，只能发现语法和自身类型错误，不能证明 Unity API 用法正确。（后来已在真实 Unity 中运行，见下一节。）

后端测试 `tests/backend/test_vfx_volume_export.py`：各引擎包里有气体数据、噪声和轨迹，体积图层不再生成面片贴图或进入序列图，循环接缝连续，噪声与工坊逐字节相同，Godot 着色器和 HLSL 包含工坊步进循环中的全部数值常数，三款无体积设计的包与改动前相同。

## GPU 机器上的验证（2026-12-15）

Windows 机器、NVIDIA 显卡，通过桥接运行。同样的两组示例、六个时刻和机位、384 × 384，对照的工坊图就是上表用的那 12 张。

- Unity 6000.3.27f1，内置渲染管线（没有装 URP），Direct3D 11。`VfxVerify` 跑通：两个效果都生成了 32 帧 `Texture3D`、`Volume.mat` 和预制体，12 张静帧和两组 48 帧绕场图齐全，控制台没有着色器或脚本错误。分别在 Linear（Unity 6 新工程的默认）和 Gamma 色彩空间各跑一遍。
- Godot 4.7.2 stable，Forward+ 渲染器，`capture.gd` 跑通，导入后的 `Effect.tscn` 直接加载（不是按原始文件搭的节点）。

体积区平均差（0 到 255，算法同上表）：

| 画面 | Unity Gamma | Unity Linear | Godot Forward+ | Godot Forward+ 对 Unity Linear |
| --- | --- | --- | --- | --- |
| rise 第 12 帧 平视 | 0.63 | 8.34 | 8.15 | 0.66 |
| rise 第 12 帧 45° | 0.35 | 4.27 | 4.22 | 0.43 |
| rise 第 12 帧 俯视 75° | 0.42 | 3.82 | 3.75 | 0.33 |
| rise 第 41 帧 平视 | 0.70 | 7.91 | 7.71 | 0.71 |
| rise 第 41 帧 45° | 0.40 | 4.76 | 4.69 | 0.46 |
| rise 第 41 帧 俯视 75° | 0.44 | 4.10 | 4.02 | 0.35 |
| blast 第 16 帧 平视 | 0.69 | 8.91 | 8.65 | 0.97 |
| blast 第 16 帧 45° | 0.44 | 8.44 | 8.40 | 0.73 |
| blast 第 16 帧 俯视 75° | 0.36 | 9.84 | 9.85 | 0.75 |
| blast 第 30 帧 平视 | 0.55 | 10.15 | 9.93 | 0.69 |
| blast 第 30 帧 45° | 0.41 | 9.71 | 9.64 | 0.53 |
| blast 第 30 帧 俯视 75° | 0.37 | 10.52 | 10.48 | 0.50 |

重合度：Unity Gamma 0.990 到 0.999，Unity Linear 与 Godot Forward+ 0.935 到 0.994。取景平移都是 0。

怎么读：

- Unity Gamma 与工坊只差 0.35 到 0.70 级，比本机软件渲染的 Godot 还近。工坊在 sRGB 空间混合，Unity Gamma 也是，所以这一列直接说明 `Volume.shader` + `VolumeMarch.hlsl` 在真实 Unity 里与工坊算法一致：形状、明暗、火焰色调、深度裁切位置都对。
- Unity Linear 和 Godot Forward+ 都在线性空间混合，与工坊差 4 到 10 级；两者彼此只差 0.3 到 1 级。差异全在半透明处：线性混合让半透明的火和烟在暗背景上更亮（blast 俯视的体积区红通道平均高约 22 级，不透明的核心不变）。这是混合空间不同，不是着色器错误，见「已知限制」。
- 俯视：从上往下看是一团有厚度、有明暗的火焰，周围是烟，木条和方柱处截断，与工坊一致。左为工坊，中为引擎，右为差值放大 4 倍：Unity Linear [rise 第 12 帧](vfx-evidence/volume-export/gpu/unity_rise_f12_top.png)、[rise 第 41 帧](vfx-evidence/volume-export/gpu/unity_rise_f41_top.png)、[blast 第 16 帧](vfx-evidence/volume-export/gpu/unity_blast_f16_top.png)、[blast 第 30 帧](vfx-evidence/volume-export/gpu/unity_blast_f30_top.png)；Unity Gamma [rise 第 41 帧](vfx-evidence/volume-export/gpu/unity_gamma_rise_f41_top.png)、[blast 第 16 帧](vfx-evidence/volume-export/gpu/unity_gamma_blast_f16_top.png)；Godot Forward+ [rise 第 41 帧](vfx-evidence/volume-export/gpu/godot_forward_plus_rise_f41_top.png)、[blast 第 16 帧](vfx-evidence/volume-export/gpu/godot_forward_plus_blast_f16_top.png)。
- 绕场一周（含面片图层，每 4 帧取一张，上排 Godot Forward+，下排 Unity Linear）：[orbit_rise_gpu](vfx-evidence/volume-export/gpu/orbit_rise_gpu.png)、[orbit_blast_gpu](vfx-evidence/volume-export/gpu/orbit_blast_gpu.png)。两个引擎逐帧一致，体积随机位转动，没有立着的图。

全部数字在 `vfx-evidence/volume-export/gpu/parity_gpu.json`。截图耗时只说明能实时跑：Unity 每张 5 到 12 毫秒（`Camera.Render` 加回读），Godot 每张 10 到 26 毫秒（含等两帧），第一张因编译着色器约 0.4 秒；不是性能测量。

**烟色改为每个体积的值之后（2026-12-15 下午）**：上表是改动前的画面。改动后 `blast` 的烟变成中性偏暖的深色（`smoke` (0.24, 0.22, 0.21)），`rise` 的值没变。验证工程另加第三组 `tinted`：同一个爆炸设计，单次图层改用 `blast_tinted`，即 `blast` 的气体配 `smoke` (2.6, 2.0, 1.2) 土黄色的烟（这个条目只在 `tools/vfx_verify/volumes.json`，不进产品清单；`make_packages.py` 和 `parity.mjs` 把它叠在产品清单上）。三组在同一台机器上重拍，体积区平均差：

| 画面 | Unity Gamma | Unity Linear | Godot Forward+ | Godot Forward+ 对 Unity Linear |
| --- | --- | --- | --- | --- |
| rise 第 12 帧 平视 | 0.63 | 8.34 | 8.15 | 0.66 |
| rise 第 12 帧 45° | 0.35 | 4.27 | 4.22 | 0.43 |
| rise 第 12 帧 俯视 75° | 0.42 | 3.82 | 3.75 | 0.33 |
| rise 第 41 帧 平视 | 0.70 | 7.91 | 7.71 | 0.71 |
| rise 第 41 帧 45° | 0.40 | 4.76 | 4.69 | 0.46 |
| rise 第 41 帧 俯视 75° | 0.44 | 4.10 | 4.02 | 0.35 |
| blast 第 16 帧 平视 | 0.72 | 9.43 | 9.17 | 0.98 |
| blast 第 16 帧 45° | 0.44 | 9.28 | 9.21 | 0.74 |
| blast 第 16 帧 俯视 75° | 0.36 | 10.84 | 10.82 | 0.76 |
| blast 第 30 帧 平视 | 0.58 | 10.46 | 10.24 | 0.68 |
| blast 第 30 帧 45° | 0.41 | 10.41 | 10.33 | 0.51 |
| blast 第 30 帧 俯视 75° | 0.36 | 11.22 | 11.16 | 0.48 |
| tinted 第 16 帧 平视 | 0.66 | 7.48 | 7.26 | 0.94 |
| tinted 第 16 帧 45° | 0.42 | 5.95 | 5.94 | 0.70 |
| tinted 第 16 帧 俯视 75° | 0.34 | 6.68 | 6.71 | 0.70 |
| tinted 第 30 帧 平视 | 0.55 | 9.84 | 9.68 | 0.72 |
| tinted 第 30 帧 45° | 0.41 | 8.35 | 8.29 | 0.56 |
| tinted 第 30 帧 俯视 75° | 0.36 | 8.99 | 8.96 | 0.56 |

结论与上表相同：Unity Gamma 与工坊差 0.34 到 0.72 级，线性混合的 Unity Linear 和 Godot Forward+ 差 4 到 11 级、彼此差 1 级以内。`tinted` 和 `blast` 在烟的部分平均差约 21 级（偏黄），三处都确实用了体积的烟色。本机另做两项：Godot Compatibility 对工坊 `rise` 0.88–1.02、`blast` 1.06–1.57、`tinted` 0.80–0.92 级；`tools/vfx_verify/hlsl_check.py` 把 HLSL 函数体换进 Godot 后，三组的图与 GLSL 移植逐像素相同。UE 的代码（`AssetStudioVolume.h/.cpp`、`import_volume.py`）同步改了，没有运行过。数字在 `vfx-evidence/volume-export/gpu/smoke_parity.json`。

桥接上重跑时遇到一次：把桥接工程切回 `main` 再切回来后，Unity 里上次生成的 `Assets/fx/tinted/Volume.mat` 和预制体还在（它们不进 Git），重用后画面是一整块品红色。事后查那份材质（改名为 `Volume_stale.mat` 留在桥接工程里），它的 `m_Shader` 是空引用：材质记的是旧 `Volume.shader` 的 GUID，而当时 `main` 上没有 `tinted` 目录，Unity 在 `main` 上启动时删掉了没有资源的 `.meta`，切回来后着色器拿到新 GUID。生成的材质和预制体不检查自己引用的着色器和脚本还在不在，所以一直用着坏材质（同时出现的「Existing prefab uses other materials」和 `BuildVolume` 里的空引用异常是同一原因）。

照「先导入旧包，再把新包放进同一目录」两次复现都没有出现品红，见下文「重复导出到同一目录」。

第一次在 Unity 里跑时遇到的问题都在验证工程，运行时文件（`StudioVolume.cs`、`Volume.shader`、`VolumeMarch.hlsl`）一处没改：

- 工程没有 `ProjectSettings/ProjectVersion.txt`，桥接不认它是 Unity 工程；也缺桥接需要的 `com.unity.pipeline` 包。已补上（6000.3.27f1）。
- 桥接不能点菜单、不能执行任意 C#，只能启动测试。加了显式测试 `VfxVerifyRun.Linear` / `VfxVerifyRun.Gamma`（`Assets/VfxVerify/Tests`，需 `com.unity.test-framework`），调用新的 `VfxVerify.Capture(尺寸, 色彩空间, 是否绕场, 输出目录)`。
- 第一次截图里体积盖住了方柱和木条：场景用的 `Unlit/Color` 没有 ShadowCaster 通道，内置管线的 `_CameraDepthTexture` 里没有这些物体，深度裁切无从生效。改用自带深度通道的 `Hidden/VfxVerify/Flat` 后体积在方柱处截断。用户场景里的标准材质都有这个通道，不受影响。
- `report.json` 的耗时字段格式写错（插值字符串里的 `:F1}}}`），已改。

## 工坊改为线性混合（2026-12-15 晚）

**改动前工坊到底怎么画**：特效工坊的视口（`src/Viewport.tsx`，工坊和导演台共用）并不直接画到 sRGB 画布上。自 12 月 3 日起它一直经过 `src/postProcess.ts`：先画进半浮点目标（这一步已经在线性空间混合），再做 ACES 色调映射、泛光和暗角，最后写到画布时没有编码成 sRGB。地面着色器写的是显示值，特效材质写的是线性值，两者混在一起再过 ACES。上面那些表里的「工坊」是对照工具直接画到 sRGB 画布的结果（`parity.mjs` 原来的做法），这条路径只有选方案对话框、样张工具和空间图层烘焙在用，用户在工坊视口里看到的是另一套。把对照场景按改动前的工坊视口画（`--mode=filmic`），与任何引擎的体积区平均差都是 43 到 50 级，主要是色调映射和没有编码。

**验证**：对照工具加了 `--mode`：`canvas` 直接画到 sRGB 画布，`linear` 是改动后的工坊视口（同一个 `createLinearOutput`），`filmic` 是导演台。另加两组只有面片的效果：`glow`（「治疗光环」，亮色光晕、光环、碎片、星点）和 `veil`（「烟雾」按经典面片画，半透明灰雾），在 Godot 和 Unity 里只显示面片图层。体积区平均差（每组六张，最小到最大，括号内为均值）：

| 工坊 | 引擎 | rise | blast | tinted | glow（面片） | veil（面片） |
| --- | --- | --- | --- | --- | --- | --- |
| 线性目标 | Godot Forward+ | 0.41–0.79 (0.54) | 0.49–1.07 (0.73) | 0.57–1.02 (0.73) | 0.26–2.66 (1.05) | 0.53–1.61 (0.98) |
| 线性目标 | Unity Linear | 0.24–0.47 (0.34) | 0.21–0.50 (0.33) | 0.21–0.46 (0.30) | 0.46–0.73 (0.57) | 0.25–0.52 (0.37) |
| sRGB 画布 | Godot Forward+ | 3.75–8.15 (5.42) | 9.17–11.16 (10.15) | 5.94–9.68 (7.81) | 7.68–10.58 (9.01) | 12.50–18.26 (14.48) |
| sRGB 画布 | Unity Linear | 3.82–8.34 (5.53) | 9.28–11.22 (10.27) | 5.95–9.84 (7.88) | 8.05–10.73 (9.24) | 12.31–18.40 (14.50) |
| sRGB 画布 | Unity Gamma | 0.35–0.70 (0.49) | 0.36–0.72 (0.48) | 0.34–0.66 (0.46) | 0.48–0.93 (0.65) | 0.27–0.64 (0.46) |
| sRGB 画布 | Godot Compatibility（本机） | | | | 0.55–2.97 (1.34) | 0.58–1.41 (0.87) |

重合度在线性目标下都在 0.96 以上。面片的差别和气体一样来自混合空间：半透明面片在画布上差 8 到 18 级，换成线性目标后在 1 级左右。`glow` 对 Godot 的 2.2 到 2.7 级只出现在平视的两张，是贴地的薄面片在掠射角下的纹理过滤差别（Godot 的 Mip 和各向异性），不是颜色。导出的面片只有 alpha 混合一种（Godot `TRANSPARENCY_ALPHA`、Unity `Blend SrcAlpha OneMinusSrcAlpha`），工坊的设计面片也是普通混合，所以没有可以对照的加法混合面片；工坊里加法混合的只有大气粒子（火星、余烬等），它们进引擎时是烘焙好的固定视角序列图。体积的线性目标数字与改动前直接在测试里搭的临时版本完全一致。数字在 `vfx-evidence/volume-export/gpu/linear_parity.json`，`veil` 的两种对照图：[画布](vfx-evidence/volume-export/gpu/veil_canvas_vs_godot_forward_plus.png)、[线性目标](vfx-evidence/volume-export/gpu/veil_linear_vs_godot_forward_plus.png)（左工坊、中 Godot Forward+、右差值放大 4 倍）。

**产品里的改动**：`src/postProcess.ts` 新增 `createLinearOutput`：场景画进半浮点、4 倍多重采样的目标（大小取画布的绘制缓冲，逐像素对应），再用一个全屏面片拷到画布，拷贝时由 three.js 编码成 sRGB；不做色调映射、泛光和暗角。`Viewport` 新增 `bloom` 属性，导演台传 `bloom`，仍走原来的 `createPostProcessor`，画面不变；工坊不传，走线性输出。地面着色器写的是显示值，在线性输出下先解码再输出（后来统一由 `displayShader()` 处理，见下一节），所以地面像素不变：同一画面里只有地面的区域与直接画到画布时最多差 1 级，均值 0.00。体积的深度预渲染按当前目标的大小取深度，在线性目标里照常工作（`blast` 和 `tinted` 在方柱处截断，与引擎一致）。

**画面变化**：六个已上架体积改动前后的样张在 `vfx_library/tune/p5/sheets/<名字>_linear_compare.png`（每张三行：sRGB 画布即调参时看的样张、改动前的工坊视口、改动后的工坊视口）。与 sRGB 画布相比，变化超过 2 级的像素占 rise 7.6%、torch 13.8%、smoke_column 6.7%、blast 12.3%、explosion_small 8.7%、explosion_large 10.2%，都在半透明的边缘和烟里：火的边缘更亮更宽，爆炸后期的烟更淡、更偏橙褐。没有重新调参。与改动前的工坊视口相比变化更大（去掉了色调映射、泛光和暗角）。旧的面片和程序化效果（`effects.ts`、`realisticVfxShaders.ts`、`particles.ts` 里不经颜色管理、直接写显示值的着色器）在线性输出下也会变亮，下一节统一处理了。

**哪些引擎设置与工坊一致**：Godot Forward+、Unity Linear（Unity 6 新工程默认）和 UE 在线性空间混合，与工坊一致（Godot、Unity 实测 1 级左右；UE 未运行）。Godot Compatibility 和 Unity Gamma 项目在 sRGB 空间混合，是近似：半透明的火、烟和面片比工坊暗，体积区平均差 4 到 11 级、面片 8 到 18 级，不透明部分不变。Godot Mobile 渲染器也在线性空间混合，未测。

## 所有特效绘制路径同一种颜色（2026-12-15 晚）

工坊视口改为线性输出后，其他画特效的地方逐一对齐。规则只有一条：着色器输出线性值，混合在线性空间里做，最后一步编码成 sRGB。

| 路径 | 改动前 | 现在 |
| --- | --- | --- |
| 旧着色器：`effects.ts`、`realisticVfxShaders.ts`、`particles.ts` 的 33 个 `ShaderMaterial`，以及舞台地面 | 不经颜色管理，直接写显示值；在线性视口里又被编码一次，偏亮 | 都通过 `src/displayShader.ts` 的 `displayShader()` 创建：原 `main()` 改名后照常运行，结尾把结果从 sRGB 解码成线性，再交给 three.js 按当前输出编码。在 sRGB 画布上解码再编码等于原样，所以画法不变；在线性视口里落到同样的像素，混合在线性空间做。导演台的电影感通道（`createPostProcessor`）一直把这些着色器的原始值送进色调曲线，它绘制时把共享的 `displayDecode` 关掉，画面不变。地面原来的 `uLinearOut` 开关去掉了 |
| 选方案对话框（`VfxComposer.tsx`） | 直接画到 sRGB 画布 | `createLinearOutput` |
| AI 评审接触图（`reviewSheet`） | 直接画到 sRGB 画布 | `createLinearOutput` |
| 空间效果检查（`inspectSpatial`） | 直接画到透明的 sRGB 画布 | `createLinearOutput({ alpha: true })`，拷贝时保留覆盖度 |
| 库图标（`vfxDesign.ts` 的 `spatialIcon`） | 直接画到 sRGB 画布 | `createLinearOutput` |
| 空间序列图烘焙（`bakeSpatial`） | 见下 | 见下 |
| 样张工具和对照工具（`library.mjs`、`parity.mjs`） | 已在上一节改为默认 `--mode=linear` | 面片组改为画视口用的整个效果对象（`createEffect`），旧内置效果也一样 |

**烘焙序列图存的是什么**：直通 alpha（非预乘），颜色按 sRGB 编码，8 位 PNG，引擎按 sRGB 贴图采样后做普通 alpha 混合；格式没有变。改动前，图层画在透明的 sRGB 画布上：每个片元先编码再混合，所以同一张图里相互重叠的图层是在 gamma 空间混合的；读回的是预乘、已编码的值，alpha 取 alpha 和三个颜色通道（编码后）中最大者，颜色除以它。现在图层画进线性半浮点、4 倍多重采样的目标，在线性空间里混合；读回预乘的线性颜色，alpha 取覆盖度和最亮的线性通道中较大者（这样纯加法的光在透明背景上也保留下来，变成自发光颜色），颜色除以 alpha 后再编码成 sRGB。引擎在线性管线里合成这张图时，得到的正是目标里的预乘颜色。单独一层在旧做法里已经是对的（编码前后相除抵消），差别只在重叠和加法的光上。

**测量**：三个预设。`rune`（星环法阵，发光、大量加法混合）和 `magma`（裂地熔岩，以不透明的岩块为主）是库里的旧内置效果，工坊用旧着色器画；`frost`（「冰霜」设计）的冰柱和冰屑图层导出为烘焙序列图。体积区平均差（0 到 255）：

| 比较 | rune | magma | frost |
| --- | --- | --- | --- |
| 工坊视口，改动前对改动后 | 0.8–5.1 | 25.0–31.5 | 0 |
| 导演台（电影感），改动前对改动后 | 0 | 0 | 0 |
| sRGB 画布，改动前对改动后 | 0（最大 1） | 0（最大 1） | 0 |
| 工坊视口对 Godot Forward+，改动前 | 37.2–43.9 | 21.9–34.3 | 32.6–38.5 |
| 工坊视口对 Godot Forward+，改动后 | 36.8–42.9 | 19.2–32.0 | 32.5–38.5 |
| 烘焙层：工坊视口对序列图在线性管线里的合成，改动前 | | | 0.57–0.90 |
| 烘焙层：工坊视口对序列图在线性管线里的合成，改动后 | | | 0.25–0.65 |
| 烘焙层：同上，按 sRGB 管线合成（Unity Gamma、Godot Compatibility） | | | 2.4–9.5 |

怎么读：

- 旧着色器的改动只影响线性视口：`magma` 的熔岩、烟和光晕原来被编码两次，现在回到写的颜色，岩块内部（不透明）不变，差别在岩块边缘的抗锯齿和加法的光（线性空间里叠加更亮），[对照图](vfx-evidence/volume-export/gpu/magma_linear_vs_canvas_f20_high.png)（左线性视口、中 sRGB 画布、右差值 ×4）。导演台和 sRGB 画布逐像素不变。
- `rune` 和 `magma` 与引擎差 20 到 44 级，原因不是颜色：库里的旧内置效果在工坊里由 `effects.ts` 的专用着色器画（星环、圣晶、岩块、熔岩裂缝、体积云片），导出时由 `vfx_presets.design_graph` 换成分层设计的面片（花瓣、光环、碎片），引擎里是另一幅画，重合度只有 0.1 到 0.8。改颜色对这个差距几乎没有影响（改动前后差不到 3 级）。要让这类效果在引擎里与工坊一致，要么先在工坊里「转为分层设计」（之后走设计面片的路径，已实测 1 级左右），要么等旧着色器换成可组合的材质。
- `frost` 在引擎里是一张固定朝 +Z 的竖直面片，工坊里是真正的三维冰柱；用 8° 平视、正对面片的机位对照仍差 32 到 39 级，是几何（透视、面片没有厚度，烘焙机位俯角 24.6°）造成的，与颜色无关。所以序列图的颜色单独核对：`bake.mjs --preview` 用烘焙机位、同样只保留烘焙的图层，画出工坊视口的图（底色为地面色），与序列图在线性管线里合成到同一底色上的结果比较，改动后 0.25 到 0.65 级。改动前是 0.57 到 0.90 级，差别集中在冰柱重叠和发光处。数字在 `vfx-evidence/volume-export/gpu/draw_paths_parity.json`，[第 30 帧合成对照](vfx-evidence/volume-export/gpu/frost_sheet_linear_composite_f30.png)（左工坊视口、中合成、右差值 ×4）。
- 实际应用里核对过一次（`studio` 默认的星环法阵，F000）：线性视口里只有地面的区域与 sRGB 画布最多差 1 级、均值 0；旧着色器的光柱不再偏亮。

对照工具：`make_packages.py` 新增 `rune`、`magma`（从 `legacy.json` 取库里的原始效果，由 `workshop/legacy.mjs` 从 `src/library.ts` 导出）和 `frost`（`sheet`：先跑 `workshop/bake.mjs` 把序列图烘焙到 `tools/vfx_verify/sheets/`，再跑一次 `make_packages.py` 打进包里）。每组可以带自己的 `cameras`、`azimuth`；`all` 组截图时面片和体积都显示。`parity.mjs --only=a,b` 只画指定的组。

## 重复导出到同一目录（2026-12-15 晚）

**原因**：Unity 包里只有源文件（脚本、着色器、贴图、`motion.json`、`volume.json`、气体 `.bytes`），预制体、`Volume.mat`、面片材质和 `Texture3D` 是 `Build` / `Build with volume` 在用户工程里生成的。改动前的生成代码：已有预制体就保留（只看面片材质的着色器对不对，不对就提示后返回），`Volume.mat` 有就重用，气体帧按 `<气体>_<帧>` 文件名重用，面片材质和 `Quad` 每次用 `GenerateUniqueAssetPath` 另起新名字。于是：

- 同一标识原地覆盖（内容变了但效果源没变，例如应用更新换了贴图、气体或面片颜色算法）：面片颜色（写在生成的材质里）和气体（重用旧帧）都是旧的；同名贴图文件被 Unity 原地重新导入，所以面片贴图会更新。
- 删除包文件后编辑器重新打开过：Unity 删掉没有资源的 `.meta`，放回的文件拿到新 GUID。生成的预制体上的脚本引用和 `Volume.mat` 的着色器引用都悬空（`m_Shader` 为空），`BuildVolume` 抛空引用异常；把预制体挪开后 `Volume.mat` 重用，画面是品红。这就是第一次遇到的情况。
- 每次导出到同一目录都多出 `form0 1.mat`、`Quad 1.asset` 之类的副本。

**修改**（`bridges/vfx/StudioEffect.cs`、`StudioVolume.cs`，生成到每个包的脚本里）：

- `StudioEffect.Build` 每次都按 `motion.json` 重建预制体，原地保存（预制体 GUID 不变，场景里的实例跟着更新；自定义请放在预制体变体或实例上）。面片材质写到固定的 `<图层>.mat`，已有就原地改着色器、贴图、颜色和顺序；`Quad.asset` 原地更新。不再保留旧预制体，也不再出现副本。
- `BuildVolume` 发现 `Volume.mat` 的着色器不是当前的 `Volume.shader` 就换上；每次重新取气体帧。
- 气体帧改名为 `<气体>_<内容哈希 8 位>_<帧>`（`.bytes` 的 MD5），同名气体换了数据就生成新帧，同一气体旧内容的帧（包括旧命名 `<气体>_<帧>`）删掉；内容没变时直接重用，不重算。

**GPU 机器上的验证**（桥接的 Unity 6000.3 Linear 与 Godot 4.7.2 Forward+，新加的 `reexp` 组：「爆炸」设计，面片和体积都显示；`tools/vfx_verify/reexport.py` 生成三个版本，每一步提交、拉取、截图。v1 橙色，气体 `reexp_gas` 用 `blast` 的数据；v2 是用户改过后再导出：蓝色、一个面片换成自定义贴图、气体换成 `explosion_small`，标识变了；v3 是 v1 原地覆盖：同一标识，`reexp_gas` 换成 `explosion_small` 的数据，`motion.json` 里的面片颜色改成蓝色，`glow.png` 换成 `ring.png`）。数字是第 30 帧 45° 整帧平均差（0 到 255）：

| 情形 | 引擎 | 改动前的包代码 | 修改后的包代码 |
| --- | --- | --- | --- |
| 1. 修改后导出到同一目录（v1 → v2） | Unity | 画面是新的，对 Godot 0.27；多出 `form0 1.mat` 等 5 个材质和 `Quad 1.asset` | 画面是新的，对 Godot 0.27；不再产生副本 |
| 1. 同上 | Godot | 画面是新的 | 同左 |
| 2. 删除包文件、重启编辑器、放回（v3） | Unity | `BuildVolume` 空引用异常（预制体的脚本引用悬空），`Volume.mat` 的 `m_Shader` 为空 | 正常生成，`Volume.mat` 指回新的 `Volume.shader`；对 Godot 0.23 |
| 2. 同上 | Godot | 与原地覆盖的结果逐像素相同 | 同左 |
| 3. 同一标识原地覆盖（v1 → v3） | Unity | 旧的：面片仍是橙色、气体仍是 `blast`（对 v1 只差 1.73，对 Godot 的 v3 差 11.48）；面片贴图换成了 ring | 新的：对 Godot 0.23 |
| 3. 同上 | Godot | 新的（每次运行都由 `effect.gd`、`volume.gd` 从包里的数据重建，导入按文件内容更新） | 同左 |

修改后的代码直接用在改动前留下的坏状态上（悬空的预制体和材质、旧命名的气体帧）也能恢复，结果同上（对 Godot 0.23）。v2 对工坊视口差 5 到 12 级，Unity 与 Godot 彼此差 1.2 到 2.0 级：差别在这个设计的空间图层（工坊里的大气粒子、贴地光环），产品导出时会烘焙成序列图，验证脚本没有烘焙，所以引擎里是普通面片；颜色、贴图和气体都是新版本。截图在 `vfx_library/tune/p6/reexp/`，数字在 `vfx-evidence/volume-export/gpu/reexport.json`。

- Godot 没有同类问题：包里的 `Effect.tscn`、`effect.gd`、`volume.gd` 每次运行都从包内数据建材质和三维纹理，没有生成的资源；文件变了 Godot 按内容重新导入（桥接运行时也会先导入）。没有改 Godot 的代码。
- UE：`import_effect.py` 每次导入都建新目录（`<名字>_2`、`_3`…），不会重用旧的材质和纹理，同样的问题不存在，插件没有改。没有运行过 UE。
- 验证工程：`VfxVerify.Capture` 开始时先 `AssetDatabase.Refresh`（自动化的编辑器不会因为获得焦点而导入新文件，用户的编辑器会）；`capture.gd` 跳过不存在的组，不再卡到超时。


### 之前两次没有复现的尝试

用户会导出效果、修改、再导出到同一目录。复现用 `blast`：先把按 90b8a68（烟色改动前）代码生成的 Unity 包放进 `Assets/fx/blast`，移走以前生成的预制体、材质和体积纹理，运行 `VfxVerifyRun.Gamma` 生成一遍；包的标识 `FX_9e0c2529cbe3` 前后相同，变化的只有 `FX_9e0c2529cbe3Volume.cs`、`Volume.shader`、`VolumeMarch.hlsl` 和 `volume.json`。

1. 编辑器开着时把新包原地覆盖进去（`project_git pull`，再 `recompile` 刷新），重新生成并截图：没有品红；`Existing prefab retained`，`Volume.mat` 仍指向同一个着色器 GUID，`blast` 第 30 帧 45° 与全新生成的图逐像素相同（新烟色生效，因为 `volume.json` 是运行时读取的）。
2. 编辑器开着时删掉包里的文件（生成的资源留下），刷新后 Unity 删掉了这些文件的 `.meta`；再把新包放回去，刷新、生成、截图：仍没有品红。`Volume.mat` 的着色器引用仍然有效，Unity 在同一次会话里给放回同一路径的文件沿用了原来的 GUID。

两次都没有复现，按约定停在这里，没有改包里的代码。上文那份坏材质说明原因是着色器 GUID 变了而生成的材质没跟着变；与第 2 次不同的地方在于当时删除和放回之间编辑器重启过（`main` 上启动过一次）。下一次可以试：删除包文件后重启编辑器，再放回。若能复现，修法是让生成步骤每次都校验或重建生成的资源：`BuildVolume` 发现 `Volume.mat` 的着色器不是当前的 `Volume.shader` 就换上；`StudioEffect.Build` 在已有预制体的材质或脚本引用失效时重建，而不是只提示后返回；面片材质写到固定路径而不是 `GenerateUniqueAssetPath`（现在重建会留下 `form0 1.mat` 之类的副本）。另外，原地覆盖时预制体被保留，面片材质里的颜色和贴图不会随新包更新，只有 `motion.json`、`volume.json` 这类运行时读取的数据会更新；体积纹理按文件名重用，气体换了同名数据也不会重新生成。这两点没有在桥接上单独验证。

## 尚未验证及验证方法

| 引擎 | 未验证 | 怎样验证 |
| --- | --- | --- |
| Godot | Mobile 渲染器；Forward+ 已在 GPU 上验证（见上） | 同下文命令加 `--rendering-method mobile`，再用 `compare.py` 对照 |
| Unity | URP（只验证了内置管线）；Play 模式和打包后的播放器 | URP 需另建 URP 工程，导入同样的包并在管线资源里勾选 Depth Texture，再跑 `VfxVerify` |
| UE | 全部：本机没有 UE。插件编译、体积纹理生成（`source2d_tile_size_x/y` 和 `source2d_texture` 的 Python 设置会触发 UE 从切片重建体积）、Custom 节点编译、画面 | 在 Windows 的 UE 5.8 上运行 `python scripts/verify_vfx_unreal.py --engine D:/UE_5.8 --render-dir <新目录>`。脚本用的「橙色火墙」现在带体积图层，会编译两个插件、运行导入、截取原有 4 张图和体积的平视、45°、75° 三张（`volume-eye-f20.png` 等），并检查日志中没有 `M_Volume` 的编译错误 |

### Godot 验证工程 `tools/vfx_verify/godot/`

工程内有地面、方向光、相机（`main.tscn`）和两个导出的效果（`fx/rise`、`fx/blast`，由 `tools/vfx_verify/make_packages.py` 生成并提交）。

```bash
# 可选：先导入资源，capture.gd 就会加载真正的 Effect.tscn；不导入时按包内原始文件搭出同样的节点
godot --headless --path tools/vfx_verify/godot --import
godot --path tools/vfx_verify/godot --script res://capture.gd -- --size=384
# 本机无 GPU 时：
xvfb-run -a godot --path tools/vfx_verify/godot --rendering-method gl_compatibility --rendering-driver opengl3 --script res://capture.gd -- --size=384
```

输出在 `tools/vfx_verify/godot/out/`：`<case>_f<帧>_<eye|high|top>.png`（只画体积；`cases.json` 里带 `cards` 的面片组只画面片，用于对照）、`orbit_<case>/0000.png` 到 `0047.png`（全部图层，仰角 30° 绕一周，同时播放一个周期）、`report.json`（渲染器、显卡、每张耗时）。脚本每一步往工程根目录的 `progress.txt` 追加一行，桥接不返回控制台时可以看出停在哪里。

通过只能运行 GDScript 的桥接（`run_project_script`）时：

- 必须传 `project_subdir: "tools/vfx_verify/godot"`，脚本写子目录内的相对路径 `capture.gd`。不传子目录时，`probe.gd` 失败，`tools/vfx_verify/godot/probe.gd` 报「成功」但脚本没有在这个工程里运行。参数 `user_args: ["--size=384"]`。
- 输出不会作为任务附件返回（`output_paths` 写 `out` 或完整路径都是 0 个附件），用 `project_files` 列出 `tools/vfx_verify/godot/out/` 再逐个下载。`.log` 文件不能读，所以进度文件用 `.txt`。
- 脚本必须用制表符缩进。`capture.gd` 原来用四个空格，桥接上每次都在几秒内以退出码 1 失败，连 `_initialize` 都没进；内容不变只把缩进换成制表符后就跑通了。本机同一个 Godot 4.7.2 接受空格缩进，所以问题出在桥接的运行方式上（很可能是拼接了用制表符缩进的代码），具体原因要看那台机器的日志。
- 先跑 `probe.gd`：它把引擎版本、渲染器、参数写进 `out/probe.json`，并编译 `capture.gd` 和两个效果的脚本、加载着色器，任何一个在对方的 Godot 版本上出错都会写在里面；加 `--render` 会再渲染几帧并存一张 `out/probe.png`，确认能读回画面。

### Unity 验证工程 `tools/vfx_verify/unity/`

只含 `ProjectSettings/ProjectVersion.txt`（6000.3.27f1，其余设置由 Unity 打开时补全）、`Packages/manifest.json`（含桥接用的 `com.unity.pipeline` 和测试框架）、`Assets/fx/<case>`（导出的包）和 `Assets/VfxVerify`（`cases.json`、编辑器脚本、`Flat.shader`、启动用的测试）。换别的 Unity 6 版本打开时改 `ProjectVersion.txt` 即可。

```bash
Unity -batchmode -projectPath tools/vfx_verify/unity -executeMethod VfxVerify.Run -quit -logFile - [-vfxSize 384] [-vfxColorSpace linear|gamma] [-vfxNoOrbit]
```

不要加 `-nographics`。也可以在编辑器中点 **Tools > AssetStudio > Verify volume export**。脚本对每个效果调用 Build with volume，新建场景（地面、方向光、相机、方柱），在编辑模式下通过反射调用组件的 OnEnable、Seek 和 LateUpdate 后用 `Camera.Render()` 截图。输出在 `tools/vfx_verify/unity/VfxVerifyOut/`，文件名与 Godot 相同。Linear 色彩空间的项目与工坊的混合方式相同，Gamma 项目在半透明处更暗（见上文数字）。面片组（`cards`）调用 `Build` 而不是 `Build with volume`，截图时只显示面片。

通过 Unity 桥接时（只能启动测试，不能点菜单）：`unity_start`，等 `unity_editor_state` 为 ready，拉取新提交后调用 `recompile` 让编辑器刷新资源，再 `test.run`（`mode: editor`，`filter: VfxVerifyRun.Linear` 或 `VfxVerifyRun.Gamma`，`filter_type: testName`，`include_explicit: true`），用 `test.status` 等结果、`console.get` 看日志。Linear 输出到 `VfxVerifyOut/`，Gamma 输出到 `VfxVerifyOut/gamma/`。测试会把当前工程切到对应的色彩空间。

### 工坊与对照

```bash
python tools/vfx_verify/make_packages.py                     # 导出变化后重新生成两个工程里的包
xvfb-run -a node tools/vfx_verify/workshop/parity.mjs --size=384   # 工坊截图到 tools/vfx_verify/workshop/out，默认 --mode=linear（工坊视口），canvas 为直接画到 sRGB 画布
python tools/vfx_verify/compare.py --engine tools/vfx_verify/godot/out --out <目录>
```

`parity.mjs` 自动找 `~/.cache/ms-playwright` 里已有的 Chromium，也可用环境变量 `CHROMIUM` 指定。

## 开销

- 每个像素的步数：盒体内最长弦为 √3 个盒长，火焰单盒最多 187 步，烟雾 135 步，多盒 104 步，火圈和火墙 77 步。透射率低于 0.006 即停，实际平均少得多。
- 每步取样：三次噪声，加上火焰两次、烟雾六次气体取样（当前帧和下一帧，烟雾另有两个朝光探针）。空体素在取到气体后即跳过。
- 屏幕覆盖率决定总开销：体积占满 1080p 屏幕时，烟雾约为 2 百万像素 × 一百多步 × 9 次取样。桌面独显可以承受；移动端和低端核显应把 quality 降到 0.5 并控制体积在屏幕上的面积。本机软件渲染每张 384 × 384 截图约 1 到 4 秒（Godot llvmpipe 与 SwiftShader 相近，含等待帧），只能说明两边开销同一量级，不代表 GPU 性能。
- 显存：见上表，每种气体一份，多个实例共用。
- 深度裁切：Godot、Unity、UE 用引擎已有的深度纹理（URP 需开启），几乎没有额外开销；工坊每帧多画一遍不透明物体的深度。

## 已知限制

- 移动端：三维纹理和每像素上百步在移动 GPU 上很重；Godot Mobile 渲染器和 UE 移动端未测。GLES 的最小三维纹理尺寸为 256，本格式最大边 96，满足。
- 半透明混合：工坊视口在线性空间混合，与 Godot Forward+/Mobile、Unity Linear 项目和 UE 相同（Godot Forward+、Unity Linear 实测 1 级左右）。Godot Compatibility 和 Unity Gamma 项目在 sRGB 空间混合，是近似：半透明的火、烟和面片更暗，体积区平均差 4 到 11 级、面片 8 到 18 级，不透明部分不变。选方案对话框、评审接触图、空间效果检查、库图标和空间图层烘焙都已改为同样的线性输出（见「所有特效绘制路径同一种颜色」）。导演台仍是电影感通道（ACES、泛光、暗角，写到画布时没有编码成 sRGB），与引擎不一致，归导演台那边处理。
- 库里的旧内置效果（星环法阵、裂地熔岩等，没有分层设计的条目）在工坊里由 `effects.ts` 的专用着色器画，导出时换成分层设计的面片，引擎里是另一幅画（体积区差 20 到 44 级）。先「转为分层设计」再导出，工坊和引擎看到的才是同一个效果。
- 预烘焙透射率（占阴影的 35%）固定按工坊默认光方向烘焙，换了光方向这一部分不变，与工坊在盒体旋转时的情况相同；其余 65% 来自朝向实际光源的探针。
- UE 的光照强度不影响体积亮度，见「灯光」。
- 摄像机进入盒体内部时盒体正面被剔除，体积不显示，与工坊相同。
- 同一组内多个盒体在工坊中按实例顺序绘制，引擎中各自按距离排序，重叠处先后可能不同。
- UE 旧版 Niagara 路径、GLB 导出仍不含体积。
