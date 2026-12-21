# 图层画法：从工坊到引擎和 GLB

设计图层不再一律是固定朝向的平面。工坊按图层的形状和动作选一种画法（表在
`core_daemon/data/vfx_layer_forms.json`，工坊读 `src/vfxForms.ts`，导出读
`core_daemon/vfx_forms.py`）：

| 画法 | 例子 | 工坊 | Godot / Unity | Unreal（未运行） | GLB |
|---|---|---|---|---|---|
| ground 贴地 | 地面法阵、裂纹 | 按姿态的面片 | 同左 | 同左 | 同左 |
| upright 站立面 | front/orbit 的 ring、halo、coil | 面片 + 沿法线 4 层渐隐壳（2% 尺寸间距）+ 中心朝向镜头的光晕 | 同左 | 同左 | 壳层 + 光晕（三面正交） |
| sprite 贴片 | flare、star、rise 的标记 | 朝向镜头，保留面内角度 | 着色器里朝向镜头 | CPU 每帧朝向玩家摄像机 | 三面正交 |
| particle / straight ribbon 两点带 | advect 粒子、beam、drop | 绕长轴朝向镜头，端视画成圆形光截面 | 同左 | 同左（端视量进 per-instance custom data） | 十字交叉面 |
| bolt / slash / trail 带 | 闪电、斩击、拖尾 | 多点折线，着色器里沿视线垂直方向加宽，逐点宽度 | 同左（Godot ArrayMesh，Unity 网格） | ProceduralMeshComponent，CPU 加宽 | 闪电、斩击：每设计帧一个十字带网格；拖尾：9 个骨骼的蒙皮十字带 |

`face`（front 动作的贴片和带）让整层绕竖轴转向镜头，四端相同。

## 导出数据

`vfx_native.scene()` 每层多出：

- `kind`、`facing`（0 按姿态，1 沿轴，2 贴片）、`face`、`shells`；
- 带层：`path`（bolt/slash/trail）、`strip`（`strip_core|edge|streak`，包里附同名 PNG）；
- 闪电和斩击：`lines`（每点 x、y、z、半宽，设计半径单位）、`runs`（每条折线的点数）、
  `frameRuns`（每帧折线数）。闪电按种子重新生成也可以，但每个引擎都要再写一遍生成器，
  而数据量不大（见下），所以导出折线；
- 拖尾：数量不随时间变化时不导出折线，引擎用 `samples` 里前 24 帧的位置按同一算法重建
  （`vfx_forms.trail`，测试 `test_engine_trails_from_samples` 核对过）。数量有关键帧时导出折线；
- 片层（flow 图集）额外带 `tint`：图集已含颜色、`color` 为白，光晕、带和端视圆截面用 `tint`；
- 顶层：`shellOffsets`、`shellFades`、`shellStep`、`glowScale`、`glowOpacity`、`trailFrames`、`trailGap`。

两份实现钉在一起：`tests/vfx-forms-golden.mjs` 从 TypeScript 写出金标向量
（哈希、形状表全部组合、bolt/slash/trail、带状贴图、四个预设逐帧的折线），
`node tests/vfx-forms-golden.mjs` 检查 TS 仍给出这些数，`tests/backend/test_vfx_forms.py`
检查 Python 给出同样的数（误差 1e-7）。修改任一侧的生成器都要同时改另一侧，再
`node tests/vfx-forms-golden.mjs --write` 重写夹具。

工坊里的拖尾改为取前 24 个整帧（原来是 48 个半帧），和导出的采样一致；带层也乘上了
与面片相同的透明度增益。

## 引擎验证（GPU 机器，RTX 5090 D）

工坊用线性混合（与引擎同一色彩管线）在 SwiftShader 上渲染，Godot 4.7.2 Forward+，
Unity 6000.3.27f1 Linear（D3D11）。机位：eye 6°、high 45°、top 75°（方位 25°），另加
仰角 15° 的六个方位角（0、30……150°）测塌缩比（覆盖像素最少/最多）。
`tools/vfx_verify/make_packages.py --forms` 生成这些案例（包每个几 MB，只推到临时分支跑，
不进主分支）。数字见 `docs/vfx-evidence/layer-forms/parity.json`。

效果像素上的平均差（0–255）和形状重合度：

| 案例 | Godot 三机位 | Godot 六方位 | Unity 三机位 | Unity 六方位 | 塌缩比 工坊 / Godot / Unity |
|---|---|---|---|---|---|
| lightning_arc f12 | 0.7–2.1，重合 0.98–0.99 | 0.8–1.0 | 1.2–2.2 | 1.4–1.6 | 0.760 / 0.754 / 0.750 |
| lightning_arc f17 | 1.8–2.9 | 2.1–2.7 | 4.4–5.7 | 4.5–5.3 | 0.769 / 0.766 / 0.766 |
| cross_x_slash f22 | 0.6–1.0 | 0.6–1.1 | 1.6–2.3 | 2.0–2.3 | 0.936 / 0.933 / 0.935 |
| cross_x_slash f50 | 1.0–6.6（覆盖仅 1.6%） | 2.1–4.2 | 0.5–2.9 | 0.7–1.7 | 0.881 / 0.968 / 0.909 |
| orbital_beam f36 | 1.5–2.1 | 1.6–1.8 | 1.1–2.7 | 2.2–2.3 | 0.958 / 0.958 / 0.958 |
| orbital_beam f65 | 1.9–6.3 | 3.7–3.8 | 0.7–1.9 | 0.7–1.1 | 0.989 / 0.997 / 0.981 |
| chain_barrage f14 | 2.3–3.3 | 2.1–3.5 | 1.7–2.1 | 1.7–2.4 | 0.585 / 0.565 / 0.580 |
| comet_meteor f37（拖尾） | 1.4–2.5 | 2.2–2.7 | 0.7–1.6 | 1.5–2.0 | 0.918 / 0.934 / 0.929 |
| comet_meteor f43 | 2.3–3.8 | 3.7–4.1 | 1.5–3.1 | 3.2–4.0 | 0.951 / 0.936 / 0.937 |

重合度除 cross_x_slash f50 eye（0.80，Godot）、orbital_beam f65 eye（0.84）外都在 0.88–0.99。
较大的几个数的原因：

- cross_x_slash f50：画面里只剩零星的星点贴片（覆盖 1.6%），单个点的亚像素位置就占满差值。
- orbital_beam f65 eye：贴地法阵在 6° 掠射角下，工坊的自定义贴图用各向异性过滤，引擎默认不用。
- lightning_arc f17 Unity：差在贴地裂纹的细线（flow 图集的过滤），闪电本身一致。
- comet_meteor f43：地面 wave 环在 Godot/Unity 里可见、工坊里很淡，以及体积附近的红色光斑；
  都不是本次的画法（贴地层和体积），没有追查。
- 看不出来的差别：带状条的白芯、斩击的边缘、端视圆截面在两个引擎里都与工坊一致。

portal 不在上表：其核心（coil、halo）在工坊里由 vfxArt 画成网格，导出（没有空间序列图时）
仍是面片加壳层，效果差 36–52，是预期的差别，见下面“美术网格”。

塌缩比与工坊差 0.02 以内（cross_x_slash f50 例外，引擎更高）。chain_barrage 的 0.58
是工坊本身的数（正面圆环层的壳层侧看只剩光晕）。

### Godot 和 Unity 的实现要点

- Godot：`effect.gd` 在运行时编出两个 spatial 着色器（面片、带），`skip_vertex_transform`
  下在视图空间里重建四角，与 `src/vfxFlow.ts` 一一对应；MultiMesh 的 `INSTANCE_CUSTOM`
  放壳层透明度和贴片面内角；`face` 需要图层自身的世界矩阵（多实例的 `MODEL_MATRIX` 已含实例），
  由脚本每帧写入。
- Unity：仍是粒子系统，顶点流为 Position、UV、Color（alpha=壳层透明度）、Center、Velocity
  （贴图上方轴 × 高；系统始终暂停，速度不会移动粒子）；宽度轴由摆好的角点反推。
  先用过 Custom Data，但它比 `SetParticles` 晚一次更新，跳帧后的第一张图用的是旧轴（eye
  机位全错、veil 等旧案例也受影响），所以改用粒子自身的字段。光晕是每层一个额外发射器，带是每层
  一个 MeshRenderer。`Build` 照旧原地重建预制体，材质路径固定：`<layer>.mat`、`<layer>_glow.mat`、
  `<layer>_ribbon.mat`。
- 工坊顺带修了一个问题：贴片的面内角用 `atan(-c0.z, c0.x)`，在 SwiftShader 上 `c0.z=+0`
  时返回 π，face 动作的贴片（chain_barrage 的刀阵）上下颠倒。现在直接用实例 X 轴的 cos/sin。

### 重复导出

在 Unity 里按原来的 S2 场景重做：v1 导入后关编辑器，同一标识的 v3 覆盖拷贝，再开编辑器生成。
无洋红，画面随新数据变化（v1→v3 平均差 10–13），与 Godot v3 的整图平均差 0.4–1.3
（`reexport_unity.txt`）。这个测试效果的中心（hit 贴片和 flare 拖尾）在 Unity 和 Godot 之间
看起来不同，没有工坊参照（测试包故意改了颜色和贴图），没有查清。

## GLB

glTF 没有朝向镜头的图元，所以用固定几何近似：贴片三面正交，两点带十字交叉，闪电和斩击每个
设计帧一份十字带网格（步进缩放显示），拖尾为每个实例 9 个骨骼的蒙皮带（每帧沿拖尾等弧长
取 9 点，骨骼缩放=宽度，X/Y/Z 三条带），站立面加壳层和光晕。

用 three.js GLTFLoader（不打光，只有导出的自发光颜色与贴图）在同样的机位渲染，与工坊比：

| 案例 | 塌缩比 改前 → 改后（工坊） | 六方位重合 改前 → 改后 |
|---|---|---|
| lightning_arc f12 | 0.020 → 0.617（0.760） | 0.02–0.77 → 0.75–0.90 |
| lightning_arc f17 | 0.309 → 0.780（0.769） | 0.30–0.74 → 0.83–0.86 |
| cross_x_slash f22 | 0.118 → 0.793（0.936） | 0.15–0.69 → 0.73–0.90 |
| orbital_beam f36 | 0.379 → 0.883（0.958） | 0.36–0.92 → 0.86–0.94 |
| chain_barrage f14 | 0.063 → 0.583（0.585） | 0.08–0.93 → 0.77–0.98 |
| comet_meteor f37 | 0.629 → 0.859（0.918） | — |

形状不再侧看消失，但颜色差仍大（效果差 10–75）：GLB 没有体积（comet_meteor 的火球整个缺失）、
没有闪电白芯和流动图集的明暗、拖尾是三条固定方向的带，侧看成几道亮线而不是渐隐的光带。
GLB 适合在普通播放器里看形状和时序，不是引擎包的替代。

GLB 大小：lightning_arc 625 → 1526 KB，cross_x_slash 511 → 2073 KB，orbital_beam 740 → 1356 KB，
chain_barrage 577 → 3487 KB（逐帧网格时是 34.7 MB，所以拖尾改成蒙皮），comet_meteor 721 → 799 KB，
portal 630 → 685 KB。

## 引擎包大小

Godot / Unity zip：lightning_arc 3791 → 3824 KB，cross_x_slash 1702 → 1756 KB，
chain_barrage 1070 → 1087 KB，orbital_beam 4201 → 4207 KB，comet_meteor 6924 → 6929 KB，
portal 3231 → 3235 KB（Unity 相同量级）。闪电和斩击的折线占大头（effect.gd 里多 100–150 KB
未压缩）；拖尾从采样重建，不增加数据。若逐帧导出 chain_barrage 的 64 条拖尾，effect.gd 会从
0.7 MB 涨到 5.2 MB。

## Unreal（未编译，未运行）

插件 `AssetStudioEffect` 加了同样的数据字段，每次绘制取第一个玩家摄像机（换到演员空间）：
贴片朝向它并保留面内角，两点带绕轴转向它（端视量写进实例 custom data 1，材质里画圆形截面），
face 层绕 Z 转，壳层是额外实例（透明度在 custom data 0），光晕一个 ISM，带层用
ProceduralMeshComponent 在 CPU 上按摄像机加宽（插件依赖 ProceduralMeshComponent）。暂停时
仍每帧跟随摄像机。`import_effect.py` 生成对应材质（Custom 节点处理壳层透明度、端视截面、带的白芯）。
旧版 Niagara 路径只有固定方向的序列图、没有逐粒子数据，要做出“逐点宽度的 Niagara 带渲染器”
需要在编辑器里搭建模块图，无法离线生成和验证；现在只把站立的贴片和带层的卡片设为朝向摄像机
（FacingMode CameraPosition），侧看不再变成一条线。以上都没有在 Unreal 里编译或运行过；
没有编辑器内的摄像机时（非 PIE），这些层按原姿态画。

## 美术网格（vfxArt）

工坊里传送门的 throat（coil front）是自裁剪到开口的凹陷面，正侧面会完全消失。现在它在
vfxArt 里也有 4 层沿开口法线的渐隐副本，并保留设计路径的中心光晕：六方位塌缩比
shadow_vortex 的 coil 层 0.000 → 0.095，portal 的 coil 层 0.000 → 0.190，整体 portal
0.517 → 0.520，shadow_vortex 0.726 → 0.750（`workshop_art_yaws_*.txt`）。gate 环是实心网格，
复制会出重影，没有加。中心光晕让漩涡中心稍亮、细节稍软（`workshop_portal_art.png`）。

### 把美术网格作为真网格导出要做什么（只分析）

现在 `_spatial_sheet`（`vfx_native.py`）把美术层换成一张竖直卡片上的固定机位序列图
（客户端 `bakeSpatial` 烘焙），只能从正面看。真网格需要：

1. 几何：`src/vfxArt/geometry.ts` 的 throat、gate、crystal、shieldPlates、motes 等是程序生成的。
   最省事的是导出时由客户端把每个 pass 的 BufferGeometry（位置、uv、detail 属性）序列化进包，
   和序列图一样由客户端提供；或者移植到 Python 再用金标向量钉住。数量小（throat 约 1.3 万顶点）。
2. 逐帧实例变换：`vfxArt.update` 从设计采样派生（转到 XY、补厚度、ice/cluster/debris 的偏移和翻滚、
   plates 的缩放），要么移植到 Python，要么同样由客户端逐帧导出。
3. 着色器：约 10 个片元程序（throat 的开口投影裁剪、gate 的菲涅尔和反射、ice、plates 的冲击波等），
   都依赖打包的 field 贴图和 phase/pulse/fade/seed 这些随层时钟变化的值。每个都要移植到 Godot 着色语言、
   Unity HLSL、UE 材质 Custom 节点，再用这套 GPU 对照逐 pass 验证。GLB 只能带静态几何和贴图，动画的流动效果会丢。
4. 透明排序：gate、crystal 写深度，与体积和其他半透明层的先后要在每个引擎里重新确认。

工作量估计：几何和变换导出约一天；着色器每个引擎一到两天（含验证）。建议先拿 portal 一族
（throat + gate + aura）在 Godot 里试，序列图保留为后备。

## 尚未验证

- Unreal 插件和两个导入脚本：未编译、未运行。
- GLB 只在 three.js 里渲染过，没有在 Blender 或引擎导入器里看过蒙皮拖尾。
- 重复导出测试效果中心的 Unity / Godot 差别（见上）。
- stream 拖尾撞到场景后：引擎隐藏带、改画爆散面片；工坊现在也隐藏带（vfxContacts），
  但这个场景交互没有在引擎里重新截图核对。

## 设计能力（批次 1 复审后加入）

### 固定色调（`tone: "neutral"`、`tone: "char"`）

`gold`、`neutral`、`char` 三个色调是固定颜色，不随条目颜色变（`vfx_design.tone_color`，工坊
`src/vfxTone.ts`，所以面片、体积的着色和每个引擎都一样）：

- `neutral` (0.52, 0.49, 0.42)：中性灰。烟体积的底色按 46/54 混合冷色底和图层颜色，用它烟是灰的，
  红色的效果不会有红烟；在面片上它是浅灰。
- `char` (0.014, 0.012, 0.011)：近黑的烟灰，比工坊和引擎里任何地面都暗。地面上的焦痕、
  陨石坑底（`mist` 或 `glow` 的 `pulse` 地面层），最黑的烟。

### 冲击环与尘土环（wave 动作）

- `wave` 形状在 `wave` 动作上是一道朴素的冲击环（明亮的前沿，后面柔和地淡下去，没有花纹），从命中
  那一刻向外扩，扩散速度跟随图层的 `speed`（`vfx_motion.move` / `src/vfxMotion.ts` 的 wave 分支：
  进度乘以速度积分时钟与真实时间之比，速度 1 时与以前完全相同）。速度更低、尺寸更小的几层就是
  依次到达的回响。`ring` 形状的图案是符文圈，只用于法阵。
- 设计里有 `billow` 图层时，`mist` 形状在 `wave` 动作上画成贴地滚开的尘土粒子（氛围粒子 dust，
  `vfx_atmosphere.role` / `particleRole`）。以前是 `wave` 形状触发这个替换，冲击环因此在有火球的
  设计里画不出来；现在由图层自己的形状选择。

### 闪电结构（`layer.bolt`）

闪电层可带可选的 `bolt`：`branches`（0–8，分叉数；不填时仍是 2–3 条）、`reach`（0.05–0.9，
分叉长度占主干的比例，实际在 0.75–1.25 倍之间随机；填了以后分叉按长度加折点）、`top`（0–6，
主干从图层四边形顶端再往上延伸的长度，设计半径；底端不动，所以能从画面外劈下来）、`width`
（0.1–2，主干和分叉的宽度系数）。不填 `bolt` 的图层与以前逐点相同。公式在
`src/vfxForms.ts` 的 `bolt()` 与 `core_daemon/vfx_forms.py` 的 `bolt()`，金标向量
（`tests/vfx-forms-golden.mjs`）加了四组带结构的闪电和一个带结构的设计 `bolt_structure`。
闪电以折线导出，引擎不用改。

### 实体（`layer.solid`）

任意图层（下落、水花、拖尾流除外）可带 `solid`：`"rock"` 或 `"blade"`。这个图层的每一片都画成一个
实体网格，代替面片，不管图层的形状是什么：

- `rock`：一次细分的二十面体（80 个面）按哈希半径压扁一点；朝向随走过的位置变（翻滚），所以落地停住的
  石块不再转；大小按面片面积
  （`1.2·√(w·h)`，每片再在 0.75–1.25 和三个轴 0.8–1.2 之间不同），所以拉长的下落面片（hail）
  也给出一块完整的石头。材质：被面片颜色（含色调）照亮的暗色石体、浅的边缘光，裂纹通道
  （`cleavage` 噪声的 g 通道）发光（颜色 · b，偏白的亮色 · b²）。`tone: "neutral"` 是灰石头。
- `blade`：一把剑（剑首、剑柄、护手、菱形截面的剑身），沿面片高度，宽度是面片宽度（护手的宽度），
  朝向和面片相同（剑尖在面片的“上”方）。材质：按颜色着色的金属，环境高光、棱线和彩色边缘。

两者都不透明、写深度，透明度关键帧仍让它们淡出。几何在 `src/vfxArt/geometry.ts`（`rock`、`blade`）
和 `core_daemon/vfx_art.py`（同名，金标向量钉住），实例规则在 `artInstance` / `instance`，材质是
`core_daemon/data/vfx_effect_materials.json` 的 `rock`、`blade`（手写权重，见 `VFX_EFFECT_MATERIAL.md`）。
引擎（Godot、Unity、Unreal）和 GLB 走已有的美术网格路径，不需要新代码。

地面不变形：撞击坑用地面形状做（暗色的 glow 焦痕、发光的 ring 边缘、crack 裂纹）。

### 图层摆放（`layer.place`）

任意图层可带可选的 `place`：`pitch`（-90–90°）、`yaw`（-180–180°）、`roll`（-90–90°）、
`lift`（0–3 设计半径）。这个图层画出的所有东西（面片、光晕、带、美术网格、它带出的氛围粒子、
它的体积盒）一起先按 Ry(yaw)·Rx(pitch)·Rz(roll)（three.js 欧拉顺序 YXZ）绕效果中心转，再抬高
`lift`。整段动画固定不变（没有关键帧）。下落、水花、拖尾流（fall、splash、stream）不能摆放，
它们要碰场景。

- 工坊：`src/vfxDesign.ts` 的 `placeMatrix`；渲染末尾给带 `vfxLayerId` 的每个对象设矩阵。
- 引擎数据：`vfx_native.scene` 给图层、派生图层（`artOf`）和体积各加 `place` =
  [四元数 x, y, z, w（设计坐标）, lift]。Godot：图层节点和体积盒乘上这个变换；Unity：发射器、
  光晕、带的 Transform，美术件和体积盒在 Unity 坐标里换算（设计 +Z 是 Unity -Z，四元数取
  (-x, -y, z, w)）；Unreal：图层组件、美术件和体积盒的相对变换，相机换算到图层空间再算朝向。
- GLB：每个摆放的图层一个 `<id>_place` 节点。
- 设计检查（`vfx_raster.review`）仍按未摆放的位置判断出框。

### GPU 验证（预设批次 1、2 的新能力，2026-12-16）

Godot 4.7.2 Forward+（4× MSAA）和 Unity 6000.3 Linear 对工坊线性视口，七个整套效果各三个时刻，九个机位
（eye、high、top 加仰角 15° 的六个方位）。这七个覆盖每个新能力：图层摆放（shadow_vortex）、岩块
（comet_meteor、explosion）、刀剑（chain_barrage）、闪电结构（lightning_arc）、中性灰和焦黑色调
（comet_meteor、explosion、fissure_magma）、朴素冲击环与速度（shockwave 同一时刻三道环，explosion）、
氛围粒子从上方的透视缩短和色调（explosion f13 的闪光）。数字在 `docs/vfx-evidence/preset-batches/`
（`godot.json`、`unity.json`，修复前的两次在 `*_before_*.json`），对照图在
`/home/workspace/as-env/vfx_flat/gpu_round5/`。效果像素平均差（0–255）、形状重合度、塌缩比：

| case | engine | MAD six yaws | MAD eye/high/top | overlap (views) | collapse workshop / engine |
|---|---|---|---|---|---|
| lightning_arc_f8 | godot | 3.29–5.68 | 3.3–4.72 | 0.851–0.852 | 0.804 / 0.77 |
| lightning_arc_f8 | unity | 8.9–11.69 | 5.86–9.8 | 0.646–0.846 | 0.804 / 0.652 |
| lightning_arc_f11 | godot | 0.64–0.77 | 0.53–0.78 | 0.988–0.99 | 0.962 / 0.965 |
| lightning_arc_f11 | unity | 1.66–1.9 | 1.2–1.84 | 0.976–0.989 | 0.962 / 0.962 |
| lightning_arc_f22 | godot | 1.92–2.13 | 1.19–2.87 | 0.974–0.994 | 0.958 / 0.959 |
| lightning_arc_f22 | unity | 4.34–5.0 | 3.58–4.44 | 0.957–0.992 | 0.958 / 0.946 |
| comet_meteor_f24 | godot | 1.75–2.29 | 1.94–2.78 | 0.993–0.994 | 0.917 / 0.918 |
| comet_meteor_f24 | unity | 4.29–4.56 | 3.28–4.77 | 0.969–0.978 | 0.917 / 0.906 |
| comet_meteor_f44 | godot | 3.4–3.67 | 3.6–4.75 | 0.992–0.994 | 0.906 / 0.907 |
| comet_meteor_f44 | unity | 2.41–2.66 | 2.51–3.53 | 0.994–0.998 | 0.906 / 0.906 |
| comet_meteor_f80 | godot | 1.1–1.37 | 1.09–1.51 | 0.992–0.994 | 0.895 / 0.895 |
| comet_meteor_f80 | unity | 1.67–1.89 | 1.37–2.75 | 0.992–0.994 | 0.895 / 0.897 |
| fissure_magma_f22 | godot | 2.12–2.45 | 1.18–2.94 | 0.991–0.996 | 0.905 / 0.903 |
| fissure_magma_f22 | unity | 3.9–4.27 | 2.6–5.09 | 0.973–0.996 | 0.905 / 0.91 |
| fissure_magma_f42 | godot | 1.32–1.49 | 1.09–1.47 | 0.993–0.996 | 0.933 / 0.932 |
| fissure_magma_f42 | unity | 3.42–3.96 | 2.88–3.79 | 0.984–0.994 | 0.933 / 0.932 |
| fissure_magma_f84 | godot | 0.73–0.89 | 0.49–0.99 | 0.989–0.996 | 0.902 / 0.901 |
| fissure_magma_f84 | unity | 2.18–2.65 | 1.82–2.31 | 0.988–0.995 | 0.902 / 0.901 |
| shadow_vortex_f0 | godot | 1.51–2.17 | 1.7–2.68 | 0.985–0.995 | 0.675 / 0.674 |
| shadow_vortex_f0 | unity | 0.84–1.06 | 0.87–1.3 | 0.984–0.995 | 0.675 / 0.675 |
| shadow_vortex_f50 | godot | 1.63–2.43 | 1.43–2.89 | 0.988–0.995 | 0.6 / 0.599 |
| shadow_vortex_f50 | unity | 0.88–1.14 | 0.75–1.35 | 0.987–0.996 | 0.6 / 0.597 |
| shadow_vortex_f100 | godot | 1.78–2.36 | 1.49–2.73 | 0.987–0.996 | 0.648 / 0.646 |
| shadow_vortex_f100 | unity | 0.99–1.09 | 0.78–1.2 | 0.987–0.996 | 0.648 / 0.645 |
| chain_barrage_f0 | godot | 2.13–2.22 | 1.23–3.37 | 0.984–0.995 | 0.962 / 0.962 |
| chain_barrage_f0 | unity | 3.64–3.98 | 2.16–6.11 | 0.961–0.989 | 0.962 / 0.963 |
| chain_barrage_f60 | godot | 2.78–2.92 | 1.85–3.76 | 0.983–0.994 | 0.975 / 0.976 |
| chain_barrage_f60 | unity | 4.48–4.79 | 2.71–6.61 | 0.961–0.986 | 0.975 / 0.963 |
| chain_barrage_f120 | godot | 2.74–2.96 | 1.92–3.93 | 0.982–0.993 | 0.978 / 0.978 |
| chain_barrage_f120 | unity | 4.36–5.07 | 2.89–6.81 | 0.957–0.983 | 0.978 / 0.964 |
| explosion_f13 | godot | 1.96–2.1 | 1.86–2.34 | 0.992–0.994 | 0.992 / 0.991 |
| explosion_f13 | unity | 2.12–2.32 | 1.98–2.41 | 0.99–0.993 | 0.992 / 0.987 |
| explosion_f30 | godot | 1.02–1.14 | 0.88–1.27 | 0.996–0.998 | 0.961 / 0.961 |
| explosion_f30 | unity | 1.72–1.88 | 1.3–2.29 | 0.992–0.998 | 0.961 / 0.958 |
| explosion_f100 | godot | 0.22–0.34 | 0.23–0.33 | 0.993–0.995 | 0.934 / 0.935 |
| explosion_f100 | unity | 0.28–0.41 | 0.24–0.3 | 0.994–0.998 | 0.934 / 0.932 |
| shockwave_f6 | godot | 0.36–0.51 | 0.42–0.53 | 0.99–0.993 | 0.99 / 0.99 |
| shockwave_f6 | unity | 1.64–1.94 | 1.39–1.46 | 0.983–0.991 | 0.99 / 0.98 |
| shockwave_f16 | godot | 0.84–0.9 | 0.62–1.29 | 0.991–0.998 | 0.993 / 0.994 |
| shockwave_f16 | unity | 1.9–2.02 | 1.4–3.23 | 0.986–0.998 | 0.993 / 0.99 |
| shockwave_f32 | godot | 0.63–0.68 | 0.52–0.84 | 0.995–0.998 | 0.996 / 0.996 |
| shockwave_f32 | unity | 1.49–1.6 | 1.11–2.44 | 0.991–0.997 | 0.996 / 0.993 |

这一轮修掉的两处（各有测试）：

- advect 图层的美术网格在导出里没有按粒子的行进方位转（工坊在美术规则之前先绕世界 Y 转这个方位），
  chain_barrage 的剑在 Godot 里指错方向，平均差 8–25；修后 1.2–3.9（`vfx_art.instance` 的 `direction`）。
  同一处还有体积类动作（eruption、burn 等）的扇形朝向（每个实例一个，`vfx_flow.orientations`）：非朝镜头的
  图层也要跟着转，朝镜头的贴片不转（`vfx_art.direction_of`）。
- Unity 按默认导入带 mipmap 采样飘带图，几个像素宽的飘带取到模糊的层级，画得更宽更暗：闪电先导
  （30% 不透明度）14–16；去掉 mipmap 后 9–12。

剩下没解释完的：lightning_arc f8 在 Unity 里仍是 9–12（Godot 3–6），差的像素都在一像素宽、30% 不透明
的先导和分叉线上，Unity 画出的像素更多、更暗，像是亚像素线条的光栅化/抗锯齿差异，没有找到数据或公式上
的原因。Unity 整体比 Godot 高 1–2（与批次 1 相同）。引擎侧公式移植的数字检查（`golden.gd`、
`VfxVerifyRun.Golden`、`tools/vfx_verify/golden.py`）在这七个包上通过：最大差 4.2e-7（容差 2e-4）。
Unreal 没有验证（插件没有编译）。

