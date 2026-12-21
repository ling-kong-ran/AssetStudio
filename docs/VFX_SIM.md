# GPU 气体解算（WebGPU）

把火和烟的解算从离线 NumPy 搬到用户的显卡上：`src/vfxSim/` 是一套跑在 WebGPU 计算着色器上的三维气体解算器，带燃烧、浮力、冷却、涡度增强、扰动和湍流；每一帧的三维场（烟尘密度、温度、燃料、火焰、速度）可以原样读回，作为体积序列的主输出；同一份数据还能在 GPU 上烘焙成 [可重新打光的序列图](VFX_LIT_FLIPBOOK.md)（版本 1，与 `core_daemon/vfx_flipbook.py` 对同一体积的烘焙结果最多差 1 级）。

核心不依赖 three.js，也不依赖 React。每个内核是一个独立的 `.wgsl` 文件，只有一个入口、只用普通计算着色器功能、绑定号固定，便于后续机械地移植到 Godot RenderingDevice（Vulkan GLSL / SPIR-V）。

| 位置 | 内容 |
| --- | --- |
| `src/vfxSim/kernels/*.wgsl` | 21 个计算内核；`common.wgsl` 是公共部分（uniform 布局、采样、噪声、源形状、压力模板），编译时拼在每个内核前面 |
| `src/vfxSim/presets.json` | 七个参数预设，唯一的数据文件 |
| `src/vfxSim/params.ts` | 预设类型、网格尺寸、uniform 打包 |
| `src/vfxSim/gpu.ts` | 设备检查、内核编译（绑定布局从 `.wgsl` 里解析）、读回 |
| `src/vfxSim/solver.ts` | `GasSolver`：场、子步、压力求解、场导出 |
| `src/vfxSim/bake.ts` | `FlipbookBaker`：GPU 上的透射率和视线积分 |
| `src/vfxSim/pack.ts` | CPU 上的打包：发光比例、运动矢量下一帧核对、空纹素填充、图集和 json（移植自 `vfx_flipbook.pack`） |
| `src/vfxSim/shade.ts` | 参考着色器 `shade()` 的 TypeScript 移植，和看图用的 6 帧条 |
| `src/vfxSim/png.ts` | RGBA8 PNG 编码（画布编码会预乘 alpha，丢掉不透明度为 0 处的填充值） |
| `src/vfxSim/run.ts` | `runPreset`：解算、烘焙、导出、计时的完整流程 |
| `tools/vfx_sim/` | 无界面测试页 `index.html` + `main.ts`，命令行 `run.mjs` |
| `tests/vfx-sim.mjs` | 稳定性测试和 GPU/NumPy 烘焙对比 |
| `tests/vfx_sim_compare.py` | NumPy 一侧的对比脚本 |

## 模型

网格单位是「格」，y 向上。标量（烟尘、温度、燃料、火焰）在格心；速度用交错网格（MAC）：纹素 (i, j, k) 的 x 分量是面 (i+½, j, k) 上的速度，y、z 同理，单位为格/秒。预设里的长度、速度、加速度都是世界单位（米、米/秒），按格宽 `dx` 换算，所以同一个预设在 32 格和 192 格下形状一致，只是细节多少不同。

`size` 是最长轴的格数，其余轴按比例取整到 8 的倍数（让多重网格前三层正好对半）。

每个子步依次做（都是逐格的计算着色器）：

1. **源和燃烧（react）**。源形状为球或水平圆盘，边缘最多两格软边，边缘半径被动画噪声扰动（`edgeNoise`、`noiseScale`）。粗网格上源的半径至少取两格、圆盘厚度至少取两格，否则小源在 32 格时只碰得到一两个格心，几乎注入不了东西（smoke_column 在 32 格时源温度只到设定值的 4 成，烟升到一半就散了）；128 格以上这条通常不起作用。源开着时（`start` ≤ t < `end`，`end` < 0 表示一直开）：燃料 = max(燃料, 覆盖度 × `fuel` × 脉动)，温度同理取 max，烟尘按 `soot` 每秒累加。脉动为 `1 − pulse·(0.5+0.5·sin(2π·pulseRate·t))`。
   燃烧：温度高于 `ignition` 时，燃料按 `1 − exp(−rate·dt)` 的比例烧掉（无条件稳定）；烧掉的量转成热量（`heat`）和烟尘（`soot`），火焰场取 max(上一步火焰 − dt/`flameLife`, min(1, `flameGain` × 燃烧速率))。燃烧速率 × `expansion` 写进目标散度，加上源开着时的 `source.expansion`，让火球膨胀、烟团鼓出来。
   冷却 `exp(−cooling·dt)`，烟尘耗散 `exp(−sootDissipation·dt)`，燃料耗散 `exp(−fuelDissipation·dt)`；温度和烟尘分别截断在 `maxTemperature`、`maxSoot`。
2. **涡度（curl）**：格心速度（两侧面的平均）的中心差分旋度和它的模长。
3. **格心外力（cellforce）**：
   - 浮力：`buoyancy × 温度 − sootWeight × 烟尘`，竖直向上（尘土用正的 `sootWeight` 下沉）。
   - 涡度增强：`ε·(N × ω)`，`N` 为 |ω| 梯度的单位向量，`ε = vorticity × (1 + flameVorticity × min(火焰, 1))`，火焰里更强。
   - 扰动（Houdini 的 disturbance）：世界空间里边长 `disturbanceBlock` 的方块，每块每 1/30 秒换一个随机加速度，幅度 `disturbance`。
   - 湍流：三维值噪声势函数的旋度（curl noise），尺度 `turbulenceScale`，随时间以 `turbulenceSpeed` 向上漂移，幅度 `turbulence`。
   - 扰动和湍流乘遮罩 `clamp(max(温度, 烟尘) / maskReference, 0, 1)`，只作用在有烟有热的地方。
4. **施力（apply）**：相邻两格外力的平均作用到面上；`u = wind + (u − wind)·exp(−drag·dt)`（向风速松弛，兼作空气阻力）；源内把速度按 `velocityBlend × 覆盖度` 混向源速度（`velocity` 加上径向速度 `radial`；圆盘源的径向在水平面内）；最后把每个分量限制在 `cfl / dt` 以内。
5. **散度（divergence）**：面速度的散度减去目标散度。
6. **压力**：多重网格 V 循环（默认 2 次）或 Jacobi 迭代，见下文。
7. **投影（project）**：面速度减去压力梯度。
8. **位移累计（accum）**：投影后的格心速度 × dt 累加到本帧位移里，供运动矢量用（每帧第一个子步清零）。
9. **标量平流**：MacCormack。`advect_back` 沿中点法回溯得到半拉格朗日结果，`advect_fwd` 把它正向带回来估计误差，`maccormack` 做修正并截断到回溯点周围 8 个格的最小、最大值之间（不会产生新的极值），再截掉负值。
10. **速度自平流（advect_vel）**：每个面分量单独用中点法半拉格朗日回溯。

**边界**：x、z 两侧和顶部是开放边界：标量在界外为 0（流出即消失，流入为干净空气），压力在界外为 0；速度在界外取最近的面（零梯度）。地面是固体：地面下的面速度固定为 0，压力在地面处取镜像（无穿透）。

**没有做的**：没有障碍物/碰撞体，没有温度扩散和粘性项，没有自适应网格或稀疏块，没有 Houdini 的 shredding、剪切（sharpen）等其它形状算子，没有粒子源（源只有球和圆盘两种解析形状），燃料不单独做密度/速度源纹理。

## 稳定性

- **按 CFL 分子步**。每帧开始时读回上一帧的最大速度分量（`peak` 内核，原子 max），子步数 = ceil(估计速度 × 帧时长 / `cfl`)，夹在 1 到 `maxSubsteps` 之间。估计速度取「上一帧最大速度」和「源开着时的源速度」两者较大值的 1.25 倍，再加上外力在一帧内最多能加的速度。默认 `cfl` = 1.5 格/子步，`maxSubsteps` = 12。
- **速度限幅**。`apply` 把每个面速度限制在 `cfl / dt`，所以无论估计准不准，任何东西一个子步都走不出 1.5 格。原型（Taichi 版）在 128 格时不稳定，可能的原因之一是它把子步时长下限定在帧时长的 1/8，速度大了就违反 CFL（没有在原型上单独验证）；这里改为子步上限加速度限幅。
- **全部隐式或指数形式的源项**：燃烧、冷却、耗散、阻力都用 `exp(−k·dt)`，任意 dt 下都不会越界或变号。
- **带截断的 MacCormack**：修正后的值夹在半拉格朗日采样点的邻域范围内，并截负。
- **NaN 检测**：`peak` 内核把 NaN 和无穷大当成最大值报给主机，读回后立刻报错停止，不会默默产出坏数据。WebGPU 校验错误也会让运行失败。
- **多重网格的边界一致性**：粗网格上开放边界的虚拟格取 `−(h−1)/(h+1)` 倍的本格值（h 是该层一格包含的细格数），使每一层的「压力为零」都落在细网格外一格处。不做这一步时，V 循环在 3 次以后反而发散（实测残差 0.0018 → 0.0049）；做了以后每次 V 循环残差约降为 1/4.5，与 CPU 双精度参考实现逐值相差 3e-7 以内。

## 压力求解

右端 `b = 散度 − 目标散度`，解 `laplacian(p) = b`，再 `u −= grad p`（dt 已吸收进 p）。

- 默认 `vcycles` = 2：每个 V 循环在每层前、后各做 `smooth` = 2 次加权 Jacobi（权重 6/7），一直粗化到最短边不大于 4 格，最粗层做 `coarseSweeps` = 16 次。限制算子为 2×2×2 块残差之和 × 0.5（即 4 × 平均），延拓为格心三线性插值。
- `vcycles` = 0 时退回普通 Jacobi，迭代 `jacobi` 次（权重 1）。
- 压力场跨子步保留，作为下一次求解的初值。
- 实测（explosion_small，32 格，第 9 帧最后一个子步投影后的 |散度 − 目标| 平均值，单位 1/秒）：Jacobi 40 次 0.0266，V 循环 2 次 0.00048，V 循环 3 次 0.00019，Jacobi 200 次 0.00078。两个 V 循环的计算量约等于 15 次细网格 Jacobi。

## 内核清单（执行顺序）

所有内核：`@group(0) @binding(0)` 是 uniform `Params`（见下节）；其余绑定从 1 开始，顺序与表中一致；三维内核工作组 4×4×4，二维内核 8×8×1；按「线程总数 / 工作组尺寸」向上取整分派，内核内部自己判断越界。读取一律用 `textureLoad`（对应 GLSL 的 `texelFetch` 或 SPIR-V 的 `OpImageFetch`），不用采样器，所以不需要可过滤的浮点纹理；写入用只写存储纹理。

存储格式只用 `r32float`、`rgba16float`、`rgba32float`，它们都是 Vulkan 的存储图像格式（`R32_SFLOAT`、`R16G16B16A16_SFLOAT`、`R32G32B32A32_SFLOAT`）。

| 场 | 格式 | 内容 |
| --- | --- | --- |
| `scal`（两份，乒乓） | rgba32float | 烟尘、温度、燃料、火焰 |
| `vel`（两份） | rgba32float | 面速度 x、y、z（格/秒），w 不用 |
| `disp`（两份） | rgba32float | 本帧位移 x、y、z（格），w 不用 |
| `p`（两份）、`grow`、`div` | r32float | 压力、目标散度、右端项 |
| `curl`、`force` | rgba32float | 旋度和 |旋度|、格心加速度；平流时复用为 MacCormack 的两个临时场 `tmp0`、`tmp1` |
| `snap` | rgba32float | 帧开始时的 `scal` 拷贝（烘焙用） |
| 多重网格第 k 层 | r32float | `p`（两份）和 `b`，尺寸逐层 ceil(n/2) |
| `bakeVol`、`bakeMixed` | rgba32float | 烘焙输入：烟尘、发光热量、位移 x、位移 y |
| `transA`、`transB` | rgba32float | 六个方向的光透射率 |
| `early`（循环重叠帧数份） | rgba16float | 循环接缝用的早期烘焙输入 |
| `viewA`、`viewB`、`viewM` | rgba32float（二维） | 每帧视线积分结果 |
| 导出 | rgba32float | 降采样后的标量和速度 |

| 内核 | 绑定 1… | 作用 |
| --- | --- | --- |
| `react` | scal → **scal'**, **grow** | 源、燃烧、冷却、耗散 |
| `curl` | vel → **curl** | 旋度 |
| `cellforce` | scal', curl → **force** | 浮力、涡度增强、扰动、湍流 |
| `apply` | vel, force → **vel'** | 施力、风和阻力、源速度、限幅 |
| `divergence` | vel', grow → **div** | 右端项 |
| `jacobi` | p, b → **p'** | 一次加权 Jacobi（任意一层） |
| `restrict` | p, b（细）→ **b**, **p = 0**（粗） | 残差限制，粗层初值清零；按粗层尺寸分派 |
| `prolong` | p（细）, p（粗）→ **p'**（细） | 加上粗层修正；按细层尺寸分派 |
| `project` | vel', p → **vel''** | 减压力梯度 |
| `accum` | vel'', disp → **disp'** | 位移累计 |
| `advect_back` | vel'', scal' → **tmp0** | 半拉格朗日 |
| `advect_fwd` | vel'', tmp0 → **tmp1** | 反向估计误差 |
| `maccormack` | vel'', scal', tmp0, tmp1 → **scal''** | 修正并截断 |
| `advect_vel` | vel'' → **vel'''** | 速度自平流 |
| `peak` | vel, 存储缓冲（4 个 u32）| 最大速度分量的位模式，原子 max |
| `export` | scal, vel → **标量**, **速度**（降采样网格） | 场导出 |
| `compose` | snap, disp → **bakeVol** | 烘焙输入，开放边界附近淡出 |
| `loopstore` | bakeVol → **early[i]**（rgba16float） | 保存循环开头的帧 |
| `loopmix` | bakeVol, early[i] → **bakeMixed** | 接缝混合 |
| `transmit` | bakeVol → **transA**, **transB** | 六向透射率 |
| `view` | bakeVol, transA, transB → **viewA**, **viewB**, **viewM**（二维） | 视线积分，按 (nx·scale, ny·scale) 分派 |

### 每个子步的分派序列

主机先写 uniform（`clock` = (t, dt, 本帧第一个子步为 1, seed)），然后在一个计算通道里依次分派，「交换」指交换这一对乒乓纹理的角色（下文始终用 [0] 表示当前值）：

```
react(scal[0] → scal[1], grow);            交换 scal
curl(vel[0] → curl)
cellforce(scal[0], curl → force)
apply(vel[0], force → vel[1]);             交换 vel
divergence(vel[0], grow → div)
压力：重复 vcycles 次 cycle(0)；vcycles = 0 时改为 jacobi 次 jacobi(p[0], div → p[1]) 并交换 p
project(vel[0], p[0] → vel[1]);            交换 vel
accum(vel[0], disp[0] → disp[1]);          交换 disp
advect_back(vel[0], scal[0] → tmp0)        （tmp0 = curl 纹理）
advect_fwd(vel[0], tmp0 → tmp1)            （tmp1 = force 纹理）
maccormack(vel[0], scal[0], tmp0, tmp1 → scal[1]);  交换 scal
advect_vel(vel[0] → vel[1]);               交换 vel
本帧最后一个子步之后：清零 peak 缓冲，peak(vel[0])，拷贝到可映射缓冲读回
```

`cycle(k)`（第 0 层的 p、b 就是 `p`、`div`）：

```
若 k 是最粗层：coarseSweeps 次 { jacobi(p_k[0], b_k → p_k[1]); 交换 p_k }；返回
smooth 次 { jacobi(p_k[0], b_k → p_k[1]); 交换 p_k }
restrict(p_k[0], b_k → b_{k+1}, p_{k+1}[0])
cycle(k + 1)
prolong(p_k[0], p_{k+1}[0] → p_k[1]); 交换 p_k
smooth 次 { jacobi(p_k[0], b_k → p_k[1]); 交换 p_k }
```

子步时长 `dt = 帧时长 / 子步数`；子步之间 t 累加 dt，每帧结束时 t 重设为 `(帧号 + 1) / fps`（避免累积误差）。

### 每帧的流程

```
（先空跑 round(warmup × fps) 帧：循环预设用来进入稳定状态，单次预设为 1 帧，让第 0 帧已经有内容）
对每个记录帧 r = 0 … frames + overlap − 1：
  如需导出场：export(scal[0], vel[0]) 并读回           —— 帧开始时的状态
  拷贝 scal[0] → snap
  推进一帧（上面的子步）
  compose(snap, disp[0] → bakeVol)
  r < overlap：loopstore(bakeVol → early[r])，此帧暂不烘焙
  r ≥ frames：i = r − frames，w = smoothstep(0, overlap, i)，loopmix → 作为第 i 帧烘焙
  其余：作为第 r 帧烘焙
  烘焙 = transmit + view，读回 viewA/B/M
```

非循环预设 overlap = 0。重叠帧数取 min(`overlap`, frames/2)。

### Uniform 布局（std140，17 个 vec4，272 字节）

全部是 `vec4<f32>`，没有 vec3 后接标量的情况，std140 与 WGSL 的布局完全一致。字段与 `presets.json` 的对应关系见 `src/vfxSim/params.ts` 的 `packParams`：

| # | 字段 | x | y | z | w |
| --- | --- | --- | --- | --- | --- |
| 0 | grid | nx | ny | nz | dx（世界单位/格） |
| 1 | clock | 时间 t（秒） | 子步 dt | 本帧第一个子步 = 1 | seed |
| 2 | srcPos | source.centre x | y | z | source.radius |
| 3 | srcShape | 形状（0 球，1 圆盘） | halfHeight | edgeNoise | noiseScale |
| 4 | srcAmount | fuel | temperature | soot（每秒） | velocityBlend |
| 5 | srcVel | velocity x | y | z | radial |
| 6 | srcTime | start | end | pulse | pulseRate |
| 7 | burn | ignition | rate | heat | soot |
| 8 | burn2 | expansion | flameGain | flameLife | fuelDissipation |
| 9 | air | buoyancy | sootWeight | cooling | sootDissipation |
| 10 | wind | wind x | y | z | drag |
| 11 | swirl | vorticity | flameVorticity | disturbance | disturbanceBlock |
| 12 | turb | turbulence | turbulenceScale | turbulenceSpeed | maskReference |
| 13 | limits | cfl | maxTemperature | maxSoot | 0 |
| 14 | bake | 36/64（每格消光） | 0.5（lift） | 超采样倍数 scale | edgeFade（格） |
| 15 | glow | glowFlame | glowTemperature | 循环混合权重 w | 导出降采样倍数 |
| 16 | push | source.expansion | Jacobi 权重（vcycles > 0 时 6/7，否则 1） | 0 | 0 |

烘焙和导出也用同一块 uniform：烘焙前把 `bake.z`、`glow.z` 写好，导出前写 `glow.w`。

## 预设

`src/vfxSim/presets.json`，七个预设都是解算参数，不是产品里的特效预设。长度为米、时间为秒。

| 参数 | campfire | torch | explosion_small | explosion_large | smoke_puff | smoke_column | dust_burst |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `domain` | 2.4, 3, 2.4 | 0.6, 1.2, 0.6 | 4, 4, 4 | 15, 11.25, 15 | 2.5, 2.5, 2.5 | 3, 4.5, 3 | 5, 2.5, 5 |
| `fps` | 30 | 30 | 16 | 11 | 16 | 30 | 16 |
| `frames` | 64 | 64 | 32 | 32 | 32 | 64 | 32 |
| `loop` | true | true | false | false | false | true | false |
| `warmup` | 2.5 | 1.5 | 0.07 | 0.1 | 0.07 | 5 | 0.07 |
| `overlap` | 8 | 8 | 0 | 0 | 0 | 8 | 0 |
| `seed` | 11 | 23 | 5 | 41 | 53 | 67 | 79 |
| `source.shape` | disc | disc | sphere | sphere | sphere | disc | disc |
| `source.centre` | 1.2, 0.16, 1.2 | 0.3, 0.08, 0.3 | 2, 0.4, 2 | 7.5, 1.2, 7.5 | 1.25, 0.55, 1.25 | 1.5, 0.12, 1.5 | 2.5, 0.06, 2.5 |
| `source.radius` | 0.36 | 0.06 | 0.3 | 1.2 | 0.35 | 0.2 | 0.7 |
| `source.halfHeight` | 0.04 | 0.03 | 0 | 0 | 0 | 0.06 | 0.2 |
| `source.edgeNoise` | 1 | 0.25 | 1.3 | 1.5 | 0.4 | 0.3 | 0.4 |
| `source.noiseScale` | 0.06 | 0.04 | 0.15 | 0.35 | 0.12 | 0.08 | 0.1 |
| `source.fuel` | 1.5 | 1.2 | 2 | 2.5 | 0 | 0 | 0 |
| `source.temperature` | 0.3 | 1 | 0.5 | 0.5 | 0.3 | 0.8 | 0.3 |
| `source.soot` | 0 | 0 | 40 | 40 | 40 | 4 | 120 |
| `source.velocity` | 0, 0.8, 0 | 0, 1, 0 | 0, 1, 0 | 0, 1, 0 | 0, 0.4, 0 | 0, 0.8, 0 | 0, 5.5, 0 |
| `source.radial` | 0 | 0 | 8 | 5 | 1.5 | 0 | 3.5 |
| `source.velocityBlend` | 0.5 | 0.6 | 1 | 1 | 1 | 0.6 | 1 |
| `source.start` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `source.end` | -1 | -1 | 0.06 | 0.3 | 0.15 | -1 | 0.2 |
| `source.pulse` | 0.35 | 0.2 | 0 | 0 | 0 | 0.2 | 0 |
| `source.pulseRate` | 2 | 5 | 0 | 0 | 0 | 1 | 0 |
| `source.expansion` | 0 | 0 | 40 | 25 | 14 | 0 | 20 |
| `burn.ignition` | 0.2 | 0.2 | 0.3 | 0.3 | 0.2 | 0.2 | 0.2 |
| `burn.rate` | 2.5 | 10 | 8 | 3 | 0 | 0 | 0 |
| `burn.heat` | 0.8 | 0.8 | 1 | 1 | 0 | 0 | 0 |
| `burn.soot` | 0.2 | 0.05 | 2 | 1.5 | 0 | 0 | 0 |
| `burn.expansion` | 0.25 | 0.15 | 0.8 | 0.8 | 0 | 0 | 0 |
| `burn.flameGain` | 0.2 | 0.15 | 0.04 | 0.04 | 0 | 0 | 0 |
| `burn.flameLife` | 0.25 | 0.12 | 0.3 | 0.4 | 0.1 | 0.1 | 0.1 |
| `burn.fuelDissipation` | 1 | 2 | 0.5 | 0.3 | 0 | 0 | 0 |
| `air.buoyancy` | 5 | 6 | 2 | 5 | 0.3 | 3 | 0.2 |
| `air.sootWeight` | 0.2 | 0 | 0.05 | 0.1 | 0 | 0 | 0.5 |
| `air.cooling` | 1.6 | 3 | 1 | 1.2 | 1 | 0.35 | 1 |
| `air.sootDissipation` | 1 | 1.5 | 0.1 | 0.03 | 0.05 | 0.1 | 0.05 |
| `air.wind` | 0.15, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0.1, 0, 0 | 0, 0, 0 |
| `air.drag` | 0.15 | 0.2 | 2 | 0.4 | 2 | 0.1 | 1.5 |
| `shape.vorticity` | 0.12 | 0.2 | 0.8 | 0.8 | 0.8 | 0.25 | 1.5 |
| `shape.flameVorticity` | 1 | 1 | 2 | 2 | 0 | 0 | 0 |
| `shape.disturbance` | 1.5 | 2 | 2 | 10 | 0.5 | 0.6 | 3 |
| `shape.disturbanceBlock` | 0.1 | 0.03 | 0.05 | 0.3 | 0.08 | 0.12 | 0.2 |
| `shape.turbulence` | 2.5 | 3 | 4 | 6 | 0.8 | 1 | 3 |
| `shape.turbulenceScale` | 0.35 | 0.08 | 0.3 | 0.8 | 0.25 | 0.4 | 0.4 |
| `shape.turbulenceSpeed` | 0.6 | 0.5 | 0.3 | 0.5 | 0.2 | 0.8 | 0.1 |
| `shape.maskReference` | 1 | 0.3 | 1 | 1 | 0.3 | 0.3 | 0.3 |
| `solver.cfl` | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 |
| `solver.maxSubsteps` | 24 | 12 | 24 | 24 | 24 | 12 | 24 |
| `solver.vcycles` | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| `solver.smooth` | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| `solver.coarseSweeps` | 16 | 16 | 16 | 16 | 16 | 16 | 16 |
| `solver.jacobi` | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `solver.maxTemperature` | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| `solver.maxSoot` | 8 | 8 | 8 | 16 | 8 | 8 | 16 |
| `bake.glowFlame` | 1 | 1 | 1 | 1 | 0 | 0 | 0 |
| `bake.glowTemperature` | 0.25 | 0.3 | 0.3 | 0.3 | 0 | 0 | 0 |
| `bake.edgeFade` | 3 | 3 | 3 | 3 | 3 | 3 | 3 |

### 预设是怎么调的（2026-12）

在显卡机器上用 Blender 宿主跑 128 格，定稿跑 192 格，输出宽 64 格；本机烘焙成产品体积，用工坊的步进着色器渲染平视、45°、俯视三个机位的样张（`tools/vfx_verify/workshop/library.mjs`），和 `rise.png`、`blast.png` 的样张并排看，一次只改一两个参数。总共约 60 次解算。这些样张是直接画到 sRGB 画布的（gamma 混合）；2026-12-15 起工坊视口改为线性混合，`library.mjs` 默认也按工坊视口画（`--mode=linear`，`--mode=canvas` 是调参时的画法），六个已上架体积前后对照和改动说明见 [VFX_VOLUME_EXPORT.md](VFX_VOLUME_EXPORT.md) 的「工坊改为线性混合」。调参时预设的改动通过桥的 `execute_code` 带给 `run.py`（读 `presets.json` 时替换成改过的值，不动那台机器上的文件），`run.py` 的任务键只能覆盖帧数、预热、循环和解算器参数，覆盖不了预设本身。

**先弄清工坊怎么放单次体积**：设计第 8 帧起爆，烟层按 (帧 − 8) / 52 播放体积，火层只有一半速度；样张的四个时刻对火层是体积的 6%、15%、27%、40%，对烟层是 12%、31%、54%、81%。所以爆炸的火要撑到全长的四成左右还有层次，烟要撑到最后。盒子的形状是固定的（单次火 3.06 × 2.35，单次烟 2.26 × 1.74，循环 1.48 × 1.95，见 `src/vfxVolume.ts` 的 `presets`），体积的网格比例不影响盒子，任何网格都会被拉伸到盒子里。

**每个参数实际起的作用**（只写调的时候看得出来的）：

- `source.edgeNoise` + `source.noiseScale`：最管用的「不均匀燃料」开关。edgeNoise 超过 1、noiseScale 取源半径的一半左右时，源变成海绵状、几团大块，火球有了几个大瓣和中间的空洞；noiseScale 太小（0.06–0.08）只是边缘起毛。
- `burn.flameGain`：原来的 0.12–0.25 乘上燃烧速率总是到顶（火焰场一片 1），所以整团火一样亮；降到 0.04 后火焰场跟燃烧快慢成比例，有了亮暗。篝火用 0.2，配合较慢的 `burn.rate`。
- `burn.rate`：决定燃料烧多久。篝火从 6 降到 2.5，燃料边上升边烧，最亮的地方离开了地面，底部不再是一块白；爆炸大的用 3，让火球在源关掉之后还「鼓」一下。
- `air.cooling`：火能亮多久。小爆炸 1.0、大爆炸 1.2，配合烘焙的发光温度门槛，火在体积前四成里由黄变橙变红，之后只剩烟。
- `source.soot`：爆炸一开始就有的烟尘。没有它时烟尘要等燃烧慢慢攒出来，前几帧火球没有东西遮挡，看上去是一团发白的黄；给 40 之后火球里一开始就有暗斑。
- `air.drag`：小爆炸用 2，膨胀一下就停住，显得「脆」；大爆炸 0.4，翻滚得更久。
- `shape.disturbance` + `disturbanceBlock`：块大于 0.1 米时看得出方块；大爆炸用 0.3 米块配 10 的强度把火球边缘撕开，小爆炸只用 2。`maskReference` 调到 1，弱烟里扰动小一些。
- `shape.vorticity` / `flameVorticity`：在这套解算器里效果很弱，0.25 和 0.6 的结果肉眼几乎分不出，调大不会带来翻卷。
- `fps` + `frames`：单次预设直接按 32 帧解算，帧率选到整个过程正好落在 32 帧里（小爆炸 16 帧/秒共 2 秒，大爆炸 11 帧/秒共 2.9 秒）；`warmup` 至少一帧，否则第 0 帧是空的。循环预设仍是 30 帧/秒、64 帧，烘焙时隔帧取 32 帧，周期不变，接缝仍是普通的一步。
- `solver.maxSubsteps`：调过的预设都放到 24，16 帧/秒和 11 帧/秒时一帧需要的子步更多。大爆炸的 `maxSoot` 放到 16（原来 8 会把源里的烟尘截平）。

**烘焙一侧加的选项**（`core_daemon/vfx_volume_bake.py`，都写在预设的 `volume` 块里，`scripts/bake_vfx_volume.py` 没给的选项从这里取）：

- `hot`：低于这个温度的气体不发光，先减再乘权重。爆炸后期温度很低但范围很大的余温，不设门槛时会把中位数拉低，拟合出的增益让整团热气全部饱和；小爆炸 0.6、大爆炸 0.8，配合 `glow` (1, 1)（火焰和温度同等权重），火球有亮芯、橙边、暗斑。
- `keepAspect`：按目标网格的高宽比扩大裁切框（超出解算域的地方补空气），不再把气体拉伸成网格的形状。单次体积用 64 × 48 × 64，正好是单次盒子的比例，所以平视看到的是真实比例。
- `cropLevel`：多弱的气体算「有气体」，决定裁切框。默认 0.02；烟团 0.15、尘土 0.1，把边上很淡的丝切掉，气体在盒子里占得更满。
- `sootTarget`：换掉烟尘通道的参考分布（比如用 rise 的 54 / 123）。试过给烟团用，变亮得不明显，最后没用。

**结果和代价**（每个体积按 4 字节/体素算显存）：

| 预设 | 网格 | 帧 | 显存 | PNG |
| --- | --- | --- | --- | --- |
| explosion_small | 64 × 48 × 64 | 32 | 24 MiB | 1.9 MB |
| explosion_large | 64 × 48 × 64 | 32 | 24 MiB | 3.1 MB |
| campfire | 64 × 96 × 64 | 32 | 48 MiB | 7.7 MB |
| torch | 64 × 96 × 64 | 32 | 48 MiB | 7.1 MB |
| smoke_column | 64 × 96 × 64 | 32 | 48 MiB | 2.5 MB |
| smoke_puff | 64 × 56 × 64 | 32 | 28 MiB | 1.3 MB |
| dust_burst | 64 × 48 × 64 | 32 | 24 MiB | 0.8 MB |

循环体积的接缝（相邻两帧的平均变化，0–255）：campfire 平均 2.9、最大 4.0、首尾 2.7；torch 5.8 / 6.3 / 5.8；smoke_column 0.5 / 1.1 / 0.5，看不出接缝。torch 的解算参数没改，只是从 64 × 128 × 64、64 帧重新烘焙到 64 × 96 × 64、32 帧，样张和原来分不出。

**盒子切边检查**（`wall_contact`，烘焙报告的 `walls`）：边缘淡出能把盒子的面藏起来，但淡出开始的地方如果气体还很浓，气体就沿一条直线被切掉，盒子的轮廓会露出来，从上往下看最明显。测量在存好的体积上做（所以没有解算数据的 rise、blast 也能查）：取淡出刚好不影响的那几层平面（侧面离面 ⌈7k⌉ 格、顶部离顶 ⌈14k⌉ 格，k = 宽 / 64）上的气体，乘上淡出区宽度的一半，算成「如果气体照这个浓度一直延伸到盒子面，淡出会抹掉多少」，占该帧气体的比例；热量和烟尘各算一次取大的，对气体量不少于峰值十分之一的帧取平均。上限侧面 6%、顶部 10%。产品里的 rise、blast、torch、explosion_small 是 0.4–4.5% / 1.3–7.6%；上一轮的 smoke_column 侧面 12%、explosion_large 顶部 16%、campfire 侧面 8.8%，都超了。`bake_vfx_volume.py` 超限时打印警告；`tests/backend/test_vfx_volume_library.py` 检查产品清单里的每个体积。

保持比例的裁切会在气体外面补空气，盒子的面离气体远了，解算域自己的边（气体在那里被硬切掉）就落进了盒子里面，`walls` 看不到。所以报告里另有 `domainWalls`：同样的量算在解算域的四个侧面和顶面上，超限时也警告。

三个超限的体积这样改的：

- smoke_column：解算域 2 × 4 × 2 改成 3 × 4.5 × 3，源半径 0.3 → 0.2，扰动 1.2 → 0.6、湍流 1.8 → 1.0，让烟成一根柱子；保持比例烘焙，裁切框装下每帧 99% 的烟（`cropMass` 0.99）。
- explosion_large：外观参数不动，解算域 12 × 8 × 12 改成 15 × 11.25 × 15（格宽仍是 0.0625 米，在显卡机器上按 240 格解算）。代价：后期的烟一直升到 11 米，保持比例的盒子跟着变宽，火球在盒子里比上一版小约四分之一。要让它回到原来的大小，只能让烟升得低一些（浮力），那会改外观。
- campfire：解算域宽 2 → 2.4 米，`maskReference` 0.3 → 1（扰动和湍流只在火和浓烟里满强度，稀烟不再被吹散到四周），`sootDissipation` 0.6 → 1（烟散得早一点）；裁切框装下每帧 95% 的气体，剩下飘远的淡烟由淡出处理。

烘焙新增 `cropMass`：裁切框取装下每帧这一比例气体的范围，代替「凡是超过峰值 2% 的地方都算」，远处很淡的丝不再把框撑大。

**还没解决的**：

- 烟的颜色现在是每个体积在清单里的 `smoke`（三个乘数，见 [VFX_VOLUME_EXPORT.md](VFX_VOLUME_EXPORT.md) 的「体积清单与体积库」），着色器里不再给单次烟和被火照亮的烟另乘写死的 (0.31, 0.41, 0.55)。预设在 `volume` 块里写 `smoke`，烘焙时写进清单条目：三个爆炸 (0.24, 0.22, 0.21) 中性偏暖的深烟灰，campfire、torch (0.31, 0.41, 0.55)，smoke_column (1, 1, 1)，smoke_puff (2.4, 2.3, 2.0) 浅灰，dust_burst (2.6, 2.0, 1.2) 土黄。
- smoke_puff 第二轮：涡度 0.5 → 0.8、扰动 1 → 0.5、湍流 1 → 0.8，翻卷更柔；烟尘按 rise 的分布定标（`sootTarget` 54 / 123），中间不再是一块实心的暗团。
- dust_burst 第二轮：解算域 5 × 2.5 × 5，源半径 0.7、厚 0.2、尘土 120/秒、向上 5.5 米/秒、向外 3.5 米/秒，尘土重 0.5（扬起后落回地面附近），涡度 1.5、湍流 3 让它向外翻滚；按每帧 99% 的尘裁切。平视能看到一团贴地翻滚的尘，俯视是一团向外铺开的尘，不再是一圈细环。
- 单次烟盒（2.26 宽）比火盒（3.06 宽）小，纯烟的单次体积在同样的机位下看起来就比爆炸小一圈；扁的尘土只用到盒子下面一小半高度，靠 `keepAspect` 才不被拉高，代价是体积上部的体素是空的（24 MiB 里大半是空气）。盒子按体积的网格比例取形状才能根本解决，需要改 `vfxVolume.ts` 和三个引擎。
- 爆炸沿网格轴向比沿对角线多扩 10–15%，俯视时火球有点方；原预设也一样，来自解算器本身。
- 体积只有 64 格宽，128–192 格解算出的细丝在降采样后大多糊掉，火球的细节主要还是靠着色器的噪声。

## 烘焙到可重新打光的序列图

格式见 [VFX_LIT_FLIPBOOK.md](VFX_LIT_FLIPBOOK.md)，输出与 `core_daemon/vfx_flipbook.py` 的 `render` + `pack` 一致：

- **GPU 部分**。`compose` 取帧开始时的烟尘和「发光热量」（`glowFlame × 火焰 + glowTemperature × 温度`），以及本帧的位移；在开放边界 `edgeFade` 格内用 smoothstep 淡出（地面不淡出）。`transmit` 对每个格沿六个轴向累加到网格边缘的光学深度（每格 36/64 × 烟尘，本格算一半），透射率取 `(exp(−τ) + 0.5·exp(−τ/2)) / 1.5`。`view` 对每个像素从近到远逐层积分，每个场按 `scale` 倍线性上采样（与参考实现的 `up` 完全相同的夹边插值），得到六个方向的平均受光、不透明度、发光、不透明度加权的运动矢量和深度。
- **CPU 部分**（读回之后，`pack.ts`）：发光比例取全序列可见发光的 99.9 百分位；运动矢量的「下一帧核对」（试 0、¼、½、¾、1 倍矢量，σ=2 和 σ=1.5 的高斯平滑，与 `verify` 相同）；mvScale；完全透明纹素复制最近可见纹素（精确欧氏距离变换）；量化成三张 RGBA8 图集和 json。核对放在 CPU 上，是因为它需要下一帧，而且发光比例要等全序列出来才能定；在 128 格、每帧 128 × 192 像素时它只占几秒。
- **循环**：连续型预设（campfire、torch、smoke_column）先空跑 `warmup` 秒，再多解 `overlap` 帧；开头 `overlap` 帧的烘焙输入（三维的烟尘、热量、位移）与一个循环之后的对应帧按 `w = smoothstep(0, overlap, i)` 混合（`早 × w + 晚 × (1 − w)`），第 0 帧完全取晚的那一帧，所以最后一帧接回第 0 帧是一次正常的解算推进。这与 `scripts/build_vfx_volume.py` 的做法相同（那里重叠 9 帧，这里默认 8 帧）。导出的三维场也用同样的方式混合。
- `scale` 默认：64 格及以下为 2（与现有 rise/blast 的单帧像素尺寸相当），以上为 1。
- 默认 `size`、`scale` 下单帧图像为 (nx·scale) × (ny·scale)。图集排布、json 字段与参考实现相同，另加 `source` 字段记录预设、网格和倍数（参考实现忽略多余字段）。

## 三维场导出（主输出）

`--fields`（可加 `--downsample F`）把每个记录帧的完整三维场读回，写到输出目录的 `fields/`：

```
fields/fields.json                 头信息
fields/density_0000.f32            烟尘密度，1 分量
fields/temperature_0000.f32        温度，1 分量
fields/fuel_0000.f32               未燃燃料，1 分量
fields/flame_0000.f32              火焰（近期燃烧），0..1，1 分量
fields/velocity_0000.f32           速度，3 分量交错（x, y, z）
```

- 全部是小端 float32，无文件头。数组按 C 顺序 `[z][y][x]` 排列（x 变化最快），速度再多一维 `[3]`。x 向右，y 向上，z 指向序列图相机（与 `vfx_flipbook.py` 的 (z, y, x) 索引一致）。
- 体素 (i, j, k) 的中心在世界坐标 `((i+0.5)·cellSize, (j+0.5)·cellSize, (k+0.5)·cellSize)`；`cellSize = dx × downsample`。
- 降采样为 F×F×F 块平均（整数倍）；边缘不满的块只平均实际覆盖的格，输出尺寸为 ceil(n/F)。
- 速度是格心速度（两侧面速度的平均），单位为世界单位/秒。
- 第 f 帧是第 f 个帧区间开始时的状态，t = f / fps（从开始记录算起）。
- 循环预设的前 `overlap` 帧与一个循环后的帧按上节的权重混合，序列首尾相接。
- `fields.json` 记录：`shape`（[nz, ny, nx]）、`axisOrder`、`simulationGrid`、`downsample`、`cellSize`、`domain`、`fps`、`frames`、`loop`、每个场的文件名模式、单位和全序列取值范围，以及每帧统计（最大烟尘、最大温度、最大火焰、烟尘总量、最大速度、NaN 计数）。

另有 `--bake-volumes`：把每帧的烘焙输入（烟尘、热量、位移 x、位移 y，`[z][y][x][4]`）写到 `bake/vol_NNNN.f32`，用于和 NumPy 参考烘焙对比。

### 变成产品里的体积

产品的火焰和烟雾体积（工坊步进、三个引擎）读的是气体图集 PNG：基础体积 `rise`、`blast` 在 `public/vfx/volume/`（按 `manifest.json` 登记），其余都是云端预设（内容包的 `vfx_volume/`，登录后下发，见 [PRESET_DELIVERY.md](PRESET_DELIVERY.md)）。三维场经 `python scripts/bake_vfx_volume.py <--out 目录> <名字>.png` 转成这种格式：热量 = 解算预设的发光权重 × 火焰与温度，烟尘 = 密度，按 `rise.png` / `blast.png` 的直方图定标，加上与原脚本相同的边缘淡出和主光透射率，循环接缝保持不变。加 `--pack <内容包目录>`（和 `--title-zh`、`--title-en`、`--about-zh`、`--about-en`）就直接写成内容包里的云端体积目录。命令行没给的烘焙选项（网格、帧数、发光权重、发光温度门槛等）取自场数据所属预设的 `volume` 块，见上文「预设是怎么调的」。完整流程、定标细节和怎样把一个体积加进库，见 [VFX_VOLUME_EXPORT.md](VFX_VOLUME_EXPORT.md) 的「体积清单与体积库」。

本机（SwiftShader）按 `--size 64 --fields --no-bake` 跑完七个预设、三个并行：campfire 40×64×40 约 25 分钟，torch 32×64×32 约 19 分钟，explosion_small 64³ 约 20 分钟，explosion_large 64³ 约 25 分钟，smoke_puff 64³ 约 13 分钟，smoke_column 32×64×32 约 11 分钟，dust_burst 64×32×64 约 4.5 分钟。

## 运行

```bash
# 本机（Linux 没有 DISPLAY 时脚本会自己起一个 Xvfb）
node tools/vfx_sim/run.mjs --preset campfire --size 48 --frames 64 --shade
# 有 GPU 的机器：128 格 64 帧，序列图 + 全部三维场（降采样到 64 格）
node tools/vfx_sim/run.mjs --preset campfire --size 128 --frames 64 --fields --downsample 2 --shade --out .cache/vfx_sim/campfire_128
# 给 Godot 移植做数值对照的小参考：campfire、32 格、16 帧、全部场、烘焙输入、图集
node tools/vfx_sim/run.mjs --reference
# 测试
node tests/vfx-sim.mjs
```

- 只需要 `node`、项目的 `node_modules`（用到 `esbuild` 和 `playwright`）和一个 Chromium。浏览器按顺序找：`--browser`、环境变量 `VFX_SIM_BROWSER` / `PLAYWRIGHT_CHROMIUM_EXECUTABLE`、Playwright 自带的版本、Playwright 缓存里任意版本的 Chromium 或 headless shell、系统 Chrome/Edge。
- 输出全部写进 `--out` 目录（默认 `.cache/vfx_sim/<preset>_<size>`）：`<preset>_a.png`、`_b.png`、`_m.png`、`<preset>.json`（序列图），`<preset>_shade.png`（6 帧着色条，`--shade`），`fields/`，`bake/`，`report.json`（适配器信息、网格、显存估计、各阶段耗时、每帧子步数和最大速度、统计、sidecar、第一帧的 uniform 数值）。
- 浏览器参数：`--adapter gpu`（默认先试）用 `--enable-unsafe-webgpu --ignore-gpu-blocklist`，Linux 上再加 `--enable-features=Vulkan`；没有适配器时 `auto` 会再试 `--adapter swiftshader`（`--enable-unsafe-webgpu --enable-features=Vulkan --use-vulkan=swiftshader --use-webgpu-adapter=swiftshader`）。拿到的是 SwiftShader 时会打印警告。
- 退出码：0 成功；1 运行失败（错误信息会打印，包括 WebGPU 校验错误、NaN）；2 参数或环境错误；3 没有 WebGPU 适配器（测试脚本据此跳过）。
- 页面也可以直接用 Vite 打开：`npm run dev` 后访问 `/tools/vfx_sim/index.html?preset=campfire&size=32&shade=1`，结果放在 `window.__vfx.files`（不带 `sink=1` 时）。
- 其它参数：`--frames`、`--scale`、`--no-bake`、`--stats`、`--no-confirm`、`--timeout 分钟`、`--headed`、`--check-divergence`（多跑一帧，报告投影后的散度残差）、`--mgtest`（多重网格与 CPU 参考逐值对比）、解算覆盖 `--vcycles --jacobi --smooth --coarse-sweeps --cfl --max-substeps`。

### 需要的 WebGPU 功能

- 不需要任何可选 feature：不用 `float32-filterable`（全部用 `textureLoad` 手动三线性插值），不用读写存储纹理。
- 存储纹理格式 `r32float`、`rgba16float`、`rgba32float`（只写），都在 WebGPU 核心规范里。
- 限制：`maxTextureDimension3D` ≥ 网格最长边（默认 2048，够用），`maxTextureDimension2D` ≥ 单帧图像边长，`maxStorageTexturesPerShaderStage` ≥ 4（核心默认值），`maxComputeInvocationsPerWorkgroup` ≥ 64。缺任何一项时在开始前报出具体是哪一项。
- 没有 `navigator.gpu` 或没有适配器时直接报错（并提示 Linux 需要 `--enable-unsafe-webgpu` 和显示服务）。

## 显存

每格字节数：解算 160（9 个 rgba32float + 4 个 r32float）加多重网格约 1.7；烘焙 64（4 个 rgba32float）加循环预设的 8 × 重叠帧数（rgba16float）；场导出 32 / F³。下表为估算（MiB），「导出」列为 F = 1 / F = 2，「合计」按 F = 1；「每帧读回」是写出的场数据量（7 个 float32，F = 1 / F = 2）。

| size | 预设 | 网格 | 格数 | 解算 | 烘焙 | 导出 F=1 / F=2 | 合计 | 每帧读回 F=1 / F=2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | campfire | 88×128×88 | 0.99 M | 153 | 122 | 30 / 4 | 305 | 26 / 3 |
| 128 | torch | 64×128×64 | 0.52 M | 81 | 64 | 16 / 2 | 161 | 14 / 2 |
| 128 | explosion_small | 128×128×128 | 2.10 M | 323 | 129 | 64 / 8 | 516 | 56 / 7 |
| 128 | explosion_large | 128×128×128 | 2.10 M | 323 | 129 | 64 / 8 | 516 | 56 / 7 |
| 128 | smoke_puff | 128×128×128 | 2.10 M | 323 | 129 | 64 / 8 | 516 | 56 / 7 |
| 128 | smoke_column | 64×128×64 | 0.52 M | 81 | 64 | 16 / 2 | 161 | 14 / 2 |
| 128 | dust_burst | 128×64×128 | 1.05 M | 162 | 64 | 32 / 4 | 258 | 28 / 4 |
| 192 | campfire | 128×192×128 | 3.15 M | 485 | 385 | 96 / 12 | 966 | 84 / 11 |
| 192 | torch | 96×192×96 | 1.77 M | 273 | 217 | 54 / 7 | 544 | 47 / 6 |
| 192 | explosion_small | 192×192×192 | 7.08 M | 1092 | 434 | 216 / 27 | 1741 | 189 / 24 |
| 192 | explosion_large | 192×192×192 | 7.08 M | 1092 | 434 | 216 / 27 | 1741 | 189 / 24 |
| 192 | smoke_puff | 192×192×192 | 7.08 M | 1092 | 434 | 216 / 27 | 1741 | 189 / 24 |
| 192 | smoke_column | 96×192×96 | 1.77 M | 273 | 217 | 54 / 7 | 544 | 47 / 6 |
| 192 | dust_burst | 192×96×192 | 3.54 M | 546 | 217 | 108 / 14 | 871 | 95 / 12 |

256 格以上的立方体（如 explosion 预设）需要 4 GiB 以上显存，暂不建议。

## 本机验证（无 GPU，SwiftShader）

本机没有显卡。可用的组合是 Playwright 缓存里的 Chromium 1254（完整版或 headless shell 都行）加一个 X 显示：没有 X 显示时 Chromium 的 GPU 进程初始化失败（`xcb_connect() failed`，随后 `Exiting GPU process`），页面里拿不到适配器；有了 Xvfb 之后，`--enable-unsafe-webgpu --ignore-gpu-blocklist --enable-features=Vulkan` 或显式的 `--use-webgpu-adapter=swiftshader` 都会得到 SwiftShader 适配器（vendor `google`，architecture `swiftshader`，`maxTextureDimension3D` 2048）。本机环境里的 `DISPLAY=:101` 指向一个已经不在的 X 服务，`run.mjs` 会检测套接字能否连上，连不上就自己起一个私有 Xvfb。

**稳定性**（`node tests/vfx-sim.mjs`，七个预设各 64 帧、48 格，不烘焙，只统计）：全部通过。没有 NaN；最大速度都在限幅以内；没有燃料的预设，温度最大值都不超过源温度（smoke_puff 0.295 ≤ 0.3，smoke_column 0.790 ≤ 0.8，dust_burst 0.297 ≤ 0.3），说明带截断的 MacCormack 没有产生新的极值；有燃料的预设温度在截断值 4 以内（explosion_large 最高 3.47，源区在燃烧期间不断补燃料，所以会超过「源温度 + 一份燃料的热量」）；烟尘总量逐帧变化最多 ×1.24（explosion_large 燃烧阶段），没有爆增。

| 预设 | 网格 | 解算帧（含预热） | 子步 | 最大速度（格/秒） | 最大温度 | 最大烟尘 | 烟尘总量 首帧 → 末帧 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| campfire | 32×48×32 | 147 | 270 | 52.2 | 1.17 | 0.375 | 0.139 → 0.139 |
| torch | 24×48×24 | 117 | 343 | 95.7 | 1.41 | 0.076 | 0.00037 → 0.00037 |
| explosion_small | 48×48×48 | 65 | 130 | 55.3 | 2.12 | 1.08 | 0.022 → 0.360 |
| explosion_large | 48×48×48 | 65 | 121 | 54.8 | 3.47 | 3.42 | 0.67 → 60.5 |
| smoke_puff | 48×48×48 | 65 | 69 | 42.2 | 0.295 | 1.95 | 0.037 → 0.086 |
| smoke_column | 24×48×24 | 222 | 222 | 24.7 | 0.790 | 2.76 | 0.815 → 0.813 |
| dust_burst | 48×24×48 | 65 | 76 | 49.9 | 0.297 | 2.28 | 0.033 → 0.241 |

循环预设（campfire、smoke_column）的烟尘总量首尾几乎相同，说明预热后已经进入稳定状态。

**GPU 烘焙与 NumPy 参考烘焙对比**（32 格、16 帧；把 GPU 每帧的烘焙输入体积导出，用 `core_daemon/vfx_flipbook.py` 的 `render(scale=2)` + `pack` 烘焙，与 GPU 的三张图集逐通道比较；sidecar 逐字段比较）：

| 序列 | 单帧 | 最大的通道平均差 | 最大差 | 差大于 2 级的可见纹素 | mvScale GPU / NumPy | emissiveScale GPU / NumPy | sidecar |
| --- | --- | --- | --- | --- | --- | --- | --- |
| explosion_small | 64×64 | 0.0001 级 | 1 级（top、back、bottom、front、运动矢量） | 0 | 0.024 / 0.024 | 3.26 / 3.26 | 一致 |
| campfire（循环，含 8 帧接缝混合） | 48×64 | 0.0001 级 | 1 级（top、back、left、bottom、motionU、depth） | 0 | 0.017 / 0.017 | 2.82 / 2.82 | 一致 |
| smoke_column（循环） | 32×64 | 0.0001 级 | 1 级 | 0 | 0.011 / 0.011 | 1 / 1 | 一致 |
| campfire 参考数据（`--reference`，不循环） | 48×64 | 0.001 级 | 1 级（depth） | 0 | 0.011 / 0.011 | 3.53 / 3.53 | 一致 |

全部通道平均差在 0.001 级以下，最大差 1 级：GPU 用 float32、NumPy 部分用 float64，落在 x.5 舍入边界上的少数纹素会差一级。运动矢量的下一帧核对、空纹素填充（欧氏距离变换）在两边结果一致；距离相等时两边选的最近纹素可能不同，只影响不透明度为 0 的纹素，这次没有出现差异。

**多重网格**：`--mgtest` 在 32³ 随机右端上，每个 V 循环残差约降为 1/4.5（0.503 → 0.028 → 0.0049 → 0.0010 → 0.00023 → …），与 CPU 双精度实现逐值差 < 3e-7；campfire 64 格（48×64×48）同样每次约 1/4.5（8 次后 7e-7）。网格尺寸改成 8 的倍数之前（43×64×43）收敛慢得多，8 次后才到 1.2e-4。

**三维场导出**：参考数据里 `fields/density_0010.f32` 与同一帧烘焙输入 `bake/vol_0010.f32` 的烟尘通道在淡出区以外逐值相同。

**耗时**（SwiftShader，CPU 上的软件实现，8 核且有其它任务同时运行，只作记录）：

| 网格 | 每子步解算 | 每帧烘焙（GPU 部分） | 每帧烘焙读回 | 每帧场读回（F = 1，含统计） |
| --- | --- | --- | --- | --- |
| 32×32×32（explosion_small） | 约 1.1 s | 0.22 s（64×64 像素） | 0.06 s | — |
| 24×32×24（campfire） | 约 0.8 s | 0.17 s（48×64 像素） | 0.05 s | — |
| 48×48×48（explosion_small） | 约 2.9 s | — | — | 0.16 s（3.5 MiB） |
| 32×48×32（campfire） | 约 1.5 s | 0.53 s（64×96 像素） | 0.04 s | 0.09 s |
| 128×128×128（explosion_small，2 帧） | 约 34 s（每帧 6 子步） | — | — | 2.0 s（56 MiB）；另外经浏览器 `fetch` 写到磁盘约 20 s |

128³ 时每帧读回 56 MiB 的场数据本身只要约 2 秒（含导出内核、`mapAsync` 和统计），但从页面经 HTTP PUT 交给 Node 写盘要约 20 秒，是目前体积输出的瓶颈；在真 GPU 机器上应会快很多（这里 CPU 同时在跑 SwiftShader），需要时用 `--downsample 2`（数据量 1/8）。

**着色条**（`--shade`：暖色主光从右上方来，加发光，深色背景，每条 6 帧，均匀取自整个序列）。在 48 格下逐个看过 7 个预设：campfire 底部一圈发光、上方烟柱翻卷，首尾两帧接得上；torch 细长火苗加几缕细烟，每帧形状都在变；explosion_small 先是一团亮黄火球，随后膨胀、变暗成翻卷的烟团；explosion_large 火球之后长成大团翻滚的蘑菇状浓烟，最后几帧顶到解算域边界被切平（域 8 米，64 帧后烟已经出界）；smoke_puff 一团烟鼓出后慢慢上飘、边缘破碎；smoke_column 一股较粗的烟柱持续升到解算域顶部，形状一直在变；dust_burst 是贴地的扁平尘云，向四周扩开、顶上开始卷起，但只升到半米左右，偏矮，想要更高的尘柱还得加大上冲。smoke_column 和 dust_burst 是看过图之后调过参数的（加大上冲速度、减小尘土重量；smoke_column 原来的主要问题是源相对网格太小，见「模型」第 1 条）。这些图在 32 到 48 格下只有几十个像素宽，只能看大形，细节要在 128 格以上看。

另外有一次（explosion_small，48 格，第 29 帧）浏览器在运行中途退出，原因不明；同一命令重跑通过。现在 `run.mjs` 会把这种情况报告为「浏览器意外退出」，而不是超时。

## 只能在真 GPU 上测的

- 速度：本机是 CPU 上的软件实现，耗时只作记录。128 / 192 格每帧的解算、烘焙、读回时间，以及能否做到交互速度，要在有显卡的机器上跑 `run.mjs` 看 `report.json` 的 `timingMs` 和 `perFrameMs`。
- 128 格以上的观感：预设是在 32 到 48 格下调的，世界单位让形状大体保持，但高分辨率下涡度增强和湍流的细节、`cfl` 和子步上限是否需要调整，都要看真实结果。
- 显存：上表是按纹理尺寸算的，驱动的实际占用会更多。

## WGSL 移植到 GLSL / SPIR-V

本机没有 `naga`、`tint`、`glslang`。npm 上的 `naga-wasm`（31.1.0，wgpu 的 naga 编译成 WebAssembly）在临时目录里试过：21 个内核（拼上 `common.wgsl`）全部能翻译成 GLSL 450 计算着色器和 SPIR-V，没有报错。生成的 GLSL 是桌面 OpenGL 风格（`uniform sampler3D`、无显式 set/binding），给 Vulkan 用时更直接的办法是取 SPIR-V 输出（Godot 的 `RDShaderSPIRV` 可直接用），或者手工给 GLSL 加 `layout(set = 0, binding = N)`。项目没有加这个依赖。

## 已知限制

- 低侧开放面（x = −½、z = −½）没有存储，散度里按「等于内侧面」处理，压力里按狄利克雷处理，两者不完全一致：这两层格的散度残差比内部大（`--check-divergence` 的最大值主要来自这里）。修法是把速度纹理每轴多存一个面。
- 奇数尺寸的粗网格层边界与细网格不完全对齐，收敛变慢（网格尺寸已取 8 的倍数，前三层对齐）。
- 扰动的随机块每 1/30 秒换一次，与子步数无关，但在很大的 dt 下会显得一跳一跳。
- 湍流噪声在 `cellforce` 里按格现算（每格 18 次值噪声），在大网格上占不小的计算量；需要时可改成每帧预计算一张势函数纹理。
- 每帧要等一次 GPU 完成（读回最大速度），会损失一点流水线并行；如有需要可改为读回上上一帧的值。
- 序列图的已知限制见 [VFX_LIT_FLIPBOOK.md](VFX_LIT_FLIPBOOK.md)。

## Blender 宿主：在有显卡的机器上跑同一套内核

有显卡的那台机器上没有浏览器，Godot 也跑不起来，能用的是 Blender 5.2.2（有窗口、OpenGL 后端、NVIDIA）。所以另写了一个宿主：同样的 21 个内核翻译成 GLSL，由 Blender 的 `gpu` 模块编译和分派。它是生成体积库的工具，也用来量真实显卡的速度；产品本身不用它。

| 位置 | 内容 |
| --- | --- |
| `tools/vfx_sim/glsl/` | 生成的 GLSL（每个内核一个 `.glsl` 加一个描述接口的 `.json`）、`manifest.json`（WGSL 源的 SHA-256）、生成器 `generate.mjs` |
| `tools/vfx_sim/blender/run.py` | 在 Blender 里运行的主机脚本，只用 `bpy`、`gpu`、`numpy` |
| `tools/vfx_sim/blender/job.json` | 没有参数时读的任务（默认：campfire，128 格，64 帧，输出宽 64） |
| `tools/vfx_sim/blender/check.json` | 自检任务：campfire 32 格 16 帧，与 `reference/campfire32.npz`（WebGPU 的第 1、15 帧）逐值比较 |
| `tools/vfx_sim/blender/unpack.py` | 把输出的 `fields.npz` 还原成烘焙脚本读的 float32 场文件 |
| `tools/vfx_sim/blender/compare.py` | 和 WebGPU 宿主逐帧、逐步对比的脚本 |

### 翻译成 GLSL

`naga-wasm` 不是项目依赖，生成时临时装到别处；生成的 GLSL 已提交，显卡机器上什么都不用装。

```bash
npm install --prefix /tmp/naga --no-save --no-package-lock naga-wasm@31.1.0
node tools/vfx_sim/glsl/generate.mjs --naga /tmp/naga/node_modules/naga-wasm           # 重新生成
node tools/vfx_sim/glsl/generate.mjs --naga /tmp/naga/node_modules/naga-wasm --check   # 逐字节核对
node tools/vfx_sim/glsl/generate.mjs --check                                           # 不装 naga，只核对 WGSL 的哈希
```

每个内核按 `gpu.ts` 的方式拼成 `common.wgsl + "\n" + 内核.wgsl`，用 naga 翻译成 GLSL 450，然后做几处机械改写：去掉 `#version`、`#extension` 和工作组尺寸那一行（尺寸写进 `.json`）；结构体和 `shared` 变量移到 `.json` 的 `typedef`（Blender 的源码预处理会把 `compute_source` 里以 `shared` 开头的行丢掉，放进 `typedef_source` 才保得住）；资源声明全部删掉，uniform 块实例改名 `P`，纹理和图像改名 `g_<WGSL 名>`，由主机按 `.json` 用 `uniform_buf`、`sampler`、`image` 声明（含格式、读写方式、std140 偏移）。唯一的存储缓冲（`peak.wgsl` 的 4 个原子 u32）改成 4×1 的 `r32ui` 图像，`atomicMax(buf[i], v)` 改成 `imageAtomicMax(img, ivec2(i, 0), v)`，因为 Blender 的 Python 接口没有存储缓冲；值和原子语义都不变。naga 输出本身是确定的，生成两次结果逐字节相同。WGSL 改了而没重新生成时，`--check` 报错。

### 在本机运行

`gpu` 模块需要真正的 GPU 上下文，不能用 `-b`。没有显示器的 Linux 用 Xvfb，Mesa 的 llvmpipe 支持计算着色器：

```bash
xvfb-run -a -s "-screen 0 1280x1024x24" blender --factory-startup \
  --python tools/vfx_sim/blender/run.py -- --preset campfire --size 48 --frames 32
```

本机报告的是 `OPENGL`，`llvmpipe (LLVM 20.1.2, 256 bits)`，`4.5 (Core Profile) Mesa 25.2.8`。从命令行（带 `--`）启动时跑完会退出 Blender，退出码 0 成功、1 失败。全部参数见 `run.py` 开头的说明，常用的：`--preset --size --frames --warmup --no-loop --downsample F --output-width W --fields a,b,c --velocity --dtype float32 --mode timer --job 文件 --check 参考.npz`。

### 通过桥运行

桥只能在已经打开的 Blender 里执行仓库里的 Python 脚本，再下载脚本写出的文件。做法：

1. 在本机改好 `tools/vfx_sim/blender/job.json`（或另写一个任务文件），提交、推送，让那台机器拉取。
2. 用桥的 `run_script` 运行 `tools/vfx_sim/blender/run.py`。任务也可以不改文件直接给：`parameters` 字段（一个对象，键与 `job.json` 相同，优先级高于文件）或 `user_args`（如 `["--job", "tools/vfx_sim/blender/check.json"]`）。
3. 读 `tools/vfx_sim/blender/out/<名字>/progress.json` 看进度，完成后下载 `fields.npz`、`fields.json`、`report.json`。
4. 本机：`python tools/vfx_sim/blender/unpack.py <fields.npz> <目录>/fields`，再 `python scripts/bake_vfx_volume.py <目录>/fields <库>/<名字>.png`。

建议第一次先跑 `check.json`：它在真显卡上把第 1 帧（从空气开始的一个子步）和第 15 帧和 WebGPU 的结果逐值比较，写 `check.json`，`pass` 为真才说明这块显卡、驱动和 Blender 的组合算出来的东西和浏览器里一样。

`job.json` 是一个任务对象，或者 `{"defaults": {...}, "jobs": [{...}, ...]}` 一次跑多个。主要的键：

| 键 | 含义 |
| --- | --- |
| `preset`、`size`、`frames` | 预设、最长边格数、记录帧数（默认用预设的） |
| `warmup`、`loop` | 覆盖预设的预热秒数和是否循环 |
| `downsample` | 整数倍降采样，用 GPU 的 `export` 内核，与 `run.mjs --downsample` 相同 |
| `outputWidth` | 输出在 x 方向的格数；整除时用 GPU，否则从全分辨率用 numpy 按面积平均 |
| `fields`、`velocity`、`dtype` | 存哪些场（默认烟尘、温度、火焰）、是否加速度、`float16`（默认）或 `float32` |
| `mode` | `blocking`（默认）或 `timer` |
| `name`、`out` | 输出目录名，默认 `<预设>_<格数>`，放在 `tools/vfx_sim/blender/out/` 下（已在 `.gitignore`） |
| `solver` | 覆盖预设的解算参数，如 `{"vcycles": 3}` |
| `check` | 跑完后与这个参考文件比较 |

两个例子：campfire、128 格、64 帧、输出宽 64 就是提交的 `job.json`：`{"preset": "campfire", "size": 128, "frames": 64, "outputWidth": 64}`（网格 88×128×88，输出 64×93×64；想要整数倍可改成 `"downsample": 2`，输出 44×64×44）。explosion_large、160 格、64 帧：`{"preset": "explosion_large", "size": 160, "frames": 64}`（160³，全分辨率输出）。

**输出**（`out/<名字>/`）：`fields.npz` 每帧每个场一个数组，键 `<场>_<帧号四位>`，`[z][y][x]`（速度 `[z][y][x][3]`），默认 float16，deflate 压缩，每写完一帧文件就是完整可读的，中途停下也不丢已完成的帧；包里另有 `fields_json`（头信息）。`fields.json` 与 WebGPU 的 `fields/fields.json` 字段相同（另有 `cellSizeXYZ`、`npz`）。`report.json`：Blender 和 GPU 信息、网格、显存估计、各阶段耗时（编译、分配、解算、读回、重采样、写盘）、每帧子步数和最大面速度、每帧统计和峰值、第一个子步的 uniform 数值。`progress.json`：每帧重写一次，含状态（running/done/error）、阶段、帧号、已用时间、预计剩余时间和最近 20 条消息；出错时含错误和调用栈。

**桥的两个限制**：桥不让下载 `.log` 文件，所以进度写成 `progress.json`；桥下载 `.json` 时会删掉名字像硬件或版本信息的键（`gpu`、`version`、`driver`、`platform`、`log` 等），所以下载到的 `report.json` 里没有 `gpu` 一项（显卡名），耗时等其它内容不受影响。要看显卡名得在那台机器上直接看文件，或者改桥的过滤规则，这里没有绕过它。

**长时间运行**：桥是在 Blender 主线程里同步执行脚本的，脚本不返回，Blender 界面和桥自己的任务轮询都停着；桥默认等 1800 秒（`timeout_seconds` 最多 7200）。`blocking` 模式下这段时间界面不刷新，但不影响结果。`"mode": "timer"` 时脚本注册一个 `bpy.app.timers` 回调后立刻返回，之后每次回调只推进一帧（解算、读回、写盘），帧与帧之间 Blender 照常处理界面和桥的其它请求，调用方轮询 `progress.json`。显卡驱动超时（Windows 的 TDR 约 2 秒）针对单次 GPU 执行：这里每次分派只算一个内核一遍网格，160³ 时也是毫秒级；每帧末尾读回最大速度会等 GPU 做完，所以排队的工作最多一帧。需要时 `syncEverySubstep` 让每个子步都等一次。

### 本机验证（llvmpipe）

对照是 `node tools/vfx_sim/run.mjs --reference`（SwiftShader，campfire 32 格即 24×32×24，16 帧，不预热不循环，每帧 1 个子步），Blender 一侧同样设置并以 float32 输出。差值除以该场在 WebGPU 结果里整段的取值范围：

- 第一个子步的 uniform 块（68 个 float）两边逐位相同；每帧子步数相同；每帧最大面速度相对差 ≤ 3e-6。
- **严格单步**（从同样的空场走一个子步，即第 1 帧）：烟尘最大差 1.5e-8，温度 2.3e-7，燃料 3.4e-7，火焰 2.4e-7，速度 3.1e-8；平均差都在 2e-9 以下；这一步的位移（烘焙输入）最大差 3.6e-8。
- **逐步**（从 WebGPU 第 f 帧的状态重新起步走一帧，与 WebGPU 第 f+1 帧比，f = 1…14；WebGPU 只导出格心速度，面速度由格心值精确反推，反推误差 2e-6 格/秒，压力取 Blender 同一帧的值）：最大差 7e-8 到 3.9e-5，平均差 1e-10 到 1.2e-7；差得多的几步出在源区里几十个格的燃料、火焰和温度上（绝对差约 2e-5），推测来自源脉动里的 `sin`：GLSL 和 Vulkan 对 `sin` 的精度要求都很松，两个软件实现各有各的近似；第 1 帧 t = 0，`sin` 为 0，所以那一步两边最接近（没有单独验证）。
- **自由运行到第 15 帧**（最后一帧，之后 WebGPU 没有导出）：最大差 2.0e-6（速度）到 2.5e-5（温度），平均差都在 1e-7 以下，和单步误差同一量级，16 帧内看不出误差在放大。
- 两边的场各自经 `bake_vfx_volume.py` 烘焙成体积 PNG，155 520 个字节里 4 个差 1 级；Blender 用默认的 float16 存储时 112 个差 1 级，没有差 2 级以上的。

**七个预设的稳定性**（48 格，各 32 帧，含预设自己的预热和循环，float16 输出）：全部没有 NaN 和无穷大；没有燃料的预设最高温度不超过源温度（smoke_puff 0.295 ≤ 0.3，smoke_column 0.780 ≤ 0.8，dust_burst 0.297 ≤ 0.3）；有燃料的在截断值 4 以内；数值和 WebGPU 一节的稳定性表同一量级。

| 预设 | 网格 | 解算帧（含预热） | 子步 | 最大面速度（格/秒） | 最大温度 | 最大烟尘 | 烟尘总量 首帧 → 末帧 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| campfire | 32×48×32 | 115 | 206 | 48.6 | 1.135 | 0.375 | 0.137 → 0.137 |
| torch | 24×48×24（输出宽 16，numpy 重采样） | 85 | 247 | 95.4 | 1.222 | 0.053 | 0.00031 → 0.00031 |
| explosion_small | 48×48×48 | 33 | 66 | 55.3 | 2.117 | 1.075 | 0.022 → 0.386 |
| explosion_large | 48×48×48（GPU 2 倍降采样） | 33 | 57 | 49.7 | 3.468 | 3.401 | 0.67 → 53.9 |
| smoke_puff | 48×48×48 | 33 | 37 | 42.2 | 0.295 | 1.954 | 0.037 → 0.105 |
| smoke_column | 24×48×24 | 190 | 190 | 24.7 | 0.780 | 2.635 | 0.757 → 0.754 |
| dust_burst | 48×24×48 | 33 | 44 | 49.9 | 0.297 | 2.279 | 0.033 → 0.233 |

**耗时**（llvmpipe，CPU 上的软件 OpenGL，8 核，只作记录）：每子步 24×32×24 到 32×48×32 约 0.25 到 0.5 s（小网格时主要是每次分派的固定开销），48³ 约 0.55 s，128³ 约 3.4 s（同一机器上 SwiftShader 约 34 s，llvmpipe 快约 10 倍，128 格的解算在本机也跑得动了）；128³ 每帧读回两个 rgba32float 场约 0.5 s，转 float16 加压缩写盘约 1.4 s（四个场，含速度）。编译 21 个内核 0.1 到 0.7 s。提交的 `job.json`（campfire 128 格 88×128×88，预热 75 帧加 72 帧，共 652 个子步）在本机跑完用了 43 分钟：解算每子步 2.8 s，每帧读回 0.19 s、写盘 0.19 s；其中有 12 分钟花在 numpy 重采样上，那时用的是矩阵乘法，Blender 自带的 numpy 做矩阵乘法很慢（同样的运算比项目 venv 慢 16 倍），之后改成逐个切片加权求和，每帧从 10 s 降到 1 s 以内（与矩阵乘法的结果相差不超过 2e-7）。这次的输出经 `unpack.py` 和烘焙脚本走通（`--grid 64 96 64`，64 帧）。

### 只能在显卡上测的

- 速度：真实的每子步耗时、读回和写盘的比例，看 `report.json` 的 `timingMs` 和 `perFrameMs`。
- 显卡上的数值：NVIDIA 的 OpenGL 编译器可能用更快但不完全相同的除法、`sin`、乘加，结果应与 WebGPU 很接近但不会逐位相同；`check.json` 的阈值是第 1 帧 1e-4、其余 1e-2（相对取值范围），本机实测分别是 3.4e-7 和 2.5e-5。
- 内存屏障：主机依赖 Blender 在每次 `gpu.compute.dispatch` 之后加的内存屏障（纹理读取和图像读写）；llvmpipe 是顺序执行的，看不出缺屏障的问题，真显卡上缺屏障会让结果明显错乱，`check.json` 能发现。
- 显存：纹理按尺寸算 campfire 128 格（输出宽 64，全分辨率导出）约 168 MiB，explosion_large 160 格约 694 MiB（`downsample` 2 时约 585 MiB），驱动的实际占用会更多。
- 输出大小（float16、三个场）：campfire 128 格输出宽 64 实测 `fields.npz` 58 MB（本机用提交的 `job.json` 跑完，见上）；explosion_large 160 格全分辨率按压缩率 20% 到 40% 推算约 0.3 到 0.6 GB（每帧原始 24.6 MB），`downsample` 2 时约八分之一。桥单个文件的下载上限是 2 GB。
