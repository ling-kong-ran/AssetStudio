# 特效的三维发射器

新图层可选 `motion="advect"`。发射器将粒子放到三维曲线上，根据初速度、阻力、旋转、外力和湍流推演位置。可以用同一条路径同时发射光丝和雾，也可以让碎片在命中帧飞散后落地反弹。解算和贴图均在本项目内完成。

## 生成与修改

本地生成可试「金色螺旋火花喷泉，落地反弹，向右吹」。局部修改可试「粒子向左吹，短尾」。AI 规划器可以将发射器与已有形状自由组合。源文件保留参数和关键帧。程序化生成可直接调用以下接口。

```python
from core_daemon import vfx_design, vfx_native

design = dict(version=1, radius=2, seed=17, frames=60, loop=False, surface="flow")
path = [[-.85,.3,-.31],[-.45,1,.12],[.04,.8,.45],[.41,.25,-.01],[.8,.76,-.44]]
parts = [
    vfx_design.part("streak", "scatter", "advect", 56, .128,
                    emitter=dict(mode="trail", path=path, lag=.62, stretch=.28)),
    vfx_design.part("star", "scatter", "advect", 52, .12, tone="gold",
                    emitter=dict(mode="trail", path=path, lag=.73, spread=.38, turbulence=1.4)),
]
graph = vfx_design.assemble(design, parts)
clip = vfx_native.scene(dict(graph=graph, color="#59f8cf"))
```

| 参数 | 用法 |
| --- | --- |
| `mode` | `flow` 沿路径持续发射，`burst` 从生效帧开始迸发，`trail` 沿路径移动并采样尾迹 |
| `path` | 1 至 8 个 XYZ 控制点，局部 Y 向上，单位为设计半径。单点为固定发射源，多点按 Catmull–Rom 曲线插值。循环的 `trail` 会闭合 |
| `velocity`、`acceleration` | 初速度与恒定加速度，单位为半径每秒和半径每平方秒。向下的加速度产生重力效果 |
| `radius`、`spread` | 发射截面半径和发射速度的离散程度。径向布局沿圆周放置，其余布局分布在圆盘内 |
| `drag`、`swirl`、`turbulence` | 速度衰减率、水平速度绕竖轴旋转的角速度、空间扰动强度。每次从出生状态积分，回拖时间轴不依赖上一帧 |
| `life`、`lag`、`stretch` | 每段粒子寿命内模拟的秒数、尾迹覆盖的路径比例、按速度拉伸的时间。实际播放周期仍由设计帧数与速度曲线决定 |
| `bounce`、`maxBounces` | 局部地面反弹系数和每个粒子的最大反弹次数，后者为 0 至 16 的整数，默认 4。固定 30 Hz 积分，在每个时间步内求触地时刻，微小反弹提前停止 |
| `followStream` | 启用后，工坊、Unity 和 Godot 的投射物扫掠命中会关闭跟随层 |
| `fit`、`contain` | 等比缩放整条路径，或分别收束水平位移和向上位移。水平限幅保留触地高度。新生成的设计会按全帧检测自动填写。直接组装、重开和局部编辑保留原值 |

[参数默认值和范围](../core_daemon/data/vfx_motion.json)由前后端共享。`trail` 默认不附加偏移速度、扰动和发射半径。单层最多 64 个实例，全图最多 192 个。检查结果的 `components[].extent` 记录可见中心的最大水平半径和高度。新方案的自动取景以 1 倍水平半径、1.9 倍高度为参考，发光边缘仍可能越界。

## 验证与限制

[采样器](../core_daemon/vfx_advection.py)和 [WebGL 求解器](../src/vfxAdvection.ts)输出同一位置、朝向和尺寸。游戏包按 30 Hz 采样，`samples` 每帧每粒子六个值，模拟粒子的 `azimuth` 每帧每粒子一个值。旧层沿用每实例一个固定方向。更新旧项目时要同步更新包内播放脚本和 UE 插件。

WebGL 用面向镜头的速度投影。GLB 用交叉面片和端面近似，以一帧纹理代表动态材质。三个引擎的三维播放仍使用有朝向的面片，某些角度会变薄。粒子只解算局部平地碰撞，未接入任意场景几何或流体压力求解。轨迹一致不保证不同引擎的颜色和画面逐像素一致。

```powershell
$env:ASSET_STUDIO_PLANNER_MODE = "offline"
.\.venv\Scripts\python.exe -m pytest -q tests/backend/test_vfx_advection.py tests/backend/test_vfx_flow_atlas.py
.\node_modules\.bin\playwright.cmd test tests/vfx-advection.spec.ts tests/vfx-contacts.spec.ts --output .cache/advection-pw-results
```

[WebGL 测试](../tests/vfx-advection.spec.ts)会生成[四组实拍](../.review/vfx-advection/views.png)和[数值对照](../.review/vfx-advection/report.json)。从上至下为螺旋火花、命中冲击、光柱、三层曲线拖尾，从左至右为正面、斜面、俯视。前三组运行本地生成，最后一组使用确定的模型输出回放。测试比较运行时采样数据和 WebGL 实例矩阵，并检查切换时间后能否恢复画面。[后端测试](../tests/backend/test_vfx_advection.py)实际写出并检查三种引擎包和 GLB，未在此测试中启动游戏编辑器。
