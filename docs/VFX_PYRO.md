# 将已解算的 Pyro 缓存烘焙为工坊体积素材

[导入脚本](../scripts/import_vfx_pyro.py)分两步运行。素材机先用 [Houdini 的 hython](https://www.sidefx.com/docs/houdini/hom/commandline.html#hython) 和 NumPy 采样，得到 NPZ。项目机用 Python、NumPy、SciPy 和 Pillow 将 NPZ 打包为 PNG。两步都只写新文件。客户端仍由[体积渲染器](../src/vfxVolume.ts)读取原路径下的 PNG，无需 Houdini、缓存文件或 NPZ。

| 素材 | 用途 | 每帧 X × Y × Z | 输入帧数 | 输出 RGB8 PNG |
| --- | --- | --- | --- | --- |
| `rise` | 循环篝火、烟柱和地雾 | 64 × 96 × 64 | 32，另可加 2 至 31 帧过渡 | 4096 × 3072 |
| `blast` | 单次爆燃 | 64 × 64 × 64 | 32 | 4096 × 2048 |

## 采样缓存

准备逐帧写出的 `.vdb` 或 `.bgeo.sc`，将打包几何解开。每帧需各有一个名为 `temperature` 和 `density` 的浮点标量体积，背景为零。可用 `--heat-field flame` 或 `--density-field smoke` 指定其他 primitive 的 `name`。热度和烟密度都应在序列中出现，避免替换后共享图集的火焰层或烟层消失。

1. 把源对象的变换烘进缓存，确保所有帧采用相同的 Y 向上坐标系。脚本用 [hou.Geometry.loadFromFile](https://www.sidefx.com/docs/houdini/hom/hou/Geometry.html#loadFromFile) 读取几何，不加载 HIP 场景或对象层级。
2. 在缓存坐标中确定覆盖整段动画的固定包围盒。按 `xmin ymin zmin xmax ymax zmax` 传给 `--bounds`。每个轴上限须大于下限。底部留出约 2 层体素，两侧各约 7 层，顶部约 14 层，供边缘淡出。采样调用 [hou.VDB.sample](https://www.sidefx.com/docs/houdini/hom/hou/VDB.html#sample) 或 [hou.Volume.sample](https://www.sidefx.com/docs/houdini/hom/hou/Volume.html#sample)，即使稀疏网格逐帧缩放，目标体素中心也保持固定。
3. 在项目根目录运行下例，按素材调整路径和范围。文件名使用 Python 的 `{frame:04d}` 占位符。第一例读取第 101 到 141 帧，第二例读取第 1、3、5 直到 63 帧。缺帧会中止。

```powershell
hython scripts/import_vfx_pyro.py extract rise 'D:/cache/fire.{frame:04d}.vdb' .review/pyro/rise.npz --start 101 --bounds -2 0 -2 2 6 2 --overlap 9
hython scripts/import_vfx_pyro.py extract blast 'D:/cache/burst.{frame:04d}.bgeo.sc' .review/pyro/blast.npz --step 2 --bounds -2 0 -2 2 4 2
```

## 打包为 32 帧

采样结束后会打印两个场的峰值。根据实际范围设置全序列统一的 `--heat-max` 和 `--density-max`，默认均为 1。每个值除以对应上限，裁到 0 至 1 后在边缘淡出。若亮区大面积饱和，可提高上限并另存新图。以下数值仅供示例。以下命令中的 `python` 指项目虚拟环境的解释器，在 Windows 上可直接用 `.\.venv\Scripts\python.exe`。

```powershell
python scripts/import_vfx_pyro.py pack rise .review/pyro/rise.npz .review/pyro/rise.png --overlap 9 --heat-max 4 --density-max 1.2
python scripts/import_vfx_pyro.py pack blast .review/pyro/blast.npz .review/pyro/blast.png --heat-max 6 --density-max 2
```

升腾场可从预热后的连续缓存多取几帧。两步传入相同的 `--overlap N`，脚本将额外的 N 帧与开头的 N 帧平滑混合，输出第 0 帧紧接第 31 帧。已有无缝循环时两步都省略该参数。爆燃场按时间单向播放。

### 用普通 Python 验证坐标

其他工具也可直接写 NPZ。必填数组为浮点 `temperature`、`density`，形状均为 `(32 + N, 64, H, 64)`，轴序为帧、Z、Y、X，H 为表中 Y 尺寸。另存六个有限数值的 `bounds`。可选的 `frames` 是等间隔、递增的有符号整数帧号。第 i 个体素中心位于该轴的 `min + (i + 0.5) × (max − min) / size`。打包时数组必须已在上述网格上对齐。

以下 PowerShell 命令在临时目录生成一个向 +Y 移动的测试体。无需安装 Houdini。

```powershell
$stage = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
@'
from pathlib import Path
import sys
import numpy as np
z, y, x = np.ogrid[:64, :64, :64]
heat, density = np.empty((2, 32, 64, 64, 64), dtype="f")
for i in range(32):
    r2 = (x-17)**2 + (y-14-i)**2 + (z-41)**2
    heat[i] = np.exp(-r2 / 27)
    density[i] = np.exp(-r2 / 88)
np.savez(Path(sys.argv[1]) / "sample.npz", temperature=heat, density=density, bounds=[-2,0,-2,2,4,2])
'@ | python - $stage.FullName
python scripts/import_vfx_pyro.py pack blast "$stage/sample.npz" "$stage/blast.png"
python -m pytest -q tests/backend/test_vfx_pyro.py tests/backend/test_vfx_volume.py
```

[现有编码器](../scripts/build_vfx_volume.py)将热度、烟密度、主光透射率写入 R、G、B。体素 `(x,y,z)` 在第 f 帧的像素是 `(64 × z + x, H × f + y)`，原点在 PNG 左上角。首行对应物理底部，无需上下翻转。示例热点首帧在 `(2641, 14)`，末帧在 `(2641, 2029)`，两处 R、G 均为 255。

## 验收和替换

1. 首次接入真实缓存时，在 Houdini 里选一个偏离中心的热区，按上述公式核对 NPZ 的索引和 PNG 的亮区。使用 `--overlap` 时选中间的未混合帧。检查六个外表面的 RGB 都为零。自动测试用模拟的 HOM 接口核对采样，用合成数组实际编码两种 PNG，真实缓存读取仍需在 Houdini 素材机验证。
2. 备份现有素材，确认后仅把对应的 PNG 复制到 `public/vfx/volume/rise.png` 或 `public/vfx/volume/blast.png`。这是全项目共享的体积素材。保持原像素数据，避免调色、压缩成有损格式或缩放。
3. 重新加载工坊，按[空间特效验收流程](VFX_SPATIAL.md)检查侧视、循环接缝、底部截断和烟层遮光。再运行上面的测试命令。原素材测试还约束了运动、时间和光照分布，替换后应检查这些差异。发布前重新构建客户端，回退时恢复备份。
