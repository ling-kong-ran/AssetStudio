# 模型管线分阶段质量审计（Stage Quality Audit）

本文对照游戏模型交付的 7 个独立阶段，梳理当前代码库的实现模块、已有检查与测试，以及完全未覆盖的缺口。材质烘焙、贴图通道生成与材质库由 `material-first` 分支负责，不在本文范围内。

| 阶段 | 当前实现模块 | 已有检查与测试 | 当前缺失（未检查 / 无法拦截） |
|---|---|---|---|
| **1. 尺度、单位、轴向与轴心** (`scale_pivots`) | `bridges/blender_deliver.py`（`_bake_world_transforms_and_normalize` 归一化最长边并落底）、`core_daemon/delivery_audit.py`（记录 `bounds` 与节点 `pivot`）、`core_daemon/engine_lods.py`（`_editor_compatible` 拒绝非平移节点变换） | `tests/backend/test_delivery_audit.py`（验证节点变换/轴心读回）、`tests/backend/test_engine_lods.py`（验证编辑器节点契约） | `delivery_audit.py` 未检查节点是否为单位缩放（非 `[1,1,1]`、负缩放、非均匀缩放或矩阵错切均被静默吞掉）；未校验米制合理范围与底面落点/Y-up 约定；未检查活动部件轴心是否落在部件/转轴附近；导出预设的引擎朝向与上轴未在重导环节核对。 |
| **2. 拓扑** (`topology`) | `core_daemon/scripts/assetstudio_topo_audit.py`（Blender 内诊断四边面比例、非流形边、边界边、零面积面、边环抖动、极点）、`bridges/blender_deliver.py`（`_mesh_stats`）、`core_daemon/delivery_audit.py`（`degenerateTriangles`）、`core_daemon/delivery_diagnostics.py`（`_check_face_orientation`） | `tests/backend/test_retopology.py`、`tests/backend/test_delivery_audit.py`（内翻面诊断与零面积统计） | `delivery_audit.py` 不检查 GLB 非流形边、开放边界边（闭合体漏洞）、重复面、内部隔断/内腔面；退化面只判 `area == 0` 漏掉极细退化/近零面积面；`blender_deliver.py` 未禁止交付网含 N-gon 且不按非流形阻断；`deliver.py` 超预算仅写 `overBudgetPct` 文本而无硬门槛校验。 |
| **3. UV** (`uv`) | `core_daemon/scripts/studio_uv.py`（Blender 切缝、拉直、密度均衡与排布）、`core_daemon/delivery_diagnostics.py`（拉伸、纹素密度 p90/p10、重叠、岛内硬边）、`core_daemon/turnaround_hires.py`（`measure_glb_texel_density`） | `tests/backend/test_delivery_audit.py`（重叠/拉伸/密度/硬边测试）、`tests/backend/test_texture_sharpness.py` | 阈值硬编码在 `delivery_diagnostics.py`，未放入 `game_budgets.json`；缺少「每面必有有效 UV」检查（无 UV 图元直接 `continue` 跳过）；未把面积畸变 `p95AreaRatio` 纳入判定；纹素密度仅查 `p90/p10 <= 8.0` 且不对照预算 `texelDensity`；完全未检查岛间距 padding（防 mip 渗色）、UV 空间利用率（packing efficiency）以及平坦可见面上的多余接缝；`deliver.py` 中 `audit_delivery` 被 `try/except` 吞掉，未在管线阻断。 |
| **4. LOD 层次细节** (`lod`) | `core_daemon/engine_lods.py`（QEM 减面生成 `lod0..lod2.glb`）、`core_daemon/lod_review.py`（448px 固定尺寸轮廓 IoU 比较）、`bridges/blender_deliver.py`（`_make_joined_lod` 使用 Blender Decimate） | `tests/backend/test_engine_lods.py`（减面、节点/材质保持、预算回读） | `lod_review.py` 仅在 `component_set_id` 路径触发且只出告警不拦截，也未按各级 LOD 目标屏幕尺寸评估轮廓差异；`blender_deliver.py` 的 Decimate 路径完全无轮廓、孔洞、UV/材质槽保真校验；两套路径均未检查「减面比例贴近目标（防减不动或过度坍缩）」以及「减面不引入新边界孔洞」。 |
| **5. 碰撞体** (`collision`) | `core_daemon/engine_lods.py`（`_hull` 为每节点生成 26-DOP 凸包写入 `colliders.json`）、`bridges/blender_deliver.py`（`_build_convex_collider` 用 `convex_hull` + `DECIMATE` 生成引擎碰撞网格） | `tests/backend/test_engine_lods.py`（仅断言非空且坐标有限） | 完全无碰撞体质量检查：未验证碰撞块是否真正凸（Blender `DECIMATE` 可能把凸包塌成凹壳或内缩）；未检查块数与单块顶点数/面数预算；未检查可见网格是否包含在碰撞体内（允许公差）；未计算溢出空体积（overshoot volume）防止凹形或 L 形资产被单一大凸包包住浪费碰撞体积。 |
| **6. 关节与活动部件** (`joints`) | `core_daemon/joints.py`（声明校验、实体布尔或表面交叉扫掠、父子链联动、单姿态图）、`core_daemon/mesh_clearance.py`、`core_daemon/rotation_clearance.py`、`core_daemon/game_asset.py`（写 `joints.json`） | `tests/backend/test_joints.py`、`tests/backend/test_engine_joints.py`、`tests/backend/test_rotation_clearance.py` | 未定量校验轴心/转轴原点是否落在部件或旋转几何轴附近（偏移很远的轴心若未碰壁会被静默放过）；未显式校验子件在最小/静止/最大位姿下相对父件的刚体跟随误差；现有姿态图 `_poses` 只画单端极限姿态，未并排展示 `min / rest / max` 三态。 |
| **7. 导出与重导** (`export`) | `bridges/blender_deliver.py`（导出 GLB / FBX / OBJ / USD / `.blend` 并调用 `_verify_reimport` 重导）、`core_daemon/deliver.py`、`core_daemon/game_bundle.py` | `tests/backend/test_deliver.py`（验证多格式导出回执） | `_verify_reimport` 只核对总三角面数（±1%）、标量最长边（±0.5%）、LOD 数量和外部 PNG 文件存在：不核对节点单位缩放与各轴尺寸/引擎朝向（旋转 90° 或带非单位缩放仍能通过）；不核对节点/网格名称；不核对材质槽数量与名称；不核对重导后材质节点里实际绑定的贴图引用数。 |

## 统一落地约定

- 所有分阶段阈值集中配置在 `core_daemon/data/game_budgets.json` 的 `stageQuality` 节，由产品检查模块 `core_daemon/stage_quality.py` 与各阶段原有模块共同读取。
- 阶段测试只用合成模型（fixtures）验证每项检查，不依赖仓库外的真实模型。
- 分阶段测试位于 `tests/backend/test_stage_<stage>.py`，对应可视化审查图位于 `$ASSET_STUDIO_STAGE_SHEETS_DIR/<stage>.jpg`，由仓库外的脚本统一重生成并输出 `summary.md`。
