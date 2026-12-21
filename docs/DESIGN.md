# Asset Studio（灵匠）— AI 驱动的游戏资产工作区架构设计文档

> **文档版本**：v1.0.0  
> **角色视角**：3D 模型大师 × 技术美术（TA） × 资深系统架构师  
> **目标仓库**：`e:/code/assest_studio`  
> **核心定位**：面向游戏研发管线的 **AI-Native 非破坏性三维与特效资产工作站** —— 支持 3D 模型生成与工业级精修、视频/文本动作合成、语义分层且逐节点逐帧可调的游戏特效生成，全链路 DAG 可追溯可回溯修改，一键直连导入 **Blender / Godot / Unity**（并平滑扩展 **Unreal Engine 5**）。

---

## 1. 行业痛点洞察与核心设计哲学

在真实游戏研发中，当前市面上的 AI 生成工具普遍卡在**“Demo 惊艳、进管线报废”**的断层上。从三个专业维度审视核心症结：

| 专业视角 | 现有 AI 资产工具的致命痛点 | 本工作区（Asset Studio）的破局方案 |
| :--- | :--- | :--- |
| **3D 模型大师** | AI 直出网格为“泥塑三角面汤”（非流形废面、关节无环形布线、对称偏移、原点与物理尺寸失控）；Albedo 贴图混入死黑环境光遮蔽（AO）与假高光；改一个护肩要毁掉全身重做。 | **语义部件切分 + 7 阶精修算子链**：流形体检归零、部件级独立重生成、关节环形引导重拓扑、稀疏雕刻增量层（Delta Layer）、智能藏缝 UV、高模烘焙与 AI 去光（Delighting）。 |
| **技术美术 (TA)** | AI 生成的“视频特效”只是扁平 MP4 像素，无透明通道、无空间景深、无法挂接武器骨骼；跨引擎导入时坐标系、法线绿通道、PBR 通道打包、骨骼重定向频繁出错。 | **五层语义特效架构 + `VFX-IR` 中间表示**：将特效拆解为刀光网格、序列帧、GPU 粒子、贴花冲击波与光源层，支持**节点图参数 + 逐帧时间轴/单帧重绘**双维精修，通过跨引擎 Uber-Shader 与桥接插件原生还原。 |
| **资深架构师** | 传统 DCC 软件操作黑盒化，AI 无法感知状态或精确操控；文件覆盖式保存导致“改了上游、下游绑骨和动作全废”。 | **Headless-First 双模态架构 + 参数化血缘 DAG**：100% 能力暴露为强类型 **MCP Tool / Action API**；采用内容寻址存储（CAS）+ 脏标记增量重算 + 空间重投射，实现每一步可追溯、可分支、可无损回改。 |

> [!IMPORTANT]
> **四大架构铁律（Design Pillars）**
> 1. **AI-First & Human-in-the-Loop 同源驱动**：界面上的每一次点击、拖拽、曲线关键帧编辑，底层全部对应一条幂等、可序列化的 `Command Action`。AI Agent 与人类美术共享同一套状态机与编辑原语。
> 2. **全链路非破坏性血缘（Git + Houdini 混合范式）**：资产不是单一覆盖的 `.glb`，而是一张由**生成节点 + 程序化算子 + 人工增量层（Manual Delta）**组成的有向无环图（DAG）。
> 3. **模型底座可插拔（Provider-Agnostic Base）**：首期通过受控持久化浏览器会话驱动 **Tripo 网页版**，统一封装在 `ModelProviderAdapter` 契约下，后续零上层改动接入 **Meshy（网页/API）、Rodin、Hunyuan3D 本地推理**。
> 4. **中间表示（Canonical IR）隔离引擎差异**：工作区内部以统一物理右手系与标准 `MeshRig-IR` / `VFX-IR` 运算，在导出边界由编译器精准映射至 Blender、Godot、Unity 及后续 UE5。

---

## 2. 总体系统架构设计

系统采用 **“本地桌面主控台 + Python/Blender Headless 几何与动作计算微内核 + 受控 Web/API 模型供应商网关 + 本地跨引擎实时桥接守护进程”** 的四层解耦架构。

```mermaid
flowchart TB
    subgraph L1["1. 交互与 AI 编排层 (UI & Agent Orchestration)"]
        UI["工作区前端 (Tauri/Electron + React + Three.js WebGPU Viewport)"]
        NodeUI["参数化管线节点编辑器 + 逐帧时间轴 (Dope Sheet & Curve Studio)"]
        MCP["对外标准 MCP Server / CLI 接口 (供外部 Coding/Art Agent 驱动)"]
        Orch["内置多智能体编排器 (Lead / 3D Craft / Motion / VFX / Visual QA Critic)"]
    end

    subgraph L2["2. 核心追溯与状态引擎 (Lineage & Storage Core)"]
        DAG["资产血缘 DAG 引擎 (Dirty Propagation / 分支管理 / 增量重算)"]
        Delta["非破坏性 Delta 合并器 (雕刻位移层 / 权重修正层 / 关键帧覆盖层)"]
        MetaDB["SQLite 血缘与元数据索引库 (项目 / 节点参数 / 审计日志)"]
        CAS["SHA-256 内容寻址对象仓库 (Mesh / Texture / Clip / Flipbook 快照)"]
    end

    subgraph L3["3. 双核心业务计算域 (Core Domain Engines)"]
        subgraph D_3D["域 A：3D 模型、精修与动作微内核"]
            PGW["ModelProviderAdapter 模型底座网关"]
            TripoWeb["Tripo 网页版受控桥接器 (Playwright Persistent Context)"]
            MeshyExt["扩展底座 (Meshy Web/API / Rodin / 本地 Hunyuan3D)"]
            GeoKernel["几何精修内核 (Blender Headless + Trimesh + QuadriFlow + Delighting)"]
            MotionKernel["绑骨与动作内核 (Auto-Rig + GVHMR 视频转动作 + 文本动作扩散 + IK 锁脚)"]
        end

        subgraph D_VFX["域 B：分层可编辑特效 (VFX) 引擎"]
            VFXPlanner["AI 特效语义拆层器 (Core / Flipbook / GPU Particle / Decal / Light)"]
            VFXGraph["节点数据流引擎 (Spawn / Init / Force / UberShader / Render)"]
            FrameStudio["逐帧精修器 (60FPS 参数曲线 + 序列帧单帧重绘/光流补帧/去黑边)"]
            VFXIR["Universal VFX-IR 编译器 & WebGPU 实时预览器"]
        end
    end

    subgraph L4["4. 跨引擎一键导入桥接层 (One-Click DCC/Engine Live Bridge)"]
        Compiler["跨引擎资产编译器 (坐标系翻转 / 单位缩放 / PBR 打包 / Shader 映射)"]
        Daemon["本地 Bridge Hub 守护进程 (WebSocket ws://127.0.0.1:19820 + 文件热投递)"]
        P_Blender["Blender 插件 (bpy Add-on)"]
        P_Godot["Godot 4.x 插件 (@tool EditorPlugin)"]
        P_Unity["Unity 插件 (UPM Package)"]
        P_UE["UE5 扩展插件 (Phase 2: Interchange + Niagara Python)"]
    end

    UI <--> DAG
    NodeUI <--> DAG
    MCP <--> Orch
    Orch <--> DAG
    DAG <--> Delta
    DAG <--> MetaDB
    DAG <--> CAS
    DAG --> PGW
    PGW --> TripoWeb
    PGW -.-> MeshyExt
    DAG --> GeoKernel
    DAG --> MotionKernel
    DAG --> VFXPlanner
    VFXPlanner --> VFXGraph
    VFXGraph <--> FrameStudio
    FrameStudio --> VFXIR
    GeoKernel --> Compiler
    MotionKernel --> Compiler
    VFXIR --> Compiler
    Compiler --> Daemon
    Daemon --> P_Blender
    Daemon --> P_Godot
    Daemon --> P_Unity
    Daemon -.-> P_UE
```

### 2.1 工程技术栈选型建议

| 模块层级 | 推荐选型 | 选型理由（兼顾 AI 驱动能力与图形管线深度） |
| :--- | :--- | :--- |
| **桌面壳与前端视口** | **Tauri 2 (或 Electron)** + **React 19** + **Three.js (WebGPU)** + **React Flow** | 支持内嵌独立持久化 WebView 面板装载 Tripo 网页版；WebGPU 满足自定义 VFX Uber-Shader、线框拓扑叠加、骨骼热力图实时渲染；React Flow 天然适配 DAG 血缘图与特效节点图。 |
| **核心调度与 MCP 网关** | **Python 3.11+ (FastAPI + FastMCP + Pydantic v2)** | Python 与 3D 几何库（`trimesh`, `open3d`）、深度学习动作/分割模型（PyTorch）、Blender `bpy` 天然同构；Pydantic Schema 可直接自动生成 MCP Tool 定义交由大模型调用。 |
| **几何烘焙与绑骨后台** | **Blender 4.2+ LTS Headless (`bpy` Worker Pool)** + **QuadriFlow / xatlas** | 无需从零造 C++ 几何底座，直接复用工业级开源的 UV 展开、高低模光线投射烘焙、四边面重拓扑、NLA 动画轨道与 FBX/glTF 导出能力。 |
| **网页底座自动化层** | **Playwright (Persistent Browser Context / CDP 附着)** | 稳定管理用户登录态 Cookie/IndexedDB，精准拦截网页端任务状态 API 与模型二进制下载流，并将网页交互封装为标准异步任务。 |
| **持久化与追溯存储** | **SQLite (WAL 模式)** + **本地 SHA-256 CAS 文件池** | 零外部数据库运维负担，单项目即一个自包含资产包目录（`.astudio/`），毫秒级快照回滚与分支克隆。 |

---

## 3. 核心模块一：3D 模型生成与工业级精细化修整

### 3.1 可插拔模型生成底座：Tripo 网页版优先实现与多供应商演进

为满足首期用 **Tripo 网页版**落地、后续平滑扩展 **Meshy / Rodin / 本地开源模型**的需求，系统定义统一的异步供应商协议 `ModelProviderAdapter`：

```python
class ModelProviderAdapter(Protocol):
    provider_id: str  # "tripo_web" | "tripo_api" | "meshy_web" | "meshy_api" | "hunyuan3d_local"

    def capabilities(self) -> ProviderCapabilities: ...
    async def generate_mesh(self, req: MeshGenRequest) -> ArtifactReceipt: ...
    async def segment_parts(self, mesh_hash: str, req: SegmentRequest) -> ArtifactReceipt: ...
    async def refine_texture(self, mesh_hash: str, req: TextureRequest) -> ArtifactReceipt: ...
    async def auto_rig_preview(self, mesh_hash: str) -> ArtifactReceipt: ...
```

#### Tripo 网页版桥接器（`TripoWebBridgeAdapter`）核心工程设计

1. **受控持久化浏览器工作区（Persistent Session Sandbox）**：
   - 应用内维护专属浏览器配置目录（`.astudio/browser_profiles/tripo`），用户首次在工作区侧边栏的 **“Tripo Studio Web 面板”** 登录自有账号后，会话持久化保存。
2. **双模式协同（AI 全自动托管 + 人工网页交互捕获）**：
   - **AI 托管模式（Agent-Driven Mode）**：当 Agent 调用 `mesh.generate(provider="tripo_web", prompt=..., ref_image=..., quad=True)` 时，适配器自动完成参考图预处理（去背居中、A-Pose/T-Pose 姿态矫正提示）、驱动页面表单提交任务、通过网络响应监听（Network Response Interceptor）捕获任务 `task_id` 进度，并在生成完成后自动触发 `.glb`/`.fbx` 下载并写入本地 CAS 仓库。
   - **人工辅助捕获模式（Human Companion Mode）**：美术可直接在内嵌的 Tripo 网页中使用其网页端交互能力（如局部涂抹、魔棒分段、风格预设），点击工作区顶栏 **「捕获至当前 DAG 节点（Ingest to Pipeline）」**（或开启下载目录自动监听），即可将该产出连同当前网页任务 URL、Prompt 快照一并纳入血缘追溯树。
3. **合规与稳健性保障**：
   - **绝不硬闯验证边界**：若检测到会话过期、套餐额度耗尽或人机安全验证，适配器立即将任务置为 `AWAITING_USER_ACTION`，自动展开前台可见的 Tripo 网页视图提示用户完成登录或确认，完成后从断点无缝恢复。
   - **选择器热更新配置（Selector Mapping JSON）**：将网页 DOM 选择器与网络路由规则解耦为独立配置文件 `providers/tripo_web.selectors.json`，应对前端改版无需重编译主程序。
4. **后续多底座无缝扩展路径**：
   - **Meshy 接入**：新增 `MeshyWebAdapter` 与 `MeshyAPIAdapter`（Meshy 在 PBR 材质重绘与风格化贴图上优势明显，甚至可编排**“Tripo 生成白模结构 -> Meshy 节点生成高精 PBR 材质”**的跨供应商混联管线！）。
   - **本地 GPU 底座接入**：通过 `ComfyUI / Local Worker Adapter` 接入本地 `Hunyuan3D-2.5`，实现零边际成本的批量白模探索与内网数据保密生产。

---

### 3.2 精细化修整管线（7 阶非破坏性游戏资产精修算子）

原始 AI 生成模型进入工作区后，经过以下 **7 个独立可调、可单步重跑、可跳过** 的精修节点转化为合格游戏资产：

```mermaid
flowchart LR
    Raw["0. 原始生成网格 (Tripo Web GLB)"] --> N1["1. 网格体检与空间规范化 (MeshNormalizeOp)"]
    N1 --> N2["2. 语义部件分割与局部重做 (SemanticPartSplitOp)"]
    N2 --> N3["3. 关节导向四边面重拓扑 (GuidedQuadRemeshOp)"]
    N3 --> N4["4. 局部雕刻/比例变形层 (MeshDeltaSculptOp)"]
    N4 --> N5["5. 智能藏缝 UV 展开 (SmartUVPackOp)"]
    N5 --> N6["6. 高低模烘焙与去光精修 (BakeAndDelightOp)"]
    N6 --> N7["7. 多档 LOD 与碰撞体生成 (LODAndColliderOp)"]
```

| 阶段算子 | 解决的核心美术问题 | 关键可调参数与 AI/人工精修能力 |
| :--- | :--- | :--- |
| **1. `MeshNormalizeOp`<br>体检与空间归零** | 悬浮碎块、内部多余面片、法线翻转、脚不沾地、尺寸混乱、T-Pose 微歪。 | 自动清理孤立连通分量（`< 0.5%` 体积阈值）、流形补洞、底面中心归零 `(0,0,0)`、物理高度标定（如标准角色 `1.75m`）、中轴面镜像对称校准。 |
| **2. `SemanticPartSplitOp`<br>语义部件拆分与局部重生成** | 护甲、头发、披风、武器粘连成一团，无法独立赋材质、做布料物理或局部返工。 | 调用 Tripo 部件分割或本地 `SAMesh/PartField`，拆分为命名子网格树（如 `Head`, `Armor_Chest`, `Weapon_Sword`, `Cape`）。**支持锁死满意部件，仅选中某一部件单独重新生成、替换或微调材质**。 |
| **3. `GuidedQuadRemeshOp`<br>关节导向重拓扑** | 纯三角面在肩、肘、膝弯曲时严重塌陷破面；面数过高拖垮帧率。 | 支持硬表面模式（保留折痕锐边 `Crease Angle`）与有机角色模式（在关节与面部自动注入**环形边流引导线 Edge-Flow Guides**），按目标预算（如 `500` ~ `30,000` 面）生成均匀四边面。 |
| **4. `MeshDeltaSculptOp`<br>非破坏性形变与精雕层** | AI 生成头身比略失调、武器刃口不够锋利、局部凹陷。 | 内置轻量笔刷（Move/Smooth/Inflate/Crease/Flatten）与晶格变形（Lattice Cage），以**稀疏空间位移场（Spatial Displacement Field）**独立存储，上游调整面数后仍可重投射保留形变意图。 |
| **5. `SmartUVPackOp`<br>智能藏缝 UV 展开** | AI 默认碎片化 UV（成百上千个碎岛），导致引擎内 MIPMap 边缘溢色且无法手绘修改。 | 按语义子部件分岛，自动将接缝规划在视觉盲区（腋下、大腿内侧、结构转折硬边），锁定统一纹素密度（Texel Density），支持 `1K / 2K / 4K` 自动留边（Padding）拼合。 |
| **6. `BakeAndDelightOp`<br>烘焙、PBR 去光与局部重绘** | 重拓扑后丢失高模细节；原始贴图带假高光与暗部死黑，进引擎受光后显得脏腻。 | 光线投射将原始高模几何与色彩烘焙至新低模 UV（生成切线空间 `Normal`、`AO`、`Curvature`）；执行 **AI Intrinsic Delighting** 剥离环境伪影，还原纯净 `Albedo / Metallic / Roughness / Emission`；支持视口**相机视角 2D 局部重绘并反投回 3D 贴图（Camera-Project Inpaint）**。 |
| **7. `LODAndColliderOp`<br>LOD 链与物理碰撞盒** | 导入游戏引擎后缺少多级减面与低开销碰撞体。 | 一键生成保边界 UV 的 `LOD0 (100%) / LOD1 (50%) / LOD2 (25%)`，并为道具生成凸包组合（VHACD Convex Hulls）或胶囊体碰撞配置。 |

---

## 4. 核心模块二：视频/文本驱动动作生成与逐帧精修系统

### 4.1 游戏级自动绑骨与蒙皮修正（`AutoRig & Skinning Engine`）

1. **标准化跨引擎骨骼配置（Canonical Skeleton Profiles）**：
   - 内置 `StandardHumanoid_52` 标准人形骨架（完美双向映射 Mixamo、Unity `Humanoid Avatar`、Godot `SkeletonProfileHumanoid` 及 UE5 `Mannequin` 骨骼命名树），同时支持四足兽类、飞行生物与纯道具骨骼模板。
   - **挂点与物理次级骨骼自动标记**：基于语义部件自动创建武器插槽（`Socket_Hand_R`, `Socket_Hand_L`, `Socket_Back`），并为 `Cape`（披风）、`Hair`（长发）、`Skirt`（裙摆）生成次级骨骼链及引擎物理弹簧参数（SpringBone Stiffness / Gravity / Damping）。
2. **游戏引擎友好的蒙皮约束与穿模自检**：
   - 采用体素热扩散（Voxel Heat Diffusion）结合测地距离计算初始权重，强制执行游戏实时渲染铁律：**每顶点最多 `4` 根骨骼权重（`Max Influences = 4`）并严格归一化**。
   - **体操极限姿态自检（Calisthenics Pose QA）**：绑骨完成后后台自动驱动角色摆出深蹲、高抬腿、T/A 互转、大幅扭腰 6 组极限测试帧，若检测到腋下或胯部拉扯破面，自动供 Visual QA Agent 或美术调用权重平滑/刚性锁死算子（例如将硬质肩甲权重 100% 锁死在单根锁骨/上臂骨上，防止盔甲像橡胶一样弯曲！）。

### 4.2 视频与文本双通道动作合成管线

```mermaid
flowchart LR
    subgraph Input["多模态动作输入源"]
        Vid["实拍/参考动作视频 (.mp4)"]
        Txt["文本动作指令 / 分段脚本"]
    end

    subgraph Synth["动作提取与生成内核"]
        V2M["视频姿态与全局轨迹重建 (GVHMR / WHAM -> SMPL-X)"]
        T2M["文本动作扩散与节奏编排 (HY-Motion / MoMask)"]
    end

    subgraph Polish["游戏级动作精修栈 (可逐层开关与逐帧编辑)"]
        Retarget["体型自适应 IK 重定向 (防手脚自穿插)"]
        FootLock["足部接触检测与地面防滑步 IK 锁死"]
        TimeWarp["游戏打击感时间曲线 (前摇/顿帧 Hit-Stop/后摇)"]
        RootLoop["Root Motion 拆离 & 首尾姿态无缝循环融合"]
        NLALayer["NLA 叠加姿态层 & 逐帧 IK/FK 关键帧钉死"]
    end

    Vid --> V2M --> Retarget
    Txt --> T2M --> Retarget
    Retarget --> FootLock --> TimeWarp --> RootLoop --> NLALayer
```

1. **视频生成动作（Video-to-Motion）**：
   - 采用世界坐标系人体运动恢复算法（如 **GVHMR / WHAM**），即使拍摄镜头本身存在推拉摇移，也能准确解算出角色在世界地面上的真实位移与 3D 关节旋转，避免传统 2D 转 3D 动作“人在空中乱飘”。
   - 支持裁剪视频指定起止时间段，并通过比例感知 IK 重定向（Scale-Aware IK Retargeting）适配二头身 Q 版角色或魁梧重装角色。
2. **文本生成动作（Text-to-Motion）**：
   - 支持**时间轴分段式自然语言编排**（例如：`[0.0s - 0.5s]: 双手持剑侧身下沉蓄力` -> `[0.5s - 0.9s]: 腾空360度旋身重劈` -> `[0.9s - 1.6s]: 单膝砸地缓冲收招`），一次生成多组随机种子变体供对比挑选，支持局部时间段重新生成（Motion In-betweening）。
3. **直击游戏痛点的动作后处理与逐帧编辑**：
   - **防滑步足部锁死（Foot-Skate Cleanup）**：自动计算左右脚跟与脚尖的触地置信度区间（Contact Track），在触地帧内通过双关节 IK 将脚底钉死在地面高度 `Y=0`，彻底消除 AI 动作常见的“太空漫步滑步感”。
   - **打击感时间曲线（Game-Feel Time-Warp）**：无需重算骨骼旋转，直接通过非线性时间重映射曲线压缩出招帧、插入 `2~5` 帧打击顿帧（Hit-Stop）、拉长收招缓冲，赋予动作强烈的游戏打击节奏。
   - **Root Motion 与循环控制**：一键切换 `In-Place`（抽离水平位移供程序逻辑控制移动）与 `Root Motion`（保留根骨骼速度曲线），并提供四元数球面插值与角速度首尾配平，一键将跑步/待机动作修成零跳变无缝循环。
   - **逐帧非破坏性编辑（NLA Additive Layer + Frame Pinning）**：生成的原始骨骼曲线作为只读 `Base Clip`；任何针对第 `k` 帧的手势调整、头部朝向修正、武器握持角度校准均记录在独立的 `Additive Override Layer` 中。即使重跑上游平滑滤波，人工精修的关键帧也不会丢失。

---

## 5. 核心模块三：分层且逐节点、逐帧可调的特效（VFX）生成系统

> [!TIP]
> **为什么游戏特效绝不能只是一个“AI 生成视频”？**  
> 在游戏引擎中，特效必须在 3D 空间内受摄像机任意角度观察、支持与武器骨骼挂点同步运动、具备正确的 HDR 辉光（Bloom）与深度软粒子混合（Soft Particles），且美术往往需要精确控制“第 8 帧刀光最亮、第 9 帧爆出 30 颗冰碴、第 14 帧烟雾开始按噪波消散”。因此，本系统将 AI 生成能力构建在**结构化的分层游戏特效中间表示（`Universal VFX-IR`）**之上。

### 5.1 标准五层语义游戏特效架构（Semantic Layered VFX）

当用户输入文本（如*“暗影雷电蓄力斩击，带紫色弧形刀光、破碎电弧序列帧、飞溅电火花与地面焦痕裂纹”*）或参考图/视频时，`VFX Agent` 自动将其规划并生成为 **5 个正交解耦、可独立开关与替换的特效图层**：

| 标准分层类型 | 视觉职责 | 底层几何载体 | AI 生成物与核心资产组成 |
| :--- | :--- | :--- | :--- |
| **Layer 1: 核心网格/条带层**<br>`Core Mesh / Ribbon Layer` | 主体能量形态（剑气刀光、激光束、能量护盾罩、龙卷风柱） | 程序化弧形网格 / 自定义低模 `.glb` / 轨迹拖尾 `Ribbon` | AI 生成参数化刀光网格 + 流动主纹理 + 法线扰动图 + Voronoï 溶解遮罩图。 |
| **Layer 2: 序列帧主视觉层**<br>`Flipbook Sprite Layer` | 具有复杂手绘/体积动态的爆点、烟雾团、闪电链、火焰翻滚 | 朝向相机的 `Billboard` 或速度拉伸面片 + UV 序列帧切分 | AI 生成高帧率时序一致序列帧图集（如 `8x8` RGBA + 独立自发光遮罩），自动执行去黑边与透明通道提纯。 |
| **Layer 3: 次级空间粒子层**<br>`GPU Particle Emitter Layer` | 提升空间体积感的飞溅火星、碎石残片、上升余烬、环绕符文 | 实例化微面片或微型 3D 碎片网格群 | AI 编排粒子发射率、爆发帧（Bursts）、初速度锥角、重力、空气阻力与 Curl Noise 湍流力场参数。 |
| **Layer 4: 冲击波与地面贴花层**<br>`Shockwave & Decal Layer` | 技能落点反馈（水平扩散气浪环、地面冰封/焦黑裂纹、法阵环） | 锁定水平面法线的 Quad 面片 / 深度投射 Decal | AI 生成极坐标放射状纹理、法阵图案与随生命周期从中心向外腐蚀消散的遮罩曲线。 |
| **Layer 5: 动态光源与游戏事件层**<br>`Light & Gameplay Cue Layer` | 照亮周围角色与地面，并与战斗逻辑联动 | 点光源 `PointLight` + 元数据事件轨道 | 随帧变化的灯光颜色/半径/强度曲线 + **角色动作命中同步帧标记（`HitFrame`）** + 震屏包络参数。 |

### 5.2 双维深度可编辑机制：每个节点、每一帧均可精准修改

每一个特效图层（Layer）同时具备 **横向空间数据流节点图（Node Graph）** 与 **纵向逐帧时间轴（Frame Timeline & Sprite Studio）** 两个编辑维度：

```mermaid
flowchart TB
    subgraph NodeDim["维度一：图层内部模块化节点图 (每个节点参数可单独修改与替换)"]
        S["1. Spawn 发射节点 (持续发射率 / 指定帧 Burst 爆发)"] --> I["2. Init 初始化节点 (生命周期 / 初始尺寸 / 发射器形状)"]
        I --> F["3. Force 动力学节点 (重力 / 阻力 / 涡流 / 湍流噪波场)"]
        F --> M["4. Uber-Shader 材质节点 (主贴图 / UV 流速 / 噪波扭曲 / 溶解阈值 / HDR 色带)"]
        M --> R["5. Render 渲染输出节点 (Additive 或 AlphaBlend / Billboard 或 Stretched 或 Mesh)"]
    end

    subgraph FrameDim["维度二：逐帧时间轴与单帧图像精修器 (精确到第 0..N 帧)"]
        T1["全局逐帧曲线与摄影表 (30/60 FPS：Dissolve, Size, HDRIntensity, Burst 逐帧关键帧)"]
        T2["Flipbook 序列帧逐帧画室 (单帧局部重绘 Inpaint / 洋葱皮对齐 / 光流插帧 / Alpha 去黑边)"]
    end

    NodeDim <--> FrameDim
```

1. **节点级精细修改（Per-Node Editing）**：
   - 美术可在节点图中双击任意节点调节参数或更换贴图/网格；AI Agent 可通过结构化路径直接寻址修改，例如：
     - `vfx.update_node(layer="sparks", node="force.turbulence", params={"frequency": 2.5, "strength": 6.0})`
     - `vfx.replace_texture(layer="slash_core", slot="dissolve_mask", generator="procedural_voronoi", scale=8.0)`
2. **逐帧参数曲线与摄影表修改（Per-Frame Parameter Keyframing）**：
   - 时间轴以**整数帧（Frame Index，默认 `60 FPS` 可切 `30 FPS`）**为最小刻度单位。
   - 任何节点的动态属性（如刀光网格在第 `6` 帧出现、第 `8` 帧 `UVOffset.x = 0.0 -> 1.0` 扫过、第 `10~18` 帧 `DissolveThreshold` 从 `0.1` 非线性递增至 `1.0` 化为碎光消散）均在逐帧摄影表（Dope Sheet）中直观呈现，支持逐帧步进预览、单帧数值覆写与贝塞尔切线调节。
3. **Flipbook 序列帧单帧画室（Per-Frame Sprite Sheet Studio）**：
   - 针对序列帧层，系统在底层维护未拼合的独立帧序列数组 `[frame_000.png, frame_001.png, ..., frame_031.png]`，拼合图集（Sprite Atlas）仅作为编译产物自动生成：
     - **单帧替换与 AI 局部重绘**：若第 `11` 帧烟雾边缘穿帮或形状不佳，可单独选中 `Frame 11`，开启前后帧半透明洋葱皮（Onion Skin），使用画笔擦除或调用参考前后帧上下文的 `Temporal-Consistent Inpaint` 重绘该单帧。
     - **节奏抽帧与光流补帧（RIFE Optical Flow）**：支持在爆发段抽帧加速、在消散尾韵段自动光流插帧慢放。
     - **去黑边与通道净化**：内置逐帧色彩反推 Alpha 算法（Unmultiply Black Background）与边缘像素膨胀（Alpha Dilation），杜绝导入引擎后出现灰黑脏边。
4. **角色动作 × 特效帧级联动（Character-VFX Sync Preview）**：
   - 工作区视口支持将第 4 章生成的**带动作角色**直接载入作为参考舞台：将特效根组挂载至角色的 `Socket_Hand_R` 或武器刀刃轨迹上，拖动同一根逐帧时间轴，实时校验角色挥砍第 `N` 帧与刀光弧度、爆点帧是否严丝合缝！

---

## 6. 全链路可追溯与非破坏性修改引擎（Traceability & Lineage Engine）

为彻底兑现**“每一步都可以追溯与修改”**，系统摒弃传统软件脆弱的线性内存 `Undo/Redo` 栈，构建基于 **持久化参数有向无环图（Parametric Asset Lineage DAG）+ 内容寻址存储（CAS）** 的血缘内核。

### 6.1 资产血缘节点数据模型

工作区中的每一次生成、精修算子调用、动作重定向、特效层编辑甚至人工笔刷微调，都固化为一个不可变历史快照与可变参数配方的组合节点：

```json
{
  "node_id": "node_04_quad_remesh",
  "asset_domain": "mesh_3d",
  "op_type": "mesh.guided_quad_remesh",
  "parent_nodes": ["node_03_part_split"],
  "params": {
    "target_faces": 12000,
    "preserve_hard_edges": true,
    "crease_angle_deg": 38.0,
    "joint_loop_guides": "humanoid_standard"
  },
  "manual_delta_layer": {
    "delta_type": "sparse_sculpt_field",
    "cas_sha256": "e3b0c44298fc1c149afbf4c8996fb924..."
  },
  "provenance": {
    "triggered_by": "agent:3d_craft_v1",
    "prompt_or_reason": "降低手游主角面数至 1.2 万面并加密肩肘环形布线",
    "timestamp": "2026-12-02T00:20:00+08:00"
  },
  "output_artifacts": {
    "mesh_glb": "sha256:9f86d081884c7d659a2feaa0c55ad015...",
    "diagnostic_sheet_png": "sha256:4b227777d4dd1fc61c6f884f48641d02..."
  },
  "status": "VALID"
}
```

### 6.2 上游回改后的增量重算与手工心血保护机制

当用户或 AI 回退到上游某一步修改参数（例如：在已经绑好骨、做好动作、调好材质后，回到第 3 步把角色面数从 `15,000` 改为 `6,000`，或者单独重生成了头盔部件）时，系统如何保证下游工作不作废？

```mermaid
sequenceDiagram
    participant UserOrAI as 用户 / AI Agent
    participant DAG as 血缘 DAG 调度器
    participant Geo as 几何/烘焙内核
    participant Rig as 绑骨与动作重投射器
    participant Bridge as 引擎桥接器

    UserOrAI->>DAG: 修改上游 Node_3 (重拓扑目标面数 15k -> 6k)
    DAG->>DAG: 保留旧分支快照 v1，标记下游 Node_4..Node_8 为 DIRTY
    DAG->>Geo: 重算 Node_3 (6k 新拓扑) + 空间重投射合并 Node_4 雕刻位移场
    Geo-->>DAG: 产出新网格 + 自动重展 UV (Node_5) + 从高模重烘焙贴图 (Node_6)
    DAG->>Rig: 触发空间 BVH 表面权重迁移 (将旧网格人工修好的蒙皮权重投射至 6k 新网格)
    Note over Rig: 骨骼层级树命名未变，所有已调好的视频/文本动作与逐帧 IK 层 100% 免重做直接复用！
    Rig-->>DAG: 全部节点恢复 VALID，写入 CAS 新快照 v2
    DAG->>Bridge: 推送增量热更新包 (保持引擎内原 AssetUUID 不变)
```

- **三种核心回溯与演化操作**：
  1. **参数回改与级联增量重算（Parametric Replay）**：仅重跑受脏标记影响的子图路径，未受影响的并行分支（如动作轨道、其它独立语义子部件、其它 VFX 图层）直接命中 CAS 缓存秒级复用。
  2. **Git 式多分支实验与同屏对比（Branch & Sync Turntable Diff）**：可在任意节点一键 `Fork Branch`（如 `branch/pc-highpoly` 与 `branch/mobile-lowpoly`，或 `vfx/ice-slash` 与 `vfx/fire-slash`），在双视口中锁定相机角度与帧号进行同屏像素级比对。
  3. **节点旁路与直通测试（Bypass / Mute Node）**：随时暂时静音某个精修算子或某个 VFX 图层/力场节点，实时观察该步骤对最终资产的具体贡献。

---

## 7. AI 驱动架构设计：让 AI 真正主控资产生产（Agent-Native Protocol）

要让本应用真正“可以交由 AI 驱动”，绝不能只做一个给人类点的界面再外挂聊天框，而必须践行 **“Headless Action Protocol + 视觉多模态自检闭环（Render-Critique-Act）”**。

### 7.1 全域工具化暴露（MCP Tool Matrix）

工作区内置标准 **Model Context Protocol (MCP) Server**，无论是应用内置编排 Agent，还是外部接入的 Antigravity / Claude Code / Cursor Agent，均可通过如下正交工具族驱动全部功能：

| 工具命名空间 | 代表性原子 Tool API | 作用说明 |
| :--- | :--- | :--- |
| **`project & dag.*`** | `dag.inspect_graph()`, `dag.checkout_node()`, `dag.branch()`, `dag.update_node_params()`, `dag.diff_nodes()` | 查询完整资产血缘树、回溯历史任意节点、修改任意历史步骤参数并触发增量重算。 |
| **`provider.mesh.*`** | `provider.list()`, `provider.tripo_web.generate()`, `provider.tripo_web.segment()`, `provider.switch()` | 调度 Tripo 网页版或后续接入的 Meshy/本地模型生成基础网格、分段与重贴图。 |
| **`mesh.refine.*`** | `mesh.normalize()`, `mesh.part_regenerate()`, `mesh.quad_remesh()`, `mesh.uv_pack()`, `mesh.bake_delight()`, `mesh.build_lods()` | 执行 7 阶网格精修算子，支持传入部件掩码仅对指定子网格生效。 |
| **`motion.*`** | `motion.auto_rig()`, `motion.from_video()`, `motion.from_text()`, `motion.lock_feet()`, `motion.time_warp()`, `motion.set_keyframe_pin()` | 自动绑骨、视频/文本动作合成、防滑步地面锁死、打击感节奏变形与指定帧姿态覆写。 |
| **`vfx.*`** | `vfx.plan_layers()`, `vfx.edit_layer_node()`, `vfx.set_frame_key()`, `vfx.inpaint_flipbook_frame()`, `vfx.bind_to_socket()` | 创建分层特效、修改任意节点属性、精确覆写第 `N` 帧曲线值或重绘单张序列帧、挂接角色骨骼插槽。 |
| **`viewport.qa.*`** | `viewport.render_contact_sheet()`, `viewport.render_motion_strip()`, `viewport.render_vfx_frames()`, `viewport.inspect_stats()` | **AI 的“眼睛”**：一键渲染八方向白模线框图、棋盘格 UV 图、动作序列连拍长图、特效逐帧网格检视图，并返回面数/骨骼数/DrawCall 统计指标。 |
| **`bridge.export.*`** | `bridge.list_targets()`, `bridge.push_asset(target="godot"\|"unity"\|"blender")`, `bridge.pack_bundle()` | 一键将校验通过的模型、动作、分层特效直连推送至正在运行的目标游戏引擎并原位刷新。 |

### 7.2 视觉闭环自检工作流（Visual Render-Critique-Act Loop）

AI 大师之所以不会把残次品直接丢给用户，是因为编排层强制内置了 **“生成/修改 -> Headless 诊断渲染 -> 多模态视觉挑刺 -> 靶向回调算子”** 的自治闭环：
1. **几何与拓扑审查**：调用 `viewport.render_contact_sheet(mode="clay_wireframe_8view")`，检查是否存在悬浮残块、对称歪斜、关节三角面挤压。
2. **动作物理合理性审查**：调用 `viewport.render_motion_strip(frames=12, show_ground_grid=True, show_foot_trails=True)`，一眼识别脚底穿透地面 `Y<0` 或滑步漂移，自动调整 `motion.lock_feet` 阈值。
3. **特效逐帧连贯性审查**：调用 `viewport.render_vfx_frames(start=0, end=30, step=2, bg="checkerboard_dark")`，逐帧检查 Alpha 边缘是否有黑框、爆发帧亮度是否过曝截断、消散尾帧是否生硬突兀，发现第 `14` 帧瑕疵则精准调用 `vfx.set_frame_key` 或 `vfx.inpaint_flipbook_frame(frame=14)`。

---

## 8. 跨引擎一键导入与原位热更新桥接系统（Blender / Godot / Unity -> UE5）

### 8.1 跨引擎底层标准自动转换矩阵

工作区内部统一采用 **右手坐标系、`+Y` 向上、`-Z` 向前、`1 Unit = 1 Meter`、OpenGL 切线法线（`+Y` 绿通道向上）、标准线性 PBR 独立贴图** 存储，在导出编译器（`Asset Compiler`）中按目标引擎自动完成无损转换：

| 维度 | Workspace 内部基准 | Blender 4.x | Godot 4.x | Unity (URP / HDRP) | Unreal Engine 5 (Phase 2 扩展) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **坐标系手性与轴向** | 右手系，`+Y` Up, `-Z` Fwd | 右手系，`+Z` Up, `-Y` Fwd | 右手系，`+Y` Up, `-Z` Fwd | **左手系**，`+Y` Up, `+Z` Fwd | **左手系**，`+Z` Up, `+X` Fwd |
| **长度单位比例** | `1.0 = 1m` | `1.0 = 1m` | `1.0 = 1m` | `1.0 = 1m` | **`1.0 = 1cm`（自动 `×100` 缩放）** |
| **法线贴图绿通道** | OpenGL (`+Y`) | OpenGL (`+Y`) | OpenGL (`+Y`) | OpenGL (`+Y`) | **DirectX (`-Y`，自动翻转 G 通道）** |
| **PBR 通道打包** | 分离无损通道 | Principled BSDF 独立/ORM | `ORM` 打包贴图 (`R:AO, G:Rough, B:Metal`) | **MaskMap** (`R:Metal, G:AO, A:1-Rough` Smoothness) | `ORM` 打包贴图 (`R:AO, G:Rough, B:Metal`) |
| **骨骼与动画规范** | `StandardHumanoid_52` | Armature + **NLA Action Tracks** | `Skeleton3D` + **`BoneMap` (`SkeletonProfileHumanoid`)** + `AnimationLibrary` | `.fbx`/`.glb` + **`HumanDescription` Avatar** + `AnimationClip` | `USkeletalMesh` + `IKRig` + `UAnimSequence` |
| **分层特效原生落地载体** | `Universal VFX-IR` | Collection + **Geometry Nodes** + Eevee/Cycles Shader Nodes | `.tscn` 多层 **`GPUParticles3D`** + `.gdshader` + `AnimationPlayer` 逐帧轨道 | `.prefab` 多层 **`ParticleSystem` (Shuriken)** + **URP ShaderGraph** + `AnimationClip` | **`UNiagaraSystem`**（模块化 Emitter 合成）+ `UMaterialInstanceConstant` |

### 8.2 本地实时桥接协议与“原位无损热重载”设计

1. **零配置自动发现通信（Local Bridge Hub）**：
   - Asset Studio 启动本地轻量 WebSocket 服务 `ws://127.0.0.1:19820/bridge`。
   - Blender、Godot、Unity 编辑器启用对应轻量插件后自动注册在线心跳（显示在工作区右上角：`🟢 Blender 4.3` | `🟢 Godot 4.3` | `🟢 Unity 6000.0`）。
2. **标准资产投递包（`AssetBundle Manifest`）**：
   - 点击 **「一键导入到 Godot / Unity / Blender」**（或 Agent 调用 `bridge.push_asset`），编译器在目标工程指定资产目录（如 Unity 的 `Assets/AssetStudio/<AssetSlug>/` 或 Godot 的 `res://addons_assets/<AssetSlug>/`）生成确定性结构包与 `asset.manifest.json`。
3. **确定性 `AssetUUID` 保障原位热更新（In-Place Hot Reload）**：
   - 每个资产及子轨道拥有固定 `asset_uuid`。当美术在 Asset Studio 里回改了模型面数、重修了跑步动作第 10 帧、或微调了特效火花数量后再次点击同步：
   - **Unity 插件**保留原有 `.meta` GUID 不变，仅刷新网格/动画/Prefab 内部组件属性；
   - **Godot 插件**保留原有 `.import` 与 `uid://` 引用不变，直接更新 `.tscn` 场景树与材质资源；
   - **Blender 插件**通过自定义 Custom Property `astudio_uuid` 定位已有 Object/Armature，替换 Mesh DataBlock 与 Action 数据而不丢失场景摆放位置！

### 8.3 四大端侧轻量插件落地细则

- **Blender Bridge (`addons/blender_astudio_bridge`)**：
  - 基于 `bpy.app.timers` 异步消费导入队列；自动组装 `Principled BSDF` 节点树、设置色彩空间（Normal/ORM 自动设为 `Non-Color`）；多段动作自动压入 `NLA Tracks`；根据 `VFX-IR` 实例化预置的 `Geometry Nodes` 粒子发射器节点组与包含溶解/UV 流动节点的 `Shader NodeGroup`，并将逐帧参数写入 Blender `fcurves` 关键帧。
- **Godot 4.x Bridge (`addons/godot_astudio_bridge`)**：
  - `@tool extends EditorPlugin`；针对角色模型自动挂载自定义导入后处理脚本，创建关联 `SkeletonProfileHumanoid` 的 `BoneMap` 并标记循环帧与 Root Motion Bone；针对 `VFX-IR` 自动构建根节点为 `Node3D` 的 `.tscn` 预制体，每层生成子节点 `GPUParticles3D`（转换 `CurveTexture` 尺寸曲线、`GradientTexture1D` HDR 颜色渐变）及绑定内置通用 `astudio_vfx_uber.gdshader` 的网格层，逐帧精确属性由同级 `AnimationPlayer` 驱动。
- **Unity Bridge (`packages/com.assetstudio.bridge`)**：
  - 标准 UPM 包（通过 Git URL 或本地路径一键安装）；利用 `AssetPostprocessor` 自动完成 `ModelImporterAnimationType.Human` 骨骼映射、贴图 `sRGB` 开关与法线类型标记；内置适配 Built-in 与 URP（及 HDRP 变体）的 `AStudio_VFX_Uber.shadergraph`（涵盖软粒子深度淡出、Flipbook 插值、双噪波 UV 扰动、Voronoï 硬/软边溶解、顶点膨胀），由 `VFXPrefabBuilder` 根据 `VFX-IR` 自动生成完整多层粒子 Prefab 与逐帧 `AnimationClip`。
- **Unreal Engine 5 扩展预留架构 (Phase 2)**：
  - 无需修改工作区上游任何代码！仅需在 `Asset Compiler` 中开启 `target="ue5"`（执行左手系 `+Z Up/+X Fwd` 矩阵变换、`×100` 厘米缩放、法线绿通道翻转），并在 UE5 侧通过 `PythonScriptPlugin` + `Interchange` 导入骨架网格体，调用 UE5 `Niagara Python/C++ Editor API` 基于预置的 5 类标准 `UNiagaraEmitter` 资产模板注入 `VFX-IR` 曲线与动态材质实例即可完成扩展。

---

## 9. 工程目录规划与分阶段研发路线图

### 9.1 推荐仓库目录结构（面向 `e:\code\assest_studio`）

```text
e:\code\assest_studio/
├── apps/
│   ├── desktop/                    # Tauri/Electron + React + Three.js WebGPU 主工作区前端
│   │   ├── src/components/
│   │   │   ├── viewport/           # 3D/VFX 实时视口、线框/UV/骨骼检视、双分支同步转台
│   │   │   ├── pipeline-dag/       # 资产血缘节点图编辑器 (追溯/分支/脏状态可视化)
│   │   │   ├── vfx-studio/         # 分层特效节点编辑器 + 60FPS 逐帧曲线摄影表 + 序列帧单帧画室
│   │   │   ├── motion-timeline/    # 视频/文本动作轨道 + 足部触地锁死条 + NLA 姿态覆盖层
│   │   │   └── provider-webview/   # Tripo/Meshy 受控内嵌网页操作与捕获面板
│   └── core-daemon/                # Python FastAPI + FastMCP 核心守护进程与编排引擎
│       ├── dag_engine/             # 参数化 DAG 调度、CAS 存储、Delta 合并与增量重算
│       ├── mcp_compact/            # MCP：外部 Agent 只得到各工坊输入框入口（workflow），工坊工具只给应用启动的 Agent
│       ├── agents/                 # 内置多角色 Agent 与 VLM 视觉质检闭环逻辑
│       ├── providers/              # ModelProviderAdapter 抽象层
│       │   ├── tripo_web/          # Tripo 网页版 Playwright 受控会话桥接与选择器配置
│       │   ├── meshy/              # Meshy Web/API 扩展适配器预留
│       │   └── local_comfy/        # 本地开源 3D/贴图/动作推理适配器预留
│       ├── kernels/
│       │   ├── mesh_refine/        # 7 阶网格精修算子 + Blender Headless Worker 脚本池
│       │   ├── rig_motion/         # Auto-Rig、GVHMR 视频动作提取、文本动作、IK 防滑步
│       │   └── vfx_engine/         # 语义拆层、VFX-IR 节点模型、序列帧光流与单帧重绘
│       └── bridge_hub/             # 跨引擎资产编译器 (坐标系/PBR/Shader) + WebSocket 服务
├── bridges/                        # 四大引擎端轻量接收与原位热重载插件
│   ├── blender-addon/              # asset_studio_blender_bridge (Python bpy)
│   ├── godot-plugin/               # addons/asset_studio_bridge (GDScript @tool + .gdshader)
│   ├── unity-package/              # com.assetstudio.bridge (C# UPM + URP ShaderGraph)
│   └── unreal-plugin/              # Phase 2: AssetStudioUEBridge (Python + Niagara Templates)
├── schemas/                        # 跨语言单一事实源契约 (JSON Schema)
│   ├── lineage-dag.schema.json     # 血缘节点与追溯元数据协议
│   ├── mesh-rig-ir.schema.json     # 标准网格、材质、骨骼与动作中间表示
│   ├── vfx-ir.schema.json          # 跨引擎分层特效与逐帧参数中间表示
│   └── bridge-manifest.schema.json # 引擎直连热投递清单协议
└── docs/
    └── DESIGN.md                   # 本架构设计文档
```

### 9.2 四阶段敏捷落地路线图（Phased Roadmap）

| 阶段 | 里程碑目标 | 核心交付物与验收标准 |
| :--- | :--- | :--- |
| **Phase 1：底座贯通与模型精修闭环 (MVP)** | **打通 Tripo 网页版 -> 精修 -> DAG 追溯 -> 三引擎静态/PBR 模型一键导入** | 1. 完成 CAS + SQLite 血缘 DAG 内核与基础 MCP Server；<br>2. 实现 `TripoWebBridgeAdapter`（持久化登录态、自动投递生成与产物捕获）；<br>3. 落地网格归零、部件切分、四边面重拓扑、UV 与烘焙去光算子；<br>4. 打通 Blender / Godot / Unity 静态与分部件 PBR 模型一键直连热重载。 |
| **Phase 2：自动绑骨与视频/文本动作工坊** | **赋予角色高质量、无滑步、逐帧可修的游戏动作** | 1. 落地 `StandardHumanoid_52` 自动绑骨、4 骨骼权重裁剪与穿模自检；<br>2. 集成视频转动作（GVHMR + IK 重定向）与文本生成动作双通道；<br>3. 实现足部地面 IK 锁死、打击感 Time-Warp、Root Motion 提取与 NLA 逐帧覆盖层；<br>4. Blender NLA / Godot `BoneMap` / Unity `Humanoid Avatar` 一键带动作直连。 |
| **Phase 3：分层逐帧特效引擎与角色联动** | **实现五层可编辑 VFX 生成、逐节点/逐帧修改与跨引擎原生粒子还原** | 1. 定义 `VFX-IR` 契约与 WebGPU 视口实时 Uber-Shader 渲染器；<br>2. 上线五层特效 AI 拆解生成、节点图编辑器、60FPS 逐帧曲线摄影表与 Flipbook 单帧重绘画室；<br>3. 支持角色骨骼挂点与动作命中帧同屏联动预览；<br>4. 完成 Blender Geometry Nodes、Godot `GPUParticles3D`、Unity Shuriken/URP 特效一键原生编译导入。 |
| **Phase 4：多供应商矩阵与 UE5 工业扩展** | **生态横向扩展与大型商业项目管线深化** | 1. 接入 `Meshy`（网页/API）、`Rodin` 与本地 `Hunyuan3D` 混联工作流；<br>2. 交付 **Unreal Engine 5** 桥接插件（`Interchange` 网格骨架动画 + `Niagara` 模块化粒子自动组装）；<br>3. 完善多智能体全自动批产模式（输入一份技能/怪物设定表，夜间自动批量生产并通过视觉质检入库）。 |

### 9.3 关键工程风险与预案

1. **第三方网页端 DOM 改版风险（如 Tripo / Meshy 网页更新）**：
   - *应对*：优先监听底层 XHR/Fetch JSON 任务响应流与下载二进制流而非重度耦合脆弱 CSS 类名；将页面操作步骤抽象为可热加载的声明式 `Selector & Action Map`；同时预留官方 API Key 适配器实现无缝降级切换。
2. **跨引擎特效 100% 像素级一致性的边界问题**：
   - *应对*：不盲目模拟各引擎独有的黑盒物理模块，而是收敛定义**“85% 高频黄金交集（`VFX-IR Core Profile`）”**，并由我们在 Blender、Godot、Unity、UE5 四端亲自提供数学公式完全对齐的 **官方标准 `AStudio_VFX_UberShader`**（统一溶解曲线、软粒子公式、UV 扰动与 HDR 色带采样逻辑），从根源上保证跨端视觉一致。
3. **本地显存（VRAM）峰值竞争问题**：
   - *应对*：`core-daemon` 内置显存感知任务队列（VRAM Lease Scheduler），本地深度学习模型（如视频姿态提取、AI 去光、光流插帧）采用按需加载与空闲卸载（Lazy Load & Offload），与前端 WebGPU 视口及正在运行的 Unity/Godot 编辑器和平共处。
