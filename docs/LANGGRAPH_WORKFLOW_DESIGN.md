# AssetStudio 通用工作流底座（LangGraph）与 3D 建模管线重构详细设计文档

> 2026-12-17 更新：节点细化到 27 个并写入断电实测；新增第四章「无人托管与人工确认」、第五章「手工微调」；建模方式改由 Agent 决定。界面样式见 [UI demo](design/workflow/index.html)。

> [!IMPORTANT]
> **核心目标**：以 **LangGraph** 作为 AssetStudio 全工坊统一的**有状态、可循环、可断点续跑、支持多通道人工干预（HITL）**的工作流编排底座，首先完成 **3D 建模管线**的重构（27 个可单独恢复的节点，默认无人托管，配一套不懂美术也能用的手工微调），并让后续的**特效（VFX）、动作（Motion）、音效（SFX）、UI 矢量、导演台（Scene）**零重写直接复用同一套运行时、审批总线与前端组件。

---

## 一、现状痛点与重构核心思想

### 1.1 当前架构的 5 个核心痛点
1. **单次长会话脆弱**：一个 3D 建模任务让外部本机 CLI（`agy` / Claude Code / Codex）单会话连续跑 100–150 步；一旦遇到 3 分钟 MCP 超时、服务热重载或某一步走歪，状态散落在多个目录（`agent_model_jobs/` + `single_assets/` + `component_sets/`），难以从中间某一步精确回退。
2. **缺少结构化人工卡点**：审美与结构决断（四视图对不对、高模像不像、哪件该走 Tripo 哪件该走 Blender）没有标准化的 `挂起 → 审阅 → 批注打回/通过` 机制，往往一路跑完 15 分钟才发现第一步就画歪了。
3. **长耗时任务无法离线异步协作**：建模动辄 5–15 分钟，用户切出窗口或离开电脑后，不知道何时卡在人工确认或登录/验证码，需要通过应用内浮层、系统桌面通知或标准 Webhook 及时提醒并支持快速恢复。
4. **断电等于重来**：主流程是一次长 CLI 会话，后端重启后任务直接标为失败，时间和 token 全部白花。只有拆件并行分支能续跑，而且没做完的组件要整件重来；Tripo 的任务号虽然存了，但没有代码凭它取回结果。现有的「重试」（`retry_job`）也是用同一张参考图从头再跑一遍，不是接着做。
5. **3D 与其他工坊两套割裂状态模型**：3D 用 `agent_model_jobs` + `single_asset`，其他工坊用 `agent_turns`，重试、进度、日志、人工审批无法统一沉淀。

### 1.2 核心设计原则（为什么用 LangGraph + 怎么用）
- **LangGraph 做「外层总控状态机」，而非取代本机 CLI**：
  - AssetStudio 最大的产品优势是复用用户本机已登录的 `agy` / Claude Code / Codex + MCP，以及本机 Blender + 桌面端 Tripo/Meshy。
  - 因此我们**只引入轻量级的 `langgraph` + `langgraph-checkpoint-sqlite`**（不引入臃肿的 `langchain` 全家桶），用 LangGraph 托管**图拓扑、状态持久化（SQLite Checkpointer）、条件打回循环、`interrupt()` 人工挂起与时间旅行回退**；并行组件各用一个独立子运行，不用 `Send`（原因见 3.5）；
  - 每个图节点内部按需调用：
    - **确定性 Python/Blender 工具**（UV、烘焙、重拓扑、LOD、碰撞体、体检、引擎打包）—— 0 Token 消耗、毫秒/秒级确定性执行；
    - **短焦本机 CLI 子任务**（每次只干 1 件事，例如“只做拆件规划”或“只精修 Turret 组件”，10–25 步内结束，上下文极干净）；
    - **桌面端 `provider_browser`（Tripo / Meshy）**：作为 Agent 可选的建模方式之一，用不用由 Agent 按件决定（见 3.6）。
- **底座全工坊通用**：状态机运行时、事件流（SSE）、`Interrupt` 协议、多通道通知总线（HITL Channel Bus）、前端 `<WorkflowBar>` 与 `<InterruptDrawer>` 全部做成**领域无关的公共层**；每个工坊只需注册一个 `WorkflowDefinition`（Graph + State Schema + Nodes）。

---

## 二、整体分层架构（通用底座 + 领域工作流）

```mermaid
flowchart TD
    subgraph UI["前端通用工作流层 (React + ui.css)"]
        U_STEP["WorkflowStepper\n顶部轻量阶段进度与时间旅行回退"]
        U_INT["InterruptOverlay / StageApprovalBar\n通用人工审批浮层与视口原地审阅"]
        U_LOG["WorkflowLiveFeed\n底部流式节点日志与单节点重试"]
        U_TOUCH["TouchUpStage\n手工微调（零件 / 贴图 / 关节 / 形状）"]
        U_SET["ChannelSettingsModal\n桌面通知 / Webhook / 默认审批方式"]
    end

    subgraph API["FastAPI 统一编排接口 (/workflow/*)"]
        A_START["POST /workflow/runs"]
        A_SSE["GET /workflow/runs/{id}/events (SSE)"]
        A_RES["POST /workflow/runs/{id}/resume"]
        A_RB["POST /workflow/runs/{id}/rollback"]
        A_POL["PUT /workflow/runs/{id}/policy"]
        A_EDIT["PUT /workflow/runs/{id}/edits"]
        A_WH["POST /workflow/webhooks/custom"]
    end

    subgraph ENGINE["core_daemon/workflow/ 通用 LangGraph 底座"]
        REG["WorkflowRegistry\n注册各工坊图定义"]
        RT["WorkflowRuntime\n执行调度 / 并发锁 / 取消 / 重试"]
        CP["SqliteSaver Checkpointer\n持久化 State + 历史快照 (Time-Travel)"]
        BUS["HITLChannelBus\n多通道分发 / 升级策略 / 幂等审批锁"]
    end

    subgraph CHANNELS["可插拔人工干预通道 (Pluggable Channels)"]
        CH_APP["InAppChannel\n前端弹窗 / 视口审阅条"]
        CH_OS["DesktopOSChannel\nElectron 系统原生通知"]
        CH_WH["WebhookChannel\n标准 HTTP Webhook（可选扩展）"]
    end

    subgraph GRAPHS["各工坊领域图 (Domain Graphs)"]
        G_3D["model_3d_pipeline\nPhase 2 首个落地"]
        G_VFX["vfx_pipeline\n规划 → 预览审核 → 烘焙"]
        G_MOT["motion_pipeline\n绑骨 → 姿态审阅 → 重定向导出"]
        G_SFX["sfx_pipeline\n分层设计 → 试听打分 → 母带"]
        G_SCN["scene_pipeline\n编排 → 关键帧抽检 → 导出"]
    end

    subgraph EXEC["底层执行器 (复用现有能力)"]
        EX_CLI["Short-Scoped CLI Runner\nagy / Claude / Codex + MCP"]
        EX_BL["Headless Blender\nstudio_forms / studio_materials / deliver"]
        EX_PB["Desktop Provider Driver\nTripo / Meshy WebContentsView"]
    end

    UI <--> API
    API <--> ENGINE
    RT --> CP
    RT --> REG --> GRAPHS
    RT <--> BUS <--> CHANNELS
    GRAPHS --> EXEC
```

### 通用目录规划（新增模块，零侵入现有 MCP）
```text
core_daemon/
  workflow/
    __init__.py
    types.py              # 通用 State、InterruptRequest、ResumeDecision、WorkflowEvent
    runtime.py            # 主图与子运行调度、取消、回退、重启恢复、残留进程清理
    policy.py             # 每个节点做完停不停；托管时的自动判断、返工次数、花费上限
    edits.py              # 手工微调记录：套用、重新定位、决定从哪个节点重跑
    checkpointer.py       # 基于 store.root 的 SqliteSaver + 按 project 隔离索引
    registry.py           # 工坊图注册表（model_3d / vfx / motion / sfx / scene）
    api.py                # /workflow/* REST + SSE + Webhook 回调路由
    channels/
      base.py             # NotificationChannel 抽象基类 + HITLChannelBus（路由/升级/幂等）
      in_app.py           # 实时推送前端 SSE（前台优先）
      desktop_os.py       # 通过 desktop bridge 触发 Electron 原生系统通知
      webhook.py          # 通用 JSON Webhook（可选标准 HTTP 回调扩展）
    graphs/
      model_3d.py         # 3D 建模主图与组件子图（本期核心重构）
      # 后续平滑扩展：vfx.py / motion.py / sfx.py / scene.py
```

---

## 三、3D 建模管线（`model_3d_pipeline`）

### 3.1 入口与分支：一张图，多个入口

现有项目的几种入口全部接进同一张图，由 `intake` 分流，不再各跑各的。

| 入口 / 分支 | 现状 | 在图里怎么走 |
| :--- | :--- | :--- |
| 概念图，拆件混合建模（默认） | `componentWorkflow=true`，一次长 CLI 会话；可转入 `component_parallel` 并行 | 走完整条图 |
| 概念图，整机单图 | `single_asset` | 同一条图，组件数为 1 |
| 标准四视图 | `is_sheet` | 跳过 `draw`，直接 `sheetcheck` |
| 纯文字新建 | 先出概念图 | `intake` 先补一张概念图，再走完整条图 |
| 局部修改 | `agent-model/turn` | 直接进 `shape`，只跑选中的组件，后面照常 |
| 导入模型（GLB 等） | 无头 Blender 转换 | 直接进 `arc`，只做交付阶段 |
| 引擎面板（Tripo / Meshy 下载） | 桌面端捕获下载 | 当作某个组件的外形，从 `uv` 接着走；整机则直接进 `arc` |

没有生图能力（没配 API、Agent 也不会画）时，沿用现有做法：整机单图由 Agent 判断能否跳过四视图直接建模（`asset_views(skip=true)`），做不了就尽早停下说明缺什么；拆件流程目前只会停下说明。`draw` 节点把两条路统一：能直接建就跳过四视图，并记进“没把握清单”；做不了，停下让用户补图。

### 3.2 状态转移图（27 个节点）

```mermaid
flowchart TD
    subgraph S1["规划拆件"]
        intake["intake 入口分流"] --> split["split 拆件规划 · AI"] --> budget["budget 预算评估 · AI"]
    end
    subgraph S2["四视图（每件一个子运行）"]
        draw["draw 画四视图 · AI"] --> sheetcheck["sheetcheck 图面检查"] --> blueprint["blueprint 核对图纸 · AI"]
    end
    subgraph S3["高模"]
        contract["contract 组件契约"] --> blockout["blockout 搭粗模"]
        subgraph PART["每件一个子运行"]
            shape["shape 建外形 · AI"] --> uv["uv 展 UV"] --> mat["mat 写材质 · AI"] --> maps["maps 生成贴图"] --> partcheck["partcheck 单件检查"] --> partreview["partreview 独立复核 · AI"]
        end
        blockout --> shape
    end
    subgraph S4["定版"]
        join["join 装配"] --> iface["iface 接口与关节"] --> render["render 多角度渲染"] --> highpoly["highpoly 整机复核 · AI"]
    end
    subgraph S5["交付（全部是程序，不花 token）"]
        arc["arc 归档高模"] --> repair["repair 修复几何"] --> retopo["retopo 重拓扑"] --> bake["bake 烘焙贴图"] --> lod["lod 生成 LOD"] --> collider["collider 碰撞体"] --> qa["qa 交付体检"] --> pack["pack 引擎打包"] --> engine["engine 引擎内验证"]
    end
    budget --> draw
    blueprint --> contract
    partreview --> join
    highpoly --> arc
    blueprint -. "只重画打回的" .-> draw
    blockout -. "比例不对" .-> split
    partreview -. "只重做没通过的" .-> shape
    highpoly -. "只返工选中的" .-> shape
    qa -. "体检没过，最多 2 次" .-> retopo
    intake -. "局部修改" .-> shape
    intake -. "导入模型" .-> arc
```

图里没有单独画“人工卡点”。**每个节点后面都跟着同一个通用确认节点 `gate_<节点名>`**，停不停由当前设置决定（见第四章）。确认节点和干活的节点分开，所以用户确认之后不会把前面的活重做一遍。

### 3.3 逐节点规格

“现状”一列：**有**＝代码已有，直接包成节点；**接线**＝代码有，但没接进建模流程，或由 Agent 自己决定跑不跑；**新**＝要新写。

| 节点 | 谁做 | 做什么 | 保存什么（中断后从这里接着做） | 中断最多重做 | 现状 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `intake` 入口分流 | 程序 | 判断新建、局部修改、导入，给出后续路线 | 输入类型、原图 | 这一步 | 接线 |
| `split` 拆件规划 | AI | 拆 1–4 件，写清尺寸、位置、镜像、活动关系 | 组件清单 | 一次规划 | 接线（现在混在长会话里） |
| `budget` 预算评估 | AI | 拆件之后才估：看着零件清单，给每种零件的一件定面数，程序按件数相加得出总数；用户填过的总数不改 | 面数预算 | 一次评估 | 有 |
| `draw` 画四视图 | AI | 每件单独画一张；需要时同时出一张白底单视角图 | 每件的图和哈希 | 正在画的那一张 | 有（`component_sheets.py`） |
| `sheetcheck` 图面检查 | 程序 | 查整机混入、视图比例、重复结构数量、关键点 | 检查结果 | 这一步 | 有 |
| `blueprint` 核对图纸 | AI | 对照概念图逐项核对，标出可疑处 | 核对结论 | 正在核对的那一件 | 有 |
| `contract` 组件契约 | 程序 | 定尺寸、接口位置、面数配额 | `contracts/manifest.json` | 这一步 | 有（`component_contracts.py`） |
| `blockout` 搭粗模 | 程序 | 按契约尺寸用方块搭整机，和概念图比轮廓与比例 | 粗模、对比图 | 这一步 | **新** |
| `shape` 建外形 | AI | 建模方式由 Agent 按件决定（见 3.6）。内部拆成提交、等待两步 | 脚本、网格、Tripo / Meshy 任务号 | 从已保存的脚本接着做；已提交的任务凭号取结果 | 接线 |
| `uv` 展 UV | 程序 | 切缝、拉直、排布，检查重叠和密度 | 带 UV 的模型 | 这一步 | 有（`studio_uv.py`） |
| `mat` 写材质 | AI | 对照概念图给每个部件写材质分层 | 材质配方 | 只重写材质 | 有（`material_process.py`） |
| `maps` 生成贴图 | 程序 | 按配方生成贴图，逐部件和概念图比颜色与纹理 | 预览贴图、对照结果 | 这一步 | 有 |
| `partcheck` 单件检查 | 程序 | 查轮廓、拓扑、比例、UV、贴图 | 检查报告、渲染图 | 这一步 | 有（`component_steps.py`） |
| `partreview` 独立复核 | AI | 换一个没参与建模的 AI 挑毛病 | 复核结论 | 只重跑复核 | 有 |
| `join` 装配 | 程序 | 按契约摆放，复制镜像和重复件 | 整机模型 | 这一步 | 有 |
| `iface` 接口与关节 | 程序 | 查间隙、穿插、活动部件碰撞 | 接口报告 | 这一步 | 有（`check_assembly_interfaces`） |
| `render` 多角度渲染 | 程序 | 渲染六个角度 | 六张图 | 这一步 | 有 |
| `highpoly` 整机复核 | AI | 看比例、接缝、整体观感 | 复核结论 | 只重跑复核 | 有 |
| `arc` 归档高模 | 程序 | 高模存成 v1 母版 | v1 | 这一步 | 有 |
| `repair` 修复几何 | 程序 | 去退化面、重复面、内部面；没问题就跳过 | 修好的模型 | 这一步 | 有 |
| `retopo` 重拓扑 | 程序 | 面数超预算或四边面不够时才做 | 低模 | 这一步 | 接线（`deliver.py` 有，主交付路径靠 Agent 自觉调用） |
| `bake` 烘焙贴图 | 程序 | 低模重新展 UV，把高模细节和材质烘上去 | 交付贴图 | 这一步 | 接线 |
| `lod` 生成 LOD | 程序 | 逐级减面，比较每级轮廓 | LOD 各级 | 这一步 | 有（`engine_lods.py`，目前 LOD0–LOD2，不支持带骨骼的模型） |
| `collider` 碰撞体 | 程序 | 生成凸包，凹陷的拆成多块 | 碰撞体 | 这一步 | 有 |
| `qa` 交付体检 | 程序 | 尺度、轴心、拓扑、UV、贴图、导出往返、灯光检查 | 体检报告 | 这一步 | 前几项有；`check_export_roundtrip`、`run_light_check` 要接线 |
| `pack` 引擎打包 | 程序 | 按目标引擎打包模型、贴图、关节 | 引擎包 | 这一步 | 有 |
| `engine` 引擎内验证 | 程序 | 在目标引擎里真实导入，核对尺寸、材质、LOD、碰撞，并截图 | 导入报告、截图 | 这一步 | 导入有（`publish.py`，在建模任务之外）；截图是**新**的 |

本机没装目标引擎时，`engine` 记为“没验证”，不算通过，也不拦交付。

### 3.4 节点怎么拆，断电后损失多少

**拆分规则**：每次 AI 调用、每次付费提交、每段长程序各自成一个节点。**不再往下拆到每一次工具调用**：每开一个新的 AI 会话都要重新读一遍上下文，拆得过细反而更费 token。

以下数字来自隔离环境里的实测（langgraph 1.3.4、checkpoint-sqlite 3.2.0，运行中途直接杀进程再重启）。各步成本是假设值：外形 50、UV 5、材质 25、复核 10，两个组件合计 180。

| 写法 | 写材质时断电，白做 | 复核时断电，白做 |
| :--- | ---: | ---: |
| 一件一个大节点 | 80 | 90 |
| 每步一个节点（本设计） | 25 | 10 |
| 每步一个节点，但 `durability="exit"` | 170 | 180 |

由此定下的实现要求：

1. `durability` 用 `sync`，**禁止 `exit`**。
2. **付费任务的提交和等待必须是两个节点**，任务号在提交节点里落盘。实测：写在一个节点里，断电后提交了两次；拆开后只提交一次。对方收单之后、任务号落盘之前断电，仍可能重复提交，所以重启时如果对方支持查询任务列表，先查再决定要不要提交；查不了就停下来问用户（托管时换一种方式建）。
3. **产物路径带版本，不覆盖**：`runs/<run>/<node>/<component>/<n>/`。LangGraph 回退只恢复状态，不恢复文件。
4. **长 AI 步骤边做边存**。`shape` 每写完一版脚本就落盘。重启后开一个新会话，交给它脚本、上次渲染图和没完成的清单。不依赖恢复原 CLI 会话：现有代码在重试时也刻意开新会话，因为旧会话的 MCP 连接已经失效。
5. **清理残留进程**：记录每个 CLI / Blender 子进程的 PID 和启动时间，后端重启时先结束还活着的，再重跑节点，避免两份同时写一个目录。
6. 节点里 `interrupt()` 之前的代码，恢复时会再跑一遍（实测）。因此确认节点里只放 `interrupt()`，**发通知由运行时负责**，并按 `interrupt_id` 去重。

### 3.5 运行结构：每个组件一个独立子运行

不用 `Send` 在一个线程里扇出组件。实测里，一件停下来等登录时，要等其余组件全部跑完才交还控制，登录之后不能马上接着跑。

```text
run_42                        主图：规划 → 等子运行 → 装配 → 交付
run_42:sheet:citadel          子图：draw → sheetcheck → blueprint
run_42:build:citadel          子图：shape → … → partreview
run_42:build:ice_skirt        停在登录，其余组件照常跑；登录后立即接着跑
```

主图停在 `wait_parts`，子运行全部结束后由运行时唤醒。已用小型示例图验证：一件等登录时其他件继续；登录后立即恢复；运行中途改“这一步要不要停”能生效；重启后每步只执行一次；单件从 `mat` 返工时不影响其他件。

### 3.6 建模方式由 Agent 决定

**不写死“有机造型走 Tripo、硬表面走 Blender”。** 哪种更好取决于当时用的模型，而模型更新很快。

- Agent 在 `shape` 开头为每件选一种：自己建（Blender 脚本）、Tripo、Meshy，也可以先用 Tripo / Meshy 出底模再自己精修。
- 它能看到的依据：自己是什么模型、概念图、桌面端是否在线并已登录、本项目里各方式过去的复核分。
- **现有提示词要改**：`task_get` 的分件说明里仍写着“硬表面优先 Blender、有机雕塑用 Tripo”，Phase 2a 把它换成上面这些依据，让 Agent 自己判断。
- 选择和理由写进 `backendChoice`，界面上显示“AI 选的”，用户可以改。
- 同一件返工 2 次仍没通过时，Agent 可以换一种方式再试，保留分数最高的一版。
- 需要单视角图的服务只给干净的白底单视角图，不给 2×2 四宫格。

### 3.7 用一张复杂图找弱项：冰雪要塞

样例是一张约 1000×1000 的斜俯视概念图：方形围墙，三个可见的角塔炮台，中央指挥塔，两门大型轨道炮，内院小炮台、火箭架、天线，外围一圈冰刺。**以下是看图加读代码得出的判断，还没有实际跑过**；标“实测”的来自 `SINGLE_CONCEPT_RESULTS.md`。

| 节点 | 强弱 | 在这张图上会怎样 | 设计上怎么补 |
| :--- | :--- | :--- | :--- |
| `split` | **最弱** | 现有提示词要求拆成 2–4 套总成，并且只提到镜像复用。这张图约有 14 种不同零件、40 处左右摆放，拆成 4 套会让小炮、天线、火箭架挤在一张图里，细节丢失 | 改成“总成 → 零件 → 重复件”三层。数据结构已支持 32 件、`instance_of` 和 `placements`，主要改提示词和图纸数量预算。同款炮台只建一次 |
| `draw` | **弱** | 小炮在原图里只有几十像素；后墙、第四个角、塔的背面看不见 | 先按零件裁剪放大作参考，再重画；看不见的部分写明“按对称推断”，进没把握清单 |
| `blueprint` | 偏弱 | 画图和核对用的都是图像模型，容易一起看错数量和朝向 | 数量用清单逐项核对，不问“像不像” |
| `blockout` | **最弱之一，要新写** | 一张斜视图要定出 40 处的位置和大小，差一点整体比例就歪 | 先估原图的拍摄角度，用方块搭好后从同一角度叠在原图上比。对不上就不往下建。现有的角度估算（`estimate_reference_camera_angles`）只认四视图，不认这种带透视的原图，要新写 |
| `shape` | 分件看 | 墙、塔、炮这类硬表面较强（实测 Codex 8.8）；栏杆、天线是细管，实测弱；冰刺自然感最难，容易变成一排一样的锥子 | 栏杆、天线用程序按路径生成；冰刺做 4–6 种变体，再随机大小、角度摆放；冰由 Agent 比较自建和 Tripo / Meshy 后选 |
| `mat` / `maps` | **弱** | 冰要半透明、内部发蓝，墙脚还要从冰过渡到霜；原图的光影和蓝色辉光容易被当成颜色画死 | 已有冰、霜、发光和“靠近某零件”的材质层。发光只做发光贴图，辉光交给引擎。Unity URP 的标准材质不支持透射，要单独给降级方案 |
| `partreview` / `highpoly` | 偏弱 | AI 看造型还行，看贴图和干净程度不准（相关 0.49，实测）；这么多小零件，漏一个不容易发现 | 按拆件清单逐件点数；再从原图角度渲染一张并排比 |
| `join` / `iface` | 程序，但规则不合适 | 冰本来就要长进墙里，现有检查把超过 15% 的穿插和整个包进去的零件都当成错误 | 契约里加“允许嵌入”，只对指定的两件放行；悬空检查照旧 |
| `retopo` / `bake` / `lod` | 程序，有风险 | 天线、栏杆这类细件减面时先断掉；冰的半透明要单独一张材质 | 细件在远处那几级改用贴图片代替或直接去掉；透明件不和不透明件合并 |
| 其余节点 | 稳 | `intake`、`sheetcheck`、`contract`、`uv`、`partcheck`、`repair`、`collider`、`qa`、`pack` 是程序节点，结果可重复；`budget` 出错影响小；`arc`、`render` 只存取和渲染；`engine` 的截图还没写 | — |

建议的拆法：围墙、角塔（1 种 × 4）、双管炮（1 种 × 4）、指挥塔、雷达和太阳能板、天线和通讯塔、轨道炮（1 种 × 2）、内院圆炮台、火箭架（1 种 × 2）、大门、门口小炮（1 种 × 2）、箱子等小件、冰裙、冰刺。

需要人的地方只有两处，都在花大钱之前：看一眼**拆件清单**有没有漏，看一眼**粗模叠在原图上**对不对。无人托管时不停，由程序比对结果决定是否返工，没过的进没把握清单。

---

## 四、无人托管与人工确认

### 4.1 三种方式，默认无人托管

| 方式 | 在哪里停 |
| :--- | :--- |
| **无人托管（默认）** | 中途不停。AI 自己审核、自己返工，没把握的地方最后列给用户 |
| 关键处确认 | `blueprint`（四视图）和 `highpoly`（高模定版） |
| 每步确认 | `budget`、`blueprint`、`blockout`、`highpoly` |

- 进度条右侧有「无人托管」开关，一键开关。**运行中途也能切**：停在某一步时打开，AI 接手这一步的判断并继续往下跑。
- **27 个节点都能单独设**“做完自动继续”或“做完等你确认”，在流程图里点节点即可。改过任意一个，方式显示为“自定义”。
- 设置分两级：全局默认只说方式，不出现任何工坊的专有选项；具体停在哪几步属于各工坊自己的图。
- 中途改设置，从下一个还没做完的节点起生效。

### 4.2 托管时，谁来替用户做决定

| 原本要人看的 | 托管时怎么判 | 不通过怎么办 |
| :--- | :--- | :--- |
| 预算 | 直接采用评估值 | — |
| 四视图 | `sheetcheck` 通过，且 `blueprint` 没有标出问题 | 只重画那一件，最多 2 次 |
| 粗模比例 | 和概念图的轮廓差在阈值内（阈值要用真实样本标定） | 重新规划一次 |
| 高模定版 | 换一个 AI 打分，造型分不低于 6（沿用现有门槛） | 只返工扣分的组件，最多 2 轮 |
| 交付体检 | 程序检查全部通过 | 回到 `retopo` 调参，最多 2 次 |
| Tripo / Meshy 要登录 | 不等，Agent 换一种方式建这一件 | 没有别的方式时，这一件记为失败，其余继续 |

次数用完仍没通过：保留分数最高的一版继续往下，写进**没把握清单**。

### 4.3 没把握清单

```python
class Doubt(TypedDict):
    componentId: str
    anchor: dict[str, Any] | None   # 模型上的位置，界面用来定位和高亮
    what: str                       # "检修门离墙面有缝"
    tried: int                      # 已返工次数
    tool: str                       # 建议用哪个手工微调工具打开
    nodeId: str                     # 从哪个节点返工
```

完成后显示“做完了，有 2 处 AI 没把握”，每一条点开就进入对应的手工微调工具（第五章）。清单也收录 AI 看不准的固定项：概念图里看不到的背面和顶面，是图像模型推断的，始终列为“请过目”。

### 4.4 托管不放开的几件事

1. **Token 上限**。工作流在模型调用后统计 Token 用量，达到上限后在下一次检查时等待确认。
2. **托管不等于替用户验收**。现有规则是只有用户能放行没达标的版本，这条不变。没达标的结果照样保存、可以预览，但标“未达标”，不自动发布到引擎工程。
3. **AI 的判断有已知盲区**。项目实测：评审造型分和盲评的相关约 0.71，表面和干净两项只有 0.49；门槛 6 会放过 10 个差模型里的 2 个。所以贴图类问题不能只靠 AI 复核，`maps` 的程序对照结果要一起算。

---

## 五、手工微调：不懂美术也能改

### 5.1 先看 AI 哪里做不到 80 分

| 环节 | 依据 | 判断 |
| :--- | :--- | :--- |
| 静态硬表面道具的造型 | 项目盲测：Codex 均分 8.8，agy 自己出图 8.0，Sonnet 6.0（10 分制）[^r1] | 强模型能到 80，托管够用 |
| **零件悬空、错位、装反** | 3DCodeBench 测了 12 个模型：能运行之后的首要瓶颈就是零件脱节和对不齐[^r2]。项目实测：装反的盾牌能骗过 AI 评审[^r1] | **要手工工具** |
| **贴图细节：糊、接缝、脏** | 项目实测有接缝；AI 评审看贴图的准确度低[^r1]。材质流程之后改过，没有重测 | **要手工工具** |
| **活动部件的转轴和范围** | 综述：活动范围、质量、摩擦仍要人工标注[^r3] | **要手工工具** |
| 有机造型、细管 | 项目实测：木象 3 分，手推车 5–6 分，用的是当时的 Sonnet 级流程[^r1]。用户反馈新模型（GPT‑6.3 Astra）做有机生物已明显好于 Tripo，项目还没测 | 交给 Agent 选方式；工具保留作兜底，重测后再定优先级 |
| **会弯的关节、手** | SPRig 的对比图里，自动绑骨漏掉手部骨骼，蒙皮成块、不稳定[^r4]；从业者文章也说肩、肘、膝要手修（厂商博客，参考价值有限） | **要手工工具**，随动作工坊做 |
| 脸部布线和表情 | 只找到从业者说法，没有可靠数据 | 先做检查，工具后置 |
| 文字、标志 | 没找到数据。经验判断容易出错 | 贴图工具里支持直接贴字和图标 |
| 背面、顶面的设计 | 概念图里没有，只能推断 | 不是质量问题，列进清单请用户过目 |
| UV | 切缝、拉直、排布由 `studio_uv.py` 完成。用户会在意的是“这块糊”“花纹方向反了”“看得见接缝” | **不做专门的 UV 工具**，三件事都放在贴图工具里，其中接缝可以直接挪走 |
| 法线 | 朝向统一、硬边加权、法线贴图烘焙都有程序。没找到 AI 在这一项得分的数据。用户能看到的是“棱角发糊”或“该圆的地方有棱” | **不做专门的法线工具**，形状工具里加“棱角” |
| LOD、碰撞体 | 综述认为业界仍靠人工[^r3]，但本项目已有程序和检查 | **不做专门的手工工具** |

[^r1]: `docs/SINGLE_CONCEPT_RESULTS.md`，2026-12-13 起的测试；样本少，评审也是多模态模型，结论是方向性的。
[^r2]: 3DCodeBench，<https://arxiv.org/abs/2606.01057>
[^r3]: 3D 资产生产就绪度综述，<https://arxiv.org/abs/2604.23629>
[^r4]: SPRig，<https://arxiv.org/abs/2602.12740>

### 5.2 从动作系统借来的易用性

| 动作系统的做法 | 手工微调里的对应 |
| :--- | :--- |
| 点骨骼后出现的移动 / 旋转手柄 | **零件用同一个手柄组件**，操作和快捷键（W / E）一样，另加“大小”（R） |
| 暂停后直接拖角色的手脚 | 直接拖零件、点一块、画个圈 |
| 只在改过的帧留关键帧 | 每处修改是一条记录，列在视口下方，点一下接着调 |
| 固定左右脚、物理校正 | 自动护栏：贴住表面、权重合计 100%、贴图块不重叠 |
| 撤销、重做、应用、另存 | 一样，再加“看原来” |
| 双击复位 | 每条记录可以暂时关掉或删除 |

界面上**不出现**权重、法线、UV、顶点这些词。能让用户**看图选**的，就不给滑杆：系统先算出几种改法，渲染成小图，用户点看起来对的那张。只有效果一眼能看懂的才用滑杆，例如“糊 ↔ 清楚”“少 ↔ 多”。

### 5.3 工具清单

| 工具 | 用户怎么做 | 能调什么 | 自动护栏 | 批次 |
| :--- | :--- | :--- | :--- | :--- |
| **零件** | 点中零件，用手柄拖箭头移动、拖圆环旋转、拖方块改大小；按住 Shift 每次转 15° | 位置、任意方向的旋转、大小、贴到最近的表面、转正、放回原处、镜像到另一侧 | 数悬空和穿插的零件 | 第一批 |
| **贴图** | 点一块来调，或用画笔直接在模型、排布图上画（见下） | 清晰度、花纹方向；画笔、橡皮、仿制、吸管；贴字和图标；导出到其他软件改；让 AI 重画这块；**接缝**：正对前面的接缝标红，点一下，看图选挪到哪里 | 重叠、出界、最低清晰度；自动排开；挪接缝时已经画上去的内容留在原位 | 第一批 |
| **活动关节** | 拖转轴线，拖弧线两端 | 轴的位置和方向、开合范围 | 转一圈，标出会碰撞的角度（复用 `JointTryout`） | 第一批 |
| **形状** | 圈出鼓包、凹陷、太粗太细的地方 | 鼓出或瘪进、抹平、加粗减细；**棱角**：发糊的棱标红，点一下，看图选锋利、小倒角或圆滑 | 疙瘩大小、自相穿插、轮廓变化；棱角默认推荐和同一件上其他棱一致 | 第二批 |
| **弯曲** | 系统把弯起来会扯坏的地方标红，点一下，从几张改好的小图里选一张；没标红但不好看的地方可以圈出来 | 选哪种改法、改多少；另一侧也改 | 合计 100%、每点最多 4 根骨头、皮肤最大拉伸 | 第二批，需要带骨骼的模型 |
| **脸和手** | 拖嘴角、眼角、指节上的点 | 点的位置 | 左右对称、闭眼闭嘴检查 | 以后 |

每个工具都有同一个输入框：**说一句话让 AI 改**。有选中区域就只改那里，没选就由 AI 自己找。

**“弯曲”工具怎么做到通用**：

- 会弯的地方从模型自己的骨架读出来，逐个列出，名称也取自骨架。人的手肘、动物的腿、尾巴、触手、软管都一样处理，不写死任何部位；没有骨架的模型不显示这个工具。
- 每个关节弯到几个测试角度，量出皮肤被拉长的倍数，超过阈值就标红。demo 用 2.4 倍，正式阈值要用真实模型标定；凹陷和互相穿插要另外检查。
- 改法由程序生成：顺着周围的皮肤接上（窄、宽两种），或整块跟着关节的某一侧走。每种都算一遍拉长倍数，最小的标“推荐”。用户看到的只有图。

**手柄怎么复用**：动作工坊的手柄是 three.js 的 `TransformControls`，包在 `src/poseGizmo.ts` 的 `PoseRigController` 里，和骨骼求解写在一起。实现时把“代理物体 + 手柄 + 移动 / 旋转切换”抽成公共的 `TransformHandle`，动作工坊和零件工具共用；骨骼求解留在原处。

**贴图怎么手动改**，两条路都留给美术：

1. **在应用里画**。画笔、橡皮、仿制（取干净的一块去盖接缝和脏点）、吸管，可调粗细、边缘、浓淡。模型和排布图上都能画，画过接缝时两边的贴图块同时上色。快捷键沿用绘图软件的习惯：B / E / S / I，`[` `]` 调粗细，Alt 取色或取样。
2. **用自己的软件改**。导出贴图，在 Photoshop 等软件里改完再导入，**只带回和导出时不一样的像素**，没改的地方仍由流程生成。桌面版再加“用其他软件打开，保存后自动更新”。

- 手绘单独放一层，不改原贴图；橡皮只擦手绘和导入的部分。整层可以暂时关掉或删除，单笔可以撤销。
- 每一笔按模型上的实际尺寸和位置记录，贴图块挪动、放大、重新排开后，画过的内容还在原来的地方。
- 第一批只画颜色。粗糙、金属、凹凸先跟随原材质；需要时在第二批加“画成哪种材质”，一笔同时改几张贴图，不让用户分别去画。
- 4K 贴图上连续绘制是否流畅还没测，demo 用的是 1K。

### 5.4 修改是一串记录，不直接改坏模型

```python
class EditOp(TypedDict):
    id: str
    tool: Literal["part", "texture", "joint", "shape", "skin", "landmark"]
    by: Literal["user", "agent"]
    enabled: bool
    target: dict[str, Any]   # 零件名 + 位置、法线、范围半径 + 当时的网格哈希
    params: dict[str, Any]   # 滑杆的值；零件为位置、旋转（四元数）、三个方向的大小
    strokes: list[dict[str, Any]]   # 只有画笔用：工具、颜色、粗细、边缘、浓淡，以及每个落点的贴图块坐标和模型上的位置
    layerPath: str | None   # 只有外部软件导入用：带透明度的改动层
```

- **原模型不动，显示结果＝原模型依次套用各条记录。** 所以任何一条都能随时再调、关掉、删除，和调关键帧一样。
- **Agent 的修改也是同一种记录**，它不返回整个新模型。用户可以接着拖它设的滑杆，也能单独撤掉它那一条。
- 浏览器里即时预览；点“应用”时，后端用 Blender 按同一串记录生成新版本，旧版本保留。
- **上游返工后手工修改不丢**：按零件名、位置和法线在新模型上重新找到对应区域再套用；画笔用落点在模型上的位置重新投到新贴图上。找不到时标“需要重新确认”，不静默丢弃。这一步没有验证过，是第二期的主要风险，先做样例再定方案。

### 5.5 从哪里进入，应用后重跑什么

入口有三个：停在高模定版时、完成后的没把握清单、模型库里任意一个模型。

| 改了什么 | 从哪个节点往后重跑 |
| :--- | :--- |
| 零件位置、大小 | `join` |
| 形状 | 改动小时保留 UV，从 `maps`；改动大时从 `uv` |
| 棱角 | 只改明暗时从 `maps`；加了倒角就从 `uv` |
| 贴图 | `maps`；已交付的从 `bake` |
| 挪接缝 | `uv` |
| 活动关节 | `iface`，再加 `pack`、`engine` |
| 弯曲 | 不重跑建模，只重新导出各级 LOD 和引擎包 |

除了复核，重跑的都是程序节点。

---

## 六、数据结构与存储 / 接口设计

### 6.1 通用底座核心数据结构（所有工坊共用）

```python
from __future__ import annotations
from typing import Any, Literal, TypedDict

WorkflowDomain = Literal["model_3d", "vfx", "motion", "sfx", "ui", "scene"]
RunStatus = Literal["queued", "running", "waiting_human", "waiting_children", "interrupted", "completed", "failed", "cancelled"]
# interrupted：后端重启时发现没跑完，进度都在，等用户点“接着做”；托管时自动接着做

InterruptKind = Literal[
    "form_confirm",     # 表单确认（如预算评估、参数调整）
    "gallery_review",   # 多图卡片逐项审批（如 3D 组件四视图、VFX 变体、UI 方案）
    "viewport_review",  # 3D/2D 主视口原地审阅（支持圈选截图 + 选中组件批注）
    "audio_review",     # 音效试听与分层参数确认（预留给 SFX 工坊）
    "manual_action",    # 需人工在外部完成操作（如 Tripo/Meshy 登录或验证码）
]

class InterruptOption(TypedDict, total=False):
    action: str          # "approve" | "revise" | "replan" | "fallback" | "abort"
    label: str           # 按钮文案，如 "全部通过并开始建模"
    style: Literal["primary", "secondary", "danger"]
    requiresNote: bool

class InterruptItem(TypedDict, total=False):
    id: str              # 组件 ID / 变体 ID
    label: str           # 展示名
    imageUrl: str        # 缩略图/四视图/渲染图本地 URL
    imagePath: str       # 本地绝对路径（供桌面通知或 Webhook 可选附带）
    status: Literal["pending", "warning", "error"]
    meta: dict[str, Any] # 例如 {"backend": "blender"|"tripo", "tris": 12400, "warnings": [...]}
    editableFields: dict[str, Any]  # 允许用户在审批卡上直接修改的字段（如切换后端）

class InterruptRequest(TypedDict):
    interruptId: str     # 唯一审批 ID（用于全渠道幂等锁）
    runId: str
    domain: WorkflowDomain
    nodeId: str          # 在等确认的节点，如 "blueprint"
    kind: InterruptKind
    title: str           # 如 "请审核 4 个组件的四视图与建模方式"
    summary: str         # 简明摘要（同步用于系统通知与 Webhook 正文）
    items: list[InterruptItem]
    assetId: str | None  # viewport_review 时自动加载到主视口的高模 ID
    options: list[InterruptOption]
    createdAt: float
    expiresAt: float | None

class ResumeDecision(TypedDict, total=False):
    interruptId: str     # 必须匹配当前挂起的 interruptId，防止旧消息误触发
    action: str          # "approve" | "revise" | "replan" | "fallback" | "abort"
    note: str            # 全局修改意见
    itemDecisions: dict[str, dict[str, Any]]  # {comp_id: {"accept": False, "note": "...", "backend": "tripo"}}
    selectedParts: list[str]                  # viewport_review 选中的 3D 部件名
    viewportSnips: list[str]                  # viewport_review 红圈圈选截图路径
    formValues: dict[str, Any]                # form_confirm 修改后的参数（如 maxTriangles）
    sourceChannel: str                        # "in_app" | "desktop_os" | "webhook" | "autopilot"（托管时由 AI 决定）
    actor: str                                # 审批人标识（用于审计日志）

class WorkflowPolicy(TypedDict):
    mode: Literal["auto", "key", "every", "custom"]   # 无人托管（默认）/ 关键处确认 / 每步确认 / 自定义
    stops: dict[str, bool]                    # mode 为 custom 时，每个节点做完停不停
    maxRework: int                            # 托管时每件最多返工几次，默认 2
    spendCap: dict[str, float]                # {"tokens": ...}，到上限必停
```

`WorkflowPolicy` 存在 `workflow_runs` 里，**不放进 LangGraph State**：确认节点每次现读，所以运行中途修改能马上生效。

### 6.2 3D 建模图专用 State（`Model3DState`）

```python
import operator
from typing import Annotated

def merge(a: dict, b: dict) -> dict:
    return {**(a or {}), **(b or {})}

class ComponentSpec(TypedDict, total=False):
    id: str
    label: str
    description: str
    details: list[str]
    centerYUp: list[float]
    sizeYUp: list[float]
    mirrorOf: str | None
    placements: list[dict[str, Any]]
    backend: Literal["blender", "tripo", "meshy"]   # Agent 选，用户可以改
    backendChoice: dict[str, Any]                   # {"by": "agent" | "user", "reason": "...", "tried": [...]}
    providerTaskId: str | None                      # 付费任务号，提交后立刻落盘
    sheetPath: str | None
    sheetSha256: str | None
    singleViewPath: str | None                      # 专供 Tripo/Meshy 的干净单视角图
    sheetApproved: bool
    sheetFeedback: str | None
    highpolyAssetId: str | None
    highpolyApproved: bool
    highpolyFeedback: str | None
    clayRenderPath: str | None
    colorRenderPath: str | None
    attempts: int

class Model3DState(TypedDict, total=False):
    # 基础上下文
    run_id: str
    project_id: str
    name: str
    prompt: str
    concept_path: str
    input_kind: Literal["concept", "sheet", "text", "edit", "model"]   # edit = 局部修改，model = 导入模型（见 3.1）
    target_engine: Literal["generic", "unity", "unreal", "godot"]
    platform: Literal["pc", "mobile"]
    preferred_cli: str

    # 预算与策略
    budget: dict[str, Any]               # {"category", "platform", "maxTriangles", "texMax", "texelDensity"}
    doubts: Annotated[list[Doubt], operator.add]   # 没把握清单（4.3）
    edits: list[EditOp]                  # 手工微调记录（5.4）

    # 组件集合与审阅反馈（子运行结果合并进来；没有 reducer 时并行写入会抛 InvalidUpdateError，已实测）
    component_set_id: str | None
    components: Annotated[dict[str, ComponentSpec], merge]   # key = comp.id
    revision_targets: list[str]          # 本轮需要重画/返工的组件 ID 列表
    viewport_snips: list[str]            # 用户在卡点 2 圈选的红框截图
    global_feedback: str

    # 高模与最终交付产物
    assembled_highpoly_path: str | None
    highpoly_asset_id: str | None        # v1 高模资产 ID
    delivered_asset_id: str | None       # v2 低模交付资产 ID
    delivery_report: dict[str, Any] | None

    # 通用追踪字段
    current_node: str
    node_history: Annotated[list[dict[str, Any]], operator.add]
    error: str | None
```

### 6.3 SQLite 持久化表设计（存放在 `store.root / "workflows.db"`）

```mermaid
erDiagram
    workflow_runs ||--o{ workflow_checkpoints : "LangGraph SqliteSaver"
    workflow_runs ||--o{ workflow_interrupts : "has"
    workflow_runs ||--o{ workflow_events : "streams"
    workflow_interrupts ||--o{ channel_dispatches : "notifies"

    workflow_runs {
        text run_id PK
        text project_id
        text domain "model_3d / vfx / motion / sfx / scene"
        text title
        text status "见 RunStatus"
        text current_node
        text parent_run_id "组件子运行指向主运行"
        text component_id
        text policy_json "WorkflowPolicy"
        text thread_id "run_id，子运行为 run_id:阶段:组件"
        text final_asset_id
        real created_at
        real updated_at
    }

    workflow_interrupts {
        text interrupt_id PK
        text run_id FK
        text node_id
        text kind
        text payload_json
        text status "pending / resolved / expired / cancelled"
        text decision_json
        text resolved_channel
        text action_token_hash "一次性远程审批安全校验"
        real created_at
        real resolved_at
    }

    channel_dispatches {
        text dispatch_id PK
        text interrupt_id FK
        text channel "in_app / desktop_os / webhook"
        text external_msg_id "外部通知回执 ID（可选）"
        text status "sent / failed / updated"
        real sent_at
    }

    workflow_events {
        int seq PK
        text run_id FK
        text node_id
        text kind "node_start / node_done / log / tool / interrupt / resumed / error"
        text payload_json
        real ts
    }
```

### 6.4 统一 REST & SSE API 设计

| 接口 | 用途 |
| :--- | :--- |
| `POST /workflow/runs` | 创建并启动任意工坊工作流（`domain`, `input`, `policy`） |
| `GET /workflow/runs?domain=...&project=...` | 列出当前项目下的工作流实例与当前状态/挂起卡点 |
| `GET /workflow/runs/{run_id}` | 获取工作流详情、节点进度、所有历史 Checkpoint 列表（供时间旅行）及当前挂起的 `InterruptRequest` |
| `GET /workflow/runs/{run_id}/events` | **SSE 实时事件流**（节点切换、CLI 工具调用、日志、挂起、恢复、完成，支持 `Last-Event-ID` 断线重连） |
| `POST /workflow/runs/{run_id}/resume` | 提交 `ResumeDecision`，**原子消费 `interrupt_id`** 并调用 `graph.invoke(Command(resume=decision), config)` |
| `PUT /workflow/runs/{run_id}/policy` | 运行中修改审批方式或单个节点停不停；停在某一步时切到无人托管，会由 AI 接手这一步 |
| `PUT /workflow/runs/{run_id}/edits` | 保存手工微调记录，返回需要从哪个节点重跑 |
| `POST /workflow/runs/{run_id}/recover` | 中断后接着做：只跑没完成的节点 |
| `POST /workflow/runs/{run_id}/rollback` | 指定 `checkpoint_id`（或 `node_id`）时间旅行回退，可选覆写某字段后重新执行。LangGraph 只恢复状态，文件靠版本化路径找回 |
| `POST /workflow/runs/{run_id}/cancel` | 终止正在执行的子进程/节点，状态置为 `cancelled`（仍可随时从最近 Checkpoint 恢复） |
| `GET /workflow/channels` & `PUT /workflow/channels` | 读取/保存多通道通知配置与升级策略（密钥加密/脱敏存储，遵循现有 `ai_keys.py` 规则） |
| `POST /workflow/channels/{channel}/test` | 发送一条测试通知到桌面系统通知或自定义 Webhook，一键验证连通性 |
| `POST /workflow/webhooks/custom` | 接收标准 Webhook 审批回调，验签并校验 `action_token` 后转调统一 `resume()` |

---

## 七、可插拔人工干预通道（Pluggable HITL Channel Bus）

### 7.1 为什么保留统一通道抽象？
人工卡点不应与前端弹窗强耦合。确认节点里只写 `decision = interrupt(request)`；**运行时看到运行停下后**，再通过 `HITLChannelBus` 统一驱动应用内审阅、桌面原生系统通知以及可选的标准 Webhook 回调，同时保留接口扩展性，不引入任何重型第三方 IM SDK。通知不能写在节点里 `interrupt()` 的前面：恢复时那段代码会再跑一遍，通知会重复发（已实测）。

```mermaid
sequenceDiagram
    participant LG as 确认节点
    participant RT as WorkflowRuntime
    participant BUS as HITLChannelBus
    participant APP as 应用内弹窗/审阅条
    participant OS as Electron 系统通知
    participant WH as 可选自定义 Webhook

    LG->>RT: interrupt(InterruptRequest)，运行停下
    RT->>BUS: 登记（按 interrupt_id 去重）
    BUS->>BUS: 写入 workflow_interrupts (status=pending)\n生成一次性 action_token
    BUS->>APP: SSE 立即推送 interrupt 事件

    alt 用户在前台活跃（窗口聚焦）
        APP-->>BUS: 用户在视口/浮层直接审阅并提交决定
    else 窗口在后台或超过阈值未响应（自动升级）
        BUS->>OS: 发送系统原生通知（带标题摘要与点击唤起）
        opt 用户开启了自定义 Webhook
            BUS->>WH: POST 标准 JSON 事件（含 interruptId 与摘要）
        end
        OS-->>APP: 用户点击系统通知，唤起窗口直达对应卡点
        APP-->>BUS: 提交 ResumeDecision（或通过 Webhook 回调提交）
    end

    BUS->>BUS: 事务级幂等锁：WHERE status='pending'\n更新 status='resolved'
    BUS->>APP: SSE 广播 interrupt_resolved（前端自动收起弹窗）
    BUS-->>RT: ResumeDecision
    RT-->>LG: Command(resume=...) 继续执行后续节点
```

### 7.2 核心通道能力对照

| 通道 | 适用场景 | 推送形式 | 反向审批交互 | 配置成本 |
| :--- | :--- | :--- | :--- | :--- |
| **1. In-App 应用内** *(默认开启)* | 用户正在 AssetStudio 界面前 | 轻量审阅浮层 / 3D 视口审阅条（看图、切后端、圈选、批注） | 直接调本地 `POST /workflow/runs/{id}/resume` | 0 配置 |
| **2. 系统原生通知** *(桌面端默认开启)* | 用户切去写代码/刷网页，AssetStudio 在后台 | 通过 `desktop/main.cjs` 调 Electron `Notification`（支持 OS 通知中心） | 点击通知直接唤起窗口并聚焦到对应审批卡点 | 0 配置 |
| **3. 自定义 Webhook** *(可选扩展)* | 团队自建通知/自动化接入 | POST 标准 JSON（含 `interruptId`、摘要、本地/可选回调地址与 HMAC 签名头） | 外部系统可选回调 `POST /workflow/webhooks/custom` 并携带 `action_token` | 填 URL + Secret |

### 7.3 防打扰与幂等安全设计
1. **全局幂等锁**：所有通道共用同一条 `workflow_interrupts` 记录，消费时执行 SQLite 原子更新 `UPDATE workflow_interrupts SET status='resolved', ... WHERE interrupt_id=? AND status='pending'`，防止并发或重复点击造成二次恢复。
2. **智能升级策略（Escalation）**：
   - 用户正在看 AssetStudio 前台窗口 → 只走 In-App 浮层/审阅条，不弹系统通知打扰；
   - 窗口失焦 / 最小化或挂起超过设定阈值（默认 30 秒） → 自动触发 Electron 系统通知（及可选 Webhook）；
   - 停在哪里由第四章的审批方式决定。无人托管时只在**做完、花费到上限、彻底失败**时通知，中途不打扰。
3. **Webhook 回调安全**：外部回调请求必须校验 HMAC-SHA256 签名与短时效一次性 `action_token`（绑定 `run_id + interrupt_id`），处理完成后立即作废。

---

## 八、前端 UI 设计方案（严格贴合 AssetStudio 现有暗色工作台）

不新增杂乱的独立大页面，可点的样式见 [UI demo](design/workflow/index.html)（示例数据，没有接后端）。所有工作流 UI **自然嵌入现有工作台三栏结构（左轨 + 中央视口 + 右侧检视器 + 底部 Composer）**，严格复用 `src/design/ui.css` 的设计令牌（深炭灰底、琥珀金重点色、等宽数字、细描边卡片）。

### 8.1 工作台整体布局（新增顶部轻量化「管线进度条」）

```text
+---------------------------------------------------------------------------------------------------+
| [Logo] 默认项目 v | 3D模型  动作  特效  音效  UI  导演台 |    [Antigravity CLI v] [MCP 已连接] [⚙] |
+---+-----------------------------------------------------------------------------+-----------------+
|   |  (1) 规划拆件 ✓ ── (2) 四视图 [待确认 ●] ── (3) 并行高模 ── (4) 定版 ── (5) 交付  [托管 ●][停在哪][图] | 部件列表        |
| 模 | +-------------------------------------------------------------------------+ |                 |
| 型 | |                                                                         | | 交付预算        |
| 库 | |                                                                         | | 面数: 10,000    |
|   | |                       主 3D 视口（Stage）                                 | | 平台: PC        |
| 引 | |         • 正常运行时：展示当前已完成的模型 / 高模实时预览                  | |                 |
| 擎 | |         • 卡点 1 触发时：视口内弹出「蓝图审核浮层」(不挡顶栏可随时收起)     | | 交付检查        |
|   | |         • 卡点 2 触发时：高模直接加载在视口中，底部浮现「定版审阅条」        | | 版本历史        |
| 导 | |                                                                         | | v2 低模交付     |
| 入 | +-------------------------------------------------------------------------+ | v1 高模母版     |
|   |                                                                             |                 |
| 任 | +-------------------------------------------------------------------------+ |                 |
| 务 | | ● 节点: draw 画四视图 (2/4 完成)      · 42s · [单节点重试] [暂停] [展开] | |                 |
|   | |   ✓ tower_citadel 四视图完成 · 14s   ◌ ice_skirt 生成中...                | |                 |
|   | | [📎] [✂圈选] [🖱点选] [ 输入修改意见 / 粘贴概念图...         ↵ ] [开始建模] | |                 |
|   | +-------------------------------------------------------------------------+ |                 |
+---+-----------------------------------------------------------------------------+-----------------+
```

### 8.2 关键 UI 组件交互设计（全工坊通用）

#### 组件 A：`WorkflowStepper`（顶部 36px 轻量管线条）
- **仅在有活跃/最近工作流时显示**，不占平时视口空间；
- 每个阶段显示状态点：`已完成 ✓`（绿）、`运行中 ◌`（琥珀脉冲）、`等待人工确认 ●`（高亮琥珀呼吸灯，点击立即展开对应审阅浮层）、`失败 !`（红）；
- **时间旅行交互**：点击任意已完成阶段弹出轻量 Popover，显示该阶段快照产出摘要 + **「从这一步重新运行」**按钮（直接调用 `/rollback`）；
- 右侧三个控件：**「无人托管」开关**、“在哪些步骤停”、**流程图**；
- **平时用进度条，想看细节时切到流程图**：27 个节点按五个阶段分列，标出谁做、状态、返工路线；点一个节点，看它保存什么、中断后从哪里接着做，并设置做完停不停。

#### 组件 B：`BlueprintReviewOverlay`（卡点 1：拆件与四视图审核浮层 — 对应通用 `gallery_review`）
```text
+------------------------------------------------------------------------------+
|  ● 等待确认 · 请审核 4 个组件的四视图与建模方式                       [收起]  |
|  概念原图缩略图 [图]  ·  预算上限: 10,000 面 (PC)  ·  后台通知: 系统桌面通知    |
+------------------------------------------------------------------------------+
|  +-------------------------------+   +-------------------------------+       |
|  | [x] 1. 指挥塔 (citadel)        |   | [x] 2. 城墙与角炮 (walls)      |       |
|  | +---------------------------+ |   | +---------------------------+ |       |
|  | |  斜视   |   顶视           | |   | |  斜视   |   顶视           | |       |
|  | |  正视   |   右视  (可点击放大)| | | |  正视   |   右视  (可点击放大)| |       |
|  | +---------------------------+ |   | +---------------------------+ |       |
|  | 方式: [Blender 自建 v] AI 选的 |   | 方式: [Blender 自建 v] AI 选的 |       |
|  | [ ✓ 合格 ]  [ ↺ 打回重画 ]     |   | [ ✓ 合格 ]  [ ↺ 打回重画 ]     |       |
|  +-------------------------------+   +-------------------------------+       |
|  +-------------------------------+   +-------------------------------+       |
|  | [x] 3. 双联磁轨炮 (railgun×2)  |   | [ ] 4. 冰晶基座 (ice_skirt)    |       |
|  | ... (复用 mirror_of)           |   | +---------------------------+ |       |
|  | 方式: [Blender 自建 v] AI 选的 |   | |  单图隔离预览 (Tripo 专用) | |       |
|  | [ ✓ 合格 ]  [ ↺ 打回重画 ]     |   | +---------------------------+ |       |
|  |                               |   | 方式: [Tripo 生成 v] AI 选的   |       |
|  |                               |   | 批注: [ 冰刺再高一点，底部收拢 ] |       |
|  +-------------------------------+   +-------------------------------+       |
|                                                                              |
|  [ 重新规划拆件 ]              [ 仅重画打回项 (1) ]   [ 全部通过，开始建高模 ] |
+------------------------------------------------------------------------------+
```
- **亮点**：
  - 用户能直接在卡片下拉框里把某个组件在 **`Blender 自建` / `Tripo 生成` / `Meshy 生成`** 之间切换，默认是 Agent 选的那一种；
  - 打回某 1 件时，只重跑那 1 件，其余 3 件保持绿色锁定不浪费时间与额度。

#### 组件 C：`StageApprovalBar`（卡点 2：3D 视口原地高模定版条 — 对应通用 `viewport_review`）
- 挂起在卡点 2 时，系统自动将**已装配的高模 GLB**加载到主 3D 视口，用户可以 360° 旋转、切换线框/金属检视、用现有 **`✂ 圈选`** 画红圈或 **`🖱 点选`** 选中具体组件；
- 在底部 `Composer` 正上方浮现一条紧凑的琥珀边框审批栏：
  - 左：状态摘要（`高模已就绪 · 4 组件 · 48,200 面 · 0 穿插`）；
  - 右：
    - 若用户圈了红框或选中了部件 + 写了意见 → 主按钮自动变为 **`按批注局部返工（仅重跑选中组件）`**；
    - 直接满意 → 主按钮 **`定版并交付（≤ 10,000 面）`**；
    - 想自己动手 → **`手工微调`**（组件 E）。

#### 组件 D：`HITLChannelsSettings`（设置在现有「AI 渠道 / 设置」弹窗中新增一栏「审批与通知」）
- **默认审批方式**：`无人托管（推荐）` / `关键处确认` / `每步确认`。这里是全局设置，**不出现任何工坊的专有选项**；
- **单独设置某个工坊**：每个工坊可以跟随默认，或自己选一种。具体停在哪几步，在该工坊的进度条右侧设置；
- **通道开关卡片**：
  - `应用内弹窗`（必开）；
  - `系统桌面通知`（开关 + 后台延迟秒数 +「发送测试通知」按钮）；
  - `自定义 Webhook（可选）`（URL + Secret +「发送测试请求」按钮）。

#### 组件 E：`TouchUpStage`（手工微调，第五章）
- 占用主视口，不另开页面。顶部切换工具，右侧只显示选中处的 1–2 个滑杆和检查结果，下方是修改记录和“让 AI 改”输入框；
- 空白处拖动转视角；画笔状态下用右键拖动转视角。贴图工具左边是模型，右边是排布图，两边都能选、都能画，滚轮缩放；
- 视口底部放当前工具的切换：零件是“移动 / 旋转 / 大小”，贴图是“选块 / 画笔 / 橡皮 / 仿制 / 吸管”；
- 弯曲工具右侧是几张改好的小图和“会弯的地方”列表，列表直接写明哪些会扯坏；底部有“弯一下试试”，可以自动来回弯。

#### 组件 F：中断恢复条
- 应用重新打开时，如果有没跑完的工作流，在输入框上方显示“上次运行中断了，进度都在”，列出每件停在哪一步，主按钮「接着做」，次按钮「从头重建」；
- 无人托管的运行自动接着做，只留一条记录。

### 8.3 通用底座复用到其他工坊的映射示意（0 重写 UI 与运行时）

| 工坊 | Graph 名称 | 核心节点链 | 复用的通用卡点类型 |
| :--- | :--- | :--- | :--- |
| **3D 模型** *(本期)* | `model_3d_pipeline` | 规划拆件 → 四视图 → 高模 → 定版 → 交付，共 27 个节点，每个都能设确认 | `form_confirm` + `gallery_review` + `viewport_review` + `manual_action` |
| **特效 VFX** | `vfx_pipeline` | 方案规划 → 生成图层贴图 → 视口实时预览 → **卡点：效果确认/局部调参** → 烘焙 GLB/导出引擎 | `viewport_review` |
| **动作 Motion** | `motion_pipeline` | 自动绑骨/重定向 → 12 帧多角度姿态审计 → **卡点：穿模/脚步审阅** → 多片段烘焙入库 | `gallery_review` + `viewport_review`，加手工微调的「弯曲」 |
| **音效 SFX** | `sfx_pipeline` | 声类分层设计 → 合成 3 个变体 → **卡点：在线试听挑版/微调** → 母带标准化导出 WAV/OGG | `audio_review` |
| **导演台 Scene** | `scene_pipeline` | 资产摆放与对帧编排 → 关键帧抽检渲染 → **卡点：抽帧批注修改** → 导出场景包 | `gallery_review` + `viewport_review` |

---

## 九、分期实施路线（零破坏现有功能，渐进落地）

| 阶段 | 交付内容 | 验收标准 |
| :--- | :--- | :--- |
| **Phase 1：通用 LangGraph 底座 + 持久层** | 引入 `langgraph` + `langgraph-checkpoint-sqlite`；完成 `core_daemon/workflow/`（`runtime.py`, `checkpointer.py`, `registry.py`, `policy.py`, `api.py`, `channels/base.py`, `in_app.py`）；主图 + 子运行；通用确认节点；SSE 事件流 + 原子 `interrupt/resume` + `rollback` + `recover` | 用虚拟图做**真实杀进程**测试：在每个节点中途杀掉后端再启动，已完成的节点一次都不重跑；付费提交只发生一次；一件等登录时其余继续；运行中切换托管生效；跨渠道重复审批只算一次；回退到任意节点重跑 |
| **Phase 2a：3D 建模图** | `graphs/model_3d.py` 的 27 个节点：先包装“有”的，再补“接线”和“新”的；短焦 CLI 执行器；Agent 选择建模方式；残留进程清理；3.7 里 `split`、`blockout`、`iface` 的三处补强 | 3.7 的冰雪要塞在无人托管下跑到交付，拆件清单不漏件，粗模与原图轮廓对得上；中途杀进程后接着做；超预算的高模自动走 `retopo` + `bake`；体检包含导出往返和灯光检查 |
| **Phase 2b：界面与无人托管** | 进度条、流程图、四视图审核、定版条、中断恢复条、没把握清单；托管时的自动判断、返工次数、花费上限 | 三种方式和逐节点设置都能跑通；托管时没达标的结果标“未达标”；到花费上限会停 |
| **Phase 2c：手工微调第一批** | 零件（和动作工坊共用 `TransformHandle`）、贴图（含画笔和外部软件往返）、活动关节三个工具；`EditOp` 套用与重跑；Agent 用同一种记录修改 | 没用过 Blender 的人不看说明，能修好悬空和歪斜的零件、糊掉的铭牌、装反的转轴；美术能画过接缝、能用 Photoshop 改完带回；上游返工后修改还在，或明确提示重新确认 |
| **Phase 3：桌面通知与 Webhook 扩展** | Electron 原生系统通知桥接（`desktop/main.cjs`，支持后台自动弹窗与点击唤起定位到卡点）；自定义 Webhook 推送与验签回调；设置面板「审批与通知」配置页与一键测试按钮 | 窗口后台挂起超阈值自动弹系统通知，点击通知唤起窗口直达对应步骤；托管时只通知做完、到上限、失败；Webhook 签名校验、一次性 `action_token` 与幂等锁单测全绿 |
| **Phase 4：平滑推广到 VFX / Motion / SFX / Scene** | 手工微调第二批（形状、弯曲，随动作工坊）；为特效、动作、音效、导演台各自注册 1 个 Graph 文件，前端直接挂载通用 `<WorkflowStepper>` + `<InterruptOverlay>` | 各工坊统一拥有进度条、断点续跑、时间旅行与多通道审批能力 |

---

## 十、实现前确认要点

1. **默认审批方式**：无人托管。想把关的用户一键切到「关键处确认」「每步确认」，或逐个节点设置。
2. **人工干预通道范围**：保留 **In-App 应用内审阅 + Electron 桌面系统原生通知 + 可选标准自定义 Webhook**，通过 `NotificationChannel` 抽象保持后续可扩展性，不引入任何第三方 IM SDK。
3. **新老管线兼容策略**：前端「开始建模」切到新 LangGraph 管线，原有 `model_3d` MCP 工具全部保留作为底层执行器，保持外部 Agent 直连 MCP 的 100% 兼容。
4. **离“工业级进引擎”还差什么**：静态道具补齐 `retopo`、`bake`、导出往返、灯光检查、引擎内截图后基本覆盖。光照贴图 UV 目前只有设计，用烘焙光照的项目才需要，Unreal 导入时也能自动生成。带骨骼角色的 LOD、面部、布料不在本期范围。
5. **还没有验证、实现时要先做样例的**：粗模轮廓差多少算不合格；上游返工后手工修改能不能准确找回位置；新模型（如 GPT‑6.3 Astra）自建有机造型和 Tripo 的对比；以上恢复行为在真实 CLI 和 Blender 进程下的表现（目前只在示例图上测过）。

---

## 十一、实现后记录：和上面设计不一样的地方

实现时按代码的真实情况做了调整，以这里为准。

**底座**
- 3D 主图 20 个可见节点，加两张子图（`sheet` 三视图 3 个、`build` 单件建模 9 个），合起来覆盖第三章的 27 个步骤。
- 每个可见节点后面都跟一个确认关（`gate_<节点>`），确认方式每次现读，所以运行中切换托管方式马上生效。
- 付费或耗时的外部调用都用 `ctx.once` 记账：做过的直接取结果；做到一半进程没了，就停下来问人，不会悄悄重做、重复花钱。
- 确认刚登记、运行还没标成“等你确认”的那一瞬间就被回答，也能继续往下走（`_settle` 会再查一次）。

**手工微调**
- 所有工具共用一种 `EditOp` 记录：零件、贴图、活动关节、形状、弯曲，都走 `edits.apply_to_glb`。先改零件和贴图，再按顺序做形状和弯曲，每一步都在上一步的结果上做。
- 形状和弯曲不在应用前实时预览，点「应用」后才看到结果。
- 新增查询接口：`/edits/inspect/edges`（哪些棱角糊了）、`/edits/inspect/bend`（哪些关节一弯就撕裂）、`/edits/inspect/bend/fixes`（每个关节的几种改法，带缩略图和推荐）。运行和资产库模型都能用。
- 弯曲工具不写死任何身体部位，关节名和弯曲方向都从模型自己的骨架读出来。左右对称的另一侧按位置找，不靠名字。
- 撕裂上限（2.4 倍）、形状护栏（凸起和轮廓变化各 25%）都还没用真实模型校准过。

**四个工坊的流程图**
- 特效：设计 → 贴图 → 预览 → 确认（关键处停）→ 烘焙 → 导出。给评审看的接触表是后端光栅化画的，不是界面里的 WebGL 效果，只是近似。
- 动作：来源 → 套到角色 → 审片（关键处停，12 帧，每帧正面和侧面）→ 打包 → 导出；审片没过会按问题类型自动选“再套一次（贴地、防穿模）”或“修骨架”，修不了的照原样交付并列入没把握清单。
- 音效：设计 → 合成 → 试听（关键处停，几个候选里挑一个）→ 母带 → 导出。打分用现有的听感评审，及格线和评审提示里的“5 分可用”一致（有测试保证两边不走样）。
- 场景：编排 → 抽帧 → 审阅（关键处停，每帧可写批注）→ 导出；批注交给现有的“AI 改这一帧”，每条只问一次 AI。抽帧画面里角色是静止的，不播放动作。

**谁来做、谁来接手**
- 特效和动作：用一句话新建，仍然交给用户自己的编程 Agent（底部指令栏，“交给 Agent”）。工作流的设计/来源步骤用的是应用内置的规划器，不是用户的 Agent，所以不拿它来替代 Agent。
- Agent 做好或改好之后，用户点“审核后烘焙”（特效）或“审核后导出”（动作），工作流才接手：特效带着现成的方案从贴图开始，跳过重新规划；动作从套到角色开始。
- 音效：生成按钮本来就是内置合成器，现在直接走工作流（设计 → 合成 → 试听挑选 → 母带 → 导出），没有换掉谁。

**工作流复查与补充**
- 在「设置 → 审批与通知」填写 Token 上限，留空表示不限。旧设置里的 Tripo、Meshy 额度不再触发暂停。交付模型的面数要求仍独立生效。
- 返工按部件记录重做起点和批注。流程图按实际分支连线，跳过的步骤不提供空产出，回退时清除上一次的交付结果。
- 运行中的模型和资产库模型都可以用一句话生成修改建议。建议通过同一套操作校验，确认应用后才写入版本。
- 试转关节时，视窗会抽样更新穿插提示。应用时仍由后端复查。
- 贴图工具支持吸管和仿制。桌面端可选择 PNG 存放位置，用系统默认程序打开。把修改保存回同一个文件，变化的区域会作为独立图层带回。停止同步后仍可撤销，切换材质或工具时同步结束。若默认程序只能看图，可用其他编辑器打开同一文件。
- 回归入口见 `.github/workflows/workflow-review.yml`。真实音效测试使用内置合成器，刷新后选用第二个变体并核对导出来源。其他工坊的外部服务使用测试替身，真实服务和素材仍需单独验收。

**后续工作**
- 接缝移动、锐度和纹理方向、AI 重画贴图延后。
- 粗模轮廓的及格线（`IOU_PASS`）还没用真实图片校准。
