# 给修改本仓库的编程 Agent

本文件约束在仓库里写代码、修改提示词、维护 Skill、编写测试和做代码审查的 Agent。适用于所有工坊、共享模块、工具和导出端。

用户会用它做我们没见过的内容。只对某个样例生效的写法、靠名字猜的规则、掩盖失败的兜底，都会让验收看起来通过，却在别的内容上悄悄出错。下面的规则都为了避免这一点；没写到的情况按这个目的判断。

## 禁止把个案写进产品

- 用户给出的样例、参考作品、截图、失败资产和验收题用于暴露能力缺口。禁止为了让其中一项通过，在产品代码里写只对它生效的分支、查表、固定参数、模板或补丁。
- 禁止按提示词里的词、正则、名称、项目、文件名、素材 ID、测试编号或相似特征猜测创作意图，自动拼装内容、选择配方或覆盖设计结果。同样的判断换个地方也不行：配置、数据表、提示词、Skill、前端、工具、兼容逻辑、异常回退、导出器。
- 禁止为某一种现象、物体或题材加专门能力，包括字段、参数、图层类型、检查，以及提示词和 Skill 里的配方。例如只为火焰会熄灭加一个“剩余热度”，只为贴地的东西加一个“位置取底面”，或在 Skill 里写“火焰该用哪组数值”。换一个中性的名字不改变它是专门能力。能力按怎么画、怎么动来定义；先用现有能力的组合去做，确实做不到、并且互不相干的内容都缺它时，才是能力缺口。能力必须是底层的、通用的，像建模里的法线一样不归属于哪一类内容。进入模型上下文的字段和说明同样如此：专门的参数会限制模型发挥，Skill 只说明每个参数起什么作用。
- 禁止因其他对象恰好存在、排列靠前、时间重叠而擅自建立创作关系。需要依赖时，使用明确的来源标识和关系。隐藏、重排、删除对象时不得悄悄换绑。
- 不为保留旧样例的观感或让旧断言通过而保留特殊路径。不得用预设成品、默认题材、换色复制或静默降级掩盖缺字段、模型失败或能力不足。
- 具体案例只放在隔离的测试数据或设计文档中。禁止生产代码导入测试夹具、按验收样例分配答案，或把案例附加到运行时指令中。

## 产品不限制模型的发挥

产品是一套引导步骤的工作流：给步骤、给工具、说明每个参数起什么作用。做成什么样由负责设计的模型按用户的要求决定。

- 每次都会发给模型的文字（提示词、Skill、工具说明、复核的问题、模型会读到的报错）只写事实：结果拿去做什么、怎样被读取，参数的单位和作用，哪些在技术上做不到、原因是什么。
- 不写怎样才好看、自然、专业、常见，不写该有几个、多大、多长、什么角度、放在哪里、留多少空、什么颜色和风格，也不写配方和对审美的提醒。“黑色的地方不显示”是事实，“画在中间，四周留空”是替模型做决定。
- 取值范围、列表长度、顺序要求和拒绝，只在某个算法、文件格式、显卡、内存或费用需要时才加，并在模型看得到的地方写明原因。
- 结果不好时，先看产品告诉了模型什么、挡住了它的什么，再说是模型的问题。

## 禁止别名表和按名字识别

- 禁止同义词表、别名表、术语表，以及把词、前缀、后缀、大小写变体或其他语言的写法映射到规范名或含义的规则。接口只接受规范名，不认识的值报错并列出允许的取值。
- 同一个参数只有一个键名。禁止写 `payload.get("vfxItems") or payload.get("items")` 这类两种键名都收的读取；改名时把所有调用方一起改掉。
- 禁止按骨骼、材质、对象、部件、片段、文件、素材的名字推断它是什么或该怎么处理，包括包含匹配、前后缀匹配、分词和正则。对应关系来自显式数据：用户保存的映射、协议自带的数据（如 VRM 扩展）、生产方写入的元数据，或调用方明确选定的引擎标准表（按标准名精确对应）。都没有时报错，说明缺哪一项、去哪里补。
- 禁止用正则或关键词解析自然语言指令来决定操作。自然语言由负责设计的模型转成结构化结果，程序只校验和执行结构化结果。模型不可用时报错，不退回规则解析。

## 禁止静默兜底

- 用户或 agent 要求的操作失败、或必需的输入缺失时，必须让调用方看到错误。禁止吞掉异常后照常返回、返回空值，或换成别的结果冒充成功，例如原始输入、旧文件、占位图或占位模型、第一个对象、整个场景、默认素材。检查或复核没有得到结果时按未通过处理，不得算通过。
- 禁止给缺失的创作或语义字段补默认值，例如类别、颜色、风格、主题、题材、模板、骨骼、手势、尺寸、目标对象、声音类别。不认识的枚举值同样报错，不得映射成默认值。字段缺失时，"不做这一项"只在它本身不改变内容时可以接受，例如未指定手势就不动手指。
- 可选步骤失败后流程可以继续，但必须写进用户或 agent 能看到的结果，例如 warnings 或 notes，不能只写日志。前端由用户发起的请求失败时要显示错误，不得静默保留旧数据。
- 只允许吞掉以下几类失败：
  - 不影响任何结果的收尾：删临时文件、关闭句柄、结束已退出的进程；
  - 能力或环境探测，且探测结论本身会展示给用户；
  - 重试中途的失败，且最后一次仍失败时会报错；
  - 外部数据或本地记录里的坏条目，跳过并在结果里计数、说明。一条坏记录不得让整个列表、服务或应用启动失败，也不得挡住能修复它的操作。
- 分页大小、超时、数值容差这类中性默认值可以保留，但要写在接口契约里。

## 禁止没有必要的隐形限制

- 不为“看起来整齐”加上限，例如一篇文档最多多少行、一段文字最多多少字、一次最多几个。只有现在就成立的原因才加：服务商或文件格式自己的限制、显卡、内存、磁盘、我们要付的钱、不加就停不下来。
- 用户会碰到的上限和时限都写在 `core_daemon/data/const.json`，带名称、单位和原因，代码里用 `const("组.名称")` 取，不另写数字，不用环境变量覆盖。它们显示在「设置 → 运行限制」，用户可以改，改完下一次用到时生效，所以用到时再取，不在模块加载时取一次。随文件大小加长的时限用 `const.time_for`，等久了的报错用 `const.took_too_long`，别的报错用 `const.shown` 写出这一项在设置里的名称。由文件格式或显卡决定的加 `"fixed": true`，只显示不能改。
- 到了上限时，报错写出上限是多少；能改的写出去哪里改。
- 内容碰到一条没有必要的限制时，删掉限制，不压缩内容去迁就它。

## 公共组件：先用，不够就扩展，不另写一套

每个工坊都会遇到的事只有一份实现。动手前先在下表和代码里找；缺能力就加到公共组件里，让所有工坊都能用，不要在工坊里再写一份。发现已有两份时，合成一份。

| 要做的事 | 用这个 |
|---|---|
| 成品素材：模型、动作、特效、音效、界面、布景、工作流、技能，免费和付费都算。清单、状态、价格、登录、解锁、下载、缩略图、导出限制 | 后端 `core_daemon/presets/`，前端取清单、解锁、下载和状态文案在 `src/presets.tsx`，接口 `/production/presets`。工坊只保留自己这类素材特有的字段（`own_fields`）和摆放、预览方式。随软件附带的素材都在 `core_daemon/presets/bundled/<类别>/<编号>/`。新增一类素材是在 `library.FAMILIES` 加一行 |
| 多步骤的生成：排队、等人确认、并行、取消、恢复、进度、子进程 | 工作流底座 `core_daemon/workflow/` 和 `src/workflow/`，约定见 `docs/WORKFLOW.md`。每个工坊只有一个自带的 `WorkflowDefinition`，新建、修改和交付都由它完成，走哪条路由输入决定；加能力是给它加步骤，用 `when` 写明属于哪几种运行。各工坊共用的步骤在 `workshop_steps.py`，阶段在 `stages.py` |
| 工作流步骤同时做几个、哪些要等内存 | `core_daemon/workflow/runtime.py` 的 `seats_for`（总数）和 `workers_for`（会起 Blender 或占大内存的），步骤只等模型或服务回答时在 `NodeSpec` 写 `waits=True` |
| 工作流里的组件依赖 | `core_daemon/workflow/dependencies.py` 的 `validate` 检查显式依赖，`ready` 找出已具备全部前置产物的任务，`affected` 找出被改动的组件和它的所有下游。`workflow/gates.py` 的 `wait_plan` 在依赖满足时分派任务，`start_children` 让输入已经齐全的子任务先开工、后面的步骤再来取结果（`peek_started` 看它做到哪里，`awaited` 和 `until` 让它只用没人等的时间多做），`other_workflow` 由目标工作流校验跨工坊的输入。工作流升级后，旧任务重新开始时由 `WorkflowDefinition.migrate_input` 迁移旧输入，再合并用户的新请求并校验 |
| 工作流进度和回看的存档索引 | `core_daemon/workflow/positions.py` 只记当前分支的步骤、时间和等待标识。进度页用 `runtime.py` 的 `_flow`，查看产物或审片时用 `_values` 读取指定存档。执行、恢复与回退仍读 LangGraph 原始状态 |
| 调用命令行 Agent、模型和生图 | `core_daemon/ai/`：让 Agent 程序干活用 `agent.py` 的 `run_agent`，只要一次会话用 `run_session`，看现在由谁来做用 `who`；有哪些程序、它们的设置和许可在 `programs.py`，怎样启动在 `commands.py`，怎样读它们的输出在 `events.py`；替谁干活（工作流步骤的 `ctx`，或不属于任何运行的 `Outside`；只拿到素材库的函数用 `here` 得到这两者之一）在 `work.py`；要一份能检查的 JSON 答案用 `answer.py` 的 `ask`，要 Agent 用工具做出东西、最后说明做了什么用同一文件的 `produce`，答案不能用时退回修改也在那里（设计另走 `core_daemon/designing.py`，它用 `ask_once` 逐次问，每次的回答自己留着），读出 JSON、改正括号和逗号在 `reading.py`；让对话渠道调用我们的函数用 `chat.py` 的 `converse`，一次只收一张图的模型由它逐张给看、记下要点，答题时还能要求再看某一张；设置页面用的接口在 `api.py`，应用启动和关闭时要做的是 `resume`、`tidy`、`close`；渠道和模型 `channels.py`、对模型服务的请求 `net.py`、画图的渠道 `image_channels.py`、没有生图渠道时请选中的 Agent 程序画图的 `agent_pictures.py`、在网页上操作 Google Flow 的 `flow/`。工坊 Agent 要的图片和视频在 `core_daemon/media.py`。包外只用 `ai/__init__.py` 列出的名字。会启动程序或联网的模块登记在 `tests/backend/ai/test_ai_in_one_place.py`，新增一处写明理由 |
| 应用启动的 Agent 会话能用我们哪些 MCP 工具 | `core_daemon/mcp_scopes.py` 的 `SCOPES` |
| 用户能看到的 Agent 会话记录：创建、进度、结束、停止、重试、删除 | `core_daemon/live_turns.py`，步骤的正文交给 `carry_out` 执行 |
| Agent 会话的文件：工作文件夹、能读和能指名的位置、用户的附件、交给工作流步骤的模型、清理没人用的文件夹 | `core_daemon/agent_files.py`。工具把新生成的预览图写到 `preview_folder` 指定的会话目录，把已归档的图片交给当前会话用 `show_picture`。跨线程的工具通过 `bind_tool_session` 和 `tool_session` 按素材库、会话目录和工具权限范围核对当前任务，建模和特效试做共用。`tool_sources` 按工具操作隔离原稿。由会话选稿的目录用 `reserve_workflow_build` 登记，工具直接交付前用 `require_direct_handoff` 核对。`publish_workflow_build` 把选定的 GLB 与脚本一同交给工作流，`workflow_build_receipt` 核对交接记录 |
| 人对一步结果的答复：打回了哪几项、每项要改什么、输入框里的话说的是谁 | 步骤用 `core_daemon/workflow/gates.py`：逐项重做用 `wishes`，一起重做用 `in_words`，只看打回了哪些用 `sent_back`；提问里没有的项在收下答复时统一拒绝。页面用 `src/workflow/review.ts` |
| 判断当前步骤或确认环节是否由人对这次失败显式重试 | 用 `core_daemon/workflow/gates.py` 的 `retrying()`。只对用户恢复的失败任务为真。新一轮、其他部件、自动重试和启动恢复各自独立。重试仍需重新执行原有检查 |
| 工坊输入框上方那一行：这次是新建、修改标记的内容，还是答复等着的结果 | `src/workflow/Marks.tsx`：`useMark` 记住标记，`Marks` 显示它和里面选中的东西；输入框是 `src/WorkshopComposer.tsx`，建模的是 `src/model/Composer.tsx`；写了还没发送的文字和附件由 `src/workflow/useBoxDraft.ts` 保存 |
| 让图像模型画一张图、做一段视频：由谁来画（设置里的生图渠道，没有时是运行或用户选中的 Agent 程序，不论是哪一个；它能不能画，问了才知道）、没人可问时停下、服务繁忙时再问、画出来不能用时重画；要方形、横的、竖的或背景透明的图时用 `Look`，画不了的渠道用 `cannot_draw` 事先问出来；参考图多过渠道一次能收的张数时，它自己把最后一张换成编号总图 | `core_daemon/ai/pictures.py` 的 `draw` 和 `film`，这次运行里已经画好的用 `drawn` 取。工作流的步骤事先看由谁来画、把渠道的提醒写给用户，用 `core_daemon/workflow/pictures.py` 的 `drawer` 和 `warn` |
| 从建模网站得到一个模型 | 工作流步骤用 `core_daemon/workflow/website_steps.py`：`generate` 开 Agent 会话、断了接着做、只有人能做的事才问人；`wait_ready` 在为它花别的钱之前先确认网站能用。Agent 在网页上能做什么、一次会话怎样开始和结束写在 `core_daemon/website_task.py`，桌面版执行这些操作的是 `desktop/providerView.cjs`，有没有登录问 `core_daemon/provider_login.py`。网站的名称和地址只写在 `core_daemon/data/websites.json`；代码、提示词和 Skill 不写任何网站的按钮、文字和路径 |
| 写成数据的工作流（工作流包）：格式、检查、可以公开的部分、由它建图 | `core_daemon/workflow/package/` 的 `read`、`front`、`definition`。一种步骤是 `core_daemon/workflow/kinds/` 里的一个文件，应用操作在 `workflow/operations/`；步骤做出的文件怎样进运行文件夹在 `package/made.py`。约定见 `docs/WORKFLOW.md` 的「工作流包」 |
| 步骤改动用户打开的场景、特效或界面稿：记下改之前的样子，重做前退回，用户后来又改过就停下说明 | `core_daemon/workflow/open_work.py` |
| 付费工作流：核对、付费、按步骤取密钥和打开、云端步骤、导出、退回 | `core_daemon/workflow/package/paid.py`；会交出成品的步骤先调用它的 `export`，约定见 `docs/WORKFLOW.md` 的「付费工作流」 |
| 核对我们的签名（技能更新、付费工作流），读公钥清单 | `core_daemon/signed.py`；每种内容有自己的用途和前缀，一种内容的签名不能用在另一种上 |
| 从加密的素材里读单个文件，不把整个文件放进内存 | `core_daemon/presets/crypto.py` 的 `Opened` |
| 人在表单里填的一项：文字、数字、选项、颜色、图片、声音、视频、文件、素材库里的模型、动作和场景，以及它们的列表 | 界面用 `src/workflow/AskedFields.tsx` 的 `FieldControl`（控件）和 `src/workflow/fields.ts`（由声明得到字段、检查填得对不对、交给后端的样子）；付费工作流的开始表单和运行中的提问用的是同一份，不认识的类型写明名称 |
| 估算游戏低模三角面数 | `core_daemon/triangle_budget.py` 的 `measure` 供建模工作流和交付栏共用。构造母版通过 `workflow/model3d/game_mesh.py` 计算原型采样和实例总数，静态 GLB 由 `engine_lods.measure_triangles` 试算。面数记录随交付存档 |
| 在页面上显示运行里的一个文件或一个值：图片、模型、声音、视频、表格、文字、记录，以及保存到用户的电脑 | `src/workflow/Shown.tsx` 的 `ValueShown`、`FileShown`、`saveRunFile`；步骤的产出、提问里要看的内容和交付的文件用的是同一份 |
| 付费工作流的开始：表单、价格、余额、发送的内容、被拒绝的原因 | `src/workflow/StartForm.tsx`（两个输入框共用）、`PaidFacts.tsx`、`PaidStart.tsx`；一次制作的状态和退回点数在 `RunControls.tsx` |
| 技能的正文 | `core_daemon/agent_skills.py`：一章用 `read_skill_layered`，整个技能用 `files_in_effect`，得到的都是本机当前生效的版本（云端更新和用户改过的章节）。不直接读随软件附带的原版 |
| 特效的格式、校验、编译和播放 | `core_daemon/vfx/`，格式只在 `vfx/schema.py` 声明一次。图层在游戏给出的模型表面上时（设计里的 `bodies`），问是哪个模型用 `schema.body_of`；网页里量一个模型的表面、按面积取点、记下粒子出生的位置用 `src/vfx/skin.ts` |
| 特效草稿的大文件 | `src/draftTextures.ts` 的 `rememberVfxData` 在写草稿前保存可持久化的贴图、网格和姿势。草稿只写摘要，由 `warmDrafts` 和 `parseDraft` 核对与恢复。付费和仅预览的预设不把设计写入此缓存 |
| 查看工作流耗时和并行程度 | `core_daemon/workflow/procs.py` 的 `span` 记录开始、结束和失败，`workflow/timing.py` 的 `report` 合并并发的时间段，`src/workflow/RunClock.tsx` 显示详情 |
| 模型按文件中姿势展开的三角形和法线 | `core_daemon/scene_design/bounds.py` 的 `primitives`，布景和特效共用。按动作时间求顶点用 `Model.placed`，已求出世界矩阵和形态权重时用 `Model.deformed`，`part_slices[(node_index, primitive_index)]` 指明顶点区间。给 `core_daemon/quality_render.py` 的 `load_scene` 传 `sources` 列表，可得到各部件的节点、网格和图元索引。它的 `posed` 将材质、法线和这一帧的顶点对应起来，`project` 把表面和辅助线按同一正交相机投影到像素中心。实际画面的裁剪和按行编号由 `core_daemon/draft_views.py` 的 `_pixels` 按 `width` 和 `height` 完成。特效里随设计保存的独立网格用 `core_daemon/vfx/meshes.py`，从素材库选用或委托建模的网格均由其中的 `dimensions` 核对版本和尺寸，`attached` 按指定版本读取，按 glTF 材质和三角面对应关系保存与展开底色用 `core_daemon/vfx/albedo.py`。按三角形包围盒分批遍历 UV 像素用 `core_daemon/scripts/studio_bakes.py` 的 `pixel_batches`，贴图烘焙和交付审查共用 |
| 按设计里的数字模拟一份流体，得到每个时刻的多少和流速 | `core_daemon/vfx/gas.py` 的 `simulate`：散开的气体由 `src/vfxSim` 在显卡上算，抱成团、会落下的由 Blender 自带的流体求解器算（`core_daemon/scripts/blender_fluid.py`）。不再往里写新的求解器 |
| 把做出来的画面和参考视频对照：密集地取帧、按区域找差别、量运动、逐个图层看它的作用 | `core_daemon/vfx/film.py`、`compare.py`、`movement.py` 只看画面，不认内容；特效的对照在 `vfx/against.py`。这些只告诉设计模型差在哪里，不打分 |
| 两版特效哪一版更像参考，没有参考时哪一版更符合要求 | `core_daemon/vfx/judge.py` 的 `nearer`：把两版同样时刻的画面和参考一起给模型看，调换顺序同时问两次，两次一致才算数，问不到就报错。不用数字代替它。有对照单图的检查时，一次修改里哪几处超出了容差、不留下，用 `vfx/sift.py` 的 `snapshots` |
| 只有文字时，在设计特效之前先画效果图：画哪几个时刻、每张画什么由模型决定，人看过再往下做 | `core_daemon/vfx/concept.py` 的 `moments` 和 `draw`；画好的图在状态里和用户给的参考图放在一起，多一个 `at`（第几秒） |
| 让图像模型画一张特效贴图：照着参考里的一块画、照着用户给的参考画、重画时看着上一张 | `core_daemon/vfx_textures.py` 的 `draw`，图片都按文件给，画图的模型从文字里知道每张是什么。从参考图或参考视频里裁出一块、把平铺在地面上的拉正，用 `core_daemon/vfx/cutout.py` |
| 界面稿的格式、校验、修改、绘制、测量和引擎导出 | `core_daemon/ui_design/`：格式只在 `schema.py` 声明一次，改动都经过 `operations.py`，出图和测量用 `look.py`，引擎包用 `engines/`。画面只由 `src/uivector/ArtboardContent.tsx` 画，工坊、导演台和后台出图用的是同一份 |
| 场景的布景：天空、灯、地面、背景、摆放和散布的物体、雾，做成各处共用的一个模型、一张天空图和一张灯表 | `core_daemon/scene_design/sets.py` 的 `build`；视图、出图和引擎包都用它的文件，不另做一份。布景里从四周来的光（天空加上地面、墙壁反射回来的）给引擎用时由 `sets.around` 算成一张图。布景里的简单形体（墙、柱、石头、树干）由 `scene_design/solids.py` 按字段算出来。随软件附带的布景（`scene_design/shipped.py`）只是这套字段的一组取值，由人或模型选用，程序里不出现它们的编号。天空和材质用的图片由 `scene_design/pictures.py` 保存 |
| 场景的画面：布景、灯和影子、角色和特效站在哪、镜头、曝光和成像、盖在上面的界面 | `src/scene/picture/`。导演台（`src/Viewport.tsx`）、后台出的图（`core_daemon/scene_design/look.py`）和缩略图都由它画，不另写灯光和后期 |
| 场景的镜头：每一帧相机在哪、看哪，以及镜头检查（被挡住、出画、相机或脚埋进地面、相机进到物体里） | `core_daemon/scene_design/camera.py` 的 `bake`；界面用 `src/scene/useTrack.ts`，Agent 用 `check_shots`，引擎包带的也是它算出的轨迹。要问布景在哪里挡住视线、某处地面多高，用 `scene_design/obstacles.py` 和 `sets.land_of` |
| 动作里脚落地的时刻和轻重；把音效库的声音排到角色和特效的这些时刻上 | `core_daemon/scene_design/steps.py` 测量，`core_daemon/sound_design/deal.py` 排成时间轴上的声音 |
| 点到网格三角面的实际距离 | `core_daemon/mesh_clearance.py` 的 `nearest_surface`，贴图烘焙按法线和投射距离取点，特效试渲染按指定图层、帧和副本测量变形后的间隔。没有合格三角面时索引为 -1，不当作距离为零 |
| 同一组变形后的顶点，不同部分的三角面是否相穿 | `core_daemon/mesh_clearance.py` 的 `surface_crossings` 按调用方明确给出的三角面分组和容差检查。只相切不算相穿。结果是相交三角面对数，不表示穿入深度。用 `SurfaceEdges.between` 计算其中多少面对在网格上相连和两组面之间的最少边数，同一实例站姿位置完全重合的顶点按同一点计算 |
| 动作上手摆的姿势（关键帧）：两帧之间怎么过渡、换到别的身体上、烘进动作、存好以后还能改、原始动作被换掉以后还在 | 规则在 `core_daemon/motion_keys.py` 和 `src/motion/poseKeys.ts`，由同一张表 `tests/motion-keys.json` 测两边；其余用 `core_daemon/motion_layer.py`，界面用 `src/motion/usePoseKeys.ts` |
| 画面上的骨骼：关节点、连线、点选；关节的名称、部位和肢体 | `src/jointMarkers.ts` 的 `JointMarkers`、`src/jointSlots.ts`。槽位和后端的骨架标准表由测试对照。动作关节对应文件中哪个节点由 `core_daemon/motion_edit.py` 的 `resolve_rig_map` 确定，前端用 `src/gltfNames.ts` 的 `rememberFileNodes` 和 `mappedNodes` 按同一份 GLB 的节点序号找回对象 |
| 声明一种让模型填写的设计格式，并逐字段校验 | `core_daemon/formats.py`：字段用 `number`、`choice`、`color` 等声明，`check` 校验并列出全部错误，模型看到的字段说明由同一份声明生成。列表里每一行有哪些字段由它的类型决定时用 `kinds` |
| 按格式声明显示和编辑设计的表单：数值、曲线、区间、选项、分组、列表、多选一 | `src/shell/FormatFields.tsx`；工坊只给字段名称、哪些字段能并存和自己格式独有的编辑器（`FieldForm`），可拖动的曲线在 `src/shell/CurvePlot.tsx` |
| 让模型给出设计、把错误退回去重写、出图给它复查；一次运行里得到的回答都留着，接着跑时只问还没有的，没能用的设计重试时重新问。给它看的图片用 `shown` 准备：每张是单独的文件、不缩小，同一段视频的画面几张排在一起；用户发来的参考图用 `references` 标名称 | `core_daemon/designing.py` |
| 用界面同一份前端代码在后台出图、出音频或测量 | `core_daemon/headless.py` 加载 `scripts/build-pages.mjs` 打包的页面，模型、特效、场景的正交或透视渲染通过 `headless.viewport` 共用排队、取消和清理。后台页面读取大文件用 `src/headlessBytes.ts` 的 `bytes` 和 `headless.serve_bytes` 分段传输。不另写一套绘制。建模逐件审查材质用 `src/model/inspectPage.ts`，通过 `src/model/lighting.ts` 与 `src/ModelViewer.tsx` 共用模型载入、材质设置和影棚灯光。`src/model/surfaceIds.ts` 按 glTF 节点和材质序号在同一相机下标出最前层表面，透光表现仍由实际画面复核 |
| 整个场景放进游戏引擎：模型、动作、特效、声音、界面、灯、天空和镜头都是引擎自己的对象，排在引擎自己的时间轴上 | `core_daemon/scene_design/engines/`。`manifest.py` 把场景一次读成一份各引擎共用的描述，单位、坐标轴和时间只在它的开头写一次；`__init__.py` 负责检查、授权、导出和发送；每个引擎一个模块，只写怎样在那个引擎里造出来。各部分的导出仍由各自的模块做，这里只引用 |
| 把成品放进用户的游戏引擎工程：认工程、目录、记录、更新、撤销、冲突 | `core_daemon/engine_place.py`；跟着别的交付走的一组文件（例如模型的材质）用它的 `beside`，前端用 `src/model/EngineDelivery.tsx` 的 `EngineFolder`、`DeliveryPlace` |
| glTF 材质在 Unity 里是什么：URP 和内置渲染管线的材质文件、贴图、着色器，认工程用的管线，写 Unity 的 YAML 文件 | `core_daemon/unity/`：`materials.py` 的 `Materials` 是唯一写材质的地方，场景和单个模型都用它；单个模型的材质用 `model.py` 的 `dress`（交付到工程）和 `package`（下载包里的 FBX），`pipeline.py` 认管线，`files.py` 写文件。着色器在 `bridges/materials/unity/` |
| glTF 材质在 Unreal 里是什么 | `bridges/materials/unreal/unreal_materials.py`，在编辑器里运行，场景和单个模型都用它；单个模型要带去的材质 GLB，和场景里的模型怎样改成导入器读得对的样子（`laid_out`、`readable`），都在 `core_daemon/unreal_materials.py` |
| glTF 材质在 Godot 里是什么 | Godot 自己的导入器读 GLB 里的材质；它摆不对的贴图（别的 UV、转过的、各有各的缩放或边缘、减弱的遮蔽）由 `core_daemon/godot_materials.py` 写进 GLB，`bridges/materials/godot/` 的导入脚本在每次导入后摆好，场景和单个模型都用它；交付的 Godot 工程包（`game_bundle.py`）在运行时读 GLB，用的是其中同一个 `surface.gd` |
| 用 FBX 交付模型时把材质分开带：每个表面都有材质、去掉贴图的 GLB、FBX 里的材质是模型的哪一个、取出贴图；读出一张贴图怎样摆在表面上（`lies`），告诉用户哪些材质在引擎里会和应用里不同（`differences`） | `core_daemon/materials_apart.py` |
| 把模型的材质读成一套套贴图，交给引擎贴图打包：每个看起来不同的材质一套，哪怕共用图片；材质里的系数、贴图怎样摆、镂空和双面都带着 | `core_daemon/texture_sets.py` 的 `of_glb`，`factors` 读取各类贴图的 glTF 系数，打包用 `core_daemon/deliver.py` 的 `pack_engine_textures`，系数已经算进图片里 |
| Unreal 里要写 C++ 才做得到的功能 | 只有一个插件 `bridges/vfx/unreal/`，特效播放器和界面控件各是其中一个模块，跟着特效和界面进工程。改了源码要一起用 `scripts/build_unreal_plugin.py` 重新编译 `bridges/vfx/unreal_built/` |
| 读写 GLB 文件：格式放得下多少、读取、写出、把很多零件一边写盘一边拼成一个大模型 | `core_daemon/glb_file.py` 的 `Document`、`read`、`write`、`Spool`，放不下时抛 `TooLarge`。模型的大小只受文件格式、内存和硬盘限制，别处不再设上限 |
| 运行一个外部程序并拿到输出：限时、取消、只留输出末尾、连子进程一起结束 | `core_daemon/run_program.py` 的 `run`；在工作流步骤里会随运行一起停，不用传停止信号；会留下别的程序的（如游戏编辑器）加 `output_to_file=True`。退出码是崩溃还是程序自己的拒绝，用 `crashed` 判断；它的输出用 `text` 读成文字 |
| 后台运行 Blender | `core_daemon/blender.py`：`run` 执行脚本，`run_source` 执行代码里的脚本文本，`compose` 先检查 Agent 的 Blender 脚本再由它计算指定变量的 JSON 值，`writes` 列出脚本必须写出的文件，没写出就报错，`changes` 列出脚本直接修改的文件，没做成就恢复原样；宿主脚本要读场景在某几帧的样子时用 `PLAY` 里的 `play`，它从场景起始帧逐帧播放，模拟才会推进；时限用 `limit` 指出是 `const.json` 的哪一项，不写秒数，`reads` 列出会让它变慢的大文件；崩溃时它自己再启动一次；`result` 取脚本报告的结果；输出不能进日志和报错时用 `private=True`；不自己拼命令行，也不自己找 Blender |
| 用户在输入框里给的图片和视频：重新开始时核对、在运行页显示、交给每个问模型或画图的步骤并说明各是什么 | `core_daemon/workflow/inputs.py` 的 `kept_pictures`、`overview`、`add_to_question`、`add_to_drawing`；收下和存档用 `core_daemon/references.py` 的 `workshop_pictures` |
| 执行 Agent 写的 Blender 脚本 | 由 `core_daemon/agent_files.py` 的 `bind_tool_session` 登记会话，`tool_sources` 按作用域和工具操作取得该会话的 `core_daemon/script_revisions.py` 的 `Sources`，供保存和按摘要读取原稿、按原行号修改。完整脚本和改过的全文都先过 `core_daemon/script_check.py`，再用 `core_daemon/blender.py` 的 `run` |
| 运行工作流包里的脚本 | `core_daemon/package_script.py` 的 `run`，在应用自己的 Python 或 Blender 里；读包时先过 `script_check.py` 的 `read_source` |
| 云端请求和账号 | `core_daemon/cloud_client.py` |
| 保留刚算过的结果，按占用字节回收 | `core_daemon/memory_cache.py` 的 `MemoryCache`，大段输入用 `digest` 作为键。值是不可变的计算结果，超出缓存的结果仍正常返回，需要时重新计算。 |
| 本地文件 | 会被同时读写的小文件用 `shared_files.py`，同一时刻只能有一处处理的任务文件夹用它的 `lease`，读不出的记录用 `damaged_files.py`，参考图和参考视频的检查与存档用 `references.py`，图片大小上限用 `image_limits.py`（模型里的贴图用它的 `open_texture`），请求里传来的文件用 `uploads.py` 的 `receive` 或 `staged` 边收边写进硬盘，写大文件前用 `storage.py` 的 `need_room` 看硬盘放不放得下，占用和清理用 `storage.py`，用户填的密钥用 `local_secrets.py` 保存 |
| 上限和时限（等多久、占多少磁盘、同时几个、退回几次、作品多大、一次给模型多少） | 数字都在 `core_daemon/data/const.json`，用 `core_daemon/const.py` 的 `const("组.名称")` 取，得到字节、秒或个数；接口在 `const_api.py`，设置页是 `src/settings/LimitsPane.tsx`。新增一项只在 JSON 里加一条，设置页自动出现 |
| 项目可编辑材质、按表面局部改色和换贴图、Blender 工程同步 | `core_daemon/material_center.py` 管版本和历史，`material_nodes.py` 处理节点、几何信息、逐通道依赖与烘焙，`material_binding.py` 核对 glTF 表面与影响范围，`material_snapshot.py` 同步工程。建模、特效与场景共用 `src/materials/MaterialButton.tsx`，用法见 `docs/MATERIAL_CENTER.md` |
| 从概念图制作可独立复用的表面、核对程序化材质与实际通道 | `core_daemon/material_tiles.py` 生成双光照样片、可编辑源和贴图，`from_afar` 画出铺开很多遍的样子，按已验收的明确版本与参数取回原图。`workflow/model3d/material_line.py` 管本次运行的临时标记和分派，以及概念图一存好就开工的材质分支和它与规划表面的对应。`src/modelInspection.ts` 的 `inspectMaterials` 供模型视图、材质中心和后台实渲共同检查无光底色、中性灰与网格法线 |
| 后台出图、审片和计算用的独立 Chromium | `core_daemon/installed_browser.py` 的 `chromium`，只用当前 Python Playwright 对应的程序或显式指定的独立 Chromium。界面测试用 `tests/chromium.mjs` 的 `testChromium`。两者均不回退到 Edge。Google Flow 的登录浏览器由 `installed_browser.find` 单独管理 |
| 项目归属、外部编辑器查找 | `core_daemon/projects.py`、`core_daemon/editors.py` |
| 动作和建模任务的进度、重开工坊后接着查看结果 | `src/useProduction.ts` 的 `useProduction`。用户指定的后续操作放在任务的 `after` 里，工坊收到 `ended` 后核对操作和目标。加入导演台前核对项目和 `src/commandBus.ts` 的 `documentId`，同一场景继续编辑时这个标识不变 |
| 接口的请求体和报错 | `core_daemon/request_body.py` 的 `RequestBody`、`core_daemon/store.py` 的 `Problem`；过一会儿会好的失败用 `Passing`，工作流步骤遇到它自动再做；要等模型或 Agent 回答的接口用 `request_body.py` 的 `while_connected`，窗口关掉后不再继续，用户想中途停下的请求在前端用 `src/coreApi.ts` 的 `stoppable` 发；前端请求走 `src/coreApi.ts`，桌面版里大的内容由 `desktop/pieces.cjs` 分段传给守护进程 |
| 检查用户填的或模型回答的单个值：文字、名称、数值范围、向量、颜色 | `core_daemon/input_checks.py`，不合格时抛 `InputError`，它的 `user_message` 给用户看 |
| 文案和翻译 | `core_daemon/i18n.py` 的 `tr`、`src/i18n.ts` 的 `t`，做法见 `docs/I18N.md` |
| 界面零件和样式 | `src/shell/`（面板、菜单、下拉、数值框）、`src/settings/shared.tsx`（设置页）、`src/workflow/ui.tsx` 与 `Popover.tsx`（弹窗、浮层）、`src/design/`（颜色、间距、按钮） |
| 工坊媒体评审 | `core_daemon/workflow/media_review.py` 负责装配完整媒体、关联评语和返工依据；看不了视频但看得到图片的通道，由它把同样的时刻逐张交过去。通过 `core_daemon/ai/` 公开的 `media_types`、`media_identity` 核对可传格式和所选通道，再用 `ask(..., media=True, identity=...)` 提问。协议编码和会话能力协商只在 AI 包内处理。 |
| 制作过程中展示的图片 | 步骤用 `ctx.log(文字, picture=文件路径)`，工具用 `core_daemon/workflow/procs.py` 的 `log`。只交本次工作生成的预览，图片按 `workflow/files.py` 的规则放进运行文件夹，`src/workflow/WorkflowProgress.tsx` 展示过程和回看，按图片所属的运行筛选，用 `ImageCompare` 对照选中的两张 |
| 在确认步骤里审片、逐帧批注和对照两版 | `core_daemon/workflow/media_review.py` 的 `Review.movie` 从同一批画面输出原速 WebM，`src/workflow/VideoReview.tsx` 通过 `Shown.tsx` 的 `useRunFile` 读取，批注由 `review.ts` 随当前问题保存，后端用 `media_review.frame_notes` 校验批注。帧号从 0 开始，按原速计算。`NodeSpec.screening` 由 `/workflow/runs/{run_id}/screenings` 提供每版的公开审片记录，`src/workflow/FilmHistory.tsx` 用同一播放器只读回看 |
| 在同一位置滑动对照两张图片 | `src/shell/ImageCompare.tsx` 的 `ImageCompare`，由调用方给出图片地址和标签，右侧也可传实时预览组件。需要临时缩放和移动对齐时传 `alignable`，各图的变换只在这一组对照中生效 |
| 沿路径逐截面缩放并旋转二维轮廓 | `core_daemon/sweep.py` 的 `profiles`，建模和特效共用。调用方给出截面位置、局部坐标系和网格连接方式 |
| 时间轴播放和三维草稿审片 | `src/Timeline.tsx` 的 `PlaybackControls` 共用播放、循环和逐帧按钮。通过 `src/workflow/reviewClock.ts` 的 `ReviewClockContext` 对齐视频与工坊的帧号，特效草稿舞台、时间轴和图层共用 `src/vfx/ReviewStage.tsx` 的 `ReviewPlayer`，不改动正在编辑的工程。审片、素材库和编辑器用 `src/vfx/InspectionControls.tsx` 选择显示通道和曝光，各自持有状态，试做也用同一个 `src/vfx/output.ts` 输出画面。待确认的特效由 `core_daemon/workflow/vfx_steps/steps.py` 的 `stage_bytes` 按这次提问的文件生成播放数据，试做和审片用同一处 `_render_with` 合成明确依赖。素材库用 `src/vfx/LibraryPreview.tsx` 打开独立预览，`src/effectThumb.ts` 的 `frameSequence` 供缩略图和预览共用取景测量 |
| MCP 直播与详情 | `src/shell/StatusLine.tsx` 的 activity 插槽和 `src/shell/McpActivity.tsx` 展示连接来源、当前操作和详情，不遮挡工坊 |
| 特效的图案处理、沿曲线拉直和弯曲、平铺接缝与路径重叠检查 | `core_daemon/vfx/images.py` 的 `_operate` 逐格烘焙，`patterns` 用同一映射检查指定层，设计会话和 `src/vfx/PatternReview.tsx` 读取同一份结果 |
| 特效模型在回答期间试做、看渲染图和选版 | `core_daemon/vfx/prototype.py` 的 `Workshop` 将临时草稿绑定到当前设计会话，脚本可多次调用 `asset` 将明确选定的 Blender 对象分别固定为网格，传 `frames` 可采样拓扑相同的多帧变形。`vfx/review.py` 的 `samples` 使用同一播放器按帧和机位出图，按阶段帧测量指定副本的网格顶点、跟随位置及与另一指定表面的距离用 `vfx/compile.py` 的 `mesh_probes`，按实际编译得到的图案核对平铺、通道和边界差异用 `vfx/images.py` 的 `patterns`，追踪原图与图案叠加中贴图引用用 `vfx/schema.py` 的 `texture_inputs` 和 `texture_names`，汇总多张试渲图使用 `designing.sheet`。只有模型明确选中的草稿会展开为普通设计并重新校验。制作脚本和当时的输入仅随选中的试做结果留在当前工作流。返工时由 `workflow/vfx_steps/steps.py` 核对版本与组件，`script_revisions.py` 的 `Sources.excerpt` 按行读取，执行前仍检查完整脚本。对话渠道通过 `mcp_compact.py` 的 `dialogue_tools` 使用同一组受会话范围约束的工具 |
| 动作的裁切、绑定、拼接和打包 | 编辑页、工作流和 MCP 从 `core_daemon/production.py` 的 `trim_motion_asset`、`retarget_motion_asset`、`sequence_motion` 入库。角色库与单独导出 GLB 共用 `core_daemon/motion_edit.py` 的 `append_clip` 写入片段 |
| 场景、引擎中的动作循环 | 片段的循环标记由 `core_daemon/motion_doc.py` 的 `clip_loop` 读取、`write_loop` 写入，素材库里的片段用 `asset_loop` 查询。新角色的初值用 `core_daemon/scene_compose.py` 的 `initial_playback`，已保存的场景保留用户选择 |
| 动作里两只脚各自的支撑高度 | `core_daemon/motion_doc.py` 的 `ground_keys`、`ground_at` 和 `write_ground` 读写片段 `extras.assetStudioGround`。每行依次为秒数和左右脚地面相对角色站姿脚底的米数，按时间线性插值，首末值向外延续。没有轨道时沿用站姿地面。镜像、变速、裁切、拼接和重定向时与动作一起处理 |

新增、改名或移动公共组件时，同一次提交里更新这张表。

## 修改方法

1. 先定位通用能力缺口，说明去掉样例名称后还需要什么能力。若无法说明，先停下当前写法并重新分析。
2. 优先复用现有工作流、全局服务和共享组件。程序负责执行明确的结构化输入、通用算法、物理和几何计算、资源与格式校验、状态恢复。保留用户明确选择的资产、参数和锁定项。自然语言里的创作决策交给负责设计的模型。
3. 新能力须可被不同内容复用。按明确的算子类型、协议版本、平台能力或用户主动选择分派是合理的。缺少必要输入时返回可定位的错误。
4. 改动接口契约（新增必填字段、改名、删除、收紧取值）时，在同一次改动里核对每一个调用方：前端、MCP 工具（`mcp_compact.py`、`mcp_workflows.py`）、工作流输入、脚本、Skill 文档、测试。扩展字段时还要核对生成、编辑、保存、恢复、预览和导出的语义。后端改成必填而界面没有传，功能就整个不可用，只测后端发现不了。
5. 删除或移动文件时，搜索整个仓库对它的引用，包括文档里的命令、脚本和打包清单。

## 仓库约定

- **这是公开仓库，推送即发布，撤不回来。** 维护者把闭源的云端仓库检出在 `private/`，本仓库已忽略该目录。不要把其中的代码、付费内容、运营工具或内部文档放进本仓库，也不要写入密钥、个人信息或本机绝对路径。测试需要外部程序时，从环境变量读取路径。
- `core_daemon/scripts/` 与 `bridges/` 里的同名脚本必须逐字节一致，改一份就同步另一份。
- HTTP 请求体继承 `core_daemon/request_body.py` 的 `RequestBody`，契约外的字段返回 422。
- 守护进程运行时读取的新文件要加进 `build/core.spec`，否则源码运行正常，安装版缺文件。
- 界面和守护进程的文案按 `docs/I18N.md` 处理。`zh-CN.source.json` 由检查脚本生成，不要手改。

## 验证

按改动范围运行，命令在仓库根目录执行：

| 改动 | 检查 |
|---|---|
| 后端 | 改了哪个模块就跑它的文件夹：`python -m pytest tests/backend/<文件夹> -n 4`（依赖见 `requirements-dev.txt`）；改了公共组件，再跑用到它的模块。`ai`：`core_daemon/ai/`、图片和视频、请模型做设计；`agents`：Agent 会话、技能、MCP、建模网站上的会话；`workflow`：底座、步骤种类、工作流包；`model3d`：建模、部件、交付、成品微调；`materials`：材质、烘焙、贴图；`motion`：动作、骨架；`vfx`：特效；`scene`：场景；`ui_design`：界面稿；`sound`：音效、场景里的声音；`presets`：成品素材、付费、授权、签名；`engines`：编辑器、发送进引擎工程；`desktop`：桌面外壳，用 `node` 运行；`base`：文件、上限、项目、设置、报错、后台 Blender。工坊自己的工作流在工坊的文件夹里。新测试看它导入哪个模块来放，文件名不能重复；共用的东西放 `helpers/`，路径从 `helpers/places.py` 取 |
| 前端 | `npm run build`；相关的 `tests/check-*.mjs`，启动参数见文件首行，没写的直接用 `node` 运行 |
| 界面行为 | `npx playwright test <文件>`；同一台机器有多个检出时各设 `PLAYWRIGHT_PORT`，否则会测到别的检出 |
| 界面速度 | `npm run test:speed`，只在电脑空闲时运行，忙的时候会拒绝测量；速度上限只写在 `tests/*.speed.ts`，不写进普通界面测试 |
| 文案 | `npm run i18n:check`（Python 要装有守护进程的依赖，用 `.venv` 或 `ASSET_STUDIO_PYTHON` 指定） |

- 测试临时文件放当前检出目录的 `.cache/tmp/`，测试库、实测存档也放在同一卷。Python 测试从 `tests/backend/conftest.py` 统一设置，Node 测试导入 `tests/test-temp.mjs`。手动启动的验证进程也给子进程设置同一目录的 `TEMP`、`TMP` 和 `TMPDIR`，避免改动系统设置。
- 带 `blender` 标记的测试要有 Blender。pytest 那边起不了 Blender、Blender 只能另外运行时（例如 GPU 服务上的 Blender 引擎），用 `tests/backend/helpers/blender_rounds.py` 分轮执行，步骤写在文件开头。
- 涉及创作决策的改动，用固定的模型返回做反例测试。改名、换措辞、加入否定或多个时间点，不得改变已给定的结构化结果；换一份结构化输入应产生相应变化。涉及关联时，覆盖多来源、无绑定、隐藏与换序。涉及异常时，验证不会偷偷代编方案。
- 保留发现问题的回归测试，并至少验证一个无关案例。不得通过放宽断言、跳过失败用例或篡改评分来掩盖问题。若旧测试依赖已删除的特例，改为验证通用契约并说明原因。

## 提交前自查

- 重读本次完整差异和受影响的调用链。新增的条件、正则、映射、字符串常量表和名字匹配，触发依据必须来自明确契约；删除为个案服务的判断。
- 逐处检查新增的 `except`、`catch`、`or 默认值`、`.get(键, 默认值)`、`??` 和枚举的 `else` 分支：要么把失败交给调用方，要么属于上面允许的几类。
- 声称"已全部清理"或"没有遗漏"时，附上可以重跑的搜索命令和剩余数量。由其他 Agent 完成的部分，自己抽查过再采信。
- 交付说明列出：清理的特例、保留的通用能力、已执行的检查及结果、未验证项。有遗漏先修复再提交。
