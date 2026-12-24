# 概念图建议与概念图草稿（Concept Drafts）

当用户只用文字描述想要的 3D 模型、手头还没有概念图时，Agent 先出概念图草稿，由用户肉眼确认符合预期后再开始建模。如果用户自带了参考图，产品也会按同一套出图建议做非阻塞检查；想先换成干净的概念图时，由 Agent 用 `redraw_from` 重画成草稿。

## 1. 出图建议（单一真源）

全部规则以数据形式定义在 `core_daemon/concept_guide.py`（`RULE_SPECS`），由它统一生成：

- 界面「出图建议」弹层与接口（`GET /concept-drafts/rules`，按请求语言经 `tr()` 本地化）；
- Agent 阅读的规则说明（MCP 资源 `assetstudio://concept-guide`、`assetstudio://single-concept` 与 `assetstudio://guide` 引用）；
- 按文字描述生成概念图的提示词（`build_concept_prompt`，自动带入当前项目的 `settings.brief` 风格说明与用户备注）；
- 把已有图片重画成干净概念图的提示词（`build_redraw_prompt`，保留原设计并修正规则问题）。

| 规则 ID | 内容 | 为什么重要 | 检查方式 |
|---|---|---|---|
| `single_object` | 画面只放一个完整物体 | 多物体或变体会干扰轮廓提取 | 像素测量 + 视觉核对 |
| `whole_in_frame` | 主体完整入画并留出边距 | 贴框裁切丢失边界，过小丢失细节像素 | 像素测量 + 视觉核对 |
| `three_quarter_above` | 偏俯视四分之三视角（正面、一侧与顶面） | 推算立体比例与厚度最稳妥 | 视觉核对 |
| `even_lighting` | 均匀柔和照明，无强烈单侧光与死黑阴影；灯带与发光屏按自发光处理，允许保留 | 画进图里的明暗会留在贴图里，无法随游戏灯光变化；藏在死黑阴影里的部件只能靠猜 | 像素测量 + 视觉核对 |
| `no_ground_shadow` | 不要地面投影 | 地面投影会破坏物体底部的轮廓边界 | 像素测量 + 视觉核对 |
| `plain_background` | 纯色简洁背景，且颜色不与物体撞色 | 杂乱或与主体同色的背景会破坏轮廓边界 | 像素测量 |
| `no_overlay` | 不要文字、水印、边框或界面元素 | 文字和装饰框会被当成表面或轮廓 | 视觉核对 |
| `low_perspective` | 弱透视，避免广角畸变 | 强透视会拉歪前后比例 | 视觉核对 |
| `min_resolution` | 短边至少 1024 像素 | 分辨率不足直接影响四视图与贴图清晰度 | 像素测量 |

## 2. 图片检查（只给建议，永不阻塞）

`concept_guide.check(image, store=...)` 返回 `findings` 列表，每条包含 `ruleId`、`severity`（`note` 或 `warning`）、一句话说明 `message` 以及 `fixableByRedraw`。检查结果仅供参考，绝不拦截上传或建模。

- **无模型像素测量**（始终运行）：
  - 分辨率短边是否低于 1024 px（低于 512 px 为 `warning`，512–1023 px 为 `note`）；
  - 背景是否纯色无杂纹理（透明背景自动通过），以及主体内缘颜色是否与纯色背景过于接近（自动排除开放框架内部的透背景孔洞与抗锯齿过渡圈）；
  - 主体是否触碰画框边缘（裁切）、留白是否过窄或主体占比过小；
  - 形态学闭运算桥接细杆/天线后是否仍存在多个大面积分离物体；
  - 纯色背景下方是否存在附着在主体底部的平滑暗色低彩度地面投影；
  - 保守的单侧光照梯度检测：把主体切成 4 条水平带，仅当各条带的左右亮度中位数方向一致且差值均明显偏大时才提示，避免双色材质（如木柄+铁头、上下不同涂装）误报。
- **可选视觉核对**：当用户配置了支持识图的对话模型（沿用 `core_daemon/model_critic.py` 的 `vfx_model` 通道与 6 位防伪校验码机制）时，额外做一次固定 JSON 清单核对（文字/水印、多物体、视角方向、裁切、重阴影）；未配置、离线或没有得到有效回复时像素测量独立生效，候选图上写明画面内容没有核对和原因，不显示为符合建议。

## 3. 草稿状态与权限边界

概念图草稿存放在数据目录 `concept_drafts/cd_<hex>/`，并经 `projects.record_item(store, "concept_draft", id)` 归属当前项目。

- **图片来源**：仅来自用户配置的生图渠道（`ai_keys.generate_image_direct` / `generate_conditioned_image`，不硬编码任何本机模型或特定生图服务），或 Agent 用自带生图工具画完后交过来的本地文件，或用户上传。均不可用时，结果会直接返回规则提示词并说明请 Agent 自行出图或请用户上传。图片按渠道设置的「图片尺寸」请求一次，画小了在候选图的检查结果里说明。没有画出来时草稿回到 `waiting`，在 `drawError` 里写明渠道的答复，已经画好的候选图保留；用户点「重试」或「再来一张」再画。请求没有收到结果时，图可能已经画出并计费，只有用户看到这句话之后点的重试才会再画一次，Agent 再次提交会被拒绝。Google Flow 里还能找到的图先取回来，和它的提示词一起归到提出它的那一轮，然后再画这一轮要的图。
- **候选数量上限**：默认生成 1 张，同一轮最多 4 张，避免无节制消耗生图额度。
- **状态流转**：
  - `generating`：正在通过用户生图渠道生成候选图，期间不能确认、退回或再画。应用中途退出的，下次读取时回到 `waiting` 并说明被中断；
  - `waiting`：候选图已就绪，等待用户肉眼过目。没有任何生图渠道时，草稿卡片在确认按钮上方说明建模会停在画四视图这一步，以及去哪里配置（`viewsWarning`）；
  - `approved`：用户点击「用这张建模」确认了所选候选图，产品立即调用 `single_asset.create` 创建单图建模任务并双向记录 `singleAssetJobId` / `draftId`；
  - `declined`：用户点击「不合适…」并填写反馈说明，草稿保持打开并记录 `declineNote` 与轮次历史，等待 Agent 进入下一轮重画。
- **确认权只归用户**：`POST /concept-drafts/{id}/approve`、`POST /concept-drafts/{id}/decline`、`POST /concept-drafts/{id}/another` 仅作为桌面端受鉴权 HTTP 路由提供，不暴露为 MCP 动作（与 `/mcp/concepts/{id}/accept` 相同）。MCP 客户端只能提出草稿、追加候选图和读取状态，任何尝试经 MCP 确认或退回的请求都会被拒绝（`USER_ONLY_ACTION`）。

## 4. MCP 接口（`model_3d`）

- `model_3d(action="concept_draft", prompt="...", params={description, notes, assumption, images, count, redraw_from})`：新建概念图草稿，或带 `job_id` 为已有未确认草稿追加候选图/开启新一轮。
- `model_3d(action="concept_draft", job_id="cd_...", operation="status")`：读取草稿状态（`waiting`、`approved` 及已创建的 `singleAssetJobId`、`declined` 及用户的 `declineNote`）。
- `model_3d(action="concept_check", params={image_path})`：按出图建议检查任意本地图片并返回非阻塞建议列表。
