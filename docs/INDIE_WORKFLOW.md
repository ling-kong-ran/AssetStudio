# AssetStudio 游戏资产交付指南

## 让 Agent 从参考图交付模型

以下请求使用 MCP 的 `model_3d` 工具。文件路径指向服务所在机器。将 `--data-dir` 指向桌面端使用的 `ASSET_STUDIO_DATA_DIR`，即可同步任务进度。

### 单张概念图建模

一张概念图只确定一个相机，侧面、背面和厚度都看不到。产品先让图像模型把同一个设计重画成正、右、背、顶四张正交图，再把四张图统一到一个米制坐标系。Agent 按标尺读数建模，零件轮廓可以直接取自图纸，四张图最后投影成底色贴图。工作台上传图片后选择「单图建模」，或让 Agent 直接调用 MCP。

手头还没有概念图时，只需要用一句话描述想要的模型：Agent 会结合当前项目的风格说明和出图建议（`assetstudio://concept-guide`）先通过 `model_3d(action="concept_draft")` 提出概念图草稿，用户肉眼过目并点击「用这张建模」确认后，产品才自动创建单图建模任务（Agent 不能自行确认，详情见 [CONCEPT_DRAFTS.md](CONCEPT_DRAFTS.md)）。用户自带参考图时，产品会按同一套建议检查，结果记在任务里，不阻止建模；想先换成干净的概念图，可以让 Agent 用 `concept_draft` 的 `redraw_from` 重画一张草稿，再由用户确认。

| 档位 | 时间目标 | 最多出图 | 最多预览 | 默认三角面上限 |
|---|---:|---:|---:|---:|
| quick | 5 分钟 | 1 | 4 | 24,000 |
| balanced | 10 分钟 | 2 | 8 | 80,000 |
| premium | 20 分钟 | 3 | 14 | 140,000 |

```json
{"action":"create_asset","name":"Prop","params":{"reference":"C:/art/input.png","quality":"balanced","engine":"all","articulated":true}}
{"action":"asset_views","job_id":"sa_…","params":{"generate":true,"size":0.68}}
{"action":"asset_preview","job_id":"sa_…","params":{"script_path":"C:/work/prop.py","inventory":{"Body":"外壳；背面为推断","Lid":"盖子，后缘铰接"},"joints":{"Lid":{"type":"hinge","axis":"X","range":[-100,0]}}}}
{"action":"asset_deliver","job_id":"sa_…","params":{"review":{"Body":"四个视图均已核对；底面为推断","Lid":"开合范围已核对"}}}
```

1. `create_asset` 立即返回任务和 `turnaround.prompt`。背景色按概念图自动选择，白色物体不会画在白底上。
2. `asset_views` 取得四视图。`generate:true` 由产品通过用户配置的图像渠道出图。Agent 自己能出图时，按 `turnaround.prompt` 画好后传 `sheet_path`，也可以用 `images` 分别传四张图；缺一张、传概念图本身或同一张图传两次都会被拒绝，错误里写明是哪个视图。`size` 是最长边的米制尺寸。返回 `rulersPath`（带标尺的四视图）、`dimensions` 和 `consistency`。`consistency.trusted` 列出作为建模目标的视图。正视和右视总在其中。背视或顶视的比例与它们偏差超过 8%，或轮廓与它们对不上时，这张图不进 `trusted`，对不上的区域列在 `conflicts`。右视图和顶视图的前后方向相反时，产品把右视图左右镜像，并记在 `repairs` 里。轮廓只能看出两张图方向相反，看不出哪一张画错，所以要对照概念图确认：物体正面应在右视图的左侧、顶视图的下方。两张都反了就调用 `asset_views`，参数为 `swap_front_rear:true`。图纸画错时重画：用 `notes` 说明要改什么，或由 Agent 自己出图。预览之后也可以换图纸。按旧图纸做的版本留在任务里但不能交付，换完后再预览一次，不传脚本时重做当前选中的版本。没有四视图就不能预览：没有图像渠道、Agent 也不能出图时，任务停在这一步，错误信息和单图进度面板都会说明缺什么；配置渠道或提供画好的四视图后，对同一个任务再调一次 `asset_views` 就能继续。出图失败或没有收到结果时错误里写明原因，再调一次就重新画。
3. `asset_preview` 提交 Blender 脚本和 `inventory`。脚本使用 `studio_forms`，接口见 `assetstudio://single-concept`。一次预览约半分钟。读 `check.turnaround.sheetPath`：每个视图依次是图纸、模型和差异，红色是图纸有而模型没有，青色是模型多出的部分，最下面一行是概念图和两个斜视角。`views.<name>.match` 是忽略细小偏移后的重合率，`hints` 列出面积最大的差异。每个可信视图的重合率都达到 90 时 `ready` 为真。网格检查没有阻断项、轮廓又对上图纸（`ready` 为真）的预览才会做一次模型评审，每次评审花一次你的模型调用，所以轮廓没对上的版本不评审，`check.review` 不出现，先按各视图的差异修改。评审结果在 `check.review`：产品把概念图和模型的前、后两个斜视角拼成一张图，发给用户在设置里选的对话模型，由它给造型、表面、干净三项打 1 到 10 分，并列出最多三处问题。评审模型看不到图纸和脚本，一次约 15 到 25 秒。
4. `asset_deliver` 逐项填写 `review` 后交付，生成母版、三档 LOD、碰撞体和 Godot、Unity、Unreal 的引擎包。只交付 `ready` 并且通过模型评审（造型分达到 6 分）的版本；声明了关节的版本，关节还要在声明范围内不撞到别的部件。没达到的版本会被拒绝，拒绝信息会列出评审找到的问题或撞到的部件。没有配置对话模型、处于离线模式、模型不能识图或回复无效时，评审没有做成，不算通过（`check.review.reason` 说明原因）。`asset_deliver` 会对同一版重新评审，不用再预览；仍然做不成时返回 `REVIEW_UNAVAILABLE`，任务保留这一版，Agent 应停下来告诉用户原因。预览次数用完仍没有达标版本时任务不交付，Agent 应向用户说明还差在哪里，各版模型保留在单图进度面板里。用户可以在该面板里选一版轮廓、评审或关节（运动）未达标的模型，或评审没有做成的模型，确认后按原样交付；Agent 没有这个操作，交付记录会注明这一版由用户确认、低于哪一条线或评审为什么没有做。

#### 活动部件

游戏里会动的部件（盖子、轮子、抽屉、门）各做成一个 `Part`，轴心放在它转动的那条线上，再在 `asset_preview` 的 `params.joints` 里声明怎么动。坐标和脚本相同：米，X 向右，Y 向后，Z 向上。

```json
{"Lid":    {"type":"hinge","axis":"X","range":[-100,0]},
 "Wheel":  {"type":"spin","axis":"X"},
 "Drawer": {"type":"slide","axis":"Y","range":[-0.3,0]},
 "Latch":  {"type":"fixed","parent":"Lid"}}
```

- `hinge` 是有角度限制的转动，`range` 单位是度；`spin` 不限圈数，不写 `range`；`slide` 是沿轴平移，`range` 单位是米；`fixed` 自己不动，只跟着 `parent` 走。
- 建模时的姿态是 0，`range` 写成 `[下限, 上限]` 且包含 0。正方向按右手定则绕 `axis` 转，平移沿 `axis` 正向。后缘铰接的盖子绕 X 打开时角度为负。
- `origin` 是转轴上的一点，不写时用部件轴心。`parent` 让部件连同它的子部件一起动，不能成环。
- 旧参数 `spin_axes`（glTF 轴字母）仍可用，等同 `spin`，同一个部件不能两处都写。

每次预览后读 `check.joints`：每个关节单独在声明范围内扫过一遍（转动每 5 度、平移至少 24 步取样），其余部件留在原位。`hits` 列出撞到哪个部件、从哪个值开始，`range` 是不撞的范围。静止时就有的重叠（轴插在孔里）不算碰撞。`posesPath` 是一张图，把关节画在范围尽头，超过 6 个活动关节时先画有碰撞的，`warnings` 会说明，蓝线是静止位置，撞到的部件涂红。

`method` 说明怎么查的。部件都是封闭实体时比重叠体积（`"solid"`），增加不到较小部件体积 0.5% 的算擦过。有部件不封闭时（扫描模型、图生 3D 导入的模型）改查表面有没有互相穿过（`"surface"`），只算真穿过，贴着不算。下面这些不算碰撞：静止时就穿过的那些三角面及与之共顶点的三角面上的穿插，以及转动时离轴不超过静止时最里面那处穿插再加两个三角面宽的地方（轴插在孔里，两头的轴也算；那处穿插离轴要在部件转动半径的四分之一以内，否则不当作轴）。运动中在别处新出现的穿插才算碰撞，`hits` 里 `peakPct` 为 `null`，`crossings` 是最多时穿插的三角面对数。表面检查没有擦过的余量，一点穿插就算；一个部件整个藏进另一个部件里面、没有穿过它的表面时，表面检查看不到。三角面很大的模型（12 个三角面的盒子）静止时一旦被穿过，几乎整个都算作轴孔。检查超时、部件缺失或三角面坐标无效时关节记为未验证（`verified:false`），不阻止交付，交付包里标记为未验证。模型预设调整尺寸后，关节跟着移动和缩放；高度和宽度比例不同时，绕水平或斜轴转的关节会被拉歪，这些关节去掉并列在 `jointsDropped`。

只改关节时，用同一脚本再调 `asset_preview` 并只传 `joints`：产品对同一个模型重新检查，不重建、不消耗预览次数，预览用完后也可以；要改其他版本的关节，加 `revision`。`create_asset` 设了 `articulated:true` 的任务至少要声明一个活动关节。

交付包在 `colliders.json` 旁边写 `joints.json`（Godot 工程根目录、引擎包的 `Model/`），坐标是 glTF 世界坐标（Y 向上，米），名称与 GLB 节点和 `colliders.json` 一致。用户确认交付了有碰撞的版本时，包里写不撞的范围，并在 `declaredRange` 记下原来声明的范围。没有关节的资产不写这个文件。

已有的多部件资产也可以声明关节：`model_3d(action="joints", asset_id=…, params={"joints":{…}})`，坐标用 glTF 世界坐标；传空对象清除。桌面端读写同一份数据（`GET`/`POST /assets/{id}/joints`），之后对该资产执行 `build_game_asset` 时关节随包交付。

四视图是图像模型的推断，与概念图矛盾时以概念图为准。重合率只说明模型是否忠实于图纸，不能当作独立验收。图像渠道出图会把概念图发给该渠道，不想外发时自行提供图纸。模型评审会把概念图和模型渲染图发给你配置的对话模型；不想外发时不配置对话模型或使用离线模式，评审就做不成，每一版都要由你在单图进度面板里对照原图确认后交付。

#### 按图纸成型

坐标系为米，X 向右，Y 向后，Z 向上，地面在 Z=0。正视和背视的坐标是 (x, z)，右视是 (y, z) 且物体正面朝左，顶视是 (x, y) 且物体正面朝下。选区写成 `(u0, v0, u1, v1)`。

- `Part.form(material, axis, front=…, side=…, top=…, power=2)` 沿一根轴放样，每个截面的两个方向各取自一张能看到这根轴的图。Z 轴用正视加右视，X 轴用正视加顶视，Y 轴用右视加顶视。`power` 为 2 时截面是椭圆，4 是圆角方，10 接近方形。只给一张图时截面是圆。一行里有多段轮廓时会连成一段，四肢这类部件要分别框选。
- `Part.trace(material, view, depth=(a, b), box=…, color=…)` 把一块图纸区域连同镂空描成轮廓，沿视线方向挤出。适合车架、格栅、板件和侧面看到的轮子。`color` 只保留接近该颜色的像素。
- `box`、`cylinder`、`turn`、`pipe`、`loft`、`shell`、`patch`、`pad`、`stud`、`bore`、`slot`、`mirror`、`array` 使用世界坐标。
- `finish()` 在最后调用一次，把四张图投影成一张底色贴图。每个表面点主要取最正对它的那张图，左侧沿用右视图，底面没有图可取，保留材质颜色。

改变轮廓、有厚度、有开口或会运动的部分做成几何。面板线、贴花、磨损和表情交给贴图。图纸里带有画出来的明暗，除裸金属外粗糙度不要低于 0.5。

#### 独立单图盲测

用 `scripts/blind_asset_benchmark.py --work RUN --judge HOLDOUT --prepare SHEET` 把标准四视图中已有的左上角斜视图交给新 Agent。只给它 RUN 中的 concept.png 和独立数据目录。其余三张图留在评测目录。用 `--evaluate RUN/submit.out.json` 替换 prepare 参数，先封存 GLB 与回执摘要，再按固定轴向投影计算三视图轮廓 IoU。模型采用 Blender 正面朝 -Y、Z 向上。对抗性评测需另外设置权限隔离，两个目录本身不构成沙箱。

### 需要独立组件四视图时拆件

#### 读取整图并保留会话

在工作台选择「Agent 拆件」并附图，或调用 `task_start`，在 `params` 传 `ref_image_path` 和 `component_workflow=true`。用 `task_get` 领取任务。首次调用 `component_views` 只传 `params.task_id`，已有 `componentSetId` 时同时用它作顶层 `job_id`。后续查询和修订都保留 `params.task_id`，用最新返回的 `data.id` 更新 `job_id`。

独立运行可跳过任务登记，首次改传 `ref_image_path` 或 `ref_4view_path`。在 Windows 仓库根目录中，将一条请求保存为 UTF-8 的 `request.json`，替换示例路径后运行脚本。

```json
{"action":"component_views","params":{"ref_image_path":"C:/art/source.png"},"detail":"full"}
```

```powershell
.\.venv\Scripts\python.exe scripts/asset_mcp_client.py --data-dir C:\work\studio-data --request request.json --output result.json --interval 10
```

脚本通过 stdio 启动当前工作树的服务。每次响应都会原子替换 `result.json`。仅 `component_views` 在 `data.stage=generating` 时自动轮询，保留 `task_id` 和 `detail`，默认间隔 10 秒。等待脚本退出后再发修订。检查 `ok` 和 `data.stage`，`planning` 表示可以提交拆件方案，`incomplete` 时按 `data.errors` 修复出错的组件，`review` 时逐件看图。其他操作只调用一次。

#### 按原图列清单，再分批生成

先按功能合并为少量总成，通常只需 2 至 4 套独立图。把同一总成的小附件、装饰和活动件写入 `details`，对称件共享源图。只有遇到严重遮挡或反复串件才单独拆出。响应里的 `generationPlan` 给出独立图、复用图、镜像数和本轮最少推理次数。

`generationUsage.calls` 和 `seconds` 统计本轮已完成的图像生成次数与用时，含自动重试。`totalCalls` 和 `totalSeconds` 沿当前修订历史累加。镜像、沿用、仅复核不增加推理量。排队、未完成的进程和旧版本未记录的时间不计入。

若生成进程在中途退出，重新查询任务时会保留已完成组件，并在能确认进程退出时标为 `incomplete`。用最新的 `job_id` 提交需要重试的组件 ID 即可。其他未成功生成的组件列入 `generationPlan.deferred`，复核成功件时不会触发它们的推理。已退回的历次图片按内容摘要记录，切回旧种子无法将它们重新核准。

需要保留活动件时，在 Blender 中把各活动件的原点设在转轴处，固定细节可合并。用 `blender_build` 的 `preserve_parts=true` 保留各网格，再对相应的 `component_assets` 项指定 `preserve_nodes=true`。整组按同一包围盒变换，导出的节点各自独立，名称带组件前缀。旋转和缩放烘入几何，不保留父子层级。此时总成的 `pivotYUp` 仅作参考，实际枢轴见 `components[].nodes[].pivotYUp`。

查看 `sourcePath`、`sourceViews` 和 `assetstudio://component-views`。在 `params.inventory` 里按组件 ID 记录原图证据，包含连接件、活动件和镜像实例。ID 忽略大小写后须唯一。可以先只提交清单，再分批提交 `params.components`。下例合并这两步，数值和特征按实际原图替换。已登记任务还需在 `params` 中加入 `task_id`。

```json
{
  "action": "component_views",
  "job_id": "<最新 data.id>",
  "params": {
    "inventory": {"unit_a": "右侧独立件，端面可见八孔", "unit_b": "左侧同形镜像件"},
    "components": [
      {
        "id": "unit_a",
        "description": "只保留右侧金属件，补全被遮挡的背面，排除相邻件",
        "details": ["正面八个等距环形分布的通孔", "外缘有一圈凸起"],
        "center_y_up": [0.5, 0.5, 0],
        "size_y_up": [1, 1, 0.2],
        "view_notes": {"front": "端面正对镜头，孔口完整可数", "right": "前端朝左，显示凸缘厚度"},
        "radial_counts": {"front": 8}
      },
      {"id": "unit_b", "mirror_of": "unit_a"}
    ]
  }
}
```

- 独立件用 `description` 说明位置、形状、材质、遮挡和应排除的邻件，用 `details` 逐项列出可核对的结构。位置和尺寸以米为单位，Y 向上。仅完全对称的同件可以用 `mirror_of` 共用源件的图与复核记录。
- `view_notes` 可分别指定 `iso`、`top`、`front`、`right` 的可见面、遮挡和对齐关系。小件反复混入邻件时，给该件加 `"isolate_first":true`。模型先生成独立特写，再结合特写和完整原图生成四格。核对 `isolationPath` 与 `sheetPath`。同次修订中该选项与 `correction` 互斥。
- 仅当原图能数清居中、正对镜头、沿圆周等距分布的结构时，才在 `radial_counts` 填写 `top`、`front` 或 `right` 的数量，取 3 至 24 的整数。
- 小面积的彩色细节容易在换视角时消失。可在独立件上加 `"landmarks":[{"name":"指示灯","color":"#42ccff","views":{"front":[0,0,1,0.5,2]}}]`，仅检查正视主体上半部是否有两个相近色块。数组前四项为主体边界内的左、上、右、下相对位置，最后一项为数量。只填确实可见的角度。已有图也能补查，结果见 `check.landmarks`。高光或遮挡会影响计数，核对原图后再决定是否重绘。
- 同一任务下重复提交原配置会沿用通过基础检查的四视图。修改一个总成时，其他总成不重复推理。要从头重生，换一个 `seed`。
- 单格只有局部缺损时，给 `redraw_views` 中的视角附加 `"redraw_boxes":{"top":[[0.1,0.2,0.4,0.6]]}`。框按**模型生成的整格**宽高指定左、上、右、下的相对坐标，取值 0 至 1。框要覆盖完整缺损和连接处。选中但未提供框的视角会整格重绘。框外像素由服务端逐点复核。原始输入始终完整，不接受在原图上裁出零件。
- 局部修订后查看 `check.repairEdges`。其中 `segmentPx` 为生成图单格内的线段起止坐标，`persistent` 表示上版同位置已有高反差边。逐处检查矩形缺口和突兀截断。真有缺损时把原接缝也包含进修订框，保留底稿再补绘。合理的硬边无需返工，此项检查不会触发额外的生成。
- 普通修订会合并清单。`missingComponents` 列出未提交或已移除的件，`planChanges` 标出独立件改镜像、镜像来源变更、原有细节缺失或计数约束变更。先补回漏项。确需重新划分时，随修订提交完整的新 `inventory` 和 `replan_reason`，说明原图依据。删除已提交的组件还需用 `remove` 列出 ID。`replans` 保留变更历史。

四视图只有两个来源：服务根据完整原图逐件生成，由用户在「AI 渠道」配置的图像模型来画（图像 API Key 或生图 MCP 扩展），没有配置时请选中的 Agent 程序画；或 Agent 用自己的出图工具画好后，通过 `sheet_path` 传入。`imageRedrawAvailable=false` 表示两者都没有，此时只能用 `sheet_path`，否则组件生成会停止并提示去「AI 渠道」配置。服务不会查找本机上的任何模型，也不会改用裁片、补色、手绘或渲染图替代。

#### 复核四视图

打开 `reviewPath` 和每个 `sheetPath`，按左上斜视、右上俯视、左下正视、右下右视逐格对照原图。用户要求审阅时先展示生成图。

| 组件返回字段 | 如何处理 |
| --- | --- |
| `check.projection` | 查看三张正交图的方向和比例。`advisory` 时结合 `issues` 和尺寸核对，对称件可能有相同投影。`mismatch` 时检查 `redrawViews` 和 `correction` 的重画建议。 |
| `check.radialCounts` | 每个指定视角返回 `match`、`uncertain` 或 `mismatch`。检测只能识别重复周期，`uncertain` 时放大逐个数，记录在该格的 `review.views`。 |
| `check.requiresRegeneration` | 多格混入整机、投影或数量明确不符时，服务最多自动重试一次。仍为 `true` 时不能核准。若有误的角度被锁定，下一次修订要把它加入 `redraw_views`。 |

只提交需改的 ID。修改 `description`、`details` 或 `seed` 可从整图重生。局部修正用 `{"id":"unit_a","correction":"保留外缘，修正正面孔数","redraw_views":["front"]}`，同时参考上一版生成图与完整原图。`redraw_views` 须配合 `correction`，列出 1 至 3 格，其余格逐像素保持。仅修改位置或建模方法不会重画。

单独提交每个独立件的 `review`，用当前的 `sheetSha256` 绑定图片，记录四格所见、推断和按 `details` 原顺序逐项核对的结果。退回用 `accept:false`，须重新生成再复核。

```json
{
  "action": "component_views",
  "job_id": "<最新 data.id>",
  "params": {"components": [{"id": "unit_a", "review": {
    "accept": true,
    "sheet_sha256": "<当前 sheetSha256>",
    "views": {"iso": "凸缘连续且无邻件", "top": "厚度均匀", "front": "环上可数出八个孔", "right": "前端朝左，背面为推断"},
    "details": ["正面八孔等距，斜视可见孔壁", "右视能辨认凸缘高度"]
  }}]}
}
```

#### 装配与白模复核

查看 `componentModels[].depthConflicts` 和 `lods[].depthConflicts`。服务会在组件六个检查角度和整机各档三个斜视角检查可见表面。不同颜色的表面重叠在同一深度时，报告标出角度、像素数、采样分辨率和检查框。按框复核几何，特别留意减面后才出现的闪烁。空对象表示采样角度未发现成片冲突，字段缺失时请检查预览警告。此检查无法覆盖所有视角或同色表面。

进入 `stage=review` 后，确认所有组件已定位，并检查 `missingComponents`、`planChanges`、`errors`、`pendingReview` 四项均为空。再用 `build_game_asset` 装配，在 `params.component_set_id` 传最新参考集 ID，并指定面数预算。精修可用 `blender_build` 制作几何，再用 `"component_assets":{"unit_a":{"asset_id":"<资产 ID>","nodes":["PartA","PartB"],"preserve_nodes":true}}` 绑定到独立件。检查 `contactChecks`、轴心、整机渲染、LOD 和引擎导入。

逐件打开 `componentModels[].inspectionPath`，对照四视图检查实际 GLB 的六向彩色图和白模图。确认孔、凹槽和凸起在关闭贴图后仍可见。查看每件的 `clayRadialCounts`。`mismatch` 必须返工，`uncertain` 需放大该视角白模逐个计数。无法确认或数量不符时先修模再装配。

登记任务用 `task_complete` 提交本次装配的资产。`params.deliverables.componentReviews` 必须覆盖所有独立件，排除镜像实例。每件绑定当前 `masterSha256`，按原顺序填写近看结果。仅对所有 `uncertain` 的白模视角填写 `radialReviews`。每格只填实测整数 `count` 和计数依据 `observation`，实测值须与预期一致。没有待确认视角时省略该字段。下例假设只有正视白模的计数不确定。

```json
{
  "action": "task_complete",
  "params": {
    "task_id": "<任务 ID>",
    "asset_id": "<装配资产 ID>",
    "deliverables": {"componentReviews": {"unit_a": {
      "masterSha256": "<该件 masterSha256>",
      "details": ["正视孔口贯通，斜视可见内壁", "白模右视可辨认凸缘台阶"],
      "radialReviews": {"front": {"count": 8, "observation": "从最上方孔口顺时针数一圈，八个孔口之间均有实体分隔"}}
    }}}
  }
}
```

所有参考图都可参与建模。任务完成表示已提交核对记录，不能据此报告独立留出评分。

### 直接交付游戏资产

有多视图时优先调用 `model_3d` 的 `build_game_asset`。每次调用从本地读取一种输入，自动比较候选，只向库里发布一次选中的 LOD0。默认按 PC 中型道具的 8,000 三角面预算执行。可以传 `category` 和 `platform` 选择项目面数预算，也可以传 `budget` 直接指定。这里的平台预算只控制三角面。

```json
{"action":"build_game_asset","name":"旅行木箱","params":{"ref_4view_path":"C:/art/chest-sheet.png","target_length":1.2}}
{"action":"build_game_asset","params":{"views":{"front":"C:/art/front.png","right":"C:/art/right.png","top":"C:/art/top.png"},"budget":5000,"max_passes":3}}
{"action":"build_game_asset","params":{"views":{"front":"C:/art/front.png","right":"C:/art/right.png","top":"C:/art/top.png"},"method":"part_hull","target_length":2}}
{"action":"build_game_asset","asset_id":"glb-…","params":{"platform":"mobile"}}
{"action":"build_game_asset","params":{"source_glb_path":"C:/art/original.glb","category":"large_prop"}}
```

使用神经重建生成的多视图仍须按下节审核。批准后把完成任务的 `assetId` 作为 `asset_id` 传入。已有静态 GLB 只跑一次交付，保留母版原始字节。它没有独立参考图，缺少证据的分数为 `null`。骨骼、动画、变形目标、压缩图元和外部贴图暂不支持，请在绑定和压缩前执行。

| 返回字段 | Agent 的用法 |
| --- | --- |
| `path`、`asset.id` | 直接使用 LOD0，或用资产 ID 调用 `scene(compose)`。 |
| `masterPath` | 保留高精度源模型，继续编辑或更换预算时使用。 |
| `engineBundlePath` | 符合条件的静态 GLB 附 Unity 和 Unreal 工具包，含三档 GLB、碰撞 JSON、两个导入脚本和中文说明。可直接传入已有 GLB 或资产 ID。需要内嵌资源、独立平移节点、每个节点独占一个网格。节点名用英文字母、数字和下划线，不以数字开头，忽略大小写后须唯一。嵌套或共享网格等情况只提供 Godot 包。 |
| `projectPath`、`bundlePath` | 用 Godot 4 打开工程或解压 ZIP。拖动旋转、滚轮缩放。使用 `asset.tscn` 时连同脚本、三档 GLB 和碰撞 JSON 一起复制。发布游戏时需包含可读取的原始 GLB 和 JSON。 |
| `joints`、`jointsPath` | 资产声明过关节时才有，内容同 `joints.json`：每个关节的类型、轴、轴上一点、不撞的范围和父部件，均为 glTF 世界坐标。引擎里先把部件挂到父部件下并保持世界变换，再按关节值绕轴转动或沿轴平移。 |
| `lods`、`colliderPath` | 三档模型与 LOD0 同目录。逐档检查 `withinBudget`。碰撞点是节点局部 Y 向上的米制坐标，世界矩阵为列主序。每个网格一个凸包，空洞与凹槽可能被覆盖。 |
| `components`、`structure` | `part_hull` 结果含每件的名称、类型、几何依据、接触对象和轴心。其他路径可从报告的 `delivery.nodes` 读取节点。需要特定零件时，另用 `delivery_audit` 传入 `expected_parts` 核对。 |
| `passes`、`selectedPass`、`regions`、`renders`、`reportPath` | 查看每轮取舍及颜色、白模和误差图。报告中的图像路径相对报告目录，局部框 `bbox01` 以输入前景紧包围盒的左上角为原点，右下角为 (1, 1)。 |

多视图默认试三轮，`max_passes` 可设 1 到 3。第一轮建立基准，后续根据误差区域尝试局部加密、多视图融合或轮廓修正。窄凸条、遮挡内的框架、镜像材质和不可见底面都属于推断。程序检查减面后重新读取的 GLB，拒绝部件丢失、轴心改变、退化三角面和无效贴图 UV。LOD0 超出预算会拒绝交付，远景档若保留边界后仍然超标会给出警告。

六项指标分别衡量轮廓重合、白模棱线对内部边缘的支持、基础色匹配、对比度与接缝及 UV 拉伸、材质参数和贴图有效性、LOD0 面数及退化检查。它们不能证明材质物性真实或目标设备帧率达标。候选在相同证据下比较，若关键分项或单个视角退步超过阈值则保留之前的版本。四视图中的斜视图仅在选定版本后用于独立轮廓检查，机位采用估计值。

### 自动分件与轴心

默认用 `build_game_asset` 的 `auto`。首轮保留原始基准。基准走轮廓交集时，第 2、3 轮尝试分离独立实体，分别比较交付后的轮廓、细节、表面、纹理、材质和引擎指标。候选必须有可测提升，单个输入视角的轮廓损失不得超过 1 个百分点。自动模式可能选回单件。要求必须拆开时，在正交图重建或交付中显式传 `method=part_hull`。证据不足或导出不合格会返回 422，不发布失败候选。直接导入本地 GLB 会保留原有结构。

尽量提供正、侧、俯三个独立方向的图片。程序从多视图对齐后的实体截面、连接位置、形状突变和圆周证据判断组件。纯色正交设定图还能通过两个方向定位被遮挡的构件，再用其他相机验证前后关系。单条彩绘分界不足以拆开连续平面。分件各自封闭，隐藏接触面不投射邻件图案。报告中每轮的 `unseenColor` 记录补色、同类件借色及无证据面积，单位为表面积百分比。

读取 `components[].pivotYUp` 获取装配坐标系中的米制位置。`pivotMode` 为 `fitted_axis` 时，可结合 `axisYUp` 复核圆轴方向。`contact` 表示端部或短侧面接触中心，`bounds_center` 表示包围盒中心，`base` 表示底部原点。支撑件的轴向只描述延伸方向。接触计数 `gridFaces` 以体素面为单位，不能当作物理约束。若 `surfaceFit.partition.intersectingVoxels` 非零，内部存在穿插推断，需检查隐藏孔位。重建交付的是静态节点，不生成关节和骨骼；需要关节时先导入为资产，再按上文「活动部件」声明。

### 引擎内复核

- Godot 4 使用压缩包内的 `asset.tscn` 自动切换三档和附加碰撞。脚本为含 `COLOR_0` 的表面开启线性顶点色，贴图表面不要求有顶点色。
- Unity 使用官方 glTFast 导入各档 GLB。将工具包里的 `AssetStudioPrefab.cs` 放进 `Assets/Editor`，将模型目录放进 `Assets` 后，选中该目录并执行 **AssetStudio → Build game prefab**。脚本自动转换坐标、创建 LODGroup 和凸碰撞体。
- Unreal Engine 5 使用 Interchange 和 Python Editor Script Plugin。用工具包中的 `Unreal/import_parts.py` 导入一份 GLB 到新目录，生成 `BP_Assembly`。脚本关闭网格烘焙并按厘米还原每个组件的位置。三份 GLB 分别导入，未自动组装 LOD，碰撞由 UE 生成。

### 单张概念图的四视图推算

```json
{"action":"concept_views","name":"旅行木箱","params":{"ref_image_path":"C:/art/chest.png","target_length":1.2,"platform":"pc"}}
```

1. 从响应取 `data.id`，调用 `concept_status` 并传入 `job_id`。系统使用你在「AI 渠道」配置的图像模型，让它把概念图重画成正、右、俯三个正交视图。这一步可能持续数分钟，期间状态是 `preparing`。没有配置图像渠道时调用会直接被拒绝，不建任务。失败时读取 `error`，处理后带上 `job_id` 再调一次 `concept_views` 就能继续，已经画好的图不会重画。服务不会改走 Tripo 等 3D 供应商。
2. 到达 `review` 时向用户展示 `viewPaths` 和 `conceptWarnings`。这三个视图由图像模型重画，背面和被遮挡的结构是它的推断。没有确认就不会创建模型资产。
3. 获得用户同意后调用 `concept_approve`。传入 `params.replacements` 可替换某个视图，系统按最终的视图求交建模。任务完成后读取 `assetId` 和 `path`。

```json
{"action":"concept_status","job_id":"r3d_0123456789ab"}
{"action":"concept_approve","job_id":"r3d_0123456789ab"}
```

指定 `platform` 为 `pc` 或 `mobile` 时，结果按仓库中型道具预算检查，上限分别是 8,000 和 3,000 三角面。检查 `stats.triangles` 和 `stats.budgetMet`，超出时会在警告中说明。平台参数不会自动减面或制作 LOD。

### 已有参考视图或模型

```json
{"action":"reconstruct","params":{"ref_4view_path":"C:/art/chest-sheet.png","resolution":96,"target_length":1.2}}
{"action":"reconstruct","params":{"views":{"front":"C:/art/front.png","right":"C:/art/right.png","top":"C:/art/top.png"},"target_length":1.2}}
{"action":"reconstruct","params":{"source_glb_path":"C:/art/original.glb"}}
```

标准四视图按左上斜视、右上俯视、左下正视、右下右视排列。单独文件可提供两个至六个正交视角，至少覆盖两个垂直方向。画面应有完整物体和透明或纯色背景。最长边以米为单位，单张概念图默认 1 米，正交图默认 2 米。原始 GLB 导入时保留尺寸并比对 SHA-256。

#### 自动选择分件方法

默认 `method="auto"`。提供标准四视图，或只提供正、右、俯三个独立视图时，系统会检查跨视角配对证据。当前分件方法适用于有明显中心色区、纵向延伸并带有成对回转体或楔形附件的硬表面物体。程序用连通轮廓测主体宽度，从各个位置的可见截面估计弧度、半径和厚度。只有独立视角支持表面起伏时才添加凸缘。程序按部件命名并设置本地轴心。其他形状使用轮廓交集。单概念图仍需确认推断视角。

- `stats.surfaceFit.method` 为 `orthographic_sections` 时，程序用三个正交视角校正成对部件的位置和截面。`adjustedPairs` 记录校正数量。`proxyBefore` 和 `proxyAfter` 仅用于筛选候选几何。需要精度指标时读取最终 GLB 的 `audit.delivery`。
- 在分件放样结果里，`stats.surfaceEvidence` 记录局部结构证据。只有侧视的多级折线与俯视横向延伸相符时才重建外挑面。`ledge.supportCenters` 给出可辨识的窄支撑沿纵向的位置。`annularRelief` 记录原图上有嵌套闭合边且明暗支持倒角的候选区域，深度为估计值。图案、反光或绘制的阴影仍有可能被误判为结构。用白模复查形体，再用带材质的斜视图和参考图核对。
- `surfaceEvidence.completion` 分别记录正视和侧视中用于补全主体被挡区域的像素数和对应视图的前景占比。附件仍从原图采样。像素占比不能换算成三维表面积或还原度。
- 对轮廓交集生成的连续曲面，`contour_sweep` 在现有拓扑上拟合截面。检查 `stats.surfaceFit.applied` 和 `reason`。缺少正交视角、存在台阶或通孔、移动可能造成翻面、任一视图的截线误差增加时，保留原网格。未见的凹陷仍然无法确定。

- 查看 `audit.method` 确认实际路径。使用 `component_loft` 可要求分件放样，证据不足或导出检查失败会返回可处理的错误。使用 `visual_hull` 可强制走整块轮廓交集。自动模式尝试放样后回退时，原因在 `audit.fallbackReason`。
- `reference_parts` 和重建结果中的 `parts` 是跨视图色区。重建中的 `audit.regionCount` 统计这些色区，`audit.partCount` 统计最终 GLB 的网格节点，两者可能不同。`pairedCandidates` 另外列出镜像配对、支持证据和估计边界。成员的 `bbox01` 按各图前景外框归一，X 为横向、Y 为由前向后、Z 为由下向上。`pivot01` 是初步估计，最终 GLB 的轴心以 `audit.delivery.nodes` 的 Y 向上世界坐标为准。
- 对自定义结构，可在 `blender_build` 或 `blender_session` 的 `bake_export` 操作传入 `params.preserve_parts=true`。在烘焙前为每个要移动的对象设置名称和原点。此模式保留独立网格，可能增加绘制开销。默认仍按材质合批。`exec` 操作只需提供 `params.script` 或 `params.script_path` 其中一项。

#### 检查实际交付物

重建已包含 `audit.delivery`。复核另一个已入库或本地 GLB 时，可以调用只读的 `model_3d` 操作。

```json
{"action":"delivery_audit","params":{"source_glb_path":"C:/art/vehicle.glb","ref_4view_path":"C:/art/vehicle-sheet.png","expected_parts":5}}
{"action":"delivery_audit","asset_id":"glb-…","params":{"expected_parts":["Body","pair01_negX","pair01_posX"]}}
```

`expected_parts` 可省略，也可传预期最少网格数或节点名称数组。四视图默认使用沿 Y 轴横排的俯视图，单独视图默认使用沿 X 轴横排的俯视图，按需指定 `top_orientation` 为 `y_horiz` 或 `x_horiz`。单独传入 GLB 时可省略参考图，此时只检查网格、贴图和轴心。

使用同一批参考图复查时，把重建的 `stats.topOrientation` 和 `audit.topFlip` 分别传给 `top_orientation` 和 `flip_top`。例如 `"flip_top": [true, false]` 表示俯视图水平翻转、垂直不变。省略时默认两个方向都不翻转。

1. 用 `delivery.perViewIoU` 查看导出 GLB 的固定正交投影。对齐时保留长宽比。`stats.perViewIoU` 只表示体素构建阶段的输入一致性。斜视图用估计相机复核，见 `audit.heldOut`。投影重合度无法证明材质和遮挡结构正确。
2. 用 `delivery.structure` 查看预期部件、缺失节点与不同轴心的数量。在引擎中逐件旋转和复位以验证实际运动。`fidelity_score.structureScore` 只比较平面轮廓的孔洞、连通区域和对称性。`construction_views` 里 `right` 和 `side` 代表同一方向。
3. 查看 `mappedTextureAreaPct`、`plainAreaPct`、`zeroAreaTexturedUVs`、`degenerateTriangles` 和 `recommendations`。存在贴图坐标也可能出现投影串色，仍应检查斜视与底部。
4. `delivery.surfaceMaterials` 按网格世界空间表面积统计。对于带有来源标记的基础色贴图，`projectedAreaPct` 表示参考视图投影，`inferredAreaPct` 表示镜像、同类材质采样或推断视图。无来源标记的外部 GLB 仍可检测纹理和 UV。两类来源之和可能小于贴图总覆盖率。
5. `roughnessAreaPct`、`metallicAreaPct` 和 `normalAreaPct` 表示有效贴图覆盖的面积。读回时会抽样检查实际使用区域，极小的局部变化可能漏检。`constantMapCount` 和 `invalidMapCount` 按材质槽计数。生成的粗糙度、金属度为估计值，无可靠证据时使用标量材质。不会用颜色明暗直接生成法线。

6. 用 `delivery.nodes[].surfaceSeams` 复查同一节点内几何连续的接缝。只比较位置完全相同、方向相反、二面折角不超过 15° 的拆分边。按长度统计两端顶点法线夹角 `normalAngleDeg` 和边中点的基础色贴图通道平均差 `baseColorStep8bit`。后者采用最长边不超过 1024 像素的采样图，跳变也可能来自有意分色。没有可比边、法线或有效纹理样本时，不应视为通过。

### 无需打开导演台的场景交付

将上一步返回的资产 ID 交给 `scene`。仅提供 ID 时会自动排布，可加 `audioIds`、`vfxIds`。每次创建新场景，省略 `target` 只保存。提供 `target` 后，`path` 是导出的工程，`open` 是要打开的文件，`manifestPath` 是场景的清单，`warnings` 写明引擎里和应用里有什么不同。

```json
{"action":"compose","name":"仓库","params":{"assetIds":["<模型 ID>"],"target":"godot"}}
```

### 离线运行条件

四视图和几何工具使用核心自带的 CPU 路径。单张概念图的四视图推算需要一个可用的图像模型。图像模型在「AI 渠道」配置（图像 API Key 或生图 MCP 扩展），产品会把概念图发给该渠道。Agent 也可以用自己的出图工具画好四视图后提供。产品不会查找或启动本机上的任何生图模型。没有可用的图像模型时，`concept_views` 返回错误并提示去「AI 渠道」配置，不会用轮廓估算代替。

## 跨工坊制作

动作描述可用“然后”分隔多个片段，例如“向前走两步，然后挥手”。检查动作名、帧数、播放速度和脚部接触。只有骨架的单动作在舞台预览时会使用演示人偶。已有网格的角色保留自身外观。

特效由引擎里的播放器实时播放同一份编译结果；还没有播放器的引擎会在导出结果里写明没有带上哪些特效。特效可以下载成引擎包，也可以在特效工坊的「导出」里选好工程目录直接发送进去：再发送会更新原来的文件，场景里对它的引用保持不变；你在工程里改过的文件不会被覆盖，会列出名字。每个目录里的 `.assetstudio.json` 记录了这次交付，请和工程一起提交。直接发送到 Unreal 要先关闭编辑器，并且引擎版本要和插件编译好的版本一致。导入后检查首帧、峰值帧与末帧。音效工坊里的声音由分层的方案算出，一次可以做几条不同的，也可以导入录音，试听后入库。在导演台里给角色或特效加声音，脚步会排在脚落地的那一帧；改了动作、速度或开始的时间就重新排，自己移动过的声音不变。脚步要先知道哪些骨骼是脚：没有骨架映射的模型会提示去动作工坊补上。

UI 矢量工坊里，界面稿的内容都可以手动修改。双击画布上的文字直接改；控件在悬停、获得焦点等状态下的样子在属性面板顶部切换。把一块内容做成组件后，改组件会改到每个实例，实例自己的不同之处可以单独改回。左侧「样式」管理颜色、数值、文字样式和字体，「文字」管理各语言译文，「检查」列出看不清、点不到或走不到的地方，点一条就到那个节点。每次改动撤销一步。

游戏 UI 导出时先保存编辑，失败后可手动重试。画板按画布上正在看的尺寸和语言导出为 SVG 或 PNG，整份界面稿导出为 JSON。「交付」把整份界面或当前画板做成引擎资源包，也可以直接发送进选好的工程，再发送会更新原来的文件；发送到 Unreal 的条件和特效一样。包里是引擎自带的控件和布局容器；和工坊里不一样的地方会在结果和包内 README 里逐条列出。

分屏时拖动分隔线或用左右键调整，Enter 恢复默认比例。将资产送入导演台，确认角色变换、动作片段、目标对象、起始帧、镜头和声音，再导出。导出成独立工程，打开就能播放；也可以选好工程目录直接发送进去，它是一个可以放进关卡的场景，再发送会更新原来的文件，你改过的文件不会被覆盖。每个模型、灯、相机、特效、声音和界面都是引擎里独立的物体，名称和这里一样，由一条时间轴播放，挂点和外部点不用重新绑定。支持 Godot 4.8 以上、Unity 6000.3 以上（URP 和内置渲染管线）、Unreal 5.8 和 Blender 5.2 以上。Blender 得到一个 `.blend` 文件，里面没有特效和界面，导出前会列出来请你确认。检查目标引擎中的实际播放，尤其是挂点和音效时间。

## MCP

本地服务默认仅监听本机回环地址 `127.0.0.1`，不向外部网络暴露工作区接口或 MCP；本机客户端和本地 Agent 无需令牌即可直连。在 Windows 上，仅监听回环地址也可避免首次启动时弹出防火墙提示；只有手动开启远程 MCP 接入时才会出现系统的防火墙提示。

远程 MCP 默认关闭。在「MCP 接入中心」手动开启后，服务会在不重启的前提下启动第二个仅暴露 `/mcp` 的轻量监听（其余路径包括 `/health` 均返回 404），只绑定到本机的 Tailscale 地址（勾选局域网开关时再增加私网局域网地址，永不绑定 `0.0.0.0` 或 `::`），并始终要求通过 `Authorization: Bearer <token>` 请求头携带远程令牌。若因无头服务器或容器环境通过 `--host` / `ASSET_STUDIO_HOST` 将主服务显式绑定到非回环地址，所有来自非回环客户端的请求（含 `/mcp`）都必须携带本机工作区 Bearer 令牌。

## 本地验证

- 通过 `python -m pytest -q tests/backend/motion/test_motion_scene_workflow.py tests/backend/sound/test_scene_sounds.py tests/backend/vfx/test_vfx_engine_package.py tests/backend/ui_design/test_ui_design.py` 验证主要交付契约。
- 通过 `node tests/check-ui-editor.mjs` 验证并发编辑、失败重试与跨工坊恢复。
- 通过 `python -m build.core_entry --self-test` 或打包后的 `assetstudio-core.exe --self-test` 校验本地服务依赖和资源。
