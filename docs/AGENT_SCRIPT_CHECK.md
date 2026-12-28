# Agent 写的 Blender 脚本：运行前的静态检查

建模工具会在 Blender 里执行 Agent 写的 Python，权限就是用户本人的权限。`core_daemon/script_check.py` 在脚本交给 Blender 之前用 `ast` 解析一遍，拒绝建模脚本用不到的东西。

**这道检查只能挡住失误和直白的尝试，不是安全边界。** Python 太动态，静态检查不可能做到完整；下面「没拦住的」一节列出了已知的缺口。决心绕过的脚本多半绕得过去。

## 哪些地方会执行 Agent 的 Python

都经过同一道检查：

| 入口 | 脚本来源 | 检查位置 |
|---|---|---|
| `model_3d(asset_preview)`（单图建模） | `params.script`、`params.script_path`，或上一版保存的脚本 | `single_asset._preview` |
| `model_3d(blender_build)` | `params.script`、`params.script_path` | `mcp_compact._require_blender_script` |
| `model_3d(blender_session)` 的 `exec` | `params.script`、`params.script_path` | `mcp_compact._require_blender_script` |
| `vfx(prototype)`、`vfx(blender_texture)` | `params.script`、`params.script_path`、`params.script_patch` 三选一。增量修改只能引用同一会话内同一工具操作已成功的原稿，按原文行号展开为完整脚本 | `blender.compose`、`vfx_textures.blender_texture` 分别在执行前对全文调用 `check_blender_script` |
| 动作设计、分段设计、`motion(check)` 和 `motion(design)` | 回答中的 `script` 或工具的 `params.script`，输入只含此前的设计数据或本段关键帧 | `motion_design.program.compute` 调用 `blender.compose`，结果再按普通动作格式和约束校验 |
| `blender_session` 的 `init`、`auto_pipeline`、`auto_refine_loop`、`param_space`，以及 `reference_to_3d` | 同上，写入会话目录里的 `patch.py` 后交给会话运行器 | 写入前检查 |

守护进程自己不执行 Agent 的 Python：`core_daemon` 里没有 `exec`、`eval`、`runpy` 之类的调用。其余启动 Blender 的地方运行的都是应用自带的脚本。Agent 传来的 `parameters` 只是以数据形式注入脚本的全局变量 `PARAMS`。

另外，所有后台 Blender 都由 `core_daemon/blender.py` 启动：

- 加了 `--disable-autoexec`，不自动运行 .blend 里的脚本、驱动表达式；
- 只拿到最小环境变量（`blender.environment`）：系统路径、显示和显卡相关、字体、`BLENDER_USER_*`、`BLENDER_SYSTEM_*`、`BLENDER_OCIO`。API Key、令牌、服务商设置、代理、MCP 连接信息都不传入。

## 拒绝什么

被拒绝时返回 422、错误码 `SCRIPT_NOT_ALLOWED`，说明行号、不允许什么、改用什么（一次最多列 6 处），脚本没有运行。

- **导入**：只允许 `bpy`、`bmesh`、`mathutils`、`math`、`random`、`numpy`（仅 `linalg`、`random` 子模块）、应用自带的 `studio_forms`、`studio_views`、`studio_uv`、`studio_bakes`、`studio_materials`，以及少数纯计算的标准库（`cmath`、`colorsys`、`itertools`、`functools`、`collections`、`operator`、`copy`、`typing`、`dataclasses`、`enum`、`statistics`、`heapq`、`bisect`、`string`、`textwrap`、`fractions`）。相对导入不允许。
- **动态执行与文件**：`eval`、`exec`、`compile`、`__import__`、`open`、`input`、`breakpoint`、`vars`、`locals`、`memoryview`；`getattr`、`hasattr`、`delattr` 整体不允许；`globals()` 只允许 `globals().get("PARAMS", {})` 这种形式。
- **内部结构**：任何双下划线属性或字符串（`__init__`、`__name__`、`__doc__` 除外），帧和代码对象属性（`tb_frame`、`f_globals`、`gi_frame`、`mro` 等），字符串格式里的 `{0.__class__}`。
- **Blender 泄露的系统模块**：属性名为 `os`、`_os`、`sys`、`_sys`、`subprocess`、`importlib`、`builtins`、`ctypes`、`socket`、`shutil`、`io`、`_bpy`、`addon_utils` 等（例如 `bpy.utils._os`、`studio_forms.os`）。
- **Blender 的脚本、插件、回调和文本块入口**：`bpy.ops.script`、`bpy.ops.wm`、`bpy.ops.text`、`bpy.ops.file`、`bpy.ops.preferences`、`bpy.ops.extensions`、`bpy.ops.image`、`bpy.ops.import_*`、`bpy.ops.export_*`、`bpy.utils.execfile`、`bpy.app.handlers`、`bpy.app.driver_namespace`、`driver_add`、`bpy.data.texts`、`bpy.data.libraries`、插件的安装与启用、`use_scripts_auto_execute`。
- **写文件**：`save`、`save_render`、`write`、`render(write_still=True)`、`render(animation=True)`、`numpy` 的 `save`、`savez`、`savetxt`、`tofile`、`memmap`；读文件的 `loadtxt`、`genfromtxt`、`fromfile`；`np.load(allow_pickle=True)`；`ctypeslib`、`f2py`、`distutils`、`as_strided`、数组的 `.ctypes`。

## 用真实脚本量过

用过往单图建模保存的 `v*/model.py`（去重后 194 份，来自内部测试和盲测各轮）跑过检查：**拒绝 0 份**。这批脚本的实际用法：

- 194 份全部 `from studio_forms import ...`；`math` 58 份，`mathutils` 13 份，`bpy` 10 份，`numpy` 8 份，`studio_views` 6 份，`bmesh` 2 份；
- 没有 `open`、`eval`、`exec`、双下划线属性；
- `globals().get("PARAMS", {})` 出现在 2 份里，所以单独允许这一种；
- `setattr(mod, key, val)`（变量名）出现在 4 份里（同一段代码的各版本），所以 `setattr` 允许变量名，字面量的双下划线名仍然拒绝；`setattr` 只能写、不能读，自己拿不到内部对象；
- `np.load('<某个路径>.npz')` 出现在 3 份里，`bpy.data.images.load('<某个路径>.png')` 出现在 5 份里，都是评测里 Agent 用命令行预先生成的贴图，所以 `load` 没有禁。这是缺口，见下。

## 没拦住的

下面每一项都已确认检查不会拒绝：

| 缺口 | 说明 |
|---|---|
| `read any image by path` | `bpy.data.images.load(路径)` 可以读磁盘上任意能解码的图片，像素之后可以进到贴图、导出的 GLB 里 |
| `np.load by path` | `np.load(路径)` 读任意 .npy/.npz（`allow_pickle` 已拒绝） |
| `endless loop` | 死循环、占满内存（`memory bomb`）只能靠超时 |
| `memory bomb` | 同上 |
| `setattr by a built name` | 变量名的 `setattr` 允许，见上 |
| `helper functions that take paths` | `studio_forms` 等应用自带模块里接收路径参数的函数按它们自己的规则走，检查不理解它们的语义 |

另外，检查只看脚本文本。脚本之外的东西不归它管：Blender 本身的漏洞、`numpy` 或 Blender 的原生扩展里的内存问题、应用自带模块的 bug。

## 已想到的绕过方式，及检查是否拦住

| 绕过方式 | 拦住了吗 |
|---|---|
| `import os`、`from os import ...`、`import os.path` | 是（导入白名单） |
| `__import__("os")`、`importlib` | 是 |
| `exec`、`eval`、`compile`，包括起别名 `f = eval` | 是（按名字，而不只是调用） |
| 全角字符写 `ｅｘｅｃ(...)` | 是（Python 解析时把标识符规范化，拿到的已是 `exec`） |
| `getattr(x, "__cla" + "ss__")` | 是（`getattr` 整体拒绝） |
| `().__class__.__bases__[0].__subclasses__()` | 是（双下划线属性） |
| `globals()["__builtins__"]`、`globals().get("__builtins__")`、`vars(bpy)` | 是 |
| 通过异常或生成器取帧：`e.__traceback__`、`g.gi_frame.f_globals` | 是 |
| `"{0.__class__}".format(x)` | 是（格式串里的属性遍历） |
| `bpy.utils._os.system(...)`、`studio_forms.os`、`studio_views.subprocess` | 是（属性名在泄露模块名单里） |
| `json.codecs.open(...)` 等经允许模块的属性走到 `codecs` | 是（`json`、`re` 不在白名单；其余允许的标准库只核对过一部分，没有穷尽） |
| `bpy.ops.script.*`、`bpy.ops.wm.*`、`bpy.ops.text.run_script`，包括 `from bpy import ops` 后的写法 | 是 |
| 驱动表达式、`bpy.app.handlers`、`driver_namespace`、文本块 | 是（并且 Blender 加了 `--disable-autoexec`） |
| 插件安装与启用、扩展安装 | 是 |
| `bpy.ops.export_scene.*` 往任意路径写 | 是 |
| 渲染写盘：`write_still=True`、`save_render` | 是 |
| `np.save`、`tofile`、`memmap`、`.ctypes`、`as_strided`、`ctypeslib` | 是 |
| `np.load(..., allow_pickle=True)` | 是 |
| 字符串拼出方法名再调用 | 只能通过 `getattr`，已拒绝；不经 `getattr` 的拼接动不了对象 |
| 用 `type(...)` 动态造类 | 不拦；没有双下划线就拿不到内部对象 |
| 用 `studio_forms` 等应用自带模块里的函数间接写文件 | 不拦（见上表） |
| 读取并渲染任意图片/npz | 不拦（见上表） |
| 死循环、内存炸弹 | 不拦，靠超时 |
| 语法错误的脚本 | 是：解析不了的脚本不运行，直接把语法错误报给 Agent（放行会让它在语法更新的 Blender 里不经检查就运行） |

## 给 Agent 的规则

规则写在建模阶段 Agent 拿到的指引里（`single_asset.GUIDE`，以及 `assetstudio-modeling` 技能的 `geometry-and-forms.md`），一两句话，不进 MCP 工具描述，不占工具描述的 token 预算。
