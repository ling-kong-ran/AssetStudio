<div align="center">

<a href="https://github.com/ling-kong-ran/AssetStudio">
  <img src="./assets/hero-banner.svg" alt="AssetStudio — 说出来，直接进引擎" width="100%" />
</a>

<br/>

[![License](https://img.shields.io/badge/License-Apache--2.0-f29e38?style=for-the-badge)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-3776ab?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![React + Three.js](https://img.shields.io/badge/React_19_+_Three.js-18181b?style=for-the-badge&logo=threedotjs&logoColor=white)](https://threejs.org/)
[![MCP Ready](https://img.shields.io/badge/MCP-工坊入口-f29e38?style=for-the-badge)](https://modelcontextprotocol.io/)
[![Engines](https://img.shields.io/badge/支持引擎-Unity_%7C_Godot_%7C_Unreal_%7C_Blender-27272a?style=for-the-badge)](#-全引擎原生交付)
[![GitHub Stars](https://img.shields.io/github/stars/ling-kong-ran/AssetStudio?style=for-the-badge&color=f29e38&labelColor=18181b)](https://github.com/ling-kong-ran/AssetStudio/stargazers)

<h3>
  <a href="./README.md">English</a> &nbsp;·&nbsp; <strong>简体中文</strong>
</h3>

<p>
  <strong>说出来，直接进引擎。</strong><br/>
  本地优先、Agent 原生驱动的一站式游戏资产工坊 —— 将自然语言、概念图与参考视频转化为<br/>
  <b>可直接进引擎的 3D 模型、骨骼动作、分层实时特效、48 kHz 音效、矢量 HUD 与精准卡帧战斗场景</b>。
</p>

<p>
  <a href="#-60-秒本地启动"><strong>快速开始</strong></a> ·
  <a href="#-五大工坊--场景导演"><strong>五大工坊</strong></a> ·
  <a href="#-桌面版发布与客户端自动更新"><strong>发布与自动更新</strong></a> ·
  <a href="#-接入你自己的-ai-agentmcp"><strong>接入 Agent (MCP)</strong></a> ·
  <a href="#-全引擎原生交付"><strong>引擎桥接</strong></a>
</p>

</div>

---

## ✨ 为什么选择 AssetStudio？

大多数 AI 游戏资产工具都是**一次性盲盒**：黏成一团的网格、扁平死板帧序列、不可编辑的 PNG 界面，以及模型、动作、特效之间彻底割裂的资产管线。

**AssetStudio** 把创作过程重塑为**本地、可审查、可局部返工的 Agent 生产工坊**：

- **🔌 原生接入你自己的 AI Agent（MCP）**：通过标准 MCP 协议直连 **Claude Code**、**Codex CLI**、**Gemini CLI**、**Antigravity** 等本地 Agent。你的 Agent 列出工坊、向工坊输入框提交请求并跟进每次运行；工坊内每一步都有多视角联系表、物理体检报告与精准局部返工。
- **🏠 100% 本地运行 · 自带算力与 Key（BYOK）**：完全运行在你的 Windows / macOS / Linux 机器上，支持自有 API Key、本机 GPU 推理与本地 Blender / Godot / Unity / Unreal 工具链，无云端锁定。
- **🎯 引擎原生直出，而非死图**：交付原生 **Unity 6**、**Godot 4.3+**、**Unreal Engine 5.8** 与 **Blender 4.2/5.2** 工程包，含 PBR 贴图、LOD、碰撞体、机械关节、HLSL/GDScript/C# 运行时玩法控制脚本，以及 **≤ 1 帧误差** 的动作-特效命中帧同步。

| 维度 | 传统一次性黑盒 AI 工具 | AssetStudio（本地 Agent 资产工坊） |
| :--- | :--- | :--- |
| **返工与迭代** | 局部有瑕疵只能整套抽卡重来 | **断点检查点局部返工**（3D 单原型重烘焙、特效单个图层或单张贴图重做、单段动作清洗） |
| **3D 结构与装配** | 整体糊成一块、无枢纽/植被/蒙皮通道 | 显式 **`rigid_assembly` / `organic_character` / `cutout_foliage`** 分派、机械关节、LOD、碰撞体与 `rig_linter` |
| **动作质量** | 脚底打滑、仅限类人、Draco 导入报错 | **GVHMR** 世界坐标动捕、**Draco/Meshopt** 透明解压、锁足 IK、双手武器挂点、**v2 非类人骨架** |
| **实时特效** | 序列帧贴片，无玩法生命周期接口 | 粒子、拖尾、网格、体积烟火和灯光在同一份可编辑设计里，由 **Godot**、**Unity** 和 **Unreal** 里的原生回放器播放，带玩法接口（播放、飞向目标、命中、淡出、跟随骨骼） |
| **跨资产联动** | 导出零散文件，手动进引擎硬拼帧号 | **场景导演**自动组装绑定角色 + 命中帧 `events[]` + 骨骼挂点特效 + 拟音，同步误差 **≤ 1 帧** |
| **自主可控性** | 闭源 SaaS 积分与云端绑定 | **Apache-2.0** 协议、100% 本地运行、**BYOK + 本机 GPU**、各工坊开放 **MCP** 入口 |

---

## 🛠️ 五大工坊 + 场景导演

1. **🧊 3D 建模工坊**：显式资产结构分派（`rigid_assembly` 刚性拆件 / `organic_character` 有机角色与 `rig_linter` 交接，站立人形可在本地**自动绑骨**：识别关节、人工确认后绑定，不含手指和表情 / `cutout_foliage` 双面镂空植被）、材质调色板补丁与纹素级做旧、结构化 `output_schema`、局部返工干跑碰撞预检与单原型增量重烘焙。
2. **🏃 动作工坊**：可插拔 3D 世界坐标视频动捕（**GVHMR** + MediaPipe）、文字生成动作有三条路：由模型设计带时间的姿势和接触、程序求解身体（`design`），本机神经模型（`local_neural`，HY-Motion / MoMask），或你自己的 HTTP 服务（`cloud_api`）、透明 **Draco / Meshopt** 解压、单/双足接触 IK 与脚踝调平、双手持械武器挂点 IK 与防穿模、v2 **非类人骨架**映射（四足、翅膀、尾巴、机械臂）及滑步/穿地/角速度突跳物理体检。
3. **🔥 特效工坊**：一份分层设计同时包含粒子、拖尾与闪电、地面图案、网格、体积烟火、灯光与震屏，并按阶段（蓄力、飞行、命中、循环）组织。只给一张参考图或一段参考视频也能开始，视频由程序拆成带时间的关键画面；火焰、爆炸、烟，以及被抛出或倾倒的重介质，可以按设计里的参数在显卡上模拟出来，成品可与参考同机位逐时刻对照。编译器把设计变成数据表，工坊和引擎回放器播放结果一致。
4. **🔊 音效工坊**：声音写成分层的方案由程序算出，可以做几条有变化的，测量响度和真峰值；能导入录音，能把脚步等声音排到场景里动作和特效的时刻上，导出 48 kHz WAV / OGG，或直接放进 Godot、Unity、Unreal 工程，成为每次随机换一条变体、音高和音量略有变化的声音。
5. **🎨 矢量 UI 工坊**：可编辑矢量游戏界面文档与 Unity / Godot / Unreal UI 资源包导出。
6. **🎬 场景导演**：将绑定角色、战斗动作（带显式命中帧事件 `events[]`）、分层特效（骨骼跟随/世界脱离，随 Godot、Unity 和 Unreal 场景导出）与拟音组装并导出至 Godot / Unity / Unreal / Blender，动作命中帧与特效触发帧误差 **≤ 1 帧**。

---

## 🏗️ 系统架构

<div align="center">
  <img src="./assets/pipeline-flow.svg" alt="AssetStudio 架构图" width="100%" />
</div>

---

## 🚀 60 秒本地启动

```bash
# 1. 克隆仓库
git clone https://github.com/ling-kong-ran/AssetStudio.git
cd AssetStudio

# 2. 安装前端依赖
npm install

# 3. 创建 Python 3.11 虚拟环境并安装核心守护进程依赖
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt   # Windows
# uv pip install --python .venv/bin/python -r requirements.txt       # macOS / Linux
.venv/Scripts/python.exe -m playwright install chromium --no-shell   # Windows
# .venv/bin/python -m playwright install chromium --no-shell          # macOS / Linux

# 4. 构建绘制特效和界面的离线页面并启动本地工坊
node scripts/build-pages.mjs
npm run dev
```

浏览器打开 **`http://127.0.0.1:5173/`** 即可开始创作，或运行 `npm run desktop` 启动 Electron 桌面端。

后台出图、审片和模拟使用 Python Playwright 配套的独立 Chromium，桌面版构建时会一起打包。界面测试使用 Node 项目配套的版本，测试前运行 `npx playwright install chromium --no-shell`。两者都不会回退到 Edge。

---

## 📦 桌面版发布与客户端自动更新

推送版本标签（`git tag v0.2.0 && git push origin v0.2.0`）即可自动触发 [`.github/workflows/release.yml`](./.github/workflows/release.yml)，在全平台构建、自检并发布 GitHub Release：

| 目标平台 | 构建环境 | 产物与增量更新清单 | 客户端自动更新 |
| :--- | :--- | :--- | :---: |
| **Windows (x64)** | `windows-latest` | `AssetStudio-<ver>-x64-Setup.exe` + `.blockmap` + `latest.yml` | ✅ 差分增量自动更新（NSIS） |
| **macOS (Apple Silicon)** | `macos-latest` | `AssetStudio-<ver>-arm64.dmg` + `.zip` + `.blockmap` + 合并 `latest-mac.yml` | ✅ 配置签名证书后自动更新 |
| **macOS (Intel)** | `macos-15-intel` | `AssetStudio-<ver>-x64.dmg` + `.zip` + `.blockmap` + 合并 `latest-mac.yml` | ✅ 配置签名证书后自动更新 |
| **Linux (x64)** | `ubuntu-latest` | `AssetStudio-<ver>-x64.AppImage` + `.blockmap` + `.deb` + `latest-linux.yml` | ✅ 差分增量自动更新（AppImage） |

打包产物默认内置 `https://github.com/ling-kong-ran/AssetStudio/releases/latest/download` 更新源（可通过仓库变量 `ASSET_STUDIO_RELEASE_FEED_URL` 或客户端「设置 → 更新」自定义国内镜像/CDN），更新过程完整保留用户资产库与版本历史。

---

## 🤖 接入你自己的 AI Agent（MCP）

标准 3D 建模工坊为每种独立零件准备并核对四视图，无人托管也会执行。同型的重复件共用一份图纸。建成后，工坊按对应视角渲染实际模型，逐角对照，返修后重新检查。补画缺失视图需要可用的生图渠道，会增加耗时和生图用量。

AssetStudio 的 MCP 服务（`stdio` 与 `streamable-http`）通过 `workflow` 工具按人的方式进入各工坊，也就是工坊的输入框：`list` 列出工坊、各工坊是否就绪（Agent 命令行、Blender、模型、生图渠道、应用窗口）和输入框接受的内容；`run` 提交请求，可同时运行多个；`runs` 查看所有运行，包括在应用里启动的；`status` 加 `detail` 查看运行的步骤、部件、待确认问题和中间产物；`cancel` 停止运行。运行中需要确认的环节在应用里由人完成。工坊内部的工具和 [`core_daemon/presets/bundled/skill/`](./core_daemon/presets/bundled/skill/) 里的技能只给 AssetStudio 在输入框背后启动的 Agent 使用。

<details>
<summary><b>⚡ Claude Code / Codex / Cursor / Antigravity MCP 配置示例</b></summary>

将以下配置添加到你的 Agent MCP 配置中（`~/.claude.json`、`.mcp.json` 或 Antigravity MCP 设置）：

```json
{
  "mcpServers": {
    "assetstudio": {
      "command": "/path/to/AssetStudio/.venv/bin/python",
      "args": ["-m", "core_daemon", "mcp", "--transport", "stdio"],
      "env": {
        "ASSET_STUDIO_DATA_DIR": "/path/to/your/assetstudio-workspace"
      }
    }
  }
}
```

> 在 Windows 上，把 `command` 设为项目内 `.venv/Scripts/python.exe` 的完整路径。JSON 中可以直接使用正斜杠 `/`。

</details>

---

## 🎮 全引擎原生交付

- **Godot 4.3–4.7+**：整个场景：模型、灯光、相机、特效、声音和界面都是独立的节点，由一个 `AnimationPlayer` 播放，可以生成独立工程，也可以直接发送进自己的工程；需要 Godot 4.8 以上。`effect.tscn` + 编译后的特效数据与回放器（`play` / `fly_to` / `trigger_hit` / `cancel` / `attach_to`）、`ALPHA_SCISSOR` / `cull_disabled` 植被、骨骼挂点，以及带 `AnimationTree`、可直接操控的角色。
- **Unity 6（URP / 内置渲染管线）**：整个场景：一个预制体和一个可以直接播放的场景，模型、灯光、相机、特效、声音和界面都是独立的物体，由一条 Timeline 播放，可以生成独立工程，也可以直接发送进自己的工程；需要 Unity 6000.3 以上，支持 URP 和内置渲染管线，不支持 HDRP。单个模型：`FBX`，材质和贴图是工程里的文件，按工程用的渲染管线（URP 或内置）写好并对应上，不支持 HDRP；Humanoid / Generic 动作、带 `Animator Controller` 且可直接操控的角色。特效：`.studioeffect` + 回放器（`Play` / `FlyTo` / `TriggerHit` / `Cancel` / `AttachTo`），支持内置渲染管线和 URP，不支持 HDRP。
- **Unreal Engine 5.8**：整个场景：一个关卡，天空、灯光和地面另成一个子关卡，由一个 Level Sequence 播放，可以生成独立工程，也可以直接发送进自己的工程。单个模型：`FBX`，材质是按它的 glTF 材质生成的材质实例，带贴图、镂空、双面和半透明；UE5 骨架动作。界面：UMG 控件蓝图。特效：`.studioeffect`（`Play` / `FlyTo` / `TriggerHit` / `Cancel` / `AttachEffectTo`）。界面和特效用同一个 C++ 插件，已带 Windows 上 Unreal Engine 5.8 的编译版，打开工程就能用；在 Mac、Linux 或其他引擎版本上，首次打开工程时编译，打包游戏时也要编译，需要先装好工具：Windows 用 Visual Studio 的 C++ 工具，Mac 用 Xcode，Linux 用 Unreal 官方的 clang 工具链。插件目前只在 Windows 上测试过。
- **Blender 4.2 / 5.2**：整个场景：一个 `.blend` 文件，角色的动作是非线性动画片段，灯光、天空和雾都是 Blender 自己的，每个镜头是绑定在时间轴标记上的相机，声音在视频序列编辑器里；特效和界面不在其中；需要 Blender 5.2 以上。`.blend`、`GLB`、自动蒙皮体检。

---

## ⭐ Star History

<div align="center">
  <a href="https://star-history.com/#ling-kong-ran/AssetStudio&Date">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=ling-kong-ran/AssetStudio&type=Date&theme=dark" />
      <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=ling-kong-ran/AssetStudio&type=Date" />
      <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=ling-kong-ran/AssetStudio&type=Date&theme=dark" width="760" />
    </picture>
  </a>
</div>

---

## 🤝 参与贡献 & 开源协议

欢迎提交 Issue 与 PR！请先阅读 [CONTRIBUTING.md](./CONTRIBUTING.md) 与 [AGENTS.md](./AGENTS.md)。

**软件本身**基于 **Apache License 2.0** 协议开源，详见 [LICENSE](./LICENSE) 与 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。

**用它导出的作品**归你使用，免费版也可以永久用于商业项目，详见[授权说明](./docs/LICENCE_TERMS.md)。
