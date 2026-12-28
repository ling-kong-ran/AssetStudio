<div align="center">

<a href="https://github.com/ling-kong-ran/AssetStudio">
  <img src="./assets/hero-banner.svg" alt="AssetStudio — Local-First, Agent-Native Game Asset Studio" width="100%" />
</a>

<br/>

[![License](https://img.shields.io/badge/License-Apache--2.0-f29e38?style=for-the-badge)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-3776ab?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![React + Three.js](https://img.shields.io/badge/React_19_+_Three.js-18181b?style=for-the-badge&logo=threedotjs&logoColor=white)](https://threejs.org/)
[![MCP Ready](https://img.shields.io/badge/MCP-Workshop_Entry-f29e38?style=for-the-badge)](https://modelcontextprotocol.io/)
[![Engines](https://img.shields.io/badge/Engines-Unity_%7C_Godot_%7C_Unreal_%7C_Blender-27272a?style=for-the-badge)](#-native-engine-delivery)
[![GitHub Stars](https://img.shields.io/github/stars/ling-kong-ran/AssetStudio?style=for-the-badge&color=f29e38&labelColor=18181b)](https://github.com/ling-kong-ran/AssetStudio/stargazers)

<h3>
  <strong>English</strong> &nbsp;·&nbsp; <a href="./README_zh.md">简体中文</a>
</h3>

<p>
  <strong>Say it, straight into your game engine.</strong><br/>
  A local-first, Agent-native production studio that turns natural language, concept art, and reference video into<br/>
  <b>engine-ready 3D assets, skeletal animations, layered real-time VFX, 48 kHz SFX, vector HUDs, and frame-synced combat scenes</b>.
</p>

<p>
  <a href="#-60-second-quickstart"><strong>Quickstart</strong></a> ·
  <a href="#-five-workshops--scene-director"><strong>Workshops</strong></a> ·
  <a href="#-mcp--agent-cli-integration"><strong>Connect Your Agent (MCP)</strong></a> ·
  <a href="#-native-engine-delivery"><strong>Engine Bridges</strong></a> ·
  <a href="#-desktop-releases--auto-updates"><strong>Releases &amp; Auto-Update</strong></a>
</p>

</div>

---

## ✨ Why AssetStudio?

Most AI asset tools give you a **one-shot black box**: unrigged blobs, flat flipbook sprites, uneditable PNG UI, and zero continuity across models, motions, and VFX.

**AssetStudio** flips the paradigm into a **local, inspectable, Agent-driven workshop pipeline**:

- **🔌 Bring Your Own Agent (MCP-Native)** — Plug in **Claude Code**, **OpenAI Codex CLI**, **Gemini CLI**, **Antigravity**, or any MCP client. Your Agent lists the workshops, submits requests to their input boxes and follows each run; the workshop renders multi-view contact sheets, inspects real geometry/kinematics/VFX frames, and surgically revises only the failing part.
- **🏠 100% Local-First & BYOK** — Runs on your own machine (Windows / macOS / Linux) with your own API keys, local GPUs (PyTorch / Embree / CUDA), and local Blender / Godot / Unity / Unreal installs. Zero cloud lock-in.
- **🎯 Deterministic Engine Delivery** — Ships native **Unity 6**, **Godot 4.3+**, **Unreal Engine 5.8**, and **Blender 4.2+/5.2** packages with PBR maps, LODs, colliders, mechanical joints, HLSL/GDScript/C# runtime controllers, and `≤ 1 frame` combat hit-sync.

| Dimension | One-Shot Black-Box AI Tools | AssetStudio (Local-First Agent Studio) |
| :--- | :--- | :--- |
| **Iteration & Rework** | Reroll entire asset from scratch on any flaw | **Checkpointed surgical rework** (single 3D module rebake, single VFX layer or texture redraw, single motion clip cleanup) |
| **3D Structure & Rigging** | Single fused mesh, broken pivots, no foliage/rig path | Explicit **`rigid_assembly` / `organic_character` / `cutout_foliage`** dispatch, mechanical joints, LODs, colliders & `rig_linter` |
| **Motion Quality** | Floating feet, humanoid-only, Draco import failures | **GVHMR** world root motion, **Draco/Meshopt** decode, foot-contact IK, 2-hand weapon sockets, **v2 non-humanoid** rigs |
| **Real-Time VFX** | Flat sprite sheets, zero gameplay lifecycle | Particles, ribbons, meshes, true volumes and lights in one editable design, replayed in **Godot**, **Unity** and **Unreal** by a native player with a gameplay API (play, fly to a target, hit, fade out, follow a bone) |
| **Cross-Asset Continuity** | Disconnected files you manually glue in engine | **Scene Director** binds character + combat hit-frame `events[]` + bone-socket VFX + foley with **≤ 1 frame** hit-sync |
| **Ownership & Extensibility** | Hosted SaaS credits & closed models | **Apache-2.0**, 100% local, **BYOK + Local GPU**, **MCP** entry to every workshop |

---

## 🛠️ Five Workshops + Scene Director

| Workshop | Core Capabilities | Key Delivery Formats |
| :--- | :--- | :--- |
| **🧊 3D Modeling** | Explicit `assetType` dispatch (`rigid_assembly` · `organic_character` · `cutout_foliage`), modular component decomposition, rigid mechanical joints (`hinge`/`spin`/`slide`/`fixed`), palette refinement & texel-space weathering, dry-run sibling clearance pre-checks, selective prototype rebake, `rig_linter` character handoff, local **auto rig** for standing humanoids (joints read from the shape, you confirm them, then bind; no fingers or faces), double-sided `MASK` alpha-cutout foliage. | `GLB`, `FBX`, `.blend`, Godot/Unity/Unreal packs (`LOD0–LOD2`, colliders, ORM PBR, `materialMapping`) |
| **🏃 Skeletal Motion** | Pluggable world-space 3D video mocap (**GVHMR** SMPL world root motion + **MediaPipe** CPU), Text-to-Motion in three ways (**designed** by the model as timed poses and contacts that a solver makes the body do, **Local Neural HY-Motion/MoMask**, **Cloud HTTP T2M**), transparent **Draco / Meshopt** GLB decompression, single/dual-leg **Foot-Contact IK** + ankle leveling, two-hand **Weapon Socket IK** + blade anti-clipping, v2 **Non-Humanoid** bone mapping (quadrupeds, wings, tails, cranes), physical kinematics linter (foot skating, penetration, angular spikes). | `GLB` (52-bone / custom), `FBX`, `BVH`, multi-clip baked character assemblies |
| **🔥 Layered VFX** | One layered design of particles, ribbons and lightning, surface patterns, meshes, ray-marched volumes, gas and thrown or poured matter simulated from the numbers of the design (WebGPU, liquids by Blender's fluid solver), lights and camera shake, in phases (wind-up, flight, impact, loop). A reference picture or video is enough to start, a video is split into timed key frames for the design model. A compiler turns the design into tables that the workshop and the engine player replay identically. | Godot 4 package (`effect.tscn`), Unity or Unreal package (`.studioeffect`): compiled tables and the player with its shaders |
| **🔊 Game SFX** | Sounds designed as layers and rendered by a program, with takes that vary, measured loudness and true peak, import of recordings, and footsteps and other sounds dealt to the moments of a motion or effect in a scene. | `48 kHz WAV`, `OGG` (bundled `libsndfile`), Godot / Unity / Unreal sounds that play their takes in turn |
| **🎨 Vector Game UI** | Screens as editable documents: components, the looks of a control in every state, the way of the focus for keyboard and gamepad, styles, translations and several screen sizes. A check names what a player cannot read, reach or see. | `SVG`, `PNG`, `JSON`, Unity/Godot/Unreal packages with the engine's own controls |
| **🎬 Scene Director** | Three-in-one combat assembly combining rigged characters, animations with explicit hit-frame events (`events[]`), layered VFX (`triggerEvent` + `follow`/`detach_at_start` bone sockets), and foley audio — verified to **≤ 1 frame hit-sync error** across engines. | One time line of the engine itself with every model, motion, lamp, camera, effect, sound and interface as an object of its own: Godot 4.8 scene, Unity 6000.3 prefab with a Timeline, Unreal 5.8 level with a Level Sequence, Blender 5.2 file (without effects and interfaces) |

---

## 🏗️ Architecture

<div align="center">
  <img src="./assets/pipeline-flow.svg" alt="AssetStudio Architecture Pipeline" width="100%" />
</div>

<details>
<summary><b>📐 View Interactive Mermaid Workflow Graph</b></summary>

```mermaid
flowchart LR
  subgraph Agents["Local AI Agents (MCP)"]
    CC["Claude Code"]
    CX["Codex CLI"]
    GM["Gemini CLI"]
    AG["Antigravity"]
  end

  subgraph Core["AssetStudio Local Daemon (Python 3.11 + FastAPI + LangGraph)"]
    MCP["MCP Server (Workshop Entry)"]
    WF["Checkpointed Workflow Graphs\n(Human-in-the-loop Review + Partial Rework)"]
    ST["Local SQLite + Content-Addressed Store"]
  end

  subgraph Workshops["Specialized Production Engines"]
    M3D["3D Solid / Organic / Foliage"]
    MOT["Motion (GVHMR / T2M / IK / Retarget)"]
    VFX["VFX (Layered Design / Compiler / Player)"]
    SFX["SFX (48 kHz)"]
    UIV["Vector UI Studio"]
    SCN["Scene Director (Hit-Frame Sync)"]
  end

  subgraph Delivery["Native Engine Bridges"]
    GD["Godot 4.3+"]
    UN["Unity 6"]
    UE["Unreal Engine 5.8"]
    BL["Blender 4.2 / 5.2"]
  end

  Agents --> MCP --> WF
  WF <--> ST
  WF --> M3D & MOT & VFX & SFX & UIV
  M3D & MOT & VFX & SFX --> SCN
  M3D & MOT & VFX & UIV & SCN --> Delivery
```

</details>

---

## 🚀 60-Second Quickstart

### Prerequisites
- **Node.js** `20+` (CI uses Node `22`)
- **Python** `3.11` (recommended via [`uv`](https://docs.astral.sh/uv/))
- **Blender** `4.2+` or `5.2` *(optional, required for Blender-backed 3D baking, rig linting, and Draco/Meshopt fallback)*

### Install & Launch

```bash
# 1. Clone the repository
git clone https://github.com/ling-kong-ran/AssetStudio.git
cd AssetStudio

# 2. Install frontend dependencies
npm install

# 3. Create Python 3.11 virtual environment & install core daemon dependencies
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt   # Windows
# uv pip install --python .venv/bin/python -r requirements.txt       # macOS / Linux
.venv/Scripts/python.exe -m playwright install chromium --no-shell   # Windows
# .venv/bin/python -m playwright install chromium --no-shell          # macOS / Linux

# 4. Build the offline pages that draw effects and interfaces & start the studio
node scripts/build-pages.mjs
npm run dev
```

Open **`http://127.0.0.1:5173/`** in your browser — or run the Electron desktop app with `npm run desktop`.

Background previews, reviews and simulations use the Chromium revision installed by Python Playwright. The desktop build includes it. Browser tests use the Node project's own revision. Install it with `npx playwright install chromium --no-shell` before running those tests. Neither path falls back to Edge.

---

## 📦 Desktop Releases & Auto-Updates

Every tagged release (`git tag v0.2.0 && git push origin v0.2.0`) automatically runs [`.github/workflows/release.yml`](./.github/workflows/release.yml) across all four native targets:

| Platform | Runner | Installers & Update Metadata | In-App Auto-Update |
| :--- | :--- | :--- | :---: |
| **Windows (x64)** | `windows-latest` | `AssetStudio-<ver>-x64-Setup.exe` + `.blockmap` + `latest.yml` | ✅ Delta auto-update (NSIS) |
| **macOS (Apple Silicon)** | `macos-latest` | `AssetStudio-<ver>-arm64.dmg` + `.zip` + `.blockmap` + merged `latest-mac.yml` | ✅ Auto-update when signed (`MAC_CSC_LINK`) |
| **macOS (Intel)** | `macos-15-intel` | `AssetStudio-<ver>-x64.dmg` + `.zip` + `.blockmap` + merged `latest-mac.yml` | ✅ Auto-update when signed (`MAC_CSC_LINK`) |
| **Linux (x64)** | `ubuntu-latest` | `AssetStudio-<ver>-x64.AppImage` + `.blockmap` + `.deb` + `latest-linux.yml` | ✅ Delta auto-update (AppImage) |

Installed desktop clients ship with `https://github.com/ling-kong-ran/AssetStudio/releases/latest/download` pre-configured as the update channel (overrideable at build time via `ASSET_STUDIO_RELEASE_FEED_URL` or in **Settings → Updates** for custom HTTPS mirrors/CDNs). All user assets and version history are preserved across upgrades.

---

## 🤖 MCP & Agent CLI Integration

In the standard 3D workshop, each distinct part needs a checked four-view sheet before modeling, including in hands-off mode. Repeated instances share one drawing. The workshop renders the finished part from the corresponding directions, compares the four views, and rechecks revisions. Drawing missing views requires an image provider and incurs generation time and usage.

AssetStudio exposes an MCP server (`stdio` and `streamable-http`) whose `workflow` tool reaches each workshop the way a person does, through its input box: `list` the workshops, whether each is ready (agent CLI, Blender, models, image channel, app window) and what their boxes accept; `run` requests, several in parallel; `runs` to see every run, also those started in the app; `status` with `detail` for a run's steps, parts, review questions and intermediate files; `cancel` to stop one. Reviews a run stops for are answered in the app. The workshops' own tools and the procedural skills under [`core_daemon/presets/bundled/skill/`](./core_daemon/presets/bundled/skill/) are used by the agents AssetStudio starts behind those input boxes.

<details>
<summary><b>⚡ Claude Code / Cursor / Antigravity / Codex MCP Configuration</b></summary>

Add the following to your Agent's MCP config (`~/.claude.json`, `.mcp.json`, or Antigravity MCP settings):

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

> On Windows, set `command` to the full path of `.venv/Scripts/python.exe` inside your checkout. Forward slashes work in JSON.

**Optional Local AI / GPU Environment Variables:**
| Variable | Purpose |
| :--- | :--- |
| `ASSET_STUDIO_GVHMR_DIR` / `ASSET_STUDIO_GVHMR_CMD` | Enable world-space 3D monocular video mocap (GVHMR) |
| `ASSET_STUDIO_LOCAL_T2M_DIR` / `ASSET_STUDIO_LOCAL_T2M_CMD` | Enable local neural Text-to-Motion (HY-Motion / MoMask) |
| `ASSET_STUDIO_T2M_ENDPOINT` / `ASSET_STUDIO_T2M_API_KEY` | Connect an external HTTP Text-to-Motion API |
| `ASSET_STUDIO_BLENDER` | Pin explicit path to Blender executable |

</details>

---

## 🎮 Native Engine Delivery

| Target Engine | 3D Models & Materials | Skeletal Motion | Real-Time VFX | Combat Scene Assembly |
| :--- | :---: | :---: | :---: | :---: |
| **Godot 4.3–4.7+** | ✅ `GLB` + ORM + `ALPHA_SCISSOR` / `cull_disabled` + Colliders + LODs | ✅ Multi-clip `GLB` + `Skeleton3D`; playable character with `AnimationTree` | ✅ `effect.tscn` + player (`play/fly_to/trigger_hit/cancel/attach_to`) | ✅ A scene of its own nodes: models, lamps, cameras, effects, sounds and interfaces on one `AnimationPlayer`, as a project or sent into yours |
| **Unity 6 (URP / built-in)** | ✅ `FBX` with its materials and textures as files of the project, for URP or the built-in pipeline, whichever the project has; packages also hold `GLB`; not HDRP | ✅ Humanoid / Generic `FBX`/`GLB`; playable character with `Animator Controller` | ✅ `.studioeffect` + player (`Play/FlyTo/TriggerHit/Cancel/AttachTo`); built-in pipeline and URP, not HDRP | ✅ A prefab and a scene that plays: models, lamps, cameras, effects, sounds and interfaces are objects on one Timeline, as a project or sent into yours; Unity 6000.3 or newer, built-in pipeline and URP, not HDRP |
| **Unreal Engine 5.8** | ✅ `FBX` with material instances of its glTF materials: textures, masked, two-sided and translucent surfaces | ✅ UE5 Skeleton `FBX`/`GLB` | ✅ `.studioeffect` + C++ plugin (`Play/FlyTo/TriggerHit/Cancel/AttachEffectTo`), which also holds the UMG controls of interfaces; comes compiled for Unreal Engine 5.8 on Windows; on a Mac, on Linux and with other engine versions it is compiled when the project opens (needs the C++ tools of Visual Studio on Windows, Xcode on a Mac, Epic's clang toolchain on Linux; tested on Windows so far) | ✅ The whole scene as a level, its surroundings as a level of its own, moved by one Level Sequence: as a project of its own, or sent straight into yours |
| **Blender 4.2 / 5.2** | ✅ `.blend` + `GLB` + `import_glb.py` | ✅ Rigging, `rig_linter`, Draco decode | — | ✅ One `.blend` file: models with their actions on NLA strips, lamps, sky, haze, cameras bound to markers on the timeline and sounds in the sequencer; effects and interfaces stay out; Blender 5.2 or newer |

---

## 📂 Repository Structure

```text
AssetStudio/
├── core_daemon/              # Python 3.11 FastAPI daemon, MCP server, 3D/Motion/VFX/SFX/UI/Scene engines
│   ├── workflow/             # Checkpointed LangGraph workflows (model3d, motion, vfx, scene, ui, sfx)
│   ├── glb_codec.py          # Draco / Meshopt inspection & transparent decompression
│   ├── motion_mocap.py       # Pluggable 3D video mocap protocol (GVHMR + MediaPipe)
│   ├── motion_design/        # Motions designed as timed poses and contacts; the program solves and measures the body
│   ├── motion_t2m.py         # Text-to-motion services you connect yourself (local neural, cloud HTTP)
│   ├── vfx/                  # Effects: one compiler, played back by the workshop and the engine players
│   ├── presets/bundled/      # Finished assets that ship with the app: motions, effects, sounds, interfaces, scene sets and the Agent skills
│   └── locales/              # 13-language daemon i18n
├── src/                      # React 19 + TypeScript + Three.js studio UI (5 workshops + Scene Director)
├── bridges/                  # Native Godot, Unity, Unreal Engine 5.8 (C++ & Python), and Blender bridges
├── desktop/                  # Electron desktop shell + auto-updater
├── tests/                    # Backend pytest suites, counterexample tests & updater/packaging tests
└── build/                    # Cross-platform PyInstaller & Electron packaging specs
```

---

## 🧪 Verification & Testing

```bash
# Backend core, motion, VFX & 3D modeling tests
python -m pytest tests/backend/motion/test_motion_from_outside.py tests/backend/vfx/test_vfx_core.py tests/backend/materials/test_model3d_material_delivery.py

# Desktop auto-updater & platform packaging checks
node tests/backend/desktop/test_updates.mjs
node tests/backend/desktop/test_platform_build.mjs

# Frontend typecheck, i18n gates & production build
npm run i18n:check
python scripts/i18n_check.py
npm run build
```

---

## 🤝 Contributing

Contributions are warmly welcomed! See [CONTRIBUTING.md](./CONTRIBUTING.md) and [`AGENTS.md`](./AGENTS.md) for our architectural principles (general algorithmic capabilities, zero case-specific hacks, mandatory counterexample tests).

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

## 📄 License

**The software** is licensed under the **Apache License 2.0** — see [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

**What you export with it** is yours to use for good, in commercial projects too, even on the free version. See [the licence terms](./docs/LICENCE_TERMS.md).
