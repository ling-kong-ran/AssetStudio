---
name: provider-browser-3d
description: Operate a provider only for an assigned isolated online component or an explicit advanced browser task.
---

# AssetStudio 3D Provider Browser-Use & Best Practices (Tripo / Meshy)

Use only for an explicitly assigned provider task. Login and shape category do not authorize submission. Verify the isolated single view and task identity. If a receipt is uncertain, recover it before any retry. Ordinary planning, sheet generation, Blender, materials and review stay inside their own workflow.

> **Why browser-use instead of hardcoded selectors?**  
> Tripo Studio and Meshy frequently redesign their web UI. AssetStudio exposes the generic authenticated `provider_browser` MCP tool operating directly on the desktop app's logged-in `WebContentsView` (`persist:tripo-studio` / `persist:meshy-studio`) with **automatic GLB download interception & SQLite asset archiving**.

---

## Compact MCP Toolset

| MCP Call | Purpose |
| --- | --- |
| `provider_browser(action="open", provider="tripo"\|"meshy", url=...)` | Open and focus the authenticated Tripo or Meshy desktop web panel. |
| `provider_browser(action="snapshot", provider=..., params={"includeScreenshot": true})` | Capture live screenshot (`screenshotPath`), indexed interactive DOM elements (`index`, `tag`, `text`, `placeholder`, hidden `input[type=file]`), visible text, and `recentAssets` (auto-archived GLBs). |
| `provider_browser(action="act", provider=..., browser_action="click"\|"fill"\|"type"\|"upload"\|"scroll"\|"wait"\|"wait_download", ...)` | Drive UI controls by fresh `index` from the latest snapshot. |
| `provider_browser(action="generate_web", provider="tripo"\|"meshy", file_path=..., prompt=...)` | Shortcut to queue automated web prompt/image generation and wait for auto-archived GLB. |
| `assets(action="list")` / `assets(action="inspect", asset_id=...)` | Verify newly archived GLBs, triangle count, bounds, textures, and bones. |
| `model_3d(action="refine", asset_id=..., params={"op": "decimate"\|"quad_retopo", ...})` | Retopologize or decimate a game mesh to its target budget. |
| `model_3d(action="build_game_asset", params={"component_set_id": ..., "component_assets": {...}, "budget": ...})` | Bind Tripo/Meshy organic/sculpted GLBs alongside Blender hard-surface components into one unified game-ready asset. |

---

## Critical Tripo & Meshy Craft Rules (MUST FOLLOW)

1. **NEVER upload a 2×2 four-view collage into a Single-Image slot!**
   - Single-image Image-to-3D treats the entire picture as ONE object: feeding a 2×2 grid causes Tripo/Meshy to reconstruct **four tiny floating copies** arranged in a square!
   - Always feed **ONE clean, isolated single-view render** (ideally a crisp 3/4 isometric studio view of ONLY that target subject/component). Only use multiple views if the UI explicitly exposes dedicated **Multi-View** (`Front / Back / Left / Right`) upload slots.
2. **Keep the reference image studio-clean (garbage in = blobby mesh out)**:
   - Solid plain white or neutral light-gray background — zero text labels, rulers, dimension arrows, or borders.
   - **Zero floating VFX, smoke, glow halos, or ground cast shadows** (Tripo/Meshy turns smoke/glow into floating geometry blobs and bakes floor shadows into dark slabs stuck under the base).
   - **Even diffuse studio lighting**: harsh directional shadows or bright rim-light reflections get baked permanently into Albedo.
   - **Component isolation**: when generating a sub-component for `component_assets`, the uploaded image must depict **only that isolated component**, never the whole assembly.
   - **Humanoid characters (for rigging)**: full-body **front-facing A-pose** (arms 30–40° out, legs slightly apart, head-to-toe visible, empty hands — generate weapons as separate GLBs).
3. **Provider Settings & Export Traps**:
   - **Tripo Studio**:
     - Select the latest high-detail model + enable **PBR** (Metallic/Roughness/Normal) and high-res textures (`2K`/`4K` when available) instead of flat diffuse-only.
     - Prefer **High-Poly / Smart Mesh** (or **Smart Quad Retopology** `20K–50K` for hero characters) as the lossless master before decimating for engine budgets.
     - **Export format trap**: after Retopology or Auto-Rigging, Tripo often silently resets Export format to **FBX**. Always check the export modal via `snapshot` and explicitly switch back to **GLB** before downloading!
   - **Meshy**:
     - Prefer latest HD model with **PBR maps enabled** (avoid heavy baked lighting); always export **GLB** with embedded PBR textures.
4. **Auth, Quota & Connection**:
   - Follow **Observe → Act → Verify** strictly; never guess `index` without a fresh `snapshot`.
   - If the snapshot shows a login wall, insufficient credits, or CAPTCHA, **STOP immediately** and tell the user — never attempt to bypass CAPTCHAs or auth gates.
   - If `provider_browser` reports that the desktop provider panel is offline or disconnected, stop at that component: tell the user which provider needs a connection or a login (on a tracked task call `model_3d(action="task_fail")` with that reason and the `asset_id` of every finished component). Finished components stay. Make the component another way only if the user asks for it.

---

## Phase 1 — Generate & Auto-Archive Base Mesh GLB

1. **Try automated shortcut or Observe → Act → Verify**:
   - For direct single-image generation, call `provider_browser(action="generate_web", provider="tripo", file_path="<isolated image>", prompt="<concise material/shape note>")`.
   - If fine UI control is needed (switching Multi-View, toggling PBR/HD/Quad Retopo, choosing Export format), use `open` → `snapshot` → `act(upload)` → `snapshot` → `act(click Generate)` → loop `act(wait, waitMs=8000)` + `snapshot` until finished (20–90s).
2. **Export GLB & capture `asset_id`**:
   - Open Export, verify **GLB** + **PBR** in a fresh `snapshot`, click Confirm Download, and immediately call `provider_browser(action="act", provider="tripo", browser_action="wait_download", params={"timeoutMs": 45000})`.
   - Confirm the archived `glb-...` via `assets(action="inspect", asset_id=...)`.

---

## Phase 2 — Post-Process & Hybrid Assembly

1. **Hybrid Component Binding**: For complex multi-part assets, keep hard-surface/mechanical assemblies in Blender and bind organic/sculpted Tripo/Meshy GLBs via `model_3d(action="build_game_asset", params={"component_set_id": "...", "component_assets": {"<comp_id>": {"asset_id": "glb-..."}}, "budget": <maxTriangles>})` — AssetStudio automatically scales, seats, checks contacts, bakes LODs, and preserves the high-poly master revision.
2. **Hero Characters (Rigging & Animation)**:
   - Use **Tripo AI Auto-Rigging** (`人形` + `Mixamo` preset) before downloading GLB so clothed/accessorized characters get clean anatomical skin weights.
   - Retarget motions via `motion(action="retarget", ...)` and verify via `motion(action="audit_character", ...)` before assembling scenes.
