---
name: assetstudio-project-brief
description: Use at the start of a session or before creating assets to read the active project brief, target engine, platform, installed tools, and coordinate live UI reviews.
---

# Project Brief & Studio Coordination

## When to use
- At the root of a new task read the art brief, scale, engine, platform and inventory once. Workers use the supplied snapshot. Refresh only on project change or explicit revision.
- Before calling image/3D/Blender pipelines to check runtime health (`status`), configured AI channels (`ai_providers`), or installed editors (`editor_updates`).
- When you need to show the user a live progress step (`broadcast_progress`), switch desktop tabs (`set_view`), or request an in-app approval card (`request_review`).
- To list or read any built-in skill or reference table via `studio_info(action="skill")`.

## Steps
1. **Read the active project brief and live counts**:
   ```json
   studio_info(action="overview")
   ```
   Read `data.activeProject.brief` (art direction, scale, style rules), `targetEngine`, `platform`, and `data.counts`. (The same summary is also available as MCP resource `assetstudio://catalog/summary`.)
2. **Check runtime & channels before heavy work**:
   - Local Blender & daemon readiness: `studio_info(action="status")`.
   - Configured image / LLM channels: `studio_info(action="ai_providers")`.
   - Tripo / Meshy websites and whether the user is signed in there: `studio_info(action="providers")`.
   - Installed editor versions (read-only; updates are user-triggered in desktop Settings): `studio_info(action="editor_updates")`.
3. **Understand project scoping**:
   - A project is a lightweight label/view filter inside one shared database — never a separate daemon or file barrier.
   - Listing tools (`assets(action="list")`, `sfx(action="list_library")`, `scene(action="list_saved")`, `frame_notes(action="list")`) default to the active project; pass `project="all"` or a specific `project` id to search across projects.
4. **Coordinate with the user in the live desktop app**:
   - Switch visible tab: `studio_info(action="set_view", tab="models")` (`models`, `motion`, `vfx`, `sfx`, `ui`, `director`).
   - Show live build status: `studio_info(action="broadcast_progress", command={"stage": "Modeling", "message": "Previewing v2", "progress": 60, "tab": "models"})`.
   - Ask the user to review images & pick an option:
     ```json
     studio_info(action="request_review", command={"title": "Review v2 renders", "description": "Approve silhouette or request changes", "images": [{"path": "/abs/path/check.jpg", "label": "Turnaround check"}], "options": [{"label": "Approve", "kind": "approve"}, {"label": "Revise", "kind": "reject"}]}, wait_seconds=120)
     ```
     Poll if still pending via `studio_info(action="review_status", command_id="<review_id>", wait_seconds=120)`.
5. **Load any skill or reference on demand**:
   - List all skills & chapters: `studio_info(action="skill")`.
   - Read one skill or chapter: `studio_info(action="skill", params={"name": "assetstudio-modeling/reference-kernel"})`.

## Complete worked example
```json
// 1. Read active project brief and platform constraints
studio_info(action="overview")
// -> activeProject: {name: "IronFrontier", brief: "stylized weathered industrial props, muted palette", targetEngine: "godot", platform: "pc"}

// 2. Check Blender and configured image channels
studio_info(action="status")
studio_info(action="ai_providers")

// 3. List existing library assets across all projects to avoid duplicating work
assets(action="list", project="all", limit=25)
```

## Decisions that go wrong most often
- **Ignoring `activeProject.brief` and `platform`**: always respect the project's `targetEngine` and `platform` (`pc` vs `mobile`) when picking triangle budgets and export targets.
- **Using `workspace_command` when a typed tool exists**: prefer typed tools (`vfx`, `scene`, `ui`, `model_3d`, `studio_info(set_view)`); use `workspace_command` only for unexposed live UI operations.
- **Forgetting `request_review` is for general checkpoints, not concept drafts**: concept draft approval uses `model_3d(action="concept_draft")` exclusively.

## Stop conditions
- **Done**: you have read the project brief, verified needed runtime/channels, and switched into the appropriate workshop workflow skill.
- **Hand back to user**: required local runtime (e.g., Blender) is missing, no AI image channel is configured when needed, or a `request_review` card is awaiting user click.
