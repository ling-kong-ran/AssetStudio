# Component Parallel Modeling: Audit & Design

## Audit: How a Split Model Is Built Today

Today a component-split job runs inside **one single external Agent CLI process** from start to finish, serialised behind `_RUN_LOCK` in `core_daemon/agent_model_jobs.py`:

1. **Launch & sandbox (`agent_model_jobs.py`, `agent_cli.py`)**:
   - `start_job(..., component_workflow=True)` creates `<data>/agent_model_jobs/<am_id>/` with `reference.png` and `job.json`, then runs `launch()` on one background thread.
   - `launch()` calls `agent_cli.require_cli_allowed()` (enforcing the `allowUnrestricted` gate for Cursor/OpenCode/Qwen/custom) and `agent_cli.build_mcp_command()` with `scope="model_3d"`, `read_dirs=[<data>/exports]`, native skills copied into the job directory, and `mcp_url` carrying `run=app&workdir=<job_dir>`.
   - That single CLI process receives `_task_instruction(job_id)` telling it to call `model_3d(action="task_get", params={"task_id": job_id})` and carry the job all the way to `task_complete`.

2. **What the single agent run is given (`agent_model_jobs.py`, `.agents/skills/assetstudio-modeling`, `assetstudio-part-sheets`)**:
   - `task_get` hands the agent `refImagePath`, `prompt`, `gameBudgets` (`core_daemon/data/game_budgets.json`), `skillsIndex` (`INDEX.md`), `firstSkill` (`read-and-split.md`), and `componentInstructions`.
   - Native skills in `work_dir` provide `assetstudio-part-sheets/SKILL.md` (plan 2–4 assemblies, use `mirror_of`, redraw/review sheets, call `build_game_asset`, replace weak meshes via `blender_build` + `component_assets`) and `assetstudio-modeling/SKILL.md` (single-concept `create_asset` / `blender_session` rules).

3. **Serial sheet generation & review (`component_sheets.py`)**:
   - The agent calls `model_3d(action="component_views", params={"task_id": ..., "inventory": ..., "components": [...]})` under `<data>/exports/component_views/<cs_id>/`.
   - Every revision allocates a new `cs_*` directory (`parentId` chain) and executes `_generate_rows()` serially on a single-worker `_QUEUE` (`ThreadPoolExecutor(max_workers=1)`), generating or ingesting one component's 2×2 `sheet.png` at a time (`_redraw_via_channel` or `sheet_path`), checking isolation/projection/radial counts/landmarks, and writing `review.html` + `manifest.json`.
   - The same agent polls `component_views(job_id=cs_id)`, inspects every sheet in the same context, repairs failed sheets, and submits per-component `review` records.

4. **Serial modeling, replacement & assembly (`component_build.py`, `game_asset.py`, `agent_model_jobs.py`)**:
   - If the agent authors precision hard-surface geometry in Blender, that **same single agent conversation** writes scripts and calls `model_3d(blender_build)` for each component one after another, accumulating all parts' context, scripts, and mistakes in one window, then passes `component_assets={id: {asset_id, nodes, preserve_nodes}}` to `build_game_asset(component_set_id=cs_id)`.
   - Inside `build_game_asset` -> `component_build.build_reviewed()`, a plain `for item in data["components"]` loop processes every unique part sequentially (`_rebuild` via `precisionSource` / `axial` / `reconstruct`, then `inspect_component`), mirrors `mirrorOf` entries onto the donor's `master.glb`, calls `assemble_components()` to scale/place all parts into `assembly.glb`, runs `_assembly_checks()` (AABB gaps) and `inspect_contacts()` (convex-hull separation), generates LODs (`build_engine_lods`), audits delivery, and writes `report.json` under `<data>/exports/game_assets/<ga_id>/`.
   - Finally, the same agent inspects every `componentModels[].inspectionPath` and calls `task_complete(asset_id, deliverables={"componentReviews": ...})`, verified by `_complete_assembly()`.

**Bottleneck**: Planning, per-part sheet checks, every part's Blender modeling/UV/material/refinement pass, assembly placement/clearance review, and final close-up verification all share **one long agent conversation** and run strictly **one after another**. Repeated non-mirror instances (e.g. four corner turrets) have no first-class placement list beyond X-axis `mirror_of`.

## Design Decisions

### 1. Per-component steps: in-component run vs. daemon vs. fresh run
The per-component pipeline is declared as data in `core_daemon/data/component_steps.json` and executed by `core_daemon/component_steps.py`:

- **`model` (`in_component_run`)**: Runs in the component's own isolated CLI process (`<data>/agent_scratch/comp_*`), where the agent has its full Blender authoring context, contract, and sheet.
- **`shape_check`, `topology_scale_check`, `uv_material_check` (`daemon`)**: Run deterministically inside the daemon against the exported component GLB (`audit_delivery`, `inspect_component`, triangle/scale/UV/texture-budget checks). They cost zero tokens, cannot hallucinate metrics, and produce the 6-view color + clay renders used by review.
- **`component_review` (`fresh_run`)**: Runs in a **fresh isolated CLI process** (`<data>/agent_scratch/step_*`) that receives only `contract.json`, `sheet.png`, `checks.json`, and the `inspection/` color+clay renders. A fresh context removes confirmation bias from the modeling conversation that just authored the script and keeps token count small.
- **Extensibility**: Adding a step later (such as texture/material baking on branch `material-first`) requires only adding an entry to `core_daemon/data/component_steps.json` (with `execution: "fresh_run"` or a registered `daemon` handler via `register_step_handler`), without modifying orchestration in `component_parallel.py`.

### 2. Contract derivation & hand-over under job isolation
- `component_contracts.py` derives one isolated `contracts/<id>.json` per unique component from the reviewed component set (`component_views`), collapsing repeated instances (`placements`, `mirror_of`, `instance_of`) into one contract with a `placements` list so repeated parts are built once and instanced during assembly.
- Neighbour interfaces come from explicit planner declarations (`interfaces` / `joint`) supplemented by automatic AABB adjacency derivation, and triangle/texture budgets are apportioned from `game_budgets.json`.
- Obeying the owner's job-isolation and cleanup-order constraints: no two concurrent runs share a job directory and no roots are widened. Before each run starts, the daemon copies only that run's inputs into its scratch directory under `<data>/agent_scratch`; before the scratch directory is deleted, the daemon copies finished outputs into `<data>/exports/component_parallel/<job_id>/` and imports them into the asset store, then deletes the scratch directory before marking the step/component `done`.

