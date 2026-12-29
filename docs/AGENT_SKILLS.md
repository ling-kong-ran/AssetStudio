# Built-in Agent Skills Architecture

A skill is what an agent has to know for one kind of work. A step of a workflow declares the skills it needs (`NodeSpec.skills`) and its agent gets them in its instructions. An assistant that plans its work itself gets a chapter with the first call it is about.

## 1. The Three Layers

1. **Tool Schema (paid by every session)**
   - Lives in the docstrings and parameter schemas of the 10 tools in `core_daemon/mcp_compact.py`.
   - Every tool description states: what the tool is for, when to use it and when not to, every action with a short phrase, and the name of its workflow skill.
   - Enforced by `tests/backend/agents/test_mcp_streamable_http.py` with per-tool ceilings, a total schema budget, and flat-schema stability checks (no `$defs` / `definitions`).

2. **Workflow Skills (loaded when needed)**
   - Organized by **workflow**, not 1:1 by tool, under `core_daemon/presets/bundled/skill/assetstudio-<workflow>/` (plus `provider-browser-3d` for an agent that was started for one task on a model website; it sees only the tool `provider_browser`):
     - `assetstudio-modeling` — single-concept turnaround & 4-view Blender modeling, changing a finished model
     - `assetstudio-concept-drafts` — concept checks, drafts, and user-only approval
     - `assetstudio-part-sheets` — isolated 2x2 component sheets & modular assembly
     - `assetstudio-joints` — rigid mechanical joints (`hinge`, `spin`, `slide`, `fixed`)
     - `assetstudio-game-delivery` — budgets, LODs, re-import checks, engine publishing
     - `assetstudio-motion` — designing motions, retargeting, skeletons, editing
     - `assetstudio-character-assembly` — a character with its clips and their roles
     - `assetstudio-vfx` — real-time VFX planning, layers, textures, placement
     - `assetstudio-sfx` — designing sounds, takes, recordings, the sounds of a scene
     - `assetstudio-ui` — interface screens: laying out, drawing, checking, export
     - `assetstudio-scene` — headless compose, live Scene Director, frame notes, export

3. **Reference Tables (looked up on demand or inlined on error)**
   - `assetstudio-modeling/reference-kernel.md` — `studio_forms` functions, `Part` methods, `VIEWS`, `fair`, `finish` with signatures and one example each.
   - `assetstudio-modeling/reference-materials.md` — Standard Material Process layer types, mask sources, painted surface prep, and strict authoring schema.
   - `assetstudio-modeling/reference-errors.md` — MCP error codes (`## <CODE>` sections) with exact recovery actions.

## 2. How to Write a Skill

- **Directory layout**: a skill is a finished asset of the family `skill`: a folder `core_daemon/presets/bundled/skill/<skill>/` with `SKILL.md`, optional `<chapter>.md` and `reference-<topic>.md` files, and `meta.json`. Every folder there is a skill, whatever its name.
- **`meta.json`** is what the asset store needs, in the shape every bundled asset has: `i18n` with a `name` and a one-sentence `description` for people in the 13 interface languages, and `meta.version`, which is 1 in the repository. It is not part of the skill's text: signed packages, their hashes and the copies installed into agent CLIs hold the `.md` files only.
- **Front matter**: every `SKILL.md` starts with YAML front matter containing `name` (matching the directory name) and `description` (one clear sentence stating when to use it).
- **Language & size**: English, concrete, a `# ` title in every file, no longer than what it says needs: the text is paid for in every session that gets it. A chapter that comes with a call comes whole.
- **What belongs in it**: what each parameter does, in which order things are done, what decides between two ways. No recipe for one kind of subject, no list the tool returns anyway (`sfx(action="contract")`), no step the workflow does itself: the check after an agent's step, the export after it.
- **Truthfulness**: `tests/backend/agents/test_agent_skills.py` parses every call written in a skill and checks the tool, the action and the names of its arguments against the live schema, the tables of values against the program, and that a workshop's skills only call tools that workshop has.

## 3. How Delivery Works (`core_daemon/agent_skills.py`)

- **Automatic stage inlining**: every MCP tool call passes through `_dispatch` in `core_daemon/mcp_compact.py`, which calls `SkillDeliveryTracker.attach(...)`.
  - When a call enters or advances a workflow stage, the response carries a `skill` object next to `nextHint`:
    - First time that chapter is needed in the job/session: `{"name": "<skill>[/<chapter>]", "inlined": true, "content": "<the chapter>"}`.
    - Subsequent calls in the same job/session mapping to the same chapter: `{"name": "<skill>[/<chapter>]", "inlined": false}` (name only, avoiding duplicate token cost).
  - Job keys (`sa_*`, `cd_*`, `cs_*`, `asm_*`, `scn_*`, UI `projectId`) scope delivery per job; calls without a job ID fall back to the MCP session/turn key.
- **Results**: `skill_outcomes` keeps, for each job, what was measured, whether a file was delivered, and what the user decided, each on its own. An export alone is no sign of quality and changes no lesson. `studio_info(action="request_review")` names the work the images show in `command.jobId` or `command.skill`; the decision is recorded there, also when it comes after the export (rules at the top of `core_daemon/skill_store.py`).
- **Automatic error recovery**: when any tool returns `ok: false`, `extract_error_recovery` matches the stable code in `error.details.code`, then `error.code` (and known message patterns) against `assetstudio-modeling/reference-errors.md` and inlines the matching recovery section on the first occurrence in that job/session.
- **Explicit access stays available**:
  - `studio_info(action="skill")` with no `name` lists all skills and chapters; with `params={"name": "<skill>[/<chapter>]"}` (or `params={"name": "<skill>", "chapter": "<chapter>"}`) returns the full text.
  - MCP resources `assetstudio://skills/{name}` and `assetstudio://skills/{skill}/{chapter}` return the same text.
- **Packaging**: skills are packed with the other bundled assets (`build/core.spec`). `scripts/sync_published_skills_for_build.py` puts a published, fully rolled-out version of a skill in `.cache/published-presets/skill/<skill>/`, with that version in its `meta.json`, and the spec packs it instead of the repository's folder. `build/core_entry.py --self-test` verifies that every asset is there and reads every file of every skill and every reference a workflow step declares.
- **In the app**: `GET /production/presets?family=skill` lists the skills like any other finished asset, with the version in use, its source and the chapters the user changed (`agent_skills.own_fields`), each with `damaged`, the reason when that edit cannot be read. `GET /production/skills`, which the settings pane reads, has the same state per skill under its own `name` and front matter `description`, next to the lessons and the update status.

## 3a. Native skills in agent CLIs

Besides MCP resources and inline delivery, `install_native_skills` (`core_daemon/ai/skill_files.py`) puts all skills where the CLI looks for its own, for an agent that plans its work itself: the global assistant and the modelling jobs. For most CLIs that is a folder in the job directory, the working directory of the launched CLI; Claude Code gets a plugin folder outside it. The CLI then lists the skills with their descriptions to the model. The agent of a workflow step gets no files: the skills its node declares are in its instructions (3b).

- **Which version**: the one in effect on this computer, from `agent_skills.files_in_effect`. It follows the same rule as `read_skill_layered`, which tool answers use: the newest installed official version that is intact, compatible and not withdrawn, else the bundled one, with the chapters the user edited in its place. An edit of a chapter that this version no longer has is not used. A CLI finds a skill by the `name` and `description` in the front matter of `SKILL.md`, so an edit without them, or with another name, is refused when it is saved. Whatever hands a whole skill to an agent uses this function; the bundled folder alone is the original, not what the user or an update made of it.
- **When**: at every start of a session. A retry or the next message of the assistant finds the folder of the session before, so the folder of each skill is made equal to the version in effect: a changed file is written, an unchanged one is left alone, a chapter that version does not have is removed. Nothing beside these folders is touched. An edit made while a session runs reaches the next one: the plugin folder of Claude Code is named by a hash of its content, so another content is another folder.
- **Lessons** are not in the copies. They come with tool answers (section 3), where their delivery is recorded.
- **Failure**: a skill that cannot be read or written stops the start of the session that gets it, with the error shown to the user. A damaged record that the text does not depend on stops nothing: the version record beside an edit (`<chapter>.meta.json`), or `skills/settings.json` while no published version of the skill is installed. With one installed, the settings say whether it was withdrawn, so this skill waits until they are repaired. Settings > Agent skills opens in all these cases, marks the damaged edit and repairs it.

**Claude Code** (`_claude_skill_plugin`) runs with `--setting-sources ""`, so it reads neither `.claude/skills` nor the settings in the job directory, which the agent could write. It gets the skills as the plugin `assetstudio` through `--plugin-dir`, a folder under `<data>/agent_scratch` that it may read and not write, and the `Skill` tool. The skills are listed as `assetstudio:<skill>`. `CLAUDE_SKILL_SETTINGS` switches off what the tool could start besides them: the skills that come with Claude Code, that of its built-in plugin for mods, and `!` commands inside a skill's text. A skill whose front matter asks for more tools or for hooks is refused by the permission mode `dontAsk`.

What was checked for each CLI on 2026-12-23, with the real program started by `run_mcp_turn` against a mock model on 127.0.0.1, with an edited `SKILL.md` and an edited chapter:

| CLI | Listed to the model | Text of `SKILL.md` and of a chapter |
|---|---|---|
| Claude Code 2.1.354 | yes, with the edited description | yes: the Skill tool gives `SKILL.md`, Read a chapter. Writing in the plugin folder and starting any other skill are refused |
| Antigravity CLI 1.6.3 | yes, with the edited description and the path | yes, both with its `read_file` tool |
| Codex 0.169.1 | yes, with the edited description | not from the folder: the tools that could open a file are switched off (`CODEX_DISABLED_FEATURES`). The text comes over MCP, with `studio_info(action="skill")` or the resource `assetstudio://skills/...`; both gave the edited chapter. `core_daemon/ai/commands.py` adds a sentence to the prompt that says so (added after this check, not tried with the program) |
| Gemini CLI, OpenCode, Qwen Code | not checked, not installed on the computer used | not checked; the folders are those of their documentation |

Locations come from each CLI's own documentation and all use one folder per skill with `SKILL.md` front matter (`name`, `description`), so no conversion is needed: Antigravity CLI (`.agents/skills/`, docs: antigravity.google/docs/skills), Codex (`.agents/skills/`, developers.openai.com/codex/skills), Claude Code (`skills/` of a plugin, code.claude.com/docs/en/plugins), Gemini CLI (`.gemini/skills/`, geminicli.com/docs/cli/skills; workspace skills load only in a trusted folder, folder trust is off by default), OpenCode (`.opencode/skills/`, opencode.ai/docs/skills) and Qwen Code (`.qwen/skills/`, qwenlm.github.io/qwen-code-docs). Not installed: Cursor Agent, because Cursor's docs do not document skill directories for the `cursor-agent` command line (its docs URLs now redirect to a different product's documentation); GitHub Copilot CLI, because its documented project locations (`.github/skills`, `.claude/skills`, `.agents/skills`) are tied to a trusted repository checkout and the job directory is not a git repository, so loading there is unverified; and the user-defined custom CLI, whose program and conventions are unknown. Give a CLI the field `skills` in the table `PROGRAMS` (`core_daemon/ai/programs.py`) only after verifying its location, and keep the table in step with this paragraph.

## 3b. Skills of workflow nodes

Which skill is used where is written on the workflow's nodes (`NodeSpec.skills` in `core_daemon/workflow/graphs/`), and `GET /workflow/definitions` returns it per node (for a paid workflow the list is empty):

- `assetstudio-motion`: a whole skill. Its SKILL.md is put into the step's instructions with the names of its other chapters; one of those comes with the first call it is about, or when the agent asks for it.
- `assetstudio-vfx/design` or `assetstudio-modeling/workflow-nodes#highpoly`: a chapter, or one `##` section of it.

The texts the steps declare are taken in the version in effect, with its lessons, through `agent_skills.workflow_guidance`. They are pinned for the run at the first use (`.workflow-skills.json` in the run's folder), for an agent's step as well as for one that asks a model directly (`designing.chapter`), so what the steps are told never comes from two versions. The other chapters of a whole skill are not pinned: an agent that gets or reads one later in the run gets it in the version in use at that moment. Chapters of skills a step does not declare are not attached to its calls.

An edit that drops a declared section is refused when it is saved. A published version that lacks a declared part is refused when it is installed (the version in use stays) and when an installer is built (the build stops). One that an older app installed is passed over: the next older complete version is used, and Settings > Agent skills names it with the damaged packages. If a part is missing all the same, the run stops before its first model call, and the message names the skill, its version and the part. A step whose instructions a paid workflow replaces completely needs no chapter.

## 4. How Use Is Measured

`McpActivityLog` (`core_daemon/mcp_compact.py`) records skill usage per job/session:
- Automatic stage and error deliveries are logged with `mode="delivered"`, `inlined=true|false`, `tool`, and `action`, and also tagged on each call entry (`skillDelivered`, `skillInlined`, `jobKey`).
- Explicit reads via `studio_info(action="skill")` or `assetstudio://skills/...` are logged with `mode="requested"`.
- `GET /mcp/activity` (`telemetry.snapshot()`) exposes `skills.byJob` (`{jobKey: {delivered: [...], requested: [...]}}`) and `skills.recent` so delivery vs explicit lookup can be measured per job without modifying agent transcripts.
