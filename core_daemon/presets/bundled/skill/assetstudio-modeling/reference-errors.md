# Reference: MCP Error Codes & Recovery

Each section below is matched by error code (or sub-case) and inlined automatically on the first occurrence in a job or session.

## USER_ONLY_ACTION
Only the user in the desktop app may approve, decline, or request another concept draft.
- Do not pass `approve`, `decline`, or `another` via MCP.
- Wait for the user's decision in the desktop panel and poll `model_3d(action="concept_draft", job_id="<id>", operation="status")`.

## INVALID_PART_NAME
`Part(name)` failed ASCII/uniqueness validation.
- Rename every `Part` to match `[A-Za-z_][A-Za-z0-9_]*` (letters, digits, underscores only; no spaces, hyphens, or non-ASCII).
- Ensure names are unique case-insensitively (`ArmL` vs `armL` collides).
- Match `params.inventory` keys to the exact corrected `Part` names and retry `model_3d(action="asset_preview")` on the same `job_id`.

## AUTH_REQUIRED
This cloud preset or feature requires a signed-in AssetStudio account.
- Stop retrying immediately; tell the user to sign in inside the desktop app, or switch to a local workflow (e.g., `create_asset` or `blender_build`).

## NOT_ENTITLED
The current account does not have access to this paid cloud preset or paid VFX drop. Every paid tier (`plan`, `planFree`, and `credits`) requires an active Commercial subscription online; `credits` assets without `planFree` also require a credit unlock (while subscribed). Unlocks are remembered across renewal.
- Do not retry the same paid preset request. Inform the user clearly (subscription required/lapsed, or credit unlock needed), or switch to a free preset or local workflow when appropriate.

## ONLINE_REQUIRED
Paid cloud presets and assets derived from them require an active online connection to verify entitlement and obtain a short-lived in-memory grant. They never work offline, even if encrypted cache exists locally.
- Do not retry in a loop. Tell the user paid content requires network access, or switch to a cached free preset or local workflow.

## OFFLINE_NOT_CACHED
The requested free cloud preset is not cached locally and the daemon cannot reach the cloud catalog.
- Do not retry in a loop. Tell the user the asset needs network access or switch to a local procedural/Blender workflow.

## LICENCE_EXPIRED
The local licence token has expired.
- Stop retrying and ask the user to refresh their sign-in / licence in the desktop app.

## TOOL_OUT_OF_SCOPE
The active MCP session is restricted to a workshop scope (`X-AssetStudio-Scope`).
- Only call tools allowed in the current scope, or inform the user that the task requires a tool outside this workshop's scope.

## HTTP_402
Payment, credit balance, or Commercial plan access is required for this paid content (e.g., paid VFX drop, locked volume, or plan-tier cloud preset). Local features, engine exports, and engine publish do not require payment.
- Do not retry. Report the exact entitlement message to the user, or fall back to free presets / local tools if acceptable.

## HTTP_404
The referenced job ID, asset ID, scene ID, skill name, or local file path does not exist.
- Verify the ID by listing first (`assets(action="list")`, `scene(action="list_saved")`, `studio_info(action="skill")`).
- For file paths, verify the absolute local path exists on disk before retrying.

## HTTP_409
Conflict or lock error: either the job is currently busy (`Job busy`), the source image changed on disk, or a revision is stale/blocked from delivery.
- **Job busy**: wait briefly and poll `model_3d(action="asset_status", job_id="<id>")` before submitting another change.
- **Stale revisions**: drawings were replaced by `asset_views`; run `model_3d(action="asset_preview")` on the new drawings before `asset_deliver`.
- **Delivery blocked**: inspect `check.turnaround.ready`, `check.review.shape`, and `check.joints` — fix the failing bar or hand back to the user to accept in the desktop panel.

## HTTP_422
Validation error on parameters, script contents, joint specs, or delivery rules.
- Read the exact error message carefully: check unknown keys in `params`, required `script` vs `script_path`, valid `joints` part names/axes/ranges, or `finish(scale=1.0)` when turnaround views are active.
- Fix the offending field or script line and retry on the same `job_id`.

## INVALID_ARGUMENT
A parameter type, enum, or value range was invalid (e.g., non-finite float, empty path, or invalid joint axis).
- Check the tool's action parameters and reference table (`reference-kernel`, `reference-sound-classes`, or `assetstudio-joints`), correct the value, and retry.

## EXECUTION_ERROR
An unhandled runtime error occurred (most often a Python exception inside a Blender script or an unreachable local Blender binary).
- Read the traceback in `error.message` and fix the script bug (`NameError`, `ValueError`, empty `Part`, zero-length axis, or calling `finish()` with `scale != 1` on turnaround views).
- If Blender itself failed to launch, verify runtime health via `studio_info(action="status")`.
