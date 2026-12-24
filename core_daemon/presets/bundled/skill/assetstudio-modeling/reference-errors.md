# Reference: MCP Error Codes & Recovery

Each section below is matched by error code (or sub-case) and inlined automatically on the first occurrence in a job or session.

When something is missing (an account, a licence, a connection, a channel, a program), stop at that step and tell the user what is missing and where to add it. Keep the finished work. Make or use something else in its place only if the user asks for that.

## USER_ONLY_ACTION
This decision belongs to the user, who makes it in the desktop app.
- **Concept drafts**: do not pass `approve`, `decline`, or `another` via MCP. Wait for the user's decision in the desktop panel and poll `model_3d(action="concept_draft", job_id="<id>", operation="status")`.

## INVALID_PART_NAME
`Part(name)` failed ASCII/uniqueness validation.
- Rename every `Part` to match `[A-Za-z_][A-Za-z0-9_]*` (letters, digits, underscores only; no spaces, hyphens, or non-ASCII).
- Ensure names are unique case-insensitively (`ArmL` vs `armL` collides).
- Match `params.inventory` keys to the exact corrected `Part` names and retry `model_3d(action="asset_preview")` on the same `job_id`.

## AUTH_REQUIRED
This cloud preset or feature requires a signed-in AssetStudio account.
- Stop retrying immediately and tell the user to sign in inside the desktop app. Continue at this step once they have.

## NOT_ENTITLED
The current account does not have access to this paid cloud preset or paid VFX drop. Every paid tier (`plan`, `planFree`, and `credits`) requires an active Commercial subscription online; `credits` assets without `planFree` also require a credit unlock (while subscribed). Unlocks are remembered across renewal.
- Do not retry the same paid preset request. Tell the user what it needs (a subscription, a renewed one, or a credit unlock). Another preset or a self-made one is their choice, not yours.

## ONLINE_REQUIRED
Paid cloud presets and assets derived from them require an active online connection to verify entitlement and obtain a short-lived in-memory grant. They never work offline, even if encrypted cache exists locally.
- Do not retry in a loop. Tell the user paid content requires network access and continue once the connection is back.

## OFFLINE_NOT_CACHED
The requested free cloud preset is not cached locally and the daemon cannot reach the cloud catalog.
- Do not retry in a loop. Tell the user the asset needs network access once and continue when the connection is back.

## LICENCE_EXPIRED
The local licence token has expired.
- Stop retrying and ask the user to refresh their sign-in / licence in the desktop app.

## IMAGE_GEN_NOT_CONFIGURED
AssetStudio has no image channel, so it cannot draw. Nothing was drawn or charged.
- **`asset_views`**: the job stays at this step. If you have an image tool of your own, draw the sheet from `turnaround.prompt` with `conceptPath` attached and pass it as `params.sheet_path`. Otherwise stop and tell the user to set up an image channel in AI Channels, or to supply four drawings. Once either exists, call `asset_views` again with the same `job_id`.
- **`concept_views`**: this action only takes a channel, not drawings from you or the user. Stop and tell the user to set one up in AI Channels, then make the same call again: with the `job_id` for a job that failed, otherwise with the picture.
- Do not go on without the drawings and do not make them from crops, outlines or renders.

## IMAGE_OUTCOME_UNKNOWN
A picture was asked for and no answer came back. It may exist and may have been charged, so the request is not sent again on its own.
- **`asset_views`**: report it and stop. The message is shown in the app, and the user's own retry there has the picture drawn, and charged, once more. No parameter does that. The job also goes on with drawings that you made with your own image tool or that the user supplies: pass them as `params.sheet_path` or `params.images`.
- **`concept_draft`**: stop as well. The draft shows the message with a button for the user.
- **`concept_views`**: this job does not draw the picture again. A new job from the same picture draws, and is charged, once more. Ask the user first, and start one only if they agree.

## PICTURE_WAITING
The picture is drawn, but its file could not be downloaded. Its address is kept.
- Repeat the same call later, with the same words and references: it fetches that picture and orders nothing.
- If it keeps failing, tell the user. They can check the connection or set up another image channel.

## PICTURE_LOST
The picture was drawn and may have been charged, but its file can no longer be fetched.
- Tell the user that, and ask whether to draw again at the risk of a second charge.
- In a turn that the app started, no other picture is drawn until the user sends a new message. Elsewhere, repeat the call only if they agree.

## REVIEW_UNAVAILABLE
The independent review could not run, so this revision is not delivered. The model and the previews are kept.
- Tell the user the reason in the message: a dialogue model in AI Channels or a local agent program is missing or did not answer.
- Once it is dealt with, call `asset_deliver` again with the same revision: only the review is repeated.
- Your own look at the renders does not replace the review. The user can also deliver the revision as it is in the desktop panel.

## CRITIC_NO_SCORE
The reviewer named in `params.critic_provider` gave no score. `error.details.providerTrace` says what each one answered.
- What was built is kept: the scene in the session, and in `error.details` the captures, `dualDiff`, `fidelity` and, after an export, `asset`. The message names the one call that is left to make. Do not build again.
- Tell the user the reason and make that call once it is dealt with. Name another reviewer only if the user wants that.

## FIDELITY_NO_SCORE
`auto_refine_loop` compares scenes by their fidelity score, and this one cannot be computed. The loop stopped with the best scene so far in the session.
- The message says why. Most often the four-view sheet cannot be split: check it with `reference_check`, correct the sheet or `params.quadrants`, then call `auto_refine_loop` again without a script.

## GPU_PYTHON_MISSING
`enable_gpu_geometry` or `enable_gpu_pbr` was asked for, and no Python with PyTorch was found. Nothing was started.
- Tell the user how to add one, as the message says. Leave the passes out only if the user agrees.

## TOOL_OUT_OF_SCOPE
The active MCP session is restricted to a workshop scope (`X-AssetStudio-Scope`).
- Only call tools allowed in the current scope, or inform the user that the task requires a tool outside this workshop's scope.

## HTTP_402
Payment, credit balance, or Commercial plan access is required for this paid content (e.g., paid VFX drop, locked volume, or plan-tier cloud preset). Local features, engine exports, and engine publish do not require payment.
- Do not retry. Report the exact entitlement message to the user and continue once it is settled.

## HTTP_404
The referenced job ID, asset ID, scene ID, skill name, or local file path does not exist.
- Verify the ID by listing first (`assets(action="list")`, `scene(action="list_saved")`, `studio_info(action="skill")`).
- For file paths, verify the absolute local path exists on disk before retrying.

## HTTP_409
Conflict or lock error: either the job is currently busy (`Job busy`), the source image changed on disk, or a revision is stale/blocked from delivery.
- **Job busy**: wait briefly and poll `model_3d(action="asset_status", job_id="<id>")` before submitting another change.
- **Stale revisions**: drawings were replaced by `asset_views`; run `model_3d(action="asset_preview")` on the new drawings before `asset_deliver`.
- **Delivery blocked**: inspect `check.turnaround.ready`, `check.review`, and `check.joints`. Fix the failing bar or hand back to the user, who can accept the revision in the desktop panel.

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
