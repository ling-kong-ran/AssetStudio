# Reference: MCP Error Codes & Recovery

Each section below is matched by error code (or sub-case) and inlined automatically on the first occurrence in a job or session.

When something is missing (an account, a licence, a connection, a channel, a program), stop at that step and tell the user what is missing and where to add it. Keep the finished work. Make or use something else in its place only if the user asks for that.

## USER_ONLY_ACTION
This decision belongs to the user, who makes it in the desktop app. For a concept draft do not pass `approve`, `decline`, or `another` via MCP. Wait for the user's decision in the desktop panel and poll `model_3d(action="concept_draft", job_id="<id>", operation="status")`.

## INVALID_PART_NAME
`Part(name)` failed ASCII/uniqueness validation.
- Rename every `Part` to match `[A-Za-z_][A-Za-z0-9_]*` (letters, digits, underscores only; no spaces, hyphens, or non-ASCII).
- Ensure names are unique case-insensitively (`ArmL` vs `armL` collides).
- Match `params.inventory` keys to the exact corrected `Part` names and retry `model_3d(action="asset_preview")` on the same `job_id`.

## MATERIALS_REFUSED
`params.materials` names a layer or a value that does not exist, leaves out a required parameter, or a part has no layers yet. The message names the part and the parameter.
- `studio_info(action="skill", params={"name": "assetstudio-modeling/reference-materials"})` lists every layer type and mask with its required parameters.
- `check.materialReport.missingParts` names the parts without layers, `partMeasurements` what was measured of each. Parts that already have layers keep them, so only the others need to be sent.

## AUTH_REQUIRED
This cloud preset or feature requires a signed-in AssetStudio account. Stop retrying immediately and tell the user to sign in inside the desktop app. Continue at this step once they have.

## NOT_ENTITLED
The current account does not have access to this paid cloud preset or paid VFX drop. A paid item takes an active Commercial subscription, a connection, and a one-time unlock with credits, which is possible only while subscribed. A paid workflow is not unlocked: it takes the subscription, and its price for each run. An unlock stays on the account: after a lapse it works again with the next subscription, without paying again. Do not retry the same request. Tell the user what it needs (a subscription, a renewed one, or a credit unlock). Another preset or a self-made one is their choice, not yours.

## CHARGED_PER_USE
This is a paid workflow. Its price is paid for each run, so there is nothing to unlock, open or export. Do not retry. Tell the user that it is started at its workshop, where its price is shown.

## PRESET_WITHDRAWN
This item is no longer offered and this account cannot open it. Signing in, a subscription or credits do not change that. Do not retry. Tell the user which item is missing. What to use in its place is their choice, not yours.

## ONLINE_REQUIRED
Paid cloud presets and assets derived from them require an active online connection to verify entitlement and obtain a short-lived in-memory grant. They never work offline, even if encrypted cache exists locally. Do not retry in a loop. Tell the user paid content requires network access and continue once the connection is back.

## OFFLINE_NOT_CACHED
The requested free cloud preset is not cached locally and the daemon cannot reach the cloud catalog. Do not retry in a loop. Tell the user the asset needs network access once and continue when the connection is back.

## LICENCE_EXPIRED
The local licence token has expired. Stop retrying and ask the user to refresh their sign-in / licence in the desktop app.

## IMAGE_GEN_NOT_CONFIGURED
AssetStudio has no image channel and no agent program that could draw instead. Nothing was drawn.
- **`asset_views`**: the job stays at this step. If you have an image tool of your own, draw the sheet from `turnaround.prompt` with `conceptPath` attached and pass it as `params.sheet_path`. Otherwise stop and tell the user to set up an image channel in AI Channels, or to supply four drawings. Once either exists, call `asset_views` again with the same `job_id`.
- **`concept_views`**: this action takes no drawings from you or the user. Stop and tell the user to set up an image channel in AI Channels, then make the same call again: with the `job_id` for a job that failed, otherwise with the picture.
- Do not go on without the drawings and do not make them from crops, outlines or renders.

## REVIEW_UNAVAILABLE
The independent review could not run, so this revision is not delivered. The model and the previews are kept.
- Tell the user the reason in the message: a dialogue model in AI Channels or a local agent program is missing or did not answer.
- Once it is dealt with, call `asset_deliver` again with the same revision: only the review is repeated.
- Your own look at the renders does not replace the review. The user can also deliver the revision as it is in the desktop panel.

## CRITIC_NO_SCORE
With `params.critic_provider` = `"model"` the model that judges pictures gave no score. The message says why.
- What was built is kept: the scene in the session, and in `error.details` the captures, `dualDiff`, `fidelity` and, after an export, `asset`. The message names the one call that is left to make. Do not build again.
- Tell the user the reason and make that call once it is dealt with. Leave `critic_provider` out only if the user wants the measured score alone.

## FIDELITY_NO_SCORE
`auto_refine_loop` compares scenes by their fidelity score, and this one cannot be computed. The loop stopped with the best scene so far in the session. The message says why. Most often the four-view sheet cannot be split: check it with `reference_check`, correct the sheet or `params.quadrants`, then call `auto_refine_loop` again without a script.

## GPU_PYTHON_MISSING
`enable_gpu_geometry` or `enable_gpu_pbr` was asked for, and no Python with PyTorch was found. Nothing was started. Tell the user how to add one, as the message says. Leave the passes out only if the user agrees.

## TOOL_OUT_OF_SCOPE
The active MCP session is restricted to a workshop scope (`X-AssetStudio-Scope`). Only call tools allowed in the current scope, or inform the user that the task requires a tool outside this workshop's scope.

## HTTP_402
This paid content has to be unlocked first, or the credit balance is too low to unlock it. Local features, engine exports, and engine publish do not require payment. Do not retry. Report the exact entitlement message to the user and continue once it is settled.

## HTTP_404
The id, the name or the file does not exist.
- Look the id up again with the `list` action of the tool, `assets(action="list")` for models, motions and sounds.
- Give a file with its absolute path on this computer.

## HTTP_409
Something else is working on it, or it changed in the meantime.
- Read its state again and base the change on that. When a job is running, wait for it.
- Do not repeat the same call unchanged.

## HTTP_422
A field is missing, unknown or has a value that is not accepted. The message names it and, where there is a list, the accepted values. Correct that field and send the call again. Do not leave a field out to get past the check.

## INVALID_ARGUMENT
A value has the wrong type or is outside its range. The message names it. Correct it and send the call again.

## EXECUTION_ERROR
A program or a script stopped.
- With a script of your own, read the last lines of the message, correct that place and run it again.
- When Blender or another program did not start, `studio_info(action="status")` says what is missing. Tell the user.
