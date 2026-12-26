---
name: assetstudio-concept-drafts
description: Use when the user describes a 3D model without a concept image or provides a concept picture that should be checked and optionally redrawn before modeling.
---

# Concept Drafts & Concept Image Checks

## When to use
- The user describes a 3D model in text and has no concept image yet.
- Start a new draft only for requested exploration or missing essential references. A usable attached image goes directly to the assigned modelling step.
- Do **not** skip directly to `model_3d(action="create_asset")` on an unapproved image you generated yourself.

## Steps
1. **Check an existing user image (non-blocking)**:
   ```json
   model_3d(action="concept_check", params={"image_path": "/abs/path/user_concept.png"})
   ```
   Report any `findings` to the user and offer a clean redraw via `concept_draft(params={"redraw_from": "/abs/path/user_concept.png"})`, or proceed directly with their picture if they prefer.
2. **Propose a concept draft when no image exists**:
   ```json
   model_3d(action="concept_draft", prompt="weathered brass lantern with glass globe", params={"notes": "3/4 view from slightly above", "count": 1})
   ```
   - `count` defaults to `1` (max `4` per round).
   - If `data.channelMessage` is set, there is no image channel: generate the image using your own image tool with `data.prompt` and the pictures in `data.references`, save locally, and attach it:
     ```json
     model_3d(action="concept_draft", job_id="<cd_id>", params={"images": ["/abs/path/candidate.png"]})
     ```
3. **Wait for user approval (user-only boundary)**:
   Poll status:
   ```json
   model_3d(action="concept_draft", job_id="<cd_id>", operation="status")
   ```
   - `state == "waiting"`: stop and wait for the user to inspect in the desktop app.
   - `data.drawError` is set: the image channel drew nothing, and the text says why. The draft shows it to the user with a button to try again. Ask for it again with `concept_draft(job_id="<cd_id>", operation="propose")`, attach a picture from your own image tool, or tell the user and wait.
   - `state == "declined"`: read `data.declineNote`, open the pictures in `data.references` (the last one is the candidate the note is about), revise, and submit a new round with `concept_draft(job_id="<cd_id>", params={"notes": "...", "images": [...]})`.
   - `state == "approved"`: the product automatically creates `data.singleAssetJobId`. Continue with `model_3d(action="asset_status", job_id="<singleAssetJobId>")` and switch to `assetstudio-modeling`.

## Complete worked example
```json
// 1. Propose draft (reads active project brief automatically)
model_3d(action="concept_draft", prompt="compact field generator with steel frame and fuel cap", params={"assumption": "portable 0.6m diesel unit", "count": 1})
// -> returns {id: "cd_8f2a...", state: "waiting", candidates: [...]}

// 2. Poll after user responds in desktop app
model_3d(action="concept_draft", job_id="cd_8f2a...", operation="status")
// -> state: "approved", singleAssetJobId: "sa_41b9..."

// 3. Hand off to single-concept modeling
model_3d(action="asset_status", job_id="sa_41b9...")
```

## Decisions that go wrong most often
- **Trying to approve via MCP**: passing `operation="approve"` or `params={"approve": true}` is rejected with `USER_ONLY_ACTION`. Only the user in the desktop app may approve or decline.
- **Starting modeling before approval**: never pass an unapproved draft candidate path to `create_asset`.
- **Treating `concept_check` findings as hard blockers**: `concept_check` is strictly advisory; if the user wants to model from their original photo as-is, respect their choice.
- **Generating 4 candidates by default**: start with `count: 1` (or `2`) so you do not burn image credits unnecessarily.

## Stop conditions
- **Done**: `state == "approved"` and you have handed off to `model_3d(action="asset_status", job_id=data.singleAssetJobId)`, or the user explicitly chose to model from their checked original image.
- **Hand back to user**: `state == "waiting"` (awaiting user click in desktop app), or neither an image channel nor an agent image tool is available to produce a candidate.
