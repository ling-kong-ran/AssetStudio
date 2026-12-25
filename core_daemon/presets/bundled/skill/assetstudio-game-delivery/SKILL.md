---
name: assetstudio-game-delivery
description: Use when a finished 3D model needs LODs, colliders and engine files, or has to be checked or published into Unity, Unreal, Godot or Blender.
---

# Delivering a model

Keep the high-poly model and its textures as they are and derive the game model from them, so that a later export can start there again.

## Which call

- A single-concept job (`sa_...`): `model_3d(action="asset_deliver", job_id="<id>", params={"review": {"<part>": "what you checked; what is inferred"}})`. Every key of the preview's `inventory` needs an entry.
- A 4-view task (`am_...`): delete helper objects, put the origin at the centre of the base, then
  `model_3d(action="blender_session", params={"session_id": "<task>", "op": "deliver", "category": "medium_prop", "platform": "pc", "target_length": 1.2, "ref_4view_path": "<sheet>", "task_id": "<task>", "name": "..."})` and `model_3d(action="task_complete", params={"task_id": "<task>", "asset_id": "<assetId of the delivery>", "deliverables": {...}})`. Without `ref_4view_path` the reduced model is not compared with the original.
- A component set or any other model: `model_3d(action="build_game_asset", params={"component_set_id": "<id>", "category": "medium_prop", "platform": "pc"})`, or `asset_id` in place of the set.

`category` and `platform` decide the limits for triangles, LODs and textures. The answer names the limits it used; a limit the user gave goes into `params.budget`.

`model_3d(action="delivery_audit", asset_id="<id>")` reports structure, size, pivots and textures of any model. It changes nothing.

Publishing into a project, and replacing a version that is already there, is in `assetstudio-game-delivery/engine-import`.

## What a result proves

The checks read the files back. They do not show how an engine plays them: report an engine as tested only when it was run. When a delivery fails, pass on its reason and do not hand over an earlier file as if it were the new one.

Exports may be used commercially on every plan, for good. A file with paid content also records the code of the account that exported it.
