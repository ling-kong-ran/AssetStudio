# Directing Cues, Sockets, Frame Notes & Export (`direct-and-export`)

## 1. Timeline cues & socket binding (frames `0..179`)
- Place an actor: `scene(action="add_actor", asset_id="<glb_id>", frame=0, params={"role": "character", "x": 0, "y": 0, "z": 0, "rotation": 0, "scale": 1.0, "speed": 1.0, "loop": true, "clipIndex": 0})`.
- Place audio at impact/cue frame: `scene(action="add_audio", audio_id="<aud_id>", frame=24, params={"volume": 0.85})`.
- Attach a VFX item to an actor bone (or pass empty `actorId` to unbind):
  ```json
  scene(action="bind_vfx_socket", item_id="<vfx_item_id>", params={"actorId": "<actor_id>", "boneName": "RightHand", "mode": "follow", "x": 0, "y": 0, "z": 0})
  ```
- A design with `points` is moved from outside. Say which bone moves each one; `offset` is in metres along the axes of that bone, for a place that is no bone, such as the end of something it holds. The list replaces the one before, and a point you leave out moves as in the design's preview:
  ```json
  scene(action="bind_vfx_points", item_id="<vfx_item_id>", params={"pointBindings": [{"point": "<name in design.points>", "actorId": "<actor_id>", "boneName": "RightHand", "offset": [0, 0.8, 0]}]})
  ```
- Adjust lighting and camera: `scene(action="set_environment", params={"environment": "saltlake"})` (`studio`, `saltlake`, `aurora`, `desert`, `lava`, `rainstreet`, `starport`, `sanctum`), `scene(action="set_camera", params={"preset": "closeup"})` (`director`, `top`, `closeup`, `orbit`).

## 2. Visual check loop (`capture_viewport` + `frame_notes`)
- Seek and capture a local PNG screenshot:
  ```json
  scene(action="seek_timeline", frame=24)
  scene(action="capture_viewport", frame=24, params={"target": "scene", "maxWidth": 960})
  ```
  Open `data.path` and verify actor placement, VFX timing, and camera framing.
- For AI-assisted single-frame layout tweaks: `scene(action="ai_frame_edit", scene_id="<sid>", frame=24, item_id="<id>", instruction="pull camera slightly back and lift rim light")`. When a sound in the plan fails, `error.details.patches` holds the whole plan: send it with `apply_patches` (the same `scene_id`, `params.patches`). `ai_frame_edit` again would pay for another plan.
- Work open user review notes pinned to timeline frames:
  ```json
  frame_notes(action="list", status="open", scope="scene")
  frame_notes(action="update_progress", note_id="<nid>", status="in_progress", scope="scene", step_message="Adjusting camera height")
  frame_notes(action="update_progress", note_id="<nid>", status="resolved", scope="scene", reply="Raised camera preset and re-captured frame 12")
  ```
  Use `frame_notes(action="wait_open", scope="scene", timeout_seconds=20)` when waiting for the user to drop a new note.

## 3. Save & export engine bundle
- A scene has one name for each value, and a field it does not know is refused with `UNKNOWN_FIELD`: `name`, `actors` (rows: `assetId`, `speed`, `startFrame`, ...), `items` (rows: `kind`, `color`, the design in `vfx`, ...), `audioClips` (rows: `audioId`, `startFrame`, `volume`, ...), `camera` (`{"preset": "closeup"}`, optional `fov`, `position`, `target`), `environment`, `fps`, `durationFrames`.
- Save scene: `scene(action="save", name="<scene_name>", scene_id="<optional_existing_id>", params={"scene": {...}, "description": "..."})`.
- A row marked `vfxWithheld: true` holds a paid effect whose design is not shown to you. Keep the row and its `id` as they are, and save or export with the `scene_id` the scene was read from: the stored design is put back then. Under another or no `scene_id`, or with a new `id` (a copy of the row), `save`, `compose` and `export_bundle` end with `VFX_WITHHELD`; nothing is charged for it. To place the same preset once more, name it (`vfxIds`): that is the design of the shop, without the changes of the user.
- Export bundle: `scene(action="export_bundle", scene_id="<sid>", name="<scene_name>", params={"target": "unity|godot|unreal|blender"})`. Verify `data.counts` (`models`, `vfx`, `audio`) and `data.bundlePath`. Godot opens the bundle as a project; Unity (menu) and Unreal (`assemble_in_unreal.py`) build the scene themselves, with every clip, socket and outside point in place. `data.warnings` holds the steps for the engine: pass them on to the user.
