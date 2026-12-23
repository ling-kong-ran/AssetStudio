---
name: assetstudio-scene
description: Use when composing, directing, timing, capturing, reviewing with frame notes, or exporting a multi-asset 3D scene with actors, VFX, audio, lighting, and cameras.
---

# Scene Direction (Actors, Cues, Cameras, Export)

## When to use
- You have archived 3D models/characters (`assetId`), VFX presets/specs, and audio clips (`audioId`) and want to assemble a unified scene, direct timing/sockets/cameras, or export an engine scene bundle.
- You are responding to timeline review feedback via `frame_notes`.
- Do **not** use to build raw 3D models, motions, VFX graphs, or audio clips from scratch (use their workshop tools first).

## Two paths: headless compose vs live Scene Director
- **Headless (no desktop viewport required)**:
  1. `scene(action="compose", name="Boss_Arena", params={"assetIds": ["glb-..."], "audioIds": ["aud-..."], "vfxIds": ["rune"], "target": "godot"})` — creates, saves, and optionally exports a bundle headlessly. Omit `target` to save without exporting.
  2. Export any saved or explicit scene payload via `scene(action="export_bundle", scene_id="<sid>", name="Boss_Arena", params={"target": "unity"})`.
- **Live Scene Director (desktop app open)**:
  1. Load or start a scene (`scene(action="list_saved")` / `scene(action="load", scene_id="<sid>")`).
  2. Add actors (`scene(action="add_actor", asset_id="<glb_id>", frame=0, params={"role": "character", "x": 0, "y": 0, "z": 0, "scale": 1.0})`), audio (`scene(action="add_audio", audio_id="<aud_id>", frame=18)`), and VFX (`vfx(action="add_to_scene", preset_id="<selected_preset_id>", target="scene")`).
  3. Bind VFX to character bones (`scene(action="bind_vfx_socket", item_id="<vfx_item_id>", params={"actorId": "<actor_id>", "boneName": "RightHand", "mode": "follow"})`).
  4. Direct environment (`set_environment`), camera (`set_camera`), and playhead (`seek_timeline`, frames `0..179`), then inspect with `scene(action="capture_viewport", frame=24)`.
  5. Save via `scene(action="save", name="...", params={"scene": {...}})` and export via `scene(action="export_bundle")`.

## Complete worked example
```json
// 1. Headlessly compose a scene from an archived model, VFX, and audio clip
scene(action="compose", name="Tavern_Showcase", params={
  "assetIds": ["glb-lantern01"],
  "audioIds": ["aud-fire_amb01"],
  "vfxIds": ["rune"],
  "target": "godot"
})
// -> returns saved scene + exported Godot bundlePath

// 2. Or export an explicit payload to Unity
scene(action="export_bundle", name="Tavern_Showcase_Unity", params={
  "target": "unity",
  "actors": [{"assetId": "glb-lantern01", "name": "Lantern", "x": 0, "y": 0, "z": 0}],
  "items": [{"id": "fx1", "kind": "sparks", "color": "#ffd27f", "vfx": {...}}],   // vfx: the graph from vfx(action="plan")
  "audioClips": []
})
```

## Decisions that go wrong most often
- **Exporting an empty scene**: `scene(action="export_bundle")` with empty `actors`, `items`, and `audioClips` fails with `HTTP_422` — include at least one actor, VFX item, or audio clip.
- **Assuming a cloud preset in `vfxIds` always opens**: finished VFX presets are cloud presets. If the account cannot open one now (signed out, offline, no commercial licence, lapsed subscription), `compose` still succeeds: that item keeps its reference (`originPreset`) with no design and an `unavailable` record (`code` such as `AUTH_REQUIRED`, `NOT_ENTITLED`, `ONLINE_REQUIRED`, `OFFLINE_NOT_CACHED`), it stays out of the exported bundle, and `data.effects` and `data.warnings` say why. Nothing else is substituted for a preset you named. An effect described only by `prompt` (no `assetId`) is designed by the design model, and its textures are drawn; no preset takes its place.
- **Composing again from the words after an error**: when a texture cannot be drawn, a gas cannot be simulated or the export fails, the error holds everything made so far in `error.details.items`. Say what is missing and, once it is put right, send exactly these rows back as `items`: the designs and pictures in them are not paid for again.
- **Passing `scene_id` to `scene(action="compose")`**: `compose` always creates a new scene and rejects `scene_id` with `HTTP_422`. Use `scene(action="save", scene_id=...)` to update an existing scene.
- **Calling live viewport actions when the desktop UI is closed**: `add_actor`, `add_audio`, `seek_timeline`, `capture_viewport`, `set_environment`, and `set_camera` dispatch commands to the live desktop UI. If it is closed, ask the user to open it. `compose`, `save` and `export_bundle` work without it, but nobody has looked at the scene then: say so.
- **Mixing `frame_notes` scopes**: `scope="vfx"` and `scope="scene"` are strictly isolated; `update_progress` and `delete` fail if `scope` does not match the note's scope.

## Stop conditions
- **Done**: scene is saved (`scene_id` returned), `capture_viewport` (when live) verifies framing and timing, open `frame_notes` are resolved, and `export_bundle` returns `bundlePath` with expected `counts`.
- **Hand back to user**: desktop viewport is offline when live capture is required, or user creative review is needed on lighting/camera composition.
