# Layering, Auto-Foley & Mastering (`layering-and-foley`)

## 1. Round-robin variations & layer shaping
- Generate 2–4 subtle variations for repeated gameplay sounds (footsteps, swings, hits, UI clicks) so they never sound robotic:
  ```json
  sfx(action="synthesize", sound_class="impact", params={"material": "wood", "weight": "heavy", "variations": 4, "seed": 7})
  ```
- Optional `params.params` tunes procedural tone (such as `distance` for classes that support room/outdoor tail reverb); optional `params.layers` overrides layer weights.
- Check `sfx(action="status")` to see whether sample layering sources are enabled alongside procedural synthesis.

## 2. Auto-foley cue planning
```json
sfx(action="auto_foley", params={"scene": {"actors": [...], "items": [...]}})
```
- The planner classifies actor animations and VFX events into sound classes and generates timed audio cues.
- Inspect every entry in `data.clips`:
  - Entries with `filled: true` already have an archived `audioId` ready to place on the timeline.
  - Entries with `filled: false` could not be matched automatically — call `sfx(action="synthesize", sound_class="...", prompt="...")` for each unfilled cue and attach it explicitly.

## 3. Importing & mastering external WAVs
- Import local WAV (<= `MAX_AUDIO_BYTES`):
  ```json
  sfx(action="import_audio", name="Gate_Slam", category="sfx", params={"filePath": "/abs/path/gate.wav"})
  ```
- Re-master any clip to match its target class LUFS and true-peak ceiling:
  ```json
  sfx(action="master_audio", audio_id="<aud_id>", sound_class="impact")
  ```
- Attach finished clips to the Scene Director timeline via `scene(action="add_audio", audio_id="<aud_id>", frame=24, params={"volume": 0.85})` or include `audioIds` in `scene(action="compose")`.
