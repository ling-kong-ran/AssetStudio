---
name: assetstudio-sfx
description: Use when synthesizing game sound effects by sound class, layering variations, planning auto-foley cues, or importing and mastering WAV audio.
---

# Sound Effects (Sound Classes, Layering, Auto-Foley)

## When to use
- You need one-shot or looping game audio synthesized cleanly by sound class (no fixed static presets exist).
- You need an auto-foley cue plan for a scene, round-robin variations (up to 4), or loudness/true-peak mastering on an imported WAV clip.
- Do **not** use to place audio clips onto a scene timeline — use `scene(action="add_audio")` after synthesizing.

## Steps
1. **Inspect sound classes and engine status**:
   - `sfx(action="list_classes")` returns all 14 sound classes with valid materials, length bounds, loop flags, and loudness targets.
   - `sfx(action="status")` shows active synthesis/sample layering sources.
2. **Synthesize by `sound_class` (preferred) or free-text `prompt`**:
   ```json
   sfx(action="synthesize", sound_class="swing", name="Blade_LightSwing", params={"material": "blade", "weight": "light", "variations": 3})
   ```
   - `weight`: `"light"`, `"medium"`, or `"heavy"`.
   - `variations`: `1..4` (returns `data.audio`, `data.variations`, and `data.roundRobin` clip names).
   - Optional `params.layers` customizes layer balance; optional `params.durationSec` overrides duration within class bounds; optional `params.seed` makes renders reproducible.
   - Leave `params.source` out unless the user asks for one: with `"recipe"` or `"library"` only that source is used, and `SFX_NO_SOURCE` says why it cannot make the sound.
3. **Plan auto-foley for a scene**:
   ```json
   sfx(action="auto_foley", params={"scene": {"actors": [...], "items": [...]}})
   ```
   Inspect returned `clips`: any cue marked `filled: false` has no generated audio yet — synthesize it explicitly with `sfx(action="synthesize")`.
4. **Import & master external WAVs**:
   - `sfx(action="import_audio", name="Door_Creak", category="sfx", params={"filePath": "/abs/path/creak.wav"})`.
   - `sfx(action="master_audio", audio_id="<aud_id>", sound_class="mechanism")` normalizes loudness to the class's LUFS target and true-peak ceiling.
5. **Manage library & wire to scene**:
   - Browse with `sfx(action="list_library", sound_class="impact")`, remove with `sfx(action="delete_audio", audio_id="<id>")`.
   - Attach to Scene Director via `scene(action="add_audio", audio_id="<aud_id>", frame=12)`.

## Complete worked example
```json
// 1. Check classes & synthesize 3 round-robin footsteps on stone
sfx(action="list_classes")
sfx(action="synthesize", sound_class="footstep", name="Knight_StoneStep", params={"material": "stone", "weight": "heavy", "variations": 3, "seed": 101})
// -> returns {audio: {id: "aud_..."}, variations: [...], roundRobin: ["footstep_stone_01", ...]}

// 2. Synthesize a matching sword impact
sfx(action="synthesize", sound_class="impact", name="Blade_MetalParry", params={"material": "metal", "weight": "medium", "variations": 2})

// 3. Place on scene timeline at frame 18
scene(action="add_audio", audio_id="aud_...", frame=18, params={"volume": 0.9})
```

## Decisions that go wrong most often
- **Asking for preset IDs**: AssetStudio SFX has **no presets** — always supply one of the 14 `sound_class` IDs (see `reference-sound-classes`) plus `material` and `weight`, or a descriptive `prompt`.
- **Ignoring `filled: false` cues from `auto_foley`**: `auto_foley` only fills cues it can classify and synthesize; check every clip in the plan and synthesize unfilled cues explicitly.
- **Requesting `detail="full"` unnecessarily**: `detail="summary"` strips huge raw waveform float arrays; keep the default `"summary"` to avoid bloating context.
- **Picking an unsupported material**: a material the class does not list is refused with the allowed ones. Check `reference-sound-classes` first.

## Stop conditions
- **Done**: every required clip (and round-robin variation) is synthesized or imported, mastered to its class target, and archived (`audio.id` ready for `scene(action="add_audio")` or `scene(action="compose")`).
- **Hand back to user**: imported WAV exceeds `MAX_AUDIO_BYTES` (`HTTP_413`), or the user needs to audition subjective sound design choices.
