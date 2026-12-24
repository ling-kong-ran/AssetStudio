---
name: assetstudio-sfx
description: Use when making, changing or importing game sounds, or planning the sounds of a scene.
---

# Sound workshop

A sound is a design: layers with a source, a course and a place in time, worked out by a program. The same design, seed and take always give the same sound. A saved entry carries its design, so a later change goes on from there.

## A new sound

1. Read `assetstudio-sfx/design`. `sfx(action="contract")` returns the format and `clips`: the sounds that come with the app, each usable as the source of a layer.
2. `sfx(action="render", params={"design": {...}})` stores nothing. It returns `audioPath`, `picturePath`, what was measured (`heard`) and what is wrong (`issues`). Open the picture. Correct the design and render again until nothing is left that you did not mean.
3. For something that is heard again and again render some takes, `"take": 1` to `"take": 7`; take 0 is the design as written. Another `seed` draws the chance in it anew.
4. `sfx(action="save", name="...", category="sfx", params={"design": {...}, "takes": [0, 1, 2, 3]})` puts the takes into the library as entries that belong together. `category` is `sfx` for something that happens, `ambient` for a place or a state that goes on, `voice` for a voice.

You cannot hear the result. Say what you could only judge by its picture, and let the person listen.

## A change

- `sfx(action="get", audio_id="<id>")` returns the `design` and the `clips` of an entry. Change the design, pass both to `render` and `save`. For a recording it is a design that plays it, to which layers, filters and a space can be added. The old entry stays.
- `clips` names further material for `source.clip`: `params={"design": {...}, "clips": {"door": {"audioId": "<id>"}}}`.

## The library

- `sfx(action="import", name="...", category="sfx", params={"filePath": "<path>"})` takes a recording in any common audio format.
- `sfx(action="list")` lists the entries; those with the same `group` were saved together. `rename` takes `audio_id` and `name`.
- `sfx(action="delete", audio_id="<id>")` removes one for good. `usedBy` in the answer of `get` names the scenes that would lose it: ask before you do.
- `sfx(action="export", params={"audioIds": ["<id>"], "format": "ogg"})` writes a zip of files named after the entries.

## Into a game

- `sfx(action="export", params={"audioIds": ["<id>", "<id>"], "target": "godot"})`, or `unity` or `unreal`, writes a zip to unpack into a project. The takes that were saved together become one sound of the engine: it plays them in turn, never one twice in a row, and moves pitch and level by up to what `vary` says. `audioIds` says which takes come along. The README in it says how the game plays the sound.
- With `"projectPath"`, a project the person has chosen in the app, the takes of one sound go straight into it. Sent again, they take the place of the old ones; what refers to the sound keeps it. `"replaces"` puts them in the place of another sound: the `ident` from the receipt of that one.
- `FILES_CHANGED` names files that someone changed in the project; nothing was written. Ask what should stay.

## The sounds of a scene

`assetstudio-scene/direct-and-export` says how an actor or effect gets its sounds and when they play. Several takes of one sound there take turns. A sound that is still missing stands in the scene in words, `request`: design it from them.

## When it does not work

- `SOUND_DESIGN` names every place of the design that breaks the format. Correct all of them at once.
- `SOUND_RECORDING` means that a recording cannot be read or is gone. Ask for it again; do not put another in its place.
- Speech with words and music with a tune are beyond a design. Say so and ask for a recording.
