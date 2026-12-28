# Directing Cues, Sockets, Shots & Export (`direct-and-export`)

## 1. Timeline cues & socket binding
- In `add_actor` and `compose`, `loop: false` holds the final pose and `loop: true` repeats playback. Omitting `loop` uses the selected clip's recorded setting. The scene protocol repeats unmarked clips. A saved actor keeps the setting in its own row.
- Place an actor: `scene(action="add_actor", asset_id="<glb_id>", frame=0, params={"role": "character", "x": 0, "y": 0, "z": 0, "rotation": 0, "scale": 1.0, "pivot": [0, 0, 0], "speed": 1.0, "loop": true, "clipIndex": 0})`. Frames count from 0 to the `frames` of the scene, at its `fps`. A scene is as long as it needs to be.
- A sound that belongs to nothing in the scene goes on the time line: `scene(action="add_audio", audio_id="<aud_id>", frame=24, params={"volume": 0.85})`. What an actor or effect causes belongs to its `sounds`, section 2.
- Attach a VFX item to an actor bone (or pass empty `actorId` to unbind):
  ```json
  scene(action="bind_vfx_socket", item_id="<vfx_item_id>", params={"actorId": "<actor_id>", "boneName": "RightHand", "mode": "follow", "x": 0, "y": 0, "z": 0})
  ```
- A design with `points` is moved from outside. Say which bone moves each one; `offset` is in metres along the axes of that bone, for a place that is no bone, such as the end of something it holds. The list replaces the one before, and a point you leave out moves as in the design's preview:
  ```json
  scene(action="bind_vfx_points", item_id="<vfx_item_id>", params={"pointBindings": [{"point": "<name in design.points>", "actorId": "<actor_id>", "boneName": "RightHand", "offset": [0, 0.8, 0]}]})
  ```
- A design with `bodies` lies on models from outside. Say which actor, or prop among the actors, each one is. The list replaces the one before, and for a body you leave out the stand-in of the design is shown:
  ```json
  scene(action="bind_vfx_bodies", item_id="<vfx_item_id>", params={"bodyBindings": [{"body": "<name in design.bodies>", "actorId": "<actor_id>"}]})
  ```

## 2. Sounds
`sounds` of an actor or effect are rules; dealing them puts the clips on the time line. They follow when the row starts elsewhere, runs faster or plays another motion.
- `when` gives the moments: `start` of the row; `contacts`, every time a foot of the actor comes down, measured from the motion that plays; `marker`, one of the actor's `events` or of the markers in the effect's design. `delay` moves the sound off the moment, a negative one lets it begin before: use it for a sound whose telling part is not at its beginning.
- `audioIds` take turns, so give several takes of a sound that comes again and again. `volume` is that of the strongest moment; `spread` makes the others quieter, half by how weak they are and half by chance.
- A sound the library does not have yet is `request` in words with `audioIds` empty. It stays silent and is named as missing until ids are filled in.
  ```json
  scene(action="save", scene_id="<sid>", name="<scene_name>", params={"revision": 3, "scene": {"...": "...", "actors": [{"...": "...",
    "sounds": [{"id": "steps", "audioIds": ["<id>", "<id>", "<id>"], "when": {"type": "contacts"}, "volume": 0.8, "spread": 6, "seed": 1}]}]}})
  scene(action="deal_sounds", scene_id="<sid>")
  ```
  `deal_sounds` replaces the clips it dealt before (`by` names their rule) and leaves alone what was placed or moved by itself. Deal again after a change of a rule, a motion or a start. `open` lists what is missing with its frames, `notes` what could not be dealt: `RIG_MAP_REQUIRED` means that nobody has said yet which bones of that model are its feet; that is said in the motion workshop, where the model gets its rig map.
- In the scene that is open in the app, give a row its rules with a command; the list replaces the one before, and the app deals by itself. An effect takes the same `patch` through `vfx(action="update_item", target="scene", item_id="<id>", params={"patch": {"sounds": [...]}})`.
  ```json
  studio_info(action="workspace_command", command={"type": "actor.update", "id": "<actor_id>", "patch": {"sounds": [{"...": "..."}]}})
  ```
- To make all sounds of a rule louder, quieter, earlier or later, change the rule. A dealt clip that is changed by itself, more than muted, no longer follows its row, and the next dealing puts a new one beside it.
- `audioCues` are missing sounds that belong to no row: `startFrame`, `name`, `request`.

## 3. Shots
A scene always has at least one shot; together they cover it from frame 0 to its end. All fields with units and limits: `scene(action="format", params={"parts": ["shots"]})`.
- `from` is the first frame of a shot. It lasts until the next one begins. `blend` goes over from the shot before during so many frames; without it the picture cuts.
- `frame` says what is to be seen, and the camera finds its place from the true size and pose of the models: `subjects` (actors, effects or bones; left out, everything whose `role` is not `environment`), `fill` (their share of the picture), `height` (only this part of them), `side` and `tilt` (where the camera stands around them), `offset` (where they lie in the picture), `follow`.
- `pose` puts the camera at a place instead, looking at a `target`. It is never corrected.
- `lens.mm` with the same framing changes the distance: the subjects keep their size, the depth behind them changes.
- `move.to` holds the values that are different at the end of the shot; `ease` says how the camera gets there.
  ```json
  scene(action="set_shots", params={"shots": [
    {"id": "wide", "name": "Wide", "from": 0, "lens": {"mm": 28}, "frame": {"fill": 0.6, "side": 30, "tilt": 6, "follow": "start"}},
    {"id": "face", "name": "Face", "from": 72, "lens": {"mm": 70}, "frame": {"subjects": ["<actor_id>"], "fill": 0.8, "height": [0.8, 1], "side": -25, "tilt": 0, "follow": "always"}}
  ]})
  scene(action="check_shots", scene_id="<sid>")
  ```
  `set_shots` replaces all shots of the open scene. `check_shots` returns where the camera stands, the `boxes` everything takes up at `frame` in metres, and `findings`: subjects cut off, hidden or without a known size, nothing in the picture, the eye in the ground or inside something, cuts to nearly the same picture, moves that are too fast, shots that are very short. A finding names the shot and the frame; look at that frame before you decide.
- The size of the picture is the scene's `frame` (`width`, `height`); `set` holds sky, haze, light, ground, simple bodies and look. `scene(action="format", params={"parts": ["set"]})` returns its fields and, under `sets`, a line about every set that ships with the app; `params={"set": "<slug>"}` returns the values of one. They are a start: take one whose light and place come close, then change what the scene needs, or write a set of your own.

## 4. Looking at the scene (`capture_viewport`)
- Seek and capture a local PNG screenshot:
  ```json
  scene(action="seek_timeline", frame=24)
  scene(action="capture_viewport", frame=24, params={"target": "scene", "maxWidth": 960})
  ```
  Open `data.path`: it is what the scene's camera sees at that frame, with its interfaces and without marks of the editor. Verify actor placement, VFX timing, and camera framing. `data.problems` names what is missing from the picture and why; do not judge what it names.
- For AI-assisted single-frame layout tweaks: `scene(action="ai_frame_edit", scene_id="<sid>", frame=24, item_id="<id>", instruction="move the lantern half a metre to the left", params={"pictures": [{"frame": 24, "image_path": "<capture>"}]})`, with a `capture_viewport` of every frame the instruction is about: the model that plans the edit sees nothing else of the scene. It changes actors, effects and sounds, not shots.

## 5. Save & export to an engine
- `scene(action="format")` lists every field of a scene. A field it does not know, a wrong unit or an id that is not in the scene is refused with its path.
- Save scene: `scene(action="save", name="<scene_name>", params={"scene": {...}, "description": "..."})`; with `scene_id` and `params.revision` it updates that scene.
- A row marked `vfxWithheld: true` holds a paid effect whose design is not shown to you. Keep the row and its `id` as they are, and save or export with the `scene_id` the scene was read from: the stored design is put back then. Under another or no `scene_id`, or with a new `id` (a copy of the row), `save`, `compose` and `export` end with `VFX_WITHHELD`; nothing is charged for it. To place the same preset once more, name it (`vfxIds`): that is the design of the shop, without the changes of the user.
- Export: `scene(action="export", scene_id="<sid>", name="<scene_name>", params={"target": "godot"})`. `format` `project` (when left out) is a project of its own that opens and plays; `package` is a folder to unpack into a project that is there. For `blender` there is only `project`, one `.blend` file, without effects and interfaces. What the engine cannot play is refused with `SCENE_INCOMPLETE`. Every actor, effect, sound, interface, lamp and shot is an object of the engine with the name it has in the scene, and one time line moves them: rename things in the scene before the first export, since later versions keep the names. Verify `data.counts` (`models`, `vfx`, `audio`, `interfaces`, `shots`), open `data.open`, and pass `data.notes` on to the user: they say what differs in the engine. `README.md` beside the scene says how to play it from a game.
