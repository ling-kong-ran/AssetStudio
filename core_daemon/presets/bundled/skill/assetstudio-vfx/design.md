# Designing a game effect

You own the idea, the timing and every value. The format below only says what can be drawn. Read the whole request first: separate what is asked for from what is excluded, and keep given numbers, sides and orders. When pictures are supplied they are evidence; moments of a video carry the second they were taken at, and the effect has to be at the same point then. Read from them the silhouette, the proportions against people or objects, the brightness order, the colours of core, middle and rim, how much of the picture is covered, and what changes from one labelled time to the next. Reproduce what matters in motion and light, not a single still.

Go through the labelled moments one after the other and account for each: what is there, where it stands, how large it is against the people, and which layer shows it at that time. What is seen in one moment and still in the next stays. What is seen in a single moment only, such as a throw, a trail or a flash, is a beat of its own and needs its layer too. What moves from one place to another between two moments moves in the effect, and what happens there afterwards happens at the new place.

## Time first

- Split the effect into the phases a game needs: gathering or warning, flight, contact, aftermath. Use only those that exist. A phase that waits for the game (a flight, a charge that is held, a lasting state) loops; everything else plays once. In a loop every layer must close: the last value of a track equals the first, and lives fit into one turn.
- Decide the beats before the layers: when it starts, when it peaks, when the shape is readable, when it is over. Contact should be felt within two or three frames. What is quick starts at full strength and falls off early; what is heavy starts slowly and lingers. Put most of a curve's change into its first third for impacts, spread it for ambient motion.
- Let things overlap. Layers that all start and end together read as one flat image. Light leads, bodies follow, what remains stays last.

## Then the layers

Give each layer one job, and drop the ones without a job:

- The body: the large shape the player recognises at a glance. One or two layers carry most of the picture.
- The accent: a small, very bright part that shows where the energy is. Keep it much smaller and shorter than the body.
- The detail: many small parts that show speed, direction and material. Vary size and life widely; a few large pieces among many small ones look natural.
- The contact: whatever ties the effect to the ground or the target. Without it the effect floats.
- The light: a bright effect must light its surroundings. Give it the same timing. Its colour is the saturated middle of the bright layer, not the near white core: on grey ground a pale yellow light turns greenish, an orange one looks hot.
- The residue: what remains and fades after the peak.
- The impact on the viewer: a bent picture or a camera shake, short, and only for strong moments.

Choose the kind by how the thing exists in space. Gas that has depth is a `volume`. Solid pieces are `particles` drawn as solids or a `mesh`. Things that lie on the ground are a `surface`. Lines, arcs and what a moving thing leaves behind are a `ribbon`. A `particles` layer of one sprite is a glow or a flash. Do not fake a deep thing with a flat one: the game camera moves around it.

## Light and colour

- `glow` is brightness against a white sheet of paper at 1. A visible glow needs 2 to 4, a hot accent 6 to 20, a single frame of flash up to 60. If everything glows nothing does: keep the large layers low and the small ones high.
- What shines goes from near white in the core over a saturated middle to a dark, saturated rim, and the same way in time as it fades. Do not end a glowing gradient in grey. Give a glow or a flash of one sprite its colours by `value`: one colour over the whole sprite reads as a paper disc.
- Bright `add` layers disappear on bright ground, dark `mix` layers disappear at night. An effect that must read everywhere needs both a bright and a dark part.
- `light` is in candela. What arrives is the intensity divided by the square of the distance in metres: on dark grey ground 3 is a faint glow, 10 a clearly lit patch, 30 strong light, 100 and more washes the ground out to near white and belongs to a flash of a few frames. So a lamp 2 m above the ground needs 40 for a clearly lit patch, one at 1 m needs 10. Lights add up: count all that shine at the same time. `range` is where it ends, two to four times the radius of the effect.
- A `light` shows only on what it meets: the ground, bodies, and gas with `scattering`. Empty air stays as dark as it was, however strong the light is. Where the air itself is seen to brighten, that is a layer of its own.
- `shadows` are hard edged, as from a small bright source: a point or a lamp. A large shining body casts hardly any: leave them off there.
- What has no light of its own is lit by the scene and by the lights of the effect. Do not make it glow to be seen.

## Size, density and motion

- A person is 1.75 m tall. State sizes against that. `radius` is the area that matters for play, not how far loose parts fly.
- `scale` makes a whole layer larger or smaller. `stretch`, and `aspect` for a sprite, change its directions each by itself over its life: what widens while it sinks, or gets thinner while it is drawn out, needs these. With `scale` alone a shape is only enlarged.
- `volume`: `density` is per metre. At 0.5 a body of two metres is a veil, at 10 it hides what is behind it. `detail` 0.6 to 0.95 gives broken edges. `detailScale` near 3 suits a body of two metres, higher values suit smaller ones. `drift` is what makes it live. Leave room in the box in the direction it moves. `position` is the centre of the box: when `scale` changes and one side has to stay where it is, move `position` along.
- `simulated` is a fluid that moves as its numbers say, so use it for what flows while the player looks at it. The box is the layer's `size`; what is in it thins out before the sides and the top, so leave a quarter of the width free on each side and let the tips end below the top. Layers with the same box and the same numbers share one recording, each other one costs seconds to make and memory to play: six different ones are a lot.
- What the outline does decides `cohesion` and `steady`, not what the thing is called or how briefly it is seen. Follow one piece of it over several pictures. An outline that curls, frays, grows softer and is gone in the air has `cohesion` 0. One that stays hard, opens into sheets with holes and threads, or falls apart into pieces that come down again has more, and how large the pieces are says how much. Pointed ends that are drawn out, up, along the ground or outwards need `steady` true, also for a burst of a few frames; round heads that swell and roll need it false. When a design is held against a reference and its outline does something else, change these two; the other numbers do not get there.
- `steady` true keeps feeding the source: the gas stays attached to it and is drawn out into pointed shapes. `patches` towards 1 leaves gaps between them. `velocity` and `lift` say how far they are drawn out: three times the height of the box per second with a lift of 100 to 200 is violent, a third of the speed with a tenth of the lift is calm. `life` says where they end: the gas is worth 1 where it leaves the source and is used up after that time, a third of a second close to it, a second far away.
- Without `cohesion`, what starts into still air (`steady` false) always rolls up into a round head; `swell` and `open` say how large and how fast. What has to shoot out in one direction is a steady gas that `scale` and `position` bring out within a few frames and `density` thins out afterwards.
- `outward` with little `lift` spreads the gas along the ground. `emission` draws gas that shines, `scattering` gas that catches light; a layer can have both, and what the gas is worth runs through the colours of the first and the opacity of either. `glow` and `density` make shining gas darker and thinner over its life and leave its hue: what is near white ends in grey. `tint` takes the hue somewhere else over that life.
- With `cohesion` above 0 the fluid is thrown, stretches, tears and falls instead of curling: give it `lift` -9.8 and a `life` longer than the recording. Compare the number with the speed of the throw: far below it the fluid ends as drops, near it as threads and lumps, above it in one piece. `patches` splits it into pieces that leave fastest in their middle, `grain` is how wide they are; a `grain` larger than the source gives it a smooth outline. With a `density` of 30 and more it is solid, its outline drawn in the first colours of `color` and `glow`, its inside in the last.
- `play` 1 over the life of a layer runs the recording once: at `seconds` 0.6 and a length of 36 frames a steady gas needs `play` [[0, 0], [1, 2]] to move at its own speed. Slower than half of it looks like syrup.
- `particles`: 0.01 to 0.06 m reads as a point, 0.03 to 0.15 m as a splinter, 0.15 to 0.5 m as a body. Bursts have `release` [0, 0], streams [0, 1]. Give falling things gravity 9.8 and contact with the ground; give light things drag and turbulence. A `streak` with `smear` 0.02 to 0.05 s shows speed.
- A moving thing needs its trace. Use a `wake` ribbon for the thing itself and unattached particles for what it sheds. `travel` moves the effect in its phase, so do not move the layers as well.
- Some lines belong to things the effect does not own: they join two of them, or trace one the game moves in its own way. Name those places in `design.points` and let ribbons be `heldBy` them, instead of guessing the way with an arc or a track. Give each point the movement and the distances it will have in play, since pictures and preview show that; the game replaces it. Everything else of the effect stays at the place of the effect.
- `tile` is for a pattern with a size of its own, which has to stay the same however long the ribbon gets. Without it the picture is stretched, which suits a glow that thins out towards its ends.
- A drawn texture is painted by somebody who has only its `prompt` and the pictures you point at. With `reference` a texture is painted after one place of a reference picture or video, cut out for whoever paints it and, if `flat`, straightened to how it looks from above.
- Break up symmetry with `noise`, `variation`, `irregular` and different lives. Let `erode` eat a shape away instead of fading it evenly.

## Cost

Every pixel covered several times costs time on every machine. Prefer few large layers. Volumes and large sprites are the most expensive, then lights with shadows. A frequent small effect should stay under ten layers and 150 particles, a rare large one under twenty layers and 800, the one great moment of a game under thirty.

## Changes

When a current design is supplied, change what the request asks for and what depends on it, and answer with these parts only, each one whole. Inside a part you change, copy every value that is right. Keep ids, and leave locked parts alone. If the pictures show the current state, find the layer that causes what is criticised before you change numbers. Where a reference and the current state stand side by side for the same moment, the camera is the same as far as it could be measured. Check it on the people in both pictures and judge sizes against them, then compare in this order: covered area and height, brightness and colour of the surroundings, shape of the silhouette, number and size of the parts, what is missing, what is too much. Correct the largest difference first. `measuredProblems` were measured on the current state: put them right as well.
