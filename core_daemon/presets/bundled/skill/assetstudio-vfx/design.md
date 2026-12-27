# How an effect is written down

What the effect is, how it looks, how it moves and how many layers it has is yours to decide. This page only says what the parts of the format do where their names do not tell it. Nothing here is a wish about the design, and the numbers are measurements of what is seen, not advice.

## The request and its pictures

- What the request fixes stays as it is given: numbers, sides, orders, colours, and what it excludes.
- A picture marked as a reference shows what is wanted. Moments of a video carry the second they were taken at; the effect is held against the same second.

## Time

- There are 30 frames in a second. A phase with `loop` repeats until the game goes on to the next one, any other plays once.
- A loop has no visible seam where the last value of every track equals its first one and every life fits into one turn.

## Brightness and colour

- The picture is shown without any post processing. What a layer gives off is `glow` times `color` times its pattern, and 1 in all three channels is the white of the screen. Everything above 1 is cut off: there a colour turns towards white, and pattern and shades are gone. `add` layers that lie over each other add up, so four of them at 1 are 4. Nothing spreads by itself: a halo is a layer of its own. A game with post processing of its own may show what is above 1 as a halo.
- `add` cannot be seen on white ground, and dark `mix` cannot be seen in the dark.
- `light` is in candela. What arrives is the intensity divided by the square of the distance in metres. On the dark grey ground of the stage 3 that arrive are a faint shine, 10 a clearly lit patch, 30 strong light, and 100 are near white. All lights that shine at the same time add up. `range` is where a light ends.
- A `light` is seen only on what it meets: the ground, `lit` layers, and gas with `scattering`. Air stays as dark as it was.
- `shadows` are those of a point: hard edged.
- `lit` is seen by the light of the scene and of the effect, `add` and `mix` only by their own `glow`. `mix` without `glow` is black.
- `lit` is a surface: `roughness` is how wide its highlights are, `metallic` whether they take its colour, `clear` how much of what is behind it comes through, `bump` how deep its pattern lies. Without `bump` the pattern is flat. A ribbon that always faces the viewer is lit as a round body.
- `colorBy` value runs the colours along the brightness of the pattern, so its bright and dark places have different ones; life gives the whole layer one colour at a time.

## Kinds of layers

- A `volume` has depth from every side. `particles`, `mesh`, `surface` and `ribbon` are bodies, sheets and bands in space; a sprite and a ribbon with `facing` camera always turn to the viewer. The game camera goes around all of it.
- A `wake` ribbon is the way a thing has come. `travel` moves the whole effect in its phase, and tracks of a layer come on top of that.
- `design.points` are places the game moves. A ribbon that is `heldBy` them follows them; everything else stays at the place of the effect. The movement written down for a point is what pictures and preview show, the game replaces it.
- `design.bodies` are models the game moves. A `mesh` whose `shape` is a `body` is drawn on the surface of the model and bends as it bends; `particles` whose `area` is a `body` start all over that surface, `outward` away from it, and stay on it when `attached`. `offset` is the distance from the surface; at 0 half of a sprite is inside. The pattern covers the longest side of the model once, so `noise.scale` is how many repeats fit along that side. The shape in the preview is a stand-in, the game brings another outline.
- A texture is painted by somebody who has only its `prompt`, the pictures you point at, and what the app says about the layers it lies on. With `reference` it is painted after one place of a reference picture or video, cut out for whoever paints it and, if `flat`, straightened to how it looks from above.
- `tile` repeats the picture of a ribbon at a fixed length; without it one picture is stretched over the whole ribbon.
- `erode` eats a pattern away from its dark places to its bright ones, `reveal` uncovers it, `opacity` makes all of it fainter at once.

## Size and motion

- Everything is in metres. For comparison: a person is about 1.75 m tall. `radius` is the area that matters for play.
- `scale` changes the size of a whole layer. `stretch`, and `aspect` for a sprite, change its directions each by itself.
- `particles`: `release` [0, 0] is one burst, [0, 1] a stream over the whole length of the layer. `gravity` 9.8 is that of the earth. `smear` lengthens a `streak` by the way it flies in that time. `drag` slows a particle against the air; with `carriedBy` it brings it to the speed of the fluid it is in, 5 to 20 almost at once, below 1 hardly.
- `volume`: `density` is per metre. At 0.5 a body of two metres is a veil, at 10 it hides what is behind it. `detail` breaks up its edges, `detailScale` is how fine, `drift` moves that pattern. `position` is the centre of the box: when `scale` changes, both ends move unless `position` moves along.

## Simulated fluids

- The box is the layer's `size`. What is in it thins out towards the sides and the top, and what reaches them is gone. Layers with the same box and the same numbers share one recording. Every other one costs seconds to make, with `cohesion` a minute or more, and memory to play.
- `cohesion` 0 is a fluid that mixes with the air: its outline curls, frays and grows softer. Above 0 it holds together: it is drawn out into sheets and threads, tears and falls. Its outline stays hard. At 0.03 it breaks up into thin threads and small drops, at 0.5 and more it stays in fewer, rounder parts.
- `steady` true keeps feeding the source: the gas stays attached to it and is drawn out into pointed shapes. False lets it go into still air, where without `cohesion` it rolls up into round heads; `swell` and `open` say how large and how fast.
- `patches` makes parts of the source stronger than others and leaves gaps between them towards 1, `grain` is how wide these parts are.
- `velocity` and `lift` say how far it is drawn out. Three times the height of the box per second with a `lift` of 100 to 200 tears it upwards, a third of that speed with a tenth of that lift lets it rise slowly. `outward` with little `lift` spreads it along the ground.
- The gas is worth 1 where it leaves the source and is used up after `life`. That worth runs through the colours of `emission` and the opacity of `scattering`.
- `emission` draws gas that shines, `scattering` gas that catches light; a layer can have both. `glow` and `density` make shining gas darker and thinner over its life and leave its hue, `tint` changes the hue.
- `second` is another substance in the same fluid, with a course of its own: what `emission` draws and what `scattering` draws then move as one, and each is hidden where the other is dense in front of it. Its `amount` says when there is how much of it, counted from leaving the source.
- With `cohesion` a `lift` of -9.8 is the pull of the earth. `open` is how long the source gives. Where the fluid lands it runs out flat over the floor of the box. A disc that throws upwards and `outward` with `patches` opens into a bowl with a wavy rim at 0.3 and into single spikes at 0.75; an `inner` leaves its middle empty.
- `roughness` in `scattering` gives a fluid a closed surface with highlights, the surroundings in it and the picture behind it bent. `density` is how far one sees into it: 1 is clear, 5 cloudy, 30 opaque.
- `play` 1 over the life of a layer runs the recording once: with `seconds` 0.6 and a length of 36 frames a steady gas moves at its own speed with `play` [[0, 0], [1, 2]].

## Cost

Every pixel that is covered several times costs time on every machine. Volumes and large sprites cost the most, then lights with shadows. The pictures of a design come with the milliseconds that were measured.

## Changes

When a current design is supplied, answer only with the parts that change, each one whole, and copy the values in them that stay. Keep ids, and leave locked parts alone. Pictures marked as current show the design as it is now. Where a reference and the current state stand side by side for the same moment, the camera is the same as far as it could be measured. Another number for a fluid is another fluid, with another outline everywhere. `measuredProblems` were measured on the current state.
