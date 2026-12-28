# Designing a sound

What the sound is made of, what is heard when, and how it changes is yours to decide. A program works the design out exactly as written. This page only says what the parts of the format do, how they are heard and how the pictures are read. Nothing here is a wish about the design, and the numbers are measurements, not advice.

## The request

- What the request fixes stays as it is given: lengths, orders, counts, pitches, and what it excludes.
- Charts and measurements describe the signal. Only a listener can say whether it brings the intended sound to mind. Keep those two kinds of evidence separate.

## Moments

- `marks` change nothing in the sound. The picture shows them as lines, and where one has `onset` it is checked that something begins there.
- What begins within 20 ms is heard as one attack, from about 30 ms on as two things.
- A layer is what can be changed, moved or taken away by itself. A layer at the same time and in the same frequencies as a louder one is not heard.

## Sources

- `hits`. `strike` is how long the contact lasts: above about 600 Hz divided by it in milliseconds the sound gets weaker by 12 dB per octave, so a longer contact is duller. `modes` are the tones the struck thing rings with. Larger and slacker things have lower ones, smaller and stiffer things higher ones, and `ring` gets shorter the more a thing is held, loaded or soft. Whole multiples of one frequency are heard as a string or a pipe, others as a solid thing. Two modes a few hertz apart beat at the difference between them. `noise` is the unpitched part of each strike.
- `rate` with `uneven` makes streams: below about 15 per second they are heard as single strikes, up to 30 as a rattle, above that as a tone when they are even and as a rush when they are not. A `rate` with keys speeds up or slows down.
- Without `scatter` every strike has the same level, pitch and balance, and a stream is heard as one sample over and over. `scatter.gain` makes strikes quieter by chance, `pitch` moves them as other sizes would, `spot` changes the balance of modes and noise and leaves the pitch.
- `tone` without `moves` repeats exactly from turn to turn. Random `moves` of `pitch` and `gain` make it waver. `harmonics` are its whole multiples, and `slope` says how fast they get weaker. `fm` with a ratio of 0.5 adds tones between them, which is heard as roughness, and a broken ratio adds tones that are no multiples, which is heard as metal. `partials` with their own `fade` die away each at its own speed.
- `noise` through a filter that stands still has the same colour and level all the time. Keys on `gain` and on the filter change it once over the layer, `moves` again and again. The same `together` in several layers moves them all alike.
- `clip` plays a recording with everything that is in it. Filters take away parts of it, other layers add to it.

## What it sounds through

- `resonances` let the surroundings of their frequencies pass and hold back everything between them. Where the source has no energy a resonance has nothing to let through. When their frequencies move upwards together, a cavity is heard to open.
- `filters` take away or lift a range. The air and what stands in between take the highs first, so a sound without them is heard as far, covered or soft. Low frequencies are heard as size.
- `drive` adds overtones and makes the level denser. Small speakers cannot play low tones, but the overtones of them.

## The course

- Levels are in dB, so a straight line downward is an even fade. Between two keys the curve runs straight.
- `gain` compares layers at their loudest moment. Two layers at the same level are heard as one sound, one 15 dB below another is only noticed where it is alone.
- `attack` is the time to full level. Up to 2 ms is heard as a blow, 10 to 50 ms as a push or a breath, a longer one as something that comes nearer.
- `loudness` places the sound among the others of the game. It is measured over the loudest 0.4 s, or over the whole of a loop, not at the peak.

## Place, takes, loops

- An engine puts its own room around what stands in the world, and `space` is heard in addition to that. An engine places a sound of `width` 0 at a point; a wider one has a left and a right side of its own. `send` below 1 gives a layer less of the space, which is heard as nearer.
- `vary` is how far takes differ, and how far an engine moves pitch and level each time it plays them. Without it only noise and `scatter` differ between takes. A changed pitch or colour also makes a sound harder to recognise as the same one.
- In a loop everything comes back after its length, so a single event that stands out is heard to return at that interval. Rates, pitches and moves are pulled to whole turns, so the seam needs no care.

## Looking

- Top: the wave and its level in dB below the loudest moment; blue marks where something begins, yellow lines your `marks`. Middle: the spectrum, low to high in octaves, where noise of slope -3 is evenly bright. Bottom: when each layer sounds. Below 300 Hz the picture smears by some hundredths of a second, above 3000 Hz it is sharp.
- Upright lines are clicks, level lines are tones with their fall, slanted ones moving pitches, speckle is noise.
- `octaves` are dB against the strongest, `falls` seconds after the loudest moment, `tones` the ones that stand out and how long they ring, `layers` how loud each comes out.
- A recording is measured in the same way, so its onsets, octaves, falls and tones can be compared with those of the design number by number.

## Changes

Takes are worked out separately and can differ in their endings as well. A louder, longer or more varied signal is not by that a better one. Notes of a person and blind observations say where a listener disagrees; the measurements do not. `space` lies over the layers after everything else, so a fault in a layer is still there under it.

When a current design is supplied, change what is asked for and what depends on it, and copy every other value exactly. Marks and layers hold their own times: moving one does not move the others. `measuredProblems` were measured on the current state.
