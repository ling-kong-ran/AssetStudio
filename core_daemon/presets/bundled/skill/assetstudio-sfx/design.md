# Designing a sound

You decide what is heard and when; a program works the design out exactly as written. Charts and measurements describe the signal. Only a listener can say whether it brings the intended sound to mind. Keep those two kinds of evidence separate. Read the whole request first. Separate what is asked for from what is excluded, and keep given lengths, orders, counts and pitches. For something that does not exist, decide what it would be made of and how it would work, and design that.

## First what happens

- Write down the events before any numbers: what starts it, what answers, what comes loose, how it ends. Those are the `marks`. Things that happen seldom happen alone: a contact, the body that rings from it, the loose matter around it and the place each have their own beginning and their own end.
- What begins within 20 ms is heard as one attack, from about 30 ms on as two things. An attack of several parts a few milliseconds apart is richer than one, and the parts need not begin at 0.
- For each part ask what is excited (struck once, many times, rubbed, blown, driven steadily), what rings with it, what matter or air moves, and how it stops. The first gives the source, the second `modes` or `resonances`, the third noise, the last the fall.
- One layer for each thing that could be taken away by itself. A continuous process need not have distinct attacks. A layer at the same time and in the same frequencies as a louder one is not heard. Give it its own moment or its own range, or leave it out.

## Sources

- `hits`. `strike` is how long the contact lasts: above about 600 Hz divided by it in milliseconds the sound gets weaker by 12 dB per octave, so it decides how hard the blow is. `modes` are the struck thing: low for large or slack, high for small or stiff, a long `ring` for hard and free, a short one for soft, held or loaded. Whole multiples sound like a string or a pipe, anything else like a solid thing. Two modes a few hertz apart beat slowly. `noise` is what gives way in each strike.
- `rate` with `uneven` makes streams: single strikes below about 15 per second, a rattle up to 30, above that a tone when they are even and a rush when they are not. A moving `rate` is something that runs down or gathers speed.
- `scatter` keeps the strikes apart. Without it a stream sounds like one sample over and over. A wide `gain` lets a few stand out of many small ones; `pitch` spreads the sizes; `spot` changes the colour alone.
- `tone`. Real tones are never still: a random move of `pitch` by 0.1 to 0.5 semitones a few times per second and a slower one of `gain` make them alive. `harmonics` is how hard it is driven; `fm` with 0.5 makes it strained and rough, `fm` with a broken ratio makes it clang; `partials` with their own `fade` ring like one struck thing.
- `noise`. Noise through a filter that stands still is a radio between stations. Something has to move: `gain` and the filter together, by keys for one gesture, by random moves for what goes on. The same `together` in several layers lets one cause move them all.
- `clip` plays a recording. What it already does well stays in it; add layers only for what is missing, and leave room for them with filters.

## What it sounds through

- `resonances` are a body or a cavity: two to five of them, their frequencies apart from each other and not in whole steps. A cavity that opens moves all upwards. They hold back everything between them; a source with energy at their places is needed.
- `filters` shape the edges: what is far, covered or soft has no highs; low rumble under a small thing makes it large and muddy, a `high` takes it away.
- `drive` thickens and roughens. On a layer with low tones it adds the overtones that small speakers can play.

## The course

- Levels are in dB, so a straight line downward is an even fade. Real things seldom fall in one line: quickly at first, then slowly, or a second part takes over. Between two keys nothing happens; put a key wherever the course bends.
- `gain` compares layers at their loudest moment. Equal ones melt together, 6 dB below supports, 15 dB below is only noticed where it is alone.
- `attack` 0 to 2 ms is a blow, 10 to 50 something pushed or breathed, more is something that approaches.
- `loudness` places the sound among the others of the game: high for what must not be missed, 10 dB and more below that for what plays all the time.

## Place, takes, loops

- An engine puts its own room around what stands in the world. Write `space` where the place is part of the sound itself, and keep `width` 0 there. `width` is for surroundings and for what fills the screen. `send` below 1 brings a layer nearer than the rest.
- `vary` belongs to everything that is heard again and again; one to three semitones, a few dB and some milliseconds are enough. Leave it out where the player has to recognise the sound exactly.
- In a loop nothing may stand out that would be noticed coming back. Irregular things need 8 to 20 s; what repeats by itself needs a few whole turns. Rates, pitches and moves are pulled to whole turns, so the seam needs no care.

## Looking

- Top: the wave and its level in dB below the loudest moment; blue marks where something begins, yellow lines your `marks`. Middle: the spectrum, low to high in octaves, where noise of slope -3 is evenly bright. Bottom: when each layer sounds. Below 300 Hz the picture smears by some hundredths of a second, above 3000 Hz it is sharp.
- Upright lines are clicks, level lines are tones with their fall, slanted ones moving pitches, speckle is noise. Decide which of these features the intended sound needs and which would make it less recognizable.
- Ask of the picture: does something begin at every mark, does the level fall as the real thing does, do bright and dark change over time, does each part have its own range, is there silence where there should be. Then read the numbers: `octaves` are dB against the strongest, `falls` seconds after the loudest moment, `tones` the ones that stand out and how long they ring, `layers` how loud each comes out.
- A recording is measured in the same way. When it is the model for the design, bring onsets, octaves, falls and tones near to it before anything else.

## Changes

Review every take separately, including the ending. Compare intervals between onsets, decay and octave balance independently when checking repeated triggers. A louder, longer or more varied signal need not be a better one. Use human notes and blind observations to locate the first point of disagreement. Check the dry contribution before changing spatial processing.

When a current design is supplied, change what is asked for and what depends on it, and copy every other value exactly. When a moment moves, move the marks and all layers that belong to it. `measuredProblems` were measured on the current state: put every one right at the layer that causes it.
