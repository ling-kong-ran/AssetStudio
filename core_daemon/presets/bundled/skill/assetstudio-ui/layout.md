# Laying out interface screens

A layout says what a person finds on each screen, in which order, and what all screens are made of. It is written before anything is drawn. Whoever draws a screen sees only its layout and the look, so what is not written here will be missing or invented. Read the whole request first: separate what is asked for from what is excluded, and keep given words, numbers, sizes, sides and orders.

## What belongs on a screen

- Begin with the person: what do they want to know or do here, how much time do they have, how far are they from the screen, what do they hold in their hand? `purpose` answers this and says what is seen first, second and last. Everything else follows from it.
- One thing is the most important on every screen. Name it in `purpose` and give it a region of its own with room around it. Two things of the same weight are none.
- A screen over a running game is read from the corner of the eye: few things, at the edges, the middle free, each with a place it never leaves. A screen that stops the game may hold more, but still has one place to begin.
- Leave out what the request does not need. A back button is needed only where a person would otherwise be stuck. A row of numbers nobody asked about makes the ones that count harder to find.
- Make no more screens than are asked for. What opens over a screen, such as a question before something is deleted, is a screen of its own only when the request wants it drawn.

## Regions

- A region is what the eye takes as one: things that change together, or answer the same question. Three to five on a screen are easy to hold; many small ones look like a form.
- `place` has to hold at every size in `also`: say which edges the region keeps to, whether it takes a share of the width or a size in px, what gives way when there is less room, and who gets it when there is more. "The left third, over the full height, at least 420 px" can be drawn at any size, "at 640, 300" at one.
- Regions of different sizes make an order visible. Halves and equal columns say that both sides matter the same.
- Free space is a decision too: say in `place` where it lies and what it is for, or make it a region without elements. In the middle of a screen over a running game it needs no reason. Between a short list and a bar at the lower edge it looks as if something was missing: give the entries more height, let what the player looks at most have the room, or bring in something of the world.

## Elements

- One element is one thing a person reads, sees or uses. `says` has its words exactly as they are to be read, in the language of the request unless it asks for another. Write what would really stand there in this game: names, amounts, sentences of real length, the longest ones too. Filler words lead to a screen that breaks with the first real text.
- `shows` says what words do not: what a picture or figure shows, the range and the value of a bar, what is chosen or cannot be used now, and why. A picture is something somebody paints or photographs; what can be drawn from simple shapes is a `figure`.
- A label belongs to the thing it names. When words stand only on a button, they are its `says`; a heading or a value that stands beside something is a `text` of its own.
- `list` is for things of one kind: what one entry is stands in `each`, one text for each in `entries`. Give as many entries as the screen will really show, with different lengths, and in the order in which they matter: the one to act on first stands first. Buttons that lead to different places are no list, each is an element that says where it leads.
- A slider, toggle or progress has nothing but itself: its name and its value are texts beside it, so give them as elements.
- `focus` is what most people will want to use first. With a keyboard or a pad everything on the screen is reached from there, in the direction in which it lies, so controls that are used one after the other should lie in a row or a column.

## Sizes

- `width` and `height` are those of the request. Without one, take 1920x1080 for a computer or a television and 390x844 for a telephone held upright. `also` has the other shapes the screen may have, in the same px. The game scales the whole, so the same picture on a smaller screen of the same proportions needs no entry; one with less width beside the same height does, and one with more: 1440x1080 and 2560x1080 beside 1920x1080, 390x693 and 390x867 beside 390x844. Give a narrower and a wider one unless the device is known.
- `target` and the text sizes follow from the distance. At a desk, 1920 wide, 18 px is a comfortable text and 24 px the least a mouse hits well. From a sofa the same picture looks about half as large: 28 px for text and 48 px for controls. On a telephone 1 px of a 390 wide screen is about 0.18 mm: 16 px for text, 48 px for a finger.
- `safe` are the edges a television may cut off (about 5 % at each side) or a telephone covers with its corners and bars.

## The look

- `idea` is what makes the screens belong to this game and to each other. Start from what the game is about: what would an object in this world look like that shows these things? Say what surfaces are made of and what separates them (a line, a shadow, a change of tone, only space), what shape edges and corners have, which one shape returns in frames, markers and separators, how light falls, and where all of it is quiet. "Dark and modern" fits everything and helps nobody.
- Say as well what is not done: an interface becomes one by what it leaves out. Glowing edges, a frame around everything and the same rounded card everywhere are what comes when nothing was decided.
- `colors` get names for their work, not for their hue, so that one can be changed later: a ground, one or two surfaces that differ from it and from each other clearly enough to be seen, a line, text, quiet text, one accent and what is written on it, and the colours that mean something in this game. Most of a screen is ground and surface; the accent shows what can be done now and is therefore rare. A meaning, such as danger, has its own colour and is never the only sign of it.
- Text needs a contrast of 4.5 to what lies behind it, large text 3. Over a running game something has to lie behind the text for that.
- `font` is one of the `fonts` of the project. Without any there is one plain sans serif, and the character comes from size, weight, spacing, shapes and colours.
- `textStyles`: five to seven are enough. Each step is clearly different from the next, by size (1.25 to 1.6 times), by weight or by capitals, and never by all at once a little. Numbers that count are among the largest things on the screen.
- `numbers`: four to six distances that grow in steps, such as 4, 8, 16, 24, 40, 64, and the radii. What belongs together stands closer than what does not.

## Parts

`parts` is what has to be the same everywhere: the button, the row of a list, the frame of a panel, the bar at the bottom. Say what is in it and what differs from use to use. A thing that stands only once is no part. What the project has already comes first: a part with the id of a component of the project is that component.

## Changes

When there is a `currentLayout`, a person has seen its screens and says in `change` what is wrong. Change what is asked for and what follows from it, keep ids, and copy everything else exactly.
