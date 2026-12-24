# Drawing an interface screen

`screen` says what is there and why, `look` what it is made of. You decide where everything stands, how large it is, and what holds it together. The format only says how that is written. A screen is finished when it could stand in a game people pay for: nothing looks put down by chance, and there is one thing the eye goes to.

## From the whole to the parts

1. Decide the arrangement before any node: which region is largest, along which lines things begin, where it stays empty. Add up the heights and widths: what is left over is given to somebody, it does not just remain. Long lines that run through several regions make a screen calm, so let texts, controls and edges begin at the same few places.
2. Build it from containers. The root is a row or column when regions share the screen, and a stack when things keep to different edges and there is room between them at every size. In a stack nothing gives way: what fits beside each other on a wide screen lies over each other on a narrow one, also a figure under a text, which no measurement reports. Inside, `row` and `column` with `gap` and `padding` hold nearly everything; a child with `fill` takes what is left, `share` divides it. Place by `dx` and `dy` only what truly lies freely: marks on a map, a wheel.
3. Think of the other shapes in `also` at once: what is `fill` grows, what has a number stays, `min` and `max` stop it. Take the narrowest shape and add up each row: fixed widths, `min`, gaps and padding. What does not fit has to give way there: a smaller `min`, `wrap`, or another place for one of the things. A line of text wider than about 700 px is hard to read, and a panel that grows with a wide screen tears its content apart: give it a `max`. Then take the widest: what is left over goes into the region that gains by it, or the content is held together in the middle (a row with `justify` center, and in it a child with `fill` and a `max`); a block that sticks to the left beside an empty half looks forgotten. A figure with a fixed width in a box that shrinks reaches over its neighbour: give it `fill` and a `max`, it is fitted as a whole. The `padding` of the outermost boxes is at least `safe`, on the side of every edge they touch, unless there is only ground or a picture. A large picture or figure that may be cut goes into a box of its own with `fill` and `clip`, and keeps to one side of it.
4. Then make it something: surfaces, lines, marks, pictures. Then the states.

## Distances and sizes

- Inside a group less space than between groups, and between groups less than to the edge of the screen. About 1 to 2 to 4 is seen at once; 16 beside 20 looks like a mistake.
- The same distance for the same relation, everywhere. Use the names in `numbers`.
- Size says what is important, and so does the space around a thing. Between the largest and the smallest text lies at least a factor of 2.5, on a screen with a title or a number that counts 4 or more.
- Texts in a row share a line: align boxes by `center` only when their texts have the same size. A number and its unit are two texts, the unit small, at the end of the row.
- Columns of numbers end at the same right edge, texts begin at the same left edge. In a table of rows, give a column the same number for its width in every row.
- Icons beside text are as high as its capitals up to 1.4 times that, and all icons of one kind have the same size and thickness of line.

## Surfaces and lines

- Not everything needs a box. Space separates first, then a line, then a change of tone, and a frame only where a thing can be taken as an object. A frame inside a frame inside a frame is what an unfinished screen looks like.
- A surface gets depth by small means: a gradient between two neighbouring tones, a light line along its upper edge, a shadow that is wide, soft and at most 40 % dark. Large plain rectangles look empty, and patterns everywhere look cheap: put the detail where the eye should stay. A line or pattern of the ground that runs into a word or ends under a button looks like an accident, and a mark too small to be recognised looks like dirt: keep the first clear of what is read, and make the second larger or leave it out.
- Take the shape that `look` names and use it in few places: in the mark of what is chosen, at the head of a panel, as the end of a line. `vector` draws it. What has to stretch is a box.
- Something behind the text: over a running game a gradient that fades out towards the middle does more than a panel. `backdrop` is only the stand-in for the game: draw it about as light and as busy as `behind` says, so that the pictures and the contrast are honest.
- Colours with a meaning stay rare. When the accent is on more than about a tenth of a screen, it stands for nothing.

## Vectors

A path is written like in SVG, y grows downwards. The `view` is fitted into the node as a whole, so give both the same proportions, and let the view end where the drawing ends: empty room in it looks like a wrong distance. Draw a figure from a few large shapes that can be told apart at its real size, and leave gaps of at least 1.5 px of the screen. Take one thickness of line for all figures of a kind, `round` caps for soft things, `butt` or `square` for hard ones. Coordinates come from the thing itself: a circle is two arcs `A r r 0 1 1 ...`, a part of a ring two arcs of different radius joined by lines, with points at `centre + radius * cos, sin` of the angle. A pattern or stitching along an edge is one vector as long as the widest screen, in a box with `clip`. An icon of the set is better than a poor drawing, an own drawing better than an icon that means something else.

## Components

What stands more than once is a component, and what differs is written at the use: `set` of a `use`, an item of a `repeat`. Text, colour, an icon, whether a thing is `hidden` can all differ; the kind of a node and what lies in it cannot, so put every variant in and hide what is not used. Its root has a width that suits its places, or `fill`. A mark that shows only when chosen lies in the component with `opacity` 0 and gets 1 in `parts` of the state.

## Controls

- A `stroke` lies under the children of its box, and a mark at an edge covers it. Where something lies on the edge, show the state by the ground or by a mark of its own.
- A control looks as if it can be used, and differs from what only shows something. What cannot be used now is quieter, but can still be read.
- A state is drawn over whatever the use has set. When a state gives another ground, it gives the `ink` that is read on it too, and texts with a colour of their own get theirs in `parts`. Go through each use that has a ground of its own, and through the figures inside: a pale one is gone on a pale ground.
- A `shadow` with `blur` 0 and a `spread` is a line around the outside, which nothing inside covers.
- `focused` is for people with a keyboard or a pad: it has to be found at a glance from across the room, so it changes more than the tone of a line by a little. Take a line of 2 to 4 px in a colour nothing beside it has, a filled ground or a mark at the side. `hover` is smaller than `focused`, `pressed` answers at once (a scale of 0.97, a darker ground), `selected` stays visible while another control has the focus.
- One button of a screen is the main one and filled; the others are quieter.
- Controls that lie over each other on purpose are children of one stack. Each keeps a part free that is at least as large as `target` and shows what tells it from the others.
- The control may be larger than what is seen of it, so that `target` holds: give a thin slider a height of 44 and a track `size` of 6.
- Give every control, and every text, bar and picture the game will change, a `code` that says what it is.

## Text

- Words are as `says` has them. Every text gets a style; colour and place carry the rest.
- Texts get longer in other languages, short ones by up to a half, and names and numbers grow in play. A button is `hug` with `padding` and a `min` width. A text in a column is `fill` with `wrap`. Where one line is all there is, give `overflow`: `ellipsis` for names, `shrink` for a word that must be seen whole. Do this for every text whose room is limited.
- Capitals need `spacing` of about 5 % of their size and are for few words. Large titles stand better with a little less space between the letters, small texts need a `lineHeight` of 1.4 or more when they have several lines.
- An `ink` on the root and on every surface with another tone keeps texts readable there.

## Pictures

A picture that does not exist yet is an `image` with `shows`: say what is on it, from where it is seen, in what light, and what stays free for text. Never invent an `asset`; in your pictures the place then stays empty. Give it the place and size it will have, so that the screen is right once it is there, and do not hide its absence behind an icon.

## Looking and changing

Look first at the whole, small, as from across the room. Where does the eye go, and is that what `purpose` names first? Do the regions stand apart? Is one corner heavy and another empty without a reason? Then look closely: do edges line up, are distances the same where the relation is the same, does any text touch an edge or another, is something so faint that it is not seen, does the focus stand out? Then look at the other sizes: what has been torn apart, what has been squeezed?

`measuredProblems` were measured: everything `failed` keeps a player from reading, reaching or seeing something, so put every one right at its cause, a wrong container or a missing `min`, `wrap` or `overflow`, and not by moving the one node. `said` is for you to judge. A default font without the letters of a language is no fault of yours.

When a person asks for a change, do that and what follows from it, and nothing else. Prefer changing fields of nodes that are there over drawing them again. In `fields` a value is replaced as a whole, so give all of a `padding` or `stroke`, not only the side that changes.
