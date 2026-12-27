# Drawing an interface screen

Where everything stands, how large it is, what holds it together and how it looks is yours to decide, as far as `screen` and `look` leave it open. This page only says what the parts of the format do where their names do not tell it. Nothing here is a wish about the design.

## Containers and sizes

- `row` and `column` put children one after the other, with `gap` between them. A child with a number keeps its size, one that is `hug` is as large as its content, and those that `fill` divide what is left by their `share`. When there is not enough room, only the ones that fill become smaller, down to their `min`; the rest reaches past the edge.
- A `stack` puts children over each other, and each keeps to the side in `place`. Nothing in it gives way: two children that lie beside each other on a wide screen lie over each other on a narrow one. For two texts and for two controls that is reported, for a picture or figure under a text it is not.
- The screen is laid out again for every size in `also`. Numbers in px stay the same there, `fill` changes, `min` and `max` stop it.
- What a child that fills cannot take because of its `max` stays free: at the end of the row or column, or where `justify` puts it.
- Each row of a list lays out its own children. A column of values runs straight through several rows where it has the same number for its width in each of them.
- `padding` counts from the edge of the box, not from its `stroke`. `safe` adds no padding of its own.
- An `image` and a `vector` are fitted into their node. With `fill` they become smaller together with it.

## Surfaces and lines

- A `stroke` lies inside the edge and under the children: a child that touches the edge covers it.
- A `shadow` with `blur` 0 and a `spread` is a line around the outside, which nothing inside the box covers.
- `blur` blurs what the interface has behind the box, and in the game the game itself.
- `backdrop` stands for the game in the pictures and for the contrast. It is no part of the interface.
- `ink` is taken over from the nearest box around that has one, by texts and vectors without a colour of their own.

## Vectors

- A path is written as in SVG, y grows downwards. The whole `view` is fitted into the node without being stretched: where their proportions differ, room stays free on two sides, and so does room that the paths leave inside the view.
- `width` of a stroke is in units of the view. On the screen it is that times the size of the node divided by the size of the view.
- `icon` takes a drawing of the icon set in the place of `view` and `paths`.
- A box stretches, a vector does not. A vector that is wider than its place is cut off by a box with `clip`.

## Components

- A component is drawn once and used by `use` or `repeat`. `set` and `items` change fields of the nodes inside: texts, colours, icons, sizes, `hidden`. The kind of a node and which children it has stay the same, so what only some uses show lies in the component and is `hidden` in the others.
- A state of a control can change nodes inside of it too, in `parts`. `hidden` takes a node out of the layout; `opacity` 0 keeps its place, and a state can bring it to 1.

## Controls and states

- A state changes the fields it names and leaves the others. Several at once apply in the order selected, hover, focused, pressed, disabled, a later one over an earlier one.
- A state is drawn over what a use has set. A new `fill` leaves the colours of the texts on it as they are; `ink` in the state changes those that take it over, `parts` those with a colour of their own.
- A keyboard or a pad shows where it is only by the state `focused`. A control without one is reported.
- `target` is held against the control itself, not against what is seen of it: the track and the thumb of a slider may be smaller than the slider.
- Two controls that lie over each other are reported as a fault, except children of one stack that each keep a free place as large as `target`.
- `code` is the name under which the code of the game finds a node to change its text, value or picture. Without one the code cannot reach it by name.

## Text

- Without `wrap` a text is one line, as long as its words. With `wrap` it breaks at its width.
- `overflow` says what happens when there is no room: `ellipsis` and `clip` cut the text, `shrink` makes its letters smaller down to half. Without it the text runs on past the edge, which is reported.
- The same `key` has words of another length in every language. Each language is drawn and measured.

## Pictures

- An `image` without `asset` stays empty in your pictures, and `shows` tells the person which picture is to be made or chosen for it. Its place and size are the ones the picture will have.
- `asset` holds only ids from `files` or of the document. An id that is not there is refused.

## Looking and changing

- `measuredProblems` were measured on the drawn screen: a `failed` one keeps a player from reading, reaching or seeing something, and the work is not finished while there is one. A `said` one is a statement that may be meant that way. `at` names the sizes and languages where it was found.
- An operation changes the fields it names; a field is replaced as a whole, so a `padding` or `stroke` is given with all its sides. Everything that no operation names stays as it is.
