# Laying out interface screens

What stands on a screen, how much of it, where, how large and in which look is yours to decide. This page only says what the parts of a layout do where their names do not tell it, and how they are read later. Nothing here is a wish about the design.

## The request and its pictures

- What the request fixes stays as it is given: words, numbers, sizes, sides, orders, how many screens there are, and what it excludes.
- A picture marked REFERENCE shows what is wanted. One marked PROJECT is a screen the project has already.

## How a layout is read

- A person reads it and confirms it. Then each screen is drawn by itself, several at the same time. Whoever draws one gets the request with its pictures, `look`, this one screen, its `parts`, the id, name and purpose of the other screens, and pictures of screens that are finished. Everything else is decided anew for every screen.
- The drawn screen is held against the layout. Each element is one node with its id, with the words of `says` and `entries` letter by letter and with a control of its role. A control that no element stands for is refused, because nobody has said what it does.
- What opens over another screen is a screen of its own when it is to be drawn.

## Elements

- `says` are the words on the element itself. A heading, a name or a value that stands beside it is a `text` of its own. A slider, a toggle and a progress bar show no words: their name and their value are texts.
- A `picture` is a file somebody makes or has. A `figure` is drawn from paths and shapes together with the screen.
- A `list` repeats one kind of element: `each` says which, `entries` has one text for each. All entries of buttons share one `opens` or `does`; buttons that lead to different places are elements of their own.
- `focus` is where a keyboard or a pad starts. From there the focus goes to the nearest control in the direction that is pressed, unless the drawing says otherwise.

## Sizes

- `width` and `height` are the px the layout counts in. The game scales the whole to the real screen, so 1920x1080 and 3840x2160 show the same picture.
- `also` has other proportions of the screen, in the same px: 2560x1080 beside 1920x1080 is a wider one, 1440x1080 a narrower one. There the picture is laid out again: what has a number in px keeps it, what takes a share gets more or less. `place` says what happens to a region then. Each of these sizes is drawn and measured.
- How large a px is seen depends on the device. A telephone held upright is about 70 mm wide, so on a screen 390 wide 1 px is about 0.18 mm.
- `target` is only measured, nothing is made larger by it.
- `safe` moves nothing either. It holds what the device covers or cuts off at each edge; controls and texts that reach into it are reported.

## The look

- `colors`, `numbers` and `textStyles` are tables whose entries the screens use by name, so that changing an entry later changes every place that uses it.
- Contrast is measured between a text and what lies behind it. WCAG 2.2 AA asks for 4.5, and for 3 from 24 px on or from 18.66 px on in a weight of 600 or more. Less is reported, not refused.
- `font` names one of the `fonts` of the project. The font that is there without any is one sans serif with Latin letters.

## Parts

- A part is one component: every place that uses it changes along with it. What may differ from use to use is its texts, colours, sizes, and whether something in it is shown; `shows` says which of these do.
- A part with the id of a component of the project is that component as it is.

## Changes

With a `currentLayout`, a person has seen its screens and says in `change` what is to be different. An id names the same screen or element as before. A screen that comes back word for word is not drawn again, every other one is.
