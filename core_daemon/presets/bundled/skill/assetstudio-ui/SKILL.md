---
name: assetstudio-ui
description: Use when making, changing, checking or exporting the interface screens of a game.
---

# Interface workshop

An interface document holds artboards, one for each screen, and what they share: colors, numbers, text styles, fonts, translations and components. One renderer draws it for the canvas, the checks and the exports, so what you see in `draw` is what the person has.

Chapters: `layout` on what the parts of a layout do and how they are read, for new screens; `design` on what the parts of the format do that their names do not tell: containers, states, components, text, pictures. How a screen looks is yours to decide.

## Before the first edit

1. `ui(action="format")` returns every field of a document and every operation. It is the only description of the format; an unknown field or name is refused.
2. `ui(action="projects")` lists the documents and the finished examples. `ui(action="get")` gives an overview of the open one, with `artboard_id` that artboard and the tables it uses.
3. `create_project` needs a name and `size` of its first empty artboard. `open_example` makes a project of an example, `add_example` puts its artboards beside the ones that are there.

`project_id` is an interface document, not the project of the whole game. Without it the open one is meant.

## Editing

`ui(action="edit", operations=[...])` carries out all operations or none and is one step of undo.

```json
[{"on": "node", "op": "set", "artboardId": "<artboard>", "id": "<node>", "fields": {"text": "Continue", "opacity": null}},
 {"on": "colors", "op": "set", "name": "accent", "value": "#38BDF8"},
 {"on": "node", "op": "move", "artboardId": "<artboard>", "id": "<node>", "parent": "<box>", "index": 0}]
```

- Take ids from `get`. A field given is replaced as a whole, null takes it away, everything else stays as it is.
- What a change took along, such as a link to a node that is gone, is in `notes`. Read it.
- A refusal names every wrong place. Correct all of them and send the operations again.
- A component is changed in one place for all its uses, and so is a color, a number or a text style that is used by name.
- `add_file` keeps a picture or font and returns the id for `asset` or `fonts`. Never write an id you did not get. Without a picture leave `asset` out and say in `shows` what is to be seen: it stays an open item for the person.

## Checking

1. `ui(action="draw", artboard_id="<artboard>")` writes a PNG. Open it. Draw it again at the other sizes of the artboard, in its languages and with controls in their states.
2. `ui(action="measure", artboard_id="<artboard>")` tells what a player cannot read, reach or see, at every size and in every language. Correct everything that is `failed`. `said` is for the person to decide: tell them, or correct it when it was not meant.
3. Findings say nothing about whether the screen is what was asked for. Only the picture shows that: hold it against the request.

## Export

`svg` and `png` take an artboard, `json` the whole document. `unity`, `godot` and `unreal` make a package with the controls and layout containers of the engine, of `artboard_id` or of all artboards; its README says how to use it. `notes` of the result says what is missing in the file and what looks or works differently in the engine: tell the person.
