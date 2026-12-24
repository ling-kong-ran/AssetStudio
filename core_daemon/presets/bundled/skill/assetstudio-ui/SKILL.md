---
name: assetstudio-ui
description: Use when creating, styling, batch-editing, capturing, or exporting game UI documents (HUDs, inventories, radial wheels, tech trees, crafting screens) in UI Vector Studio.
---

# Game UI Documents (UI Vector Studio)

## When to use
- You need declarative, auto-layout game UI screens (HUD, inventory/backpack, radial wheel, tech tree, crafting station) styled with design tokens and themes, exported to SVG, Unity UIElements, UE5 UMG Python, Godot `.tscn`, or JSON.
- Do **not** use to stage 3D actors/cameras (use `assetstudio-scene`) or switch AssetStudio's own desktop tabs (use `studio_info`).

## Steps
1. **Inspect existing UI documents & available kits**:
   - `ui(action="state")` (current active UI document summary + list of UI documents).
   - `ui(action="list_templates")` -> 6 kits: `apocalypse_suite`, `inventory_backpack`, `radial_wheel`, `tech_tree`, `combat_hud`, `crafting_station`.
   - `ui(action="list_themes")` -> 4 themes: `tactical_slate`, `cyber_neon`, `dark_fantasy`, `clean_scifi`.
   - `ui(action="list_icons")` -> available built-in vector icon names.
2. **Create or switch UI document**:
   ```json
   ui(action="create_project", project_name="StarForge_CombatUI", game_tag="StarForge", template_id="apocalypse_suite", theme_id="cyber_neon")
   ```
   Use `switch_project`, `duplicate_project`, `rename_project`, `delete_project`, `apply_template`, `append_template`, or `apply_theme` as needed.
3. **Inspect tree and apply atomic `batch_design` edits**:
   - Read exact node IDs first with `ui(action="get_tree", artboard_id="ab_inventory")`.
   - Update tokens and nodes in one atomic batch with `ui(action="batch_design", operations=[...])`.
   - Step history cleanly with `ui(action="undo")` and `ui(action="redo")`.
4. **Capture and export**:
   - Render a preview PNG: `ui(action="capture", artboard_id="ab_inventory")` and inspect it visually. The app takes it, so it has to be open; when it is not, the call is an error, and `ui(action="export", export_format="svg")` still writes the vector file.
   - Export to engine format: `ui(action="export", export_format="godot", artboard_id="ab_inventory")` (`svg`, `ue5`, `unity`, `godot`, `json`).

## Complete worked example
```json
// 1. Create a new UI document from a built-in kit + theme
ui(action="create_project", project_name="Dungeon_HUD", game_tag="Dungeon", template_id="inventory_backpack", theme_id="dark_fantasy")

// 2. Inspect node IDs in the inventory artboard
ui(action="get_tree", artboard_id="ab_inventory")

// 3. Batch-update accent token and add a status badge node
ui(action="batch_design", operations=[
  {"op": "set_tokens", "tokens": {"accent": "#d97706"}},
  {"op": "add_node", "parentId": "inv_root", "node": {"id": "gold_badge", "type": "text", "text": "GOLD: 420"}},
  {"op": "update_node", "nodeId": "gold_badge", "patch": {"text": "GOLD: 1,250"}}
])

// 4. Verify visually and export to Unity UIElements
ui(action="capture", artboard_id="ab_inventory")
ui(action="export", export_format="unity", artboard_id="ab_inventory")
```

## Decisions that go wrong most often
- **Guessing `parentId` or `nodeId` without calling `get_tree`**: always call `ui(action="get_tree")` first so node IDs match the active artboard.
- **Confusing UI documents with AssetStudio workspace projects**: in `ui`, `project_id` refers to a UI Vector Studio document (each UI document also belongs to a Studio project via `studioProjectId`).
- **Forgetting `artboard_id` when exporting multi-artboard suites**: `apocalypse_suite` has 4 artboards — specify `artboard_id` explicitly so you export the intended screen.
- **Not visually checking `capture` after layout edits**: always inspect the captured PNG for text clipping, contrast, or overflow before exporting.

## Stop conditions
- **Done**: `ui(action="capture")` looks clean with no text overflow or broken layout, and `ui(action="export")` writes the target engine file(s) successfully.
- **Hand back to user**: subjective visual polish/copy approval or integrating the exported UIElements/UMG/Godot scene into game logic.
