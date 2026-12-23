# Batch Design Operations & Engine Export (`batch-and-export`)

## Supported `ui(action="batch_design")` operations
Every call executes atomically under a document lock and pushes one undo step:
- `{"op": "apply_theme", "themeId": "tactical_slate|cyber_neon|dark_fantasy|clean_scifi"}`
- `{"op": "set_tokens", "tokens": {"accent": "#38BDF8", "bg": "#0b1120"}}`
- `{"op": "create_artboard", "id": "ab_shop", "name": "Shop", "width": 960, "height": 540, "backdrop": "dark_scene"}`
- `{"op": "update_artboard", "artboardId": "ab_shop", "name": "...", "width": 1280, "height": 720}`
- `{"op": "delete_artboard", "artboardId": "ab_shop"}`
- `{"op": "duplicate_artboard", "artboardId": "ab_combat_hud"}`
- `{"op": "add_node", "parentId": "<node_id>", "node": {"id": "badge_1", "type": "text", "text": "READY"}}`
- `{"op": "update_node", "nodeId": "badge_1", "patch": {"text": "LOCKED"}}`
- `{"op": "delete_node", "nodeId": "badge_1"}`
- `{"op": "duplicate_node", "nodeId": "badge_1"}`
- `{"op": "rename_project", "name": "New_Doc_Name", "gameTag": "MyGame"}`

Use `ui(action="undo")` / `ui(action="redo")` to step back or reapply any batch cleanly.

## Visual verification & export targets
1. Capture the target artboard:
   ```json
   ui(action="capture", artboard_id="<ab_id>")
   ```
   Open the saved image path and verify alignment, contrast, icon sizing, and readable copy.
2. Export via `ui(action="export", export_format="<fmt>", artboard_id="<ab_id>")`:
   - `svg`: standalone scalable vector SVG.
   - `unity`: `UnityEngine.UIElements` UXML/USS + rasterized PNG assets.
   - `ue5`: Unreal Editor Python script using `unreal.WidgetBlueprintFactory`.
   - `godot`: Godot 4 `[gd_scene format=3]` `.tscn` + PNG assets.
   - `json`: portable raw document JSON.
   Use `detail="summary"` (default) to receive the saved file `path` and a compact preview without flooding context; pass `detail="full"` only when you need the full generated source inline.
