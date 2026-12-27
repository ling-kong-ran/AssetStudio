# Concept Rules & Clean Redraw (`rules-and-redraw`)

## How a concept picture is read (`core_daemon/concept_guide.py`)
1. **`single_object`**: everything that is not background is read as one object.
2. **`whole_in_frame`**: what the edge of the picture cuts off is missing from the model.
3. **`depth_shown`**: width, height and depth are read from the sides the picture shows. Sides it does not show are guessed.
4. **`even_lighting`**: colours are measured in the picture, so light and shadow painted on a surface count as its colour. Parts of the object may glow.
5. **`no_ground_shadow`**: a ground or a cast shadow is read as part of the outline.
6. **`plain_background`**: the outline is found by the background colour: one even colour that appears nowhere on the object.
7. **`no_overlay`**: captions, watermarks, frames and UI elements over the picture are read as part of the object. Lettering on the object belongs to it.
8. **`min_resolution`**: short edge at least `1024 px` (`< 512 px` is a warning, `512–1023 px` is a note).

## Acting on `concept_check` findings
- Findings are **advisory, never blocking**.
- Summarize the specific `ruleId` issues for the user in plain words.
- If `fixableByRedraw` is true, offer to generate a clean redraw via:
  ```json
  model_3d(action="concept_draft", params={"redraw_from": "/abs/path/user_concept.png", "notes": "keep original design, fix background and framing"})
  ```
- If the user declines the redraw and wants to model directly from their image, immediately call `model_3d(action="create_asset", params={"reference": "/abs/path/user_concept.png", "quality": "balanced"})`.

## When no server image channel is configured
If `concept_draft` returns `channelAvailable: false` and empty `candidates`:
- Use `data.prompt` (which already embeds the active project brief and all these rules) with the pictures in `data.references` and your own image generation tool, save the PNG locally, and attach it via `model_3d(action="concept_draft", job_id="<cd_id>", params={"images": ["/abs/path/img.png"]})`.
- If you also lack an image tool, ask the user to configure an image channel in Settings -> AI Channels or upload a concept image directly.
