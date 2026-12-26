# Concept Rules & Clean Redraw (`rules-and-redraw`)

## The 9 concept rules (`core_daemon/concept_guide.py`)
1. **`single_object`**: one complete object only (no variants, callouts, or multi-prop lineups).
2. **`whole_in_frame`**: entire subject inside the frame with clean margin (no clipped edges, not tiny).
3. **`three_quarter_above`**: 3/4 view from slightly above showing front, one side, and top.
4. **`even_lighting`**: soft, even lighting without harsh directional cast shadows or pitch-black crevices (real emissive lamps/screens are fine).
5. **`no_ground_shadow`**: no cast shadow on the floor (ground shadows corrupt the bottom silhouette).
6. **`plain_background`**: clean solid background that contrasts with the subject's edge colors.
7. **`no_overlay`**: no text, watermarks, borders, labels, or UI chrome.
8. **`low_perspective`**: mild telephoto-like perspective (no wide-angle foreshortening distortion).
9. **`min_resolution`**: short edge at least `1024 px` (`< 512 px` is a warning, `512–1023 px` is a note).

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
- Use `data.prompt` (which already embeds the active project brief and all 9 rules) with the pictures in `data.references` and your own image generation tool, save the PNG locally, and attach it via `model_3d(action="concept_draft", job_id="<cd_id>", params={"images": ["/abs/path/img.png"]})`.
- If you also lack an image tool, ask the user to configure an image channel in Settings -> AI Channels or upload a concept image directly.
