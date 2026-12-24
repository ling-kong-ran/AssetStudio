# Notes the User Pinned to Frames (`frame-notes`)

Work an open note, then look at its frame again with `scene(action="capture_viewport", frame=<frame of the note>)`:
```json
frame_notes(action="list", status="open", scope="scene")
frame_notes(action="update_progress", note_id="<nid>", status="in_progress", scope="scene", step_message="Moving the camera lower")
frame_notes(action="update_progress", note_id="<nid>", status="resolved", scope="scene", reply="The shot looks up now; frame 12 captured again")
```
`frame_notes(action="wait_open", scope="scene", timeout_seconds=20)` waits for the user to pin a new one.
