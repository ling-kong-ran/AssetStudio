import asyncio
import base64
import time
import uuid
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from PIL import Image
from pydantic import Field

from . import frame_notes, scenes, sfx_engine, vfx_textures
from .mcp_compact import McpActivityLog, create_compact_mcp
from .store import Store


TimelineFrame = Annotated[int, Field(strict=True, ge=0, le=179)]


def create_mcp(
    store: Store,
    *,
    surface: Literal["legacy", "compact"] = "legacy",
    activity_log: McpActivityLog | None = None,
    streamable_http_path: str = "/mcp",
):
    if surface == "compact":
        return create_compact_mcp(
            store,
            activity_log=activity_log,
            streamable_http_path=streamable_http_path,
        )
    server = FastMCP("AssetStudio")

    @server.tool()
    def list_assets() -> dict:
        """List archived GLB models, immutable IDs, sources and content hashes."""
        return {"assets": store.list_assets()}

    @server.tool()
    def import_glb(path: str, source: Literal["local", "tripo", "meshy", "mcp"] = "mcp") -> dict:
        """Archive a self-contained local GLB. Re-importing identical bytes reuses its ID."""
        return store.import_path(Path(path), source)

    @server.tool()
    def publish_model(asset_id: str, target: Literal["blender", "godot", "unity", "unreal"],
                      project_path: str | None = None) -> dict:
        """Publish an archived model and return its editor receipt or UE5 exchange bundle."""
        from . import engine_projects
        from .publish import publish

        engine_projects.require_approved(store, project_path)
        return publish(store, asset_id, target, project_path)

    async def run_command(command, ident, wait_seconds):
        result = store.submit(ident, command)
        end = time.monotonic() + max(0, min(wait_seconds, 30))
        while result["status"] in ("queued", "dispatched") and time.monotonic() < end:
            await asyncio.sleep(0.08)
            result = store.job(ident)
        return result

    @server.tool()
    async def workspace_command(command_id: str, command: dict, wait_seconds: float = 8) -> dict:
        """Submit typed workspace command to the connected UI. Reuse command_id on retry.
        Examples: {"type":"workspace.read"}, {"type":"item.add","assetId":"my_effect","vfx":{...design...},"preset":{...fields...}},
        {"type":"item.update","id":"...","patch":{"y":2}}, {"type":"history.list"}.
        Returns queued when the UI is offline. Poll command_status for its eventual result."""
        return await run_command(command, command_id, wait_seconds)

    @server.tool()
    async def get_workspace_state(wait_seconds: float = 8) -> dict:
        """Read the live application workspace; returns a pollable job when no UI is connected."""
        return await run_command({"type": "workspace.read"}, uuid.uuid4().hex, wait_seconds)

    @server.tool()
    def list_frame_notes(status: frame_notes.NoteStatus | None = None) -> dict:
        """List frame notes, optionally filtering by their review status."""
        return {"notes": frame_notes.list_notes(store, status=status)}

    @server.tool()
    async def wait_for_frame_notes(timeout_seconds: float = 25.0) -> dict:
        """Wait for open frame notes, returning immediately when any are already open."""
        deadline = time.monotonic() + max(0.5, min(timeout_seconds, 60))
        while True:
            notes = await asyncio.to_thread(frame_notes.list_notes, store, status="open")
            if notes:
                return {"notes": notes, "timedOut": False}
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return {"notes": [], "timedOut": True}
            await asyncio.sleep(min(0.25, remaining))

    @server.tool()
    async def seek_timeline(frame: TimelineFrame, item_id: str | None = None,
                            layer_id: vfx_textures.LayerId | None = None, wait_seconds: float = 4.0) -> dict:
        """Seek to a timeline frame, optionally focusing an item and layer. Returns a pollable job."""
        command = {"type": "timeline.seek", "frame": frame, "itemId": item_id, "layerId": layer_id}
        return await run_command(command, uuid.uuid4().hex, wait_seconds)

    @server.tool()
    async def capture_viewport_frame(frame: TimelineFrame | None = None, item_id: str | None = None,
                                     layer_id: vfx_textures.LayerId | None = None, max_width: int = 960,
                                     wait_seconds: float = 10.0) -> dict:
        """Capture the requested or current frame as a local PNG and data URL. Poll pending jobs by id."""
        command = {"type": "viewport.capture", "frame": frame, "itemId": item_id, "layerId": layer_id,
                   "maxWidth": max(256, min(max_width, 1920))}
        job = await run_command(command, uuid.uuid4().hex, wait_seconds)
        if job["status"] != "succeeded":
            return job
        data = job["result"].get("data")
        if not isinstance(data, dict) or not isinstance(data.get("imageDataUrl"), str):
            raise ValueError("Viewport capture acknowledgement is missing its image data URL")
        actual_frame = data.get("frame", frame)
        if type(actual_frame) is not int or not 0 <= actual_frame <= 179:
            raise ValueError("Viewport capture acknowledgement is missing a valid frame")
        image_url = data["imageDataUrl"]

        def archive_capture():
            path = frame_notes.save_viewport_capture(store, image_url, frame=actual_frame)
            with Image.open(path) as png:
                return {"ok": True, "frame": actual_frame, "width": png.width, "height": png.height,
                        "path": str(path), "imageDataUrl": image_url}

        return await asyncio.to_thread(archive_capture)

    @server.tool()
    async def report_note_progress(note_id: str, status: frame_notes.NoteStatus, step_message: str = "",
                                   reply: str | None = None, before_revision: str | None = None,
                                   after_revision: str | None = None, current_step: int | None = None,
                                   total_steps: int | None = None, wait_seconds: float = 4.0) -> dict:
        """Update a frame note and show the current step in the connected editor."""
        note = await asyncio.to_thread(
            frame_notes.update_note, store, note_id, status=status, progress=step_message or None,
            step_message=step_message or None, reply=reply, before_revision=before_revision,
            after_revision=after_revision,
        )
        command = {"type": "ai.live.status", "active": status == "in_progress", "noteId": note["id"],
                   "frame": note["frame"], "itemId": note["itemId"], "layerId": note["layerId"],
                   "step": step_message or note.get("progress") or "", "currentStep": current_step,
                   "totalSteps": total_steps}
        job = await run_command(command, uuid.uuid4().hex, wait_seconds)
        return {"ok": True, "note": note, "liveJob": job}

    async def apply_layer_texture(item_id, layer_id, texture, wait_seconds):
        layer_texture = None if texture is None else {
            field: texture[field] for field in vfx_textures.LAYER_TEXTURE_FIELDS
        }
        job = await run_command({"type": "vfx.layer.texture", "id": item_id, "layerId": layer_id,
                                 "texture": layer_texture}, uuid.uuid4().hex, wait_seconds)
        return {"texture": texture, "job": job}

    @server.tool()
    async def set_vfx_layer_texture(item_id: str, layer_id: vfx_textures.LayerId,
                                    image_path: str | None = None, image_base64: str | None = None,
                                    label: str = "AI 替换贴图", strength: float = 1.0, tile: float = 1.0,
                                    alpha_from_luma: bool = True, clear: bool = False,
                                    wait_seconds: float = 8.0) -> dict:
        """Replace a live item's VFX layer image using a local PNG/JPEG/WebP path or base64.
        Use clear=true to remove its texture. Poll command_status with job.id for UI acknowledgement."""
        texture = None
        if not clear:
            texture = await asyncio.to_thread(
                vfx_textures.import_vfx_texture, store, image_path=image_path, image_base64=image_base64,
                label=label, layer_id=layer_id, strength=strength, tile=tile, alpha_from_luma=alpha_from_luma,
            )
        return await apply_layer_texture(item_id, layer_id, texture, wait_seconds)

    @server.tool()
    async def generate_vfx_layer_texture(item_id: str, layer_id: vfx_textures.LayerId, prompt: str,
                                         kind: str = "fissure", color: str = "#ff6b35",
                                         strength: float = 1.0, tile: float = 1.0,
                                         alpha_from_luma: bool = True, wait_seconds: float = 8.0) -> dict:
        """Generate and archive a VFX texture, then apply it to the live item's layer.
        For solid 3D rock/boulder/crystal meshes (fissure/meteor/frost/vortex `energy` layer),
        pass `alpha_from_luma=False` for seamless opaque Triplanar surface skinning.
        Returns the texture and a pollable workspace command job."""
        texture = await asyncio.to_thread(
            vfx_textures.generate_vfx_texture, store, prompt=prompt, kind=kind, color=color,
            layer_id=layer_id, strength=strength, tile=tile, alpha_from_luma=alpha_from_luma,
        )
        return await apply_layer_texture(item_id, layer_id, texture, wait_seconds)

    @server.tool()
    def command_status(command_id: str) -> dict:
        """Look up the persisted command status and UI acknowledgement."""
        return store.job(command_id)

    async def queue_web_generation(provider: str, prompt: str, wait_seconds: float,
                                   image_path: str | None = None) -> dict:
        if not prompt.strip() and not (image_path and image_path.strip()):
            raise ValueError("请提供模型提示词或参考图片路径")
        command: dict = {"type": "provider.automate", "provider": provider, "prompt": prompt}
        if image_path and image_path.strip():
            from .agent_cli import confine_agent_file

            command["imagePath"] = str(confine_agent_file(store, image_path, "image_path", assets=True, allow_cli_images=True))
        return await run_command(command, uuid.uuid4().hex, wait_seconds)

    @server.tool()
    async def generate_model_tripo_web(prompt: str = "", image_path: str | None = None,
                                       wait_seconds: float = 30.0) -> dict:
        """Queue one Tripo Studio web generation (text-to-3D or image-to-3D) in the desktop app and archive its GLB.
        The provider may require manual sign-in. Poll command_status with the returned id
        to follow the same generation after the wait expires or when the desktop is offline."""
        return await queue_web_generation("tripo", prompt, wait_seconds, image_path=image_path)

    @server.tool()
    async def generate_model_meshy_web(prompt: str = "", image_path: str | None = None,
                                       wait_seconds: float = 30.0) -> dict:
        """Queue one Meshy Studio web generation (text-to-3D or image-to-3D) in the desktop app and archive its GLB.
        The provider may require manual sign-in. Poll command_status with the returned id
        to follow the same generation after the wait expires or when the desktop is offline."""
        return await queue_web_generation("meshy", prompt, wait_seconds, image_path=image_path)

    @server.tool()
    async def provider_browser_open(provider: Literal["tripo", "meshy"] = "tripo",
                                    url: str | None = None,
                                    wait_seconds: float = 15.0) -> dict:
        """Open and focus AssetStudio's authenticated Tripo or Meshy browser window (preserving login cookies
        and automatic GLB download archiving). Optionally navigate to a safe same-origin URL."""
        command: dict = {"type": "provider.browser", "provider": provider, "action": "open"}
        if url:
            command["url"] = url
        return await run_command(command, uuid.uuid4().hex, wait_seconds)

    @server.tool()
    async def provider_browser_snapshot(provider: Literal["tripo", "meshy"] = "tripo",
                                        include_screenshot: bool = True,
                                        max_width: int = 1280,
                                        wait_seconds: float = 15.0) -> dict:
        """Inspect the authenticated Tripo/Meshy browser page (browser-use style): returns an indexed list
        of interactive DOM elements (index, tag, text, placeholder, rect, file inputs), page text summary,
        recently auto-archived GLB assets, and a saved local screenshot path for visual inspection."""
        command = {
            "type": "provider.browser",
            "provider": provider,
            "action": "snapshot",
            "includeScreenshot": include_screenshot,
            "maxWidth": max(480, min(max_width, 1920)),
        }
        job = await run_command(command, uuid.uuid4().hex, wait_seconds)
        if job["status"] != "succeeded" or not isinstance(job.get("result"), dict):
            return job
        result = dict(job["result"])
        b64 = result.pop("screenshotBase64", None)
        mime = result.pop("screenshotMime", "image/jpeg")
        if isinstance(b64, str) and b64:
            def save_capture():
                folder = store.root / "browser_captures"
                folder.mkdir(parents=True, exist_ok=True)
                ext = ".png" if "png" in str(mime) else ".jpg"
                out = folder / f"{provider}-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}{ext}"
                out.write_bytes(base64.b64decode(b64))
                return str(out)
            result["screenshotPath"] = await asyncio.to_thread(save_capture)
        return result

    @server.tool()
    async def provider_browser_act(provider: Literal["tripo", "meshy"] = "tripo",
                                   action: Literal[
                                       "click", "double_click", "hover", "type", "fill",
                                       "upload", "press_key", "scroll", "navigate", "wait", "wait_download"
                                   ] = "click",
                                   index: int | None = None,
                                   x: int | None = None,
                                   y: int | None = None,
                                   text: str | None = None,
                                   file_path: str | None = None,
                                   url: str | None = None,
                                   key: str | None = None,
                                   delta_y: int = 500,
                                   clear: bool = True,
                                   wait_ms: int = 650,
                                   timeout_ms: int = 25000,
                                   wait_seconds: float = 30.0) -> dict:
        """Execute a browser-use action inside AssetStudio's authenticated Tripo/Meshy browser window.
        Use `index` from provider_browser_snapshot (or raw `x, y`) to click/hover/type, `upload` with
        local `file_path` to attach concept art for Image-to-3D, `navigate` within the provider domain,
        and `wait_download` after triggering GLB export to receive the auto-archived AssetStudio asset ID."""
        command: dict = {
            "type": "provider.browser",
            "provider": provider,
            "action": action,
            "clear": clear,
            "waitMs": wait_ms,
            "timeoutMs": timeout_ms,
        }
        if index is not None:
            command["index"] = index
        if x is not None:
            command["x"] = x
        if y is not None:
            command["y"] = y
        if text is not None:
            command["text"] = text
        if file_path is not None:
            from .agent_cli import confine_agent_file

            command["filePath"] = str(confine_agent_file(store, file_path, "file_path", assets=True))
        if url is not None:
            command["url"] = url
        if key is not None:
            command["key"] = key
        if action == "scroll":
            command["deltaY"] = delta_y
        return await run_command(command, uuid.uuid4().hex, wait_seconds)

    @server.tool()
    def production_status() -> dict:
        """Inspect detected local editors, configured providers, and video-motion support."""
        from .production import get_production_status
        return get_production_status(store)

    @server.tool()
    def list_providers() -> dict:
        """List model providers, their availability, and masked credential hints."""
        from . import providers
        return {"providers": providers.list_providers(store)}

    @server.tool()
    def asset_history(asset_id: str) -> dict:
        """Read the full parent/child revision lineage for an archived GLB asset."""
        return {"revisions": store.history(asset_id)}

    @server.tool()
    def inspect_model(asset_id: str) -> dict:
        """Run headless Blender mesh/part/rig inspection on an archived GLB asset."""
        from .production import inspect_model_asset
        return inspect_model_asset(store, asset_id)

    @server.tool()
    def generate_model(prompt: str, provider: Literal["meshy_api"] = "meshy_api") -> dict:
        """Generate and archive a GLB via the configured Meshy API."""
        from .production import generate_model_asset
        return generate_model_asset(store, prompt, provider=provider, local_source="mcp")

    @server.tool()
    def refine_model(asset_id: str, operation: str, params: dict | None = None) -> dict:
        """Refine an archived GLB model via Blender and save a child revision.
        Operations:
        - quad_retopo (retopo, retopology, remesh, quad_remesh): Quadriflow with targetFaces
          (500..150000, default 12000), symmetry=False, preserveSharp=True, transferWeights=True.
          bakeMaps=True rebakes base color, metallic/roughness, tangent normal, AO and source emission
          at bakeResolution (512..4096, default 2048). faceRetopo=True detects landmarks locally
          and stitches anatomical eye/lip loops where a visible facial surface is available.
        - decimate: reduce to targetTriangles or ratio with preserveUv=True. Set bakeMaps=True to project
          high-poly normals and geometry AO to the LOD. Use bakeResolution (512..4096, default 2048).
          Optional useAutoCage, cageExtrusion and maxRayDistance tune projection in scene units.
        - smooth with levels relaxes geometry. shade_smooth changes shading. sharpAngle is in degrees.
        - smart_uv accepts seamsFromSharp and averageScale (both default True).
        - normalize / recalc_normals / merge_vertices / subdivide / material_color."""
        import json, shutil
        from .production import (REFINE_OP_ALIASES, _bake_revision_metadata, _import_asset,
                                 _make_stage_tempdir, _run_blender_script)
        op = REFINE_OP_ALIASES.get(operation.strip().lower())
        if not op:
            raise ValueError(f"Unsupported refine operation: {operation}")
        source_path = store.asset_path(asset_id)
        from .production import RefineRequest, _build_refine_args, _prepare_refine_payload, _quad_suffix, _refine_timeout
        payload = ({**(params or {}), "op": op} if op != "quad_retopo" else
                   _build_refine_args(RefineRequest(**{**(params or {}), "operation": operation})))
        if operation.strip().lower() == "shade_smooth" and ("levels" in payload or "mode" in payload):
            payload["mode"] = "shading"
        tmp_dir = _make_stage_tempdir(store, "mcp_refine_")
        try:
            out_path = tmp_dir / "output.glb"
            bridge_args = _prepare_refine_payload(payload, source_path, tmp_dir)
            stdout = _run_blender_script("blender_refine.py", [str(source_path), str(out_path), json.dumps(bridge_args, ensure_ascii=False)], cwd=tmp_dir, error_prefix="Blender 精修模型", **_refine_timeout(payload))
            revision = {"kind": "refine", "parentId": asset_id, "params": payload, **_bake_revision_metadata(stdout)}
            return _import_asset(store, out_path, source="mcp", parent_id=asset_id, operation=revision, name=f"{source_path.stem[:42]}_{_quad_suffix(payload)}" if op == "quad_retopo" else f"{source_path.stem}_{op}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @server.tool()
    def generate_text_motion(prompt: str, target_model_id: str | None = None) -> dict:
        """Generate a 3D skeletal animation GLB from text prompt via a connected AI motion planner
        (with optional direct retargeting onto target_model_id) and archive it."""
        import shutil
        from . import motion_edit, motion_engine
        from .planner import get_humanoid_joints, plan_motion
        from .production import _import_asset, _make_stage_tempdir, _write_glb_result
        plan = plan_motion(prompt, joints=get_humanoid_joints(), store=store)
        tmp_dir = _make_stage_tempdir(store, "mcp_motion_")
        try:
            out_path = _write_glb_result(motion_engine.text_motion_glb(plan), tmp_dir / "motion.glb", "文本动作生成")
            if target_model_id:
                model_path = store.asset_path(target_model_id)
                retargeted = motion_edit.retarget_motion(out_path, model_path, align_rest_pose=True, ground_feet=True, loop_blend_frames=6)
                out_path = _write_glb_result(retargeted, tmp_dir / "motion_retargeted.glb", "文本动作重定向")
                return _import_asset(store, out_path, source="mcp", parent_id=target_model_id,
                                     operation={"kind": "motion_text_retarget", "prompt": prompt, "modelId": target_model_id, "plan": plan},
                                     name=f"{Path(store.asset(target_model_id)['name']).stem}_{plan['name']}.glb")
            return _import_asset(store, out_path, source="mcp", parent_id=None, operation={"kind": "motion_text", "prompt": prompt, "plan": plan}, name=plan["name"])
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @server.tool()
    def mirror_motion(asset_id: str) -> dict:
        """Mirror a humanoid skeletal animation GLB left<->right across the sagittal YZ plane in world space."""
        import shutil
        from . import motion_edit
        from .production import _import_asset, _make_stage_tempdir, _write_glb_result
        source_path = store.asset_path(asset_id)
        tmp_dir = _make_stage_tempdir(store, "mcp_mirror_")
        try:
            glb_bytes = motion_edit.mirror_motion(source_path)
            out_path = _write_glb_result(glb_bytes, tmp_dir / "mirrored.glb", "动作左右镜像")
            return _import_asset(
                store,
                out_path,
                source="mcp",
                parent_id=asset_id,
                operation={"kind": "motion_mirror", "parentId": asset_id},
                name=f"{store.asset(asset_id)['name'].removesuffix('.glb')}_mirrored",
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @server.tool()
    def bake_vfx_glb(name: str, items: list[dict]) -> dict:
        """Compile layered per-frame VFX items into a playable animated GLB ready for Blender/Godot/Unity import."""
        import shutil
        from . import commercial, paid_export, preset_store, vfx_export
        from .production import _import_asset, _make_stage_tempdir

        paid_refs = paid_export.collect_paid_presets(store, vfx_items=items)
        paid_origins = [r["assetId"] for r in paid_refs]
        for pid in paid_origins:
            preset_store.require_live_grant(pid)
        tmp_dir = _make_stage_tempdir(store, "mcp_vfx_")
        try:
            out_path = tmp_dir / "vfx.glb"
            lic = commercial.licence_info(store)
            vfx_export.compile_vfx(items, out_path, licence=lic["licence"], licence_until=lic["licenceUntil"])
            return _import_asset(store, out_path, source="mcp", parent_id=None,
                                 operation={"kind": "vfx_bake", "name": name, "itemCount": len(items)},
                                 name=name, origin_presets=paid_origins or None)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @server.tool()
    def retarget_motion(motion_asset_id: str, model_asset_id: str,
                        align_rest_pose: bool = True, ground_feet: bool = True,
                        loop_blend_frames: int = 0,
                        left_hand_pose: str = "auto",
                        right_hand_pose: str = "auto",
                        anti_clip: bool = True) -> dict:
        """Retarget a skeletal motion GLB onto a rigged target character GLB with full 52-bone
        hand/finger pose solving (auto/source/relaxed/fist/weapon_grip/open_wave/cast_claw/point/bow_draw/gun_trigger),
        torso-capsule anti-clipping, T/A-pose rest alignment, foot grounding, and optional loop blending."""
        import shutil
        from . import motion_edit
        from .production import _import_asset, _make_stage_tempdir, _write_glb_result
        motion_path = store.asset_path(motion_asset_id)
        model_path = store.asset_path(model_asset_id)
        motion_meta = store.asset(motion_asset_id)
        l_pose, r_pose = left_hand_pose, right_hand_pose
        if l_pose == "auto" or r_pose == "auto":
            auto_l, auto_r = motion_edit.infer_default_hand_poses(
                str(motion_meta.get("name") or ""), list(motion_meta.get("tags") or [])
            )
            if l_pose == "auto":
                l_pose = auto_l
            if r_pose == "auto":
                r_pose = auto_r
        tmp_dir = _make_stage_tempdir(store, "mcp_retarget_")
        try:
            glb_bytes = motion_edit.retarget_motion(
                motion_path,
                model_path,
                align_rest_pose=align_rest_pose,
                ground_feet=ground_feet,
                loop_blend_frames=max(0, int(loop_blend_frames)),
                left_hand_pose=l_pose,
                right_hand_pose=r_pose,
                anti_clip=bool(anti_clip),
            )
            out_path = _write_glb_result(glb_bytes, tmp_dir / "retargeted.glb", "动作重定向")
            return _import_asset(
                store,
                out_path,
                source="mcp",
                parent_id=model_asset_id,
                operation={
                    "kind": "retarget",
                    "modelId": model_asset_id,
                    "motionId": motion_asset_id,
                    "alignRestPose": align_rest_pose,
                    "groundFeet": ground_feet,
                    "loopBlendFrames": loop_blend_frames,
                    "leftHandPose": l_pose,
                    "rightHandPose": r_pose,
                    "antiClip": bool(anti_clip),
                },
                name=f"{store.asset(model_asset_id)['name'].removesuffix('.glb')}_retargeted",
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @server.tool()
    def apply_hand_pose(asset_id: str,
                        left_hand_pose: str = "fist",
                        right_hand_pose: str = "fist",
                        name: str | None = None) -> dict:
        """Apply rest-pose-aware 30-finger hand poses (fist/weapon_grip/relaxed/open_wave/cast_claw/point/bow_draw/gun_trigger)
        to any rigged animated character GLB without affecting body animation."""
        import shutil
        from . import motion_edit
        from .production import _import_asset, _make_stage_tempdir, _write_glb_result
        src_path = store.asset_path(asset_id)
        src_meta = store.asset(asset_id)
        tmp_dir = _make_stage_tempdir(store, "mcp_handpose_")
        try:
            glb_bytes = motion_edit.apply_hand_pose_to_glb(
                src_path, left_pose=left_hand_pose, right_pose=right_hand_pose
            )
            out_path = _write_glb_result(glb_bytes, tmp_dir / "hand_pose.glb", "52骨手势求解")
            out_name = name or f"{Path(str(src_meta.get('name') or 'anim')).stem}_{left_hand_pose}_{right_hand_pose}"
            return _import_asset(
                store,
                out_path,
                source="mcp",
                parent_id=asset_id,
                operation={"kind": "hand_pose", "leftHandPose": left_hand_pose, "rightHandPose": right_hand_pose},
                name=out_name,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @server.tool()
    def trim_loop_motion(asset_id: str, start_frame: int = 0,
                         end_frame: int | None = None,
                         loop_blend_frames: int = 8) -> dict:
        """Trim a skeletal animation GLB to [start_frame, end_frame] (30 FPS) and apply smoothstep
        tail-to-head SLERP cross-fade for seamless looping."""
        import shutil
        from . import motion_edit
        from .production import _import_asset, _make_stage_tempdir, _write_glb_result
        source_path = store.asset_path(asset_id)
        tmp_dir = _make_stage_tempdir(store, "mcp_trim_")
        try:
            glb_bytes = motion_edit.trim_and_loop_motion(
                source_path,
                start_frame=max(0, int(start_frame)),
                end_frame=None if end_frame is None else max(1, int(end_frame)),
                loop_blend_frames=max(0, int(loop_blend_frames)),
            )
            out_path = _write_glb_result(glb_bytes, tmp_dir / "trimmed.glb", "动作裁切")
            return _import_asset(
                store,
                out_path,
                source="mcp",
                parent_id=asset_id,
                operation={
                    "kind": "motion_trim",
                    "startFrame": start_frame,
                    "endFrame": end_frame,
                    "loopBlendFrames": loop_blend_frames,
                },
                name=f"{store.asset(asset_id)['name'].removesuffix('.glb')}_loop",
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @server.tool()
    def attach_weapon_socket(character_asset_id: str, weapon_asset_id: str | None = None,
                             weapon_preset: str = "rune_staff", bone_name: str = "RightHand",
                             offset_x: float = 0.0, offset_y: float = 0.04, offset_z: float = 0.0,
                             rot_x: float = -75.0, rot_y: float = 8.0, rot_z: float = 10.0,
                             scale: float = 1.0, name: str | None = None) -> dict:
        """Attach an archived weapon GLB (or built-in 'rune_staff' preset) directly to a rigged
        character's bone socket (e.g. RightHand / mixamorig:RightHand) while keeping all skins & animations."""
        from . import motion_tools
        return motion_tools.attach_weapon_to_rig(
            store,
            character_asset_id,
            weapon_asset_id=weapon_asset_id,
            weapon_preset=weapon_preset,
            bone_name=bone_name,
            offset=(offset_x, offset_y, offset_z),
            rotation_deg=(rot_x, rot_y, rot_z),
            scale=scale,
            name=name,
        )

    @server.tool()
    def capture_motion_audit(asset_id: str, num_frames: int = 12,
                             make_mp4: bool = True, fps: int = 30) -> dict:
        """Render VFX-free close-up Front-3/4 and Side-Profile 12-frame contact sheets plus a 30 FPS
        side-by-side MP4 preview video to visually inspect skinning, foot contact, and weapon clearance."""
        from . import motion_tools
        return motion_tools.render_motion_audit(
            store, asset_id, num_frames=num_frames, make_mp4=make_mp4, fps=fps,
        )

    @server.tool()
    def generate_sfx(prompt: str, name: str | None = None,
                     category: sfx_engine.AudioCategory = "sfx",
                     duration_sec: float = 2.0) -> dict:
        """Generate a game sound for a described sound class (footstep, swing, impact, shot, explosion, cast, charge, land, roll, shatter, mechanism, ui click, pickup, ambience) and archive it as a 48 kHz WAV."""
        return {"ok": True, "audio": sfx_engine.generate_sfx(
            store, prompt=prompt, name=name, category=category, duration_sec=duration_sec,
        )}

    @server.tool()
    def list_audio() -> dict:
        """List archived generated, mastered and imported WAV sound effects."""
        return {"audio": sfx_engine.list_audio(store)}

    @server.tool()
    async def add_scene_actor(asset_id: str, name: str | None = None,
                              role: Literal["character", "prop", "environment"] = "character",
                              x: float = 0.0, y: float = 0.0, z: float = 0.0,
                              rotation: float = 0.0, scale: float = 1.0,
                              start_frame: TimelineFrame = 0, speed: float = 1.0,
                              loop: bool = True, clip_index: int = 0,
                              wait_seconds: float = 8.0) -> dict:
        """Add an archived 3D GLB model/character/environment prop (with optional skeletal animation) into the unified scene."""
        assets_map = {a["id"]: a for a in store.list_assets()}
        if asset_id not in assets_map:
            raise ValueError(f"Unknown GLB asset_id: {asset_id}")
        actor_name = name or assets_map[asset_id]["name"]
        cmd = {
            "type": "actor.add",
            "actor": {
                "assetId": asset_id,
                "name": actor_name,
                "role": role,
                "x": x, "y": y, "z": z,
                "rotation": rotation, "scale": scale,
                "startFrame": start_frame, "speed": speed,
                "loop": loop, "clipIndex": clip_index,
                "visible": True,
            },
        }
        return await run_command(cmd, uuid.uuid4().hex, wait_seconds)

    @server.tool()
    async def add_scene_audio(audio_id: str, name: str | None = None,
                              start_frame: TimelineFrame = 0, volume: float = 0.85,
                              wait_seconds: float = 8.0) -> dict:
        """Place an archived SFX audio clip onto the live unified scene timeline."""
        clip = sfx_engine.get_audio(store, audio_id)
        cmd = {
            "type": "audio.add",
            "audio": {
                "audioId": clip["id"],
                "name": name or clip["name"],
                "url": clip["url"],
                "startFrame": start_frame,
                "durationSec": clip["durationSec"],
                "volume": max(0.0, min(1.5, float(volume))),
                "muted": False,
                "category": clip["category"],
                "prompt": clip["prompt"],
                "waveform": clip["waveform"],
            },
        }
        return await run_command(cmd, uuid.uuid4().hex, wait_seconds)

    @server.tool()
    async def bind_vfx_socket(item_id: str, actor_id: str | None = None,
                              bone_name: str = "RightHand",
                              mode: Literal["follow", "detach_at_start"] = "follow",
                              offset_x: float = 0.0, offset_y: float = 0.0, offset_z: float = 0.0,
                              wait_seconds: float = 8.0) -> dict:
        """Bind a scene VFX item to a 3D actor's bone socket (or pass actor_id=None to unbind)."""
        patch: dict = {
            "socketBinding": None if actor_id is None else {
                "actorId": actor_id,
                "boneName": bone_name,
                "mode": mode,
            },
            "x": offset_x, "y": offset_y, "z": offset_z,
        }
        return await run_command({"type": "item.update", "id": item_id, "patch": patch},
                                 uuid.uuid4().hex, wait_seconds)

    @server.tool()
    def save_unified_scene(name: str, scene: dict, description: str = "",
                           scene_id: str | None = None) -> dict:
        """Persist a complete standalone unified scene (models, animations, VFX, bone sockets, audio)."""
        return {"ok": True, "scene": scenes.save_scene(
            store, name=name, scene=scene, scene_id=scene_id, description=description,
        )}

    @server.tool()
    def list_motion_presets() -> dict:
        """List built-in anatomically solved 2-Bone IK motion archetypes (staff idle, 3-stage cast, slash, etc.)."""
        from . import motion_library
        return {"presets": motion_library.list_motion_presets()}

    @server.tool()
    def generate_ik_preset_motion(preset_id: str, target_model_id: str | None = None,
                                  left_hand_pose: str = "auto",
                                  right_hand_pose: str = "auto",
                                  anti_clip: bool = True) -> dict:
        """Load a CC0 motion preset from the account's cloud catalogue (optionally retargeted onto a rigged
        character with 52-bone hand pose solving and torso-capsule anti-clipping)."""
        from . import motion_library
        return motion_library.generate_preset_motion(
            store,
            preset_id,
            target_model_id=target_model_id,
            left_hand_pose=left_hand_pose,
            right_hand_pose=right_hand_pose,
            anti_clip=anti_clip,
        )

    @server.tool()
    def stylize_motion(asset_id: str, speed: float = 1.0, amplitude: float = 1.0,
                       arm_space: float = 0.0, posture: float = 0.0,
                       root_motion_mode: Literal["in_place", "root_motion"] = "in_place",
                       name: str | None = None) -> dict:
        """Real-time motion stylization (speed, amplitude, arm abduction, posture, root motion mode)."""
        import shutil
        from . import motion_edit
        from .production import _import_asset, _make_stage_tempdir, _write_glb_result
        src_path = store.asset_path(asset_id)
        src_meta = store.asset(asset_id)
        tmp_dir = _make_stage_tempdir(store, "mcp_stylize_")
        try:
            glb_bytes = motion_edit.stylize_motion(
                src_path, speed=speed, amplitude=amplitude,
                arm_space=arm_space, posture=posture, root_motion_mode=root_motion_mode,
            )
            out_path = _write_glb_result(glb_bytes, tmp_dir / "stylized.glb", "动作风格化")
            return _import_asset(
                store, out_path, source="mcp", parent_id=asset_id,
                operation={"kind": "stylize", "speed": speed, "amplitude": amplitude, "armSpace": arm_space, "posture": posture},
                name=name or f"{Path(str(src_meta.get('name') or 'motion')).stem}_stylized",
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @server.tool()
    def list_builtin_model_presets(group: str | None = None) -> dict:
        """List the model presets: 3 bundled samples plus the account's cloud catalogue (login required), with access, state and variant schemas."""
        from . import model_library
        return {"presets": model_library.list_model_presets(group=group)}

    @server.tool()
    def generate_builtin_model(preset_id: str, params: dict | None = None, name: str | None = None) -> dict:
        """Import a model preset (sample or catalogue) or generate a non-destructive PBR parametric variant. Catalogue presets fail with code AUTH_REQUIRED, NOT_ENTITLED, ONLINE_REQUIRED, OFFLINE_NOT_CACHED or LICENCE_EXPIRED when unavailable."""
        from . import model_library
        return model_library.generate_builtin_model(store, preset_id, params=params, name=name)

    @server.tool()
    def generate_pbr_variant(asset_id: str, params: dict, name: str | None = None) -> dict:
        """Generate a non-destructive PBR parametric variant (scale/hue/saturation/brightness/roughness/metallic/normal/displace/LOD)
        of any existing 3D model in the library while preserving its 1K/2K PBR textures."""
        from . import model_library
        return model_library.generate_asset_variant(store, asset_id, params=params, name=name)

    @server.tool()
    async def add_vfx_to_scene(asset_id: str, x: float = 0.0, y: float = 0.0, z: float = 0.0,
                               scale: float = 1.0, intensity: float = 1.0,
                               color: str | None = None, start_frame: int = 0,
                               wait_seconds: float = 8.0) -> dict:
        """Add a cloud VFX preset (by id) to the live 3D scene and optionally tune its color/scale/frame. When the account
        cannot open the preset now the result is ok=false with the preset store's code (AUTH_REQUIRED, NOT_ENTITLED,
        ONLINE_REQUIRED, OFFLINE_NOT_CACHED, ...); nothing else is put in its place."""
        from . import vfx_library
        from .store import Problem
        try:
            command = await asyncio.to_thread(vfx_library.place_command, asset_id, x=x, y=y, z=z)
        except Problem as exc:
            return {"ok": False, "error": str(exc), "code": exc.code, **exc.extra}
        job = await run_command(command, uuid.uuid4().hex, wait_seconds)
        item_id = ((job.get("result") or {}).get("data") or {}).get("item", {}).get("id")
        patch = {}
        if scale != 1.0:
            patch["scale"] = scale
        if intensity != 1.0:
            patch["intensity"] = intensity
        if color:
            patch["color"] = color
        if start_frame != 0:
            patch["startFrame"] = max(0, min(179, int(start_frame)))
        if item_id and patch:
            await run_command({"type": "item.update", "id": item_id, "patch": patch}, uuid.uuid4().hex, wait_seconds)
        return {"ok": job.get("status") == "succeeded", "itemId": item_id, "job": job}

    @server.tool()
    def list_ai_providers() -> dict:
        """List BYOK AI providers (permanently free & unlimited) and active LLM status."""
        from . import ai_keys
        return ai_keys.list_ai_providers(store)

    @server.tool()
    def blend_motion_layers(base_asset_id: str, overlay_asset_id: str,
                            mask: str = "upper_body", weight: float = 1.0,
                            name: str | None = None) -> dict:
        """Blend an upper-body/arm overlay clip onto a lower-body base motion clip."""
        from . import motion_library
        return motion_library.blend_motion_layers(
            store, base_asset_id, overlay_asset_id, mask=mask, weight=weight, name=name
        )

    @server.tool()
    def diagnose_rig_and_motion(asset_id: str, fps: int = 30) -> dict:
        """Run automated 3-second rig/skinning/grounding/weapon-clipping health check (returns healthScore 0-100 & issues)."""
        from . import rig_linter
        return rig_linter.diagnose_asset(store, asset_id, fps=fps)

    @server.tool()
    def repair_rig_skinning(asset_id: str, name: str | None = None) -> dict:
        """Auto-strip stray helper meshes (Icosphere) and sanitize cross-region skirt/hand skinning weight bleeds."""
        from . import rig_linter
        return rig_linter.repair_asset(store, asset_id, name=name)

    @server.tool()
    def save_character_assembly(name: str, rig_asset_id: str,
                                clips: list[dict] | None = None,
                                weapons: list[dict] | None = None,
                                tags: list[str] | None = None,
                                assembly_id: str | None = None) -> dict:
        """Save a non-destructive Character Assembly (Rig + Named Clips + Weapon Loadout)."""
        from . import assemblies
        return {"ok": True, "assembly": assemblies.save_assembly(
            store, name=name, rig_asset_id=rig_asset_id, clips=clips, weapons=weapons, tags=tags, assembly_id=assembly_id
        )}

    @server.tool()
    def list_character_assemblies() -> dict:
        """List all saved non-destructive Character Assemblies."""
        from . import assemblies
        return {"assemblies": assemblies.list_assemblies(store)}

    @server.tool()
    def bake_character_assembly(assembly_id: str, replace_previous_bake: bool = True) -> dict:
        """Bake a Character Assembly into ONE clean multi-clip armed production GLB (auto-cleans intermediates)."""
        from . import assemblies
        return assemblies.bake_assembly(store, assembly_id, replace_previous_bake=replace_previous_bake)

    @server.tool()
    def audit_character_quality(asset_id: str, num_frames: int = 12, make_mp4: bool = True) -> dict:
        """Closed-loop QA: render Front-3/4 + Side 12-frame sheets, 500% Hand-Grip close-up, MP4, AND Rig Linter JSON."""
        from . import motion_tools
        return motion_tools.render_motion_audit(
            store, asset_id, num_frames=num_frames, make_mp4=make_mp4, include_hand_closeup=True, run_linter=True
        )

    @server.tool()
    def tag_asset(asset_id: str, name: str | None = None,
                  category: str | None = None, tags: list[str] | None = None) -> dict:
        """Rename, categorize (character_anim/motion_clip/rigged_char/weapon_prop/scene_prop/draft), or tag a stored 3D/motion asset."""
        return {"ok": True, "asset": store.update_asset_meta(asset_id, name=name, category=category, tags=tags)}

    @server.tool()
    def delete_assets(asset_ids: list[str]) -> dict:
        """Delete one or more defective/unused 3D or motion assets from the library and reclaim disk space."""
        return store.delete_assets(asset_ids)

    @server.tool()
    def list_saved_scenes() -> dict:
        """List all standalone saved unified scenes."""
        return {"scenes": scenes.list_scenes(store)}

    @server.tool()
    async def load_saved_scene(scene_id: str, wait_seconds: float = 8.0) -> dict:
        """Load a standalone saved unified scene into the connected live workspace."""
        saved = scenes.get_scene(store, scene_id)
        return await run_command(
            {"type": "scene.load", "name": saved["name"], "scene": scenes.reference_only(saved["scene"])},
            uuid.uuid4().hex,
            wait_seconds,
        )

    return server
