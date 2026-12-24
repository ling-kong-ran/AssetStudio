"""Built-in agent skill discovery, stage-triggered inline delivery, and error recovery lookup.

The skills that ship with the app are finished assets of the family `skill` (core_daemon/presets/bundled/skill/): what
lies there is a skill. What only a skill has, signed updates, the user's own chapters and lessons, is in skill_store.py."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import re
import threading
from typing import Any

from .i18n import tr
from .presets import store as preset_store
from .store import Problem

FAMILY = "skill"
MAX_INLINE_LINES = 60
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_HEADING_RE = re.compile(r"^##\s+([A-Z0-9_]+)\s*$", re.MULTILINE)
_JOB_ID_PREFIXES = ("sa_", "cd_", "cs_", "r3d_", "am_", "asm_", "scn_", "rev_", "ui_")


def skills_root() -> Path:
    """Where the skills that ship with the app lie, a folder for each."""
    return preset_store.BUNDLED / FAMILY


def shipped(skill_id: str) -> dict[str, Any] | None:
    """The store's entry of a skill that ships with the app."""
    return preset_store.bundled(FAMILY).get(f"{FAMILY}.{skill_id}")


def own_fields(entry: dict[str, Any]) -> dict[str, Any]:
    """What only a skill has in the list of finished assets (presets/library.py)."""
    return local_state(preset_store._store(), entry["slug"])


def local_state(store: Any, skill_id: str) -> dict[str, Any]:
    """The version of a skill that agents get on this computer and where it came from, and its chapters with whether the
    user changed them."""
    from . import skill_store

    active = skill_store.resolve_official_skill(store, skill_id)
    changed = skill_store.list_overrides_for_skill(store, skill_id)
    chapters = []
    for chapter in ("SKILL", *_chapters(active["files"])):
        own = changed.get(chapter) or {}
        base = own.get("baseVersion")
        chapters.append({
            "id": chapter,
            "modified": chapter in changed,
            "damaged": own.get("damaged") or "",  # what is wrong with the user's edit, to be shown
            "overrideBaseVersion": base,
            "updateAvailable": base is not None and active["version"] > base,
        })
    return {
        "version": active["version"],
        "source": active["source"],
        "modified": any(c["modified"] for c in chapters),
        "updateAvailable": any(c["updateAvailable"] for c in chapters),
        "chapters": chapters,
    }


def _chapters(files: list[str]) -> list[str]:
    return sorted(Path(name).stem for name in files if name not in ("SKILL.md", "INDEX.md"))


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Split optional YAML front matter (`name`, `description`) from markdown body."""
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key:
            meta[key] = val
    return meta, text[m.end():]


def list_skills(*, store: Any = None) -> list[dict[str, Any]]:
    """Every skill as agents are told about it: when to use it (the front matter's description), its chapters, and the
    version in use and where that came from. `damagedChapters` are those whose edit by the user is damaged, if there are any."""
    from . import skill_store

    out: list[dict[str, Any]] = []
    for entry in preset_store.bundled(FAMILY).values():
        active = skill_store.resolve_official_skill(store, entry["slug"])
        try:
            text = _text_in_effect(store, active, "SKILL")[0]
        except Problem:  # reading the skill says what is wrong; the list goes on with the official description
            text = (active["dir"] / "SKILL.md").read_text(encoding="utf-8")
        meta, _ = parse_frontmatter(text)
        damaged = [chapter for chapter, own in skill_store.list_overrides_for_skill(store, entry["slug"]).items()
                   if own["damaged"] and f"{chapter}.md" in active["files"]]
        out.append({
            "name": entry["slug"],
            "description": meta.get("description") or "",
            "chapters": _chapters(active["files"]),
            "version": active["version"],
            "source": active["source"],
            **({"damagedChapters": damaged} if damaged else {}),
        })
    return out


def _text_in_effect(store: Any, active: dict[str, Any], chapter: str) -> tuple[str, bool]:
    """A chapter of the version `active` (resolve_official_skill) as agents get it, and whether it is the user's own text."""
    from . import skill_store

    if active["unsure"] is not None:
        raise active["unsure"]
    own = skill_store.override_text(store, active["skill"], chapter)
    if own is not None:
        return own, True
    return (active["dir"] / f"{chapter}.md").read_text(encoding="utf-8"), False


def files_in_effect(store: Any, skill_id: str) -> dict[str, bytes]:
    """A whole skill as it is in effect on this computer, by file name: the version `read_skill_layered` reads its chapters
    from, with the chapters the user changed. An edit of a chapter that this version no longer has is left out, as there.
    Lessons are not in it: tool answers bring them and record that they did."""
    from . import skill_store

    active = skill_store.resolve_official_skill(store, skill_id)
    if active is None:
        raise Problem(404, f"Skill not found: {skill_id!r}")
    return {name: _text_in_effect(store, active, Path(name).stem)[0].encode("utf-8") for name in active["files"]}


def _resolve_chapter_base(
    skill_id: str,
    chapter_id: str,
    *,
    store: Any = None,
    current_app_version: str | None = None,
) -> tuple[str, int, str, bool]:
    """Return `(raw_text, official_version, source, override_used)` for `(skill_id, chapter_id)`."""
    from . import skill_store

    resolved = skill_store.resolve_official_skill(store, skill_id, current_app_version=current_app_version)
    if resolved is None or f"{chapter_id}.md" not in resolved["files"]:
        raise Problem(404, f"Skill not found: {skill_id!r}/{chapter_id!r}")
    text, override_used = _text_in_effect(store, resolved, chapter_id)
    return text, resolved["version"], resolved["source"], override_used


def read_skill_layered(
    name: str,
    chapter: str | None = None,
    *,
    store: Any = None,
    project_id: str | None = None,
    include_lessons: bool = True,
    record_lesson_delivery: bool = False,
    current_app_version: str | None = None,
) -> dict[str, Any]:
    """Load a skill chapter across layers: local override -> verified official update -> bundled baseline, + lessons.
    `files_in_effect` gives a whole skill by the same rule."""
    from . import skill_store

    raw_name = str(name or "").strip()
    raw_ch = str(chapter or "").strip() if chapter is not None else ""
    if not raw_name or "\\" in raw_name or ".." in raw_name or "\\" in raw_ch or ".." in raw_ch:
        raise Problem(404, f"Skill not found: {name!r}")

    if "/" in raw_name:
        if raw_ch or raw_name.count("/") > 1:
            raise Problem(404, f"Skill not found: {name!r}")
        raw_name, raw_ch = raw_name.split("/", 1)

    key = raw_name[:-3] if raw_name.lower().endswith(".md") else raw_name
    ch = raw_ch[:-3] if raw_ch.lower().endswith(".md") else raw_ch

    canon: str
    skill_id: str
    chapter_id: str

    if not ch and key.upper() == "INDEX":
        canon, skill_id, chapter_id = "INDEX", "assetstudio-modeling", "INDEX"
    elif shipped(key) is not None:
        skill_id = key
        if not ch or ch.upper() == "SKILL":
            canon, chapter_id = key, "SKILL"
        elif ch.upper() == "INDEX":
            canon, chapter_id = f"{key}/INDEX", "INDEX"
        elif _NAME_RE.fullmatch(ch):
            canon, chapter_id = f"{key}/{ch}", ch
        else:
            raise Problem(404, f"Skill not found: {name!r}/{chapter!r}")
    elif not ch and _NAME_RE.fullmatch(key):  # a chapter of the modelling skill by its own name
        canon, skill_id, chapter_id = key, "assetstudio-modeling", key
    else:
        raise Problem(404, f"Skill not found: {name!r}")

    base_text, version, source, override_used = _resolve_chapter_base(
        skill_id,
        chapter_id,
        store=store,
        current_app_version=current_app_version,
    )
    lessons: list[dict[str, Any]] = []
    if store is not None and include_lessons:
        lessons = skill_store.applicable_lessons_for_chapter(
            store,
            skill_id,
            chapter_id,
            project_id=project_id,
            record_delivery=record_lesson_delivery,
        )
    lessons_md = skill_store.format_lessons_section(lessons) if lessons else ""
    full_content = (base_text.rstrip() + "\n" + lessons_md) if lessons_md else base_text
    return {
        "canonical": canon,
        "skill": skill_id,
        "chapter": chapter_id,
        "version": version,
        "source": source,
        "overrideUsed": override_used,
        "baseContent": base_text,
        "content": full_content,
        "lessons": lessons,
        "lessonIds": [item["id"] for item in lessons],
    }


_GUIDANCE_LOCK = threading.Lock()


def split_ref(ref: str) -> tuple[str, str, str]:
    """("skill", "chapter", "section") of a reference a workflow step declares (`NodeSpec.skills`); a missing part is ""."""
    path, hash_, section = ref.partition("#")
    skill, slash, chapter = path.partition("/")
    if (not _NAME_RE.fullmatch(skill) or (slash and not _NAME_RE.fullmatch(chapter)) or bool(hash_) != bool(section)
            or (section and not chapter)):
        raise ValueError(f"skill reference {ref!r} must be 'skill', 'skill/chapter' or 'skill/chapter#section'")
    return skill, chapter, section


def _part(text: str, section: str) -> str:
    """What a step gets of a chapter: the section, or the whole chapter without one. Empty when it is not there."""
    if not section:
        return text.strip()
    found = re.search(rf"(?ms)^## {re.escape(section)}[ \t]*\n(.+?)(?=^## |\Z)", text)
    return found[1].strip() if found else ""


def _pinned_text(store: Any, ref: str) -> dict[str, Any]:
    """The text a reference points at, in the version this store uses. An installed or locally changed version can lack
    a newer chapter or section: the workflow stops then, since the step would work without its instructions."""
    from . import skill_store

    skill, chapter, section = split_ref(ref)
    try:
        layer = read_skill_layered(skill, chapter, store=store, include_lessons=False)
    except Problem as exc:
        if exc.status != 404:
            raise
        layer, body = skill_store.resolve_official_skill(store, skill) or {"version": "?"}, ""
    else:
        body = _part(layer["baseContent"], section)
    if not body:
        raise Problem(409, tr(
            "技能 {skill}（版本 {version}）里没有「{part}」，工作流缺了这段说明不能继续。请在「设置 → Agent 技能」里补回它，或把这一章恢复为官方版本，再重试。",
            skill=skill, version=layer["version"], part=ref.partition("/")[2]), code="SKILL_SECTION_MISSING")
    return {**{k: layer[k] for k in ("canonical", "version", "source", "overrideUsed")},
            "sha256": hashlib.sha256(body.encode()).hexdigest(), "content": body, "delivery": "inline"}


def lacking_parts(skill: str, chapters: dict[str, str]) -> list[str]:
    """What the workflows hand to their steps from this skill and `chapters` (its texts by chapter) does not have, each as
    "chapter" or "chapter#section"."""
    from .workflow import registry

    registry.load_builtin()
    declared = {split_ref(ref) for defn in registry.all() for graph in defn.graphs.values() for node in graph.nodes for ref in node.skills}
    return sorted(chapter + (f"#{section}" if section else "") for at, chapter, section in declared
                  if at == skill and chapter and not _part(chapters.get(chapter, ""), section))


def workflow_guidance(store: Any, refs: tuple[str, ...], every: tuple[str, ...], work_dir: Path) -> str:
    """The skill text a step declares. The first step that asks pins the texts of all steps of its workflow (`every`)
    together in the run's folder, so one run never mixes two versions of a skill, and one that is missing stops the run
    before its first model call."""
    wanted = [ref for ref in refs if split_ref(ref)[1]]
    if not wanted:
        return ""
    base = (Path(store.root) / "workflow_runs").resolve()
    folder = work_dir.resolve()
    if not folder.is_relative_to(base) or len(folder.relative_to(base).parts) < 4:
        raise ValueError(f"{work_dir} is not the folder of a workflow step")
    manifest = base / folder.relative_to(base).parts[0] / ".workflow-skills.json"
    with _GUIDANCE_LOCK:
        snapshot = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
        missing = [ref for ref in dict.fromkeys((*every, *wanted)) if split_ref(ref)[1] and ref not in snapshot]
        if missing:
            snapshot.update({ref: _pinned_text(store, ref) for ref in missing})
            temp = manifest.with_suffix(".tmp")
            temp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(manifest)
    return "\n\n".join(snapshot[ref]["content"] for ref in wanted)


def read_skill(
    name: str,
    chapter: str | None = None,
    *,
    store: Any = None,
    project_id: str | None = None,
    include_lessons: bool = True,
    record_lesson_delivery: bool = False,
) -> tuple[str, str, str, str]:
    """Load a skill or chapter by name. Returns `(canonical_ref, skill_id, chapter_id, content)`."""
    layer = read_skill_layered(
        name,
        chapter,
        store=store,
        project_id=project_id,
        include_lessons=include_lessons,
        record_lesson_delivery=record_lesson_delivery,
    )
    return layer["canonical"], layer["skill"], layer["chapter"], layer["content"]


def trim_for_inline(text: str, max_lines: int = MAX_INLINE_LINES) -> str:
    """Strip front matter and trim text cleanly to at most `max_lines` lines."""
    _, body = parse_frontmatter(text)
    lines = body.strip().splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)

    # Prefer cutting before a blank line or heading near max_lines, never inside a code fence
    in_fence = False
    safe_cut = 0
    best_boundary = 0
    for idx, line in enumerate(lines[:max_lines]):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            if not in_fence:
                safe_cut = idx + 1
            continue
        if not in_fence:
            safe_cut = idx + 1
            if idx >= max_lines // 2 and (stripped == "" or stripped.startswith("## ")):
                best_boundary = idx
    cut = best_boundary if best_boundary >= max_lines // 2 else (safe_cut or max_lines)
    trimmed = lines[:cut]
    while trimmed and not trimmed[-1].strip():
        trimmed.pop()
    return "\n".join(trimmed)


def extract_error_recovery(code: str, message: str = "", *, store: Any = None) -> tuple[str, str] | None:
    """Return `(ref, recovery_markdown)` for an error code from `reference-errors.md`."""
    _, _, _, raw = read_skill("assetstudio-modeling", "reference-errors", store=store, include_lessons=False)
    _, body = parse_frontmatter(raw)
    sections: dict[str, str] = {}
    matches = list(_HEADING_RE.finditer(body))
    for i, m in enumerate(matches):
        sec_code = m.group(1).strip()
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        sections[sec_code] = body[start:end].strip()

    target_code = str(code or "").strip().upper()
    msg = str(message or "")
    if "Expected a unique ASCII node name" in msg and "INVALID_PART_NAME" in sections:
        target_code = "INVALID_PART_NAME"

    section = sections.get(target_code)
    if not section:
        return None
    return f"assetstudio-modeling/reference-errors#{target_code}", trim_for_inline(section, MAX_INLINE_LINES)


def extract_job_key(
    tool: str,
    action: str,
    res: dict[str, Any] | None,
    client_info: dict[str, Any] | None = None,
) -> str:
    """Extract a stable per-job key from a tool result, falling back to session key."""
    data = res.get("data") if isinstance(res, dict) else None
    if isinstance(data, dict):
        for field in ("taskId", "sessionId", "componentSetId", "singleAssetJobId"):
            val = data.get(field)
            if isinstance(val, str) and val.strip():
                return f"job:{val.strip()}"
        raw_id = data.get("id")
        if isinstance(raw_id, str) and raw_id.startswith(_JOB_ID_PREFIXES):
            return f"job:{raw_id}"
        for nested, key in (("job", "id"), ("project", "projectId"), ("scene", "id"), ("assembly", "id"), ("review", "id")):
            sub = data.get(nested)
            if isinstance(sub, dict):
                val = sub.get(key)
                if isinstance(val, str) and val.strip():
                    return f"job:{val.strip()}"

    cinfo = client_info or {}
    sid = str(cinfo.get("sessionId") or cinfo.get("turnId") or "").strip()
    if sid:
        return f"session:{sid}"
    return "session:default"


def resolve_stage_chapter(
    tool: str,
    action: str,
    res: dict[str, Any],
    *,
    ctx: dict[str, Any] | None = None,
) -> str | None:
    """Map a successful tool result to the workflow skill chapter for its current stage."""
    data = res.get("data") if isinstance(res, dict) and isinstance(res.get("data"), dict) else {}
    c = ctx or {}

    if tool == "studio_info":
        if action in ("overview", "status", "ai_providers", "providers", "request_review"):
            return "assetstudio-project-brief"
        return None

    if tool == "assets":
        if action in ("list", "import_glb"):
            return "assetstudio-game-delivery"
        if action in ("publish", "deliveries"):
            return "assetstudio-game-delivery/engine-import"
        return None

    if tool == "model_3d":
        if action == "blender_build":
            return "assetstudio-modeling/geometry-and-forms"
        if action == "concept_check":
            return "assetstudio-concept-drafts/rules-and-redraw"
        if action == "concept_draft":
            if data.get("state") == "approved":
                return "assetstudio-modeling/views-and-rulers"
            return "assetstudio-concept-drafts"
        if action == "create_asset":
            return "assetstudio-modeling"
        if action == "asset_views":
            ta_status = (data.get("turnaround") or {}).get("status")
            return "assetstudio-modeling/views-and-rulers" if ta_status == "ready" else "assetstudio-modeling"
        if action == "asset_preview":
            revs = data.get("revisions") or []
            chk = (revs[-1].get("check") if revs and isinstance(revs[-1], dict) else data.get("check")) or {}
            joints_chk = chk.get("joints") or {}
            if _any_joint_hits(joints_chk.get("joints")):
                return "assetstudio-joints/sweep-and-fix"
            ta_ready = bool((chk.get("turnaround") or {}).get("ready"))
            rv = chk.get("review") or {}
            rv_ok = bool(rv.get("available") and rv.get("pass"))
            if ta_ready and rv_ok:
                return "assetstudio-game-delivery"
            if len(revs) <= 1:
                return "assetstudio-modeling/geometry-and-forms"
            return "assetstudio-modeling/review-and-iterate"
        if action == "asset_status":
            if data.get("stage") == "completed":
                return "assetstudio-game-delivery/engine-import"
            ta_status = (data.get("turnaround") or {}).get("status")
            revs = data.get("revisions") or []
            if ta_status == "needed":
                return "assetstudio-modeling"
            if not revs:
                return "assetstudio-modeling/geometry-and-forms"
            return "assetstudio-modeling/review-and-iterate"
        if action == "asset_deliver":
            return "assetstudio-game-delivery/engine-import"
        if action == "joints":
            if data.get("warnings") or _any_joint_hits(data.get("joints")):
                return "assetstudio-joints/sweep-and-fix"
            return "assetstudio-joints"
        if action == "component_views":
            stage = data.get("stage")
            if stage == "planning":
                return "assetstudio-part-sheets"
            if stage == "review" and not data.get("pendingReview") and not data.get("errors"):
                return "assetstudio-part-sheets/assemble-and-audit"
            if stage in ("review", "incomplete"):
                return "assetstudio-part-sheets/review-and-repair"
            return "assetstudio-part-sheets"
        if action == "build_game_asset":
            if data.get("componentSetId"):
                return "assetstudio-part-sheets/assemble-and-audit"
            return "assetstudio-game-delivery/engine-import"
        if action == "delivery_audit":
            return "assetstudio-game-delivery"
        if action in ("task_start", "task_get"):
            if data.get("componentWorkflow"):
                return "assetstudio-part-sheets"
            return "assetstudio-modeling/read-and-split"
        if action in ("reference_check", "reference_parts", "reference_outline"):
            return "assetstudio-modeling/blockout-to-form"
        if action == "blender_session":
            op = str(data.get("op") or c.get("op") or "").strip().lower()
            if op in ("init", "voxel_carve", "extrude_outline", "revolve_outline", "loft_sections", "intersect_outlines", "hull_section"):
                return "assetstudio-modeling/blockout-to-form"
            if op in ("envelope_check", "audit_interfaces"):
                return "assetstudio-modeling/hard-surface-detail"
            if op in ("fit_iso_camera", "audit_diff"):
                return "assetstudio-modeling/score-and-iterate"
            if op == "deliver":
                return "assetstudio-game-delivery/engine-import"
            return "assetstudio-modeling/blockout-to-form"
        return None

    if tool == "motion":
        if action in ("list_presets", "generate_preset", "keyframe_build", "import_mocap", "extract_video"):
            return "assetstudio-motion"
        if action in ("retarget", "apply_hand_pose", "propose_rig", "bind_rig", "get_rig_map", "update_rig_map", "diagnose_rig", "repair_rig"):
            return "assetstudio-motion/retarget-and-rig"
        if action in ("analyze", "get_doc", "commit_doc", "edit_joint", "stylize", "mirror", "trim_loop", "blend_layers", "sequence", "audit_quality", "pack_clips", "export_pack"):
            return "assetstudio-motion/edit-and-export"
        return None

    if tool == "character_assembly":
        if action in ("list", "save", "bake"):
            return "assetstudio-character-assembly"
        return None

    if tool == "vfx":
        if action in ("contract", "check"):
            return "assetstudio-vfx/design"
        if action in ("list_presets", "plan", "add_to_scene", "update_item", "generate_texture", "set_texture"):
            return "assetstudio-vfx"
        return None

    if tool == "sfx":
        if action in ("status", "list_classes", "synthesize"):
            return "assetstudio-sfx"
        if action in ("auto_foley", "import_audio", "master_audio"):
            return "assetstudio-sfx/layering-and-foley"
        return None

    if tool == "ui":
        if action in ("state", "list_projects", "create_project", "list_templates", "apply_template", "append_template", "list_themes", "apply_theme"):
            return "assetstudio-ui"
        if action in ("get_tree", "set_tokens", "batch_design", "capture", "export"):
            return "assetstudio-ui/batch-and-export"
        return None

    if tool == "scene":
        if action in ("compose", "list_saved", "get_saved", "save", "load"):
            return "assetstudio-scene"
        if action in ("add_actor", "add_audio", "bind_vfx_socket", "bind_vfx_points", "seek_timeline", "capture_viewport", "set_environment", "set_camera", "ai_frame_edit", "export_bundle"):
            return "assetstudio-scene/direct-and-export"
        return None

    if tool == "frame_notes":
        if action in ("list", "add", "update_progress", "wait_open"):
            note = data.get("note") if isinstance(data.get("note"), dict) else {}
            notes = data.get("notes") if isinstance(data.get("notes"), list) else []
            scope = c.get("scope") or note.get("scope") or (notes[0].get("scope") if notes and isinstance(notes[0], dict) else None)
            if scope == "vfx":
                return "assetstudio-vfx/design"
            return "assetstudio-scene/direct-and-export"
        return None

    if tool == "provider_browser":
        if action in ("open", "snapshot", "act", "generate_web"):
            return "provider-browser-3d"
        return None

    return None


def _any_joint_hits(joints: Any) -> bool:
    # Checked joints arrive as a list of records; declarations as a name -> record mapping.
    rows = joints.values() if isinstance(joints, dict) else joints if isinstance(joints, list) else ()
    return any(isinstance(v, dict) and v.get("hits") for v in rows)


def record_lesson_from_mcp(
    store: Any,
    params: dict[str, Any] | None,
    *,
    client_name: str = "",
    activity_log: Any = None,
) -> dict[str, Any]:
    """Handle `studio_info(action='skill_lesson')`: validate fields and extract objective job evidence."""
    from . import skill_store

    p = dict(params or {})
    skill = str(p.get("skill") or "").strip()
    chapter = str(p.get("chapter") or "SKILL").strip()
    situation = str(p.get("situation") or "").strip()
    lesson = str(p.get("lesson") or "").strip()
    job_id = str(p.get("job_id") or "").strip() or None
    scope = str(p.get("scope") or "project").strip().lower()
    if scope not in ("project", "user"):
        raise Problem(422, f"scope must be 'project' or 'user', got {p.get('scope')!r}")
    return skill_store.add_lesson(
        store,
        skill=skill,
        chapter=chapter,
        situation=situation,
        lesson=lesson,
        job_id=job_id,
        scope=scope,
        author_kind="agent",
        author_name=client_name or "agent",
        activity_log=activity_log,
    )


def _extract_outcome_signals(
    tool: str,
    action: str,
    res: dict[str, Any],
) -> dict[str, Any]:
    """Pull objective outcome signals from a tool response for local `skill_outcomes` recording."""
    data = res.get("data") if isinstance(res.get("data"), dict) else {}
    signals: dict[str, Any] = {}
    if res.get("ok") is False:
        err = res.get("error") if isinstance(res.get("error"), dict) else {}
        code = str(err.get("code") or "").strip()
        if code:
            signals["error_codes"] = [code]
        return signals

    if tool == "model_3d":
        if action in ("asset_preview", "asset_status", "asset_deliver"):
            revs = data.get("revisions") or []
            if revs:
                signals["previews_used"] = len(revs)
                last_chk = (revs[-1].get("check") if isinstance(revs[-1], dict) else None) or {}
                views = ((last_chk.get("turnaround") or {}).get("views") or {})
                matches = [
                    float(v["match"])
                    for v in views.values()
                    if isinstance(v, dict) and isinstance(v.get("match"), (int, float))
                ]
                if matches:
                    signals["gate_scores"] = {"outlineMatch": round(sum(matches) / len(matches), 4)}
                rv = last_chk.get("review") or {}
                if isinstance(rv.get("shape"), (int, float)):
                    signals["review_score"] = float(rv["shape"])
            if action == "asset_deliver" or data.get("stage") == "completed":
                signals["delivered"] = True
                signals["finalize"] = True
            if data.get("accepted"):
                signals["user_accepted"] = True
        elif action == "concept_draft":
            st = data.get("state")
            if st == "approved":
                signals["delivered"] = True
                signals["user_accepted"] = True
                signals["finalize"] = True
            elif st == "declined":
                signals["delivered"] = False
                signals["user_accepted"] = False
                signals["finalize"] = True
        elif action == "build_game_asset":
            signals["delivered"] = True
            signals["finalize"] = True
    elif tool == "studio_info" and action == "review_status":
        dec = data.get("decision")
        if dec == "approve":
            signals["user_accepted"] = True
            signals["finalize"] = True
        elif dec == "reject":
            signals["user_accepted"] = False
            signals["finalize"] = True
    elif (tool, action) in (
        ("assets", "publish"),
        ("motion", "export_pack"),
        ("character_assembly", "bake"),
        ("ui", "export"),
        ("scene", "export_bundle"),
    ):
        signals["delivered"] = True
        signals["finalize"] = True
    return signals


class SkillDeliveryTracker:
    """Tracks which skill chapters and error recoveries have been inlined per job/session, and logs outcomes."""

    def __init__(self, store: Any = None) -> None:
        self._store = store
        self._lock = threading.Lock()
        self._delivered: dict[str, set[str]] = {}

    def _claim(self, scope_key: str, ref: str) -> bool:
        """Return True the first time `ref` is delivered in `scope_key`, False thereafter."""
        with self._lock:
            seen = self._delivered.setdefault(scope_key, set())
            if ref in seen:
                return False
            seen.add(ref)
            if len(self._delivered) > 500:
                oldest = next(iter(self._delivered))
                if oldest != scope_key:
                    self._delivered.pop(oldest, None)
            return True

    def attach(
        self,
        tool: str,
        action: str,
        res: Any,
        client_info: dict[str, Any] | None = None,
        *,
        ctx: dict[str, Any] | None = None,
    ) -> tuple[str | None, bool, str]:
        """Attach a `skill` field to `res` in place and record local per-job outcome data.

        Returns `(ref, was_inlined, scope_key)`.
        """
        try:
            return self._attach(tool, action, res, client_info, ctx=ctx)
        except Exception as exc:
            # A skill is advice. Preserve the tool result, but always surface the attachment failure to the caller.
            logging.getLogger("core_daemon").exception("skill attachment failed for %s.%s", tool, action)
            if isinstance(res, dict):
                res.pop("skill", None)
                warnings = res.setdefault("warnings", [])
                if isinstance(warnings, list):
                    warnings.append(f"skill attachment failed for {tool}.{action}: {type(exc).__name__}: {exc}")
            return None, False, "session:default"

    def _attach(
        self,
        tool: str,
        action: str,
        res: Any,
        client_info: dict[str, Any] | None = None,
        *,
        ctx: dict[str, Any] | None = None,
    ) -> tuple[str | None, bool, str]:
        from . import skill_store

        scope_key = extract_job_key(tool, action, res if isinstance(res, dict) else None, client_info)
        if not isinstance(res, dict):
            return None, False, scope_key

        signals = _extract_outcome_signals(tool, action, res)

        if res.get("ok") is False:
            err = res.get("error") if isinstance(res.get("error"), dict) else {}
            err_code = str(err.get("code") or "")
            message = str(err.get("message") or "")
            # The stable code says more than the HTTP status it came with.
            stable = str((err.get("details") or {}).get("code") or "")
            found = (extract_error_recovery(stable, message, store=self._store)
                     or extract_error_recovery(err_code, message, store=self._store))
            chapter = resolve_stage_chapter(tool, action, res, ctx=ctx)
            if self._store is not None and err_code:
                try:
                    skill_store.record_outcome(
                        self._store,
                        job_key=scope_key,
                        skill=(chapter or "unattributed").split("/")[0],
                        error_codes=[err_code],
                    )
                except Exception as exc:
                    warnings = res.setdefault("warnings", [])
                    if isinstance(warnings, list):
                        warnings.append(f"skill outcome recording failed: {type(exc).__name__}: {exc}")
            if not found:
                return None, False, scope_key
            ref, text = found
            inlined = self._claim(scope_key, ref)
            res["skill"] = {"name": ref, "inlined": True, "content": text} if inlined else {"name": ref, "inlined": False}
            return ref, inlined, scope_key

        ref = resolve_stage_chapter(tool, action, res, ctx=ctx)
        if not ref:
            if self._store is not None and signals:
                try:
                    skill_store.record_outcome(self._store, job_key=scope_key, skill="assetstudio-project-brief", **signals)
                except Exception as exc:
                    warnings = res.setdefault("warnings", [])
                    if isinstance(warnings, list):
                        warnings.append(f"skill outcome recording failed: {type(exc).__name__}: {exc}")
            return None, False, scope_key

        try:
            inlined = self._claim(scope_key, ref)
            layer = read_skill_layered(
                ref,
                store=self._store,
                include_lessons=inlined,
                record_lesson_delivery=inlined,
            )
        except Problem as exc:
            warnings = res.setdefault("warnings", [])
            if isinstance(warnings, list):
                warnings.append(f"skill {ref} failed to load: {exc}")
            return None, False, scope_key

        canon = layer["canonical"]
        if inlined:
            trimmed = trim_for_inline(layer["baseContent"], MAX_INLINE_LINES)
            lessons_md = skill_store.format_lessons_section(layer["lessons"], max_items=10) if layer["lessons"] else ""
            inline_text = (trimmed + "\n" + lessons_md) if lessons_md else trimmed
            res["skill"] = {
                "name": canon,
                "version": layer["version"],
                "inlined": True,
                "content": inline_text,
            }
        else:
            res["skill"] = {"name": canon, "inlined": False}

        if self._store is not None:
            try:
                skill_store.record_outcome(
                    self._store,
                    job_key=scope_key,
                    skill=layer["skill"],
                    skill_version=layer["version"],
                    override_used=layer["overrideUsed"],
                    chapters=[canon],
                    lesson_ids=layer["lessonIds"] if inlined else [],
                    **signals,
                )
            except Exception as exc:
                warnings = res.setdefault("warnings", [])
                if isinstance(warnings, list):
                    warnings.append(f"skill outcome recording failed: {type(exc).__name__}: {exc}")
        return canon, inlined, scope_key
