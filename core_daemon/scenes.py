"""Standalone unified scene persistence (3D models + motions + VFX + bone sockets + SFX audio)."""
from __future__ import annotations

import copy
from contextlib import closing
import json
import time
import uuid

from . import turn_work
from .presets import crypto as preset_crypto, store as preset_store
from .i18n import tr
from .store import Problem, Store


MAX_SCENE_JSON_BYTES = 16 * 1024 * 1024

# The scene contract: the field names of a stored scene and of every request that carries one (export, frame edit,
# auto-foley, compose, the scene workflow). Each value has one name; a name not listed here is refused, never ignored.
SCENE_FIELDS = frozenset({
    "name", "defaultName", "items", "actors", "audioClips", "audioCues", "customAssets", "selectedId",
    "fps", "durationFrames", "camera", "environment", "bindingModes", "audioLinks",
})
_ROW_FIELDS = frozenset({"id", "assetId", "name", "x", "y", "z", "rotation", "scale", "visible", "startFrame",
                         "durationFrames", "sound"})
# Starts an effect with an event of an actor. With `marker` that moment of the effect meets the event, else its start.
TRIGGER_FIELDS = frozenset({"actorId", "eventName", "marker", "frameOffset"})
# Lets an actor move an outside point of an effect: a bone, or `Root` for the actor itself. `offset` is metres along the
# axes of that bone, for a place that is no bone, such as the end of something it holds. Without it the point is the bone.
POINT_BINDING_FIELDS = frozenset({"point", "actorId", "boneName", "offset"})
ITEM_FIELDS = _ROW_FIELDS | {
    "category", "color", "tags", "intensity", "anchor", "socketBinding", "pointBindings", "triggerEvent", "quality", "enabled",
    "description", "vfx", "originPreset", "previewOnly", "previewWatermarked", "unavailable", "vfxProtected", "vfxWithheld",
}
ACTOR_FIELDS = _ROW_FIELDS | {
    "role", "clipIndex", "clipName", "speed", "loop", "events", "surface", "footstepWeight", "contactFrames",
}
# Clips planned by auto-foley go into a scene as they are, with where they came from.
AUDIO_FIELDS = frozenset({
    "id", "audioId", "name", "url", "startFrame", "durationSec", "volume", "muted", "category", "prompt", "waveform",
    "linkedTargetId", "linkedTargetName", "reason", "timing", "engine", "soundClass", "material", "weight", "filled", "unfilledReason",
})
_ROWS = {"items": ITEM_FIELDS, "actors": ACTOR_FIELDS, "audioClips": AUDIO_FIELDS}


def check_fields(value: dict, allowed: frozenset[str] | set[str], where: str) -> None:
    """Refuse the names the contract does not list, and say which names it does."""
    unknown = sorted(str(key) for key in value if key not in allowed)
    if unknown:
        raise Problem(
            422,
            tr("{where} 有不认识的字段：{fields}。可用字段：{allowed}。", where=where, fields=", ".join(unknown),
               allowed=", ".join(sorted(allowed))),
            code="UNKNOWN_FIELD",
            extra={"where": where, "fields": unknown},
        )


def check_scene_fields(scene: dict, *, extra: frozenset[str] | set[str] = frozenset(), row_extra: frozenset[str] | set[str] = frozenset(),
                       where: str = "scene") -> None:
    """`check_fields` for a scene and its rows. `extra`: the request's own fields beside the scene's."""
    check_fields(scene, SCENE_FIELDS | extra, where)
    for key, allowed in _ROWS.items():
        rows = scene.get(key)
        for index, row in enumerate(rows if isinstance(rows, list) else []):
            if isinstance(row, dict):
                check_fields(row, allowed | row_extra, f"{key}[{index}]")


ACTOR_ROLES = ("character", "prop", "environment")
AUDIO_CATEGORIES = ("sfx", "ambient", "voice")
_ROW_TEXT = {"items": ("id", "assetId"), "actors": ("assetId",), "audioClips": ("audioId", "url")}
_ROW_ENUM = {"actors": ("role", ACTOR_ROLES), "audioClips": ("category", AUDIO_CATEGORIES)}


def check_scene_rows(scene: dict) -> None:
    """What the app needs to open a scene again (src/commandBus.ts): the identity of every row and its fixed choices.
    Checked when a scene is saved, so that a scene that saves also opens."""
    for key in _ROWS:
        rows = scene.get(key)
        if rows is None:
            continue
        if not isinstance(rows, list):
            raise Problem(422, tr("{where} 需要是列表。", where=key), code="INVALID_SCENE")
        seen: set[str] = set()
        for index, row in enumerate(rows):
            where = f"{key}[{index}]"
            if not isinstance(row, dict):
                raise Problem(422, tr("{where} 需要是对象。", where=where), code="INVALID_SCENE")
            for field in _ROW_TEXT[key]:
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise Problem(422, tr("{where} 缺少 {field}。", where=where, field=field), code="INVALID_SCENE")
            field, allowed = _ROW_ENUM.get(key, ("", ()))
            if field and row.get(field) not in allowed:
                raise Problem(422, tr("{where} 的 {field} 需要是 {allowed} 之一。", where=where, field=field,
                                      allowed=" / ".join(allowed)), code="INVALID_SCENE")
            ident = row.get("id")
            if ident in seen:
                raise Problem(422, tr("{where} 的 id 重复：{id}。", where=where, id=ident), code="INVALID_SCENE")
            if ident is not None:
                seen.add(ident)
            if key == "items" and row.get("pointBindings") is not None:
                check_point_rows(row["pointBindings"], f"{where}.pointBindings")


def check_point_rows(rows, where: str) -> None:
    """The shape of the bindings of an effect's outside points. Which points and actors there are is checked with the scene."""
    if not isinstance(rows, list):
        raise Problem(422, tr("{where} 需要是列表。", where=where), code="INVALID_SCENE")
    seen: set[str] = set()
    for index, row in enumerate(rows):
        at = f"{where}[{index}]"
        if not isinstance(row, dict):
            raise Problem(422, tr("{where} 需要是对象。", where=at), code="INVALID_SCENE")
        check_fields(row, POINT_BINDING_FIELDS, at)
        for field in ("point", "actorId", "boneName"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise Problem(422, tr("{where} 缺少 {field}。", where=at, field=field), code="INVALID_SCENE")
        if row["point"] in seen:
            raise Problem(422, tr("{where} 重复绑定了外部点 {point}。", where=at, point=row["point"]), code="INVALID_SCENE")
        seen.add(row["point"])
        offset = row.get("offset")
        if offset is not None and (not isinstance(offset, list) or len(offset) != 3
                                   or any(type(v) not in (int, float) or not -100 <= v <= 100 for v in offset)):
            raise Problem(422, tr("{where} 的 offset 需要三个 -100 到 100 之间的数，单位是米。", where=at), code="INVALID_SCENE")


def bake_item(item: dict) -> dict:
    """A scene item keeps its design in `vfx`; an item to package or export keeps it in `graph`, without its place in
    the scene. This is the only place that turns one into the other. A missing design stays missing: the check of the
    item names it."""
    from .vfx.item import ORIGIN, SOURCE

    return {**{key: item[key] for key in (*SOURCE, *ORIGIN) if key in item}, "graph": item.get("vfx")}


def _item_paid_origin(item: dict) -> str | None:
    if not isinstance(item, dict):
        return None
    prot = item.get("vfxProtected")
    if isinstance(prot, dict) and prot.get("originPreset"):
        return str(prot["originPreset"])
    origin = item.get("originPreset")
    if isinstance(origin, str) and origin.strip():
        return origin.strip()
    aid = str(item.get("assetId") or "").strip()
    if aid.startswith("vfx.") and preset_store.is_paid_preset(aid):
        return aid
    return None


def seal_design(graph: dict, origin: str, ident: str) -> dict:
    """The design of a paid preset, or one made from it, as it may lie on disk: `vfxProtected`. Asks the cloud for the
    account's leave. `ident` is what the envelope belongs to; it opens for nothing else."""
    raw = json.dumps(graph, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    blob, versions = preset_store.seal_derivative([origin], raw, ident)
    return {"originPreset": origin, "originVersions": versions, "blob": preset_crypto.b64u(blob)}


def open_design(protected: dict, origin: str, ident: str) -> dict:
    """The design of such an envelope, or the reason why this account cannot open it now."""
    versions = protected.get("originVersions") if isinstance(protected.get("originVersions"), dict) else {}
    raw = preset_store.open_derivative([origin], versions, preset_crypto.unb64u(str(protected["blob"])), ident)
    return json.loads(raw.decode("utf-8"))


def _protect_scene_for_storage(scene: dict) -> dict:
    """Encrypt the VFX design graph of any paid cloud VFX preset in the scene so no clear copy stays on disk."""
    items = scene.get("items")
    if not isinstance(items, list) or not items:
        return scene
    out = copy.deepcopy(scene)
    for idx, item in enumerate(out.get("items") or []):
        if not isinstance(item, dict):
            continue
        origin = _item_paid_origin(item)
        if not origin:
            continue
        item["originPreset"] = origin
        graph = item.get("vfx")
        if isinstance(graph, dict):
            item["vfxProtected"] = seal_design(graph, origin, f"scene-vfx:{item.get('id') or f'vfx-{idx}'}")
            item.pop("vfx", None)
            item.pop("unavailable", None)
    return out


def _is_sealed(item) -> bool:
    return isinstance(item, dict) and isinstance(item.get("vfxProtected"), dict) and bool(item["vfxProtected"].get("blob"))


def _unseal(item: dict, index: int) -> None:
    """Puts the design of a sealed effect back into the item, or raises why this account cannot open it now."""
    prot = item["vfxProtected"]
    origin = str(prot.get("originPreset") or item.get("originPreset") or "")
    item["originPreset"] = origin
    item["vfx"] = open_design(prot, origin, f"scene-vfx:{item.get('id') or f'vfx-{index}'}")
    item.pop("unavailable", None)
    item.pop("vfxProtected", None)


def unseal_items(items) -> None:
    """Gives the sealed effects among `items` their design back. Raises when the account cannot open one now."""
    for index, item in enumerate(items or ()):
        if _is_sealed(item):
            _unseal(item, index)


def _unprotect_scene_for_load(scene: dict) -> dict:
    """Decrypt protected VFX items in memory via live grants; unavailable items get a placeholder record rather than
    breaking the scene."""
    items = scene.get("items")
    if not isinstance(items, list) or not items:
        return scene
    for idx, item in enumerate(items):
        if not _is_sealed(item):
            continue
        try:
            _unseal(item, idx)
        except Problem as exc:
            item["vfx"] = None
            item["unavailable"] = {
                "code": exc.code or "CLOUD_ERROR",
                "detail": str(exc),
                "assetId": item["originPreset"],
                **exc.extra,
            }
    return scene


def open_effects(items: list[dict]) -> list[str]:
    """Gives every effect of a scene its design, for what cannot do without one. An effect that could not be opened earlier,
    or was placed as a preview, is asked for again: the account may have it by now. When some cannot be opened, the error
    names them. Returns what a person has to know about the designs that were put in."""
    from . import vfx_library

    closed: list[tuple[str, Problem]] = []
    replaced: list[str] = []
    for index, item in enumerate(items):
        name = str(item.get("name") or item.get("id"))
        try:
            if item.get("previewOnly") or item.get("previewWatermarked"):
                if not item.get("originPreset"):
                    raise Problem(402, tr("请先解锁正式特效"), code="NOT_ENTITLED")
                shown = item.get("vfx")
                vfx_library.fill(item)
                if shown is not None and shown != item["vfx"]:
                    replaced.append(name)
            elif item.get("vfx") is not None:
                continue
            elif item.get(WITHHELD):
                raise _withheld(item)
            elif not item.get("originPreset"):
                continue  # nothing to fetch; the check of the effect says what is missing
            elif _is_sealed(item):
                _unseal(item, index)
            else:
                vfx_library.fill(item)
        except Problem as exc:
            closed.append((name, exc))
    if closed:
        raise vfx_library.closed(closed)
    return [replaced_previews(replaced)] if replaced else []


def replaced_previews(names: list[str]) -> str:
    return tr("这些特效放进场景时只是预览，现在换成了正式方案，在预览上做的修改不在里面：{names}。", names="、".join(names))


WITHHELD = "vfxWithheld"
# The design of an effect with everything that says where it came from.
_DESIGN_FIELDS = ("vfx", "vfxProtected", "originPreset", "previewOnly", "previewWatermarked")


def refuse_origin(patch) -> None:
    """A change of a placed effect that comes from an agent or a script cannot say where its design came from: with another
    answer a paid design would count as the person's own, and be shown, saved and exported as that."""
    named = [key for key in (*_DESIGN_FIELDS, WITHHELD) if key != "vfx" and isinstance(patch, dict) and key in patch]
    if named:
        raise Problem(422, tr("特效的来源不能修改：{fields}", fields=", ".join(named)), code="VFX_ORIGIN")


def put_back_withheld(scene: dict, saved: dict) -> dict:
    """`scene` as an agent sends it, with the designs it was not shown (`vfxWithheld`) from `saved`, the scene it read them
    in: an effect keeps its id. One that is not in there keeps its mark, and is refused (`refuse_withheld`, `open_effects`)."""
    items = scene.get("items")
    if not isinstance(items, list) or not isinstance(saved.get("items"), list):
        return scene
    known = {row.get("id"): row for row in saved["items"] if isinstance(row, dict) and (row.get("vfx") is not None or _is_sealed(row))}

    def whole(item):
        found = known.get(item.get("id")) if isinstance(item, dict) and item.get(WITHHELD) and item.get("vfx") is None else None
        if found is None:
            return item
        return {**{key: value for key, value in item.items() if key not in (WITHHELD, *_DESIGN_FIELDS)},
                **{key: found[key] for key in _DESIGN_FIELDS if key in found}}

    return {**scene, "items": [whole(item) for item in items]}


def _withheld(item: dict) -> Problem:
    # It may differ from the design of the preset, so that one cannot stand in for it.
    return Problem(422, tr("付费特效的方案不会交给 Agent，这份场景数据里 id 为 {id} 的特效没有方案。方案只能放回读出它的那个场景里 id 相同的特效：请用那个场景的 scene_id 和原来的 id 保存和导出，或者在应用里打开原来的场景操作",
                           id=item.get("id")), code="VFX_WITHHELD")


def refuse_withheld(items) -> None:
    """An error that names the effects whose design an agent was not shown and that is not here either."""
    from . import vfx_library

    rows = [item for item in items or () if item.get(WITHHELD) and item.get("vfx") is None]
    if rows:
        raise vfx_library.closed([(str(item.get("name") or item.get("id")), _withheld(item)) for item in rows])


def called_from_mcp() -> bool:
    """True inside an MCP tool call, whoever started it (an external agent or the one the app launches). The MCP
    handlers mark the context (`mcp`); the app's own HTTP routes never do."""
    from .mcp_compact import MCP_CLIENT_INFO

    return MCP_CLIENT_INFO.get().get("mcp") is True


def redact_paid_vfx(value):
    """A copy of `value` (a scene, an item, a result that carries items or source assets) without the design of any
    paid preset: wherever an object carries an `originPreset` (or is a source asset of one) its `vfx` is dropped and
    `vfxWithheld: true` says so; a sealed envelope (`vfxProtected`) is dropped too. Designs the caller made itself and
    free presets have no `originPreset` and stay as they are. This is what an agent is shown (docs/PRESET_DELIVERY.md,
    paid presets never reach MCP results or the jobs table)."""
    paid: set[str] = set()

    def collect(node) -> None:
        if isinstance(node, dict):
            origin = node.get("originPreset")
            if isinstance(origin, str) and origin.strip():
                paid.add(origin.strip())
            prot = node.get("vfxProtected")
            if isinstance(prot, dict) and prot.get("originPreset"):
                paid.add(str(prot["originPreset"]))
            for child in node.values():
                collect(child)
        elif isinstance(node, list):
            for child in node:
                collect(child)

    def clean(node):
        if isinstance(node, list):
            return [clean(child) for child in node]
        if not isinstance(node, dict):
            return node
        out = {key: clean(child) for key, child in node.items()}
        prot = out.get("vfxProtected")
        origin = out.get("originPreset") or (prot.get("originPreset") if isinstance(prot, dict) else None)
        is_source = out.get("id") in paid or out.get("assetId") in paid
        if isinstance(prot, dict):
            out.pop("vfxProtected", None)
            if origin:
                out["originPreset"] = origin
            out[WITHHELD] = True
        if (origin or is_source) and "vfx" in out and out["vfx"] is not None:
            out.pop("vfx", None)
            out[WITHHELD] = True
        return out

    collect(value)
    return clean(value) if paid else value


def reference_only(scene: dict) -> dict:
    """A scene whose paid items are references (the preset id in `originPreset`, no design, no marker): what an MCP
    caller's `scene.load` hands the app, which fetches each design with its own session."""
    out = copy.deepcopy(scene)
    for item in out.get("items") or []:
        if isinstance(item, dict):
            item.pop(WITHHELD, None)
    return out


def _ensure_schema(db) -> None:
    db.execute("""
        CREATE TABLE IF NOT EXISTS unified_scenes (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            actor_count INTEGER NOT NULL DEFAULT 0,
            vfx_count INTEGER NOT NULL DEFAULT 0,
            audio_count INTEGER NOT NULL DEFAULT 0,
            scene_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
    """)


def _summary_row(row) -> dict:
    return {
        "id": row["id"],
        "name": row["name"],
        "description": row["description"],
        "actorCount": row["actor_count"],
        "vfxCount": row["vfx_count"],
        "audioCount": row["audio_count"],
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
    }


def list_scenes(store: Store, *, project: str | None = None) -> list[dict]:
    from . import projects

    with closing(store.connect()) as db:
        _ensure_schema(db)
        rows = db.execute(
            """
            SELECT id, name, description, actor_count, vfx_count, audio_count, created_at, updated_at
            FROM unified_scenes
            ORDER BY updated_at DESC
            LIMIT 200
            """
        ).fetchall()
    return projects.filter_items(store, "scene", [_summary_row(r) for r in rows], project=project)


def _row(store: Store, scene_id: str):
    with closing(store.connect()) as db:
        _ensure_schema(db)
        return db.execute("SELECT * FROM unified_scenes WHERE id = ?", (scene_id,)).fetchone()


def get_scene(store: Store, scene_id: str, *, reveal: bool = False) -> dict:
    """A saved scene. The interface (and daemon code whose result never goes to an agent: `reveal=True`) gets the
    designs of paid presets unsealed with the live grants; every MCP caller, app-started or external, gets the scene
    with those designs withheld (`vfxWithheld`), and nothing is decrypted for it."""
    row = _row(store, scene_id)
    if row is None:
        raise Problem(404, tr("找不到指定的已保存场景"))
    out = _summary_row(row)
    stored = json.loads(row["scene_json"])
    out["scene"] = redact_paid_vfx(stored) if (called_from_mcp() and not reveal) else _unprotect_scene_for_load(stored)
    return out


def stored_scene_json(scene: dict) -> str:
    """The JSON a scene is written to disk as, wherever it is written: designs of paid presets are sealed first."""
    return json.dumps(_protect_scene_for_storage(scene), ensure_ascii=False, separators=(",", ":"))


def save_scene(
    store: Store,
    *,
    name: str,
    scene: dict,
    scene_id: str | None = None,
    description: str = "",
) -> dict:
    clean_name = (name or "").strip()[:80]
    if not clean_name:
        raise Problem(422, tr("请填写场景名称"))
    if not isinstance(scene, dict):
        raise Problem(422, tr("场景数据必须为对象"))
    check_scene_fields(scene)
    check_scene_rows(scene)
    ident = (scene_id or "").strip() or f"scene-{uuid.uuid4().hex[:10]}"
    if existing := _row(store, ident):
        scene = put_back_withheld(scene, json.loads(existing["scene_json"]))
    refuse_withheld(scene.get("items"))
    encoded = stored_scene_json(scene)
    if len(encoded.encode("utf-8")) > MAX_SCENE_JSON_BYTES:
        raise Problem(413, tr("场景数据超过 16 MiB 上限"))
    actors = scene.get("actors") if isinstance(scene.get("actors"), list) else []
    items = scene.get("items") if isinstance(scene.get("items"), list) else []
    audio = scene.get("audioClips") if isinstance(scene.get("audioClips"), list) else []
    now = time.time()
    with closing(store.connect()) as db:
        created_at = existing["created_at"] if existing else now
        db.execute(
            """
            INSERT OR REPLACE INTO unified_scenes
            (id, name, description, actor_count, vfx_count, audio_count, scene_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ident,
                clean_name,
                (description or "").strip()[:300],
                len(actors),
                len(items),
                len(audio),
                encoded,
                created_at,
                now,
            ),
        )
        db.commit()
    if existing is None:
        from . import projects
        projects.record_item(store, "scene", ident)
    else:
        turn_work.note(store, "scene", ident)
    return get_scene(store, ident)


def delete_scene(store: Store, scene_id: str) -> dict:
    with closing(store.connect()) as db:
        _ensure_schema(db)
        cur = db.execute("DELETE FROM unified_scenes WHERE id = ?", (scene_id,))
        db.commit()
    if cur.rowcount == 0:
        raise Problem(404, tr("找不到指定的已保存场景"))
    from . import projects
    projects.remove_item(store, "scene", scene_id)
    return {"ok": True, "id": scene_id}
