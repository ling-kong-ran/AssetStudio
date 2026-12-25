"""Finished VFX presets: the family `vfx` of the preset store (docs/PRESET_DELIVERY.md).

A preset is its design and nothing else. The payload of the asset is that design as the product stores it:

    payload.json   the design, when it has no pictures
    payload.zip    design.json plus textures/<name>.png (the entry in `textures` has no `url` in design.json)

`meta` carries what the program needs without downloading the payload: category, tags, main colour, phases, markers and
outside points. Names and descriptions are the asset's `i18n`.

`pack_payload`, `parse_payload`, `meta_of` and `check_design` are shared by the content pack scripts and the client.
`design()` fetches one through the preset store (decrypted in memory, never written to disk as a preset). Once a design is
placed in a scene it is the user's own scene data.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import zipfile
from typing import Any

from .i18n import tr
from .presets import library, store as preset_store
from .store import Problem
from .vfx import item, schema
from .vfx.compile import compile_design
from .vfx.images import DATA_URL

FAMILY = "vfx"
DESIGN = "design.json"
MAX_PAYLOAD = 24 << 20  # of an effect out of the catalog, unpacked in memory; it comes from outside
META_KEYS = ("category", "tags", "color", "phases", "markers", "points")
# Optional: an effect that is an official drop ("官方上新") carries the same `drop` block as a model or a motion.
DROP_KEYS = ("badge", "version", "author")
CATEGORIES = ("战斗特效", "环境特效", "交互特效")  # i18n-ignore: stored content values, shown through tc()


# ---------------------------------------------------------------------------------------------- payload format
def pack_payload(graph: dict[str, Any]) -> tuple[bytes, str]:
    """(bytes, extension) of the payload for a design: JSON when it has no pictures, else a zip of design.json and
    one PNG per texture. The design given carries its pictures as data URLs, as everywhere in the product."""
    graph = copy.deepcopy(graph)
    pictures: dict[str, bytes] = {}
    for name, entry in (graph.get("textures") or {}).items():
        pictures[f"textures/{name}.png"] = base64.b64decode(entry.pop("url").removeprefix(DATA_URL), validate=True)
    body = json.dumps(graph, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if not pictures:
        return body, "json"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as packed:
        packed.writestr(zipfile.ZipInfo(DESIGN, date_time=(2020, 1, 1, 0, 0, 0)), body)
        for name, data in sorted(pictures.items()):
            packed.writestr(zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0)), data)
    return out.getvalue(), "zip"


def parse_payload(data: bytes) -> dict[str, Any]:
    """The design of a payload with its pictures inlined as data URLs, checked. Raises ValueError."""
    try:
        if data[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(data)) as packed:
                names = packed.namelist()
                if sum(i.file_size for i in packed.infolist()) > MAX_PAYLOAD or DESIGN not in names:
                    raise ValueError("特效包无效")
                graph = json.loads(packed.read(DESIGN).decode("utf-8"))
                for key, entry in (graph.get("textures") or {}).items():
                    name = f"textures/{key}.png"
                    if name not in names:
                        raise ValueError(f"特效包缺少贴图 {name}")
                    entry["url"] = DATA_URL + base64.b64encode(packed.read(name)).decode("ascii")
        else:
            if len(data) > MAX_PAYLOAD:
                raise ValueError("特效包无效")
            graph = json.loads(data.decode("utf-8"))
    except (zipfile.BadZipFile, KeyError, UnicodeError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError("特效包无效") from exc
    return schema.validate(graph)


# ------------------------------------------------------------------------------------------------ what a design is
def check_design(graph: dict[str, Any]) -> None:
    """Raise ValueError unless this design can ship: it follows the format and compiles."""
    compile_design(schema.validate(graph))


def check_drop(drop: Any) -> dict[str, str]:
    """The `drop` block of an official drop: {badge, version, author}, short texts. Raises ValueError."""
    if not isinstance(drop, dict) or set(drop) != set(DROP_KEYS):
        raise ValueError(f"drop needs exactly {list(DROP_KEYS)}")
    for key in DROP_KEYS:
        if not isinstance(drop[key], str) or not 0 < len(drop[key].strip()) <= 40:
            raise ValueError(f"drop.{key} must be a short text (1 to 40 characters)")
    return {key: drop[key].strip() for key in DROP_KEYS}


def meta_of(graph: dict[str, Any], *, category: str, tags: list[str], drop: dict[str, Any] | None = None) -> dict[str, Any]:
    """The `meta` of an asset: the facts that come from the design, and how the library files it."""
    meta = {"category": category, "tags": list(tags), **item.facts(graph)}
    if drop is not None:
        meta["drop"] = check_drop(drop)
    return meta


# ------------------------------------------------------------------------------------------------ the client side
def own_fields(entry: dict[str, Any]) -> dict[str, Any]:
    """What only an effect has in the list of finished assets (presets/library.py)."""
    return library.fields(entry, "color", "category", "phases", "markers", "points")


def design(preset_id: str) -> dict[str, Any]:
    """The preset ready to place in a scene: {preset, graph}. The design is fetched through the preset store, which
    checks the session, the licence and the entitlement, downloads it when needed and decrypts it in memory. The caller
    owns the result: a placed preset is the user's scene data, like an imported model."""
    row = library.get(f"{FAMILY}.{preset_id}")
    data = preset_store.open(row["assetId"])
    try:
        graph = parse_payload(data)
    except ValueError:
        raise Problem(502, tr("预设文件校验失败，已删除本地缓存，请重新下载"), code="INTEGRITY_FAILED",
                      extra={"assetId": row["assetId"]}) from None
    return {"preset": row, "graph": graph}


def preview_design(preset_id: str) -> dict[str, Any]:
    """Read-only 3D viewport preview of a VFX preset. Uses the entitled design when available (`previewOnly: False`);
    otherwise fetches the preview payload in memory through a short-lived signed cloud link and marks
    `previewOnly: True` so export/save remains gated."""
    try:
        found = design(preset_id)
        return {**found, "previewOnly": False}
    except Problem as exc:
        if exc.code not in ("AUTH_REQUIRED", "NOT_ENTITLED", "LICENCE_EXPIRED"):
            raise
    row = library.find(f"{FAMILY}.{preset_id}")
    if row is None:
        raise Problem(404, tr("没有这个预设：{asset_id}", asset_id=f"{FAMILY}.{preset_id}"), code="PRESET_NOT_FOUND")
    data = preset_store.open_preview(row["assetId"])
    try:
        graph = parse_payload(data)
    except ValueError:
        raise Problem(502, tr("预览素材无效"), code="INTEGRITY_FAILED", extra={"assetId": row["assetId"]}) from None
    return {"preset": row, "graph": graph, "previewOnly": True}


def paid_origin(asset_id: str) -> str | None:
    """`asset_id` when it is a paid preset this account may use now, None for a free one: what is made from that is the
    user's own. Raises what a use of the preset would raise."""
    return asset_id if preset_store.is_paid_tier(library.check(asset_id)["tier"]) else None


PRESET_FIELDS = ("name", "color", "category", "tags", "description")


def unavailable(ref: str, exc: Problem) -> dict[str, Any]:
    """What a scene item keeps when the preset it names cannot be opened now: the record `scenes.py` puts on an item
    whose protected design cannot be unlocked on load ({code, detail, assetId} plus the store's own data, such as
    `subscriptionLapsed`), so the workshop marks it the same way ("needs internet", "needs login", "needs a commercial
    licence")."""
    slug = ref.removeprefix(FAMILY + ".")
    return {"code": exc.code or "CLOUD_ERROR", "detail": str(exc), "assetId": f"{FAMILY}.{slug}", **exc.extra}


def closed(effects: list[tuple[str, Problem]]) -> Problem:
    """The preset store's own error for effects that cannot be opened now, [(name, error)], with their names."""
    first, reasons = effects[0][1], {}
    for name, exc in effects:
        reasons.setdefault(str(exc), []).append(name)
    return Problem(first.status, " ".join(tr("特效 {names} 现在打不开：{reason}。处理好后再试，或者先去掉它。", names="、".join(names), reason=reason)
                                          for reason, names in reasons.items()),
                   code=first.code, extra={**first.extra, "effects": [{"name": name, "code": exc.code, "reason": str(exc)} for name, exc in effects]})


def fill(scene_item: dict[str, Any]) -> None:
    """Puts the design of the preset a scene item names (`originPreset`) into it, as if it had been opened when it was
    placed. Raises what the preset store raises."""
    found = design(scene_item["originPreset"].removeprefix(FAMILY + "."))
    preset = found["preset"]
    scene_item["vfx"] = found["graph"]
    # Placed while the catalogue could not be read, it does not know these yet.
    for key in ("color", "category"):
        if not scene_item.get(key):
            scene_item[key] = preset[key]
    if not preset_store.is_paid_tier(preset.get("tier")):
        scene_item.pop("originPreset")
    for key in ("unavailable", "previewOnly", "previewWatermarked", "vfxProtected"):
        scene_item.pop(key, None)


def place_command(ref: str, *, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> dict[str, Any]:
    """The `item.add` command that places a preset the caller named by id. A free preset travels with its design. A paid
    one is a reference only (`originPreset` and the display fields, no design): commands go to agents and into the jobs
    table, and a paid design never does; the app fetches the design with its own session when it runs the command.
    Whatever the preset store raises (AUTH_REQUIRED, NOT_ENTITLED, ONLINE_REQUIRED, OFFLINE_NOT_CACHED, ...) is raised
    as it is: a preset someone asked for by name is never replaced by something else."""
    slug = ref.removeprefix(FAMILY + ".")
    row = library.check(f"{FAMILY}.{slug}")
    fields = {k: row[k] for k in PRESET_FIELDS}
    if preset_store.is_paid_tier(row.get("tier")):
        return {"type": "item.add", "assetId": row["assetId"], "originPreset": row["assetId"], "preset": fields,
                "x": x, "y": y, "z": z}
    found = design(slug)
    return {"type": "item.add", "assetId": row["assetId"], "vfx": found["graph"], "preset": fields, "x": x, "y": y, "z": z}
