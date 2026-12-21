"""Finished VFX presets: cloud presets of the family `vfx` (docs/PRESET_DELIVERY.md).

A preset is its layered design and nothing else. The payload of the asset is that design as the product stores it:

    payload.json   the design (a graph with `design` and `layers`), for a design without pictures
    payload.zip    design.json plus textures/<layer id>.png, for a design with mask or texture pictures
                   (the layer's `texture` has no `url` in design.json; the picture is the file)

`meta` carries what the program needs without downloading the payload: kind, color, category, tags, loop, frames,
event and the gas volumes the design draws. Names and descriptions are the asset's `i18n`.

This module has three halves. `pack_payload`, `parse_payload`, `facts` and `check_design` are shared by the content
pack scripts and the client. `presets()`, `design()` and `describe()` are the client side: they list the catalogue with
what each preset is for this account and fetch one design through preset_store (decrypted in memory, never written to
disk as a preset). Once a design is placed in a scene it is the user's own scene data.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import re
import zipfile
from typing import Any

from . import preset_store, vfx_design, vfx_volume
from .i18n import display_tags, tr
from .store import Problem

FAMILY = "vfx"
DESIGN = "design.json"
MAX_PAYLOAD = 24 << 20
_LAYER_ID = re.compile(r"[A-Za-z0-9_-]{1,40}")
_PNG_URL = "data:image/png;base64,"
META_KEYS = ("kind", "color", "category", "tags", "loop", "frames", "event", "volumes")
# Optional: an effect that is an official drop ("官方上新") carries the same `drop` block as a model or a motion.
DROP_KEYS = ("badge", "version", "author")
CATEGORIES = ("战斗特效", "环境特效", "交互特效")  # i18n-ignore: stored content values, shown through tc()


# ---------------------------------------------------------------------------------------------- payload format
def _texture_file(layer_id: str) -> str:
    if not _LAYER_ID.fullmatch(str(layer_id)):
        raise ValueError(f"图层编号不能用作贴图文件名：{str(layer_id)[:40]}")
    return f"textures/{layer_id}.png"


def pack_payload(graph: dict[str, Any]) -> tuple[bytes, str]:
    """(bytes, extension) of the payload for a design: JSON when it has no pictures, else a zip of design.json and
    one PNG per textured layer. The design given may carry its pictures as data URLs (the workshop's form)."""
    graph = copy.deepcopy(graph)
    pictures: dict[str, bytes] = {}
    for layer in graph.get("layers", []):
        texture = layer.get("texture")
        if not isinstance(texture, dict) or "url" not in texture:
            continue
        url = texture.pop("url")
        if not isinstance(url, str) or not url.startswith(_PNG_URL):
            raise ValueError("贴图需要内嵌 PNG")
        pictures[_texture_file(layer["id"])] = base64.b64decode(url[len(_PNG_URL):], validate=True)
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
    """The design of a payload with its pictures inlined as data URLs, ready for the workshop and the exports."""
    if data[:2] == b"PK":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as packed:
                names = packed.namelist()
                if sum(i.file_size for i in packed.infolist()) > MAX_PAYLOAD or DESIGN not in names:
                    raise ValueError("特效包无效")
                graph = json.loads(packed.read(DESIGN).decode("utf-8"))
                for layer in graph["layers"]:
                    texture = layer.get("texture")
                    if isinstance(texture, dict) and "url" not in texture:
                        name = _texture_file(layer["id"])
                        if name not in names:
                            raise ValueError(f"特效包缺少贴图 {name}")
                        texture["url"] = _PNG_URL + base64.b64encode(packed.read(name)).decode("ascii")
        except (zipfile.BadZipFile, KeyError, UnicodeError, TypeError) as exc:
            raise ValueError("特效包无效") from exc
    else:
        if len(data) > MAX_PAYLOAD:
            raise ValueError("特效包无效")
        try:
            graph = json.loads(data.decode("utf-8"))
        except (UnicodeError, ValueError) as exc:
            raise ValueError("特效包无效") from exc
    if not isinstance(graph, dict) or not isinstance(graph.get("design"), dict) or not isinstance(graph.get("layers"), list):
        raise ValueError("特效包里不是分层设计")
    return graph


# ------------------------------------------------------------------------------------------------ what a design is
def facts(graph: dict[str, Any]) -> dict[str, Any]:
    """What the catalogue says about a design without opening it: loop or one-shot, length, the hit frame, and the
    gas volumes it draws (the layer's own choice, else the basic one for its kind)."""
    design = graph["design"]
    volumes = sorted({
        vfx_volume.kind(layer) for layer in graph["layers"] if layer["visible"] and vfx_volume.volume_layer(layer)
    })
    return {"loop": design["loop"], "frames": design["frames"], "event": design.get("event"), "volumes": volumes}


def check_design(graph: dict[str, Any], pack_volumes: dict[str, Any] | None = None) -> None:
    """Raise ValueError unless this design can ship: it passes the product's design check (types, ranges, at most 192
    instances), every layer that is drawn draws something at some frame (the design review's `missing`), and every gas
    it names exists, either bundled or among `pack_volumes` (name -> manifest entry of the content pack's volumes)."""
    from . import vfx_raster

    known = {**vfx_volume.bundled(), **(pack_volumes or {})}
    for layer in graph.get("layers", []):
        name = layer.get("volume")
        if name is not None and name not in known:
            raise ValueError(f"图层 {layer.get('id')} 用到的体积数据 {str(name)[:40]} 不存在（既不是基础体积，也不在内容包里）")
    with vfx_volume.provisional({k: v for k, v in (pack_volumes or {}).items() if k not in vfx_volume.bundled()}):
        try:
            vfx_design.validate(copy.deepcopy(graph))
        except Problem as exc:
            raise ValueError(str(exc)) from exc
        missing = vfx_raster.review(graph)["missing"]
    if missing:
        raise ValueError("这些图层从不绘制出任何东西：" + "、".join(missing))
    for name in facts(graph)["volumes"]:
        if name not in known:
            raise ValueError(f"体积数据 {name} 不存在")


def check_drop(drop: Any) -> dict[str, str]:
    """The `drop` block of an official drop: {badge, version, author}, short texts. Raises ValueError."""
    if not isinstance(drop, dict) or set(drop) != set(DROP_KEYS):
        raise ValueError(f"drop needs exactly {list(DROP_KEYS)}")
    for key in DROP_KEYS:
        if not isinstance(drop[key], str) or not 0 < len(drop[key].strip()) <= 40:
            raise ValueError(f"drop.{key} must be a short text (1 to 40 characters)")
    return {key: drop[key].strip() for key in DROP_KEYS}


def meta_of(graph: dict[str, Any], *, kind: str, color: str, category: str, tags: list[str],
            drop: dict[str, Any] | None = None) -> dict[str, Any]:
    """The `meta` of an asset: the facts that come from the design, and the fields the scene item needs."""
    meta = {"kind": kind, "color": color, "category": category, "tags": list(tags), **facts(graph)}
    if drop is not None:
        meta["drop"] = check_drop(drop)
    return meta


# ------------------------------------------------------------------------------------------------ the client side
def _zh(entry: dict[str, Any]) -> dict[str, Any]:
    return (entry.get("i18n") or {}).get("zh-CN") or {}


def describe(entry: dict[str, Any]) -> dict[str, Any]:
    """A catalogue entry as a library row. `name` and `description` are the canonical Chinese texts stored on the
    scene item; `i18n` carries the per-language display text. `state` is what the preset store says (ready, download,
    downloading, locked, offline), or login when nobody is signed in."""
    meta = entry.get("meta") or {}
    price = int(entry.get("price") or 0)
    return {
        "id": entry["slug"],
        "assetId": entry["id"],
        "name": str(_zh(entry).get("name") or entry["slug"]),
        "description": str(_zh(entry).get("description") or ""),
        "i18n": entry.get("i18n") or {},
        "kind": meta.get("kind"),
        "color": meta.get("color") or "#ffffff",
        "category": meta.get("category"),
        "tags": list(meta.get("tags") or []),
        "tagLabels": display_tags(entry.get("i18n"), list(meta.get("tags") or [])),
        "loop": bool(meta.get("loop", True)),
        "frames": int(meta.get("frames") or 0),
        "volumes": list(meta.get("volumes") or []),
        "drop": meta.get("drop"),
        "tier": entry.get("tier", "free"),
        "price": price,
        "yourPrice": int(entry["yourPrice"]) if entry.get("yourPrice") is not None else price,
        "planFree": bool(entry.get("planFree")),
        "access": entry.get("access", "granted"),
        "state": entry.get("state", "ready"),
        "unlocked": bool(entry.get("unlocked")),
        "subscriptionRequired": bool(entry.get("subscriptionRequired")),
        "subscriptionLapsed": bool(entry.get("subscriptionLapsed")),
        "progress": entry.get("progress"),
        "thumb": bool(entry.get("thumbUrl")),
    }


def presets() -> list[dict[str, Any]]:
    """The VFX library for this account: the cloud catalogue (the cached copy when offline). Signed out, the
    public catalogue (falling back to the last cached copy), every preset marked `login`: names, descriptions and
    thumbnails are public, and live 3D viewport preview is available via `preview_design` (read-only,
    `previewOnly: True`) through short-lived signed cloud links, while `design()` and export require sign-in and
    entitlement."""
    if preset_store.signed_in():
        return [describe(e) for e in preset_store.catalog(FAMILY)]
    rows = [describe(e) for e in preset_store.public_catalog(FAMILY)]
    for row in rows:
        row["state"], row["yourPrice"] = "login", row["price"]
    return rows


def get(preset_id: str) -> dict[str, Any]:
    """One library row. Raises AUTH_REQUIRED, OFFLINE_NOT_CACHED or PRESET_NOT_FOUND the way preset_store does."""
    return describe(preset_store.get(f"{FAMILY}.{preset_id}"))


def design(preset_id: str) -> dict[str, Any]:
    """The preset ready to place in a scene: {preset, graph}. The design is fetched through the preset store, which
    checks the session, the licence and the entitlement, downloads it when needed and decrypts it in memory. The caller
    owns the result: a placed preset is the user's scene data, like an imported model."""
    row = get(preset_id)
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
    row = next((r for r in presets() if r["id"] == preset_id), None)
    if row is None:
        raise Problem(404, tr("没有这个预设：{asset_id}", asset_id=f"{FAMILY}.{preset_id}"), code="PRESET_NOT_FOUND")
    data = preset_store.open_preview(row["assetId"])
    try:
        graph = parse_payload(data)
    except ValueError:
        raise Problem(502, tr("预览素材无效"), code="INTEGRITY_FAILED", extra={"assetId": row["assetId"]}) from None
    return {"preset": row, "graph": graph, "previewOnly": True}


def check_access(preset_id: str) -> dict[str, Any]:
    """The error a use of this preset would fail with now, if any (without downloading); else its row."""
    return describe(preset_store.check(f"{FAMILY}.{preset_id}"))


PRESET_FIELDS = ("name", "kind", "color", "category", "tags", "description")


def unavailable(ref: str, exc: Problem) -> dict[str, Any]:
    """What a scene item keeps when the preset it names cannot be opened now: the record `scenes.py` puts on an item
    whose protected design cannot be unlocked on load ({code, detail, assetId} plus the store's own data, such as
    `subscriptionLapsed`), so the workshop marks it the same way ("needs internet", "needs login", "needs a commercial
    licence")."""
    slug = ref.removeprefix(FAMILY + ".")
    return {"code": exc.code or "CLOUD_ERROR", "detail": str(exc), "assetId": f"{FAMILY}.{slug}", **exc.extra}


def place_command(ref: str, *, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> dict[str, Any]:
    """The `item.add` command that places a preset the caller named by id. A free preset travels with its design. A paid
    one is a reference only (`originPreset` and the display fields, no design): commands go to agents and into the jobs
    table, and a paid design never does; the app fetches the design with its own session when it runs the command.
    Whatever the preset store raises (AUTH_REQUIRED, NOT_ENTITLED, ONLINE_REQUIRED, OFFLINE_NOT_CACHED, ...) is raised
    as it is: a preset someone asked for by name is never replaced by something else."""
    slug = ref.removeprefix(FAMILY + ".")
    row = check_access(slug)
    fields = {k: row[k] for k in PRESET_FIELDS}
    if preset_store.is_paid_tier(row.get("tier")):
        return {"type": "item.add", "assetId": row["assetId"], "originPreset": row["assetId"], "preset": fields,
                "x": x, "y": y, "z": z}
    found = design(slug)
    return {"type": "item.add", "assetId": row["assetId"], "vfx": found["graph"], "preset": fields, "x": x, "y": y, "z": z}
