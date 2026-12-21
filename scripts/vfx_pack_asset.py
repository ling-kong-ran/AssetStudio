#!/usr/bin/env python3
"""Turns an authored preset directory into a content pack asset (family vfx).

    python scripts/vfx_pack_asset.py /home/workspace/as-env/vfx_presets/<slug> --pack content
        [--tier credits --price 10 --plan-free] [--thumb thumb.png] [--force]

The directory is named by the slug (lowercase letters, digits, underscore and hyphen) and contains:

  design.json  required. The layered design as the workshop stores it ({version, design, layers}). A texture or mask
               picture is either inline (layer.texture.url, a PNG data URL, the workshop's own form) or a file
               textures/<layer id>.png next to design.json with layer.texture.url left out.
  meta.json    required. i18n          {"zh-CN": {"name", "description"}, "en": {"name", "description"}, ...}; zh-CN and
                                        en are required, other languages are used when given
                            keywords      list of {"terms": [...], "rank": 1000} or []
                            kind          one of rune portal sparks trail shockwave mist fissure lightning slash beam
                                          shield vortex meteor frost flame (what the scene item is called)
                            color         "#rrggbb", the item colour the design is drawn with
                            category      战斗特效, 环境特效 or 交互特效
                            tags          up to 8 short Chinese tags
               optional:    tier ("free", "plan" or "credits", default free), price (credits only), planFree,
                            loop, duration (seconds), frames, event, volumes: not needed, they come from the design;
                            when given they must agree with it
                            drop          {"badge", "version", "author"}: makes the effect an official drop ("官方上新"),
                                          listed with the model and motion drops
  sheet.png    optional, a contact sheet for the author; not used.

The script derives loop, frames, event and the gas volumes from the design, checks it the way the seed script does (the
product's own design check, every layer draws, at most 192 instances, only bundled or content pack volumes), writes
<pack>/vfx/<slug>/{payload.json | payload.zip, meta.json, thumb.png} and adds `vfx` to pack.json. The thumbnail is
rendered from the design (scripts/render_vfx_thumb.py) unless --thumb gives one. Nothing is written when a check fails.
Seed it with scripts/seed_cloud_assets.py. Docs: docs/PRESET_DELIVERY.md.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import seed_cloud_assets  # noqa: E402
from core_daemon import vfx_library  # noqa: E402

_SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _load(source: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        graph = json.loads((source / "design.json").read_text(encoding="utf-8"))
        meta = json.loads((source / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{source}: needs design.json and meta.json ({exc})") from exc
    if not isinstance(graph, dict) or not isinstance(meta, dict):
        raise SystemExit(f"{source}: design.json and meta.json must be JSON objects")
    for layer in graph.get("layers", []):
        texture = layer.get("texture")
        if isinstance(texture, dict) and "url" not in texture:
            path = source / vfx_library._texture_file(layer["id"])
            if not path.is_file():
                raise SystemExit(f"{source}: layer {layer['id']} has a texture without a picture ({path} is missing)")
            texture["url"] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    return graph, meta


def authored_problems(authored: dict[str, Any]) -> list[str]:
    """Everything wrong with an authored meta.json, each with what is allowed, so one run lists all of it."""
    from core_daemon.vfx_export import KINDS

    problems: list[str] = []
    allowed = {
        "kind": f"one of {sorted(KINDS)}",
        "color": 'a "#rrggbb" text, the item colour the design is drawn with',
        "category": f"one of {list(vfx_library.CATEGORIES)}",
        "tags": "a list of up to 8 short Chinese tags (1 to 20 characters each)",
        "i18n": '{"zh-CN": {"name", "description"}, "en": {"name", "description", "tags"}, ...}; tags: the English text of each tag, same order as "tags"',
    }
    for key in allowed:
        if key not in authored:
            problems.append(f"missing {key!r}: {allowed[key]}")
    if "kind" in authored and authored["kind"] not in KINDS:
        problems.append(f"kind {authored['kind']!r} is not allowed: {allowed['kind']}")
    if "color" in authored and not (isinstance(authored["color"], str) and re.fullmatch(r"#[0-9a-fA-F]{6}", authored["color"])):
        problems.append(f"color {authored['color']!r} is not allowed: {allowed['color']}")
    if "category" in authored and authored["category"] not in vfx_library.CATEGORIES:
        problems.append(f"category {authored['category']!r} is not allowed: {allowed['category']}")
    tags = authored.get("tags")
    if "tags" in authored and not (isinstance(tags, list) and len(tags) <= 8
                                   and all(isinstance(t, str) and 0 < len(t) <= 20 for t in tags)):
        problems.append(f"tags are not allowed: {allowed['tags']}")
    i18n = authored.get("i18n")
    if "i18n" in authored:
        for lang in ("zh-CN", "en"):
            texts = i18n.get(lang) if isinstance(i18n, dict) else None
            if not (isinstance(texts, dict) and all(isinstance(texts.get(f), str) and texts[f].strip() for f in ("name", "description"))):
                problems.append(f"i18n.{lang} needs a non-empty name and description")
    if isinstance(i18n, dict) and isinstance(authored.get("tags"), list) and authored["tags"]:
        # The display text of the tags, per language, parallel to `tags` (docs/PRESET_DELIVERY.md); zh-CN defaults to `tags`.
        count = len(authored["tags"])
        english = (i18n.get("en") or {}).get("tags") if isinstance(i18n.get("en"), dict) else None
        if english is None:
            problems.append(f"i18n.en.tags is missing: the English text of the {count} tags, in the same order as tags")
        for lang, texts in i18n.items():
            shown = texts.get("tags") if isinstance(texts, dict) else None
            if shown is None:
                continue
            if not (isinstance(shown, list) and len(shown) == count and all(isinstance(t, str) and t.strip() for t in shown)):
                problems.append(f"i18n.{lang}.tags must be a list of {count} non-empty texts, one for each of tags")
            elif lang == "en" and any(re.search(r"[\u3400-\u9fff]", t) for t in shown):
                problems.append("i18n.en.tags must be English (no Chinese characters)")
    if "drop" in authored:
        try:
            vfx_library.check_drop(authored["drop"])
        except ValueError as exc:
            problems.append(f"drop is not allowed: {exc}")
    if authored.get("tier", "free") not in seed_cloud_assets.TIERS:
        problems.append(f"tier {authored['tier']!r} is not allowed: one of {list(seed_cloud_assets.TIERS)} (default free)")
    return problems


def build(source: Path, pack: Path, *, tier: str | None = None, price: int | None = None,
          plan_free: bool | None = None, thumb: Path | None = None, force: bool = False,
          render: bool = True) -> Path:
    slug = source.name
    if not _SLUG.match(slug):
        raise SystemExit(f"{source}: the directory name is the slug: lowercase letters, digits, _ and -")
    graph, authored = _load(source)
    problems = authored_problems(authored)
    if problems:
        raise SystemExit(f"{source / 'meta.json'} cannot be packed:\n  - " + "\n  - ".join(problems)
                         + "\nThe format is described at the top of scripts/vfx_pack_asset.py and in docs/PRESET_DELIVERY.md.")
    authored["i18n"].setdefault("zh-CN", {}).setdefault("tags", list(authored["tags"]))
    facts = vfx_library.facts(graph)
    for key, derived in (("loop", facts["loop"]), ("frames", facts["frames"]), ("volumes", facts["volumes"])):
        if key in authored and authored[key] != derived:
            raise SystemExit(f"{source / 'meta.json'}: {key} is {authored[key]!r} but the design says {derived!r}")
    if "duration" in authored and abs(float(authored["duration"]) - facts["frames"] / 30) > 0.05:
        raise SystemExit(f"{source / 'meta.json'}: duration {authored['duration']} s but the design is {facts['frames']} frames at 30 fps")
    if "event" in authored and authored["event"] != facts["event"]:
        raise SystemExit(f"{source / 'meta.json'}: event is {authored['event']!r} but the design says {facts['event']!r}")
    body, ext = vfx_library.pack_payload(graph)
    kind, color = authored["kind"], authored["color"]
    meta_fields = vfx_library.meta_of(graph, kind=kind, color=color, category=authored["category"], tags=authored["tags"],
                                      drop=authored.get("drop"))
    chosen_tier = tier or authored.get("tier", "free")
    doc = {
        "slug": slug, "family": vfx_library.FAMILY, "tier": chosen_tier,
        "price": price if price is not None else int(authored.get("price", 0)),
        "planFree": plan_free if plan_free is not None else bool(authored.get("planFree", False)),
        "i18n": authored["i18n"], "keywords": authored.get("keywords", []), "meta": meta_fields,
    }
    target = pack / vfx_library.FAMILY / slug
    if target.exists() and not force:
        raise SystemExit(f"{target} exists (--force replaces it)")
    with tempfile.TemporaryDirectory(prefix="as-pack-asset-") as scratch:
        staging = Path(scratch) / slug
        staging.mkdir()
        (staging / f"payload.{ext}").write_bytes(body)
        (staging / "meta.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if thumb:
            shutil.copy(thumb, staging / "thumb.png")
        elif render:
            from render_vfx_thumb import render as render_thumb

            render_thumb(graph, color, staging / "thumb.png", pack=pack)
        try:
            seed_cloud_assets._validate_asset_dir(staging, vfx_library.FAMILY, seed_cloud_assets._pack_volumes(pack))
        except seed_cloud_assets.PackError as exc:
            raise SystemExit(f"refused: {exc}") from exc
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(staging, target)
    pack_json = pack / "pack.json"
    if pack_json.is_file():
        declared = json.loads(pack_json.read_text(encoding="utf-8"))
        if vfx_library.FAMILY not in declared["families"]:
            declared["families"].append(vfx_library.FAMILY)
            pack_json.write_text(json.dumps(declared, indent=2) + "\n", encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", type=Path, help="authored directory (the slug is its name)")
    ap.add_argument("--pack", type=Path, required=True, help="content pack directory")
    ap.add_argument("--tier", choices=seed_cloud_assets.TIERS)
    ap.add_argument("--price", type=int)
    ap.add_argument("--plan-free", action="store_true", default=None, help="a paid plan unlocks it for free")
    ap.add_argument("--thumb", type=Path, help="use this thumbnail instead of rendering one")
    ap.add_argument("--force", action="store_true", help="replace an existing asset")
    args = ap.parse_args(argv)
    target = build(args.source, args.pack, tier=args.tier, price=args.price, plan_free=args.plan_free,
                   thumb=args.thumb, force=args.force)
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
