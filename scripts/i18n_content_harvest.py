#!/usr/bin/env python3
"""Harvest the built-in content the daemon ships: names, descriptions, categories and tags.

These strings are canonical data (stored in records, compared and matched by code), so they are
never translated in the daemon. The desktop app translates them at display time with tc()
(src/i18n.ts) through the content catalogues in src/locales/content/. This script lists every
displayable string with the table it comes from; scripts/i18n-check-content.mjs runs it, adds the
frontend tables (src/library.ts and lines marked `i18n-content`) and writes the translators'
source list src/locales/content/zh-CN.source.json.

    python scripts/i18n_content_harvest.py          JSON on stdout: {"text": ["source", ...], ...}

Only strings that contain CJK text are listed; names that are already English need no entry.
Rules: docs/I18N.md section 15.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿가-힯！-～]")

out: dict[str, set[str]] = {}


def add(source: str, value: Any) -> None:
    """Records one string, or every string of a list, under its source table."""
    if isinstance(value, (list, tuple)):
        for item in value:
            add(source, item)
        return
    if isinstance(value, str) and CJK.search(value):
        out.setdefault(value, set()).add(source)


def rows(table: Any) -> Iterable[dict[str, Any]]:
    return table.values() if isinstance(table, dict) else table


def fields(source: str, table: Any, *names: str) -> None:
    for row in rows(table):
        for name in names:
            add(f"{source}.{name}", row.get(name))


def harvest() -> None:
    from core_daemon import (
        ai_keys,
        commercial,
        mcp_review,
        model_library,
        motion_edit,
        ui_vector,
    )

    # /production/models/presets and /production/motion/presets: only what still ships. Catalogue presets carry
    # their own translations (asset i18n, docs/PRESET_DELIVERY.md); the UI shows them with the same fallback rules.
    # Model tags are matched and searched but never shown, so they are not listed.
    add("model_library.MODEL_GROUPS", list(model_library.MODEL_GROUPS))
    fields("model_library.SAMPLES", model_library._SAMPLE_LIST, "name", "group", "description")
    fields("model_library.PBR_VARIANT_PARAM_SCHEMA", model_library.PBR_VARIANT_PARAM_SCHEMA, "label", "unit")

    # Finished VFX presets are cloud presets that carry their own translations (asset i18n).
    # Shape and motion names of VFX forms (core_daemon/data/vfx_motion.json, also read by src/vfx.ts)
    forms = json.loads((ROOT / "core_daemon" / "data" / "vfx_motion.json").read_text(encoding="utf-8"))
    add("data/vfx_motion.json shapes", list(forms.get("shapes", {}).values()))
    add("data/vfx_motion.json motions", list(forms.get("motions", {}).values()))

    # UI kit templates and themes
    fields("ui_vector.UI_TEMPLATES", ui_vector.UI_TEMPLATES, "name", "category", "desc")
    fields("ui_vector.UI_THEMES", ui_vector.UI_THEMES, "name", "desc")

    # Pricing, credit packs and hosted prices (official drops are cloud presets with their own translations)
    fields("commercial.PRICING_PLANS", commercial.PRICING_PLANS, "name", "badge", "description", "billing", "ctaLabel", "highlights")
    fields("commercial.CREDIT_PACKS", commercial.CREDIT_PACKS, "tag")
    fields("commercial.HOSTED_PRICES", commercial.HOSTED_PRICES, "name", "unit")

    # AI channels
    fields("ai_keys.CAPABILITY_GROUPS", ai_keys.CAPABILITY_GROUPS, "label", "desc")
    fields("ai_keys.CHANNEL_TEMPLATES", ai_keys.CHANNEL_TEMPLATES, "label", "placeholder")
    fields("ai_keys.DEFAULT_CHANNELS", ai_keys.DEFAULT_CHANNELS, "name", "shortName", "placeholder", "hint")
    fields("ai_keys._LEGACY_META", ai_keys._LEGACY_META, "name", "shortName", "placeholder", "hint")

    # Motion generation engines (the label of the active one is shown under the prompt)
    from core_daemon import motion_ai
    engines = motion_ai.get_ai_engine_status()
    fields("motion_ai.get_ai_engine_status textToMotion.providers", engines["textToMotion"]["providers"], "label")

    # Retarget slots
    fields("motion_edit.CORE_HUMANOID_SLOTS", motion_edit.CORE_HUMANOID_SLOTS, "label", "group")

    # Review card buttons used when an agent sends none
    add("mcp_review.DEFAULT_OPTIONS", [label for label, _ in mcp_review.DEFAULT_OPTIONS])

    # Face budgets (core_daemon/data/game_budgets.json)
    budgets = json.loads((ROOT / "core_daemon" / "data" / "game_budgets.json").read_text(encoding="utf-8"))
    fields("data/game_budgets.json categories", budgets.get("categories", {}), "label")


def main() -> int:
    harvest()
    result = {text: sorted(sources) for text, sources in sorted(out.items())}
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
