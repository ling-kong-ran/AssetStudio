"""Decision kinds for the buttons of an in-app review card (studio_info action=request_review).

The desktop app sends back the kind of the button the user pressed (approve, reject or option)
together with its text, so it never has to read the text to know what the user decided.
"""
from __future__ import annotations

import re
from typing import Any

KINDS = ("approve", "reject", "option")
# Used when the agent sends no options. Stored and returned as written: agents may compare
# selectedOption with these exact strings; the app shows them in the interface language.
DEFAULT_OPTIONS = (("确认并继续", "approve"), ("打回重做", "reject"))
# Options an agent writes as plain strings: the first approves, the last rejects when it says so.
_REJECT = re.compile(r"打回|取消|重修|重做|拒绝|reject|cancel", re.I)
MAX_OPTIONS = 5


def review_options(raw: Any) -> tuple[list[str], list[str]]:
    """Labels and decision kinds of the options an agent sent.

    Each option is a string or {"label": str, "kind": "approve" | "reject" | "option"}.
    """
    labels: list[str] = []
    kinds: list[str | None] = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict):
            label, kind = str(item.get("label") or "").strip(), item.get("kind")
        else:
            label, kind = str(item).strip(), None
        if label:
            labels.append(label)
            kinds.append(kind if kind in KINDS else None)
    labels, kinds = labels[:MAX_OPTIONS], kinds[:MAX_OPTIONS]
    if not labels:
        return [label for label, _ in DEFAULT_OPTIONS], [kind for _, kind in DEFAULT_OPTIONS]
    last = len(labels) - 1
    resolved = [
        kind or ("approve" if i == 0 else "reject" if i == last and _REJECT.search(label) else "option")
        for i, (label, kind) in enumerate(zip(labels, kinds))
    ]
    return labels, resolved
