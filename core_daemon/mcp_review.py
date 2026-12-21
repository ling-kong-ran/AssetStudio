"""Decision kinds for the buttons of an in-app review card (studio_info action=request_review).

The desktop app sends back the kind of the button the user pressed (approve, reject or option)
together with its text, so it never has to read the text to know what the user decided.
"""
from __future__ import annotations

from typing import Any

from .store import Problem

KINDS = ("approve", "reject", "option")
# Used when the agent sends no options. Stored and returned as written: agents may compare
# selectedOption with these exact strings; the app shows them in the interface language.
DEFAULT_OPTIONS = (("确认并继续", "approve"), ("打回重做", "reject"))
MAX_OPTIONS = 5


def review_options(raw: Any) -> tuple[list[str], list[str]]:
    """Validate and unpack review option objects sent by an agent.

    Each option must be {"label": str, "kind": "approve" | "reject" | "option"}.
    """
    if raw is None:
        return [label for label, _ in DEFAULT_OPTIONS], [kind for _, kind in DEFAULT_OPTIONS]
    if not isinstance(raw, list) or not raw:
        raise Problem(
            422,
            f"review options must be a non-empty list of {{\"label\": str, \"kind\": {' | '.join(KINDS)}}} objects",
        )
    labels: list[str] = []
    kinds: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise Problem(
                422,
                f"review option[{idx}] must be an object with 'label' and 'kind' (allowed kinds: {', '.join(KINDS)}); plain strings are not allowed",
            )
        label = str(item.get("label") or "").strip()
        if not label:
            raise Problem(422, f"review option[{idx}].label must be a non-empty string")
        kind = item.get("kind")
        if kind not in KINDS:
            raise Problem(
                422,
                f"review option[{idx}].kind must be one of: {', '.join(KINDS)} (got {kind!r})",
            )
        labels.append(label)
        kinds.append(kind)
    return labels[:MAX_OPTIONS], kinds[:MAX_OPTIONS]
