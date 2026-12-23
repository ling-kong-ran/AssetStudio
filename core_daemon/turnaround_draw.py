"""Draw a turnaround sheet from one concept with the user's configured image channel.

An agent with its own image tool draws the sheet itself and hands it over as sheet_path instead.
Nothing here is a hosted 3D service and whatever is not set up is skipped.
"""

from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from .media import configured_image
from .store import Problem

PROVIDERS = ("channel",)


def _valid(path, concept):
    """A usable sheet exists, is an image and is not the input handed back."""
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image, Image.open(concept) as source:
            if image.size == source.size and image.tobytes() == source.tobytes():
                return False
            return min(image.size) >= 512
    except (OSError, ValueError, SyntaxError):
        return False


def _channel(store, concept, text, out):
    """Reference-conditioned image edit on the user's configured AI image channel."""
    res = configured_image(store, text, [Path(concept)])
    out.write_bytes(res["imageBytes"])
    return res.get("warning")


def available(store):
    """Providers that look usable right now, in the order auto would try them."""
    from . import ai_keys

    try:
        return ["channel"] if ai_keys.is_image_generation_configured(store) else []
    except Problem as exc:
        if exc.code != "MEDIA_SOURCE":
            raise
        return []  # the chosen channel is gone: capabilities() reports why, drawing raises


def draw(store, concept, text, out, provider="auto"):
    """Write a sheet to `out`. Returns {provider, seconds, tried, warning}; `warning`: it came out smaller than asked for."""
    if provider != "auto" and provider not in PROVIDERS:
        raise Problem(422, "provider must be auto, " + ", ".join(PROVIDERS))
    concept, out = Path(concept), Path(out)
    tried = []
    for name in PROVIDERS if provider == "auto" else (provider,):
        started = time.monotonic()
        try:
            warning = _channel(store, concept, text, out)
            if not _valid(out, concept):
                raise Problem(502, "the result is not a usable image")
        except (Problem, OSError, KeyError, ValueError) as exc:
            out.unlink(missing_ok=True)
            tried.append({"provider": name, "error": str(getattr(exc, "detail", exc))[:300]})
            continue
        return {"provider": name, "seconds": round(time.monotonic() - started, 1), "tried": tried, "warning": warning}
    reasons = "; ".join(f"{row['provider']}: {row['error']}" for row in tried)
    raise Problem(
        422,
        "No image model could draw the turnaround. Draw it with your own image tool from turnaround.prompt and pass "
        f'sheet_path, or call asset_views(params={{"skip":true}}) to model straight from conceptPath on this job. Tried {reasons}',
        extra={"tried": tried},
    )
