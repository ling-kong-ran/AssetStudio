"""What a request to a dialogue model looks like in its protocol."""
from __future__ import annotations

import base64
from typing import Any, Sequence
from urllib.parse import urlsplit


def is_openai(base_url: str) -> bool:
    """OpenAI's own service, not one that only speaks its protocol."""
    host = urlsplit(base_url).hostname or ""
    return host == "api.openai.com" or host.endswith(".api.openai.com")


def user_content(protocol: str, text: str, pictures: Sequence[tuple[str, bytes]] = ()) -> Any:
    """What a user message holds in this protocol: the text, and pictures given as (media type, bytes)."""
    encoded = [(kind, base64.b64encode(data).decode("ascii")) for kind, data in pictures]
    if protocol == "anthropic":
        return [*({"type": "image", "source": {"type": "base64", "media_type": kind, "data": data}} for kind, data in encoded),
                {"type": "text", "text": text}]
    if protocol == "responses":
        return [{"type": "input_text", "text": text},
                *({"type": "input_image", "image_url": f"data:{kind};base64,{data}"} for kind, data in encoded)]
    if protocol == "gemini":
        return [{"text": text}, *({"inline_data": {"mime_type": kind, "data": data}} for kind, data in encoded)]
    if not encoded:
        return text
    return [{"type": "text", "text": text},
            *({"type": "image_url", "image_url": {"url": f"data:{kind};base64,{data}"}} for kind, data in encoded)]
