"""In-app notification channel: forwards messages into the workflow event stream."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ..types import ChannelMessage
from .base import ChannelError


class InAppChannel:
    """Delivers workflow notices immediately through an injected runtime event publisher."""

    id: str = "in_app"

    def __init__(self, publish: Callable[[ChannelMessage], Any] | None) -> None:
        self._publish = publish

    def ready(self) -> bool:
        return callable(self._publish)

    def send(self, message: ChannelMessage) -> str | None:
        if not callable(self._publish):
            raise ChannelError("In-app channel publisher is not configured", retryable=False)
        clean = dict(message)
        clean.pop("actionToken", None)
        try:
            result = self._publish(clean)  # type: ignore[arg-type]
        except ChannelError:
            raise
        except Exception as exc:
            raise ChannelError(str(exc) or type(exc).__name__) from exc
        if isinstance(result, Mapping) and "seq" in result and result["seq"] is not None:
            return str(result["seq"])
        if isinstance(result, (str, int)) and not isinstance(result, bool):
            return str(result)
        return None
