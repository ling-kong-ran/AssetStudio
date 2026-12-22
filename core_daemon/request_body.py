"""Base class of every HTTP request body the daemon accepts."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class RequestBody(BaseModel):
    """A field the contract does not name is refused with 422, never dropped: a caller that sends a renamed or
    retired field learns it at once instead of having its value silently ignored."""

    model_config = ConfigDict(extra="forbid")
