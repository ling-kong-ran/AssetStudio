"""What `website_steps.py` and `workshop_steps.py` still start their sessions with. It goes when they call `core_daemon/ai` themselves."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ... import ai
from .. import gates


def run_input(ctx: Any) -> dict[str, Any]:
    """What the run was started with. Every child, recovery and fresh review keeps to the program chosen there."""
    root = ctx.records.run(ctx.root_run_id) if getattr(ctx, "root_run_id", None) else None
    return (root or {}).get("input") or {}


def run_cli(instruction: str, work_dir: Path, *, cli: str | None, scope: str, timeout: float | None = None,
            done: threading.Event | None = None) -> str:
    """One session of the run's program in `work_dir`, its final text. The rest is as in `ai.run_session`."""
    ctx: Any = gates.context()
    return ai.run_session(ctx, instruction, work_dir, scope=scope, seconds=timeout, program=ctx.program or cli, models=ctx.models,
                          patient=True, done=done).text
