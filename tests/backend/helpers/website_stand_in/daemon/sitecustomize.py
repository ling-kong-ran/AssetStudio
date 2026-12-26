"""On the PYTHONPATH of test_website_run.mjs: the daemon of the app gets the one step of website_step.py for the 3D workshop."""

import sys
from pathlib import Path

if "core_daemon" in sys.orig_argv:
    helpers = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(helpers.parents[2]), str(helpers)]

    from core_daemon.workflow import registry
    from website_step import STEP

    load = registry.load_builtin

    def load_builtin() -> None:
        load()
        registry.register(STEP)

    registry.load_builtin = load_builtin
