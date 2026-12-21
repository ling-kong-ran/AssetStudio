"""Runs another bridge script whose arguments are too long for a command line; they come from a JSON file."""

import json
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    at = sys.argv.index("--") + 1
    script, *rest = json.loads(Path(sys.argv[at]).read_text(encoding="utf-8"))
    sys.argv[at:] = rest
    runpy.run_path(script, run_name="__main__")
