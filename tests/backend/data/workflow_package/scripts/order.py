"""The entries by weight, and what is wrong with them."""

import json
from pathlib import Path

from shared import remark


def run(values, files, out):
    weights = json.loads(Path(files["weights"], "weights.json").read_text(encoding="utf-8"))
    entries = sorted(values["entries"], key=lambda entry: entry["weight"])
    heavy = [entry for entry in entries if entry["weight"] == weights["heavy"]]
    faults = "one entry can be the heaviest, not several" if len(heavy) > 1 else ""
    return {"entries": entries, "paper": values["paper"], "faults": faults, "remarks": [remark(entry["id"], "heavy") for entry in heavy]}
