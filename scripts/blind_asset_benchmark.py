"""Keep the unseen views outside the modelling run. Run from the repository root."""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core_daemon.blueprint_vision import _split_4view_quadrants
from core_daemon.delivery_audit import audit_delivery
from core_daemon.fidelity import load_view
from core_daemon.store import file_digest


def write(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)


def prepare(sheet, work, judge):
    """Export the existing projection, discarding all source metadata."""
    work, judge = work.resolve(), judge.resolve()
    if (
        work.is_relative_to(judge)
        or judge.is_relative_to(work)
        or sheet.resolve().is_relative_to(work)
    ):
        raise ValueError(
            "Separate the modelling directory, source and evaluation files"
        )
    if work.exists() and any(work.iterdir()):
        raise ValueError("Use an empty modelling directory")
    with Image.open(sheet) as src:
        tiles = _split_4view_quadrants(src.convert("RGB"))
    work.mkdir(parents=True, exist_ok=True)
    judge.mkdir(parents=True, exist_ok=True)
    if any(judge.iterdir()):
        raise ValueError("Use an empty evaluation directory")
    hashes = {}
    for key, tile in tiles.items():
        path = work / "concept.png" if key == "iso" else judge / f"{key}.png"
        tile.info.clear()
        tile.save(path)
        hashes[key] = file_digest(path)
    write(
        judge / "protocol.json",
        {
            "created": time.time(),
            "original": file_digest(sheet),
            "tiles": hashes,
            "construction": ["iso"],
            "withheld": ["top", "front", "side"],
            "policy": "Single locked submission. Per-view fixed axes, uniform fit, no pose search.",
        },
    )
    return work / "concept.png"


def evaluate(work, judge, receipt):
    protocol = json.loads((judge / "protocol.json").read_text(encoding="utf8"))
    if file_digest(work / "concept.png") != protocol["tiles"]["iso"]:
        raise ValueError("Concept hash changed")
    result = json.loads(receipt.read_text(encoding="utf-8-sig"))["data"]
    if (
        result["stage"] != "completed"
        or result["sourceSha256"] != protocol["tiles"]["iso"]
    ):
        raise ValueError(
            "Expected a completed single-view run with the original concept"
        )
    model = Path(result["delivery"]["path"]).resolve()
    if (
        not model.is_relative_to(work.resolve())
        or file_digest(model) != result["delivery"]["lods"][0]["sha256"]
    ):
        raise ValueError("Wrong submission")
    frozen = judge / "submission.glb"
    # Never silently replace a previously submitted model even if scoring failed.
    if not frozen.exists():
        with frozen.open("xb") as stream, model.open("rb") as source:
            shutil.copyfileobj(source, stream)
    if file_digest(frozen) != file_digest(model):
        raise ValueError("This benchmark already has a different submission")
    if not (judge / "sealed.json").exists():
        write(
            judge / "sealed.json",
            {
                "sha256": file_digest(frozen),
                "time": time.time(),
                "receipt": file_digest(receipt),
                "asset": result["id"],
            },
        )
    if json.loads((judge / "sealed.json").read_text(encoding="utf8"))[
        "receipt"
    ] != file_digest(receipt):
        raise ValueError("Submission receipt changed")
    refs = {}
    for key in protocol["withheld"]:
        path = judge / f"{key}.png"
        if file_digest(path) != protocol["tiles"][key]:
            raise ValueError("Held-out tile changed")
        audit_key = "right" if key == "side" else key
        refs[audit_key] = load_view(path, is_ref=True)
    audit = audit_delivery(frozen, masks=refs, top_orientation="y_horiz")
    rows = {
        "sha256": file_digest(frozen),
        "protocol": protocol,
        "perViewIoU": audit["perViewIoU"],
        "meanSilhouetteIoU": audit["meanSilhouetteIoU"],
        "elapsedSeconds": result["elapsedSeconds"],
        "usage": result["usage"],
        "warnings": audit["warnings"],
        "triangles": audit["triangles"],
    }
    write(judge / "evaluation.json", rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--judge", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--prepare", type=Path)
    choice.add_argument("--evaluate", type=Path)
    args = parser.parse_args()
    if args.prepare:
        print(prepare(args.prepare, args.work, args.judge))
    else:
        print(evaluate(args.work, args.judge, args.evaluate))
