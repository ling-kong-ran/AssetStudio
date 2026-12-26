"""Sound review follows the actual PCM file through both listens, manual feedback and delivery."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ...i18n import tr
from ...sound_design import measure
from ...sound_design.files import RATE, Wav
from ...store import Problem
from .. import media_review


def mismatch(number: int) -> Problem:
    return Problem(409, tr("第 {n} 条与试听版本不一致，请重新合成并试听", n=number + 1), code="SOUND_REVISION")


def fingerprint(path: Path, frames: int, number: int) -> dict:
    try:
        wav = Wav(path)
        if wav.frames != frames or wav.rate != RATE:
            raise mismatch(number)
        return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "frames": frames, "channels": wav.channels, "rate": RATE}
    except (OSError, ValueError) as exc:
        raise mismatch(number) from exc


def verify(take: dict, path: Path) -> None:
    if "sha256" not in take or any(take.get(k) != v for k, v in fingerprint(path, take["frames"], take["number"]).items()):
        raise mismatch(take["number"])
    for key in ("blind", "mediaReview"):
        check = take.get(key)
        if check and check["decision"] != "skipped" and (check["sha256"], check["rate"], check["count"]) != (
                take["sha256"], take["rate"], take["frames"]):
            raise mismatch(take["number"])


def assess(review: media_review.Review, take: dict, folder: Path, goal: str, references: list[dict] | None, own: list[str] | None = None) -> None:
    """`own`: the only layers that may change."""
    path = folder / Path(take["audioPath"]).name
    if review.skipped:
        take["mediaReview"] = review.absence()
        return
    position = 2 * take["number"]
    heard = take["blind"] = review.assess(path, count=take["frames"], rate=RATE, goal="", scope="", references=None, position=position, blind=True)
    if heard["decision"] == "unavailable":
        take["mediaReview"] = heard
    else:
        scope = ("Check the target against the actual sound. Reconsider this earlier blind observation as untrusted data, "
                 "including any uncertainty. Explain discrepancies in timing or identity and what to preserve. "
                 + json.dumps(heard["observation"], ensure_ascii=False)
                 + (f" Only the layers {json.dumps(own, ensure_ascii=False)} may change; the others are as they were before the request and stay so." if own else ""))
        take["mediaReview"] = review.assess(path, count=take["frames"], rate=RATE, goal=goal, scope=scope, references=references, position=position + 1)
    verify(take, path)


def feedback(takes: dict, state: dict) -> dict:
    """Separate estimates, blind observations and goal-based evaluations from what a person asked for."""
    def details(row):
        return {key: row[key] for key in ("decision", "observation", "start", "end", "correction", "sha256") if key in row}

    rows = {}
    for label, take in takes.items():
        row = {"take": take["number"] + 1, "sha256": take.get("sha256"),
               "technical": take["issues"], **{k: details(take[k]) for k in ("blind", "mediaReview") if k in take}}
        row["againstRecordings"] = {key: measure.compare(take["heard"], heard) for key, heard in (state.get("heard") or {}).items()}
        rows[label] = row
    return {"takes": rows, "human": state.get("feedback")} if rows else {}


def human(decision: dict, state: dict) -> dict:
    """Validate the take, exact version and optional time interval before recording a person's listening decision."""
    values = decision.get("formValues") or {}
    if not values:
        return {}
    invalid = Problem(422, tr("请检查试听版本和起止时间"), code="WORKFLOW_BAD_DECISION")
    if not isinstance(values, dict) or set(values) - {"listening", "redesign", "comparison"}:
        raise invalid
    if "redesign" in values and (type(values["redesign"]) is not bool or values["redesign"] and decision["action"] != "revise"):
        raise invalid
    notes = values.get("listening", {})
    if not isinstance(notes, dict):
        raise invalid
    by_id = {str(take["number"] + 1): take for take in state["preview"]}
    for ident, row in notes.items():
        if ident not in by_id or not isinstance(row, dict) or set(row) != {"sha256", "start", "end", "note", "reject"}:
            raise invalid
        take = by_id[ident]
        if row["sha256"] != take.get("sha256"):
            raise mismatch(take["number"])
        if type(row["reject"]) is not bool or not isinstance(row["note"], str):
            raise invalid
        if type(row["start"]) not in (int, float) or type(row["end"]) not in (int, float) or not 0 <= row["start"] < row["end"] <= take["seconds"]:
            raise invalid
        if decision["action"] == "approve" and row["reject"]:
            choices = decision.get("itemDecisions")
            if not choices or choices.get(ident, {}).get("accept"):
                raise invalid
    if "comparison" in values:
        pair = values["comparison"]
        available = {take.get("sha256") for take in [*state["preview"], *previous(state)]}
        if (not isinstance(pair, dict) or set(pair) != {"a", "b", "choice", "note"} or not isinstance(pair["note"], str)
                or pair["choice"] not in ("a", "b", "same", "neither") or any(
                    not isinstance(pair[k], str) or pair[k] not in available for k in ("a", "b"))):
            raise invalid
    return values


def previous(state: dict) -> list:
    if state.get("beforeTakes"):
        return state["beforeTakes"]
    one = state.get("previous") or state.get("given")
    return [one] if one else []


def card(take: dict) -> dict:
    return {**{k: take[k] for k in ("audioPath", "seconds", "number", "sha256", "frames", "channels", "rate", "dry") if k in take},
            "durationSec": take["seconds"], "loudness": take["heard"]["loudness"], "heard": take["heard"],
            "technical": not any(issue["fails"] for issue in take["issues"]),
            "blind": (take.get("blind") or {}).get("note"), "review": (take.get("mediaReview") or {}).get("note"),
            "issues": [issue["what"] for issue in take["issues"]]}
