"""Visual decisions from the current renders, independent of numerical grades."""

from __future__ import annotations

KINDS = ("opening", "penetration", "motion", "texture", "other")
PRIORITIES = ("critical", "major", "minor")
GUIDE = """
Set "visualPass" to a boolean. It reports whether the rendered result meets the user's visual
requirements, supplied references and locked choices. Generated drawings are evidence, not additional
user requirements. A score describes correspondence only. It never determines this decision.
Report each required change in "issues" with the observed discrepancy and its source. If visualPass
is false, identify what failed or which required evidence is missing. An issue with "kind": "other" and
"priority": "minor" is kept in the list the user gets, and no part is made again for it. It cannot explain
a false visualPass or a missing feature. Every other issue, also one without kind or priority, requires
correction. "optional": true marks a minor "mat" or "shape" issue as an enhancement beyond the requirements.
"""


def visual(raw: dict) -> bool:
    value = raw.get("visualPass")
    if type(value) is not bool:
        raise ValueError('"visualPass" must be true or false based on the rendered result')
    return value


def optional(issue: dict) -> bool:
    """Missing classification stays mandatory. An optional flag cannot override a concrete defect."""
    if type(issue.get("optional", False)) is not bool:
        raise ValueError("issue.optional must be a boolean")
    if "kind" in issue and issue["kind"] not in KINDS:
        raise ValueError("issue.kind must be one of " + ", ".join(KINDS))
    if "priority" in issue and issue["priority"] not in PRIORITIES:
        raise ValueError("issue.priority must be one of " + ", ".join(PRIORITIES))
    return (issue.get("optional") is True and issue.get("kind") == "other"
            and issue.get("priority") == "minor" and issue.get("from") in ("shape", "mat"))


def recorded(issue: dict) -> bool:
    """A difference seen only from close up stays on the record and sends nothing back. Anything unclassified does."""
    return optional(issue) or (issue.get("kind") == "other" and issue.get("priority") == "minor")


def accepted(review: dict) -> bool:
    """Read a saved decision, never derive a new approval from an old score or an empty list."""
    # Reviews saved before visualPass have only the combined decision. It must already be affirmative.
    return (review.get("accept") is True and ("visualPass" not in review or review["visualPass"] is True)
            and not review.get("pending") and not review.get("unverifiedParts")
            and not review.get("missing") and not review.get("issues")
            and not review.get("corrections"))
