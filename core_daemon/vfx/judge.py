"""Which of two versions of an effect is nearer to its reference, or does better what was asked for when there is none. A model looks at the
pictures of both and says so. It is asked twice at the same time, with the two exchanged, so that the one it sees first is not the one it
prefers; only what both answers say is decided. Nothing here knows what an effect shows, and nothing is counted."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Mapping, Sequence

from .. import ai, designing
from ..designing import Picture
from ..formats import SpecError, check_fields, choice, fields_in_words, group, text
from ..i18n import current_locale
from ..workflow import procs

NAMES = ("ONE", "TWO")
ORDER = {  # what is compared, what counts most first
    "parts": "which parts there are, their outline, their size and their place",
    "timing": "when they come, how they move and change, and when they go",
    "lightAndDark": "where it is brightest, where darker and where dark",
    "material": "what the parts seem to be made of: soft or sharp edges, fine or coarse structure, dense or thin",
    "colour": "the colours",
    "surroundings": "the light on what stands around",
}
_SIDE = ("one", "two", "same")
ANSWER = {
    "compared": group({name: group({"seen": text(None, "one sentence: what differs here between ONE and TWO, and what the task wants"),
                                    "nearer": choice(_SIDE, "")}, what) for name, what in ORDER.items()}, "in this order, before you decide"),
    "nearer": choice(_SIDE, "the decision for all of it"),
    "why": text(None, "one sentence that gives the reason, for somebody who does not know the names ONE and TWO: `this version` is the nearer one, `the other` the one that lost"),
    "worse": text(None, "one sentence, in the same words: what `the other` nevertheless does better. Leave it out when there is nothing, or for `same`", optional=True),
}


def _question(request: str, labels: Mapping[str, Any], referenced: bool) -> str:
    goal = "is nearer to the pictures marked REFERENCE" if referenced else "does better what the request asks for"
    return "\n".join([
        f"Two versions of one visual effect, ONE and TWO, were made for the task below. Decide which of them {goal}. {designing.RULES}",
        designing.look(labels),
        "The names ONE and TWO were given by chance and say nothing about the versions. Pictures of a film stand in the order of time, each with its second.",
        "Compare the two in this order. What stands further up counts for more than everything below it together:",
        *(f"{number}. {what}" for number, what in enumerate(ORDER.values(), 1)),
        "So right shapes at the right time in a wrong brightness or colour are nearer than wrong, torn, smeared or missing shapes in the right ones.",
        "A version is not nearer because there is more in it, or because it is brighter, sharper or richer: only what the task wants counts. "
        "The place the effect stands in is no part of it, except for the light that the effect throws on it.",
        "Answer `same` when you see no difference, or none that says which of them is nearer. Do not guess.",
        *(["Where the request and the reference disagree, the request wins."] if referenced and request.strip() else []),
        f"Write the sentences in the language {current_locale()}.",
        "# Answer", "{", fields_in_words(ANSWER, 1), "}",
        *designing.task({"request": request, "pictures": labels})])


def _checked(raw: Any) -> dict[str, Any]:
    found: list[SpecError] = []
    try:
        check_fields(raw, ANSWER, "answer", {"null": False, "found": found})
    except SpecError as exc:
        found.append(exc)
    if found:
        raise ValueError("; ".join(map(str, found)))
    return raw


def _asked(ctx: Any, request: str, reference: Sequence[Picture], versions: Sequence[Sequence[Picture]], order: tuple[int, int]) -> dict[str, Any]:
    named = [Picture(f"{name} {one.label}", one.png, f"{name} {one.series}") for name, at in zip(NAMES, order) for one in versions[at]]
    seen = designing.shown([*reference, *named])
    question = _question(request, seen.labels, bool(reference))
    # The order is in it: of two versions that look alike the two questions are the same, and each has an answer of its own.
    key = hashlib.sha256(json.dumps([order, question, {name: hashlib.sha256(data).hexdigest() for name, data in seen.files.items()}]).encode()).hexdigest()
    return ctx.kept(f"nearer:{key}", lambda: ai.ask(ctx, question, _checked, files=seen.files, review=True).value)


def nearer(ctx: Any, versions: Sequence[Sequence[Picture]], *, reference: Sequence[Picture], request: str, turned: bool) -> dict[str, Any]:
    """`versions`: the pictures of the two, of the same moments where a video says which, each labelled with nothing but its moment.
    `reference`: the pictures of what they should look like, none when there are only the words of the `request`. `turned`: the second one is
    called ONE by the answer whose words are taken.
    {"nearer": 0 or 1, the place in `versions`, or None when it is undecided: the two answers differ or say that there is no difference,
    "why", "worse": what the one that lost does better, or None, "compared": {name in ORDER: {"nearer" as above, "seen"}}, "answers"}.
    A question that gets no answer is an error."""
    if len(versions) != 2 or not versions[0] or [(p.series, p.label) for p in versions[0]] != [(p.series, p.label) for p in versions[1]]:
        raise SpecError("versions", "请提供两版在同一组时刻的画面")
    orders = [(1, 0), (0, 1)] if turned else [(0, 1), (1, 0)]
    with ThreadPoolExecutor(2, thread_name_prefix="vfx-judge") as pool:
        running = [pool.submit(procs.carried(_asked), ctx, request, reference, versions, order) for order in orders]
    answers = [one.result() for one in running]
    place = lambda side, order: None if side == "same" else order[_SIDE.index(side)]
    said = [place(answer["nearer"], order) for answer, order in zip(answers, orders)]
    told = answers[0]
    return {"nearer": said[0] if said[0] == said[1] else None, "why": told["why"], "worse": told.get("worse"),
            "compared": {name: {"nearer": place(one["nearer"], orders[0]), "seen": one["seen"]} for name, one in told["compared"].items()},
            "answers": said}
