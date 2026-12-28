"""The format of a motion design: its fields, the check, and the text that explains it to the model that designs."""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np

from ..const import const
from ..formats import (SpecError, check, check_fields, choice, fail, fields_in_words, flag, keys_of, noting, number, real, ref, rows, text,
                       variant, vector)
from ..i18n import tr
from . import curves
from .limbs import HANG, SIDES, names_of
from .rig import FPS, PLACE
from .solve import ORIGIN, SPACES, waits

longest = partial(const, "size.motion")  # seconds
HANDS = tuple(f"{side}Hand" for side in SIDES)
FEET = tuple(f"{side}Foot" for side in SIDES)
FREE = "free"  # a place in this space is the one the clip or the relaxed body has

T = number(0, longest, "when", "s")
EASE = choice(curves.EASES, "how the part gets to this key and on from it, smooth when left out", optional=True)
TURN = "[forward, left, side]: bends forward (back when negative), turns to its left, leans to its left"
OWN = (" It counts from the direction of the path, whatever the part below does, and is added to what a clip does there. The joints between share the turn against the part "
       "below: beyond 180 degrees between the two it goes the shorter way round")


def _where(help):
    return choice((*SPACES, FREE), help)


FORMAT = dict(
    seconds=number(0.1, longest, "length. At 30 frames in a second 0.1 are four frames; with fewer no speed can be measured", "s"),
    loop=flag("true when the end runs on into the beginning. Every list then describes one turn and closes by itself: give no key at the "
              "end that repeats the one at 0, except in `path`"),
    inPlace=flag("true takes the way over the ground out at the end, for games that move the character themselves. Design it moving all "
                 "the same, or the feet slide", optional=True),
    beats=rows(dict(t=T, name=text(None, "the label of its picture"), shows=text(None, "what is to be seen at that moment. The picture is held against it")), None,
               "moments of the motion. A picture is taken at each"),
    clips=rows(dict(
        clip=ref("clip", "id from the list of clips", ""),
        at=number(0, longest, "when it begins here; 0 for the first one", "s"),
        **{"from": number(0, longest, "first second taken from the clip", "s"), "to": number(0, longest, "last second taken from it; a clip that loops may run on past its end", "s")},
        speed=number(0, None, "how fast it plays, 1 when left out. Must be positive to reach `to`", "times", optional=True),
        blend=number(0, None, "how long the change from the previous clip takes. Poses, height and horizontal velocity blend. A cut takes the new pose at `at`", "s", optional=True),
        mirror=flag("swaps left and right", optional=True),
        travel=flag("its steps carry the body over the ground, in the direction it faces at that moment. While clips change over, the steps of each count as much as "
                    "its pose. Leave it out and a walk steps on the spot", optional=True),
    ), None, "saved motion the design starts from. Every part without keys of its own does what the clip does", optional=True),
    path=rows(dict(t=T, at=vector(None, None, 2, "place on the ground [x, z]", "m"), face=number(None, None, "direction the body faces, degrees to the left; 360 more is a whole turn more", "deg"),
                   ease=EASE), None,
              "the way of the body over the ground, on top of what steps of a clip do. Left out it stays at [0, 0] facing 0. In a loop the first key is "
              "at 0 and the last at `seconds`: the difference, in place and in direction, is what one turn covers, and the next one goes on from there", optional=True),
    jumps=rows({"from": number(0, longest, "both feet leave the ground", "s"), "to": number(0, longest, "the first foot lands", "s")}, None,
               "times without contact. The hips fly as gravity has it, 1.23 m times the square of the seconds above the straight way: 0.4 s lifts them 0.2 m, 0.6 s 0.44 m, 1 s "
               "1.23 m. Keys of the hips in between do not count for the height. Without a jump the height is only what `hips` says, also while no foot stands", optional=True),
    hips=rows(dict(t=T, move=vector(None, None, 3, "[left, up, forward] from where they are when standing, or in the clip", "m"),
                   turn=vector(None, None, 3, TURN, "deg"), ease=EASE), None,
              "the middle of the body; trunk, head and arms go along with it. Left out they stay as in the clip or the standing body", optional=True),
    chest=rows(dict(t=T, turn=vector(None, None, 3, TURN + "." + OWN, "deg"), ease=EASE), None, "left out it goes along with the hips", optional=True),
    head=rows(dict(t=T, turn=vector(None, None, 3, TURN + "." + OWN + ". With `gaze` it is added to that", "deg"), ease=EASE), None,
              "left out it goes along with the chest", optional=True),
    gaze=rows(dict(
        t=T, **{"in": _where("space of `at`; that of a hand only when the hand's own keys do not lie in `head`, also not by way of the other hand. free ends the look")},
        at=vector(None, None, 3, "what the eyes rest on", "m", optional=True), ease=EASE), None,
              "turns the head to a place, at most 75 degrees to either side of the chest, 50 up and 60 down", optional=True),
    **{hand: rows(dict(
        t=T, **{"in": _where("space of `at`, `thumb` and `fingers`. free leaves the arm to the clip, or lets it hang")},
        at=vector(None, None, 3, "the middle of the closed hand, 0.09 m from the wrist; needed unless free", "m", optional=True),
        thumb=vector(None, None, 3, "where the thumb points: the direction of anything held in the fist. Its length does not count. Left out it is what the arm does by itself", optional=True),
        fingers=vector(None, None, 3, "where the straight fingers point. Only the part perpendicular to thumb counts. With both axes at adjacent keys, they turn together. Left out they follow the forearm", optional=True),
        elbow=number(None, None, "degrees the elbow is lifted outward from where it hangs by itself", "deg", optional=True),
        curl=ref("curl", "0..1 or [thumb, index, middle, ring, little]", "0 straight, 1 closed. Left out the fingers are relaxed or as in the clip", optional=True),
        ease=EASE), None, "an arm each, from the shoulder down", optional=True) for hand, side in zip(HANDS, SIDES)},
    **{foot: rows({}, None, f"the {side} leg. Left out the foot stays where the clip or the standing body has it", optional=True, of=variant(dict(
        stand={"from": number(0, longest, "touches the ground", "s"), "to": number(0, lambda: 2 * longest(), "leaves it; in a loop it may lie past `seconds`", "s"),
               "at": vector(None, None, 3, "point under the ankle in the world, its height is that of the ground there", "m"),
               "yaw": number(None, None, "direction of the toes, degrees to the left of +z", "deg", optional=True),
               "roll": vector(None, None, 2, "[how far the toes are up when it lands on the heel; negative it lands on the ball with the heel up. How far the heel is up when it leaves over the ball]", "deg", optional=True),
               "heel": number(None, None, "keeps the heel up all the time; negative the toes", "deg", optional=True),
               "knee": number(None, None, "degrees the knee points outward of the toes", "deg", optional=True)},
        air={"t": T, "at": vector(None, None, 3, "point under the ankle in the world", "m"),
             "yaw": number(None, None, "direction of the toes", "deg", optional=True),
             "pitch": number(None, None, "toes down, up when negative", "deg", optional=True),
             "knee": number(None, None, "degrees the knee points outward of the toes", "deg", optional=True)},
        free={"from": T, "to": number(0, lambda: 2 * longest(), "", "s")},
    ), "")) for foot, side in zip(FEET, SIDES)},
    lines=rows({"in": choice(("world", *HANDS), "space of the two points; in a hand x is out of the palm, y along the thumb, z along the fingers"),
                "from": vector(None, None, 3, "one end", "m"), "to": vector(None, None, 3, "other end", "m")}, None,
               "straight lines drawn into the pictures to check against: a held thing, an edge, a seat. They change nothing in the motion", optional=True),
)
TIMED = ("path", "hips", "chest", "head", "gaze", *HANDS)


# ---------------------------------------------------------------- check
def _clip(value, spec, path, ctx):
    if not isinstance(value, str) or value not in ctx["clips"]:
        fail(path, f"没有片段 {value}；已有 {', '.join(ctx['clips']) or '无'}")


def _curl(value, spec, path, ctx):
    if isinstance(value, list):
        check(value, vector(0, 1, 5, ""), path, ctx)
    else:
        real(value, 0, 1, path)


REFS = {"clip": _clip, "curl": _curl}


def problems(design: Any, clips: dict[str, dict] | None = None) -> list[SpecError]:
    """Everything that is wrong with a design. `clips`: id to at least {"seconds", "loop"} of those it may start from."""
    found: list[SpecError] = []
    with noting(found):
        _validate(design, clips or {}, found)
    return found


def _validate(design, clips, found):
    fields = {name: spec for name, spec in FORMAT.items() if name not in FEET}
    keys_of(design, FORMAT, [name for name, spec in FORMAT.items() if not spec.get("optional")], "design")
    ctx = {"refs": REFS, "null": False, "clips": clips, "found": found}
    for name, value in design.items():
        with noting(found):
            if name in fields:
                check(value, fields[name], name, ctx)
                continue
            if not isinstance(value, list) or not value:
                fail(name, tr("需要至少 {least} 项", least=1))
            for i, item in enumerate(value):
                check(item, FORMAT[name]["of"], f"{name}[{i}]", ctx)
    if found:
        return  # What follows compares fields with each other and needs them whole.
    seconds, loop = design["seconds"], design["loop"]
    for name in (*TIMED, "beats"):
        with noting(found):
            _in_order(design.get(name) or [], name, seconds, loop and name not in ("path", "beats"))
    if loop and design.get("path"):
        with noting(found):
            if design["path"][0]["t"] != 0 or abs(design["path"][-1]["t"] - seconds) > 1e-6:
                fail("path", "循环动作的路径要从 0 秒写到 seconds")
    for name in ("gaze", *HANDS):
        for i, key in enumerate(design.get(name) or []):
            with noting(found):
                _placed(key, f"{name}[{i}]", name)
    first = waits(design)
    circle = [part for part in first if part in first[part]]
    if circle:
        with noting(found):
            at = next(i for i, key in enumerate(design[circle[0]]) if key["in"] in circle)
            fail(f"{circle[0]}[{at}].in", f"{'、'.join(circle)} 互相等着对方：关键点写在彼此的空间里，而 head 的空间要等 gaze 定下来。让其中一个改用别的空间")
    for name in FEET:
        with noting(found):
            _feet(design.get(name) or [], name, seconds, loop)
    with noting(found):
        _started(design.get("clips") or [], clips, seconds)
    with noting(found):
        _jumping(design, seconds, loop)


def _in_order(keys, name, seconds, closes):
    last = -1.0
    for i, key in enumerate(keys):
        if key["t"] <= last or key["t"] > seconds:
            fail(f"{name}[{i}].t", f"时间必须递增，并且不超过 {seconds:g} 秒")
        if closes and key["t"] > seconds - 0.5 / FPS and keys[0]["t"] == 0:
            fail(f"{name}[{i}].t", "循环动作会自己接回 0 秒的关键点，去掉结尾这一个")
        last = key["t"]


def _placed(key, path, name):
    if key["in"] == name:
        fail(f"{path}.in", "不能以自己为参照")
    if key["in"] == FREE:
        extra = sorted(set(key) - {"t", "in", "ease"})
        if extra:
            fail(path, f"in 为 free 时不写 {', '.join(extra)}")
        return
    if "at" not in key:
        fail(path, "缺少字段 at")
    ways = [np.array(key[way], float) for way in ("thumb", "fingers") if way in key]
    if any(np.linalg.norm(way) < 1e-3 for way in ways):
        fail(path, "方向不能是零向量")
    if len(ways) == 2 and abs(np.dot(ways[0] / np.linalg.norm(ways[0]), ways[1] / np.linalg.norm(ways[1]))) > 0.999:
        fail(path, "thumb 和 fingers 在同一条直线上，看不出手掌朝哪边：两者之间要有角度，或只写一个")


def _feet(items, name, seconds, loop):
    last = -1.0
    for i, item in enumerate(items):
        path = f"{name}[{i}]"
        begin, end = (item["t"],) * 2 if item["type"] == "air" else (item["from"], item["to"])
        if begin <= last or begin > seconds or item["type"] != "air" and end <= begin:
            fail(path, f"各项的时间必须递增、不重叠，并在 {seconds:g} 秒内开始")
        if end > (seconds + _start(items[0]) if loop else seconds) + 1e-6:
            fail(path, "这一项结束得太晚：" + ("循环动作里不能盖过下一轮的第一项" if loop else f"动作只有 {seconds:g} 秒"))
        last = end


def _start(item):
    return item["t"] if item["type"] == "air" else item["from"]


def _started(rows_, clips, seconds):
    for i, row in enumerate(rows_):
        path = f"clips[{i}]"
        if row.get("speed") == 0:
            fail(f"{path}.speed", "速度须大于 0 才能从 from 到达 to")
        if i == 0 and row["at"] != 0:
            fail(f"{path}.at", "第一个片段从 0 秒开始")
        if i and row["at"] <= rows_[i - 1]["at"] or row["at"] >= seconds:
            fail(f"{path}.at", f"片段按时间排列，并在 {seconds:g} 秒内开始")
        length, loops = clips[row["clip"]]["seconds"], clips[row["clip"]]["loop"]
        if row["from"] >= row["to"] or row["from"] >= length or not loops and row["to"] > length + 0.5 / FPS:
            fail(path, f"这个片段长 {length:.2f} 秒" + ("，可以循环" if loops else "，不能循环") + "；from 要小于 to")


def _jumping(design, seconds, loop):
    last = -1.0
    for i, jump in enumerate(design.get("jumps") or []):
        path = f"jumps[{i}]"
        if jump["from"] <= last or jump["to"] <= jump["from"] or jump["to"] > seconds:
            fail(path, f"腾空按时间排列，to 大于 from，不超过 {seconds:g} 秒，并且在上一次落地之后才开始：胯在同一刻只能有一个速度，落地和再次离地不能是同一刻")
        last = jump["to"]
        for name in FEET:
            for k, item in enumerate(design.get(name) or []):
                for lap in ((0, seconds) if loop else (0,)):
                    if item["type"] == "stand" and item["from"] - lap < jump["to"] - 0.02 and item["to"] - lap > jump["from"] + 0.02:
                        fail(f"{name}[{k}]", f"{path} 从 {jump['from']:g} 到 {jump['to']:g} 秒腾空，脚不能同时站在地上")


# ---------------------------------------------------------------- in words
def _lines(fields):
    """Arms and legs are written out once for both sides. The feet are lists of objects with a type, which the shared table
    has no word for."""
    out = [fields_in_words({name: spec for name, spec in fields.items() if name not in (*HANDS, *FEET)}),
           fields_in_words({HANDS[0]: fields[HANDS[0]]}).replace(f"{HANDS[0]}?:", f"{'?, '.join(HANDS)}?:", 1)]
    first = FORMAT[FEET[0]]
    out.append(f"{'?, '.join(FEET)}?: list of 1 or more objects with type  // a leg each. {first['help'].split('. ', 1)[1]}\n"
               + "\n".join(f'  "{kind}":' + (f"  // {said}" if said else "") + "\n" + fields_in_words(rows_, 2)
                           for (kind, rows_), said in zip(first["of"]["options"].items(), (
                               "on the ground. The foot does not slide, and the heel comes up by itself where the leg is too short",
                               "a place it passes in the air. Between two stands it finds its own way over the ground",
                               "does what the clip or the standing body does"))))
    return "\n".join(out)


def _spot(joint):
    return "[" + ", ".join(f"{v:.2f}" for v in np.round(PLACE[joint], 2) + 0.0) + "]"


def body() -> str:
    """The measures of the body, read from its skeleton."""
    left = names_of("left")
    length = lambda a, b: float(np.linalg.norm(PLACE[b] - PLACE[a]))  # noqa: E731
    arm = length(left["UpperArm"], left["LowerArm"]) + length(left["LowerArm"], left["Hand"])
    leg = length(left["UpperLeg"], left["LowerLeg"]) + length(left["LowerLeg"], left["Foot"])
    return "\n".join([
        "Metres, seconds, degrees. y is up. At face 0 the body looks along +z and its left is +x, so its right hand is at negative x.",
        f"The body is 1.75 m tall. Standing, the left shoulder is at {_spot(left['UpperArm'])}, the left hip at {_spot(left['UpperLeg'])}, the eyes at "
        f"[0.00, {ORIGIN['head'][1] + 0.02:.2f}, 0.10], the ankle {PLACE[left['Foot']][1]:.2f} above the sole, the ball of the foot "
        f"{PLACE[left['ToeBase']][2] - PLACE[left['Foot']][2]:.2f} in front of it. Mirror x for the right side.",
        f"From the shoulder a straight arm reaches {arm + 0.09:.2f} to the middle of the fist, from the hip a straight leg {leg:.2f} to the ankle. "
        "Standing, the legs are nearly straight: a foot that is set down far from under the hip, or a hand that reaches low, gets there only when the hips come down or the trunk bends.",
        f"Relaxed, the hands hang at [±{HANG[0]:.2f}, {HANG[1]:.2f}, {HANG[2]:.2f}] and the feet stand at "
        f"[±{PLACE[left['Foot']][0]:.2f}, 0, {PLACE[left['Foot']][2]:.2f}].",
        "Spaces: path is the place on the ground under the body, turned to the direction it faces, so [0, 1.4, 0.5] stays half a metre in front of "
        "the chest wherever it goes. world stands still. "
        + ", ".join(f"{name} moves with the {name} and counts from {what}" for name, what in (
            ("hips", f"its middle ({ORIGIN['hips'][1]:.2f} high when standing)"), ("chest", f"between the shoulders ({ORIGIN['chest'][1]:.2f} high)"),
            ("head", f"between the eyes and the ears ({ORIGIN['head'][1]:.2f} high)")))
        + "; all three have x to the left, y up and z forward of that part. leftHand and rightHand move with the closed hand and count from its "
          "middle: x out of the palm, y along the thumb, z along the fingers. A second hand on the same handle is at [0, -0.11, 0].",
    ])


def contract() -> str:
    """The format as text for the model that designs."""
    return "\n".join([
        body(),
        "Every list of keys runs through its keys in one curve. " + " ".join(f"{name}: {what}." for name, what in curves.EASES.items()),
        "Parts have keys of their own, at times of their own. Before its first key a part is where that key has it, after the last one it stays there.",
        "A field marked ? may be left out.",
        "design: {", _lines(FORMAT), "}",
    ])


__all__ = ["FORMAT", "FEET", "FREE", "HANDS", "SpecError", "body", "check_fields", "contract", "problems"]
