"""The format of a sound design: its fields, the check, and the text that explains it to the model that designs."""

from __future__ import annotations

from typing import Any

from ..formats import (SpecError, check_fields, choice, curve, fail, fields_in_words, flag, group, integer, noting, number, real, ref, rows,
                       text, variant)

LONGEST = 120.0  # rendering holds the whole sound; this much takes 3 GB
LAYERS = 16  # of one sound; told to the model, which gets a design with more of them back at once
SILENT = -80.0  # dB; nothing is left at this gain
TOP = 20000.0  # Hz
PITCHED = ("tone", "hits", "clip")  # sources whose pitch can move
WITH_GAIN = ("peak", "shelf")

FORMAT = dict(
    seconds=number(0.02, LONGEST, "length. In a sound that plays once, what still rings or echoes at the end dies away after it by itself", "s"),
    loop=flag("true when it is played over and over: the end runs on into the beginning without a seam, and what rings past the end sounds on "
              "at the beginning"),
    loudness=number(-50, -6, "how loud the finished sound is: its loudest 0.4 s, or the whole of a loop. Peaks stay below -1 dB, so what lasts a few "
                    "hundredths of a second or is made of sharp clicks cannot get much above -24, one blow that falls quickly not much above -16", "LUFS"),
    marks=rows(dict(
        t=number(0, LONGEST, "when", "s"), name=text(24, "one or two words"), shows=text(200, "what is heard at that moment"),
        onset=flag("true when something has to begin audibly at t, within a few hundredths of a second. It is checked; what fades in slowly gets none", optional=True),
    ), 16, "the moments that carry the sound; they are drawn into the picture", optional=True),
    vary=group(dict(
        pitch=number(0, 12, "the whole sound higher or lower by up to this", "semitones", optional=True),
        gain=number(0, 12, "every layer louder or quieter, for itself", "dB", optional=True),
        time=number(0, 200, "every layer that does not start at 0 and every one of its `events` earlier or later, for itself", "ms", optional=True),
        tilt=number(0, 3, "the whole sound brighter or duller", "dB per octave", optional=True),
    ), "how far takes of the same sound differ, for things that are heard again and again. The first take is the design as written, the "
       "others are drawn within these limits. Noise and scatter differ between takes anyway", optional=True),
    space=group(dict(
        seconds=number(0.05, 12, "time in which its echo falls by 60 dB", "s"),
        damping=number(200, TOP, "above this frequency the echo dies away much faster: soft walls and air 2000, bare stone 8000", "Hz"),
        early=number(0, 200, "time until the first wall answers, 3 ms for every metre there and back", "ms"),
        amount=number(0, 1, "0 only the sound itself, 0.15 a place around it, 0.5 as much echo as sound, 1 only the echo"),
        repeat=group(dict(every=number(20, 2000, "", "ms"), fall=number(1, 40, "quieter with each time", "dB")),
                     "the sound comes back as a distinct echo, again and again", optional=True),
    ), "the place all layers sound in", optional=True),
    layers=rows(dict(
        name=text(None, "what is heard here in one or two words; every layer has a name of its own"),
        start=number(0, LONGEST, "when it begins, 0 when left out", "s", optional=True),
        seconds=number(0.001, LONGEST, "its length; left out it lasts to the end of the sound. Noise, tones and recordings stop at its end, so let `gain` "
                       "fall before; hits ring on. In a loop a layer as long as the loop never stops, and its curves run from their last key "
                       "back to the first", "s", optional=True),
        attack=number(0, 5000, "time in which it comes in. Left out it is there at once", "ms", optional=True),
        gain=curve(SILENT, 12, f"loudness over its length. 0 in all layers makes them about equally loud, whatever they are made of; {SILENT:g} is silence. "
                   "A straight line downward is the way things die away", "dB"),
        source=variant(dict(
            noise=dict(slope=number(-24, 12, "0 is an even hiss, -3 a full rush, -6 a dull rumble", "dB per octave")),
            tone=dict(
                pitch=curve(8, TOP, "its pitch, moving evenly in notes between the keys", "Hz"),
                harmonics=group(dict(slope=number(-36, 6, "how fast the overtones get weaker: -6 is a buzz, -12 soft, -24 nearly pure", "dB per octave"),
                                     odd=flag("only every second one: hollow", optional=True)),
                                "all whole multiples of the pitch up to the limit of hearing: anything that repeats, as strings, reeds, throats and motors do",
                                optional=True),
                partials=rows(dict(
                    ratio=number(0.05, 80, "frequency as a multiple of the pitch"),
                    gain=number(SILENT, 12, "", "dB"),
                    fade=number(0.005, 60, "time in which it falls by 60 dB from the start of the layer; left out it stays", "s", optional=True),
                ), 32, "single overtones instead of `harmonics`, for things whose overtones are no whole multiples or die away each at its own speed. "
                       "Without both it is one pure tone", optional=True),
                fm=group(dict(ratio=number(0.01, 20, "speed of the change as a multiple of the pitch. Whole numbers keep it a note, others make it clang; "
                                                      "0.5 is the roughness of a strained voice"),
                              index=curve(0, 30, "how much; 0 nothing, 1 warmer, 5 harsh")),
                         "the pitch itself changed at the speed of a tone, which makes many overtones", optional=True),
                spread=group(dict(voices=integer(2, 9, ""), cents=number(0.5, 200, "from the middle to the outermost one", "cents")),
                             "several of them slightly out of tune, which beat with each other", optional=True)),
            hits=dict(
                events=rows(dict(t=number(0, LONGEST, "from the start of the layer", "s"), gain=number(SILENT, 0, "0 when left out", "dB", optional=True),
                                 pitch=number(-60, 60, "higher or lower than written below", "semitones", optional=True)),
                            64, "every strike by itself. Either this or `rate`", optional=True),
                rate=curve(0, 2000, "strikes per second, the first one at the start of the layer when `uneven` is 0. Above about 30 even ones merge into a tone",
                           "Hz", optional=True),
                uneven=number(0, 3, "of `rate`: 0 the beat of a machine, 0.1 of a hand, 1 as chance has it, 2 in bursts and pauses", optional=True),
                strike=number(0.02, 80, "time of the contact: 0.05 steel on glass, 0.5 wood, 3 a fist or rubber. Longer is duller and softer", "ms"),
                modes=rows(dict(freq=number(15, TOP, "", "Hz"), gain=number(SILENT, 12, "", "dB"),
                                ring=number(0.001, 30, "time in which it falls by 60 dB", "s")),
                           24, "the tones the struck thing rings with. Solid things have several that are no multiples of each other, the high ones shorter",
                           optional=True),
                bend=number(-60, 60, "how far the modes move while they ring: down in a slack skin, up in a bubble", "semitones", optional=True),
                noise=group(dict(slope=number(-24, 12, "", "dB per octave"), ring=number(0.0005, 20, "time in which it falls by 60 dB", "s"),
                                 gain=number(SILENT, 24, "against the modes; 0 when there are none", "dB")),
                            "the unpitched part of each strike: what breaks, scrapes, splashes or gives way", optional=True),
                scatter=group(dict(
                    gain=number(0, 60, "each strike quieter by up to this", "dB", optional=True),
                    pitch=number(0, 48, "each one higher or lower by up to this: pieces of different sizes", "semitones", optional=True),
                    spot=number(0, 24, "each mode and the noise louder or quieter by up to this: struck at another spot", "dB", optional=True),
                    time=number(0, 500, "each of `events` earlier or later by up to this", "ms", optional=True),
                ), "how the strikes differ from each other", optional=True)),
            clip=dict(
                clip=ref("clip", "id from the list of clips", ""),
                **{"from": number(0, 86_400, "first second taken", "s"), "to": number(0, 86_400, "last second taken", "s")},
                speed=curve(0.05, 16, "how fast it plays, like a tape: 2 is twice as high and half as long. 1 when left out", "times", optional=True),
                reverse=flag("plays it backwards", optional=True),
                repeat=flag("starts it again at its end, crossfaded, for as long as the layer lasts", optional=True)),
        ), "what makes the sound: noise is moving air or water and everything torn or rubbed, tone everything that vibrates steadily, hits everything that "
           "is struck, breaks, drips, clicks or crackles, once or by the thousand, clip a recording"),
        resonances=rows(dict(
            freq=curve(15, TOP, "", "Hz"), q=number(0.5, 100, "how narrow: 1 wide, 5 a throat, 30 whistles"), gain=number(SILENT, 24, "", "dB"),
        ), 12, "what the source sounds through: a throat, a pipe, a box, a hull. Side by side, each lets its surroundings pass and holds back the rest", optional=True),
        filters=rows(dict(
            type=choice(("low", "high", "band", "peak", "shelf"), "low keeps what is below freq, high what is above it, both losing 12 dB per octave; band keeps the "
                        "surroundings; peak changes the surroundings by gain, shelf everything above"),
            freq=curve(15, TOP, "", "Hz"),
            q=number(0.3, 40, "0.7 when left out. More is narrower for band and peak, and lifts the edge of low and high", optional=True),
            gain=number(-48, 24, "only for peak and shelf", "dB", optional=True),
        ), 6, "one after the other, after the resonances. Two of the same type cut twice as steeply", optional=True),
        drive=number(0, 1, "overloaded: denser, rougher and brighter, up to torn apart. Lets low sounds be heard on small speakers", optional=True),
        moves=rows(dict(
            rate=curve(0.02, 200, "turns per second", "Hz"),
            shape=choice(("sine", "random", "square", "ramp"), "random goes to a new place with every turn, square jumps between both ends, ramp climbs and falls back at once"),
            pitch=curve(-60, 60, "", "semitones", optional=True),
            filter=curve(-60, 60, "all resonances and filters of the layer, which must have some", "semitones", optional=True),
            gain=curve(-80, 80, "dips by up to this much below `gain`", "dB", optional=True),
            pan=curve(-1, 1, "", optional=True),
            together=text(24, "random moves with the same word here go the same way in every layer that has the same start and length", optional=True),
        ), 6, "steady or random movement on top of the curves. One movement can carry several things at once, as a gust makes wind louder and brighter; "
              "each value says how far to both sides, a negative one goes the other way round", optional=True),
        pan=curve(-1, 1, "-1 left, 1 right, 0 when left out", optional=True),
        width=number(0, 1, "0 one point, which is what engines need to place a sound in the world; 1 all around. Spreads noise, the strikes of hits and the voices of "
                     "a tone; a recording is as wide as it was at 1. 0 when left out", optional=True),
        send=number(0, 1, "how much of `space.amount` reaches this layer, 1 when left out", optional=True),
    ), LAYERS, "they sound together"),
)


# ---------------------------------------------------------------- check
def _clip(value, spec, path, ctx):
    if not isinstance(value, str) or value not in ctx["clips"]:
        fail(path, f"没有片段 {value}；已有 {', '.join(ctx['clips']) or '无'}")


def problems(design: Any, clips: dict[str, dict] | None = None) -> list[SpecError]:
    """Everything that is wrong with a design. `clips`: id to at least {"seconds"} of the recordings it may use."""
    found: list[SpecError] = []
    with noting(found):
        check_fields(design, FORMAT, "design", {"refs": {"clip": _clip}, "null": False, "clips": clips or {}, "found": found})
    if found:
        return found  # What follows compares fields with each other and needs them whole.
    seconds, names = design["seconds"], set()
    for i, mark in enumerate(design.get("marks") or []):
        with noting(found):
            real(mark["t"], 0, seconds, f"design.marks[{i}].t")
    for i, layer in enumerate(design["layers"]):
        path = f"design.layers[{i}]"
        with noting(found):
            if layer["name"] in names:
                fail(f"{path}.name", "每个图层要有自己的名称")
        names.add(layer["name"])
        with noting(found):
            _placed(layer, path, seconds, design["loop"])
        for rule in (_hits, _tone, _taken, _moving, _filtered):
            with noting(found):
                rule(layer, path, clips or {})
        if design["loop"] and fills(layer, seconds):
            with noting(found):
                _closed(layer, path)
    return found


def length(layer: dict, seconds: float) -> float:
    return layer["seconds"] if layer.get("seconds") is not None else seconds - (layer.get("start") or 0)


def fills(layer: dict, seconds: float) -> bool:
    """In a loop: whether the layer never stops."""
    return length(layer, seconds) >= seconds - 1e-9


def _placed(layer, path, seconds, loop):
    if (layer.get("start") or 0) >= seconds:
        fail(f"{path}.start", f"声音只有 {seconds:g} 秒")
    end = length(layer, seconds) + (0 if loop else layer.get("start") or 0)
    if end > seconds + 1e-6:
        fail(f"{path}.seconds", f"图层在 {end:g} 秒才结束，声音只有 {seconds:g} 秒")
    for i, event in enumerate(layer["source"].get("events") or []):
        if event["t"] >= length(layer, seconds):
            fail(f"{path}.source.events[{i}].t", f"图层只有 {length(layer, seconds):g} 秒")


def _hits(layer, path, _):
    source = layer["source"]
    if source["type"] != "hits":
        return
    if (source.get("events") is None) == (source.get("rate") is None):
        fail(f"{path}.source", "events 和 rate 要写且只写一个")
    if source.get("uneven") is not None and source.get("rate") is None:
        fail(f"{path}.source.uneven", "只和 rate 一起用；events 用 scatter.time")
    if (source.get("scatter") or {}).get("time") is not None and source.get("events") is None:
        fail(f"{path}.source.scatter.time", "只和 events 一起用；rate 用 uneven")
    if source.get("modes") is None and source.get("noise") is None:
        fail(f"{path}.source", "modes 和 noise 至少写一个")


def _tone(layer, path, _):
    source = layer["source"]
    if source["type"] == "tone" and source.get("harmonics") is not None and source.get("partials") is not None:
        fail(f"{path}.source", "harmonics 和 partials 只能写一个")


def _taken(layer, path, clips):
    source = layer["source"]
    if source["type"] != "clip":
        return
    known = clips[source["clip"]]["seconds"]
    if source["from"] >= source["to"] or source["to"] > known + 0.01:
        fail(f"{path}.source", f"这个片段长 {known:.2f} 秒；from 要小于 to，to 不能超过它")


def _moving(layer, path, _):
    kind = layer["source"]["type"]
    for i, move in enumerate(layer.get("moves") or []):
        where = f"{path}.moves[{i}]"
        if all(move.get(key) is None for key in ("pitch", "filter", "gain", "pan")):
            fail(where, "至少写 pitch、filter、gain、pan 中的一个")
        if move.get("pitch") is not None and kind not in PITCHED:
            fail(f"{where}.pitch", f"{kind} 没有音高；要改变它的高低请用 filter")
        if move.get("filter") is not None and not layer.get("filters") and not layer.get("resonances"):
            fail(f"{where}.filter", "这一层没有 resonances 或 filters")
        if move.get("together") is not None and move["shape"] != "random":
            fail(f"{where}.together", "只和 random 一起用；其他形状同样的 rate 本来就同步")


def _filtered(layer, path, _):
    for i, one in enumerate(layer.get("filters") or []):
        if (one.get("gain") is not None) != (one["type"] in WITH_GAIN):
            fail(f"{path}.filters[{i}].gain", f"{' 和 '.join(WITH_GAIN)} 需要 gain，其他类型不写")


def curves(layer):
    """(path, curve) of everything in a layer that runs over its length."""
    source = layer["source"]
    yield from ((f".{key}", layer[key]) for key in ("gain", "pan") if key in layer)
    yield from ((f".source.{key}", source[key]) for key in ("pitch", "rate", "speed") if key in source)
    if source.get("fm"):
        yield ".source.fm.index", source["fm"]["index"]
    for name in ("resonances", "filters"):
        yield from ((f".{name}[{i}].freq", row["freq"]) for i, row in enumerate(layer.get(name) or []))
    for i, move in enumerate(layer.get("moves") or []):
        yield from ((f".moves[{i}].{key}", move[key]) for key in ("rate", "pitch", "filter", "gain", "pan") if key in move)


def _closed(layer, path):
    for where, keys in curves(layer):
        if isinstance(keys, list) and keys[0][0] == 0 and keys[-1][0] == 1 and keys[0][1] != keys[-1][1]:
            fail(path + where, "这一层一直在循环，1 和 0 是同一时刻，两处的值要相同；也可以去掉结尾这个关键点")
    if layer.get("attack") is not None:
        fail(f"{path}.attack", "这一层一直在循环，没有开头；要让它渐入渐出请用 gain")
    if any(row.get("fade") is not None for row in layer["source"].get("partials") or []):
        fail(f"{path}.source.partials", "这一层一直在循环，不能用 fade")


# ---------------------------------------------------------------- in words
def contract() -> str:
    """The format as text for the model that designs."""
    return "\n".join([
        "Times are seconds from the start of the sound unless a unit is given; levels are dB. A curve is one number, or a list of keys "
        "[[u, value], ...] with u from 0 to 1 over the length of its layer; between two keys it runs straight, in octaves for frequencies.",
        "A layer is worked out in this order: source, resonances, filters, drive, gain, pan, space.",
        "A field marked ? may be left out.",
        "design: {", fields_in_words(FORMAT), "}",
    ])


def tables() -> dict[str, Any]:
    """The format for a panel."""
    return {"fields": FORMAT, "silent": SILENT, "pitched": list(PITCHED), "withGain": list(WITH_GAIN)}
