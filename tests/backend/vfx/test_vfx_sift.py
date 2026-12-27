"""Which parts of a change stay. The pictures are squares, one for every layer; how a design is drawn and compiled is stood in for."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from core_daemon.const import const
from core_daemon.formats import SpecError
from core_daemon.vfx import against, parts, sift

TOTAL, VIEW = 40, {"part": [0, 0, 1, 1], "down": 0, "width": 8.0, "aim": 0.0, "quiet": None}


def layer(ident, at, *, first=0, frames=TOTAL, bright=1.0, **more):
    """A square in column `at` of ten, for as long as it is there."""
    return {"id": ident, "name": ident, "phase": "main", "at": at, "first": first, "frames": frames, "bright": bright, **more}


def design(*layers, textures=None, phases=("main",), **fields):
    return {"design": {"color": "#ffffff", "phases": [{"id": one, "frames": TOTAL} for one in phases], **fields}, "layers": list(layers),
            **({"textures": textures} if textures else {})}


class Compiled:
    def __init__(self, graph):
        phases = [phase["id"] for phase in graph["design"]["phases"]]
        for row in graph["layers"]:
            if row["phase"] not in phases:
                raise SpecError("layers", "no such phase")
            for key, held in (("texture", graph.get("textures") or {}), ("behind", {one["id"] for one in graph["layers"]}),
                              ("marker", graph["design"].get("markers") or {})):
                if key in row and row[key] not in held:
                    raise SpecError("layers", f"no such {key}")
        self.graph = graph
        self.header = {"total": TOTAL, "markers": {}, "phases": [{"id": "main", "frames": TOTAL, "repeats": 1, "loop": False, "tail": 0, "travel": [0, 0, 0], "draws": [
            {"type": "sprite", "layer": row["id"], "first": row["first"], "frames": row["frames"]} for row in graph["layers"]]}]}

    def pack(self):
        return json.dumps(self.graph).encode()


def drawn(graph, frame, size=(160, 90), daylight=0.0):
    wide, high = size
    out = np.full((high, wide, 3), 12 + 60 * max(0.0, daylight + 1) / 2, float)
    for row in graph["layers"] if frame >= 0 else ():
        if row["first"] <= frame < row["first"] + row["frames"]:
            x = round(row["at"] * wide / 10)
            out[high // 3: 2 * high // 3, x: x + wide // 10] += 220 * row["bright"] * graph["design"].get("radius", 1.0)
    return np.clip(out, 0, 255).astype(np.uint8)


@pytest.fixture
def filmed(monkeypatch):
    """The stage: which frames of which designs were `taken`, on a clock on which `each` picture takes so many seconds."""
    taken, clock = [], SimpleNamespace(now=0.0, each=0.0)

    @contextmanager
    def stage(*, effects, check_cancelled):
        on = [json.loads(effects[0].data)]

        def capture(frame, wide, high, *, eye, target, figures, daylight, only=None):
            clock.now += clock.each
            taken.append((frame, on[0]))
            return against.encoded(Image.fromarray(drawn(on[0], frame, (wide, high), daylight)))

        def change(effect, i=0):
            check_cancelled()
            on[0] = json.loads(effect.data)

        capture.change = change
        yield capture

    monkeypatch.setattr(sift.stage, "stage", stage)
    monkeypatch.setattr(sift.time, "monotonic", lambda: clock.now)
    return SimpleNamespace(taken=taken, clock=clock)


def test_a_change_falls_into_its_parts_and_they_make_it_again():
    old = design(layer("a", 1), layer("b", 2), textures={"x": {"prompt": "1"}}, seed=1)
    new = design(layer("a", 3), layer("c", 2), textures={"y": {"prompt": "2"}}, seed=2, radius=0.5)
    change = parts.between(old, new)
    single = [part for _, part in sift.singles(change)]
    assert len(single) == 7 and all(sum(len(value) if isinstance(value, list) else sum(len(v) if key == "remove" else 1 for v in value.values()) for key, value in one.items()) == 1 for one in single)
    again = old
    for part in single:
        again, wrong = parts.put(part, again)
        assert not wrong
    assert parts.between(old, again) == {key: value for key, value in change.items() if key != "order"} and math.isclose(again["design"]["radius"], 0.5)


def test_every_part_can_be_taken_back():
    old = design(layer("a", 1), layer("b", 2), textures={"x": {"prompt": "1"}, "z": {"prompt": "3"}}, seed=1)
    new = design(layer("a", 3), layer("c", 2), textures={"y": {"prompt": "2"}, "z": {"prompt": "4"}}, seed=2, radius=0.5)
    graph, kept = new, []
    for _, part in sift.singles(parts.between(old, new)):
        if back := sift._back(part, old):
            graph, wrong = parts.put(back, graph)
            assert not wrong
        else:
            kept.append(part)
    assert kept == [{"design": {"radius": 0.5}}], "nothing says how to take a field away"
    assert graph["layers"] == old["layers"] and graph["textures"] == old["textures"] and graph["design"]["seed"] == 1


def against_still(tmp_path, old, new, wanted, **options):
    """What stays of a change when the fourth frame is held to a picture of the `wanted` design, and what the log says."""
    ref, said = tmp_path / "target.png", []
    Image.fromarray(drawn(wanted, 4)).save(ref)
    check = {**VIEW, "picture": 1, "type": "match", "target": {"type": "composite"}, "required": True,
             "frame": 4, "daylight": 0, "mask": "none", "limits": {"brightness": 0.01}}
    return sift.snapshots(old, new, [check], {1: str(ref)}, Compiled, check_cancelled=options.get("check_cancelled", lambda: None), log=said.append), said


def test_still_sifting_keeps_helpful_edits_at_the_declared_frame_only(filmed, tmp_path):
    old = design(layer("left", 2), layer("right", 8))
    new = design(layer("left", 1), layer("right", 6))
    wanted = design(layer("left", 1), layer("right", 8))
    out, said = against_still(tmp_path, old, new, wanted)
    assert out.graph == wanted and len(out.left) == 1 and out.left[0]["change"] == {"layers": [new["layers"][1]]} and not said
    assert {frame for frame, _ in filmed.taken} == {4}


def test_a_change_of_one_part_is_not_looked_through(filmed, tmp_path):
    old, new = design(layer("left", 2)), design(layer("left", 6))
    out, _ = against_still(tmp_path, old, new, old)
    assert out.graph == new and not out.left and not filmed.taken


def test_what_refers_to_a_layer_that_is_harmful_keeps_it(filmed, tmp_path):
    """A layer that another new one names cannot be taken out alone."""
    old = design(layer("stays", 1))
    new = design(layer("stays", 1), layer("harms", 5), layer("needs", 8, behind="harms", bright=0.0))
    out, _ = against_still(tmp_path, old, new, old)
    assert [row["id"] for row in out.graph["layers"]] == ["stays", "harms", "needs"] and not out.left


def test_a_slow_computer_looks_at_fewer_parts_and_says_so(filmed, tmp_path):
    old, new = design(*(layer(name, at) for at, name in enumerate("abcd"))), design(*(layer(name, at + 5) for at, name in enumerate("abcd")))
    filmed.clock.each = const("wait.effect_parts") / 2.5
    out, said = against_still(tmp_path, old, new, old)
    assert len(out.left) == 2 and any("2 处" in text and "逐项" in text for text in said), said


def test_a_run_that_is_stopped_stops_here_too(filmed, tmp_path):
    def stops():
        if len(filmed.taken) >= 2:
            raise KeyboardInterrupt

    old, new = design(layer("a", 1), layer("b", 2)), design(layer("a", 5), layer("b", 6))
    with pytest.raises(KeyboardInterrupt):
        against_still(tmp_path, old, new, old, check_cancelled=stops)
