"""Which parts of a change stay. The films are squares, one for every layer; how a design is drawn and compiled is stood in for."""

from __future__ import annotations

import copy
import json
import math
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from core_daemon import const
from core_daemon.formats import SpecError
from core_daemon.vfx import against, film, parts, sift

TOTAL, FRAMES, VIEW = 40, 30, {"part": [0, 0, 1, 1], "down": 0, "width": 8.0, "aim": 0.0, "quiet": None}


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
    """`filmed(wanted)` makes that design the reference; what was filmed of the others is in `filmed.taken`."""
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

    def reference(wanted):
        monkeypatch.setattr(film, "frames", lambda path: ((at / FRAMES, drawn(wanted, at)) for at in range(TOTAL)))
        return [against.Film("clip.mp4", [])]

    monkeypatch.setattr(sift.stage, "stage", stage)
    monkeypatch.setattr(sift.time, "monotonic", lambda: clock.now)
    reference.taken, reference.clock = taken, clock
    return reference


def sifted(old, new, films, **options):
    before = copy.deepcopy((old, new))
    out = sift.sift(old, new, films, VIEW, Compiled, **options)
    assert (old, new) == before, "neither design is touched"
    return out


def ids(graph):
    return [row["id"] for row in graph["layers"]]


def test_one_part_that_goes_too_far_does_not_take_the_others_with_it(filmed):
    wanted = design(layer("left", 1), layer("middle", 4), layer("right", 7))
    old = design(layer("left", 1, bright=0.3), layer("middle", 4, bright=0.3))
    new = design(layer("left", 1), layer("middle", 4), layer("right", 7), layer("flood", 2, bright=1.0), layer("glare", 5))
    out = sifted(old, new, filmed(wanted))
    assert out.graph == wanted and out.parts == 5
    assert [one["change"] for one in out.left] == [{"layers": [new["layers"][3]]}, {"layers": [new["layers"][4]]}] and all(one["farther"] > 1 for one in out.left)


def test_what_helped_at_first_and_is_too_much_beside_what_came_after_it_goes_again(filmed):
    wanted = design(layer("left", 1), layer("right", 7), radius=0.5)
    old = design(layer("left", 1), radius=0.5)
    new = design(layer("left", 1), layer("echo", 7, bright=0.3), layer("right", 7), radius=0.5)
    out = sifted(old, new, filmed(wanted))
    assert out.graph == wanted and [one["change"] for one in out.left] == [{"layers": [new["layers"][1]]}] and out.left[0]["farther"] > 1


def test_of_what_goes_again_it_is_told_when_it_was_nearer_and_when_farther(filmed):
    """What stays too long is right while the reference shows it. What the reference never shows is never right."""
    wanted = design(layer("left", 1), layer("middle", 4, first=10, frames=10), layer("right", 7))
    new = design(layer("left", 1), layer("middle", 4, first=10, frames=30), layer("right", 7), layer("flood", 2, first=25, frames=15, bright=0.6))
    out = sifted(design(layer("left", 1)), new, filmed(wanted))
    told = {one["change"]["layers"][0]["id"]: one for one in out.left}
    assert set(told) == {"middle", "flood"} and ids(out.graph) == ["left", "right"]
    (nearer, farther), = told["middle"]["moments"]
    assert nearer["farther"] < 0 < farther["farther"] and nearer["farther"] + farther["farther"] == pytest.approx(told["middle"]["farther"], abs=0.3)
    assert nearer["seconds"] == pytest.approx([10 / FRAMES, 19 / FRAMES], abs=0.05) and farther["seconds"] == pytest.approx([20 / FRAMES, 39 / FRAMES], abs=0.05)
    assert abs(nearer["brighter"]) < 0.02 and farther["brighter"] > 0.2
    (always,), = told["flood"]["moments"]
    assert always["seconds"] == pytest.approx([25 / FRAMES, 39 / FRAMES], abs=0.05) and always["farther"] > 0 and always["brighter"] > 0.1


def test_what_a_part_is_called_makes_no_difference(filmed):
    names = {"left": "zz", "right": "a flood that is far too bright", "flood": "right"}
    called = lambda graph: {**graph, "layers": [{**row, "id": names.get(row["id"], row["id"]), "name": "good"} for row in graph["layers"]]}
    wanted, old = design(layer("left", 1), layer("right", 7)), design(layer("left", 1, bright=0.3))
    new = design(layer("left", 1), layer("right", 7), layer("flood", 4))
    assert sifted(called(old), called(new), filmed(wanted)).graph == called(wanted)


def test_a_change_of_which_every_part_helps_stays_whole_and_one_that_only_harms_goes(filmed):
    wanted = design(layer("left", 1), layer("right", 7))
    old = design(layer("left", 3, bright=0.5), layer("rest", 5))
    out = sifted(old, wanted, filmed(wanted))
    assert out.graph == wanted and out.parts == 3 and out.left == []
    worse = design(layer("left", 5), layer("right", 7, bright=0.1), layer("more", 3))
    out = sifted(wanted, worse, filmed(wanted))
    assert out.graph == wanted and len(out.left) == out.parts == 3


def test_what_cannot_be_seen_in_the_film_stays_as_it_was_designed(filmed):
    wanted = design(layer("left", 1))
    old, new = design(layer("left", 1), layer("spare", 1, frames=0)), design({**layer("left", 1), "name": "Renamed"}, layer("spare", 1, frames=0, bright=0.2), seed=7)
    out = sifted(old, new, filmed(wanted))
    assert out.graph == new and out.left == []


def test_new_textures_and_markers_come_with_what_names_them(filmed):
    wanted = design(layer("left", 1), layer("right", 7))
    old = design(layer("left", 1))
    new = design(layer("left", 1), layer("right", 7, texture="soft", marker="hit"), layer("flood", 4, texture="hard"),
                 textures={"soft": {"prompt": "x"}, "hard": {"prompt": "y"}}, markers={"hit": {"frame": 3}, "end": {"frame": 9}})
    out = sifted(old, new, filmed(wanted))
    assert ids(out.graph) == ["left", "right"] and set(out.graph["textures"]) == {"soft"}, "a texture nobody uses would only cost memory"
    assert out.graph["design"]["markers"] == new["design"]["markers"], "a moment with a name is there for the game too"


def test_parts_that_only_go_together_are_tried_together(filmed):
    wanted = design(layer("left", 1), layer("right", 7), layer("top", 4))
    old = design(layer("left", 1), layer("top", 4, bright=0.2))
    # "right" is behind a layer that is not there yet when its turn comes, and that one is there only with a phase that changes too.
    new = design(layer("left", 1), layer("right", 7, behind="last"), layer("last", 9, frames=0, phase="more"), layer("top", 4), phases=("main", "more"))
    out = sifted(old, new, filmed(wanted))
    assert out.graph == new and out.left == []


def test_what_refers_to_a_layer_that_was_left_out_says_that_it_cannot_be_alone(filmed):
    old, wanted = design(layer("left", 1), layer("top", 4)), design(layer("left", 1), layer("top", 4))
    new = design(layer("left", 1, bright=0.9), layer("top", 4), layer("flood", 6), layer("tail", 8, behind="flood"))
    out = sifted(old, new, filmed(wanted))
    assert ids(out.graph) == ["left", "top"] and {one["change"]["layers"][0]["id"] for one in out.left} >= {"flood", "tail"}


def test_the_order_of_the_new_design_holds_for_what_is_there(filmed):
    wanted = design(layer("c", 7), layer("a", 1), layer("b", 4))
    old = design(layer("a", 1), layer("b", 4), layer("old", 0, frames=0))
    new = design(layer("c", 7), layer("flood", 9), layer("a", 1), layer("b", 4), layer("old", 0, frames=0))
    assert ids(sifted(old, new, filmed(wanted)).graph) == ["c", "a", "b", "old"]


def test_only_the_moments_at_which_a_layer_is_there_are_filmed_for_it(filmed):
    wanted = design(layer("all", 1), layer("short", 4, first=10, frames=4), layer("tied", 6, first=20, frames=3, behind="short"))
    old = copy.deepcopy(wanted)
    old["layers"][1]["bright"] = 0.4
    new = copy.deepcopy(old)
    new["layers"][1]["bright"], new["design"]["radius"] = 1.0, 0.5
    out = sifted(old, new, filmed(wanted))
    assert out.graph == wanted
    with_short = {frame for frame, graph in filmed.taken if graph == wanted}
    assert with_short == {*range(10, 14), *range(20, 23)}, "with the layer that is bound to it"


def test_a_slow_computer_looks_at_less_and_says_so(filmed):
    wanted = design(*(layer(f"l{i}", i) for i in range(8)))
    old = design(*(layer(f"l{i}", i, bright=0.3) for i in range(8)))
    new = design(*(layer(f"l{i}", i) for i in range(8)), layer("flood", 9))
    room, said = const.const("wait.effect_parts"), []
    filmed.clock.each = room / 250
    out = sifted(old, new, filmed(wanted), log=said.append)
    assert out.graph == wanted and any("帧" in text and "运行限制" in text for text in said)
    assert filmed.clock.now < 1.3 * room
    # Slower still: what there is no time for is looked at all together, and stays out when that brings nothing.
    filmed.clock.now, filmed.clock.each = 0.0, room / 90
    said.clear()
    out = sifted(old, new, filmed(wanted), log=said.append)
    assert any("合在一起" in text for text in said) and filmed.clock.now < 1.6 * room
    assert sum(row["bright"] == 1.0 for row in out.graph["layers"]) > 1


def test_a_run_that_is_stopped_stops_here_too(filmed):
    asked = iter(range(60))

    def check():
        if next(asked) == 50:
            raise RuntimeError("stopped")

    wanted = design(*(layer(f"l{i}", i) for i in range(9)))
    with pytest.raises(RuntimeError, match="stopped"):
        sift.sift(design(*(layer(f"l{i}", i, bright=0.3) for i in range(9))), wanted, filmed(wanted), VIEW, Compiled, check_cancelled=check)


def test_a_change_of_one_part_is_not_looked_through(filmed):
    new = design(layer("left", 5))
    out = sifted(design(layer("left", 1)), new, filmed(design(layer("left", 1))))
    assert out.graph == new and not filmed.taken, "the preview films it anyway"


def test_the_whole_change_stays_when_it_is_nearer_than_what_was_found_part_by_part(filmed, monkeypatch):
    """Two parts of which each alone is farther away."""
    wanted = design(layer("a", 6), layer("b", 2))
    old, new = design(layer("a", 2), layer("b", 6)), design(layer("a", 6), layer("b", 2))
    old["design"]["radius"] = new["design"]["radius"] = 0.4  # one square on the other is brighter than one beside the other
    wanted["design"]["radius"] = 0.4
    old["layers"][0]["bright"] = new["layers"][0]["bright"] = wanted["layers"][0]["bright"] = 0.8
    out = sifted(old, new, filmed(wanted))
    assert out.graph["layers"] == new["layers"]


def test_a_change_falls_into_its_parts_and_they_make_it_again():
    old = design(layer("a", 1), layer("b", 2), textures={"x": {"prompt": "1"}}, seed=1)
    new = design(layer("a", 3), layer("c", 2), textures={"y": {"prompt": "2"}}, seed=2, radius=0.5)
    change = parts.between(old, new)
    single = [part for _, part in sift.singles(change)]
    assert len(single) == 7 and all(sum(len(value) if isinstance(value, list) else sum(len(v) if key == "remove" else 1 for v in value.values()) for key, value in one.items()) == 1 for one in single)
    again, wrong = parts.put(sift._together(single), old)
    assert not wrong and again == new and math.isclose(again["design"]["radius"], 0.5)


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


def test_still_sifting_keeps_helpful_edits_at_the_declared_frame_only(filmed, tmp_path):
    old = design(layer("left", 2), layer("right", 8))
    new = design(layer("left", 1), layer("right", 6))
    wanted = design(layer("left", 1), layer("right", 8))
    ref = tmp_path / "target.png"
    Image.fromarray(drawn(wanted, 4)).save(ref)
    check = {**VIEW, "picture": 1, "type": "match", "target": {"type": "composite"}, "required": True,
             "frame": 4, "daylight": 0, "mask": "none", "limits": {"brightness": 0.01}}
    out = sift.snapshots(old, new, [check], {1: str(ref)}, Compiled, check_cancelled=lambda: None, log=print)
    assert out.graph == wanted and len(out.left) == 1
    assert {frame for frame, _ in filmed.taken} == {4}
