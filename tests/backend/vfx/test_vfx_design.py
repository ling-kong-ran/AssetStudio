"""The planner of effects with fixed answers of the model: what is asked, what is accepted, what goes back."""

import copy
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from places import TESTS

from core_daemon import const, designing, input_checks
from core_daemon.store import Problem
from core_daemon.vfx import against, cutout, design, gas, measure, parts, schema

FIXTURES = TESTS / "fixtures/vfx"


def fixture(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))["graph"]


def answer(graph, /, **changes):
    phase = graph["design"]["phases"][0]["id"]
    beats = [{"phase": phase, "frame": 0, "shows": "begins"}, {"phase": phase, "frame": 2, "shows": "peaks"}]
    return {"title": "Title", "category": schema.CATEGORIES[0], "beats": beats, "graph": design.without_pictures(graph), **changes}


def change(before, after, **changes):
    """The answer that turns one design into the other."""
    return answer(after, graph=parts.between(*(design.without_pictures(graph) for graph in (before, after))), **changes)


class Model:
    def __init__(self, *answers):
        self.answers, self.questions = list(answers), []

    def __call__(self, question):
        self.questions.append(question)
        return copy.deepcopy(self.answers[min(len(self.questions), len(self.answers)) - 1])


@pytest.fixture(autouse=True)
def connected(monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)


def test_a_design_that_fits_is_returned_unchanged():
    g = fixture("lightning")
    model = Model(answer(g))
    out = design.plan(None, "anything", invoke=model)
    assert out["graph"] == g and out["calls"] == 1 and out["color"] == g["design"]["color"]
    assert schema.contract() in model.questions[0]


def test_a_computer_without_a_graphics_card_gets_the_same_design_and_a_warning(monkeypatch, tmp_path):
    from test_vfx_gas import STEAM, design as steam

    monkeypatch.setattr(gas, "_library", [SimpleNamespace(root=tmp_path)])
    for graph, warned in ((fixture("lightning"), False), (steam(STEAM), True)):
        out, asked = {}, {}
        for card in ("", "no adapter"):
            monkeypatch.setattr(gas, "_card", [card])
            model = Model(answer(graph))
            monkeypatch.setattr(gas, "_computed", lambda work, seconds, card=card: card)
            out[card], asked[card] = design.plan(None, "anything", invoke=model), model.questions
            out[card]["warned"] = design.unsimulated(out[card]["graph"])
        assert asked[""] == asked["no adapter"] and '"simulated"' in asked[""][0], "the model is asked the same"
        assert out[""]["graph"] == out["no adapter"]["graph"] == graph
        assert not out[""]["warned"] and [("no adapter" in n) for n in out["no adapter"]["warned"]] == [True] * warned


def test_a_sheet_shows_every_picture_as_large_as_it_allows(subtests):
    for shapes, columns in [
        ([(960, 270)] * 16, 2), ([(1280, 720)] * 16, 3), ([(720, 1280)] * 16, 6), ([(500, 500)], 1), ([(640, 360)] * 2, 1)]:
        with subtests.test(shapes=shapes[0], count=len(shapes)):
            colours, pictures = [(255, 0, 0), (0, 255, 0), (0, 0, 255)], []
            for i, size in enumerate(shapes):
                data = io.BytesIO()
                Image.new("RGB", size, colours[i % 3]).save(data, "PNG")
                pictures.append(designing.Picture("x", data.getvalue()))
            with Image.open(io.BytesIO(designing.sheet(pictures))) as im:
                assert max(im.size) <= designing.SHEET
                assert round(designing._columns(shapes, designing.SHEET)[0]) == columns
                areas = [(np.asarray(im.convert("RGB")) == colour).all(-1).mean() for colour in colours[:len(shapes)]]
            assert min(areas) > 0 and (len(shapes) < 3 or sum(areas) > 0.6)
            assert designing.sheet([]) is None


def test_the_result_follows_the_answer_and_never_the_words():
    g = fixture("shield")
    results = [design.plan(None, words, invoke=Model(answer(g)))["graph"]
               for words in ("fire", "no fire at all, at 2 s and again at 5 s", "火焰护盾", "shield without lightning")]
    assert all(r == g for r in results)
    other = design.plan(None, "fire", invoke=Model(answer(fixture("weather"))))["graph"]
    assert other != g


def test_every_problem_goes_back_in_one_question():
    g = fixture("lightning")
    broken = answer(g)
    broken["graph"]["design"]["radius"] = -1
    broken["graph"]["layers"][0]["width"] = "wide"
    del broken["graph"]["layers"][3]["life"]
    model, asked = Model(broken, answer(g)), []
    out = design.plan(None, "x", invoke=model, on_call=asked.append)
    assert out["calls"] == 2 and asked == [0, 1] and "1" in out["notices"][0]
    correction = model.questions[1]
    assert all(place in correction for place in ("design.radius", "layers[0].width", "layers[3]"))


def test_a_model_that_never_gets_it_right_is_an_error_after_a_fixed_number_of_calls():
    broken = answer(fixture("lightning"))
    broken["graph"]["layers"][0]["kind"] = "sparkle"
    model = Model(broken)
    with pytest.raises(input_checks.InputError) as caught:
        design.plan(None, "x", invoke=model)
    assert len(model.questions) == 1 + const.const("again.answer") and "layers[0].kind" in caught.value.user_message


def test_a_design_that_does_not_compile_goes_back():
    g = fixture("lasting_aura")
    broken = answer(g)
    next(l for l in broken["graph"]["layers"] if l["kind"] != "particles")["length"] += 5
    model = Model(broken, answer(g))
    assert design.plan(None, "x", invoke=model)["calls"] == 2


def test_a_picture_that_could_not_be_ordered_goes_back():
    from vfx_designs import textured

    good = textured("lightning")["graph"]
    good["textures"]["ramp"].pop("url")
    layer = next(l for l in good["layers"] if (l.get("look") or {}).get("mask", {}).get("type") == "image")
    unused = {**good, "textures": {**good["textures"], "spare": {"prompt": "a star"}}}
    two = {**good, "layers": [*good["layers"], {**layer, "id": "other", "look": {**layer["look"], "mask": {**layer["look"]["mask"], "grid": [2, 2]}}}]}
    for broken, place in ((unused, "textures.spare"), (two, "textures.ramp")):
        model = Model(answer(broken), answer(good))
        assert design.plan(None, "x", invoke=model)["calls"] == 2 and place in model.questions[1]


def test_the_names_a_game_uses_are_asked_for_and_checked():
    held = fixture("held_lines")
    named = copy.deepcopy(held)
    named["design"]["markers"]["impact"] = {"phase": "on", "frame": 3}
    renamed = json.loads(json.dumps(named).replace('"a"', '"tip"'))
    model = Model(answer(held), answer(named), answer(renamed))
    out = design.plan(None, "x", points=["tip", "b"], markers=["impact"], invoke=model)
    assert out["graph"] == renamed and out["calls"] == 3
    assert '"requiredPoints":["tip","b"]' in model.questions[0] and '"requiredMarkers":["impact"]' in model.questions[0]
    assert "impact" in model.questions[1].split("# Correction")[1] and "tip" in model.questions[2].split("# Correction")[1].split("Your last answer:")[0]
    plain = Model(answer(held))
    design.plan(None, "x", invoke=plain)
    assert "requiredPoints" not in plain.questions[0] and "requiredBodies" not in plain.questions[0]


def test_the_models_a_game_gives_are_asked_for_by_name_and_checked():
    covering = fixture("on_a_body")
    renamed = json.loads(json.dumps(covering).replace('"a"', '"wearer"'))
    model = Model(answer(covering), answer(renamed))
    out = design.plan(None, "x", bodies=["wearer"], invoke=model)
    assert out["graph"] == renamed and out["calls"] == 2 and '"requiredBodies":["wearer"]' in model.questions[0]
    assert "wearer" in model.questions[1].split("# Correction")[1].split("Your last answer:")[0]


def test_locked_parts_survive_any_answer():
    before = fixture("melee_slash")
    before["layers"][1]["locked"] = True
    before["design"]["locks"] = ["radius"]
    after = copy.deepcopy(before)
    after["layers"][1]["width"] = 0.5
    after["layers"][0]["width"] = 0.7
    after["design"]["radius"] = 9
    out = design.plan(None, "x", revision="bigger", previous=before, invoke=Model(change(before, after)))["graph"]
    assert out["layers"][1] == before["layers"][1] and out["design"]["radius"] == before["design"]["radius"]
    assert out["layers"][0]["width"] == 0.7
    gone = copy.deepcopy(before)
    del gone["layers"][1]
    model = Model(change(before, gone), change(before, after))
    design.plan(None, "x", revision="bigger", previous=before, invoke=model)
    assert before["layers"][1]["id"] in model.questions[1]


def test_outside_points_can_be_locked_with_and_without_any():
    without = fixture("melee_slash")
    without["design"]["locks"] = ["points"]
    after = copy.deepcopy(without)
    after["design"]["points"] = dict(new=dict(phase=after["design"]["phases"][0]["id"], start=0, length=1, position=[0, 1, 0]))
    out = design.plan(None, "x", revision="more", previous=without, invoke=Model(change(without, after)))["graph"]
    assert "points" not in out["design"]
    held = fixture("held_lines")
    held["design"]["locks"] = ["points"]
    moved = copy.deepcopy(held)
    for point in moved["design"]["points"].values():
        point["position"] = [0, 9, 0]
    out = design.plan(None, "x", revision="higher", previous=held, invoke=Model(change(held, moved)))["graph"]
    assert out["design"]["points"] == held["design"]["points"]


def test_what_the_user_fixed_is_checked():
    g = fixture("melee_slash")
    with pytest.raises(input_checks.InputError, match="#123456"):
        design.plan(None, "x", color="#123456", invoke=Model(answer(g)))
    with pytest.raises(input_checks.InputError):
        design.plan(None, "x", category=schema.CATEGORIES[1], invoke=Model(answer(g)))
    with pytest.raises(Problem):
        design.plan(None, "x", category="fancy", invoke=Model(answer(g)))


def test_textures_keep_their_picture_until_their_description_changes():
    before = fixture("travelling_shot")
    before["textures"]["burst"]["prompt"] = "a torn ring"
    calm = copy.deepcopy(before)
    calm["layers"][0]["length"] -= 1
    same = change(before, calm)
    assert "textures" not in same["graph"]
    out = design.plan(None, "x", revision="slower", previous=before, invoke=Model(same))["graph"]
    assert out["textures"] == before["textures"] and not design.missing_textures(out)
    star = copy.deepcopy(before)
    star["textures"]["burst"] = {"prompt": "a star"}
    other = change(before, star)
    out = design.plan(None, "x", revision="a star", previous=before, invoke=Model(other))["graph"]
    assert design.missing_textures(out) == {"burst": "a star"}


PLACE = {"seconds": 0.5, "across": [-0.2, 0.3], "up": [-0.2, 0], "flat": False}


@pytest.fixture
def filmed(tmp_path):
    """A reference video of two seconds, as a run has it."""
    Image.new("RGB", (320, 180)).save(tmp_path / "moment.png")
    return cutout.References({}, [against.Film("clip.mp4", [(0.0, str(tmp_path / "moment.png")), (2.0, str(tmp_path / "moment.png"))])])


def placed(where):
    from vfx_designs import textured

    graph = textured("lightning")["graph"]
    graph["textures"]["ramp"] = {"prompt": "a leaf", **({} if where is None else {"reference": where})}
    return graph


def test_the_place_of_a_reference_is_kept_as_the_answer_gives_it_and_what_is_wrong_with_it_goes_back(filmed):
    view = {"part": [0, 0, 1, 1], "down": 35, "width": 9.5, "aim": 1, "quiet": None}
    say = lambda where: {**answer(placed(where)), "view": view, "closer": []}
    ask = lambda model, shown: design.plan(None, "x", filmed=True, film=2.0, shown=shown, invoke=model)
    for words in ("x", "no leaf"):  # what is asked for in words changes nothing about it
        out = design.plan(None, words, filmed=True, film=2.0, shown=filmed, invoke=(model := Model(say(PLACE))))
        assert out["calls"] == 1 and out["graph"]["textures"] == {"ramp": {"prompt": "a leaf", "reference": PLACE}}
        assert design.missing_textures(out["graph"]) == {"ramp": "a leaf"} and "leave `reference` out" not in model.questions[0]
    assert ask(Model(say({**PLACE, "flat": True})), filmed)["calls"] == 1, "the camera comes with the same answer"
    for wrong, at in (({**PLACE, "seconds": 7}, "textures.ramp.reference.seconds"), ({**PLACE, "up": [-0.2, 0.4]}, "textures.ramp.reference.up"),
                      ({**PLACE, "seconds": None, "picture": 1}, "textures.ramp.reference.picture"), ({**PLACE, "where": "left"}, "textures.ramp.reference")):
        model = Model(say(wrong), say(PLACE))
        assert ask(model, filmed)["calls"] == 2 and at in model.questions[1].split("# Correction")[1], wrong
    # A word the format does not have is not left out in silence.
    model = Model(say(None), say(None))
    model.answers[0]["graph"]["textures"]["ramp"]["after"] = PLACE
    assert ask(model, filmed)["calls"] == 2
    correction = model.questions[1].split("# Correction")[1]
    assert "prompt, rgba, reference" in correction and "after" in correction


def test_without_a_reference_to_paint_after_the_model_is_told_and_held_to_it():
    model = Model(answer(placed(PLACE)), answer(placed(None)))
    out = design.plan(None, "x", invoke=model)
    assert out["calls"] == 2 and "leave `reference` out" in model.questions[0] and "textures.ramp.reference" in model.questions[1].split("# Correction")[1]
    assert out["graph"]["textures"] == {"ramp": {"prompt": "a leaf"}}


def test_a_drawn_texture_keeps_its_picture_until_its_place_changes(filmed):
    shown = cutout.References({}, filmed.films, {"part": [0, 0, 1, 1], "down": 35, "width": 9.5, "aim": 1, "quiet": None})
    before = placed(PLACE)
    before["textures"]["ramp"]["textureId"] = "0" * 16
    before["textures"]["ramp"]["url"] = design.BLANK
    ask = lambda after: design.plan(None, "x", revision="closer", previous=before, shown=shown, invoke=Model(change(before, after)))["graph"]["textures"]["ramp"]
    louder = copy.deepcopy(before)
    louder["design"]["radius"] = 7
    assert ask(louder) == before["textures"]["ramp"]
    for where in ({**PLACE, "across": [-0.2, 0.31]}, {**PLACE, "flat": True}, None):
        assert ask(placed(where)) == placed(where)["textures"]["ramp"]


def test_the_model_may_always_ask_for_pictures_and_for_simulated_gas():
    model = Model(answer(fixture("shield")))
    design.plan(None, "x", invoke=model)
    assert "painted by an image model" in model.questions[0] and '"textures": {name:' in model.questions[0] and '"simulated"' in model.questions[0]


def test_a_change_needs_words_and_shows_the_current_design():
    g = fixture("shield")
    with pytest.raises(Problem):
        design.plan(None, "x", previous=g, invoke=Model(change(g, g)))
    model = Model(change(g, g))
    design.plan(None, "x", previous=g, revision="twice as bright", invoke=model)
    assert "twice as bright" in model.questions[0] and json.dumps(g["layers"][0]["id"]) in model.questions[0]


def test_a_change_holds_only_the_parts_that_change_and_nothing_else_moves():
    before = fixture("projectile_impact")
    first, second, *_ = before["layers"]
    wide = {**second, "name": "other"}
    model = Model(answer(before, graph={"layers": [wide], "design": {"radius": 7}}))
    out = design.plan(None, "x", previous=before, revision="wider", invoke=model)["graph"]
    assert out == {**before, "design": {**before["design"], "radius": 7}, "layers": [first, wide, *before["layers"][2:]]}
    assert "only the parts of currentDesign that change" in model.questions[0] and "each of these whole" in model.questions[0]
    # The first design is written whole.
    plain = Model(answer(before))
    design.plan(None, "x", invoke=plain)
    assert "currentDesign" not in plain.questions[0].split("# Format")[1] and '"graph": the design}' in plain.questions[0]


def test_what_is_wrong_in_a_change_is_named_by_the_part_and_goes_back():
    before = fixture("projectile_impact")
    second = before["layers"][1]
    whole = answer(before)
    broken = answer(before, graph={"layers": [{**second, "start": "soon"}]})
    unknown = answer(before, graph={"remove": {"layers": ["nobody"]}})
    good = answer(before, graph={"layers": [{**second, "name": "other"}]})
    with pytest.raises(input_checks.InputError):
        design.plan(None, "x", previous=before, revision="wider", invoke=Model(whole))
    model = Model(broken, good)
    assert design.plan(None, "x", previous=before, revision="wider", invoke=model)["calls"] == 2 and f"layers.{second['id']}.start" in model.questions[1]
    model = Model(unknown, good)
    assert design.plan(None, "x", previous=before, revision="wider", invoke=model)["calls"] == 2 and "nobody" in model.questions[1].split("# Correction")[1]


def test_a_reference_on_a_further_sheet_is_enough_without_words():
    sheet = design.Sheet("compare.png", "the reference above the current state", b"png")
    g = fixture("shield")
    out = design.plan(None, "", previous=g, revision="closer", sheets=[sheet], invoke=(model := Model(change(g, g))))
    assert out["graph"] == g and '"morePictures": {"compare.png"' in model.questions[0].replace('":{"', '": {"') and "marked REFERENCE show" in model.questions[0]
    with pytest.raises(input_checks.InputError):
        design.plan(None, "", previous=g, revision="closer", invoke=Model(change(g, g)))


def test_no_model_no_design(monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    for words in ("x", "陨石 meteor", "冰棱 ice spike"):
        with pytest.raises(Problem, match="需要已连接的模型"):
            design.plan(None, words)


def test_designers_may_inspect_their_own_renders_and_the_user_references():
    """Do not prescribe a particular client-side viewer or exclude the output of the design tools."""
    drawn = io.BytesIO()
    Image.new("RGB", (64, 64), (255, 0, 0)).save(drawn, "PNG")
    asked = Model(answer(fixture("shield")))
    for pictures in ([], [designing.Picture("REFERENCE 1", drawn.getvalue())]):
        design.plan(None, "x", pictures=pictures, invoke=asked)
    without, shown = asked.questions
    look = designing.look(["picture-1.png"], working=True)
    assert look in shown and look not in without and '"pictures":{"picture-1.png":"REFERENCE 1"}' in shown.replace('": ', '":')
    assert "only files you may open" not in shown and "one file you may open" not in shown
    for brief in (without, shown):
        assert "no tools, files or commands" not in brief
        assert 'action="prototype"' in brief
        assert "blender_build" in brief and "blender_texture" in brief and "textureId" in brief
    assert "view_file" not in shown and "Read tool" not in shown


def test_how_a_reference_video_was_filmed_is_asked_for_only_with_one():
    g, view = fixture("shield"), {"part": [0, 0.1, 0.5, 1], "down": 35, "width": 9.5, "aim": 1.2, "quiet": None}
    assert design.plan(None, "x", filmed=True, invoke=Model({**answer(g), "view": view}))["view"] == view
    plain = Model(answer(g))
    assert design.plan(None, "x", invoke=plain)["view"] is None and '"view"' not in plain.questions[0]
    for wrong in (None, {"down": 35, "width": 9.5}, {**view, "width": 0}, {**view, "down": "steep"}, {k: v for k, v in view.items() if k != "part"},
                  *({**view, "part": part} for part in (None, [0, 0, 1], [0, 0, 1.2, 1], [0.5, 0, 0.5, 1], [0.8, 0, 0.2, 1], ["0", 0, 1, 1]))):
        model = Model({**answer(g), "view": wrong}, {**answer(g), "view": view})
        assert design.plan(None, "x", filmed=True, invoke=model)["calls"] == 2


def test_the_second_that_shows_the_place_without_the_effect_lies_in_the_video_or_is_null():
    g, view = fixture("shield"), {"part": [0, 0, 1, 1], "down": 35, "width": 9.5, "aim": 1.2, "quiet": 1.5}
    said = lambda quiet: {**answer(g), "view": {**view, "quiet": quiet}, "closer": []}
    model = Model(said(1.5))
    assert design.plan(None, "x", filmed=True, film=2.0, invoke=model)["view"] == view and '"quiet": a second' in model.questions[0]
    for wrong in (2.5, -1, "start", True):
        model = Model(said(wrong), said(None))
        made = design.plan(None, "x", filmed=True, film=2.0, invoke=model)
        assert made["calls"] == 2 and made["view"]["quiet"] is None and "view.quiet" in model.questions[1]


def test_what_was_counted_on_the_pictures_reaches_the_model_with_its_meaning():
    g = fixture("shield")
    model, rows = Model(change(g, g)), [{"seconds": 0.5, "reference": {"mean": 0.25}, "current": {"mean": 0.125}}]
    design.plan(None, "x", previous=g, revision="closer", counted={"measured": rows}, view={"width": 9.5}, invoke=model)
    assert '"measured":[{"seconds":0.5,"reference":{"mean":0.25},"current":{"mean":0.125}}]' in model.questions[0] and '"view":{"width":9.5}' in model.questions[0]
    assert measure.HELP in model.questions[0]
    plain = Model(answer(g))
    design.plan(None, "x", invoke=plain)
    assert measure.HELP not in plain.questions[0] and '"measured"' not in plain.questions[0]


def test_measuring_a_picture_says_where_it_is_bright_and_in_which_colour():
    image = Image.new("RGB", (320, 200), (10, 20, 30))
    image.paste((255, 240, 200), (240, 20, 304, 60))  # right of the middle and above it
    image.paste((0, 200, 60), (16, 120, 48, 160))  # bright, not white
    seen = measure.picture(image)
    assert seen["white"]["colour"] == "#fff0c8" and seen["white"]["share"] == pytest.approx(0.04, abs=0.001)
    assert seen["white"]["across"] == pytest.approx([0.25, 0.45], abs=0.02) and seen["white"]["up"] == pytest.approx([0.13, 0.25], abs=0.02)
    assert seen["bright"]["across"][0] == pytest.approx(-0.45, abs=0.02) and seen["bright"]["share"] > seen["white"]["share"]
    dark = measure.picture(Image.new("RGB", (64, 64), (5, 5, 5)))
    assert dark["white"] is None and dark["bright"] is None and dark["mean"] < 0.03 and dark["colour"] == "#050505"
