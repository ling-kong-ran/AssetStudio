"""Interface documents for tests, written from the format alone: screens that have nothing to do with each other."""

import io
import math
from contextlib import contextmanager

from PIL import Image

from core_daemon.ui_design.tree import expand, walk


def text(id, words, style, **k):
    return {"id": id, "type": "text", "width": "hug", "height": "hug", "text": words, "style": style, **k}


def box(id, layout, children, width="fill", height="hug", **k):
    return {"id": id, "type": "box", "layout": layout, "width": width, "height": height, "children": children, **k}


def document(name, artboards, **k):
    return {"version": 2, "name": name, **k, "artboards": artboards}


def many_colors(n=41):
    """Stops of a gradient, none like the one before."""
    return [[round(i / (n - 1), 4), "#%02X%02X%02X" % (37 * i % 256, 250 - 5 * i, 91 * i % 256)] for i in range(n)]


def settings():
    """Tabs, switches whose knob moves, sliders, a field to type in."""
    styles = {"head": {"size": 44, "weight": 600}, "row": {"size": 24, "weight": 400}, "note": {"size": 18, "weight": 400}, "tab": {"size": 22, "weight": 500, "spacing": 1, "upper": True}}
    colors = {"paper": "#F4F1EA", "card": "#FFFFFF", "ink": "#24211C", "quiet": "#6B6459", "line": "#DDD6C8", "go": "#0F6B5C", "onGo": "#FFFFFF"}
    focused = {"stroke": {"color": "$ink", "width": 3}}

    def row(id, label, control, note=None):
        words = [text(f"{id}-label", label, "row")] + ([text(f"{id}-note", note, "note", color="$quiet", width="fill", wrap=True)] if note else [])
        return box(id, "row", [box(f"{id}-words", "column", words, gap=4), control], gap=32, align="center", padding=[28, 18, 28, 18], stroke={"color": "$line", "width": [0, 0, 0, 1]})

    def switch(id, on, **k):
        return {"id": id, "type": "use", "component": "switch", **({"set": {"switch": {"on": True}}} if on else {}), **k}

    def slider(id, value, most, step):
        return {"id": id, "type": "control", "role": "slider", "code": id.replace("-", "_"), "width": 420, "height": 48, "range": [0, most], "value": value, "step": step,
                "track": {"size": 8, "fill": "$line", "radius": 4}, "bar": {"fill": "$go", "radius": 4},
                "thumb": {"width": 28, "height": 28, "radius": 14, "fill": "$card", "stroke": {"color": "$go", "width": 4}}, "radius": 8, "states": {"focused": focused}}

    root = box("root", "column", [
        text("title", "Settings", "head"),
        {"id": "tabs", "type": "repeat", "component": "tab", "width": "hug", "height": "hug", "layout": "row", "gap": 8,
         "items": [{"tab": {"on": True}, "tab-text": {"text": "Sound"}}, {"tab-text": {"text": "Picture"}}, {"tab-text": {"text": "Controls"}}]},
        box("card", "column", [
            row("master", "Volume", slider("master-slider", 70, 100, 5)),
            row("speech", "Subtitles", switch("speech-switch", True), "Shows what is said, and by whom."),
            row("shake", "Camera shake", switch("shake-switch", False)),
            row("size", "Size of texts", slider("size-slider", 1, 3, 1)),
            row("callsign", "Name shown to others", {
                "id": "callsign-field", "type": "control", "role": "input", "width": 420, "height": 56, "style": "row", "placeholder": "Type a name", "placeholderColor": "$quiet",
                "most": 24, "padding": [16, 0, 16, 0], "radius": 8, "fill": "$paper", "stroke": {"color": "$quiet", "width": 1}, "states": {"focused": focused}}),
        ], fill="$card", radius=16, stroke={"color": "$line", "width": 1}),
        box("actions", "row", [{"id": f"{id}-button", "type": "use", "component": "button", "set": {"button": look, "button-text": {"text": words, "color": ink}}}
                               for id, words, look, ink in (("reset", "Reset", {"fill": None}, "$ink"), ("apply", "Apply", {}, "$onGo"))], gap=16, justify="end"),
    ], height="fill", gap=28, padding=[160, 72, 160, 72], fill="$paper", ink="$ink")
    return document("Settings", [{"id": "settings", "name": "Settings", "x": 0, "y": 0, "width": 1920, "height": 1080, "also": [[1280, 1080], [2560, 1080]], "target": 40, "focus": "tabs/0", "root": root}],
                    colors=colors, textStyles=styles, components=[
        {"id": "switch", "name": "Switch", "root": {
            "id": "switch", "type": "control", "role": "toggle", "width": 88, "height": 48, "layout": "stack", "padding": 6, "radius": 24, "fill": "$quiet",
            "change": {"ms": 120, "ease": "out"}, "states": {"selected": {"fill": "$go", "parts": {"knob": {"move": [40, 0]}}}, "focused": focused, "disabled": {"opacity": 0.4}},
            "children": [{"id": "knob", "type": "box", "width": 36, "height": 36, "radius": 18, "fill": "$card"}]}},
        {"id": "tab", "name": "Tab", "root": {
            "id": "tab", "type": "control", "role": "toggle", "group": "page", "width": "hug", "height": 52, "layout": "row", "align": "center", "padding": [24, 0, 24, 0], "ink": "$quiet",
            "states": {"selected": {"ink": "$ink", "stroke": {"color": "$go", "width": [0, 0, 0, 4]}}, "focused": focused}, "children": [text("tab-text", "", "tab")]}},
        {"id": "button", "name": "Button", "root": {
            "id": "button", "type": "control", "role": "button", "width": "hug", "height": 60, "min": [180, None], "layout": "row", "align": "center", "justify": "center", "padding": [28, 0, 28, 0],
            "radius": 10, "fill": "$go", "stroke": {"color": "$go", "width": 2}, "states": {"hover": {"opacity": 0.9}, "pressed": {"scale": 0.97}, "focused": focused},
            "children": [text("button-text", "", "row")]}}])


def dialogue():
    """A long line of speech in several languages over a picture of the game, with answers that differ in length."""
    spoken = "You came back. I had counted the days on the wall until the wall was full, and then I began again on the other side. Sit down. Tell me first what you saw beyond the river."
    answers = ["There was nothing there.", "A light. It moved against the wind.", "I will only tell you if you give me back what you took from my brother."]
    texts = {
        "zh-CN": {"who": "守塔人", "line": "你回来了。我在墙上一天一天地数，墙写满了，就换另一面重新开始。坐下吧。先告诉我，你在河对岸看见了什么。",
                  "a0": "那里什么也没有。", "a1": "一道光，逆着风移动。", "a2": "除非你把从我哥哥那里拿走的东西还给我，否则我不会说。"},
        "de": {"who": "Die Turmwächterin", "line": "Du bist zurück. Ich habe die Tage an der Wand gezählt, bis die Wand voll war, und dann auf der anderen Seite von vorn begonnen. "
               "Setz dich. Erzähl mir zuerst, was du jenseits des Flusses gesehen hast.",
               "a0": "Dort war überhaupt nichts.", "a1": "Ein Licht. Es bewegte sich gegen den Wind.", "a2": "Das erfährst du nur, wenn du mir zurückgibst, was du meinem Bruder weggenommen hast."}}
    answer = {"id": "answer", "type": "control", "role": "button", "width": "fill", "height": "hug", "min": [None, 56], "layout": "row", "gap": 16, "align": "center", "padding": [20, 12, 20, 12],
              "radius": 4, "fill": "#FFFFFF14", "states": {"hover": {"fill": "#FFFFFF2E"}, "focused": {"fill": "$warm", "ink": "$night", "parts": {"mark": {"opacity": 1}}}},
              "children": [{"id": "mark", "type": "vector", "width": 14, "height": 14, "view": [10, 10], "paths": [{"d": "M1 1L9 5L1 9Z"}], "opacity": 0},
                           text("answer-text", "", "answer", width="fill", wrap=True)]}
    root = box("root", "column", [
        box("speech", "column", [text("who", "The keeper of the tower", "who", key="who", color="$warm"), text("line", spoken, "line", key="line", width="fill", wrap=True, lines=5, overflow="shrink")],
            gap=10, max=[1200, None]),
        {"id": "answers", "type": "repeat", "component": "answer", "width": "fill", "height": "hug", "max": [1000, None], "layout": "column", "gap": 8,
         "items": [{"answer-text": {"text": words, "key": f"a{i}"}} for i, words in enumerate(answers)]},
    ], height="hug", gap=28, padding=[96, 48, 96, 56], ink="$light", fill={"type": "linear", "angle": 90, "stops": [[0, "#0B0E1400"], [0.25, "#0B0E14D9"], [1, "#0B0E14"]]}, place={"y": "end"})
    return document("Dialogue", [{"id": "dialogue", "name": "Dialogue", "x": 0, "y": 0, "width": 1600, "height": 900, "also": [[1200, 900]], "safe": [48, 27, 48, 27], "target": 44,
                                  "backdrop": {"type": "radial", "stops": [[0, "#8E6B4A"], [1, "#2B2431"]]}, "root": box("screen", "stack", [root], height="fill")}],
                    colors={"night": "#0B0E14", "light": "#F3EDE2", "warm": "#F2B66D"},
                    textStyles={"who": {"size": 22, "weight": 600, "spacing": 0.5}, "line": {"size": 28, "weight": 400, "lineHeight": 1.45}, "answer": {"size": 22, "weight": 400, "lineHeight": 1.35}},
                    texts=texts, components=[{"id": "answer", "name": "Answer", "root": answer}])


def ring(count=8, side=720, inner=130, outer=340):
    """A round menu: controls on a circle, each with a sector that belongs to it."""
    middle, hit = (inner + outer) / 2, 120
    names = ["Wave", "Cheer", "Sit", "Point", "Bow", "Dance", "Rest", "Follow me"]

    def at(radius, angle):
        return f"{side / 2 + radius * math.cos(angle):.2f} {side / 2 + radius * math.sin(angle):.2f}"

    places = []
    for i in range(count):
        turn, half = -math.pi / 2 + i * 2 * math.pi / count, math.pi / count - 0.015
        left, top = side / 2 + middle * math.cos(turn) - hit / 2, side / 2 + middle * math.sin(turn) - hit / 2
        path = f"M{at(outer, turn - half)}A{outer} {outer} 0 0 1 {at(outer, turn + half)}L{at(inner, turn + half)}A{inner} {inner} 0 0 0 {at(inner, turn - half)}Z"
        places.append({"id": f"pose-{i}", "type": "control", "role": "button", "code": f"pose_{i}", "width": hit, "height": hit, "layout": "stack", "place": {"dx": round(left, 2), "dy": round(top, 2)},
                       "states": {"focused": {"parts": {f"sector-{i}": {"ink": "$bright"}, f"name-{i}": {"ink": "$deep"}}}},
                       "children": [{"id": f"sector-{i}", "type": "vector", "width": side, "height": side, "view": [side, side], "paths": [{"d": path}], "ink": "$petal",
                                     "place": {"dx": round(-left, 2), "dy": round(-top, 2)}},
                                    text(f"name-{i}", names[i % len(names)], "name", place={"x": "center", "y": "center"})]})
    centre = box("centre", "column", [{"id": "face", "type": "vector", "width": 72, "height": 72, "view": [24, 24], "paths": [
        {"d": "M12 2a10 10 0 1 0 .01 0z", "stroke": {"width": 1.5}}, {"d": "M8 14c2 3 6 3 8 0", "stroke": {"width": 1.5, "cap": "round"}},
        {"d": "M8 9.5a1 1 0 1 0 .01 0zM15 9.5a1 1 0 1 0 .01 0z"}]}, text("centre-text", "Gestures", "head")], width=220, height=220, radius=110, fill="$deep", align="center", justify="center", gap=8,
        place={"x": "center", "y": "center"})
    wheel = {"id": "wheel", "type": "box", "layout": "stack", "width": side, "height": side, "place": {"x": "center", "y": "center"}, "children": [*places, centre]}
    return document("Ring", [{"id": "ring", "name": "Ring", "x": 0, "y": 0, "width": 1280, "height": 800, "also": [[800, 1280]], "target": 96, "focus": "pose-0", "backdrop": "#7FA6A0",
                              "root": box("root", "stack", [wheel], height="fill", ink="$light")}],
                    colors={"deep": "#17323A", "petal": "#17323AD9", "bright": "#FFD36E", "light": "#F5FBF8"}, textStyles={"name": {"size": 20, "weight": 500}, "head": {"size": 24, "weight": 600}})


def recipes():
    """A telephone held upright: a list that scrolls, pictures that do not exist yet, a bar for the thumb."""
    card = box("card", "row", [
        box("photo-frame", "stack", [{"id": "photo", "type": "image", "width": "fill", "height": "fill", "fit": "cover", "shows": "the finished dish from above"}], width=96, height=96, radius=16, clip=True, fill="$mist"),
        box("about", "column", [text("dish", "", "dish", width="fill", overflow="ellipsis"), text("facts", "", "facts", color="$soft"),
                                {"id": "progress", "type": "control", "role": "progress", "width": "fill", "height": 6, "range": [0, 1], "value": 0, "track": {"fill": "$mist", "radius": 3}, "bar": {"fill": "$leaf", "radius": 3}}],
            gap=8, height="fill", justify="center")], gap=16, padding=12, align="center", radius=20, fill="$card", shadow={"x": 0, "y": 2, "blur": 10, "color": "#2B1F1420"})
    dishes = [("Tomato soup with toasted bread", "25 min · easy", 1), ("Flatbread", "50 min · medium", 0.6), ("Slow-cooked beans with bay leaf and an absurdly long name", "3 h · easy", 0.2), ("Plum cake", "70 min · medium", 0),
              ("Pickled cucumbers", "2 days · easy", 0), ("Rice pudding", "40 min · easy", 0), ("Mushroom pie", "90 min · hard", 0)]
    bar = [{"id": f"go-{id}", "type": "control", "role": "toggle", "group": "place", **({"on": True} if id == "book" else {}), "width": "fill", "height": 56, "layout": "column", "align": "center", "justify": "center", "gap": 4,
            "ink": "$soft", "states": {"selected": {"ink": "$leaf"}, "focused": {"fill": "$mist"}},
            "children": [{"id": f"icon-{id}", "type": "vector", "width": 22, "height": 22, "icon": icon}, text(f"text-{id}", words, "tiny")]}
           for id, icon, words in (("book", "blueprint", "Recipes"), ("fire", "flame", "Cooking"), ("likes", "heart", "Liked"))]
    root = box("root", "column", [
        box("top", "row", [text("heading", "Recipes", "heading", width="fill"),
                           {"id": "filter", "type": "control", "role": "button", "width": 48, "height": 48, "layout": "stack", "radius": 24, "fill": "$card", "states": {"focused": {"stroke": {"color": "$leaf", "width": 2}}},
                            "children": [{"id": "filter-icon", "type": "vector", "width": 22, "height": 22, "icon": "gear", "place": {"x": "center", "y": "center"}}]}], align="center", padding=[20, 56, 20, 12]),
        {"id": "list", "type": "repeat", "component": "dish", "width": "fill", "height": "fill", "layout": "column", "gap": 12, "padding": [20, 4, 20, 20], "scroll": "y",
         "items": [{"dish": {"text": name}, "facts": {"text": facts}, "progress": {"value": part}} for name, facts, part in dishes]},
        box("bar", "row", bar, padding=[12, 8, 12, 28], fill="$card"),
    ], height="fill", fill="$page", ink="$dark")
    return document("Cook book", [{"id": "list", "name": "List", "x": 0, "y": 0, "width": 390, "height": 844, "also": [[360, 640]], "safe": [0, 47, 0, 20], "target": 44, "root": root}],
                    colors={"page": "#FBF3E7", "card": "#FFFFFF", "mist": "#EFE3D1", "dark": "#33261B", "soft": "#7A6655", "leaf": "#3E7B45"},
                    textStyles={"heading": {"size": 32, "weight": 600}, "dish": {"size": 17, "weight": 600}, "facts": {"size": 14, "weight": 400}, "tiny": {"size": 12, "weight": 500}},
                    components=[{"id": "dish", "name": "Dish", "root": card}])


def results():
    """A table of numbers in a grid whose columns differ, over a city seen from above."""
    rows = [("1", "Okafor", "+0.000", "25"), ("2", "Lindqvist", "+1.482", "18"), ("3", "Marchetti", "+3.905", "15"), ("4", "Tanaka", "+11.260", "12"), ("5", "Van der Meer", "+12.004", "10")]
    cells = [text(f"h{i}", words, "cap", color="$dim") for i, words in enumerate(("Pos", "Driver", "Gap", "Points"))]
    for r, row in enumerate(rows):
        cells += [text(f"c{r}-{c}", words, "num", **({"width": "fill"} if c == 1 else {})) for c, words in enumerate(row)]
    panel = box("panel", "column", [
        box("head", "row", [text("race", "Race result", "big"), text("lap", "52 laps", "num", color="$dim")], justify="between", align="center"),
        box("table", "grid", cells, columns=4, gap=[36, 14], align="center"),
        box("foot", "row", [{"id": "again", "type": "control", "role": "button", "width": "fill", "height": 64, "layout": "row", "align": "center", "justify": "center", "fill": "$signal", "ink": "$black",
                             "states": {"focused": {"stroke": {"color": "$white", "width": 4}}}, "children": [text("again-text", "Next race", "act")]},
                            {"id": "leave", "type": "control", "role": "button", "disabled": True, "width": "fill", "height": 64, "layout": "row", "align": "center", "justify": "center", "stroke": {"color": "$dim", "width": 2},
                             "states": {"focused": {"fill": "$dim"}, "disabled": {"opacity": 0.35}}, "children": [text("leave-text", "Leave", "act")]}], gap=16),
    ], width=760, height="hug", gap=36, padding=48, fill="$black", ink="$white", place={"x": "end", "y": "center", "dx": -96})
    flag = {"id": "flag", "type": "box", "layout": "grid", "columns": 12, "width": 480, "height": 160, "turn": -12, "place": {"dx": 120, "dy": 140}, "children": [
        {"id": f"f{i}", "type": "box", "width": "fill", "height": "fill", "fill": "$white" if (i + i // 12) % 2 else "$black"} for i in range(48)]}
    return document("Race", [{"id": "result", "name": "Result", "x": 0, "y": 0, "width": 1920, "height": 1080, "target": 32, "backdrop": {"type": "linear", "angle": 60, "stops": [[0, "#39424E"], [1, "#A34A28"]]},
                              "root": box("root", "stack", [flag, panel], height="fill")}],
                    colors={"black": "#101214F2", "white": "#FFFFFF", "dim": "#98A2AD", "signal": "#FFDE3B"},
                    textStyles={"big": {"size": 48, "weight": 600, "spacing": -1}, "cap": {"size": 18, "weight": 500, "upper": True, "spacing": 1.5}, "num": {"size": 28, "weight": 500}, "act": {"size": 26, "weight": 600}})


def shelves():
    """Parts that take the room there is, up to a limit of their own, in every arrangement: beside others, alone, across, and in cells."""
    def part(id, width, height, limit=None, **k):
        return {"id": id, "type": "box", "width": width, "height": height, "fill": "#C98B5A", **({"max": limit} if limit else {}), **k}

    def shelf(id, layout, children, **k):
        return box(id, layout, children, height=80, fill="#3A4650", **k)

    door = {"id": "door", "type": "control", "role": "button", "width": "fill", "height": 40, "max": [220, None], "layout": "row", "justify": "center", "align": "center", "fill": "#E8D9B8",
            "states": {"focused": {"stroke": {"color": "#FFFFFF", "width": 3}}}, "children": [text("door-text", "Open", "plain", color="#22282E")]}
    return document("Shelves", [{"id": "shelves", "name": "Shelves", "x": 0, "y": 0, "width": 800, "height": 960, "also": [[1200, 1000], [420, 960]], "target": 32, "root": box("root", "column", [
        # What one of them does not take goes to the others, in their shares.
        shelf("shares", "row", [part("s1", "fill", 30, [120, None]), part("s2", "fill", 30, share=2), part("s3", "fill", 30, [400, None]), part("s4", 40, 30)], gap=10),
        # All of them are at their limit: the rest is distributed as the row says. Across it they lie at the start.
        shelf("ends", "row", [part("e1", "fill", "fill", [100, 50]), part("e2", "fill", "fill", [150, 20])], gap=10, justify="end", align="end"),
        shelf("middle", "row", [part("m1", "fill", 30, [90, None]), part("m2", 60, "fill", [None, 40])], justify="center", align="center"),
        shelf("apart", "row", [part("a1", "fill", 20, [80, None]), part("a2", "fill", 20, [80, None]), part("a3", "fill", 20, [80, None])], gap=8, justify="between", align="end"),
        shelf("full", "row", [part("f1", 50, 20), part("f2", "fill", 20), part("f3", 50, 20)], justify="between"),
        shelf("alone", "row", [part("l1", "fill", 40, [240, None])], justify="end"),
        shelf("across", "column", [part("c1", "fill", 20, [260, None]), part("c2", 120, "fill", [None, 24])], gap=6, align="center", justify="end"),
        shelf("over", "stack", [part("o1", "fill", 24, [300, None], place={"y": "end", "dx": 12, "dy": -6}), part("o2", 80, "fill", [None, 50], place={"x": "end", "dx": -8}), part("o3", "fill", "fill", [140, 30])], padding=10),
        shelf("cells", "grid", [part("g1", "fill", 20, [90, None]), part("g2", "fill", "fill", [None, 30]), part("g3", 60, 20, place={"x": "center", "y": "end"})], columns=3, gap=[12, 0], align="center"),
        door,
    ], height="fill", gap=14, padding=20, fill="#22282E", align="center")}], textStyles={"plain": {"size": 16, "weight": 400}})


ALL = {"settings": settings, "dialogue": dialogue, "ring": ring, "recipes": recipes, "results": results, "shelves": shelves}


# ------------------------------------------------------------------------------------------------- without a browser
def rows(document, artboard):
    """What the page measures, with every node below the one before it."""
    board = next(board for board in document["artboards"] if board["id"] == artboard)
    out = []
    for i, node in enumerate(walk(expand(document, board["root"]))):
        rect = [16, 16 + 50 * i, 200, 48]
        out.append({"id": node["id"], "type": node["type"], "rect": rect, "visible": rect, **({"lines": [rect], "text": node["text"]} if node["type"] == "text" else {})})
    return {"nodes": out, "texts": [], "controls": []}


class Rows:
    """Stands in for an open page: nothing overlaps, and the pictures are empty."""

    def __init__(self, document):
        self.document = document

    def measure(self, artboard, **_how):
        return rows(self.document, artboard)

    def draw(self, artboard, *, size=None, **_how):
        board = next(board for board in self.document["artboards"] if board["id"] == artboard)
        out = io.BytesIO()
        Image.new("RGBA", tuple(size or (board["width"], board["height"]))).save(out, "PNG")
        return out.getvalue()


@contextmanager
def without_a_browser(_store, document, **_how):
    """In the place of core_daemon.ui_design.look.view."""
    yield Rows(document)
