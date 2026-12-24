"""What a model could answer to four requests that have nothing in common: layouts and screens written only from the format and the
chapters of the skill. Each function gives (request, layout answer, {screen id: drawing answer})."""

import math


def t(id, text, style, **k):
    return {"id": id, "type": "text", "width": "hug", "height": "hug", "text": text, "style": style, **k}


def b(id, layout, *kids, w="fill", h="hug", **k):
    return {"id": id, "type": "box", "layout": layout, "width": w, "height": h, "children": list(kids), **k}


def r(id, w, h, **k):
    return {"id": id, "type": "box", "width": w, "height": h, **k}


def v(id, w, h, view, paths, **k):
    return {"id": id, "type": "vector", "width": w, "height": h, "view": view, "paths": paths, **k}


def c(id, role, layout, *kids, w="fill", h="hug", **k):
    return {"id": id, "type": "control", "role": role, "layout": layout, "width": w, "height": h, "children": list(kids), **k}


def use(id, comp, set=None, **k):
    return {"id": id, "type": "use", "component": comp, **({"set": set} if set else {}), **k}


def pt(cx, cy, r, a):
    return f"{cx + r * math.cos(math.radians(a)):.1f} {cy + r * math.sin(math.radians(a)):.1f}"


def circle(cx, cy, r):
    return f"M{cx - r:.1f} {cy:.1f}A{r} {r} 0 1 1 {cx + r:.1f} {cy:.1f}A{r} {r} 0 1 1 {cx - r:.1f} {cy:.1f}Z"


def el(id, role, **k):
    return {"id": id, "role": role, **k}


def clock():
    """The title of a quiet game: a large figure that is cut off by the edge."""
    request = "The title screen of a quiet game about repairing clocks in a small town, called The Slow Hour. Continue a saved game (Winter, day 12), start a new one, settings, quit. For computer and console."
    layout = {"title": "The Slow Hour title", "layout": {
      "look": {
        "idea": "Everything is the enamel face of an old clock seen very close: a warm white ground with the faint shine of glaze, blue-black printing that is thin and exact, and one thin red hand. Nothing lies in panels or on cards; order comes from the print itself, from fine circles, ticks and hairlines. The shape that returns is the tick of a minute track: short lines mark, divide and point. Red belongs only to what is chosen now. No glow, no gradients that are seen, no rounded buttons, no texture.",
        "colors": {"enamel": "#F3EEE2", "shade": "#E4DCCB", "print": "#1C2733", "quiet": "#5E6670", "hair": "#1C273340", "hand": "#B3261E", "steel": "#33507A"},
        "numbers": {"hairline": 1, "tight": 6, "step": 14, "group": 40, "edge": 112},
        "textStyles": {
          "title": {"size": 124, "weight": 500, "lineHeight": 0.98, "spacing": -3}, "choice": {"size": 38, "weight": 400, "lineHeight": 1.2},
          "note": {"size": 24, "weight": 400, "lineHeight": 1.35}, "small": {"size": 20, "weight": 500, "spacing": 1.2, "upper": True}}},
      "parts": [{"id": "choice", "name": "Menu line", "shows": "one word of the menu with a tick to its left that becomes the red hand when it is chosen, and under it an optional quieter line that says what it holds"}],
      "screens": [{
        "id": "title", "name": "Title", "purpose": "Go on with the saved game. First the name of the game and the great clock face, then Continue with the day it goes on at, last the rest of the menu.",
        "width": 1920, "height": 1080, "also": [[1440, 1080], [2560, 1080]], "safe": [96, 54, 96, 54], "target": 48, "focus": "continue",
        "behind": "nothing, the screen is the clock face itself",
        "regions": [
          {"name": "Name of the game", "place": "keeps to the left and the upper edge, in the left half", "elements": [
            el("name", "text", says="The Slow Hour"), el("place", "text", says="Clock repairs, Millbrook, 1926")]},
          {"name": "Menu", "place": "under the name, on the same left line, at the lower left; at least 560 px wide, free space between name and menu", "elements": [
            el("continue", "button", says="Continue Winter, day 12", part="choice", does="loads the saved game"), el("new", "button", says="New game", part="choice", does="asks for a slot and begins"),
            el("settings", "button", says="Settings", part="choice", does="opens the settings"), el("quit", "button", says="Quit", part="choice", does="leaves the game")]},
          {"name": "Clock face", "place": "very large, cut off by the right edge, over the full height and more; on a narrow screen more of it is cut off", "elements": [
            el("face", "figure", shows="a clock face with a minute track, hour numerals as strokes, a small dial for the seconds, blue steel hands at eight minutes to three")]},
          {"name": "Version", "place": "at the lower edge, inside the safe edges, between the menu and the face, very quiet", "elements": [el("version", "text", says="1.0.3")]}]}]}}

    C, R = 800, 780
    ticks = "".join(f"M{pt(C, C, 744, a * 6)}L{pt(C, C, 722, a * 6)}" for a in range(60) if a % 5)
    fives = "".join(f"M{pt(C, C, 744, a * 30)}L{pt(C, C, 708, a * 30)}" for a in range(12))
    def bar(a, off):  # a stroke of an hour mark, along the radius
        x, y = math.cos(math.radians(a)), math.sin(math.radians(a))
        ox, oy = -y * off, x * off
        return f"M{C + 672 * x + ox:.1f} {C + 672 * y + oy:.1f}L{C + 560 * x + ox:.1f} {C + 560 * y + oy:.1f}"
    hours = "".join(bar(a * 30, o) for a in range(12) for o in ((-9, 9) if a % 3 == 0 else (0,)))
    def hand(a, length, ring, wide):
        x, y = math.cos(math.radians(a)), math.sin(math.radians(a))
        def p(l, o): return f"{C + l * x - y * o:.1f} {C + l * y + x * o:.1f}"
        hole = f"{C + ring * x:.1f}", f"{C + ring * y:.1f}"
        cx, cy = C + ring * x, C + ring * y
        return (f"M{p(-90, wide)}L{p(ring - 30, wide * .6)}L{p(ring - 30, -wide * .6)}L{p(-90, -wide)}Z" + circle(cx, cy, 32) + circle(cx + 7 * x, cy + 7 * y, 20)
                + f"M{p(ring + 30, wide * .6)}L{p(length, 0)}L{p(ring + 30, -wide * .6)}Z")
    secs = "".join(f"M{pt(C, 1160, 128, a * 30)}L{pt(C, 1160, 112, a * 30)}" for a in range(12))
    face = v("face", 1600, 1600, [1600, 1600], [
      {"d": circle(C, C, 792), "stroke": {"color": "$hair", "width": 2}}, {"d": circle(C, C, 744), "stroke": {"color": "$print", "width": 2}},
      {"d": circle(C, C, 722), "stroke": {"color": "$print", "width": 1.5}},
      {"d": ticks, "stroke": {"color": "$print", "width": 2}}, {"d": fives, "stroke": {"color": "$print", "width": 7}},
      {"d": hours, "stroke": {"color": "$print", "width": 8}},
      {"d": circle(C, 1160, 128), "stroke": {"color": "$print", "width": 1.5}}, {"d": circle(C, 1160, 112), "stroke": {"color": "$hair", "width": 1.5}}, {"d": secs, "stroke": {"color": "$print", "width": 2}},
      {"d": f"M{pt(C, 1160, 34, 130)}L{pt(C, 1160, 104, 310)}", "stroke": {"color": "$steel", "width": 4}}, {"d": circle(C, 1160, 7), "fill": "$steel"},
      {"d": hand(-4, 430, 300, 12), "fill": "$steel", "evenodd": True}, {"d": hand(222, 690, 520, 11), "fill": "$steel", "evenodd": True},
      {"d": circle(C, C, 26), "fill": "$steel"}, {"d": circle(C, C, 8), "fill": "$enamel"}],
      name="Clock face", place={"x": "end", "y": "center", "dx": 560, "dy": 40})
    choice = {"id": "choice", "name": "Menu line", "root": c("choice", "button", "row",
      b("mark", "stack", r("tick", 28, 2, fill="$print", place={"y": "center"}),
        v("pointer", 72, 14, [72, 14], [{"d": "M0 5.5H50V8.5H0Z"}, {"d": circle(56, 7, 6)}, {"d": "M62 6L72 7L62 8Z"}], ink="$hand", opacity=0, place={"y": "center"}), w=72, h=46),
      b("words", "column", t("word", "", "choice"), t("more", "", "note", color="$quiet", hidden=True), w="hug", gap=2),
      gap=20, align="start", padding=[0, 10, 32, 10], h="hug", min=[None, 64],
      states={"hover": {"ink": "$steel"}, "focused": {"parts": {"tick": {"opacity": 0}, "pointer": {"opacity": 1}, "word": {"ink": "$hand"}, "words": {"move": [8, 0]}}},
              "pressed": {"parts": {"words": {"move": [14, 0]}}}}, change={"ms": 160, "ease": "out"})}
    def line(id, word, more=None):
        return use(id, "choice", {"choice": {"code": id + "_button"}, "word": {"text": word}, **({"more": {"text": more, "hidden": False}} if more else {})})
    screens = {"title": {"root": b("root", "stack",
        face,
        b("print", "column",
          b("heading", "column", t("name", "The Slow\nHour", "title"), r("rule", 72, 2, fill="$print"), t("place", "Clock repairs, Millbrook, 1926", "note", color="$quiet"), w="hug", gap=22),
          b("menu", "column", line("continue", "Continue", "Winter, day 12"), line("new", "New game"), line("settings", "Settings"), line("quit", "Quit"), w="hug", gap=4),
          h="fill", justify="between", padding=["$edge", 88, 0, 72]),
        t("version", "1.0.3", "small", color="$quiet", place={"x": "end", "y": "end", "dx": -96, "dy": -64}),
        h="fill", fill={"type": "radial", "stops": [[0, "#F8F4EA"], [1, "$enamel"]]}, ink="$print", clip=True),
      "focus": "continue", "new": {"components": [choice]}}}
    return request, layout, screens


def bakery():
    """A telephone in two languages: a list of controls made from a part, drawn portraits."""
    request = "Phone game, portrait. The counter of a small bakery in the morning: three customers wait, each with what they want and how patient they still are. The player sees coins and the time until closing, and taps a customer to serve them; what is ready on the shelf is shown at the bottom. English and German."
    layout = {"title": "Bakery counter", "layout": {
      "look": {
        "idea": "The screen is the counter seen from the baker's side: cream paper, brown wrapping paper and string, chalk-white cards with one torn or folded corner, printed in one dark brown. Things are paper lying on the counter, so they have small soft shadows and slightly different angles, never frames. The shape that returns is the folded corner. Colour comes from what is baked and from patience, which goes from leaf green over honey to brick; nothing else is coloured. No gloss, no thick outlines, no gradients, no badges.",
        "colors": {"counter": "#E9D3B0", "wrap": "#DDC096", "card": "#FFFaf0", "crease": "#EBDCC3", "ink": "#43291A", "quiet": "#62442F", "leaf": "#4E7A3A", "honey": "#C27A00", "brick": "#B23A25", "track": "#EADBC4"},
        "numbers": {"tight": 4, "near": 10, "group": 16, "edge": 18, "corner": 10},
        "textStyles": {"count": {"size": 30, "weight": 600, "lineHeight": 1.1, "spacing": -0.3}, "name": {"size": 23, "weight": 600, "lineHeight": 1.2}, "order": {"size": 19, "weight": 400, "lineHeight": 1.35},
                       "small": {"size": 15, "weight": 500, "lineHeight": 1.3}, "shelf": {"size": 15, "weight": 600, "lineHeight": 1.2}}},
      "languages": ["de"],
      "parts": [{"id": "customer", "name": "Order slip", "shows": "a paper slip with a folded corner: portrait on the left, name, what they want, and a bar of patience in green, honey or brick. The whole slip is tapped"},
                {"id": "tray", "name": "Shelf place", "shows": "one kind of bread or cake with a drawn picture, its name and how many are ready; none ready is faded"}],
      "screens": [{
        "id": "counter", "name": "Counter", "purpose": "Decide whom to serve next. First the customer whose patience is lowest, who stands on top, then what is ready on the shelf, last coins and time.",
        "width": 390, "height": 844, "also": [[390, 693], [430, 932]], "safe": [0, 47, 0, 28], "target": 48, "focus": "customers",
        "behind": "nothing, the counter fills the screen",
        "regions": [
          {"name": "The day", "place": "along the upper edge under the camera, one line, coins at the left, time at the right", "elements": [
            el("coins", "text", says="248"), el("coin", "figure", shows="a plain coin"), el("closing", "text", says="Closing in 6:40")]},
          {"name": "Customers", "place": "the middle of the screen over the full width; three slips under each other that share the height, at least 116 px each; scrolls when there are more", "elements": [
            el("customers", "list", each="button", part="customer", entries=["Ina 1 plum cake", "Old Mr. Hendricks 6 rolls, and one more if they are still warm", "Marta 2 rye loaves, 1 plum cake"], does="hands over the order if everything is ready",
               shows="Marta is at 70 % of her patience, Hendricks at 38 %, Ina at 12 % and gets the brick colour")]},
          {"name": "Shelf", "place": "along the lower edge, over the full width, on brown wrapping paper, about 170 px high with the home bar", "elements": [
            el("ready", "text", says="Ready on the shelf"),
            el("shelf", "list", each="figure", part="tray", entries=["Rye loaf 3", "Rolls 12", "Plum cake 1", "Pretzel 0"], shows="the four things that are baked today; pretzels have run out")]}]}]}}
    bread = {
     "rye": [{"d": "M4 30C4 16 14 10 28 10S52 16 52 30C52 36 48 38 44 38H12C8 38 4 36 4 30Z", "fill": "#8A5A34"}, {"d": "M16 17L22 27M26 15L32 26M36 16L42 26", "stroke": {"color": "#F2DDB8", "width": 2.5, "cap": "round"}}],
     "roll": [{"d": "M3 32C3 23 9 18 17 18S31 23 31 32C31 37 27 38 24 38H10C7 38 3 37 3 32Z", "fill": "#C98B45"}, {"d": "M25 32C25 23 31 18 39 18S53 23 53 32C53 37 49 38 46 38H32C29 38 25 37 25 32Z", "fill": "#D79A52"}, {"d": "M34 25H44M12 25H20", "stroke": {"color": "#F6E3C1", "width": 2.5, "cap": "round"}}],
     "cake": [{"d": "M6 22L38 8L52 22V36H6Z", "fill": "#E9C58C"}, {"d": "M6 22L38 8L52 22Z", "fill": "#6B2F4B"}, {"d": "M6 29H52", "stroke": {"color": "#6B2F4B", "width": 3}}],
     "pretzel": [{"d": "M14 36C2 22 8 10 17 11C27 12 27 26 40 36M42 36C54 22 48 10 39 11C29 12 29 26 16 36", "stroke": {"color": "#A8692F", "width": 5.5, "cap": "round"}}]}
    def face(id, skin, hair, coat, d): return v(id, 80, 80, [64, 64], [{"d": circle(32, 32, 32), "fill": "$crease"}, {"d": "M10 64C10 50 20 45 32 45S54 50 54 64Z", "fill": coat}, {"d": circle(32, 29, 13), "fill": skin}, {"d": d, "fill": hair}])
    customer = {"id": "customer", "name": "Order slip", "root": c("customer", "button", "stack",
      b("slip", "row", b("portrait", "stack", w=80, h=80, clip=True, radius=40),
        b("wants", "column", t("who", "", "name", width="fill", wrap=True, lines=2, overflow="ellipsis"), t("what", "", "order", width="fill", wrap=True, lines=3, overflow="ellipsis"),
          {"id": "patience", "type": "control", "role": "progress", "width": "fill", "height": 22, "range": [0, 100], "value": 50, "track": {"size": 8, "fill": "$track", "radius": 4}, "bar": {"fill": "$leaf", "radius": 4}}, gap=4),
        min=[None, 164], gap=16, padding=[14, 14, 28, 12], align="center"),
      v("fold", 24, 24, [24, 24], [{"d": "M0 0H24V24Z", "fill": "$counter"}, {"d": "M0 0V20Q0 24 4 24H24Z", "fill": "$crease"}], place={"x": "end"}),
      fill="$card", radius=["$corner", 0, "$corner", "$corner"], shadow={"x": 0, "y": 3, "blur": 10, "color": "#43291A33"},
      states={"focused": {"fill": "#FFFFFF", "shadow": {"x": 0, "y": 0, "blur": 0, "spread": 4, "color": "$ink"}, "parts": {"fold": {"opacity": 0}}}, "pressed": {"scale": 0.98}}, change={"ms": 90, "ease": "out"})}
    # the portrait is one of three drawings that lie in the slip
    customer["root"]["children"][0]["children"][0]["children"] = [
      dict(face("marta", "#E8B48E", "#7B3F22", "#4E6E6A", "M18 30C16 14 26 12 33 12S49 16 46 32C44 24 40 21 34 21S20 24 18 30ZM40 13A6 6 0 1 1 52 13A6 6 0 1 1 40 13Z"), hidden=True),
      dict(face("hendricks", "#DDA27E", "#FFFFFF", "#6B4A35", "M18 27C18 22 20 20 21 19V30ZM46 27C46 22 44 20 43 19V30ZM24 36C28 33 36 33 40 36C38 41 26 41 24 36Z"), hidden=True),
      dict(face("ina", "#B87B55", "#2B1B17", "#C2683F", "M17 40C12 12 26 11 32 11S52 12 47 40C44 36 46 26 41 22C36 26 24 25 22 24C20 30 21 36 17 40Z"), hidden=True)]
    tray = {"id": "tray", "name": "Shelf place", "root": b("tray", "column", b("goods", "stack",
        *[v(name, 64, 46, [56, 40], paths, hidden=True) for name, paths in bread.items()], w=64, h=46), t("tray-count", "0", "count"), t("tray-name", "", "small", color="$quiet", align="center", width="fill", wrap=True),
        w="fill", align="center", gap=2)}
    def slip(i, who, what, portrait, value, color):
        return {"customer": {"code": f"customer_{i}"}, "who": {"text": who, "key": f"who.{i}"}, "what": {"text": what, "key": f"what.{i}"}, portrait: {"hidden": False}, "patience": {"value": value, "bar": {"fill": color, "radius": 4}}}
    def place(name, n, art, **k): return {art: {"hidden": False}, "tray-name": {"text": name, "key": f"goods.{art}"}, "tray-count": {"text": str(n)}, **k}
    screens = {"counter": {"root": b("root", "column",
        b("day", "row", v("coin", 26, 26, [26, 26], [{"d": circle(13, 13, 12), "fill": "$honey"}, {"d": circle(13, 13, 8), "stroke": {"color": "$card", "width": 1.5}}]), t("coins", "248", "count", code="coins"),
          r("day-space", "fill", 1), t("closing", "Closing in 6:40", "small", key="closing", color="$quiet", code="closing_time"), gap=8, align="center", padding=["$edge", 56, "$edge", 12]),
        {"id": "customers", "type": "repeat", "component": "customer", "width": "fill", "height": "fill", "layout": "column", "gap": 14, "padding": ["$edge", 8, "$edge", 20], "scroll": "y", "items": [
          slip(3, "Ina", "1 plum cake", "ina", 12, "$brick"),
          slip(2, "Old Mr. Hendricks", "6 rolls, and one more if they are still warm", "hendricks", 38, "$honey"),
          slip(1, "Marta", "2 rye loaves, 1 plum cake", "marta", 70, "$leaf")]},
        b("counter-edge", "column", t("ready", "Ready on the shelf", "shelf", key="ready"),
          {"id": "shelf", "type": "repeat", "component": "tray", "width": "fill", "height": "hug", "layout": "row", "gap": 6, "items": [
            place("Rye loaf", 3, "rye"), place("Rolls", 12, "roll"), place("Plum cake", 1, "cake"), place("Pretzel", 0, "pretzel", **{"tray-count": {"text": "0", "color": "$quiet"}, "pretzel": {"hidden": False, "opacity": 0.45}})]},
          gap=12, padding=["$edge", 14, "$edge", 36], fill="$wrap", shadow={"x": 0, "y": -2, "blur": 12, "color": "#43291A2E"}),
        h="fill", fill="$counter", ink="$ink"),
      "focus": "customers/0", "new": {"components": [customer, tray], "texts": {"de": {
        "closing": "Schließt in 6:40", "ready": "Fertig im Regal", "who.1": "Marta", "who.2": "Der alte Herr Hendricks", "who.3": "Ina", "what.1": "2 Roggenbrote, 1 Pflaumenkuchen",
        "what.2": "6 Brötchen, und noch eins dazu, wenn sie noch warm sind", "what.3": "1 Pflaumenkuchen", "goods.rye": "Roggenbrot", "goods.roll": "Brötchen", "goods.cake": "Pflaumenkuchen", "goods.pretzel": "Brezel"}}}}}
    return request, layout, screens


def caravan():
    """Two screens that share parts, one with a picture nobody made yet."""
    request = "A trading game with a caravan of camels. Two screens: the market of a town where wares are bought and sold, with prices here compared to what I paid, how much the camels can still carry, and what a ware costs over the last days; and the question before the caravan leaves the town, with water, food and days to the next town. Console and computer."
    layout = {"title": "Caravan trade", "layout": {
      "look": {
        "idea": "Dyed cloth on a merchant's blanket: a deep indigo ground with bands of undyed linen woven through it. Surfaces are bands that run from edge to edge or down the whole height, never floating cards. What separates is a stitched line, short stitches with even gaps. The shape that returns is the lozenge of a woven border: it marks what is chosen, stands beside headings and ends a line. Saffron is the one thread that shows what can be done now. Prices are the loudest thing on the market. No parchment, no scrolls, no gold frames, no glow.",
        "colors": {"indigo": "#141B33", "deep": "#0D1224", "band": "#1E2846", "linen": "#EFE6D2", "sand": "#B9AE98", "stitch": "#EFE6D240", "saffron": "#F2A71B", "onSaffron": "#1A1305", "gain": "#8CC98A", "loss": "#F0876B"},
        "numbers": {"tight": 8, "near": 16, "group": 32, "wide": 56, "edge": 96},
        "textStyles": {"town": {"size": 64, "weight": 500, "lineHeight": 1.05, "spacing": -1}, "price": {"size": 88, "weight": 500, "lineHeight": 1, "spacing": -2}, "title": {"size": 40, "weight": 500, "lineHeight": 1.15},
          "row": {"size": 28, "weight": 500, "lineHeight": 1.2}, "body": {"size": 24, "weight": 400, "lineHeight": 1.45}, "label": {"size": 20, "weight": 500, "lineHeight": 1.3, "spacing": 0.4}}},
      "parts": [
        {"id": "action", "name": "Button", "shows": "the words of an action; the main one of a screen is filled with saffron, the others only stand on the cloth. The chosen one gets a lozenge at its left"},
        {"id": "ware", "name": "Row of the market", "shows": "name of a ware, price here, change against what was paid with an arrow and colour, how many the caravan has. The chosen row is a linen band with a lozenge"},
        {"id": "supply", "name": "Supply line", "shows": "name, amount in words and a bar, for water, food and load; the bar turns to the warning colour when it is short"}],
      "screens": [
       {"id": "market", "name": "Market", "purpose": "Decide what to buy or sell here. First the price of the chosen ware, then the list of wares with gain and loss, then what the camels can still carry, last the coins.",
        "width": 1920, "height": 1080, "also": [[1440, 1080], [2560, 1080]], "safe": [96, 54, 96, 54], "target": 48, "focus": "wares", "behind": "nothing, the cloth fills the screen",
        "regions": [
          {"name": "Town", "place": "along the upper edge over the full width, about 150 px high: name at the left, day and coins at the right", "elements": [
            el("town", "text", says="Taghaza"), el("day", "text", says="Day 41, morning market"), el("coins", "text", says="1,260 dinars")]},
          {"name": "Wares", "place": "the left side under the town, takes the width that is left, at least 640 px", "elements": [
            el("head", "text", says="Ware Price here Against paid Loaded"),
            el("wares", "list", each="button", part="ware", entries=["Rock salt 38 -12 24", "Indigo cloth 210 +64 8", "Dates 14 +3 0", "Copper bars 165 -5 12", "Leather, tanned with acacia 52 +9 6", "Glass beads 97 0 0"], does="chooses the ware",
               shows="Indigo cloth is chosen; plus is a gain, minus a loss")]},
          {"name": "The chosen ware", "place": "the right side, 640 px wide on a wide screen, over the height down to the lower edge, on a band of its own; its picture runs to the edges at its top", "elements": [
            el("ware-picture", "picture", shows="folded bolts of deep blue indigo cloth in a pile on a woven mat, seen from slightly above, morning sun from the left, the right third quiet"),
            el("ware-name", "text", says="Indigo cloth"), el("ware-price", "text", says="210"), el("ware-paid", "text", says="Paid 146 in Walata"),
            el("history", "figure", shows="the price of the last ten days as a stepped line, rising from 150 to 210, today marked"), el("amount-label", "text", says="Sell 5 of 8"),
            el("amount", "slider", shows="0 to 8, now 5"), el("sell", "button", says="Sell for 1,050", part="action", does="sells the chosen amount")]},
          {"name": "Caravan", "place": "at the lower edge under the wares, as wide as they are", "elements": [
            el("load", "progress", part="supply", says="Load 1,120 of 1,600 kg", shows="0 to 1600, now 1120"), el("leave", "button", says="Leave town", part="action", opens="departure")]}]},
       {"id": "departure", "name": "Departure", "purpose": "Make sure that the caravan can reach the next town. First where it goes and how many days it takes, then whether water and food last, then the two answers.",
        "width": 1920, "height": 1080, "also": [[1440, 1080], [2560, 1080]], "safe": [96, 54, 96, 54], "target": 48, "focus": "stay",
        "behind": "the market, darkened so far that it can hardly be read",
        "regions": [
          {"name": "The way", "place": "a band over the full width, in the middle of the height; the way at its left half", "elements": [
            el("question", "text", says="Leave for Walata?"), el("route", "figure", shows="a line of stitches from town to town with a mark for each of nine nights, two wells on it as filled lozenges"),
            el("days", "text", says="9 days through the dunes, wells on day 3 and day 7")]},
          {"name": "Supplies", "place": "in the band, right half, beside the way", "elements": [
            el("water", "progress", part="supply", says="Water 5 days", shows="0 to 5, now 5; the next well is on day 3"), el("food", "progress", part="supply", says="Food 7 of 9 days", shows="0 to 9, now 7; too little, in the warning colour"),
            el("warning", "text", says="Food runs out two days before Walata.")]},
          {"name": "Answers", "place": "under the band, at the same left line, beside each other", "elements": [
            el("stay", "button", says="Buy more food", part="action", does="goes back to the market"), el("go", "button", says="Leave anyway", part="action", does="the caravan leaves")]}]}]}}

    def lozenge(id, w, h, **k): return v(id, w, h, [w, h], [{"d": f"M{w/2} 0L{w} {h/2}L{w/2} {h}L0 {h/2}Z"}], **k)
    def stitches(id, **k): return {"id": id, "type": "box", "width": "fill", "height": 2, "clip": True, "layout": "stack", "children": [
        v(id + "-thread", 2400, 2, [2400, 2], [{"d": "".join(f"M{x} 1h14" for x in range(0, 2400, 24)), "stroke": {"color": "$stitch", "width": 2}}])], **k}
    action = {"id": "action", "name": "Button", "root": c("action", "button", "row",
        lozenge("action-mark", 14, 22, ink="$saffron", opacity=0), t("action-text", "", "row"),
        w="hug", h=68, gap=16, align="center", justify="center", padding=[24, 0, 40, 0], min=[200, None],
        states={"hover": {"fill": "$band"}, "focused": {"stroke": {"color": "$saffron", "width": 3}, "parts": {"action-mark": {"opacity": 1}}}, "pressed": {"scale": 0.97}}, change={"ms": 120, "ease": "out"})}
    ware = {"id": "ware", "name": "Row of the market", "root": c("ware", "button", "row",
        b("ware-lead", "stack", lozenge("ware-mark", 18, 28, ink="$saffron", opacity=0, place={"x": "center", "y": "center"}), w=56, h="fill"),
        t("ware-title", "", "row", width="fill", wrap=True, lines=2, overflow="ellipsis"), t("ware-here", "0", "row", width=110, align="end"),
        b("ware-change", "row", v("up", 16, 14, [16, 14], [{"d": "M8 1L15 13H1Z"}], ink="$gain", hidden=True), v("down", 16, 14, [16, 14], [{"d": "M8 13L15 1H1Z"}], ink="$loss", hidden=True), t("ware-diff", "", "row", color="$sand", width=64, align="end"), w=170, gap=6, align="center", justify="end"),
        t("ware-have", "0", "row", width=130, align="end", color="$sand"),
        h=92, align="center", padding=[0, 0, 32, 0],
        states={"hover": {"fill": "$band"}, "focused": {"stroke": {"color": "$saffron", "width": 3}, "fill": "$band", "parts": {"ware-mark": {"opacity": 1}}}, "pressed": {"scale": 0.99}}, change={"ms": 120, "ease": "out"})}
    supply = {"id": "supply", "name": "Supply line", "root": b("supply", "column", b("supply-words", "row", t("supply-name", "", "row"), t("supply-amount", "", "body", color="$sand", width="fill", align="end"), align="end", gap=16),
        {"id": "supply-bar", "type": "control", "role": "progress", "width": "fill", "height": 10, "range": [0, 1], "value": 0, "track": {"size": 10, "fill": "$stitch"}, "bar": {"fill": "$linen"}}, gap=10)}
    def row(i, name, price, diff, have, **k):
        kind = {"+": "up", "-": "down"}.get(diff[0])
        return {"ware": {"code": f"ware_{i}", **k}, "ware-title": {"text": name}, "ware-here": {"text": price}, "ware-diff": {"text": diff, **({"color": "$gain" if kind == "up" else "$loss"} if kind else {})}, "ware-have": {"text": have}, **({kind: {"hidden": False}} if kind else {})}
    def sup(id, name, amount, top, value, **bar): return use(id, "supply", {"supply-name": {"text": name}, "supply-amount": {"text": amount}, "supply-bar": {"range": [0, top], "value": value, "code": id, **bar}}, width="fill")
    ring = {"x": 0, "y": 0, "blur": 0, "spread": 4, "color": "$linen"}
    main = {"fill": "$saffron", "ink": "$onSaffron", "states": {"hover": {"fill": "#FFBB3D"}, "focused": {"shadow": ring, "parts": {"action-mark": {"opacity": 1}}}, "pressed": {"scale": 0.97}}}
    chosen = row(2, "Indigo cloth", "210", "+64", "8", fill="$linen", ink="$indigo", states={"focused": {"shadow": {"x": 0, "y": 0, "blur": 0, "spread": 4, "color": "$saffron"}, "parts": {"ware-mark": {"opacity": 1}}}, "pressed": {"scale": 0.99}})
    chosen["ware-diff"]["color"] = "#2F6B2E"; chosen["up"]["ink"] = "#2F6B2E"; chosen["ware-have"]["color"] = "$indigo"; chosen["ware-mark"] = {"ink": "#B26F00", "opacity": 1}
    weave = "".join(f"M12 {y}L22 {y+15}L12 {y+30}L2 {y+15}Z" for y in range(4, 1080, 38))
    prices = [150, 150, 158, 154, 166, 172, 170, 188, 196, 210]
    px = lambda i: 8 + i * 56
    py = lambda p: 104 - (p - 145) * 1.4
    step = f"M{px(0)} {py(prices[0]):.1f}" + "".join(f"H{px(i)}V{py(p):.1f}" for i, p in enumerate(prices) if i) + "H544"
    market = b("root", "column",
      b("head-band", "row", b("town-side", "row", lozenge("town-mark", 22, 34, ink="$saffron"), t("town", "Taghaza", "town"), w="hug", gap=20, align="center"),
        t("day", "Day 41, morning market", "body", color="$sand"), r("head-space", "fill", 1), t("coins", "1,260 dinars", "title", code="coins"),
        gap=32, align="center", padding=["$edge", 66, "$edge", 30]),
      stitches("head-line"),
      b("body", "row",
        b("left", "column",
          b("head", "row", t("h1", "Ware", "label", color="$sand", width="fill"), t("h2", "Price here", "label", color="$sand", width=110, align="end"), t("h3", "Against paid", "label", color="$sand", width=170, align="end"), t("h4", "Loaded", "label", color="$sand", width=130, align="end"),
            padding=[56, 24, 32, 12], align="center"),
          {"id": "wares", "type": "repeat", "component": "ware", "width": "fill", "height": "fill", "layout": "column", "gap": 4, "scroll": "y", "items": [
            row(1, "Rock salt", "38", "-12", "24"), chosen, row(3, "Dates", "14", "+3", "0"),
            row(4, "Copper bars", "165", "-5", "12"), row(5, "Leather, tanned with acacia", "52", "+9", "6"), row(6, "Glass beads", "97", "0", "0")]},
          stitches("left-line"),
          b("caravan", "row", sup("load", "Load", "1,120 of 1,600 kg", 1600, 1120), use("leave", "action", {"action": {"code": "leave_button"}, "action-text": {"text": "Leave town"}}), gap=48, align="center", padding=[56, 28, 0, 64]),
          h="fill", padding=[40, 0, 56, 0], min=[600, None]),
        b("border", "stack", v("weave", 24, 1080, [24, 1080], [{"d": weave, "fill": "$saffron"}, {"d": "".join(f"M12 {y+8}L17 {y+15}L12 {y+22}L7 {y+15}Z" for y in range(4, 1080, 38)), "fill": "$indigo"}, {"d": "M0 0V1080M24 0V1080", "stroke": {"color": "$linen", "width": 2}}]), w=24, h="fill", clip=True, fill="$deep"),
        b("ware-panel", "column",
          {"id": "ware-picture", "type": "image", "width": "fill", "height": "fill", "fit": "cover", "shows": "folded bolts of deep blue indigo cloth in a pile on a woven mat, seen from slightly above, morning sun from the left, the right third quiet"},
          b("ware-words", "column",
            b("ware-line", "row", b("ware-what", "column", t("ware-name", "Indigo cloth", "title", width="fill", wrap=True), t("ware-paid", "Paid 146 in Walata", "body", color="$sand"), gap=4), t("ware-price", "210", "price", code="ware_price"), gap=24, align="end"),
            v("history", "fill", 112, [552, 112], [{"d": "".join(f"M{x} {py(146):.1f}h4" for x in range(0, 552, 12)), "stroke": {"color": "$sand", "width": 2}}, {"d": step, "stroke": {"color": "$linen", "width": 3, "join": "miter"}}, {"d": f"M{px(9)} {py(210)-11:.1f}L{px(9)+8} {py(210):.1f}L{px(9)} {py(210)+11:.1f}L{px(9)-8} {py(210):.1f}Z", "fill": "$saffron"}]),
            b("deal", "column", t("amount-label", "Sell 5 of 8", "row", code="amount_text"),
              {"id": "amount", "type": "control", "role": "slider", "width": "fill", "height": 48, "range": [0, 8], "step": 1, "value": 5, "code": "sell_amount", "track": {"size": 6, "fill": "$stitch"}, "bar": {"fill": "$saffron"},
               "thumb": {"width": 18, "height": 36, "fill": "$linen"}, "radius": 4, "states": {"focused": {"shadow": ring}}}, gap=8),
            use("sell", "action", {"action": {**main, "width": "fill", "code": "sell_button"}, "action-text": {"text": "Sell for 1,050"}, "action-mark": {"ink": "$onSaffron"}}),
            gap=28, padding=[56, 36, "$edge", 64]),
          w=700, h="fill", fill="$band"),
        h="fill"),
      h="fill", fill="$indigo", ink="$linen")
    def nights():
        out = [{"d": "".join(f"M{x} 40h14" for x in range(10, 790, 24)), "stroke": {"color": "$sand", "width": 3}}]
        for i in range(10):
            x, big = 20 + i * 84.4, i in (0, 9)
            w = 11 if i in (3, 7) else 6
            out.append({"d": f"M{x:.1f} {40 - 1.5 * w}L{x + w:.1f} 40L{x:.1f} {40 + 1.5 * w}L{x - w:.1f} 40Z" if not big else f"M{x:.1f} 14L{x + 17:.1f} 40L{x:.1f} 66L{x - 17:.1f} 40Z", "fill": "$linen" if big or i in (3, 7) else "$band", **({} if big or i in (3, 7) else {"stroke": {"color": "$sand", "width": 2}})})
        return out
    departure = b("root", "column", r("above", "fill", "fill"),
      b("band", "column", stitches("band-top"),
        b("band-in", "row",
          b("way", "column", t("question", "Leave for Walata?", "town", width="fill", wrap=True), v("route", "fill", 80, [800, 80], nights(), max=[800, None]) , t("days", "9 days through the dunes, wells on day 3 and day 7", "body", color="$sand", width="fill", wrap=True), gap=28),
          b("supplies", "column", sup("water", "Water", "5 days", 5, 5), sup("food", "Food", "7 of 9 days", 9, 7, bar={"fill": "$loss"}), t("warning", "Food runs out two days before Walata.", "body", color="$loss", width="fill", wrap=True), w=520, gap=30),
          gap=96, align="center", padding=["$edge", 88, "$edge", 88]),
        stitches("band-bottom"), fill="$band"),
      b("below", "row", use("stay", "action", {"action": {**main, "code": "buy_food_button"}, "action-text": {"text": "Buy more food"}, "action-mark": {"ink": "$onSaffron"}}), use("go", "action", {"action": {"code": "leave_anyway_button"}, "action-text": {"text": "Leave anyway"}}),
        h="fill", gap=24, padding=["$edge", 40, "$edge", 0]),
      h="fill", fill="#0D1224E6", ink="$linen")
    screens = {"market": {"root": market, "focus": "wares/1", "new": {"components": [action, ware, supply]}},
               "departure": {"root": departure, "focus": "stay", "backdrop": "#2A3252"}}
    return request, layout, screens


def dive():
    """An overlay in Chinese on which nothing can be used."""
    request = "驾驶深海潜水器的游戏内界面：深度、下潜速度、航向、氧气、电量、声呐、当前任务，还有靠近热液喷口时的采集提示。画面中间要留空。"
    layout = {"title": "潜水器驾驶界面", "layout": {
      "look": {
        "idea": "读数像是用白漆直接喷在观察窗的玻璃上：没有面板，没有边框，只有细线、刻度和模板喷字一样的断口。所有刻度尺都贴着画面边缘走，像窗框上的标线。国际橙只表示正在变化、需要看一眼的东西，一次最多两处。靠边的画面压暗，让白字在海水和灯光前都读得清。不做发光，不做扫描线，不做科幻六边形。",
        "colors": {"paint": "#EEF3F1", "faint": "#EEF3F1A6", "hair": "#EEF3F159", "orange": "#FF7A1A", "abyss": "#04141A", "abyssClear": "#04141A00", "low": "#FFC24D"},
        "numbers": {"tight": 6, "near": 14, "group": 32, "edge": 64},
        "textStyles": {"depth": {"size": 108, "weight": 500, "lineHeight": 1, "spacing": -2}, "value": {"size": 34, "weight": 500, "lineHeight": 1.1}, "unit": {"size": 24, "weight": 400, "lineHeight": 1.1},
                       "label": {"size": 20, "weight": 400, "lineHeight": 1.3}, "scale": {"size": 18, "weight": 400, "lineHeight": 1}, "task": {"size": 26, "weight": 500, "lineHeight": 1.4}}},
      "screens": [{
        "id": "dive", "name": "驾驶", "purpose": "一边开潜水器一边用余光确认能不能继续往下：先看到深度，再看到氧气和电量，需要转向时看航向和声呐，最后才是任务文字。",
        "width": 1920, "height": 1080, "also": [[1440, 1080], [2560, 1080]], "safe": [48, 40, 48, 40], "target": 48,
        "behind": "正在运行的游戏：很暗的深海，潜水器的灯在画面中下方照出一块灰绿色的海底",
        "regions": [
          {"name": "深度", "place": "贴着左边缘的竖直刻度尺，占画面高度的大半；大号深度数字挨着刻度尺，在垂直正中", "elements": [
            el("ruler", "figure", shows="竖直刻度尺，每 10 米一格，每 50 米一条长线和数字，当前深度处有橙色指针"), el("depth", "text", says="1284 米"), el("sink", "text", says="下潜 0.6 米/秒")]},
          {"name": "航向", "place": "贴着上边缘，水平居中，宽 640", "elements": [
            el("compass", "figure", shows="水平的航向刻度，中间一个朝下的小三角"), el("heading", "text", says="042° 东北")]},
          {"name": "声呐", "place": "右下角，直径 260 的半开圆", "elements": [
            el("sonar", "figure", shows="以潜水器为圆心的三圈距离线，前方扇面，两个静止回波和一个橙色的目标回波"), el("range", "text", says="声呐 400 米")]},
          {"name": "余量", "place": "左下角，刻度尺下面，两条短横条", "elements": [
            el("oxygenLabel", "text", says="氧气 3 小时 12 分"), el("oxygen", "progress", shows="0 到 100，现在 71"), el("batteryLabel", "text", says="电量 28%"), el("battery", "progress", shows="0 到 100，现在 28，偏低，用提醒色")]},
          {"name": "任务", "place": "右上角，右对齐，宽度不超过 420", "elements": [
            el("task", "text", says="找到三号热液喷口"), el("distance", "text", says="前方 210 米，再下潜 36 米")]},
          {"name": "提示", "place": "水平居中，靠下，离底边约 150", "elements": [el("prompt", "text", says="按住 E 采集水样")]}]}]}}
    # a scale: 10 m = 22 px, the middle is 1284 m
    H = 640
    def y(m): return H / 2 + (m - 1284) * 2.2
    marks = [m for m in range(1140, 1430, 10) if 4 < y(m) < H - 4]
    short = "".join(f"M0 {y(m):.1f}H14" for m in marks if m % 50)
    long = "".join(f"M0 {y(m):.1f}H34" for m in marks if m % 50 == 0)
    ruler = b("ruler", "stack",
      v("ruler-marks", 48, H, [48, H], [{"d": f"M1 0V{y(1284) - 26:.1f}M1 {y(1284) + 26:.1f}V{H}", "stroke": {"width": 2}}, {"d": short, "stroke": {"width": 2, "color": "$faint"}}, {"d": long, "stroke": {"width": 3}}]),
      *[t(f"ruler-{m}", str(m), "scale", color="$faint", place={"dx": 46, "dy": round(y(m) - 9, 1)}) for m in marks if m % 50 == 0 and abs(m - 1284) > 40],
      v("ruler-now", 44, 30, [44, 30], [{"d": "M0 13.5H26V16.5H0Z"}, {"d": "M22 4L44 15L22 26Z"}], ink="$orange", place={"y": "center"}), w=100, h=H)
    W = 640
    def x(d): return W / 2 + (d - 42) * 6.4
    deg = [d for d in range(-10, 96, 5) if 0 <= x(d) <= W]
    compass = b("compass", "stack",
      v("compass-marks", W, 26, [W, 26], [{"d": "".join(f"M{x(d):.1f} 0V{22 if d % 45 == 0 else 14 if d % 15 == 0 else 7}" for d in deg if abs(d - 42) > 1), "stroke": {"width": 2}}, {"d": f"M0 1H{W}", "stroke": {"width": 2, "color": "$hair"}}]),
      *[t(f"compass-{n}", w, "scale", color="$faint", place={"dx": round(x(d) - 9, 1), "dy": 30}) for n, d, w in (("n", 0, "北"), ("e", 90, "东")) if 20 < x(d) < W - 20],
      v("compass-now", 18, 12, [18, 12], [{"d": "M0 0H18L9 12Z"}], ink="$orange", place={"x": "center"}), w=W, h=48)
    S = 130
    def arc(rad, a, z): return f"M{pt(S, S, rad, a)}A{rad} {rad} 0 {int(z - a > 180)} 1 {pt(S, S, rad, z)}"
    sonar = v("sonar", 260, 188, [260, 188], [
      {"d": f"M{pt(S, S, 126, -130)}A126 126 0 0 1 {pt(S, S, 126, -50)}L{S} {S}Z", "fill": "#EEF3F11F"},
      {"d": arc(126, -205, 25), "stroke": {"width": 2.5}}, {"d": arc(84, -190, 10), "stroke": {"width": 1.5, "color": "$faint"}}, {"d": arc(42, -180, 0), "stroke": {"width": 1.5, "color": "$faint"}},
      {"d": "".join(f"M{pt(S, S, 126, a)}L{pt(S, S, 116, a)}" for a in range(-190, 20, 20)), "stroke": {"width": 2}},
      {"d": f"M{S} 120L{S + 8} 142L{S} 137L{S - 8} 142Z"},
      {"d": circle(66, 92, 5) + circle(205, 110, 4), "fill": "$faint"},
      {"d": circle(158, 58, 7), "fill": "$orange"}, {"d": arc(77, -76, -61), "stroke": {"width": 2, "color": "$orange"}}])
    def bar(id, value, color):
        return {"id": id, "type": "control", "role": "progress", "code": id, "width": 300, "height": 10, "range": [0, 100], "value": value, "track": {"size": 2, "fill": "$hair"}, "bar": {"fill": color}}
    screens = {"dive": {"root": b("root", "stack",
        r("shade-left", 620, "fill", fill={"type": "linear", "angle": 0, "stops": [[0, "#04141AC7"], [1, "$abyssClear"]]}),
        r("shade-right", 620, "fill", fill={"type": "linear", "angle": 180, "stops": [[0, "#04141AB3"], [1, "$abyssClear"]]}, place={"x": "end"}),
        r("shade-top", "fill", 170, fill={"type": "linear", "angle": 90, "stops": [[0, "#04141A99"], [1, "$abyssClear"]]}),
        b("depth-side", "row", ruler,
          b("depth-read", "column", b("depth", "row", t("depth-value", "1284", "depth", code="depth_value"), b("depth-unit-box", "column", t("depth-unit", "米", "unit"), w="hug", padding=[0, 0, 0, 14]), w="hug", gap=10, align="end"),
            b("sink", "row", v("sink-arrow", 14, 18, [14, 18], [{"d": "M7 0V15M1 10L7 16L13 10", "stroke": {"width": 2.5}}], ink="$orange"), t("sink-text", "下潜 0.6 米/秒", "unit", code="sink_speed"), w="hug", gap=10, align="center"),
            w="hug", gap=6), w="hug", gap=22, align="center", place={"y": "center", "dx": "$edge", "dy": -60}),
        b("top", "column", compass, t("heading", "042° 东北", "value", code="heading_text"), w="hug", gap=8, align="center", place={"x": "center", "dy": 44}),
        b("left-over", "column",
          b("oxygen-group", "column", t("oxygenLabel", "氧气 3 小时 12 分", "label", code="oxygen_text"), bar("oxygen", 71, "$paint"), w="hug", gap="$tight"),
          b("battery-group", "column", t("batteryLabel", "电量 28%", "label", color="$low", code="battery_text"), bar("battery", 28, "$low"), w="hug", gap="$tight"),
          w="hug", gap=22, place={"y": "end", "dx": "$edge", "dy": -56}),
        b("mission", "column", t("task", "找到三号热液喷口", "task", align="end", code="task_text"), t("distance", "前方 210 米，再下潜 36 米", "label", color="$faint", align="end", code="task_distance"),
          w="hug", gap="$tight", align="end", padding=[0, 0, 18, 0], stroke={"color": "$orange", "width": [0, 0, 3, 0]}, place={"x": "end", "dx": -64, "dy": 60}),
        b("sonar-group", "column", sonar, t("range", "声呐 400 米", "label", color="$faint"), w="hug", gap=10, align="center", place={"x": "end", "y": "end", "dx": -64, "dy": -52}),
        b("prompt", "row", t("prompt-hold", "按住", "task"), b("key", "stack", t("key-text", "E", "value", color="$abyss", place={"x": "center", "y": "center"}), w=46, h=46, fill="$paint", radius=6),
          t("prompt-do", "采集水样", "task"), w="hug", gap=14, align="center", place={"x": "center", "y": "end", "dy": -150}, code="sample_prompt"),
        h="fill", ink="$paint"),
      "backdrop": {"type": "radial", "stops": [[0, "#5C7F78"], [0.35, "#2F5753"], [1, "#0A2A30"]]}}}
    return request, layout, screens

