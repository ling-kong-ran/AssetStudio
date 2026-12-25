"""Where the paths of a vector reach, and a vector as an SVG file."""

from __future__ import annotations

import cmath
import math
import re
from typing import Any, Iterator
from xml.sax.saxutils import quoteattr

_PIECE = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])|([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")
_FLAG = re.compile(r"[\s,]*([01])")
_TAKES = dict(m=2, l=2, h=1, v=1, c=6, s=4, q=4, t=2, a=7, z=0)


def _commands(d: str) -> Iterator[tuple[str, list[float]]]:
    at, letter = 0, ""
    while found := _PIECE.search(d, at):
        if found[1]:
            letter, at = found[1], found.end()
            if letter in "Zz":
                yield letter, []
                continue
        numbers = []
        while len(numbers) < _TAKES[letter.lower()]:
            # The two flags of an arc may stand without a space before what follows.
            found = _FLAG.match(d, at) if letter in "Aa" and len(numbers) in (3, 4) else _PIECE.search(d, at)
            if not found or found.re is _PIECE and found[1]:
                return
            numbers.append(float(found[found.lastindex]))
            at = found.end()
        yield letter, numbers
        letter = {"M": "L", "m": "l"}.get(letter, letter)


def points(d: str) -> Iterator[complex]:
    """Points whose hull holds the path."""
    for _, _, passed in _walk(d):
        yield from passed


def _walk(d: str) -> Iterator[tuple[str, list[float], list[complex]]]:
    """The commands of a path, each with the points that lead to its end: the control points of a curve, and those where the
    tangents of an arc meet. So the first and the last way between them are the directions in which it begins and ends."""
    here = start = handle = 0j
    for letter, numbers in _commands(d):
        kind, base = letter.lower(), here if letter.islower() else 0j
        passed: list[complex] = []
        if kind == "z":
            here = start
        elif kind == "h":
            here = complex(numbers[0] + base.real, here.imag)
        elif kind == "v":
            here = complex(here.real, numbers[0] + base.imag)
        elif kind == "a":
            end = base + complex(*numbers[5:])
            passed += _arc(here, end, *numbers[:5])
            here = end
        else:
            given = [base + complex(*numbers[i:i + 2]) for i in range(0, len(numbers), 2)]
            if kind in "st":
                passed.append(mirrored := 2 * here - handle)
            handle = mirrored if kind == "t" else given[-2] if kind in "scq" else given[-1]
            passed += given
            here = given[-1]
        if kind not in "scqt":
            handle = here
        if kind == "m":
            start = here
        yield letter, numbers, [*passed, here]


def spiky(node: dict[str, Any]) -> bool:
    """Whether a line has a corner where its miter would be more than four times as long as the line is wide, so that SVG and web
    pages cut it off."""
    return any(abs(cmath.phase((after - at) / (before - at))) < 2 * math.asin(1 / 4)
               for path in node["paths"] if "stroke" in path and path["stroke"].get("join", "miter") == "miter" for before, at, after in _corners(path["d"]))


def _corners(d: str) -> Iterator[tuple[complex, complex, complex]]:
    """Where two pieces of the path meet, with the points that tell from where the line comes and to where it goes on."""
    here = start = 0j
    before = first = None  # where the last piece came from, and where the first one went
    for letter, _, passed in _walk(d):
        if letter in "Mm":
            here = start = passed[-1]
            before = first = None
            continue
        way = [here, *passed]
        after = next((point for point in way if point != here), None)
        if after is not None:
            if before is not None:
                yield before, here, after
            first, here = after if first is None else first, way[-1]
            before = next(point for point in way[::-1] if point != here)
        if letter in "Zz":
            if before is not None:
                yield before, start, first
            here, before, first = start, None, None


def long_ends(d: str, by: float) -> str:
    """The path with its open ends that much longer, straight on: a square cap for what can only end a line flat."""
    lines: list[tuple[list[str], list[complex]]] = []
    for letter, numbers, passed in _walk(d):
        if letter not in "MmZz":
            lines[-1][0].append(letter + " ".join(f"{number:g}" for number in numbers))
            lines[-1][1].extend(passed)
            continue
        if letter in "Zz":
            lines[-1][0].append("Z")
        lines.append(([], passed[-1:]))  # what follows a Z without an M begins where that one did

    def past(way: list[complex], otherwise: complex) -> str:
        end = way[0]
        end += by * next(((end - point) / abs(end - point) for point in way if point != end), otherwise)
        return f"{end.real:g} {end.imag:g}"

    out = []
    for words, way in lines:
        if words and words[-1] != "Z":
            words = [f"L{way[0].real:g} {way[0].imag:g}", *words, "L" + past(way[::-1], 1)]
            out += ["M" + past(way, -1), *words]
        elif words:
            out += [f"M{way[0].real:g} {way[0].imag:g}", *words]
    return "".join(out)


def _arc(a: complex, b: complex, rx: float, ry: float, turn: float, large: float, sweep: float, steps: int = 32) -> Iterator[complex]:
    """As in the implementation notes of SVG, F.6.5."""
    rx, ry = abs(rx), abs(ry)
    if a == b or not rx or not ry:
        return
    lean = cmath.rect(1, math.radians(turn))
    half = (a - b) / 2 / lean
    grow = (half.real / rx) ** 2 + (half.imag / ry) ** 2
    if grow > 1:
        rx, ry, grow = rx * math.sqrt(grow), ry * math.sqrt(grow), 1
    way = math.sqrt(max(0.0, 1 / grow - 1)) * (-1 if bool(large) == bool(sweep) else 1)
    centre = way * complex(rx * half.imag / ry, -ry * half.real / rx)
    first, last = (cmath.phase(complex((p - centre).real / rx, (p - centre).imag / ry)) for p in (half, -half))
    span = (last - first) % (2 * math.pi) if sweep else -((first - last) % (2 * math.pi))
    middle = centre * lean + (a + b) / 2
    out = 1 / math.cos(span / steps / 2)
    for i in range(steps):
        angle = first + span * (i + 0.5) / steps
        yield middle + out * complex(rx * math.cos(angle), ry * math.sin(angle)) * lean


def overhang(node: dict[str, Any], size: tuple[float, float] | None = None) -> tuple[float, float, float, float]:
    """How far the paths go past the view on each side, in units of the view, or in px for a node of `size`."""
    width, height = node["view"]
    out = [0.0, 0.0, 0.0, 0.0]
    for path in node["paths"]:
        stroke = path.get("stroke")
        # A miter may be up to four times as long as the line is wide.
        line = stroke["width"] / 2 * (4 if stroke.get("join", "miter") == "miter" else math.sqrt(2)) if stroke else 0
        for point in points(path["d"]):
            out = [max(a, b) for a, b in zip(out, (line - point.real, line - point.imag, point.real + line - width, point.imag + line - height))]
    if size is None:
        return tuple(out)
    scale = min(size[0] / width, size[1] / height)
    spare = ((size[0] - width * scale) / 2, (size[1] - height * scale) / 2)
    return tuple(max(0.0, side * scale - spare[i % 2]) for i, side in enumerate(out))


def svg(node: dict[str, Any], size: tuple[float, float], ink: str | None, around: tuple[float, float, float, float] = (0, 0, 0, 0)) -> str:
    """A vector whose view, and `around` it on each side, fills a picture of `size`. `ink`: color of paths without one."""
    left, top, right, bottom = around
    width, height = node["view"]

    def colored(name, value):
        return {name: value[:7], **({f"{name}-opacity": f"{int(value[7:], 16) / 255:.4g}"} if value[7:] != "FF" else {})}

    def path(row):
        line = row.get("stroke")
        words = {"d": row["d"], **(colored("fill", row.get("fill") or ink) if row.get("fill") or not line else {"fill": "none"})}
        if row.get("evenodd"):
            words["fill-rule"] = "evenodd"
        if line:
            words |= {**colored("stroke", line.get("color") or ink), "stroke-width": f"{line['width']:g}"}
            words |= {f"stroke-line{name}": line[name] for name in ("cap", "join") if name in line}
        return "<path " + " ".join(f"{name}={quoteattr(value)}" for name, value in words.items()) + "/>"

    box = f"{-left:g} {-top:g} {width + left + right:g} {height + top + bottom:g}"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]:g}" height="{size[1]:g}" viewBox="{box}">'
            + "".join(map(path, node["paths"])) + "</svg>\n")


def rounded(x: float, y: float, width: float, height: float, radius, inset=(0, 0, 0, 0)) -> str:
    """The outline of a box with round corners, or with `inset` the inner edge of a line of these widths along it, as CSS draws it."""
    sums = ((width, radius[0] + radius[1]), (height, radius[1] + radius[2]), (width, radius[2] + radius[3]), (height, radius[3] + radius[0]))
    fits = min([1.0, *(side / total for side, total in sums if total)])
    left, top, right, bottom = inset
    x0, y0, x1, y1 = x + left, y + top, x + width - right, y + height - bottom
    (ax, ay), (bx, by), (cx, cy), (dx, dy) = ((max(0, side * fits - across), max(0, side * fits - down))
                                              for side, across, down in zip(radius, (left, right, right, left), (top, top, bottom, bottom)))
    return (f"M{x0 + ax:g} {y0:g}H{x1 - bx:g}A{bx:g} {by:g} 0 0 1 {x1:g} {y0 + by:g}V{y1 - cy:g}A{cx:g} {cy:g} 0 0 1 {x1 - cx:g} {y1:g}"
            f"H{x0 + dx:g}A{dx:g} {dy:g} 0 0 1 {x0:g} {y1 - dy:g}V{y0 + ay:g}A{ax:g} {ay:g} 0 0 1 {x0 + ax:g} {y0:g}Z")
