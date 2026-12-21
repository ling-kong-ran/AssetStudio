#!/usr/bin/env python3
"""The AssetStudio mark, drawn once: app icon, installer icon, favicon and the in-app brand mark.

    python scripts/render_brand_icons.py

One geometry (an aperture: a ring and six blade edges around a hexagonal opening) writes every file that shows
the brand, so the desktop app, the installer, the browser tab, the website and the operator console cannot drift apart:
build/icon.png (1024), build/icon.ico, build/installerHeader.bmp (150x57), build/installerSidebar.bmp (164x314),
public/icon.png (256), public/icon.svg, public/favicon.ico and src/shell/brandMarkPaths.ts.
Colours are the design system's chrome and accent (src/design/tokens.css); change them there and here together.
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ACCENT = (242, 158, 56)           # --accent
TILE_TOP, TILE_BOTTOM = (46, 41, 36), (23, 20, 18)
RING, OPENING = 0.300, 0.140      # radii as a share of the tile's side
SS = 8                            # supersampling for the raster files


def geometry(side: float, width: float = 0.0) -> tuple[float, float, list[tuple[float, float]], list[tuple[tuple[float, float], tuple[float, float]]]]:
    """Centre, ring radius, the opening's hexagon and the six blade edges, in `side` units."""
    c, r, h = side / 2, side * RING, side * OPENING
    hexagon = [(c + h * math.cos(math.radians(60 * k + 60)), c - h * math.sin(math.radians(60 * k + 60))) for k in range(6)]
    blades = []
    for k in range(6):
        (ax, ay), (bx, by) = hexagon[(k + 1) % 6], hexagon[k]
        dx, dy = bx - ax, by - ay
        n = math.hypot(dx, dy)
        dx, dy = dx / n, dy / n
        # Each edge starts at one corner of the opening, runs through the next and ends on the ring.
        px, py = ax - c, ay - c
        t = -(px * dx + py * dy) + math.sqrt((px * dx + py * dy) ** 2 - (px * px + py * py - r * r))
        # A round cap would poke through the ring: stop half a line width short so it ends inside the ring's stroke.
        t -= width / 2
        blades.append(((ax, ay), (ax + dx * t, ay + dy * t)))
    return c, r, hexagon, blades


def stroke(size: int) -> float:
    # A tenth of the ring's diameter, as line icons are drawn; a little heavier where there are few pixels.
    return 0.052 if size >= 128 else 0.060 if size >= 48 else 0.068


def small(size: int) -> bool:
    # Below 32 px six blade edges turn to mud: the mark becomes a solid disc with the hexagonal opening cut out.
    return size < 32


def tile(size: int) -> Image.Image:
    n = size * SS
    w = max(1, round(n * stroke(size)))
    c, r, hexagon, blades = geometry(n, w)
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    grad = Image.new("RGBA", (1, n))
    for y in range(n):
        f = y / (n - 1)
        grad.putpixel((0, y), tuple(round(a + (b - a) * f) for a, b in zip(TILE_TOP, TILE_BOTTOM)) + (255,))
    mask = Image.new("L", (n, n), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, n - 1, n - 1), radius=round(n * 0.225), fill=255)
    img.paste(grad.resize((n, n)), (0, 0), mask)
    d = ImageDraw.Draw(img)
    if size >= 64:
        d.rounded_rectangle((SS // 2, SS // 2, n - 1 - SS // 2, n - 1 - SS // 2), radius=round(n * 0.225),
                            outline=(255, 255, 255, 18), width=max(1, round(n / 256)))
    if small(size):
        big, hole = r + w / 2 + n * 0.02, n * OPENING * 1.25
        d.ellipse((c - big, c - big, c + big, c + big), fill=ACCENT + (255,))
        d.polygon([(c + hole * math.cos(math.radians(60 * k + 60)), c - hole * math.sin(math.radians(60 * k + 60)))
                   for k in range(6)], fill=TILE_BOTTOM + (255,))
        return img.resize((size, size), Image.LANCZOS)
    glow = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    ImageDraw.Draw(glow).polygon(hexagon, fill=ACCENT + (40,))
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)
    d.ellipse((c - r - w / 2, c - r - w / 2, c + r + w / 2, c + r + w / 2), outline=ACCENT + (255,), width=w)
    for a, b in blades:
        d.line((a, b), fill=ACCENT + (255,), width=w)
        for x, y in (a, b):
            d.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=ACCENT + (255,))
    return img.resize((size, size), Image.LANCZOS)


def svg(side: int = 512) -> str:
    w = side * stroke(side)
    c, r, hexagon, blades = geometry(side, w)
    rgb = lambda t: "#%02x%02x%02x" % t  # noqa: E731
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in hexagon)
    lines = "".join(f'<path d="M{a[0]:.2f} {a[1]:.2f}L{b[0]:.2f} {b[1]:.2f}"/>' for a, b in blades)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {side} {side}">'
        f'<defs><linearGradient id="t" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{rgb(TILE_TOP)}"/>'
        f'<stop offset="1" stop-color="{rgb(TILE_BOTTOM)}"/></linearGradient></defs>'
        f'<rect width="{side}" height="{side}" rx="{side * 0.225:.1f}" fill="url(#t)"/>'
        f'<polygon points="{pts}" fill="{rgb(ACCENT)}" fill-opacity="0.16"/>'
        f'<g fill="none" stroke="{rgb(ACCENT)}" stroke-width="{w:.2f}" stroke-linecap="round">'
        f'<circle cx="{c:.2f}" cy="{c:.2f}" r="{r:.2f}"/>{lines}</g></svg>\n'
    )


def paths_ts() -> str:
    # The in-app mark sits on its own tile (.brand-mark), so it carries only the drawing, on a 24 unit grid
    # scaled so the ring fills the tile the way an icon glyph does.
    side = 24 / (2 * RING + 0.16)
    c, r, hexagon, blades = geometry(side, side * stroke(512))
    off = 12 - c
    f = lambda v: f"{v + off:.3f}".rstrip("0").rstrip(".")  # noqa: E731
    hexa = " ".join(f"{f(x)},{f(y)}" for x, y in hexagon)
    lines = ", ".join(f'"M{f(a[0])} {f(a[1])}L{f(b[0])} {f(b[1])}"' for a, b in blades)
    return (
        "// Generated by scripts/render_brand_icons.py: do not edit. The same geometry draws the app icon and favicon.\n"
        f"export const BRAND_RING_RADIUS = {r:.3f};\n"
        f'export const BRAND_OPENING = "{hexa}";\n'
        f"export const BRAND_BLADES = [{lines}];\n"
    )


def _bg_gradient(w: int, h: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Image.Image:
    grad = Image.new("RGBA", (1, h))
    for y in range(h):
        f = y / max(1, h - 1)
        grad.putpixel((0, y), tuple(round(a + (b - a) * f) for a, b in zip(top, bottom)) + (255,))
    return grad.resize((w, h))


def installer_header(w: int = 150, h: int = 57) -> Image.Image:
    """NSIS installer top-right header banner (150x57 RGB BMP) in the warm darkroom palette."""
    img = _bg_gradient(w, h, (33, 29, 25), (21, 19, 18))
    d = ImageDraw.Draw(img)
    d.rectangle((0, h - 2, w - 1, h - 1), fill=ACCENT + (255,))
    mark = tile(41)
    mx = w - mark.width - 10
    my = (h - 2 - mark.height) // 2
    img.alpha_composite(mark, (mx, my))
    return img.convert("RGB")


def installer_sidebar(w: int = 164, h: int = 314) -> Image.Image:
    """NSIS welcome/finish sidebar (164x314 RGB BMP) matching the aperture brand mark."""
    img = _bg_gradient(w, h, (35, 31, 27), (18, 16, 15))
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    step = 20
    for x in range(step // 2, w, step):
        od.line(((x, 0), (x, h - 1)), fill=(255, 240, 220, 12), width=1)
    for y in range(step // 2, h, step):
        od.line(((0, y), (w - 1, y)), fill=(255, 240, 220, 12), width=1)
    img = Image.alpha_composite(img, overlay)
    mark = tile(96)
    mx = (w - mark.width) // 2
    my = 64
    img.alpha_composite(mark, (mx, my))
    bars = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bars)
    bar_y = my + mark.height + 28
    bd.rounded_rectangle((32, bar_y, w - 32, bar_y + 3), radius=1, fill=ACCENT + (255,))
    bd.rounded_rectangle((52, bar_y + 10, w - 52, bar_y + 12), radius=1, fill=ACCENT + (135,))
    img = Image.alpha_composite(img, bars)
    return img.convert("RGB")


def main() -> None:
    (ROOT / "build").mkdir(exist_ok=True)
    tile(1024).save(ROOT / "build" / "icon.png", optimize=True)
    sizes = [16, 24, 32, 48, 64, 128, 256]
    frames = [tile(s) for s in sizes]
    frames[-1].save(ROOT / "build" / "icon.ico", format="ICO", sizes=[(s, s) for s in sizes], append_images=frames[:-1])
    installer_header().save(ROOT / "build" / "installerHeader.bmp", format="BMP")
    installer_sidebar().save(ROOT / "build" / "installerSidebar.bmp", format="BMP")
    fav_sizes = [16, 24, 32, 48]
    fav_frames = [tile(s) for s in fav_sizes]
    fav_frames[-1].save(
        ROOT / "public" / "favicon.ico",
        format="ICO",
        sizes=[(s, s) for s in fav_sizes],
        append_images=fav_frames[:-1],
    )
    tile(256).save(ROOT / "public" / "icon.png", optimize=True)
    (ROOT / "public" / "icon.svg").write_text(svg(), encoding="utf-8")
    (ROOT / "src" / "shell" / "brandMarkPaths.ts").write_text(paths_ts(), encoding="utf-8")
    print(
        "wrote build/icon.png, build/icon.ico, build/installerHeader.bmp, build/installerSidebar.bmp, "
        "public/icon.png, public/icon.svg, public/favicon.ico, src/shell/brandMarkPaths.ts"
    )


if __name__ == "__main__":
    main()
