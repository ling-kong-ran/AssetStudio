"""core_daemon/vfx_atmosphere.py gives the same ambient particles as the workshop.

Golden vectors from tests/vfx-atmosphere-golden.mjs (src/vfxAtmosphereParticles.ts).
"""

import json
from pathlib import Path

from core_daemon import vfx_atmosphere

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "vfx_atmosphere_golden.json").read_text("utf8"))


def test_particles_match_the_workshop():
    assert len(GOLDEN["cases"]) == 60
    for case in GOLDEN["cases"]:
        got = vfx_atmosphere.particle(case["role"], case["i"], case["seed"], case["clock"], case["age"], case["size"])
        assert max(abs(a - b) for a, b in zip(got, case["out"])) < 1e-6, case


def test_particle_pictures_fade_out_before_the_quad_border():
    # A bright flash sprite that keeps 1% at its border shows its square in the linear viewport.
    from io import BytesIO

    from PIL import Image

    for name, make in vfx_atmosphere.PICTURES.items():
        with Image.open(BytesIO(make())) as img:
            alpha = img.getchannel("A")
            w, h = img.size
            border = [alpha.getpixel((x, y)) for x in range(w) for y in (0, h - 1)]
            border += [alpha.getpixel((x, y)) for y in range(h) for x in (0, w - 1)]
            assert max(border) == 0, name
            assert alpha.getpixel((w // 2, h // 2)) > 200, name


def test_engine_pictures_are_the_described_ones():
    # The packages copy public/vfx/art/atmo_*.png; they must be what PICTURES describes.
    from io import BytesIO

    from PIL import Image

    from core_daemon import vfx_art

    for name, make in vfx_atmosphere.PICTURES.items():
        with Image.open(vfx_art.ROOT / f"{name}.png") as stored, Image.open(BytesIO(make())) as described:
            assert stored.convert("RGBA").tobytes() == described.convert("RGBA").tobytes(), name


def test_ambient_particles_take_the_layer_tone():
    # A light flash over an orange explosion is whiter than a base one (src/vfxAtmosphere.ts
    # tints with the same toneColor).
    from core_daemon import vfx_design, vfx_native

    def flash(tone):
        design = dict(version=1, frames=60, loop=False, radius=2.0, seed=17, surface="flow", spatial=True, event=10)
        graph = vfx_design.assemble(design, [
            vfx_design.part("flare", motion="hit", size=2, tone=tone, atmosphere="flash"),
            vfx_design.part("flame", motion="billow", volume="blast"),
        ])
        item = {"id": "x", "name": "x", "kind": "shockwave", "color": "#ff6a1a", "graph": graph}
        layer = next(l for l in vfx_native.scene(item, "godot")["layers"] if l.get("role") == "flash")
        return layer["hotColor"]

    base, light = flash("base"), flash("light")
    assert light[1] > base[1] + 0.2 and light[2] > base[2] + 0.2
