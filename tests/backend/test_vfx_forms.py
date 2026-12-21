"""core_daemon/vfx_forms.py gives the same numbers as src/vfxForms.ts.

The golden vectors are written from the TypeScript by tests/vfx-forms-golden.mjs (which
also checks that the TypeScript still produces them), so a change on either side that
the other does not follow fails here.
"""

import json
from pathlib import Path

import pytest

from core_daemon import vfx_design, vfx_forms

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "vfx_forms_golden.json").read_text("utf8"))
TOL = 1e-7


def close(a, b, at=""):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        assert abs(a - b) <= TOL, f"{at}: {a} != {b}"
        return
    assert len(a) == len(b), f"{at}: {len(a)} != {len(b)} items"
    for k, (x, y) in enumerate(zip(a, b)):
        close(x, y, f"{at}[{k}]")


def same_line(line, expected, at):
    points, width = line
    close([list(p) for p in points], expected["points"], at + ".points")
    close(width, expected["width"], at + ".width")


def test_hash_bits():
    for a, b, c, d, value in GOLDEN["hashes"]:
        assert vfx_forms.hash(a, b, c, d) == value, (a, b, c, d)


def test_form_table():
    for shape, motion, form in GOLDEN["layerForms"]:
        assert vfx_forms.layer_form({"shape": shape, "motion": motion}) == form, (shape, motion)


def test_generators():
    for n, case in enumerate(GOLDEN["bolts"]):
        lines = vfx_forms.bolt(*case["args"])
        assert len(lines) == len(case["lines"]), n
        for k, (line, expected) in enumerate(zip(lines, case["lines"])):
            same_line(line, expected, f"bolt{n}.{k}")
    for n, case in enumerate(GOLDEN["slashes"]):
        same_line(vfx_forms.slash_arc(*case["args"]), case["line"], f"slash{n}")
    for n, case in enumerate(GOLDEN["trails"]):
        same_line(vfx_forms.trail(*case["args"]), case["line"], f"trail{n}")


def test_strip_pictures():
    for kind, alpha in GOLDEN["strips"].items():
        assert [a for row in vfx_forms.strip_alpha(kind) for a in row] == alpha, kind


@pytest.mark.parametrize("case", GOLDEN["designs"], ids=lambda c: c["name"])
def test_design_ribbons(case):
    """The exported ribbon polylines of real presets equal the workshop's."""
    layers = {part["id"]: part for part in vfx_design.sample(case["graph"], [1, 1, 1])}
    assert set(case["ribbons"]) <= set(layers)
    for layer_id, frames in case["ribbons"].items():
        lines = layers[layer_id]["lines"]
        for frame, expected in frames.items():
            got = lines[int(frame)]
            assert len(got) == len(expected), (layer_id, frame)
            for k, (line, want) in enumerate(zip(got, expected)):
                same_line(line, want, f"{layer_id}@{frame}.{k}")


def test_engine_trails_from_samples():
    """Engines rebuild constant-count trails from the exported samples; that equals the workshop."""
    from core_daemon import vfx_native

    case = next(c for c in GOLDEN["designs"] if c["name"] == "orbital_beam")
    data = vfx_native.scene({"graph": case["graph"], "color": "#66ccff"})
    full = {part["id"]: part for part in vfx_design.sample(case["graph"], [1, 1, 1])}
    frames, loop = data["frames"], data["loop"]
    checked = 0
    for layer in data["layers"]:
        if layer.get("path") != "trail":
            continue
        assert "lines" not in layer and layer["strip"] == "strip_streak"
        n, s = layer["count"], layer["samples"]
        for f in range(frames + 1):
            j = 0 if loop and f == frames else f
            got = []
            for i in range(n):
                k = (f * n + i) * 6
                x, y, z, _, w, h = s[k : k + 6]
                if not (w > 1e-5 and h > 1e-5):
                    continue
                history = [(x, y, z)]
                for back in range(1, data["trailFrames"] + 1):
                    b = (j - back) % frames if loop else max(0, j - back)
                    history.append(tuple(s[(b * n + i) * 6 : (b * n + i) * 6 + 3]))
                got.append(vfx_forms.trail(history, h, w, data["trailGap"]))
            want = full[layer["id"]]["lines"][f]
            assert len(got) == len(want)
            for (pa, wa), (pb, wb) in zip(got, want):
                # Samples are rounded to 5 decimals in the package.
                assert len(pa) == len(pb)
                assert max(abs(a - b) for p, q in zip(pa, pb) for a, b in zip(p, q)) < 2e-5
                assert max(abs(a - b) for a, b in zip(wa, wb)) < 2e-4
            checked += len(got)
    assert checked > 100


def test_engines_sample_ribbon_strips_without_mipmaps():
    # The workshop's strips are LinearFilter textures without mipmaps (src/vfxForms.ts), Godot's
    # ribbon shader samples filter_linear. Unity imported them with its default mip chain, so a
    # ribbon a few pixels wide (the lightning leader) read a blurred level, wider and dimmer.
    root = Path(__file__).resolve().parents[2]
    assert "texture.magFilter = texture.minFilter = T.LinearFilter;" in (root / "src/vfxForms.ts").read_text()
    godot = (root / "bridges/vfx/effect.gd").read_text()
    ribbon = godot[godot.index("const RIBBON_SHADER"):]
    assert "uniform sampler2D tex : source_color, filter_linear," in ribbon[:600]
    unity = (root / "bridges/vfx/StudioEffect.cs").read_text()
    assert 'stripMat.mainTexture = StripTexture(dir + "/" + layer.strip + ".png");' in unity
    strip = unity[unity.index("static Texture2D StripTexture"):]
    assert "importer.mipmapEnabled = false;" in strip[:700]
