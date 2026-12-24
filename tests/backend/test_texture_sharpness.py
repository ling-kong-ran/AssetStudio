"""UV packing, texture sets, dithering and the texture packs of each engine."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon import deliver, media, turnaround_draw
from core_daemon.ai import channels
from core_daemon.store import Problem

sys.path.insert(0, str(Path(deliver.__file__).with_name("scripts")))
import studio_materials  # noqa: E402
import studio_uv  # noqa: E402


def test_nothing_draws_in_place_of_a_missing_image_channel(monkeypatch, tmp_path):
    monkeypatch.setattr(channels, "get_active_image_config", lambda _s: None)
    assert turnaround_draw.available(None) is False
    asked = []
    monkeypatch.setattr(media, "configured_image", lambda *args, **kwargs: asked.append(args))
    with pytest.raises(Problem) as missing:
        turnaround_draw.draw(None, tmp_path / "c.png", "prompt", tmp_path / "out.png", task="job")
    assert missing.value.status == 422 and missing.value.code == "IMAGE_GEN_NOT_CONFIGURED"
    assert "「AI 渠道」" in str(missing.value) and asked == [] and not (tmp_path / "out.png").exists()


def test_uv_margin_follows_the_texture_and_islands_are_straightened():
    assert studio_uv.uv_margin_px(1024) == 2
    assert studio_uv.uv_margin_px(2048) == 4
    assert studio_uv.uv_margin_px(4096) == 8
    assert studio_uv.uv_margin_px(4096, min_bake_pad=True) == 32

    theta = math.radians(35.0)
    rect = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 1.0], [0.0, 1.0]])
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    tilted = rect @ rot.T
    ang = studio_uv.min_area_bbox_angle(tilted)
    c, s = math.cos(ang), math.sin(ang)
    aligned = np.column_stack((tilted[:, 0] * c - tilted[:, 1] * s, tilted[:, 0] * s + tilted[:, 1] * c))
    w = float(aligned[:, 0].max() - aligned[:, 0].min())
    h = float(aligned[:, 1].max() - aligned[:, 1].min())
    assert w == pytest.approx(4.0, abs=1e-4)
    assert h == pytest.approx(1.0, abs=1e-4)


def test_a_slow_ramp_survives_eight_bit_normals_and_flat_areas_stay_flat():
    ramp = np.full((128, 256, 3), (0.5, 0.5, 1.0), np.float32)
    ramp[32:, :, 0] += np.linspace(0.0, 0.02, 256, dtype=np.float32)
    dithered = studio_materials.quantize_u8_dithered(ramp, preserve_flat_normal=True)
    assert (dithered[:32] == (128, 128, 255)).all()
    assert np.abs(dithered[32:, :, 0].mean(axis=0) / 255.0 - ramp[64, :, 0]).max() < 0.0025


def test_large_models_split_into_balanced_texture_sets():
    for area, density, budget, count in ((1.2, 1024, 1024, 1), (42.0, 688, 1024, 2), (48.0, 688, 1024, 3), (600.0, 512, 512, 4)):
        assert studio_uv.choose_texture_set_count(area, density, budget_texel_density=budget, budget_tex_max=4096) == count
    parts = [{"index": i, "center": (i % 4 * 5.0, i // 4 * 5.0, 2.0), "area": 18.0 + (i % 3) * 4.0} for i in range(12)]
    groups = studio_uv.partition_parts_into_sets(parts, 4)
    assert len(groups) == 4 and sorted(index for group in groups for index in group) == list(range(12))
    areas = [sum(parts[index]["area"] for index in group) for group in groups]
    assert max(areas) / min(areas) < 1.6, f"Unbalanced set areas: {areas}"


def test_every_engine_gets_every_texture_set_with_its_own_green_direction(tmp_path):
    sets = []
    for i, colour in enumerate([(200, 60, 60), (60, 200, 60)]):
        files = {"albedo": str(tmp_path / f"albedo{i}.png"), "normal": str(tmp_path / f"normal{i}.png")}
        Image.new("RGB", (32, 32), colour).save(files["albedo"])
        Image.new("RGB", (32, 32), (128, 160, 255)).save(files["normal"])
        sets.append({"index": i, "name": f"Material_BaseColor_Set{i}", "materials": [f"Mat_Set{i}"], "files": files, "scalars": {}})
    packed = deliver.pack_engine_textures({"files": sets[0]["files"], "scalars": {}, "sets": sets, "textureSets": len(sets)},
                                          64, tmp_path / "out", ["generic", "unreal", "unity", "godot"])
    for engine, normal, green in (("generic", "normal", 160), ("unity", "normal", 160), ("godot", "normal", 160),
                                  ("unreal", "normal_dx", 255 - 160)):
        assert [row["materials"] for row in packed[engine]["sets"]] == [["Mat_Set0"], ["Mat_Set1"]]
        for row in packed[engine]["sets"]:
            assert Path(row["files"]["albedo"]).is_file()
            with Image.open(row["files"][normal]) as image:
                assert image.convert("RGB").getpixel((0, 0))[1] == green, engine
