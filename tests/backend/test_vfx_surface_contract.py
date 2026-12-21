"""Playback and serialized data invariants. No provider calls or effect generation."""

import numpy as np
import pytest

from core_daemon import vfx_materials as material, vfx_surface_native as native
from core_daemon.vfx_mesh_tracks import Sample, Track


def recipe(mode):
    row = {"mode": mode, "start": 0, "end": 5, **{k: v[0] for k, v in material.BOUNDS.items()}}
    if mode in material.ARTICULATION:
        row["rig"] = material.ARTICULATION[mode][0]
    return row


def test_travelling_rupture_only_valid_on_directed_cracks():
    wave = {"travel":.43, "uplift":.5, "heat":.25}
    tear = dict(recipe("fault"), rig="split", front=wave)
    material.validate_medium(tear)
    for invalid in (dict(tear,rig="ring"),dict(tear,mode="print"),dict(tear,front=None),
                    dict(tear,front=dict(wave,travel=.99)),dict(tear,front=dict(wave,heat=float("nan")))):
        with pytest.raises(ValueError):
            material.validate_medium(invalid)


def test_thickness_map_keeps_holes_gaps_and_lower_left_origin():
    from core_daemon.workflow.vfx_steps.atlas import thickness_field
    # Abstract masks only, not generated effects or any of the review shots.
    rgb = np.zeros((128,128,3),dtype=np.uint8)
    rgb[9:59,12:68,0] = 141
    rgb[26:42,31:47,0] = 0
    rgb[20:53,81:87,2] = 218
    rgb[84:116,90:121,1] = 167
    raw = thickness_field(rgb)
    assert len(raw)==128*128
    field = np.frombuffer(raw,dtype=np.uint8).reshape(128,128)
    assert field[127-15,19] > field[127-10,13] > 0
    assert field[127-34,38] < 3 and field[127-42,74] < 3
    assert 5 < field[127-31,84] < field[127-96,104]
    assert field[14,20] == 0 and field[29,107] > 110
    assert not any(thickness_field(np.zeros_like(rgb)))


def test_absorbing_blade_and_spine_ids_keep_native_playback_compatible():
    assert native._state(14) == ("mix", "disabled", "never")
    assert native._state(2) == ("add", "disabled", "never")
    xyz = np.zeros((3, 3), np.float32)
    sample = Sample(xyz, np.zeros((3, 4), np.float32), 1., 0)
    for name, ident in (("breach", 6), ("coil", 7), ("bell", 5), ("spirit", 0)):
        track = Track(0, 10, 6, xyz[:, :2], np.array([0, 1, 2], np.int32), {0: sample})
        spec, _ = native._track({"id": "swim", "medium": dict(recipe("apparition"), rig=name)},
                                track, "#987654")
        assert spec["rig"] == ident
    assert material.RIGS[:6] == ("spirit", "wings", "pounce", "bloom", "sigil", "bell")


def test_offline_worker_confines_driver_and_keeps_caller_context_isolated(monkeypatch):
    from contextvars import ContextVar
    import threading
    from core_daemon.workflow.vfx_steps import render

    worker = render._Viewport()
    caller = ContextVar("scope", default=None)
    # No renderer or effect is launched. Reduce idle timeout to verify teardown.
    take = worker.jobs.get
    monkeypatch.setattr(worker.jobs, "get", lambda **_: take(timeout=.02))
    with render._gpu:
        token = caller.set("first")
        first = worker.call(lambda: (caller.get(), threading.get_ident()))
        caller.reset(token)
        second = worker.call(lambda: (caller.get(), threading.get_ident()))
        assert first == ("first", second[1])
        assert second[0] is None and second[1] != threading.get_ident()
        with pytest.raises(RuntimeError, match="invalid"):
            worker.call(lambda: (_ for _ in ()).throw(RuntimeError("invalid")))
        assert worker.call(lambda: 123) == 123
        thread = worker.worker
    thread.join(2)
    assert not thread.is_alive() and worker.worker is None


def test_rig_names_are_scoped_to_their_material():
    for mode, names in material.ARTICULATION.items():
        missing = recipe(mode)
        missing.pop("rig")
        with pytest.raises(ValueError):
            material.validate_medium(missing)
        for rig in names:
            material.validate_medium(dict(recipe(mode), rig=rig))
            with pytest.raises(ValueError):
                material.validate_medium(dict(recipe("print"), rig=rig))
    for name in ["unknown", "", None, "spiral", {}]:
        with pytest.raises(ValueError):
            material.validate_medium(dict(recipe("apparition"), rig=name))


def test_animation_rows_are_exact_even_with_a_gap():
    # A small sentinel buffer exercises the native binary reader layouts.
    a = np.arange(9, dtype=np.float32).reshape(3, 3)
    b = np.arange(12, dtype=np.float32).reshape(3, 4) * 0.25
    uv = np.array([[0.2, 0.4], [0.11, 0.73], [0.9, 0.2]], dtype=np.float32)
    idx = np.array([0, 2, 1], dtype=np.int32)
    clip = Track(0, 10, 6, uv, idx, {2: Sample(a, b, 0.75, 0), 4: Sample(a + 5, b, 0.5, 1)})
    spec, data = native._track(
        {"id": "form0", "medium": dict(recipe("apparition"), rig="pounce")}, clip, "#7fabcd"
    )
    assert (spec["rig"], spec["start"], spec["end"]) == (2, 2, 4)
    assert (spec["rows"], spec["w"], spec["h"]) == (1, 3, 3)
    ix = uv.nbytes + idx.nbytes
    assert data[:ix] == uv.tobytes() + idx.tobytes()
    positions, states = np.frombuffer(data, offset=ix, dtype="<f2").reshape(2, 3, 3, 4)
    np.testing.assert_equal(positions[0, :, :3], a)
    np.testing.assert_equal(positions[2, :, :3], a + 5)
    assert np.all(positions[0, :, 3] == 0.75) and np.all(positions[2, :, 3] == 0.5)
    np.testing.assert_equal(states[2], b)
    assert not np.any(positions[1]) and not np.any(states[1])


def test_native_shader_translation_matches_blending_and_coordinate_contract():
    gas = native.godot_shader(10)
    assert "cull_back" in gas and "blend_mix" in gas
    assert "texelFetch(positions" in gas and "sample_at(" in gas
    assert "1.0-point.y" in gas and "volumeFrame" in gas
    rock = native.godot_shader(11)
    assert "depth_draw_always" in rock
    assert "blend_add" in native.godot_shader(4)
    unity = native.unity_shader("FX_probe")
    assert "AssetStudio/FX_probe/Surface" in unity
    assert 'Name "AssetStudioBuiltIn"' in unity
    assert '"RenderPipeline"="UniversalPipeline"' in unity
    assert "SV_VertexID" in unity and "_Positions.Load" in unity and "volumeFrame" in unity
    # The atlas uses a top-down address in Godot, the raw section map
    # stores rows in UV order on all three renderers.
    assert gas.count("textureLod(") == 2 and gas.count("textureLod(atlas,") == 1
    assert "textureLod(thicknessMap," in gas and "textureLod(" not in unity
    assert "_ThicknessMap.SampleLevel(sampler_ThicknessMap," in unity
    for word in ("__BODY__", "__FUNCTIONS__", "gl_FragColor", "texture2D(", "mat2("):
        assert word not in gas and word not in unity
    assert "marchSteps" in gas and "marchSteps" in unity
    unreal = native.unreal_shader()
    assert "struct FAssetStudioSurface" in unreal and "Atlas.SampleLevel(AtlasSampler,S.flipUV(" in unreal
    assert "ThicknessMap.SampleLevel(ThicknessMapSampler," in unreal and "marchSteps" in unreal
    for word in ("gl_FragColor", "texture2D(", "textureLod(", "mat2(", "dFdx(", "dFdy(", "discard"):
        assert word not in unreal


def test_shape_validator_rejects_forbidden_dynamic_parameters():
    for extra in [
        {"filename": "unsafe"},
        {"unknown": 2},
        {"height": float("inf")},
        {"width": -1},
        {"end": 999},
    ]:
        with pytest.raises(ValueError):
            material.validate_medium(dict(recipe("fault"), **extra))

def test_relief_cues_only_apply_to_a_seal_and_stay_bounded():
    control = {"u": .51, "v": .2, "rx": .22, "ry": .09, "depth": -.04, "flash": .5, "ignition": .2}
    layer = dict(recipe("seal"), carving=[control], circuit="twins")
    material.validate_medium(layer)
    for invalid in (
        dict(layer, carving=[control] * 13),
        dict(layer, circuit="custom"),
        dict(layer, mode="print"),
        dict(layer, carving=[dict(control, rx=False)]),
        dict(layer, carving=[dict(control, u=-.1)]),
        dict(layer, carving=[dict(control, depth=float("nan"))]),
        dict(layer, carving=[dict(control, **{"path": "/tmp"})]),
    ):
        with pytest.raises(ValueError):
            material.validate_medium(invalid)


def test_follow_through_is_an_articulated_motion_with_bounded_lag():
    follow = dict(axis=-105, delay=.18, sweep=.61, roll=-.52)
    material.validate_medium(dict(recipe("apparition"), follow=follow))
    for invalid in (
        dict(recipe("spark"), follow=follow),
        dict(recipe("apparition"), follow=dict(follow, delay=.0)),
        dict(recipe("apparition"), follow=dict(follow, axis=181)),
        dict(recipe("apparition"), follow=dict(follow, roll=float("nan"))),
    ):
        with pytest.raises(ValueError):
            material.validate_medium(invalid)


def test_depth_landmarks_allow_opposing_rake_but_not_out_of_range_offsets():
    profile = dict(body=.81, tip=.31, rake=-.74, updraft=.41)
    material.validate_medium(dict(recipe("apparition"), profile=profile))
    for invalid in (
        dict(recipe("spark"), profile=profile),
        dict(recipe("apparition"), profile=dict(profile, updraft=-.01)),
        dict(recipe("apparition"), profile=dict(profile, rake=1.02)),
        dict(recipe("apparition"), profile=dict(profile, body=float("nan"))),
    ):
        with pytest.raises(ValueError):
            material.validate_medium(invalid)


def test_staging_values_apply_only_to_spectral_bodies():
    staging = dict(sustain=.68, rim=.44, imprint=.81, swirl=.42)
    material.validate_medium(dict(recipe("apparition"), staging=staging))
    for invalid in (
        dict(recipe("print"), staging=staging),
        dict(recipe("apparition"), staging=dict(staging, sustain=0)),
        dict(recipe("apparition"), staging=dict(staging, swirl=float("inf"))),
        dict(recipe("apparition"), staging={"rim": .9}),
    ):
        with pytest.raises(ValueError):
            material.validate_medium(invalid)


def test_material_release_is_exclusive_to_its_source_volume():
    molt = dict(density=.16, scale=.73, drift=.6, delay=.14, dust=.26)
    material.validate_medium(dict(recipe("apparition"), molt=molt))
    for invalid in (
        dict(recipe("spark"), molt=molt),
        dict(recipe("apparition"), molt=dict(molt, dust=-1)),
        dict(recipe("apparition"), molt=dict(molt, delay=float("nan"))),
        dict(recipe("apparition"), molt={"scale": .9}),
    ):
        with pytest.raises(ValueError):
            material.validate_medium(invalid)


def test_strike_is_registered_only_on_the_articulated_body():
    rhythm = dict(tension=.66, weight=.81, lift=.34)
    material.validate_medium(dict(recipe("apparition"), rhythm=rhythm))
    for invalid in [
        dict(recipe("spark"), rhythm=rhythm), dict(recipe("apparition"), rhythm={}),
        dict(recipe("apparition"), rhythm=dict(rhythm, weight=1.01)),
    ]:
        with pytest.raises(ValueError):
            material.validate_medium(invalid)


def test_seal_wall_material_and_tile_identity():
    die = dict(thickness=.8, hammer=.67, chase=.49, contrast=.63)
    material.validate_medium(dict(recipe("seal"), die=die))
    for invalid in [
        dict(recipe("apparition"), die=die),
        dict(recipe("seal"), die={}),
        dict(recipe("seal"), die=dict(die, chase=-.4)),
        dict(recipe("seal"), die=dict(die, hammer=2)),
        dict(recipe("seal"), die=dict(die, contrast=float("inf"))),
    ]:
        with pytest.raises(ValueError):
            material.validate_medium(invalid)
    from core_daemon.vfx_mesh_tracks import _uv

    # Same registered UV tile on the historic face, new face, base and contour.
    attrs = np.zeros((12, 4), np.float32)
    attrs[:, 2] = np.array([1, 2, 3, 11, 12, 13, 14, 15, 16, 17, 18, 19]) + .37
    sample = Sample(np.zeros((12, 3), np.float32), attrs, 1., 0.)
    track = Track(0, 13, 4, np.full((12, 2), .5, np.float32), np.arange(12), {0: sample})
    mapped = _uv(track, {}, sample)
    assert np.allclose(mapped, np.tile([[.25, .25], [.25, .75], [.75, .25]], (4, 1)))


def test_wake_is_only_allowed_on_a_volume_and_keeps_old_designs_valid():
    wave = dict(drag=.46, curl=.92, fall=.2, brightness=1.31, reflect=.79)
    body = recipe("apparition")
    material.validate_medium(body)
    material.validate_medium(dict(body, wake=wave))
    for invalid in (
        dict(recipe("spark"), wake=wave),
        dict(body, wake=True), dict(body, wake={}),
        dict(body, wake=dict(wave, reflect=1.08)),
        dict(body, wake=dict(wave, fall=-.61)),
        dict(body, wake=dict(wave, brightness=float("nan"))),
        dict(body, wake=dict(wave, path="/tmp")),
    ):
        with pytest.raises(ValueError):
            material.validate_medium(invalid)


def test_curve_travels_in_the_same_registered_tile_on_all_engines():
    trace = dict(u0=.13, v0=.3, u1=.56, v1=.95, u2=.69, v2=.04, mirror=.82, relief=.17,
                 onset=.29, duration=.18, radius=.087, power=1.2)
    layer = dict(recipe("apparition"), flowPath=trace)
    material.validate_medium(layer)
    xyz = np.zeros((3, 3), np.float32)
    track = Track(0, 10, 6, xyz[:, :2], np.array([0, 1, 2], np.int32),
                  {0: Sample(xyz, np.zeros((3, 4), np.float32), 1., 0)})
    spec, _ = native._track({"id": "crest", "medium": layer}, track, "#ff8900")
    assert spec["pulseCurve"] == pytest.approx([.13, .7, .56, .05])
    assert spec["pulseTarget"] == pytest.approx([.69, .96, .82, .17])
    assert spec["pulseAction"] == [.29, .18, .087, 1.2]
    for invalid in [dict(layer, mode="spark"), dict(layer, flowPath=False), dict(layer, flowPath={}),
                    dict(layer, flowPath=dict(trace, onset=-.1)), dict(layer, flowPath=dict(trace, radius=0)),
                    dict(layer, flowPath=dict(trace, duration=0)), dict(layer, flowPath=dict(trace, mirror=2))]:
        with pytest.raises(ValueError):
            material.validate_medium(invalid)


def test_absorption_controls_share_the_native_parameter_order():
    finish = {"sweep": .42, "shadow": .9, "hold": .28, "focus": .77}
    layer = dict(recipe("apparition"), glaze=finish, rig="bell")
    material.validate_medium(layer)
    xyz = np.zeros((3, 3), np.float32)
    track = Track(0, 10, 6, xyz[:, :2], np.array([0, 1, 2], np.int32),
                  {0: Sample(xyz, np.zeros((3, 4), np.float32), 1., 0)})
    spec, _ = native._track({"id": "dome", "medium": layer}, track, "#00ff88")
    assert spec["glaze"] == [.9, .77, .42, .28]
    for invalid in (dict(layer, mode="seal", rig="ward"), dict(layer, glaze=True),
                    dict(layer, glaze={}), dict(layer, glaze=dict(finish, focus=1.1))):
        with pytest.raises(ValueError):
            material.validate_medium(invalid)


def test_motion_landmarks_and_blade_rim_have_strict_validation_and_native_parity():
    spot = dict(u=.7, v=.42, rx=.17, ry=.08)
    cue = dict(a=spot, b=spot, color="#333333", pulse=.9, opening=.56, exposure=.75, erosion=.77, linger=.8)
    a = dict(dx=-.8, dy=.5, depth=.17, gain=.55, peak=.31, attack=.11, relax=.19, release=-.09)
    b = dict(a, dx=.4, dy=-.3, depth=-.1, gain=1, peak=.52, release=.08)
    form = dict(recipe("apparition"), gesture=cue, joints=[a,b])
    blade = dict(recipe("cut"), rig="reap", edge="#ff0000")
    material.validate_medium(form)
    material.validate_medium(blade)
    for invalid in (dict(form, joints=[b]), dict(form, joints=3),
                    dict(form, joints=[a,dict(b,peak=1)]), dict(form,joints=[a,dict(b,depth=None)]),
                    dict(form,joints=[a,dict(b,dy=False)]), dict(blade,edge="red"),
                    dict(form,edge="#ffffff"), dict(recipe("apparition"),joints=[a,b])):
        with pytest.raises(ValueError):
            material.validate_medium(invalid)
    x = np.zeros((3,3), np.float32)
    for mode, medium in [(10, form),(14, blade)]:
        clip = Track(0,mode,6,x[:,:2],np.array([0,1,2],np.int32),
                     {0:Sample(x,np.zeros((3,4),np.float32),1.,0)})
        spec, _ = native._track({"id":"cue","medium":medium}, clip, "#ffbb33")
        if mode == 10:
            assert spec["impulseA"] == [-.8,.5,.17,.55]
            assert spec["impulseB"] == [.4,-.3,-.1,1]
            assert spec["clockA"] == [.31,.11,.19,-.09]
            assert spec["clockB"] == [.52,.11,.19,.08]
        else:
            assert spec["accentColor"] == [1,0,0,1]
            assert spec["clockA"] == [0]*4


def test_gesture_is_bounded_and_translates_from_image_to_gl():
    spot={"u": .33, "v": .16, "rx": .04, "ry": .028}
    cue={"a":spot, "b":spot, "color":"#ffaa22", "pulse":1.5, "opening":.65, "exposure":.89,
         "erosion":.71, "linger":.88}
    layer=dict(recipe("apparition"),gesture=cue)
    material.validate_medium(layer)
    for invalid in (dict(layer,mode="seal"),dict(layer,gesture=True),
                    dict(layer,gesture=dict(cue,color="red")),
                    dict(layer,gesture=dict(cue,pulse=23)),
                    dict(layer,gesture=dict(cue,a=dict(spot,rx=0)))):
        with pytest.raises(ValueError):
            material.validate_medium(invalid)
    x=np.zeros((3,3),np.float32)
    clip=Track(0,10,6,x[:,:2],np.array([0,1,2],np.int32),{0:Sample(x,np.zeros((3,4),np.float32),1.,0)})
    spec,_=native._track({"id":"spirit","medium":layer},clip,"#ffbb33")
    assert spec["leadAccent"]==[.33,.84,.04,.028] and spec["accentColor"][3]==1.5
    assert spec["gesture"]==[.65,.89,.71,.88]
