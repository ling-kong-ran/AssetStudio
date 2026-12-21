import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from PIL import Image
from pydantic import ValidationError

from core_daemon.face_retopo import _detect_views, detect_face_landmarks_for_glb
from core_daemon.motion_edit import _load_glb, _read_accessor
from core_daemon.production import ProductionError, RefineRequest, _build_refine_args, find_blender_executable
from bridges.blender_face_mask import _build_concentric_face_mask_mesh, _tps_warp, _untangle_uv

ROOT = Path(__file__).resolve().parents[2]


def test_quad_retopo_canonical_op_and_alias_rejection():
    args = dict(targetFaces=15000, faceRetopo=True, symmetry=False, transferWeights=True, preserveSharp=False)
    assert _build_refine_args(RefineRequest(operation="quad_retopo", **args)) == {"op": "quad_retopo", **args}
    for alias in ("retopo", "retopology", "remesh", "quad_remesh"):
        with pytest.raises(HTTPException):
            _build_refine_args(RefineRequest(operation=alias, **args))


@pytest.mark.parametrize("args", [{"targetFaces": 499}, {"targetFaces": 150001}, {"targetFaces": 800.5},
                                 {"targetFaces": True}, {"symmetry": 2}, {"transferWeights": "yes"},
                                 {"faceRetopo": "false"}, {"bakeResolution": 4097}])
def test_quad_validation(args):
    with pytest.raises((HTTPException, ValidationError)):
        _build_refine_args(RefineRequest(operation="quad_retopo", **args))


def test_template_connected_annuli_and_tps():
    points, faces, rings, anchors = _build_concentric_face_mask_mesh()
    edges = {}
    for f in faces:
        assert len(set(f)) == 4
        for a,b in zip(f, (*f[1:], f[0])):
            k = tuple(sorted((a,b)))
            edges[k] = edges.get(k,0)+1
    assert len(points)-len(edges)+len(faces) == 1
    assert set(edges.values()) == {1,2}
    assert sum(n==1 for n in edges.values()) == len(rings["jaw"][0])
    for key in ("right_eye", "left_eye", "mouth"):
        annuli = rings[key]
        assert len(annuli)==4
        assert len(set(sum(annuli, []))) == sum(map(len,annuli))
        for ring in annuli:
            assert all(edges[tuple(sorted((a,b)))] == 2 for a,b in zip(ring,ring[1:]+ring[:1]))
    control = points[list(anchors)]
    target = control + np.column_stack((np.zeros(len(control)), control[:,0]**2*.03, control[:,1]**2*.12))
    warped = _tps_warp(points, control, target)
    np.testing.assert_allclose(warped[list(anchors)], target, atol=1e-5)
    np.testing.assert_allclose(_untangle_uv(warped[:,:2], points, faces, list(anchors)), warped[:,:2])


def test_real_landmarks_and_empty_view(tmp_path):
    pytest.importorskip("mediapipe")
    import matplotlib
    portrait = Path(matplotlib.get_data_path())/"sample_data"/"grace_hopper.jpg"
    Image.open(portrait).resize((512,512)).save(tmp_path/"front_minus_y.png")
    Image.new("RGB", (512,512)).save(tmp_path/"front_plus_y.png")
    cameras = {key: {"width":512, "height":512} for key in ("front_minus_y","front_plus_y")}
    result = _detect_views(tmp_path,cameras)
    assert result["detected"] and result["view"] == "front_minus_y"
    assert len(result["landmarks_uv"]["all"]) == 468
    assert len(result["landmarks_uv"]["left_eye"]) == 16
    assert not _detect_views(tmp_path, {"front_plus_y": cameras["front_plus_y"]})["detected"]


def test_failed_render_records_reason(tmp_path):
    result = detect_face_landmarks_for_glb(tmp_path/"missing.glb", tmp_path, blender_exe=tmp_path/"missing-exe")
    assert not result["detected"] and result["reason"]
    assert json.loads((tmp_path/"face_guide.json").read_text()) == result


@pytest.fixture(scope="module")
def rigged_source(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("quad_source")
    try:
        blender = find_blender_executable()
    except ProductionError as exc:
        pytest.skip(str(exc))
    command = [str(blender), "-b", "-t", "4", "--factory-startup", "--python-exit-code", "1", "-P"]
    source = tmp_path / "source.glb"
    subprocess.run(command + [str(Path(__file__).with_name("blender_retopo_fixture.py")), "--", str(source)],
                   check=True, capture_output=True, timeout=60)
    return command, source


def test_quad_bake_and_animated_skin(tmp_path, rigged_source):
    command, source = rigged_source
    output = tmp_path/"low.glb"
    params = dict(op="quad_retopo",targetFaces=500,bakeResolution=512,transferWeights=True)
    proc = subprocess.run(command+[str(ROOT/"bridges/blender_refine.py"), "--", str(source), str(output),
                                   json.dumps(params)], capture_output=True, encoding="utf8", errors="replace", timeout=240)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(next(line[15:] for line in proc.stdout.splitlines() if line.startswith("ASTUDIO_RESULT ")))
    assert report["details"]["quad_ratio"] >= .85
    bq = report["details"]["bakeQuality"]
    assert bq["usedCage"] and bq["floatBuffer"] and bq["marginPx"] >= 8 and bq["errorPixelRatio"] < 0.05
    doc = _load_glb(output)
    nrm_tex = doc.gltf["materials"][0]["normalTexture"]["index"]
    nrm_img = doc.gltf["images"][doc.gltf["textures"][nrm_tex]["source"]]
    nrm_off = doc.gltf["bufferViews"][nrm_img["bufferView"]].get("byteOffset", 0)
    assert doc.bin_data[nrm_off:nrm_off + 8] == b"\x89PNG\r\n\x1a\n"
    assert doc.bin_data[nrm_off + 24] == 16  # 16-bit PNG normal map from quad_retopo
    assert len(doc.gltf["skins"]) == len(doc.gltf["animations"]) == 1
    assert doc.gltf["animations"][0]["channels"]
    prim = doc.gltf["meshes"][0]["primitives"][0]
    attr = prim["attributes"]
    assert {"TANGENT","_AS_FACE","JOINTS_0","WEIGHTS_0"} <= attr.keys()
    weights = _read_accessor(doc,attr["WEIGHTS_0"])
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=2e-4)
    assert np.ptp(weights[:,0]) > .2
    mat = doc.gltf["materials"][prim["material"]]
    assert {"normalTexture","occlusionTexture","emissiveTexture"} <= mat.keys()
    pbr = mat["pbrMetallicRoughness"]
    assert {"metallicRoughnessTexture","baseColorTexture"} <= pbr.keys()
    from io import BytesIO
    for key in ("baseColorTexture","metallicRoughnessTexture"):
        image_id = doc.gltf["textures"][pbr[key]["index"]]["source"]
        image = doc.gltf["images"][image_id]
        assert image["mimeType"] == "image/png"
        view = doc.gltf["bufferViews"][image["bufferView"]]
        offset = view.get("byteOffset",0)
        pixels = np.array(Image.open(BytesIO(doc.bin_data[offset:offset+view["byteLength"]])))
        if key == "baseColorTexture":
            assert pixels[:,:,0].std() > 12
        else:
            assert np.any((pixels[:,:,2]>185) & (pixels[:,:,1]<85))


def test_visible_face_stitched_into_rigged_surface(tmp_path, rigged_source):
    pytest.importorskip("mediapipe")
    import matplotlib
    from core_daemon.face_retopo import LANDMARKS
    command,source = rigged_source
    Image.open(Path(matplotlib.get_data_path())/"sample_data"/"grace_hopper.jpg").resize((512,512)).save(
        tmp_path/"front_minus_y.png")
    guide = _detect_views(tmp_path, {"front_minus_y": {}})
    assert guide["detected"]
    # Place the detected portrait inside the visible front hemisphere of the fixture.
    xy = np.array(guide["landmarks_uv"]["all"])
    xy = .5 + .58*(xy-(xy.max(0)+xy.min(0))/2)/np.ptp(xy,axis=0).max()
    guide.pop("fit_landmarks_uv",None)
    guide["landmarks_uv"] = {"all":xy.tolist(), **{k:xy[idx].tolist() for k,idx in LANDMARKS.items()}}
    guide["camera"] = dict(ortho_origin=[0,-3,0],cam_forward=[0,1,0],cam_up=[0,0,1],
                           cam_right=[1,0,0],ortho_scale=2,width=512,height=512)
    path = tmp_path/"face_guide.json"
    path.write_text(json.dumps(guide))
    output = tmp_path/"face.glb"
    args = dict(op="quad_retopo",targetFaces=1800,faceRetopo=True,faceGuidePath=str(path),bakeMaps=False)
    proc = subprocess.run(command+[str(ROOT/"bridges/blender_refine.py"),"--",str(source),str(output),
                                   json.dumps(args)], capture_output=True,encoding="utf8",errors="replace",timeout=180)
    assert proc.returncode == 0, proc.stdout+proc.stderr
    report = json.loads(next(s[15:] for s in proc.stdout.splitlines() if s.startswith("ASTUDIO_RESULT ")))
    details = report["details"]
    assert details["face_retopo_applied"], report["limitations"]
    assert details["face_landmarks_hit"]==468 and details["face_quad_count"]>0
    assert details["eye_loop_rings"]==details["mouth_loop_rings"]==4
    assert details["quad_ratio"]>.85 and details["seam_faces"]>0
    doc = _load_glb(output)
    assert len(doc.gltf["skins"])==1
    assert "baseColorTexture" in doc.gltf["materials"][0]["pbrMetallicRoughness"]



@pytest.mark.parametrize("solver", ["forced", "native", "rollback"])
def test_thin_branches_survive_quad_retopo(solver, rigged_source):
    command, _ = rigged_source
    fixture = Path(__file__).with_name("blender_extremity_fixture.py")
    proc = subprocess.run(command + [str(fixture), "--", solver], capture_output=True,
                          encoding="utf8", errors="replace", timeout=180)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    result = json.loads(next(line.removeprefix("BRANCH_RESULT ") for line in proc.stdout.splitlines()
                             if line.startswith("BRANCH_RESULT ")))
    if solver == "rollback":
        assert result["extremity_patches_repaired"] == 0
        assert result["max_surface_miss_before"] == result["max_surface_miss_after"]
        assert any("forced seam failure" in message for message in result["limitations"])
        return
    details = result["details"]
    if solver == "forced":
        assert details["extremity_patches_repaired"] > 0, result["limitations"]
        assert details["max_surface_miss_before"] > .05
    # All five thin branches (4 fingers + thumb) must survive within 3.5 mm in both modes.
    assert result["branch_miss"] < .0035, result
    if solver == "forced" or details["extremity_patches_repaired"] > 0:
        # When extremity grafting runs at the wrist collar, the palm transition also fits < 3.5 mm.
        assert result["miss"] < .0035, result
    else:
        # Newer Quadriflow preserves all five branches natively at 900 faces without grafting,
        # leaving only normal coarse-quad corner rounding on the 90-degree palm knuckle ledge.
        assert result["miss"] < .012, result
    assert result["boundary"] == result["nonmanifold"] == result["intersections"] == 0
    assert details["quad_ratio"] >= .90
    assert details["max_surface_miss_after"] == details["parts"][0]["max_surface_miss_after"]
