"""Scenes sent to Unity: everything that a delivery names is in it, how bright its lamps and its surfaces are, which projects are refused,
and what a second delivery keeps. Models are made by Blender. The last test needs ASSET_STUDIO_UNITY, the path of a Unity 6000.3 editor."""
from __future__ import annotations

import copy
import io
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from blender_env import has_blender
from PIL import Image
from places import HELPERS
from scene_fixtures import actor, box, courtyard, effect, exported, scene, studio
from test_scene_engines import check_bones, check_state

from core_daemon import engine_projects
from core_daemon.engine_place import unity_text
from core_daemon.scene_design import engines
from core_daemon.scene_design.engines import unity, unity_parts, unity_timeline
from core_daemon.scene_design.engines.unity_files import SURFACE, Ref
from core_daemon.scene_design.engines.unity_materials import Materials
from core_daemon.scene_design.glb import Glb
from core_daemon.store import Problem, Store
from core_daemon.workflow.edits import read_glb_bytes

UNITY = os.environ.get("ASSET_STUDIO_UNITY")
PROBE = HELPERS / "unity_scene_probe.cs"
WHOLE = 2 ** 63 - 1
needs_blender = pytest.mark.skipif(not has_blender(), reason="needs Blender, which makes the models")


def out_of(store, made, ident, title=None):
    done = exported(store, made, "unity", ident=ident, title=title)
    return store, made, done


@pytest.fixture(scope="module")
def yard(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("yard"))
    return out_of(store, courtyard(store), "scene-yard", "Night / 夜 🏮")


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("room"))
    return out_of(store, studio(store), "scene-room")


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


# --------------------------------------------------------------------------------------------------------- reading Unity
def objects(file: Path) -> dict[int, tuple[str, str, bool]]:
    """{number: (kind, fields as they are written, whether an instance brings it)}."""
    rows = re.split(r"^--- !u!\d+ &(-?\d+)( stripped)?\n(\w+):\n", file.read_text(encoding="utf-8"), flags=re.M)[1:]
    found = {int(at): (kind, body, bool(stripped)) for at, stripped, kind, body in zip(*(rows[i::4] for i in range(4)))}
    assert len(found) == len(rows) // 4, f"two objects of {file.name} have one number"
    return found


def value(body: str, key: str) -> str:
    return re.search(rf"^ *{re.escape(key)}: (.*)$", body, re.M)[1]


def numbers(body: str, key: str) -> list[float]:
    return [float(one) for one in re.findall(r"-?[\d.]+(?:e-?\d+)?", re.sub(r"\w+:", "", value(body, key)))]


def assets(root: Path) -> dict[str, Path]:
    found = {re.search(r"^guid: (\w{32})$", meta.read_text(encoding="utf-8"), re.M)[1]: meta.with_suffix("") for meta in (root / "Assets").rglob("*.meta")}
    assert all(file.is_file() for file in found.values()) and len(found) == len(list((root / "Assets").rglob("*.meta")))
    return found


UNITYS_OWN = {*unity_parts.SCRIPTS.values(), *unity_timeline.SCRIPTS.values(), unity_parts.URP_LIT.guid, "0000000000000000f000000000000000", "0000000000000000e000000000000000"}


@needs_blender
def test_everything_that_a_delivery_names_is_in_it(yard, room):
    for _, _, done in (yard, room):
        root, folder, said = Path(done["path"]), Path(done["manifestPath"]).parent, done["said"]
        by_guid = assets(root)
        inside = {file: objects(file) for file in by_guid.values() if file.read_bytes().startswith(b"%YAML")}
        assert len(inside) > 10 and not [file for file in root.rglob("*") if len(str(file.relative_to(root))) > 150]
        for file, rows in inside.items():
            for _, body, _ in rows.values():
                for at in re.findall(r"\{fileID: (-?\d+)\}", body):
                    assert at == "0" or int(at) in rows, (file.name, at)
                for at, guid in re.findall(r"\{fileID: (-?\d+), guid: (\w{32}), type: \d\}", body):
                    assert guid in by_guid or guid in UNITYS_OWN | {"41439944d30ece34e96484bdb6645b55"}, (file.name, guid)
                    if inside.get(by_guid.get(guid)) and at != "100100000":
                        assert int(at) in inside[by_guid[guid]], (file.name, at, by_guid[guid].name)
        # Unity finds an object of an instance by both numbers together, so no such pair may meet another object, or nothing at all.
        for file, rows in inside.items():
            for at, (kind, body, _) in rows.items():
                if kind == "PrefabInstance" and (source := inside.get(by_guid[re.search(r"m_SourcePrefab: \{fileID: -?\d+, guid: (\w{32})", body)[1]])):
                    assert not {(at ^ one) & WHOLE for one in source} & {0, *(one for one, row in rows.items() if not row[2])}
            for at, (_, body, stripped) in rows.items():
                if stripped:
                    source, within = (int(re.search(rf"{key}: \{{fileID: (-?\d+)", body)[1]) for key in ("m_CorrespondingSourceObject", "m_PrefabInstance"))
                    assert at == (source ^ within) & WHOLE and within in rows
        (prefab,), (level,) = folder.glob("*.prefab"), folder.glob("*.unity")
        assert f"`{level.name}`" in (readme := (folder / "README.md").read_text(encoding="utf-8")) and f"`{prefab.name}`" in readme and "{" not in readme.split("```")[0]
        names = {json.loads(name) for _, body, _ in inside[prefab].values() for name in re.findall(r'(?:m_Name: |propertyPath: "m_Name"\n +value: )(".*")', body)}
        assert {row["node"] for key in ("actors", "effects", "shots", "interfaces", "sounds") for row in said[key]} <= names
        # The time line has everything at its frame, one shot beginning where the last one ends.
        line = [body for _, body, _ in inside[folder / "timeline.playable"].values()]
        clips = {(json.loads(name), round(float(start) * said["fps"], 3)): float(length) * said["fps"] for body in line
                 for start, length, name in re.findall(r"m_Start: (\S+)\n(?:.*\n)*? +m_Duration: (\S+)\n(?:.*\n)*? +m_DisplayName: (\".*\")", body)}
        for row in said["shots"]:
            assert clips[row["name"], row["from"]] == pytest.approx(row["to"] - row["from"] + (row["to"] == said["frames"]))
        assert {(row["name"], row["start"]) for row in said["sounds"]} | {(row["name"], row["from"]) for row in said["interfaces"]} <= {*clips}


def given_off(spot: str) -> float:
    """Light of a spot of URP in all directions, by the share of it that goes towards each."""
    half, inner = (math.radians(numbers(spot, key)[0]) / 2 for key in ("m_SpotAngle", "m_InnerSpotAngle"))
    angles = np.linspace(0, math.pi, 20001)
    share = np.clip((np.cos(angles) - math.cos(half)) / (math.cos(inner) - math.cos(half)), 0, 1) ** 2
    return float(np.sum(share * 2 * math.pi * np.sin(angles)) * angles[1]) * numbers(spot, "m_Intensity")[0]  # nothing at both ends


@needs_blender
def test_lamps_are_as_bright_as_in_the_app(yard, room):
    linear = lambda rows: np.where(np.array(rows) <= .04045, np.array(rows) / 12.92, ((np.array(rows) + .055) / 1.055) ** 2.4)
    for _, _, done in (yard, room):
        said = done["said"]
        made = objects(Path(done["manifestPath"]).parent / "set/set.prefab")
        named = {json.loads(value(body, "m_Name")): at for at, (kind, body, _) in made.items() if kind == "GameObject"}
        lights = {int(re.search(r"m_GameObject: \{fileID: (-?\d+)", body)[1]): body for kind, body, _ in made.values() if kind == "Light"}
        assert len(lights) == len(said["set"]["lights"]) > 0
        for lamp in said["set"]["lights"]:
            light = lights[named[lamp["node"]]]
            color, strength = linear(numbers(light, "m_Color")[:3]), numbers(light, "m_Intensity")[0]
            # In Unity a lamp of 1 lights a white surface as 1, in the app one lux does as 1 / pi.
            wanted = np.array(lamp["color"]) * lamp["strength"] * said["light"] / math.pi
            assert value(light, "m_Type") == {"sun": "1", "point": "2", "spot": "0", "area": "0"}[lamp["type"]]
            assert value(light.split("m_Shadows:")[1], "m_Type") == ("2" if lamp["shadow"] else "0")
            # A shadow keeps a pixel's distance where the lamp is aimed at, however far its light reaches.
            assert lamp["type"] == "sun" or numbers(light, "m_Bias")[0] * numbers(light, "m_Range")[0] <= math.dist(lamp["at"], lamp.get("to", np.add(lamp["at"], (5, 0, 0)))) + 1e-3
            if lamp["type"] == "area":  # which gives off light as the cosine to its front: pi times that of its middle
                assert color * given_off(light) == pytest.approx(wanted * math.pi, rel=.02)
            else:
                assert color * strength == pytest.approx(wanted, rel=.01)


def test_a_lamp_with_an_area_lights_what_it_is_beside():
    """A wall that a lamp shines along. Shadows need a picture that is not too wide, so a lamp with them reaches less far around."""
    for urp, shadow, reaches in ((True, False, 88), (True, True, 74), (False, False, 74)):
        shape = unity.opening({"type": "area", "shadow": shadow}, urp)
        assert 2 * reaches < shape["angle"] < 180
        assert given_off(f"m_SpotAngle: {shape['angle']}\nm_InnerSpotAngle: {shape['inner']}\nm_Intensity: 1\n") == pytest.approx(math.pi, rel=.001)


def test_light_from_all_around_is_that_of_its_picture(tmp_path):
    """Against the light that a matt surface gets from every part of the picture; both have to agree for light that changes slowly."""
    rows, columns = 64, 128
    up, side = (.5 - (np.arange(rows) + .5) / rows) * math.pi, ((np.arange(columns) + .5) / columns - .5) * 2 * math.pi
    x, y, z = np.cos(up)[:, None] * np.cos(side), np.broadcast_to(np.sin(up)[:, None], (rows, columns)), np.cos(up)[:, None] * np.sin(side)  # of the app: the middle looks along +x
    for red, green, blue in ((1 + 0 * y, 1 + y, 1 + x), (1 + .5 * z, 2 - y + .3 * x, 1 + .8 * x * z)):
        picture = np.stack([red, green, blue], -1).astype("f4")
        (tmp_path / "around.hdr").write_bytes(unity.sets.radiance(picture))
        said = np.reshape(unity.light_around(tmp_path / "around.hdr"), (3, 9))
        for n in np.array([[1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [.6, .48, -.64]]):
            wanted = (picture * (np.maximum(x * n[0] + y * n[1] + z * n[2], 0) * np.cos(up)[:, None])[..., None]).sum((0, 1)) * (math.pi / rows) * (2 * math.pi / columns) / math.pi
            a, b, c = -n[0], n[1], n[2]  # Unity counts x the other way
            shape = np.array([1, b, c, a, a * b, b * c, 3 * c * c - 1, a * c, a * a - b * b])
            assert said @ shape == pytest.approx(wanted, rel=.03, abs=.01), n


# ----------------------------------------------------------------------------------------------------------- materials
def test_a_material_says_in_unity_what_it_says_in_the_app():
    colors = lambda rows: (io_ := io.BytesIO(), Image.fromarray(np.array(rows, "u1")).save(io_, "PNG"))[0].getvalue()
    glb = Glb()
    painted, packed = (glb.picture(colors([[rgb] * 4] * 4), "image/png") for rgb in ([200, 100, 50], [250, 128, 40]))
    moved = {**painted, "extensions": {"KHR_texture_transform": {"scale": [2, 4], "offset": [.25, .5]}}}
    glb.material(name="Crate", pbrMetallicRoughness={"baseColorFactor": [.5, .25, 1, 1], "roughnessFactor": .4, "metallicFactor": .25, "metallicRoughnessTexture": packed})
    glb.material(name="Lamp / 🏮", emissiveFactor=[1, .5, 0], extensions={"KHR_materials_emissive_strength": {"emissiveStrength": 6}, "KHR_materials_sheen": {}})
    glb.material(name="Sign", alphaMode="MASK", alphaCutoff=.3, doubleSided=True, extensions={"KHR_materials_unlit": {}}, pbrMetallicRoughness={"baseColorTexture": moved, "baseColorFactor": [1, 1, 1, 1]})
    glb.material(name="Glass", alphaMode="BLEND", pbrMetallicRoughness={"baseColorFactor": [1, 1, 1, .5], "metallicFactor": 0})
    for urp in (True, False):
        files: dict[str, bytes] = {}
        worn = Materials(read_glb_bytes(glb.bytes()), "models/x", "x", urp=urp, surface=Ref(4800000, "a" * 32, 3), put=lambda path, content, how: files.setdefault(path, content) and f"{len(files):032x}",
                         named=lambda group, key, wanted: re.sub(r"^\d|\W", "", key), shines=lambda index: .5)
        refs = worn.all({"m0": (0, False), "m1": (1, False), "m2": (2, False), "m3": (3, False), "m3.001": (3, True)})
        assert len({ref.guid for ref in refs.values()}) == 5 and {ref.file for ref in refs.values()} == {SURFACE}
        crate, lamp, sign, glass = (files[f"models/x/{name}.mat"].decode() for name in ("Crate", "Lamp", "Sign", "Glass"))
        names = ("_BaseColor", "_Smoothness") if urp else ("_Color", "_Glossiness")
        assert numbers(crate, "- " + names[0])[:3] == pytest.approx([.7354, .5371, 1], abs=.001) and float(value(crate, "- " + names[1])) == 1
        rows = np.asarray(Image.open(io.BytesIO(files["models/x/Cratemetal.png"])).convert("RGB"))[0, 0]
        assert [*rows] == [250, round(128 * .4), round(40 * .25)]  # Unity has no factor beside such a picture
        assert numbers(lamp, "- _EmissionColor")[:3] == pytest.approx([3, 1.5, 0]) and "_EMISSION" in lamp and worn.lost["Lamp / 🏮"] == {"KHR_materials_sheen"}
        # Not lit: black that shines by itself, from both sides, cut out where the picture is thin.
        assert numbers(sign, "- _BaseColor")[:3] == [0, 0, 0] and value(sign, "m_Shader").count("a" * 32) and value(sign, "m_CustomRenderQueue") == "2450" and float(value(sign, "- _Cutoff")) == .3
        assert re.search(r"_EmissionMap:\n(?:.*\n)? +m_Scale: \{x: 2, y: 4\}\n +m_Offset: \{x: 0.25, y: -3.5\}", sign)
        assert value(glass, "m_CustomRenderQueue") == "3000" and numbers(glass, f"- {names[0]}")[3] == .5
        assert (unity_parts.URP_LIT.guid in crate) is urp and "a" * 32 in files["models/x/Glasspainted.mat"].decode()
        assert ("a" * 32 in glass) is urp  # what can be seen through has a shadow in the app, and none with the shader of URP


def test_the_look_of_a_project_does_not_come_into_the_picture():
    """Projects that begin with the template of Unity have bloom and a vignette everywhere."""
    for finish, bloom, vignette in (({"bloom": 0, "vignette": 0}, 0, 0), ({"bloom": 1, "vignette": 0}, .24 / .76, 0), ({"bloom": 0, "vignette": .5}, 0, .19)):
        text = unity_parts.look("look", unity_parts.picture(finish, 720)).decode()
        said = {re.search(r"m_Name: (.*)", part)[1].strip('"'): part for part in text.split("--- !u!")[1:]}
        assert [float(re.search(r"intensity:\n +m_OverrideState: 1\n +m_Value: (\S+)", said[name])[1]) for name in ("Bloom", "Vignette", "MotionBlur")] == pytest.approx([bloom, vignette, 0], abs=.02)
        assert re.search(r"mode:\n +m_OverrideState: 1\n +m_Value: 0", said["DepthOfField"])


def test_every_letter_reaches_unity():
    for text in ('say "hi" \\ there', "夜 🏮 and more", "one\ntwo\tthree\x0b", "it's: {a} #b"):
        said = unity_text(text)
        assert "\\ud8" not in said and re.sub(r"\\U([0-9a-f]{8})", lambda found: chr(int(found[1], 16)), json.loads(said.replace("\\U", "\\\\U"))) == text


# ----------------------------------------------------------------------------------------------- projects that people have
def game_of(root: Path, *, version="6000.3.27f1", packages=("com.unity.timeline",), pipeline=None, settings="") -> Path:
    """A project with the built-in pipeline, or with one whose asset has the script `pipeline`."""
    for name, text in {"ProjectSettings/ProjectVersion.txt": f"m_EditorVersion: {version}\n", "Packages/manifest.json": json.dumps({"dependencies": dict.fromkeys(packages, "1.0.0")}),
                       "ProjectSettings/ProjectSettings.asset": f"%YAML 1.1\nPlayerSettings:\n  m_ActiveColorSpace: 1\n{settings}",
                       "ProjectSettings/GraphicsSettings.asset": "%YAML 1.1\nGraphicsSettings:\n  m_LightsUseLinearIntensity: 1\n" + (f"  m_CustomRenderPipeline: {{fileID: 11400000, guid: {'b' * 32}, type: 2}}\n" if pipeline else "")}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    if pipeline:
        (root / "Assets/Look").mkdir(parents=True)
        (root / "Assets/Look/P.asset").write_text(f"%YAML 1.1\nMonoBehaviour:\n  m_Script: {{fileID: 11500000, guid: {pipeline}, type: 3}}\n  m_SupportsHDR: 0\n  m_AdditionalLightsPerObjectLimit: 4\n", encoding="utf-8")
        (root / "Assets/Look/P.asset.meta").write_text(f"guid: {'b' * 32}\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("code, project", [
    ("UNITY_VERSION", {"version": "2022.3.10f1"}), ("UNITY_VERSION", {"version": "6000.0.40f1"}), ("UNITY_TIMELINE", {"packages": ("com.unity.ugui",)}), ("UNITY_PIPELINE", {"pipeline": "c" * 32})])
def test_a_project_that_cannot_open_it_is_refused_before_anything_is_made(store, tmp_path, monkeypatch, code, project):
    game = game_of(tmp_path / "game", **project)
    engine_projects.approve(store, game)
    monkeypatch.setattr(unity, "models", lambda *_: pytest.fail("nothing is made for it"))
    before = {file for file in game.rglob("*")}
    with pytest.raises(Problem) as refused:
        engines.send(store, scene([actor("a", store.import_bytes(box((1, 1, 1)), "crate")["id"])]), "unity", str(game), title="A", ident="scene-1")
    assert (refused.value.status, refused.value.code) == (422, code) and {file for file in game.rglob("*")} == before


@pytest.mark.parametrize("code, file, content", [("UNITY_SETTINGS_BINARY", "ProjectSettings/GraphicsSettings.asset", b"\0\0\1\2binary"), ("UNITY_PACKAGES", "Packages/manifest.json", b"{<<<<<<< HEAD")])
def test_settings_that_nobody_can_read_are_refused(store, tmp_path, code, file, content):
    game = game_of(tmp_path / "game")
    (game / file).write_bytes(content)
    with pytest.raises(Problem) as refused:
        unity.check_project(store, game)
    assert (refused.value.status, refused.value.code) == (422, code)


@needs_blender
def test_a_second_delivery_updates_in_place_and_follows_the_pipeline_of_the_project(store, tmp_path):
    crate, lamp = store.import_bytes(box((1, 1, 1), grey=.5), "crate")["id"], store.import_bytes(box((.2, 1.8, .2), grey=.5), "lamp")["id"]
    made = scene([actor("a", crate, name="Crate"), actor("b", lamp, name="Lamp", x=2)], items=[effect("glow", x=1)])
    changed = copy.deepcopy(made)
    changed["actors"] = [{**made["actors"][1], "name": "Lantern", "x": 3}, actor("c", crate, name="Crate", z=2)]
    changed["set"] = {**made["set"], "ground": {"material": {"color": "#406030", "rough": 1, "metal": 0}, "size": 40}, "solids": [
        {"solid": {"shape": "box", "size": [3, 2, .2], "edge": 0, "uneven": 0, "seed": 1, "material": {"color": "#a03020", "rough": .6, "metal": 0}}, "places": [{"at": [0, 0, -2]}]}]}
    for title, project, urp in (("built in", {}, False), ("urp", {"pipeline": unity_parts.SCRIPTS["Pipeline"]}, True)):
        game = game_of(tmp_path / title, **project)
        engine_projects.approve(store, game)
        send = lambda made: engines.send(store, made, "unity", str(game), title="Yard", ident="scene-1")
        first = send(made)
        folder = Path(first["path"])
        files = {file.relative_to(folder).as_posix(): file.read_text(encoding="utf-8") for file in folder.rglob("*") if file.suffix in (".mat", ".prefab", ".meta")}
        assert (unity_parts.URP_LIT.guid in "".join(files.values())) is urp and ("set/look.asset" in {file.relative_to(folder).as_posix() for file in folder.rglob("*")}) is urp
        # What the project does not have or has switched off is said.
        assert any("HDR" in note for note in first["notes"]) is urp and ("Built-in" in (folder / "README.md").read_text(encoding="utf-8")) is not urp
        assert send(made)["reused"] and (game / "Assets/AssetStudioScenes/Runtime/StudioSet.cs").is_file() and (game / "Assets/AssetStudioVfx/Player").is_dir()
        second = send(changed)
        said = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
        assert second["path"] == first["path"] and second["updated"] and [row["node"] for row in said["actors"]] == ["Lamp", "Crate_2"]
        # The set is what a project gets that has never had an older version, down to the settings by which its model finds the materials.
        new = game_of(tmp_path / f"{title} new", **project)
        engine_projects.approve(store, new)
        fresh = Path(engines.send(store, changed, "unity", str(new), title="Yard", ident="scene-1")["path"])
        texts = lambda folder: {file.relative_to(folder).as_posix(): file.read_text(encoding="utf-8") for file in (folder / "set").rglob("*") if file.suffix in (".meta", ".mat", ".prefab", ".asset")}
        assert texts(folder) == texts(fresh) and len(texts(fresh)) > 10 and texts(folder)["set/set.fbx.meta"] != files["set/set.fbx.meta"]
        # Whatever a game points at is still itself.
        later = {file.relative_to(folder).as_posix(): file.read_text(encoding="utf-8") for file in folder.rglob("*.meta")}
        assert all(later[name].splitlines()[1] == text.splitlines()[1] for name, text in files.items() if name in later) and len(later.keys() & files.keys()) > 10
        (prefab,) = folder.glob("*.prefab")
        roots = [next(at for at, (kind, _, _) in objects(prefab).items() if kind == "PlayableDirector")]
        assert f"&{roots[0]}\n" in files[prefab.name]
        prefab.write_text(prefab.read_text(encoding="utf-8").replace("m_IsActive: 1", "m_IsActive: 0", 1), encoding="utf-8")
        before = {file: file.read_bytes() for file in game.rglob("*") if file.is_file()}
        with pytest.raises(Problem) as refused:
            send(made)
        assert refused.value.code == "FILES_CHANGED" and [Path(file).name for file in refused.value.extra["files"]] == [prefab.name]
        assert {file: file.read_bytes() for file in game.rglob("*") if file.is_file()} == before


# --------------------------------------------------------------------------------------------------------------- Unity
def check_found(store, made, said, found):
    """What the probe has found is the scene of the app, however its moments were reached."""
    assert found["wrong"] == []
    # Everything of the manifest is an object, every component is known, and nothing else is in these places.
    assert not [path for path, parts in found["nodes"].items() if None in parts]
    for place, rows in (("Cast", "actors"), ("Effects", "effects"), ("Cameras", "shots"), ("Interfaces", "interfaces"), ("Sounds", "sounds")):
        assert {path.split("/")[1] for path in found["nodes"] if path.startswith(place + "/")} == {row["node"] for row in said[rows]}, place
    assert {path for path, parts in found["nodes"].items() if "Light" in parts and path.startswith("Set/")} == {f"Set/{row['node']}" for row in said["set"]["lights"]}
    # Dragged there and back, and before anything has been touched.
    for frame, state in [(0, found["opened"]), *found["dragged"].items(), *found["back"].items()]:
        check_state(store, made, said, int(frame), state)
    assert len(found["played"]) > said["frames"] / said["fps"] * 10
    for frame, state in [row for row in found["played"] if row[0] < said["frames"] - 1][5::max(1, len(found["played"]) // 6)]:
        check_state(store, made, said, frame, state, lens=.2)  # between two frames the app changes the angle evenly, a camera of Unity its focal length
    assert {name for _, state in found["played"] for name in state["sounds"]} == {row["node"] for row in said["sounds"] if not row["muted"]}
    ended = found["handled"].pop("ended")[1]
    check_bones(store, made, said, said["frames"], ended)
    assert ended["camera"] == said["shots"][-1]["node"] and found["handled"]["begun"][0] == found["handled"]["paused"][0] < found["handled"]["gone on"][0]
    for frame, state in found["handled"].values():
        check_state(store, made, said, frame, state, lens=.2)
    # In a level of a game it waits for the game, shows itself, and leaves the camera and the sky as they were.
    level = found["level"]
    assert level["idle"] == level["after"] == "own eye 0 0" and level["during"].startswith(said["shots"][-1]["node"]) and level["over"] and level["sky"] == [True, True]


@needs_blender
@pytest.mark.skipif(not UNITY, reason="needs ASSET_STUDIO_UNITY, the path of a Unity 6000.3 editor")
def test_unity_shows_what_the_app_shows(yard, room, tmp_path):
    """One scene is a project of its own, the other is sent into it."""
    game = tmp_path / "g"
    shutil.copytree(yard[2]["path"], game)
    store, made, _ = room
    engine_projects.approve(store, game)
    sent = engines.send(store, made, "unity", str(game), title=made["name"], ident="scene-room")
    (game / "Assets/Editor").mkdir()
    (game / "Assets/Editor/SceneProbe.cs").write_bytes(PROBE.read_bytes())
    for (store, made, _), folder in ((yard, Path(yard[2]["manifestPath"]).parent.relative_to(yard[2]["path"])), (room, Path(sent["path"]).relative_to(game))):
        said = json.loads((game / folder / "scene.json").read_text(encoding="utf-8"))
        (level,) = (game / folder).glob("*.unity")
        cuts = [row["from"] for row in said["shots"][1:]]
        frames = sorted({0, *cuts, *(cut - 1 for cut in cuts), *(row["start"] for row in said["effects"]), said["frames"] - 1})
        (game / "probe.json").write_text(json.dumps({"scene": level.relative_to(game).as_posix(), "fps": said["fps"], "frames": frames, "pictures": "", "width": 64, "height": 64}), encoding="utf-8")
        log = tmp_path / "log.txt"
        subprocess.run([UNITY, "-batchmode", "-projectPath", str(game), "-executeMethod", "SceneProbe.Run", "-logFile", str(log)], timeout=1500)
        text = log.read_text(encoding="utf-8", errors="replace")
        assert not re.search(r"error CS|Shader error|Problem detected while importing|Assertion failed|Missing (Nested Prefab|\S+\.shader)", text), text[-3000:]
        found = json.loads((game / "said.json").read_text(encoding="utf-8"))
        check_found(store, made, said, found)
    # Somebody has looked at every material there and saved: none of it is a change that stops the next version.
    made = {**made, "actors": [{**made["actors"][0], "name": "Moved", "x": made["actors"][0].get("x", 0) + .5}, *made["actors"][1:]]}
    assert engines.send(store, made, "unity", str(game), title=made["name"], ident="scene-room")["updated"]
