"""Characters that can be played: what a clip is for comes from the caller, is measured into the GLB and reaches the engines."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from glb_fixture import conversion
from places import ROOT
from test_engine_updates import FakeGodot, _files
from test_unity_delivery import FakeUnity

from core_daemon import assemblies, character_set, motion_edit, motion_library, publish
from core_daemon.editors import discover_editor
from core_daemon.store import Problem, Store

MANNEQUINS = ROOT / "bridges" / "mannequins"
WALK, STANDARD = MANNEQUINS / "demo_walk_cycle.glb", "quaternius_ual"


# ---------- the contract ----------

def _refused(clips) -> Problem:
    with pytest.raises(Problem) as refused:
        character_set.check_clips(clips)
    assert refused.value.status == 422 and refused.value.code == "INVALID_CLIP_SPEC"
    return refused.value


IDLE = {"assetId": "a", "role": "idle"}


@pytest.mark.parametrize("clip, says", [
    ({"assetId": "b", "role": "Walk"}, "idle, walk, run, jump, attack, hit, death, action"),
    ({"assetId": "b", "role": "sprint"}, "idle, walk, run"),
    ({"assetId": "b", "role": "walk", "name": "Walk"}, "walk"),
    ({"assetId": "b", "role": "action"}, "起一个名字"),
    ({"assetId": "b", "role": "action", "name": "Idle"}, "Idle"),
    ({"assetId": "b", "role": "action", "name": "End"}, "End"),
    ({"assetId": "b", "role": "action", "name": "a/b"}, "a/b"),
    ({"assetId": "b", "role": "action", "name": "x" * 61}, "60"),
    ({"assetId": "b"}, "既没有用途也没有名字"),
    ({"assetId": "b", "presetId": "c", "role": "run"}, "presetId"),
    ({"role": "run"}, "presetId"),
    ({"assetId": "b", "role": "run", "speed": 0}, "速度"),
    ({"assetId": "b", "role": "run", "speed": True}, "速度"),
    ({"assetId": "b", "role": "run", "speed": float("nan")}, "速度"),
    ({"assetId": "b", "role": "attack", "speed": 2}, "速度"),
    ({"assetId": "b", "role": "run", "loop": True}, "loop"),
    ({"assetId": "b", "role": "idle"}, "idle"),
    ({"assetId": "b", "name": "IDLE"}, "IDLE"),
])
def test_a_clip_that_is_not_clear_is_refused(clip, says):
    assert says in str(_refused([IDLE, clip]))


def test_a_name_never_decides_what_a_clip_is_for():
    clips = [{"assetId": "a", "name": "Walk"}, {"assetId": "b", "name": "Run_Attack"}]
    assert character_set.check_clips(clips) == clips  # packed as they are: no role, no order, nothing asked for
    assert "待机" in str(_refused([{"assetId": "a", "role": "action", "name": "idle pose"}]))


def test_roles_name_the_clips_and_order_them():
    given = [{"assetId": "x", "name": "Extra"}, {"assetId": "w", "role": "action", "name": "挥 手"}, {"assetId": "r", "role": "run", "speed": 4}, IDLE]
    checked = character_set.check_clips(given)
    assert [c["name"] for c in checked] == ["idle", "run", "挥 手", "Extra"]
    assert given[3] == {"assetId": "a", "role": "idle"}  # the caller's own list is not changed


def test_saving_a_set_checks_it(tmp_path):
    store = Store(tmp_path)
    rig = store.import_path(MANNEQUINS / "female_mannequin.glb", category="rigged_char")["id"]
    with pytest.raises(Problem, match="待机"):
        assemblies.save_assembly(store, name="Hero", rig_asset_id=rig, clips=[{"assetId": rig, "role": "walk"}])
    assert assemblies.list_assemblies(store) == []


# ---------- clips made here from the first pose of the walk that ships with the app ----------

def _still(seconds: float, change) -> bytes:
    clip = motion_edit._SampledClip(motion_edit._load_glb(WALK.read_bytes()), 0, 30, skeleton_standard=STANDARD)
    count = round(seconds * 30) + 1
    clip.times = np.arange(count) / 30
    for node, path in list(clip.channels):
        clip.set_track(node, path, np.repeat(clip.track(node, path)[:1], count, axis=0).copy())
    change(clip, clip.times)
    return clip.bake()


def _move(x=lambda t: 0 * t, y=lambda t: 0 * t, z=lambda t: 0 * t):
    return lambda clip, t: character_set._shift_hips(clip, np.c_[x(t), y(t), z(t)])


def _hop(height: float):
    return _move(y=lambda t: np.where((t > .3) & (t < .9), height * (t - .3) * (.9 - t) / .09, 0))


@pytest.fixture(scope="module")
def clips() -> dict[str, bytes]:
    walk = WALK.read_bytes()
    return {"walk": walk, "run": motion_edit.stylize_motion(walk, speed=2, skeleton_standard=STANDARD),
            "idle": _still(2, _move(y=lambda t: -.01 * np.sin(np.pi * t) ** 2)), "jump": _still(1.2, _hop(.4)),
            "dash": _still(.8, _move(z=lambda t: 2 * t)), "death": _still(1, _move(y=lambda t: -.7 * t))}


class Library:
    def __init__(self, root: Path, clips: dict[str, bytes]) -> None:
        self.store = Store(root)
        self.rig = self.store.import_path(MANNEQUINS / "female_mannequin.glb", category="rigged_char", skeleton_standard="assetstudio_mannequin")["id"]
        # Names that say something else than what the clips are.
        self.ids = {key: self.store.import_bytes(data, f"walk_{i}.glb", category="motion_clip", skeleton_standard=STANDARD)["id"]
                    for i, (key, data) in enumerate(clips.items())}

    def specs(self, **roles) -> list[dict]:
        return [{"assetId": self.ids[clip], "role": role} for role, clip in roles.items()]

    def pack(self, specs: list[dict]) -> tuple[dict[str, dict], dict]:
        done = motion_library.pack_clips_into_glb(self.store, self.rig, specs)
        return {s["clip"]: s for s in character_set.read_states(self.store.read_asset_bytes(done["asset"]["id"]))}, done


@pytest.fixture()
def library(tmp_path, clips) -> Library:
    return Library(tmp_path / "library", clips)


def test_what_the_engines_need_is_measured_and_written_next_to_the_clips(library):
    states, done = library.pack([{"assetId": library.ids["dash"], "role": "action", "name": "冲 刺"}, {"assetId": library.ids["walk"], "name": "Plain"},
                                 *library.specs(run="run", walk="walk", idle="idle", jump="jump")])
    assert done["clips"] == ["idle", "walk", "run", "jump", "冲 刺", "Plain"]
    assert list(states) == ["idle", "walk", "run", "jump", "冲 刺"]  # a clip without a role takes no part
    assert [s["loop"] for s in states.values()] == [True, True, True, False, False]
    assert states["run"]["speed"] == pytest.approx(2 * states["walk"]["speed"], rel=.15) and .3 < states["walk"]["speed"] < 3
    assert states["jump"]["takeoff"] == pytest.approx(.35, abs=.08) and states["jump"]["airtime"] == pytest.approx(.5, abs=.1)
    assert len(done["warnings"]) == 1 and "冲 刺" in done["warnings"][0]  # it leaves its collision shape

    doc = motion_edit._load_glb(library.store.read_asset_bytes(done["asset"]["id"]))
    for index, name in enumerate(done["clips"][:4]):  # the game moves the character, the clip does not
        clip = motion_edit._SampledClip(doc, index, 30, skeleton_standard="assetstudio_mannequin")
        hips = motion_edit._positions(clip, clip.world())["hips"]
        assert np.linalg.norm((hips[-1] - hips[0])[[0, 2]]) < .02, name
        if name == "jump":
            assert np.ptp(hips[:, 1]) < .05


def test_another_clip_for_the_same_use_changes_what_was_measured(library):
    slow = library.pack(library.specs(idle="idle", walk="walk"))[0]["walk"]["speed"]
    fast = library.pack(library.specs(idle="idle", walk="run"))[0]["walk"]["speed"]
    given = library.pack([*library.specs(idle="idle"), {"assetId": library.ids["walk"], "role": "walk", "speed": 1.25}])[0]["walk"]["speed"]
    assert fast > 1.5 * slow and given == 1.25


def test_clips_that_do_not_fit_their_use(library):
    with pytest.raises(Problem) as unknown:
        library.pack(library.specs(idle="idle", walk="death"))
    assert unknown.value.code == "CLIP_SPEED_UNKNOWN"
    with pytest.raises(Problem) as order:
        library.pack(library.specs(idle="idle", walk="run", run="walk"))
    assert order.value.code == "CLIP_SPEED_ORDER"
    states, done = library.pack(library.specs(idle="idle", jump="idle"))
    assert "airtime" not in states["jump"] and "没有离地" in done["warnings"][0]


def test_a_rig_whose_limbs_are_not_mapped_is_refused(library):
    bare = library.store.import_path(MANNEQUINS / "female_mannequin.glb", name="bare.glb", category="rigged_char", skeleton_standard=STANDARD)["id"]
    with pytest.raises(Problem):
        motion_library.pack_clips_into_glb(library.store, bare, library.specs(idle="idle"))


# ---------- the set and its results ----------

def _set(library: Library, clips: list[dict], assembly: str | None = None) -> str:
    return assemblies.save_assembly(library.store, name="Hero", rig_asset_id=library.rig, clips=clips, assembly_id=assembly)["id"]


def test_a_result_nobody_uses_makes_way_for_the_next(library):
    hero = _set(library, library.specs(idle="idle"))
    first = assemblies.bake_assembly(library.store, hero)["asset"]["id"]
    _set(library, library.specs(idle="idle", walk="walk"), hero)
    again = assemblies.bake_assembly(library.store, hero)
    assert again["cleanedIntermediates"] == 1
    with pytest.raises(Problem):
        library.store.asset(first)


@pytest.fixture()
def game(tmp_path, clips, monkeypatch):
    """A Godot project with a played character in it, and the next version of that character."""
    game = PlayedGodot(tmp_path, monkeypatch)
    game.library = Library(tmp_path / "library", clips)
    game.store = game.library.store
    (game.project / "project.godot").write_text("config_version=5\n", encoding="utf-8")
    hero = _set(game.library, game.library.specs(idle="idle", walk="walk"))
    game.v1 = assemblies.bake_assembly(game.store, hero)["asset"]["id"]
    game.first = game.put(game.v1)
    game.folder = Path(game.first["path"]).parent
    _set(game.library, game.library.specs(idle="idle", walk="run", jump="jump"), hero)
    game.baked = assemblies.bake_assembly(game.store, hero)
    game.v2 = game.baked["asset"]["id"]
    return game


class PlayedGodot(FakeGodot):
    """Also makes the character files, as build_character.gd does."""

    unplaced: list[str] = []

    def work(self, args, env):
        if "build_character.gd" not in str(args):
            return super().work(args, env)
        folder, given, report = args[args.index("--") + 1:]
        self.given = json.loads(Path(given).read_text(encoding="utf-8"))
        folder = self.disk(folder)
        with (folder / "states.tres").open("a", encoding="utf-8") as machine:
            machine.write(" ".join(s["clip"] for s in self.given["states"]) + "\n")
        if self.given["scenes"]:
            (folder / "character.tscn").write_text("made", encoding="utf-8")
            (folder / "play.tscn").write_text("made", encoding="utf-8")
        if self.fails_at == -1:
            raise Problem(502, "the engine gave up")
        Path(report).write_text(json.dumps({"unplacedClips": self.unplaced}), encoding="utf-8")
        return ""


def test_a_result_in_a_project_stays_and_the_next_one_can_take_its_place(game):
    assert game.first["playScene"] == "play.tscn" and game.first["unplacedClips"] == []
    assert game.baked["cleanedIntermediates"] == 0 and game.store.asset(game.v1)
    assert [(d["assetId"], d["direct"]) for d in publish.deliveries(game.store, game.v2, "godot", game.project)["updatable"]] == [(game.v1, True)]


def test_an_update_extends_the_state_machine_and_leaves_the_rest_to_the_project(game):
    (game.folder / "character.gd").write_text("# mine", encoding="utf-8")
    (game.folder / "play.tscn").unlink()
    game.unplaced = ["jump"]
    done = game.put(game.v2, replaces=game.v1)
    assert [s["clip"] for s in game.given["previous"]] == ["idle", "walk"] and [s["clip"] for s in game.given["states"]] == ["idle", "walk", "jump"]
    assert game.given["scenes"] is False and "playScene" not in done and done["unplacedClips"] == ["jump"]
    assert (game.folder / "character.gd").read_text(encoding="utf-8") == "# mine"
    assert "unplacedClips" not in game.put(game.v2)  # nothing was done this time


def test_a_state_machine_the_project_removed_is_not_made_again(game):
    (game.folder / "states.tres").unlink()
    done = game.put(game.v2, replaces=game.v1)
    assert done["updated"] is True and "unplacedClips" not in done and not (game.folder / "states.tres").exists()


def test_a_character_that_could_not_be_made_leaves_nothing_half_done(game):
    before, game.fails_at = _files(game.folder), -1
    game.refused(502, game.v2, replaces=game.v1)
    assert _files(game.folder) == before
    game.refused(502, game.v2)  # as a new asset
    left = [f for f in game.project.rglob("*") if f.name in ("model.tscn", *publish._GODOT_CHARACTER) and f.parent != game.folder]
    assert left == []


def test_a_model_without_roles_gets_no_state_machine(game):
    plain = motion_library.pack_clips_into_glb(game.store, game.library.rig, [{"assetId": game.library.ids["walk"], "name": "walk"}])["asset"]["id"]
    done = game.put(plain)
    assert "playScene" not in done and not (Path(done["path"]).parent / "states.tres").exists()


# ---------- Unity ----------

class PlayedUnity(FakeUnity):
    old = False

    def run(self, args, *, env=None, reads=()):
        answer = super().run(args, env=env, reads=reads)
        job, result = self.jobs[-1], Path(env["ASSETSTUDIO_UNITY_JOB"] + ".result")
        folder = (self.project / (job.get("prefab") or job["update"])).parent
        (folder / "states.controller").write_text(f"{len(job['states'])} states", encoding="utf-8")
        if not self.old:
            result.write_text(json.dumps({**json.loads(result.read_text(encoding="utf-8")), "playScene": "play.unity", "unplacedClips": []}), encoding="utf-8")
        return answer


@pytest.fixture()
def unity(tmp_path, clips, monkeypatch):
    game = PlayedUnity(tmp_path / "game")
    game.library = Library(tmp_path / "library", clips)
    (game.project / "ProjectSettings").mkdir(parents=True)
    (game.project / "ProjectSettings" / "ProjectVersion.txt").write_text("m_EditorVersion: 6000.0.1f1\n", encoding="utf-8")
    (game.project / "Packages").mkdir()
    _modules(game, *publish._UNITY_CHARACTER_MODULES)

    def convert(source, output, _report, ident, *, store, **how):
        output.write_bytes(b"fbx of " + ident.encode())
        return conversion(source, **how)

    monkeypatch.setattr(publish, "editor_path", lambda kind, store: str(tmp_path / "6000.0.1f1" / "Editor" / "Unity"))
    monkeypatch.setattr(publish, "blender_worker", convert)
    monkeypatch.setattr(publish, "run", game.run)
    game.hero = _set(game.library, game.library.specs(idle="idle"))
    game.v1 = assemblies.bake_assembly(game.library.store, game.hero)["asset"]["id"]
    yield game
    for log in game.logs:
        log.close()


def _modules(game, *names: str) -> None:
    (game.project / "Packages" / "manifest.json").write_text(json.dumps({"dependencies": dict.fromkeys(names, "1.0.0")}), encoding="utf-8")


def _unity_put(game, ident: str, **kw) -> dict:
    return publish.publish(game.library.store, ident, "unity", game.project, **kw)


def test_unity_gets_the_roles_and_the_character_script(unity):
    done = _unity_put(unity, unity.v1)
    assert done["playScene"] == "play.unity" and [s["role"] for s in unity.jobs[-1]["states"]] == ["idle"] and unity.jobs[-1]["previous"] == []
    script = unity.project / "Assets" / "AssetStudioAssets" / "AssetStudioCharacter.cs"
    assert script.is_file()
    script.write_text("// mine", encoding="utf-8")
    _set(unity.library, unity.library.specs(idle="idle", jump="jump"), unity.hero)
    v2 = assemblies.bake_assembly(unity.library.store, unity.hero)["asset"]["id"]
    _unity_put(unity, v2, replaces=unity.v1)
    assert [s["role"] for s in unity.jobs[-1]["states"]] == ["idle", "jump"] and [s["role"] for s in unity.jobs[-1]["previous"]] == ["idle"]
    assert script.read_text(encoding="utf-8") == "// mine"


def test_a_failed_unity_update_puts_the_state_machine_back(unity):
    folder = Path(_unity_put(unity, unity.v1)["path"]).parent
    _set(unity.library, unity.library.specs(idle="idle", jump="jump"), unity.hero)
    v2 = assemblies.bake_assembly(unity.library.store, unity.hero)["asset"]["id"]
    unity.old = True  # an editor that still runs the receiver from before
    with pytest.raises(Problem, match="旧的接收脚本"):
        _unity_put(unity, v2, replaces=unity.v1)
    assert (folder / "states.controller").read_text(encoding="utf-8") == "1 states"


def test_a_unity_project_without_the_needed_modules_is_told_which(unity):
    _modules(unity, "com.unity.modules.physics")
    with pytest.raises(Problem, match="Animation, IMGUI"):
        _unity_put(unity, unity.v1)
    assert unity.jobs == []
    lock = unity.project / "Packages" / "packages-lock.json"  # another package brings them along
    lock.write_text(json.dumps({"dependencies": {name: {} for name in publish._UNITY_CHARACTER_MODULES}}), encoding="utf-8")
    assert _unity_put(unity, unity.v1)["playScene"] == "play.unity"


# ---------- the real engine ----------

def test_a_real_godot_plays_the_character_and_keeps_edited_transitions(tmp_path, clips):
    editor = discover_editor("godot", probe_version=False)
    if not editor["available"]:
        pytest.skip("Godot 4 is not installed")
    library, project = Library(tmp_path / "library", clips), tmp_path / "my game"
    project.mkdir()
    (project / "project.godot").write_text("config_version=5\n", encoding="utf-8")
    hero = _set(library, library.specs(idle="idle", walk="walk", jump="jump"))
    v1 = assemblies.bake_assembly(library.store, hero)["asset"]["id"]
    done = publish.publish(library.store, v1, "godot", project)
    folder = Path(done["path"]).parent
    play = "res://" + (folder / done["playScene"]).relative_to(project).as_posix()

    def watch(*steps: str) -> list[str]:
        """Runs the example scene; each step is a statement, followed by the state 40 frames later."""
        lines = [line for step in steps for line in (step, "for i in 40: await physics_frame", 'print("SAW ", c._playback.get_current_node(), " ", snappedf(-c.velocity.z, .001), " ", c.is_on_floor())')]
        (project / "use.gd").write_text("extends SceneTree\nfunc _initialize():\n    call_deferred('go')\nfunc go():\n"
                                        f'    var s = load("{play}").instantiate()\n    root.add_child(s)\n    var c = s.get_node("Character")\n    c.keyboard = false\n'
                                        + "".join(f"    {line}\n" for line in lines) + "    quit()\n", encoding="utf-8")
        # A script error would leave the engine running: the number of frames ends it.
        log = tmp_path / "godot.log"
        with log.open("wb") as out:
            subprocess.run([editor["path"], "--headless", "--fixed-fps", "60", "--quit-after", "2000", "--path", str(project), "--script", "res://use.gd"],
                           timeout=90, stdout=out, stderr=out, check=True)
        said = log.read_text(encoding="utf-8", errors="replace")
        assert "ERROR" not in said and said.count("SAW ") == len(steps), said
        return [line[4:] for line in said.splitlines() if line.startswith("SAW ")]

    speed = {s["clip"]: s for s in character_set.read_states(library.store.read_asset_bytes(v1))}["walk"]["speed"]
    idle, walking, resting, jumping = watch("pass", "c.move = Vector3(0, 0, -c.speeds[0])", "c.move = Vector3.ZERO", 'c.act("jump")')
    assert idle.startswith("locomotion") and idle.endswith("true") and resting == idle
    assert float(walking.split()[1]) == pytest.approx(speed, abs=.01), walking
    assert jumping.startswith("jump")

    machine = folder / "states.tres"
    text = machine.read_text(encoding="utf-8")
    edited = text.replace("xfade_time = 0.15", "xfade_time = 0.42", 1)
    assert edited != text
    machine.write_text(edited, encoding="utf-8", newline="\n")
    _set(library, [*library.specs(idle="idle", walk="walk", jump="jump", death="death"), {"assetId": library.ids["dash"], "role": "action", "name": "冲刺"}], hero)
    v2 = assemblies.bake_assembly(library.store, hero)["asset"]["id"]
    done = publish.publish(library.store, v2, "godot", project, replaces=v1)
    assert done["updated"] is True and done["unplacedClips"] == []
    assert len(re.findall(r"xfade_time = 0\.42", machine.read_text(encoding="utf-8"))) == 1
    # One-off moves end by themselves; who is down stays down.
    assert [s.split()[0] for s in watch('c.act("冲刺")', 'c.act("death")', "pass")] == ["locomotion", "death", "death"]
