"""Editor version detection, latest-version checks (mocked network), archive selection and managed-install safety."""
import asyncio
import hashlib
import io
import json
import os
import plistlib
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from core_daemon import editor_updates as eu
from core_daemon import editors
from core_daemon.api import create_app
from core_daemon.editor_versions import compare_versions, normalize_version, parse_version, pick_newest, series_of, support_summary
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.workflow.types import Cancelled

run_version_probe = editors._run_version_probe


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch):
    """No editor of this computer is found, and a fake program is a file holding what it prints for --version."""
    for name in ("ASSET_STUDIO_BLENDER", "ASSET_STUDIO_GODOT", "ASSET_STUDIO_UNITY", "ASSET_STUDIO_UNREAL", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    (tmp_path / "home").mkdir()
    monkeypatch.setattr(editors, "_host_os", lambda: "linux")
    monkeypatch.setattr(editors, "_discover_windows_registry", lambda _kind: None)
    monkeypatch.setattr(editors, "_discover_disk_scan", lambda _kind: None)
    monkeypatch.setattr(editors, "_run_version_probe", lambda args: Path(args[0]).read_text(encoding="utf-8"))
    eu._FAIL_UNTIL.clear()
    editors._VERSION_CACHE.clear()
    yield
    eu._FAIL_UNTIL.clear()
    with eu._JOBS_LOCK:
        eu._JOBS.clear()
        eu._ACTIVE_JOB.clear()


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "core")


@pytest.fixture()
def client(store: Store) -> TestClient:
    token = "test-editor-updates-token-123456"
    return TestClient(create_app(store, token), headers={"Authorization": f"Bearer {token}"})


def _file(path: Path, content: str | bytes = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    path.chmod(0o755)
    return path


def _network_forbidden(*args, **kwargs):
    raise AssertionError("network must not be touched")


# --------------------------------------------------------------------------- version parsing / comparison

def test_every_editor_writes_its_version_its_own_way(subtests):
    for kind, text, version in [
        ("blender", "4.5.17 LTS", "4.5.17"), ("blender", "5.2", "5.2"),
        ("godot", "4.7.2.stable.official.0123abcd", "4.7.2"), ("godot", "4.8.stable.official.deadbeef", "4.8"),
        ("godot", "4.8.beta1.official.deadbeef", "4.8-beta1"),
        ("unity", "6000.3.27f1", "6000.3.27f1"), ("unity", "2022.3.62f3c1", "2022.3.62f3"), ("unreal", "5.8.3", "5.8.3"),
    ]:
        with subtests.test(kind=kind, text=text):
            assert normalize_version(text, kind) == version


def test_versions_are_ordered_by_number_and_stage():
    for kind, older, newer in (
        ("blender", "5.2.9", "5.2.10"), ("godot", "4.8.beta1", "4.8"), ("godot", "4.8.beta9", "4.8.rc2"), ("unreal", "5.9.9", "5.10.0"),
        ("unity", "6000.3.27f1", "6000.3.27f2"), ("unity", "6000.3.9f1", "6000.3.27f1"), ("unity", "2022.3.62f3", "6000.0.1f1"),
    ):
        assert (compare_versions(newer, older, kind), compare_versions(older, newer, kind)) == (1, -1), (kind, older, newer)
    assert compare_versions("5.2", "5.2.0", "blender") == 0
    assert compare_versions("garbage", "5.0", "blender") is None
    assert parse_version("no version here") is None and parse_version(None) is None
    assert series_of("6000.3.27f1", "unity") == (6000, 3)
    assert pick_newest(["4.7", "4.7.2", "4.8-beta1", "4.7.1", "3.6.3"], "godot") == "4.7.2"
    assert pick_newest(["4.8", "4.7.2", "4.7.1"], "godot", series=(4, 7)) == "4.7.2"
    assert pick_newest(["4.8-beta1"], "godot") is None


def test_what_is_supported_and_what_is_new_are_two_answers():
    blender, unity = {"min": "4.2", "tested": "5.2", "note": "n"}, {"min": "2022.3", "tested": "6000.3"}
    for kind, spec, installed, state in (
        ("blender", blender, "4.1.0", "below_minimum"), ("blender", blender, "4.5.17", "older_than_tested"),
        ("blender", blender, "5.2.0", "tested"), ("blender", blender, "5.2.99", "tested"),
        ("blender", blender, "5.3.1", "newer_than_tested"), ("blender", blender, None, "unknown"),
        ("unity", unity, "2022.3.62f3", "older_than_tested"), ("unity", unity, "6000.3.27f1", "tested"),
        ("unity", unity, "6000.7.0f1", "newer_than_tested"),
    ):
        assert support_summary(spec, installed, kind)["state"] == state, (kind, installed)

    check = {"status": "ok", "latest": {"version": "5.3.1"}, "tested": {"version": "5.2.5"}}
    for kind, installed, known, expected in (
        ("blender", "4.5.17", check, {"state": "update_available", "recommendedChannel": "tested", "newerExists": True}),
        ("blender", "5.2.2", check, {"updateAvailable": True, "recommendedChannel": "tested"}),
        ("blender", "5.2.5", check, {"updateAvailable": True, "recommendedChannel": "latest"}),  # nothing newer in the tested series
        ("blender", "5.3.1", check, {"state": "up_to_date", "newerExists": False}),
        ("blender", None, check, {"state": "not_installed"}),
        ("blender", "garbage", check, {"state": "unknown"}),
        ("blender", "5.2.2", {"status": "unknown"}, {"state": "unknown"}),
        ("unreal", "5.8.3", {"status": "manual"}, {"state": "manual"}),
    ):
        answer = eu.compare_installed(kind, installed, known)
        assert {key: answer[key] for key in expected} == expected, (kind, installed)


# --------------------------------------------------------------------------- installed version probing + discovery per OS

HUB = "Unity/Hub/Editor/"
MAC_UNITY = "Applications/Unity/Hub/Editor/custom-name/Unity.app/Contents/"


def _build(major: int, minor: int, patch: int) -> str:
    return json.dumps({"MajorVersion": major, "MinorVersion": minor, "PatchVersion": patch, "Changelist": 1})


@pytest.mark.parametrize("host, kind, found, version, support, files", [
    ("linux", "blender", ".local/share/flatpak/exports/bin/org.blender.Blender", "4.5.1", "older_than_tested",
     {".local/share/flatpak/exports/bin/org.blender.Blender": "Blender 4.5.1"}),
    ("linux", "unreal", "UE_5.8/Engine/Binaries/Linux/UnrealEditor-Cmd", "5.8.3", "tested",
     {"UE_5.8/Engine/Binaries/Linux/UnrealEditor-Cmd": "", "UE_5.8/Engine/Build/Build.version": _build(5, 8, 3)}),
    ("linux", "unreal", "UE_5.10/Engine/Binaries/Linux/UnrealEditor-Cmd", "5.10.1", "newer_than_tested",
     {"UE_5.9/Engine/Binaries/Linux/UnrealEditor-Cmd": "", "UE_5.10/Engine/Binaries/Linux/UnrealEditor-Cmd": "",
      "UE_5.10/Engine/Build/Build.version": _build(5, 10, 1)}),
    ("linux", "unity", HUB + "6000.3.27f1/Editor/Unity", "6000.3.27f1", "tested",
     {HUB + f"{v}/Editor/Unity": "" for v in ("2022.3.62f3", "6000.0.9f1", "6000.3.27f1")}),
    ("linux", "unity", "elsewhere/6000.0.5f1/Editor/Unity", "6000.0.5f1", "older_than_tested",
     {"elsewhere/6000.0.5f1/Editor/Unity": "", ".config/UnityHub/editors.json":
         '{"6000.0.5f1": {"version": "6000.0.5f1", "location": ["HOME/elsewhere/6000.0.5f1/Editor/Unity"]}}'}),
    ("macos", "blender", "Applications/Blender.app/Contents/MacOS/Blender", "5.2.5", "tested",
     {"Applications/Blender.app/Contents/MacOS/Blender": "Blender 5.2.5"}),
    ("macos", "unity", MAC_UNITY + "MacOS/Unity", "6000.0.23f1", "older_than_tested",
     {MAC_UNITY + "MacOS/Unity": "", MAC_UNITY + "Info.plist": plistlib.dumps({"CFBundleVersion": "6000.0.23f1"})}),
], ids=["flatpak", "unreal", "unreal-5.10-over-5.9", "unity-newest", "unity-registered-elsewhere", "mac-app", "mac-unity-plist"])
def test_an_installed_editor_is_found_with_its_version(store, tmp_path, monkeypatch, host, kind, found, version, support, files):
    home = tmp_path / "home"
    monkeypatch.setattr(editors, "_host_os", lambda: host)
    for name, content in files.items():
        _file(home / name, content.replace("HOME", home.as_posix()) if isinstance(content, str) else content)
    info = editors.discover_editor(kind, store, probe_version=True)
    assert Path(info["path"]) == (home / found).resolve() and info["source"] == "scan"
    assert (info["versionNumber"], info["supported"]["state"]) == (version, support)


def test_an_app_bundle_picked_in_a_file_dialog_is_the_program_inside(tmp_path):
    program = _file(tmp_path / "Blender.app" / "Contents" / "MacOS" / "Blender")
    assert editors._resolve_candidate(tmp_path / "Blender.app", editors.EDITOR_SPECS["blender"]["exeNames"]) == program.resolve()


@pytest.mark.parametrize("kind, name, prints, version", [
    ("blender", "blender", "Blender 5.2.2 LTS\n\tbuild date: x", "5.2.2"),
    ("godot", "godot", "4.7.2.stable.official.0a1b2c3", "4.7.2"),
    ("godot", "Godot_v4.6.1-stable_win64.exe", "", "4.6.1"),  # a silent build is told by its file name
    ("blender", "blender", "", None),
])
def test_the_version_comes_from_the_program(store, tmp_path, kind, name, prints, version):
    editors.save_editor_override(store, kind, str(_file(tmp_path / "own" / name, prints)))
    info = editors.list_editors(store)[kind]
    assert info["available"] is True and info["versionNumber"] == version
    assert version or info["supported"]["state"] == "unknown"


def test_a_program_that_hangs_is_given_up_on(monkeypatch):
    assert "Python" in run_version_probe([sys.executable, "--version"])
    monkeypatch.setattr(editors, "PROBE_TIMEOUT_SECONDS", 0.3)
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run_version_probe([sys.executable, "-c", "import time; time.sleep(30)"])
    assert time.monotonic() - started < 5


@pytest.mark.parametrize("kind, prints", [("blender", "Blender 5.2.5"), ("godot", "4.7.2.stable.official.0a1b2c3")])
def test_a_version_nobody_answered_for_is_asked_again(store, tmp_path, monkeypatch, kind, prints):
    """A busy computer lets a program start slowly once; that says nothing about its version."""
    answers = [subprocess.TimeoutExpired(kind, 1), prints]

    def probe(args):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    editors.save_editor_override(store, kind, str(_file(tmp_path / "own" / kind)))
    monkeypatch.setattr(editors, "_run_version_probe", probe)
    monkeypatch.setattr(editors, "_VERSION_CACHE", {})
    found = [editors.discover_editor(kind, store, probe_version=True)["versionNumber"] for _ in range(3)]
    assert found == [None, *[prints.split()[-1].split(".stable")[0]] * 2] and not answers, "and what was answered is kept"


def test_managed_install_is_discovered_last_and_flagged(store, tmp_path, monkeypatch):
    exe = _file(editors.managed_root(store) / "blender" / "5.2.5" / "blender", "Blender 5.2.5")
    info = editors.discover_editor("blender", store, probe_version=True)
    assert (info["source"], info["managed"], Path(info["path"])) == ("managed", True, exe.resolve())
    own = _file(tmp_path / "bin" / ("blender.exe" if os.name == "nt" else "blender"), "Blender 4.5.17 LTS")
    monkeypatch.setenv("PATH", str(own.parent))
    again = editors.discover_editor("blender", store, probe_version=True)
    assert (again["source"], again["managed"]) == ("path", False)


# --------------------------------------------------------------------------- latest-version sources (mocked network)

BLENDER_INDEX = '<a href="../">../</a><a href="Blender4.5/">x</a><a href="Blender5.1/">x</a><a href="Blender5.2/">x</a><a href="Blender5.3/">x</a><a href="BlenderBenchmark/">x</a>'


def _blender_listing(*versions: str) -> str:
    rows = []
    for v in versions:
        rows += [f'<a href="blender-{v}-linux-x64.tar.xz">f</a>', f'<a href="blender-{v}-windows-x64.zip">f</a>', f'<a href="blender-{v}.sha256">s</a>']
    return "".join(rows)


def _fake_http(routes: dict[str, object], calls: list[str] | None = None):
    def fake(url, **kw):
        if calls is not None:
            calls.append(url)
        for prefix, payload in routes.items():
            if url.startswith(prefix):
                if isinstance(payload, Exception):
                    raise payload
                if callable(payload):
                    payload = payload(url)
                return payload if isinstance(payload, bytes) else (payload.encode() if isinstance(payload, str) else json.dumps(payload).encode())
        raise eu.FetchError("no route " + url)
    return fake


def test_blender_latest_and_tested_come_from_the_release_index(monkeypatch):
    def latest(newest: str, tested: str) -> tuple:
        monkeypatch.setattr(eu, "_http_get", _fake_http({
            eu.BLENDER_RELEASE_INDEX + "Blender5.3/": newest, eu.BLENDER_RELEASE_INDEX + "Blender5.2/": tested,
            eu.BLENDER_RELEASE_INDEX: BLENDER_INDEX}))
        out = eu.fetch_blender_latest()
        return out["latest"]["version"], out["tested"]["version"]

    tested = _blender_listing("5.2.4", "5.2.5")
    assert latest(_blender_listing("5.3.0", "5.3.1", "5.3.10"), tested) == ("5.3.10", "5.2.5")
    assert latest("", tested) == ("5.2.5", "5.2.5")  # the folder of a series that is not out yet


def _release(tag, *, pre=False, draft=False):
    return {"tag_name": tag, "prerelease": pre, "draft": draft, "published_at": "2026-01-01T00:00:00Z", "html_url": "https://github.com/x/" + tag}


def test_godot_latest_is_the_highest_stable_4x_release(monkeypatch):
    releases = [
        _release("3.6.3-stable"),  # newest by date but not the product line (GitHub /latest would return this)
        _release("4.9-beta1", pre=True),
        _release("4.8-rc1", pre=True),
        _release("4.8-stable", draft=True),
        _release("4.7.2-stable"),
        _release("4.7-stable"),
        _release("4.6.3-stable"),
    ]
    monkeypatch.setattr(eu, "_http_get", _fake_http({eu.GODOT_RELEASES_API: releases}))
    out = eu.fetch_godot_latest()
    assert out["latest"]["version"] == "4.7.2" and out["latest"]["tag"] == "4.7.2-stable"
    assert out["tested"]["version"] == "4.7.2"
    monkeypatch.setattr(eu, "_http_get", _fake_http({eu.GODOT_RELEASES_API: releases + [_release("4.8-stable")]}))
    out = eu.fetch_godot_latest()
    assert out["latest"]["version"] == "4.8" and out["tested"]["version"] == "4.7.2"
    limited = {"message": "API rate limit exceeded"}  # an object where the list of releases should be
    monkeypatch.setattr(eu, "_http_get", _fake_http({eu.GODOT_RELEASES_API: limited}))
    with pytest.raises(eu.FetchError):
        eu.fetch_godot_latest()


def _unity_rel(version, rev, date="2026-01-01T00:00:00Z"):
    return {"version": version, "releaseDate": date, "shortRevision": rev, "stream": "LTS", "unityHubDeepLink": f"unityhub://{version}/{rev}"}


def test_unity_latest_is_the_highest_version_with_a_checked_hub_link(monkeypatch):
    # 6000.0.85f2 was published later than 6000.3.28f1: date order must not decide
    recent = {"results": [_unity_rel("6000.0.85f2", "aaaaaaaaaaaa"), _unity_rel("6000.7.0f1", "ea2b73bb28cf"), _unity_rel("6000.3.30f1", "2fdaaa454674")]}
    in_series = {"results": [_unity_rel("6000.3.27f1", "bbbbbbbbbbbb"), _unity_rel("6000.3.30f1", "2fdaaa454674"), _unity_rel("6000.3.27f2", "cccccccccccc")]}
    monkeypatch.setattr(eu, "_http_get", _fake_http({
        eu.UNITY_RELEASE_API: lambda url: in_series if "version=6000.3" in url else recent,
    }))
    out = eu.fetch_unity_latest()
    assert out["latest"]["version"] == "6000.7.0f1"
    assert out["latest"]["hubUrl"] == "unityhub://6000.7.0f1/ea2b73bb28cf"
    assert out["tested"]["version"] == "6000.3.30f1"

    bad = {"results": [{"version": "evil; rm -rf", "shortRevision": "zz"}, _unity_rel("6000.3.1f1", "not-a-hash!")]}
    monkeypatch.setattr(eu, "_http_get", _fake_http({eu.UNITY_RELEASE_API: bad}))
    out = eu.fetch_unity_latest()
    assert out["latest"]["version"] == "6000.3.1f1" and "hubUrl" not in out["latest"]


def test_unreal_is_reported_as_manual_never_a_guessed_number(store, monkeypatch):
    monkeypatch.setattr(eu, "_http_get", _network_forbidden)
    rec = eu.check_latest(store, ["unreal"], force=True)["unreal"]
    assert rec["status"] == "manual" and rec["latest"] is None and "Epic Games Launcher" in rec["note"]


# --------------------------------------------------------------------------- cache / offline behaviour

def _install_fetchers(monkeypatch, counter: dict[str, int], *, fail: bool = False):
    def make(kind):
        def fetch():
            counter[kind] = counter.get(kind, 0) + 1
            if fail:
                raise eu.FetchError("网络不可用（test）")
            return {"source": "test", "latest": {"version": "5.3.1"}, "tested": {"version": "5.2.5"}}
        return fetch
    monkeypatch.setattr(eu, "_FETCHERS", {k: make(k) for k in ("blender", "godot", "unity")})


def _expire_cache(store: Store) -> None:
    path = store.root / "editor_latest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for entry in data["entries"].values():
        entry["fetchedAt"] -= eu.LATEST_TTL_SECONDS + 5
    path.write_text(json.dumps(data), encoding="utf-8")


def test_an_answer_is_kept_for_a_while_and_the_button_asks_again(store, monkeypatch):
    calls: dict[str, int] = {}
    _install_fetchers(monkeypatch, calls)
    first = eu.check_latest(store)
    assert first["blender"]["status"] == "ok" and first["blender"]["fromCache"] is False
    second = eu.check_latest(store)
    assert second["blender"]["fromCache"] is True and second["blender"]["stale"] is False
    assert calls == {"blender": 1, "godot": 1, "unity": 1}
    eu.check_latest(store, ["blender"], force=True)
    assert calls == {"blender": 2, "godot": 1, "unity": 1}
    _expire_cache(store)
    eu.check_latest(store)
    assert calls["godot"] == 2


def test_a_check_that_fails_is_unknown_with_a_reason(store, monkeypatch):
    def surprise():
        raise KeyError("surprise")

    _install_fetchers(monkeypatch, {}, fail=True)
    monkeypatch.setattr(eu, "_FETCHERS", {**eu._FETCHERS, "blender": surprise})
    res = eu.check_latest(store, force=True)
    for kind in ("blender", "godot", "unity"):
        assert res[kind]["status"] == "unknown" and res[kind]["latest"] is None and res[kind]["error"], kind
    assert "surprise" in res["blender"]["error"] and res["unreal"]["status"] == "manual"
    assert eu.get_update_status(store, check=True)["blender"]["state"] in ("unknown", "not_installed")


def test_offline_with_expired_cache_returns_stale_values_and_backs_off(store, monkeypatch):
    calls: dict[str, int] = {}
    _install_fetchers(monkeypatch, calls)
    eu.check_latest(store)
    _expire_cache(store)
    _install_fetchers(monkeypatch, calls, fail=True)
    res = eu.check_latest(store)
    assert res["blender"]["latest"]["version"] == "5.3.1" and res["blender"]["stale"] is True and res["blender"]["error"]
    tries = calls["blender"]
    eu.check_latest(store)  # not again right after a failure
    assert calls["blender"] == tries
    eu.check_latest(store, force=True)  # the button always asks
    assert calls["blender"] == tries + 1


def test_host_allowlist_blocks_foreign_and_plain_http_sources():
    assert eu._host_allowed("https://download.blender.org/release/")
    assert eu._host_allowed("https://release-assets.githubusercontent.com/x")
    assert eu._host_allowed("https://services.api.unity.com/unity/editor/release/v1/releases")
    assert not eu._host_allowed("http://download.blender.org/release/")
    assert not eu._host_allowed("https://download.blender.org.evil.example/release/")
    assert not eu._host_allowed("https://evilblender.org/")
    with pytest.raises(eu.FetchError):
        eu._http_get("https://example.com/x")


# --------------------------------------------------------------------------- archive selection per OS / arch

def test_the_official_archive_for_every_system():
    for system, arch, name in (("linux", "x64", "blender-5.2.5-linux-x64.tar.xz"), ("windows", "x64", "blender-5.2.5-windows-x64.zip"),
                               ("windows", "arm64", "blender-5.2.5-windows-arm64.zip"), ("macos", "arm64", "blender-5.2.5-macos-arm64.dmg"),
                               ("linux", "arm64", None)):  # no official Linux arm64 build
        assert eu.blender_asset_name("5.2.5", system, arch) == name, (system, arch)
    for system, arch, names in (("linux", "x64", ["linux.x86_64.zip"]), ("windows", "x64", ["win64.exe.zip"]), ("freebsd", "x64", []),
                                ("macos", "arm64", ["macos.arm64.zip", "macos.universal.zip"]), ("macos", "x64", ["macos.x86_64.zip", "macos.universal.zip"])):
        assert eu.godot_asset_candidates("4.8", system, arch) == [f"Godot_v4.8-stable_{name}" for name in names], (system, arch)


def test_describe_action_is_honest_per_app(monkeypatch):
    monkeypatch.setattr(eu, "host_platform", lambda: ("linux", "x64"))
    assert eu.describe_action("blender")["type"] == "managed_install"
    assert eu.describe_action("godot")["type"] == "managed_install"
    assert eu.describe_action("unity")["type"] == "open_hub"
    assert eu.describe_action("unreal")["type"] == "open_page"  # no Epic launcher on Linux
    monkeypatch.setattr(eu, "host_platform", lambda: ("linux", "arm64"))
    assert eu.describe_action("blender")["type"] == "open_page"
    monkeypatch.setattr(eu, "host_platform", lambda: ("windows", "x64"))
    assert eu.describe_action("unreal")["type"] == "open_launcher"


def test_an_install_needs_a_checksum_from_upstream(monkeypatch):
    blender, godot = "blender-5.2.5-linux-x64.tar.xz", "Godot_v4.8-stable_linux.x86_64.zip"
    monkeypatch.setattr(eu, "_http_get", _fake_http({
        eu.BLENDER_RELEASE_INDEX + "Blender5.2/blender-5.2.5.sha256": f"{'AB' * 32} *dir/{blender}\nnot a checksum line\n",
        eu.GODOT_DOWNLOAD_BASE + "4.8-stable/SHA512-SUMS.txt": f"{'b' * 128}  {godot}\n",
    }))
    for kind, version, url, algo, checksum in (
        ("blender", "5.2.5", eu.BLENDER_RELEASE_INDEX + "Blender5.2/" + blender, "sha256", "ab" * 32),
        ("godot", "4.8", eu.GODOT_DOWNLOAD_BASE + "4.8-stable/" + godot, "sha512", "b" * 128),
    ):
        plan = eu.plan_install(kind, version, "linux", "x64")
        assert (plan["url"], plan["algo"], plan["checksum"]) == (url, algo, checksum)

    def refused(kind: str, version: str, system: str, arch: str) -> int:
        with pytest.raises(Problem) as err:
            eu.plan_install(kind, version, system, arch)
        return err.value.status

    assert refused("blender", "5.2.5", "windows", "x64") == 404  # not in the checksum list
    refused("blender", "5.2.5", "linux", "arm64")
    refused("unity", "6000.3.1f1", "linux", "x64")
    monkeypatch.setattr(eu, "_http_get", _fake_http({}))
    assert refused("blender", "5.2.5", "linux", "x64") == 502


# --------------------------------------------------------------------------- extraction safety

FILE, LINK, PIPE = tarfile.REGTYPE, tarfile.SYMTYPE, tarfile.FIFOTYPE


def _archive(path: Path, entries: list[tuple]) -> Path:
    """An archive of (name, content or link target, type, mode) rows; the file name says which kind."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "w") as zf:
            for name, content, kind, mode in entries:
                info = zipfile.ZipInfo(name)
                info.external_attr = ((stat.S_IFLNK if kind == LINK else stat.S_IFREG) | mode) << 16
                zf.writestr(info, content)
        return path
    with tarfile.open(path, "w:xz") as tf:
        for name, content, kind, mode in entries:
            info = tarfile.TarInfo(name)
            info.type, info.mode = kind, mode
            info.linkname = content if kind == LINK else ""
            info.size = len(content) if kind == FILE else 0
            tf.addfile(info, io.BytesIO(content if kind == FILE else b""))
    return path


def _extract(archive: Path, cancel: threading.Event | None = None) -> Path:
    unpack = eu.extract_zip if archive.suffix == ".zip" else eu.extract_tar
    unpack(archive, archive.parent / "out", lambda _done: None, cancel or threading.Event())
    return archive.parent / "out"


def test_an_archive_that_reaches_outside_or_does_not_fit_on_the_disk_is_refused(tmp_path, monkeypatch, subtests):
    monkeypatch.setattr(shutil, "disk_usage", lambda _folder: SimpleNamespace(free=1000))
    for i, (archive, name, content, kind) in enumerate([
        *[("a.zip", name, b"x", FILE) for name in ("../escape.txt", "a/../../escape.txt", "/abs/escape.txt", "C:/escape.txt", "..\\escape.txt")],
        *[("a.tar.xz", name, b"x", FILE) for name in ("../escape.txt", "/etc/escape.txt")],
        ("a.zip", "link", "../../etc/passwd", LINK), ("a.tar.xz", "link", "../../outside", LINK), ("a.tar.xz", "pipe", b"", PIPE),
        ("a.zip", "big", b"x" * 5000, FILE), ("a.tar.xz", "big", b"x" * 5000, FILE),
    ]):
        folder = tmp_path / str(i)
        folder.mkdir()
        with subtests.test(archive=archive, name=name, kind=kind):
            with pytest.raises(Problem):
                _extract(_archive(folder / archive, [(name, content, kind, 0o644)]))
            assert not (folder / "escape.txt").exists()


@pytest.mark.skipif(os.name == "nt", reason="Windows has no executable bit, and links need a special right there")
@pytest.mark.parametrize("archive", ["a.zip", "a.tar.xz"])
def test_links_inside_and_the_executable_bit_survive(tmp_path, archive):
    out = _extract(_archive(tmp_path / archive, [
        ("tool/run", b"#!/bin/sh\n", FILE, 0o755), ("tool/data", b"hello", FILE, 0o644), ("tool/alias", "data", LINK, 0o777)]))
    assert os.access(out / "tool" / "run", os.X_OK) and not os.access(out / "tool" / "data", os.X_OK)
    assert (out / "tool" / "alias").read_text() == "hello"


def test_cancel_during_extraction(tmp_path):
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        _extract(_archive(tmp_path / "a.zip", [("a", b"1", FILE, 0o644)]), cancel)


def test_safe_rmtree_refuses_anything_outside_the_managed_root(tmp_path):
    root = tmp_path / "core" / "editors"
    inside = root / ".staging" / "x"
    inside.mkdir(parents=True)
    users_install = tmp_path / "Blender Foundation" / "Blender 5.2"
    users_install.mkdir(parents=True)
    (users_install / "blender.exe").write_bytes(b"MZ")
    with pytest.raises(RuntimeError):
        eu._safe_rmtree(root, users_install)
    with pytest.raises(RuntimeError):
        eu._safe_rmtree(root, root)
    with pytest.raises(RuntimeError):
        eu._safe_rmtree(root, root / ".." / "Blender Foundation")
    eu._safe_rmtree(root, inside)
    assert not inside.exists() and (users_install / "blender.exe").exists()


# --------------------------------------------------------------------------- download (resume) + managed install end-to-end

class _FakeResponse:
    def __init__(self, body: bytes, status: int = 200, headers: dict[str, str] | None = None):
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body)), **(headers or {})}

    def read(self, n=-1):
        return self._buf.read(n)

    def geturl(self):
        return "https://github.com/x"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def close(self):
        pass


def _server(payload: bytes, seen: list | None = None, *, supports_range: bool = True):
    def open_stream(url, headers=None, timeout=0):
        headers = headers or {}
        if seen is not None:
            seen.append(dict(headers))
        rng = headers.get("Range")
        if rng and supports_range:
            start = int(rng.split("=")[1].split("-")[0])
            return _FakeResponse(payload[start:], 206, {"Content-Range": f"bytes {start}-{len(payload) - 1}/{len(payload)}"})
        return _FakeResponse(payload)
    return open_stream


def _download(folder: Path) -> bytes:
    return eu.download_file("https://github.com/x/f.zip", folder / "f.zip", lambda _done, _total: None, threading.Event()).read_bytes()


def test_a_download_goes_on_where_it_stopped_and_starts_over_when_the_server_cannot(tmp_path, monkeypatch):
    payload, part, seen = os.urandom(300_000), tmp_path / "f.zip.part", []
    part.write_bytes(payload[:100_000])
    monkeypatch.setattr(eu, "_open_stream", _server(payload, seen))
    assert _download(tmp_path) == payload and not part.exists()
    assert seen[0]["Range"] == "bytes=100000-"
    (tmp_path / "f.zip").unlink()
    part.write_bytes(b"stale-garbage")
    monkeypatch.setattr(eu, "_open_stream", _server(payload, supports_range=False))
    assert _download(tmp_path) == payload


def test_truncated_download_keeps_part_file_for_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(eu, "_open_stream", lambda *a, **k: _FakeResponse(b"x" * 400, headers={"Content-Length": "1000"}))
    with pytest.raises(eu.FetchError):
        _download(tmp_path)
    assert (tmp_path / "f.zip.part").exists() and not (tmp_path / "f.zip").exists()


def test_download_refuses_when_disk_is_too_small(tmp_path, monkeypatch):
    monkeypatch.setattr(eu.shutil, "disk_usage", lambda _p: SimpleNamespace(free=1000))
    monkeypatch.setattr(eu, "_open_stream", _server(b"x" * 10_000))
    with pytest.raises(Problem) as exc:
        _download(tmp_path)
    assert exc.value.status == 507


@pytest.fixture()
def godot(store, tmp_path, monkeypatch):
    """`godot(version)` puts that version on the fake release server; `godot.install(version)` runs its installation."""
    monkeypatch.setattr(eu, "host_platform", lambda: ("linux", "x64"))

    def publish(version: str, digest: str | None = None) -> bytes:
        name = f"Godot_v{version}-stable_linux.x86_64"
        archive = _archive(tmp_path / f"{name}.zip", [(name, f"{version}.stable.official.abc\n".encode(), FILE, 0o755)]).read_bytes()
        monkeypatch.setattr(eu, "_http_get", _fake_http({eu.GODOT_DOWNLOAD_BASE: f"{digest or hashlib.sha512(archive).hexdigest()}  {name}.zip\n"}))
        monkeypatch.setattr(eu, "_open_stream", _server(archive))
        return archive

    def wait(job_id: str, asked=eu.get_job) -> dict:
        end = time.monotonic() + 20
        while (job := asked(job_id))["state"] not in ("done", "error", "cancelled"):
            assert time.monotonic() < end, job
            time.sleep(0.05)
        return job

    publish.wait = wait
    publish.install = lambda version: wait(eu.start_install(store, "godot", version=version)["id"])
    publish.folder = editors.managed_root(store) / "godot"
    return publish


def test_an_editor_is_installed_next_to_the_users_own(store, client, godot, tmp_path, monkeypatch):
    godot("4.8")
    own = _file(tmp_path / "mine" / "godot", "4.2.1.stable.official.zzz")
    editors.save_editor_override(store, "godot", str(own))
    monkeypatch.setattr(eu, "_FETCHERS", {"godot": lambda: {"source": "t", "latest": {"version": "4.8"}, "tested": {"version": "4.8"}}})
    started = client.post("/production/editors/update", json={"editor": "godot", "channel": "latest"}).json()
    assert started["kind"] == "job"
    done = godot.wait(started["job"]["id"], lambda job: client.get(f"/production/editors/update/jobs/{job}").json()["job"])
    assert done["state"] == "done", done

    exe = godot.folder / "4.8" / "Godot_v4.8-stable_linux.x86_64"
    assert os.access(exe, os.X_OK) and Path(done["path"]) == exe.resolve()
    assert editors.load_saved_editors(store)["godot"] == str(exe.resolve())
    shown = client.get("/production/editors/updates").json()["editors"]["godot"]
    assert shown["managed"] is True and shown["versionNumber"] == "4.8"
    assert own.read_text() == "4.2.1.stable.official.zzz"
    managed = json.loads((editors.managed_root(store) / "managed.json").read_text(encoding="utf-8"))
    assert managed["godot"]["4.8"]["previousSavedPath"] == str(own.resolve())
    assert not list((editors.managed_root(store) / ".staging").glob("*")) and eu._active_job_id("godot") is None


def test_install_rejects_checksum_mismatch_and_installs_nothing(store, godot):
    godot("4.8", digest="0" * 128)
    done = godot.install("4.8")
    assert done["state"] == "error" and "校验" in done["error"]
    assert not godot.folder.exists() and not list((editors.managed_root(store) / ".downloads").glob("*.zip"))
    assert "godot" not in editors.load_saved_editors(store)


def test_install_never_overwrites_an_existing_managed_version(godot):
    godot("4.8")
    exe = _file(godot.folder / "4.8" / "Godot_v4.8-stable_linux.x86_64", "4.8.stable.official.keepme")
    assert godot.install("4.8")["state"] == "done" and "keepme" in exe.read_text()
    godot("4.9")
    broken = _file(godot.folder / "4.9" / "junk.txt", "partial")
    assert godot.install("4.9")["state"] == "error" and broken.read_text() == "partial"


def test_only_one_install_per_editor_and_cancel(store, godot, monkeypatch):
    archive, gate = godot("4.8"), threading.Event()

    def slow(*_args, **_options):
        resp = _FakeResponse(archive)
        read = resp.read
        resp.read = lambda n=-1: read(n) if gate.wait(5) else b""
        return resp

    monkeypatch.setattr(eu, "_open_stream", slow)
    job = eu.start_install(store, "godot", version="4.8")
    with pytest.raises(Problem) as dup:
        eu.start_install(store, "godot", version="4.8")
    assert dup.value.status == 409
    eu.cancel_job(job["id"])
    gate.set()
    assert godot.wait(job["id"])["state"] == "cancelled" and not (godot.folder / "4.8").exists()


def test_a_damaged_list_of_installs_is_kept_aside_and_the_new_one_recorded(store, tmp_path):
    path = _file(editors.managed_root(store) / "managed.json", "{broken")
    with pytest.raises(Problem) as err:
        eu._managed_editors(path)
    assert err.value.status == 500
    eu._record_managed(store, "blender", "4.5", tmp_path / "blender", None)
    assert "4.5" in eu._managed_editors(path)["blender"] and len(list(path.parent.glob("managed.json.damaged-*"))) == 1


def test_an_install_the_app_cannot_do_is_refused(store, monkeypatch):
    for kind, options in (("unity", {}), ("unreal", {}), ("maya", {}), ("godot", {"channel": "nightly"}), ("godot", {"version": "not-a-version"})):
        with pytest.raises(Problem):
            eu.start_install(store, kind, **{"version": "4.8", **options})
    _install_fetchers(monkeypatch, {}, fail=True)
    with pytest.raises(Problem) as exc:
        eu.start_install(store, "blender")  # no version is known while offline
    assert exc.value.status == 503


# --------------------------------------------------------------------------- Unity / Unreal: open vendor tools, never silent

@pytest.fixture()
def opened(monkeypatch) -> list[str]:
    urls: list[str] = []
    monkeypatch.setattr(eu, "_open_external", lambda url: urls.append(url) or True)
    return urls


def test_unity_is_updated_through_its_hub_or_the_download_page(store, opened, monkeypatch):
    def update(channel: str, latest: str = "unityhub://6000.7.0f1/ea2b73bb28cf") -> dict:
        monkeypatch.setattr(eu, "_FETCHERS", {"unity": lambda: {
            "source": "t", "latest": {"version": "6000.7.0f1", "hubUrl": latest},
            "tested": {"version": "6000.3.30f1", "hubUrl": "unityhub://6000.3.30f1/2fdaaa454674"}}})
        opened.clear()
        eu.check_latest(store, ["unity"], force=True)
        res = eu.start_update(store, "unity", channel)
        assert res["kind"] == "opened"
        return res["result"]

    assert update("tested")["opened"] is True and opened == ["unityhub://6000.3.30f1/2fdaaa454674"]
    update("latest")
    assert opened == ["unityhub://6000.7.0f1/ea2b73bb28cf"]
    update("latest", latest="unityhub://x/../../evil")  # a link from the feed is checked before it is opened
    assert opened == ["https://unity.com/download"]
    monkeypatch.setattr(eu, "_open_external", lambda url: opened.append(url) or url.startswith("https://"))  # no Hub here
    res = update("latest")
    assert (res["type"], res["url"], opened[-1]) == ("open_page", "https://unity.com/download", "https://unity.com/download")


def test_unreal_update_opens_launcher_on_windows_and_page_on_linux(store, opened, monkeypatch):
    for host, kind, url in (("windows", "open_launcher", "com.epicgames.launcher://"),
                            ("linux", "open_page", "https://www.unrealengine.com/download")):
        monkeypatch.setattr(editors, "_host_os", lambda: host)
        opened.clear()
        assert eu.start_update(store, "unreal")["result"]["type"] == kind and opened == [url]


def test_open_external_only_allows_known_schemes(monkeypatch):
    launched: list = []
    monkeypatch.setattr(eu.subprocess, "Popen", lambda *a, **k: launched.append(a))
    assert eu._open_external("file:///etc/passwd") is False
    assert eu._open_external("javascript:alert(1)") is False
    assert eu._open_external("http://unity.com/download") is False
    assert launched == []


# --------------------------------------------------------------------------- HTTP endpoints + MCP

def test_http_status_is_cache_only_and_check_is_offline_safe(client, monkeypatch):
    monkeypatch.setattr(eu, "_http_get", _network_forbidden)
    monkeypatch.setattr(eu, "_open_stream", _network_forbidden)
    data = client.get("/production/editors/updates").json()["editors"]
    assert set(data) == {"blender", "godot", "unity", "unreal"}
    assert data["blender"]["check"]["status"] == "unknown" and data["unreal"]["check"]["status"] == "manual"
    assert data["blender"]["check"]["note"] == "尚未检查"
    assert data["blender"]["supported"]["tested"] == "5.2" and data["godot"]["action"]["type"] in ("managed_install", "open_page")

    def offline(url, **kw):
        raise eu.FetchError("网络不可用")

    monkeypatch.setattr(eu, "_http_get", offline)
    check = client.post("/production/editors/updates/check", json={"refresh": True}).json()["editors"]["blender"]["check"]
    assert check["status"] == "unknown" and check["error"]
    malformed = client.post("/production/editors/updates/check", content=b"{malformed", headers={"Content-Type": "application/json"})
    assert malformed.status_code == 422


def test_http_check_returns_versions_and_update_state(client, tmp_path, monkeypatch):
    _install_fetchers(monkeypatch, {})
    own = _file(tmp_path / "bin" / "blender", "Blender 4.5.17 LTS")
    assert client.post("/production/editors/config", json={"editor": "blender", "path": str(own)}).status_code == 200
    shown = client.post("/production/editors/updates/check", json={"refresh": True, "editors": ["blender"]}).json()["editors"]
    assert list(shown) == ["blender"]
    blender = shown["blender"]
    assert blender["check"]["latest"]["version"] == "5.3.1"
    assert (blender["state"], blender["recommendedChannel"], blender["supported"]["state"]) == ("update_available", "tested", "older_than_tested")


def test_http_update_validation_and_jobs(client, opened):
    for body in ({"editor": "maya"}, {}):
        assert client.post("/production/editors/update", json=body).status_code == 422
    jobs = "/production/editors/update/jobs/"
    assert client.get(jobs + "0123456789abcdef").status_code == client.get(jobs + "not-hex").status_code == 404
    assert client.post(jobs + "0123456789abcdef/cancel").status_code == 404
    assert client.get("/production/editors/updates", headers={"Authorization": ""}).status_code in (401, 403)
    assert client.post("/production/editors/update", json={"editor": "unreal"}).json()["kind"] == "opened" and opened


def test_mcp_editor_updates_action_is_read_only_status(store, monkeypatch):
    _install_fetchers(monkeypatch, {})
    server = create_compact_mcp(store)
    res = asyncio.run(server.call_tool("studio_info", {"action": "editor_updates"}))
    payload = json.loads((res[0] if isinstance(res, tuple) else res)[0].text)
    assert payload["ok"] is True
    assert payload["data"]["editors"]["blender"]["check"]["latest"]["version"] == "5.3.1"
    assert payload["data"]["editors"]["unreal"]["check"]["status"] == "manual"
    actions = server._tool_manager.get_tool("studio_info").parameters["properties"]["action"]["enum"]
    assert "editor_updates" in actions and not any("install" in a for a in actions)
