"""Editor version detection, latest-version checks (mocked network), archive selection and managed-install safety."""
import asyncio
import hashlib
import io
import json
import os
import stat
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon import editor_updates as eu
from core_daemon import editors
from core_daemon.api import create_app
from core_daemon.editor_versions import (
    compare_versions,
    normalize_version,
    parse_version,
    pick_newest,
    series_of,
    support_summary,
)
from core_daemon.store import Problem, Store
from core_daemon.workflow.types import Cancelled

posix_only = pytest.mark.skipif(os.name == "nt", reason="uses shell-script fake editors")


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch):
    for kind in ("BLENDER", "GODOT", "UNITY", "UNREAL"):
        monkeypatch.delenv(f"ASSET_STUDIO_{kind}", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    (tmp_path / "home").mkdir()
    eu._FAIL_UNTIL.clear()
    editors._VERSION_CACHE.clear()
    yield
    eu._FAIL_UNTIL.clear()
    with eu._JOBS_LOCK:
        eu._JOBS.clear()
        eu._ACTIVE_JOB.clear()


def _network_forbidden(*args, **kwargs):
    raise AssertionError("network must not be touched")


# --------------------------------------------------------------------------- version parsing / comparison

def test_parse_and_normalize_versions_across_editors():
    assert normalize_version("4.5.17 LTS", "blender") == "4.5.17"
    assert normalize_version("5.2", "blender") == "5.2"
    assert normalize_version("4.7.2.stable.official.0123abcd", "godot") == "4.7.2"
    assert normalize_version("4.8.stable.official.deadbeef", "godot") == "4.8"
    assert normalize_version("4.8.beta1.official.deadbeef", "godot") == "4.8-beta1"
    assert normalize_version("6000.3.27f1", "unity") == "6000.3.27f1"
    assert normalize_version("2022.3.62f3c1", "unity") == "2022.3.62f3"
    assert normalize_version("5.8.3", "unreal") == "5.8.3"
    assert parse_version("no version here") is None
    assert parse_version(None) is None


def test_version_comparison_handles_stages_and_numeric_order():
    assert compare_versions("5.2.10", "5.2.9", "blender") == 1
    assert compare_versions("5.2", "5.2.0", "blender") == 0
    assert compare_versions("4.8.beta1", "4.8", "godot") == -1  # pre-release sorts before the final
    assert compare_versions("4.8.rc2", "4.8.beta9", "godot") == 1
    assert compare_versions("6000.3.27f2", "6000.3.27f1", "unity") == 1
    assert compare_versions("6000.3.27f1", "6000.3.9f1", "unity") == 1
    assert compare_versions("6000.0.1f1", "2022.3.62f3", "unity") == 1
    assert compare_versions("5.10.0", "5.9.9", "unreal") == 1
    assert compare_versions("garbage", "5.0", "blender") is None
    assert series_of("6000.3.27f1", "unity") == (6000, 3)


def test_pick_newest_ignores_prereleases_and_other_series():
    versions = ["4.7", "4.7.2", "4.8-beta1", "4.7.1", "3.6.3"]
    assert pick_newest(versions, "godot") == "4.7.2"
    assert pick_newest(["4.8", "4.7.2", "4.7.1"], "godot", series=(4, 7)) == "4.7.2"
    assert pick_newest(["4.8-beta1"], "godot") is None


def test_support_summary_separates_range_from_updates():
    spec = {"min": "4.2", "tested": "5.2", "note": "n"}
    assert support_summary(spec, "4.1.0", "blender")["state"] == "below_minimum"
    assert support_summary(spec, "4.5.17", "blender")["state"] == "older_than_tested"
    assert support_summary(spec, "5.2.0", "blender")["state"] == "tested"
    assert support_summary(spec, "5.2.99", "blender")["state"] == "tested"
    assert support_summary(spec, "5.3.1", "blender")["state"] == "newer_than_tested"
    assert support_summary(spec, None, "blender")["state"] == "unknown"
    unity = {"min": "2022.3", "tested": "6000.3"}
    assert support_summary(unity, "2022.3.62f3", "unity")["state"] == "older_than_tested"
    assert support_summary(unity, "6000.3.27f1", "unity")["state"] == "tested"
    assert support_summary(unity, "6000.7.0f1", "unity")["state"] == "newer_than_tested"


def test_every_editor_spec_declares_a_supported_range():
    for kind, spec in editors.EDITOR_SPECS.items():
        assert parse_version(spec["supported"]["tested"], kind) is not None
        assert parse_version(spec["supported"]["min"], kind) is not None
    assert editors.EDITOR_SPECS["blender"]["supported"]["tested"] == "5.2"


# --------------------------------------------------------------------------- installed version probing + discovery per OS

def _script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


@posix_only
def test_blender_and_godot_versions_come_from_dash_dash_version(tmp_path):
    store = Store(tmp_path / "core")
    blender = _script(tmp_path / "b" / "blender", 'echo "Blender 5.2.2 LTS"; echo "\tbuild date: x"')
    godot = _script(tmp_path / "g" / "godot", 'echo "4.7.2.stable.official.0a1b2c3"')
    editors.save_editor_override(store, "blender", str(blender))
    editors.save_editor_override(store, "godot", str(godot))
    info = editors.list_editors(store)
    assert info["blender"]["versionNumber"] == "5.2.2"
    assert info["blender"]["supported"]["state"] == "tested"
    assert info["godot"]["version"] == "4.7.2"
    assert info["godot"]["supported"]["state"] == "tested"


@posix_only
def test_version_probe_has_a_short_timeout_and_never_raises(tmp_path, monkeypatch):
    store = Store(tmp_path / "core")
    hang = _script(tmp_path / "hang" / "blender", "sleep 30")
    monkeypatch.setattr(editors, "PROBE_TIMEOUT_SECONDS", 0.3)
    editors.save_editor_override(store, "blender", str(hang))
    t0 = time.time()
    info = editors.discover_editor("blender", store, probe_version=True)
    assert time.time() - t0 < 5
    assert info["available"] is True and info["version"] is None
    assert info["supported"]["state"] == "unknown"


@posix_only
def test_godot_version_falls_back_to_file_name_when_binary_is_silent(tmp_path):
    store = Store(tmp_path / "core")
    silent = _script(tmp_path / "g" / "Godot_v4.6.1-stable_win64.exe", "true")
    editors.save_editor_override(store, "godot", str(silent))
    assert editors.discover_editor("godot", store, probe_version=True)["versionNumber"] == "4.6.1"


@posix_only
def test_unreal_version_from_build_version_file(tmp_path, monkeypatch):
    monkeypatch.setattr(editors, "_host_os", lambda: "linux")
    home = tmp_path / "home"
    exe = _script(home / "UE_5.8" / "Engine" / "Binaries" / "Linux" / "UnrealEditor-Cmd", "exit 0")
    build = home / "UE_5.8" / "Engine" / "Build" / "Build.version"
    build.parent.mkdir(parents=True)
    build.write_text(json.dumps({"MajorVersion": 5, "MinorVersion": 8, "PatchVersion": 3, "Changelist": 1}), encoding="utf-8")
    info = editors.discover_editor("unreal", Store(tmp_path / "core"), probe_version=True)
    assert info["available"] and info["source"] == "scan" and Path(info["path"]) == exe.resolve()
    assert info["versionNumber"] == "5.8.3"
    assert info["supported"]["state"] == "tested"


@posix_only
def test_unity_hub_editors_on_linux_newest_wins_and_version_from_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(editors, "_host_os", lambda: "linux")
    home = tmp_path / "home"
    for ver in ("2022.3.62f3", "6000.0.9f1", "6000.3.27f1"):
        _script(home / "Unity" / "Hub" / "Editor" / ver / "Editor" / "Unity", "exit 0")
    info = editors.discover_editor("unity", Store(tmp_path / "core"), probe_version=True)
    assert info["versionNumber"] == "6000.3.27f1"
    assert info["supported"]["state"] == "tested"


@posix_only
def test_unity_custom_hub_registry_is_honoured(tmp_path, monkeypatch):
    monkeypatch.setattr(editors, "_host_os", lambda: "linux")
    custom = _script(tmp_path / "custom" / "6000.0.5f1" / "Editor" / "Unity", "exit 0")
    hub = tmp_path / "home" / ".config" / "UnityHub"
    hub.mkdir(parents=True)
    (hub / "editors.json").write_text(json.dumps({"6000.0.5f1": {"version": "6000.0.5f1", "location": [str(custom)]}}), encoding="utf-8")
    info = editors.discover_editor("unity", Store(tmp_path / "core"), probe_version=True)
    assert Path(info["path"]) == custom.resolve() and info["versionNumber"] == "6000.0.5f1"


@posix_only
def test_macos_app_bundles_and_unity_plist(tmp_path, monkeypatch):
    import plistlib

    monkeypatch.setattr(editors, "_host_os", lambda: "macos")
    apps = tmp_path / "home" / "Applications"
    blender = _script(apps / "Blender.app" / "Contents" / "MacOS" / "Blender", 'echo "Blender 5.2.5"')
    unity = _script(apps / "Unity" / "Hub" / "Editor" / "custom-name" / "Unity.app" / "Contents" / "MacOS" / "Unity", "exit 0")
    (unity.parent.parent / "Info.plist").write_bytes(plistlib.dumps({"CFBundleVersion": "6000.0.23f1"}))
    store = Store(tmp_path / "core")
    b = editors.discover_editor("blender", store, probe_version=True)
    assert Path(b["path"]) == blender.resolve() and b["versionNumber"] == "5.2.5"
    u = editors.discover_editor("unity", store, probe_version=True)
    assert Path(u["path"]) == unity.resolve() and u["versionNumber"] == "6000.0.23f1"
    # choosing the .app bundle itself in a file dialog resolves to the binary inside
    assert editors._resolve_candidate(apps / "Blender.app", editors.EDITOR_SPECS["blender"]["exeNames"]) == blender.resolve()


@posix_only
def test_linux_flatpak_snap_style_locations_and_opt(tmp_path, monkeypatch):
    monkeypatch.setattr(editors, "_host_os", lambda: "linux")
    shim = _script(tmp_path / "home" / ".local" / "share" / "flatpak" / "exports" / "bin" / "org.blender.Blender", 'echo "Blender 4.5.1"')
    info = editors.discover_editor("blender", Store(tmp_path / "core"), probe_version=True)
    assert Path(info["path"]) == shim.resolve() and info["versionNumber"] == "4.5.1"


@posix_only
def test_managed_install_is_discovered_last_and_flagged(tmp_path, monkeypatch):
    monkeypatch.setattr(editors, "_host_os", lambda: "linux")
    store = Store(tmp_path / "core")
    exe = _script(editors.managed_root(store) / "blender" / "5.2.5" / "blender", 'echo "Blender 5.2.5"')
    info = editors.discover_editor("blender", store, probe_version=True)
    assert info["source"] == "managed" and info["managed"] is True and Path(info["path"]) == exe.resolve()
    # a user's own install found earlier on PATH wins
    own = _script(tmp_path / "bin" / "blender", 'echo "Blender 4.5.17 LTS"')
    monkeypatch.setenv("PATH", str(own.parent))
    again = editors.discover_editor("blender", store, probe_version=True)
    assert again["source"] == "path" and again["managed"] is False


def test_path_version_sort_is_numeric_not_lexical():
    key = editors._path_version_key
    assert key(Path("/x/UE_5.10/Engine")) > key(Path("/x/UE_5.9/Engine"))
    assert key(Path("/Hub/Editor/6000.3.27f1/Editor/Unity")) > key(Path("/Hub/Editor/2022.3.62f3/Editor/Unity"))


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


def test_blender_latest_and_tested_series_from_release_index(monkeypatch):
    monkeypatch.setattr(eu, "_http_get", _fake_http({
        eu.BLENDER_RELEASE_INDEX + "Blender5.3/": _blender_listing("5.3.0", "5.3.1", "5.3.10"),
        eu.BLENDER_RELEASE_INDEX + "Blender5.2/": _blender_listing("5.2.4", "5.2.5"),
        eu.BLENDER_RELEASE_INDEX: BLENDER_INDEX,
    }))
    out = eu.fetch_blender_latest()
    assert out["latest"]["version"] == "5.3.10"
    assert out["tested"]["version"] == "5.2.5"


def test_blender_skips_an_empty_newest_series(monkeypatch):
    monkeypatch.setattr(eu, "_http_get", _fake_http({
        eu.BLENDER_RELEASE_INDEX + "Blender5.3/": "",
        eu.BLENDER_RELEASE_INDEX + "Blender5.2/": _blender_listing("5.2.5"),
        eu.BLENDER_RELEASE_INDEX: BLENDER_INDEX,
    }))
    assert eu.fetch_blender_latest()["latest"]["version"] == "5.2.5"


def _release(tag, *, pre=False, draft=False):
    return {"tag_name": tag, "prerelease": pre, "draft": draft, "published_at": "2026-01-01T00:00:00Z", "html_url": "https://github.com/x/" + tag}


def test_godot_ignores_prereleases_drafts_and_3x_maintenance_releases(monkeypatch):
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


def test_godot_rate_limit_payload_is_a_clean_fetch_error(monkeypatch):
    monkeypatch.setattr(eu, "_http_get", _fake_http({eu.GODOT_RELEASES_API: {"message": "API rate limit exceeded"}}))
    with pytest.raises(eu.FetchError):
        eu.fetch_godot_latest()


def _unity_rel(version, rev, date="2026-01-01T00:00:00Z"):
    return {"version": version, "releaseDate": date, "shortRevision": rev, "stream": "LTS", "unityHubDeepLink": f"unityhub://{version}/{rev}"}


def test_unity_latest_picks_max_version_not_newest_date_and_builds_hub_link(monkeypatch):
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


def test_unity_rejects_malformed_entries(monkeypatch):
    bad = {"results": [{"version": "evil; rm -rf", "shortRevision": "zz"}, _unity_rel("6000.3.1f1", "not-a-hash!")]}
    monkeypatch.setattr(eu, "_http_get", _fake_http({eu.UNITY_RELEASE_API: bad}))
    out = eu.fetch_unity_latest()
    assert out["latest"]["version"] == "6000.3.1f1" and "hubUrl" not in out["latest"]


def test_unreal_is_reported_as_manual_never_a_guessed_number(tmp_path, monkeypatch):
    monkeypatch.setattr(eu, "_http_get", _network_forbidden)
    store = Store(tmp_path / "core")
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


def test_cache_ttl_and_force_refresh(tmp_path, monkeypatch):
    store = Store(tmp_path / "core")
    calls: dict[str, int] = {}
    _install_fetchers(monkeypatch, calls)
    first = eu.check_latest(store)
    assert first["blender"]["status"] == "ok" and first["blender"]["fromCache"] is False
    assert calls == {"blender": 1, "godot": 1, "unity": 1}
    assert (tmp_path / "core" / "editor_latest.json").is_file()

    second = eu.check_latest(store)  # inside the 12h TTL: no network
    assert calls == {"blender": 1, "godot": 1, "unity": 1}
    assert second["blender"]["fromCache"] is True and second["blender"]["stale"] is False

    eu.check_latest(store, ["blender"], force=True)  # the "检查更新" button
    assert calls["blender"] == 2 and calls["godot"] == 1

    # expire the cache on disk -> next normal call refetches
    path = tmp_path / "core" / "editor_latest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for entry in data["entries"].values():
        entry["fetchedAt"] -= eu.LATEST_TTL_SECONDS + 5
    path.write_text(json.dumps(data), encoding="utf-8")
    eu.check_latest(store)
    assert calls["godot"] == 2


def test_offline_without_cache_is_unknown_not_an_exception(tmp_path, monkeypatch):
    store = Store(tmp_path / "core")
    calls: dict[str, int] = {}
    _install_fetchers(monkeypatch, calls, fail=True)
    res = eu.check_latest(store, force=True)
    for kind in ("blender", "godot", "unity"):
        assert res[kind]["status"] == "unknown" and res[kind]["latest"] is None and res[kind]["error"]
    assert res["unreal"]["status"] == "manual"
    status = eu.get_update_status(store, check=True)  # whole status survives being offline
    assert status["blender"]["state"] in ("unknown", "not_installed")


def test_offline_with_expired_cache_returns_stale_values_and_backs_off(tmp_path, monkeypatch):
    store = Store(tmp_path / "core")
    calls: dict[str, int] = {}
    _install_fetchers(monkeypatch, calls)
    eu.check_latest(store)
    path = tmp_path / "core" / "editor_latest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for entry in data["entries"].values():
        entry["fetchedAt"] -= eu.LATEST_TTL_SECONDS + 5
    path.write_text(json.dumps(data), encoding="utf-8")

    _install_fetchers(monkeypatch, calls, fail=True)
    res = eu.check_latest(store)
    assert res["blender"]["latest"]["version"] == "5.3.1" and res["blender"]["stale"] is True and res["blender"]["error"]
    n = calls["blender"]
    eu.check_latest(store)  # inside the failure back-off window: no hammering
    assert calls["blender"] == n
    eu.check_latest(store, force=True)  # explicit button press always retries
    assert calls["blender"] == n + 1


def test_cached_view_never_touches_the_network(tmp_path, monkeypatch):
    monkeypatch.setattr(eu, "_http_get", _network_forbidden)
    monkeypatch.setattr(eu, "_open_stream", _network_forbidden)
    res = eu.cached_latest(Store(tmp_path / "core"))
    assert res["blender"]["status"] == "unknown" and res["blender"]["note"] == "尚未检查"
    assert eu.get_update_status(Store(tmp_path / "core"))["godot"]["check"]["status"] == "unknown"


def test_corrupt_cache_file_raises(tmp_path, monkeypatch):
    from core_daemon.store import Problem

    store = Store(tmp_path / "core")
    (tmp_path / "core").mkdir(exist_ok=True)
    (tmp_path / "core" / "editor_latest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        eu.cached_latest(store)
    assert exc_info.value.status == 500


def test_unexpected_parser_errors_do_not_escape(tmp_path, monkeypatch):
    def boom():
        raise KeyError("surprise")
    monkeypatch.setattr(eu, "_FETCHERS", {"blender": boom})
    res = eu.check_latest(Store(tmp_path / "core"), ["blender"], force=True)
    assert res["blender"]["status"] == "unknown" and "surprise" in res["blender"]["error"]


def test_host_allowlist_blocks_foreign_and_plain_http_sources():
    assert eu._host_allowed("https://download.blender.org/release/")
    assert eu._host_allowed("https://release-assets.githubusercontent.com/x")
    assert eu._host_allowed("https://services.api.unity.com/unity/editor/release/v1/releases")
    assert not eu._host_allowed("http://download.blender.org/release/")
    assert not eu._host_allowed("https://download.blender.org.evil.example/release/")
    assert not eu._host_allowed("https://evilblender.org/")
    with pytest.raises(eu.FetchError):
        eu._http_get("https://example.com/x")


# --------------------------------------------------------------------------- installed vs latest vs supported

def test_compare_installed_separates_update_from_support_range():
    check = {"status": "ok", "latest": {"version": "5.3.1"}, "tested": {"version": "5.2.5"}}
    old = eu.compare_installed("blender", "4.5.17", check)
    assert old["state"] == "update_available" and old["recommendedChannel"] == "tested" and old["newerExists"] is True
    at_tested = eu.compare_installed("blender", "5.2.5", check)  # current in range, but a newer (untested) series exists
    assert at_tested["updateAvailable"] is True and at_tested["recommendedChannel"] == "latest"
    newest = eu.compare_installed("blender", "5.3.1", check)
    assert newest["state"] == "up_to_date" and newest["newerExists"] is False
    patch = eu.compare_installed("blender", "5.2.2", check)
    assert patch["updateAvailable"] and patch["recommendedChannel"] == "tested"
    assert eu.compare_installed("blender", None, check)["state"] == "not_installed"
    assert eu.compare_installed("blender", "garbage", check)["state"] == "unknown"
    assert eu.compare_installed("unreal", "5.8.3", {"status": "manual"})["state"] == "manual"
    assert eu.compare_installed("blender", "5.2.2", {"status": "unknown"})["state"] == "unknown"


# --------------------------------------------------------------------------- archive selection per OS / arch

def test_blender_archive_selection():
    assert eu.blender_asset_name("5.2.5", "linux", "x64") == "blender-5.2.5-linux-x64.tar.xz"
    assert eu.blender_asset_name("5.2.5", "windows", "x64") == "blender-5.2.5-windows-x64.zip"
    assert eu.blender_asset_name("5.2.5", "windows", "arm64") == "blender-5.2.5-windows-arm64.zip"
    assert eu.blender_asset_name("5.2.5", "macos", "arm64") == "blender-5.2.5-macos-arm64.dmg"
    assert eu.blender_asset_name("5.2.5", "linux", "arm64") is None  # no official Linux arm64 build


def test_godot_archive_selection():
    assert eu.godot_asset_candidates("4.8", "linux", "x64") == ["Godot_v4.8-stable_linux.x86_64.zip"]
    assert eu.godot_asset_candidates("4.8", "windows", "x64") == ["Godot_v4.8-stable_win64.exe.zip"]
    assert eu.godot_asset_candidates("4.7.2", "macos", "arm64")[0] == "Godot_v4.7.2-stable_macos.arm64.zip"
    assert "Godot_v4.7.2-stable_macos.universal.zip" in eu.godot_asset_candidates("4.7.2", "macos", "x64")
    assert eu.godot_asset_candidates("4.8", "freebsd", "x64") == []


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


def test_parse_checksums_formats():
    text = "AB" * 32 + "  blender-5.2.5-linux-x64.tar.xz\n" + "cd" * 32 + " *dir/other.zip\nnot a checksum line\n"
    sums = eu.parse_checksums(text)
    assert sums["blender-5.2.5-linux-x64.tar.xz"] == "ab" * 32 and sums["other.zip"] == "cd" * 32


def test_plan_install_needs_an_upstream_checksum(monkeypatch):
    name = "blender-5.2.5-linux-x64.tar.xz"
    sums = f"{'a' * 64}  {name}\n"
    monkeypatch.setattr(eu, "_http_get", _fake_http({eu.BLENDER_RELEASE_INDEX + "Blender5.2/blender-5.2.5.sha256": sums}))
    plan = eu.plan_install("blender", "5.2.5", "linux", "x64")
    assert plan["url"] == eu.BLENDER_RELEASE_INDEX + "Blender5.2/" + name and plan["algo"] == "sha256" and plan["checksum"] == "a" * 64
    with pytest.raises(Problem) as missing:
        eu.plan_install("blender", "5.2.5", "windows", "x64")  # not in the checksum list
    assert missing.value.status == 404
    monkeypatch.setattr(eu, "_http_get", _fake_http({}))
    with pytest.raises(Problem) as offline:
        eu.plan_install("blender", "5.2.5", "linux", "x64")
    assert offline.value.status == 502  # refuse to install without checksum
    with pytest.raises(Problem):
        eu.plan_install("blender", "5.2.5", "linux", "arm64")
    with pytest.raises(Problem):
        eu.plan_install("unity", "6000.3.1f1", "linux", "x64")


def test_godot_plan_uses_sha512_sums_and_stable_tag(monkeypatch):
    name = "Godot_v4.8-stable_linux.x86_64.zip"
    monkeypatch.setattr(eu, "_http_get", _fake_http({eu.GODOT_DOWNLOAD_BASE + "4.8-stable/SHA512-SUMS.txt": f"{'b' * 128}  {name}\n"}))
    plan = eu.plan_install("godot", "4.8", "linux", "x64")
    assert plan["url"] == eu.GODOT_DOWNLOAD_BASE + "4.8-stable/" + name and plan["algo"] == "sha512"


# --------------------------------------------------------------------------- extraction safety

def _zip_bytes(entries: dict[str, bytes | tuple[str, str]], modes: dict[str, int] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in entries.items():
            info = zipfile.ZipInfo(name)
            mode = (modes or {}).get(name, 0o644)
            if isinstance(content, tuple):  # ("symlink", target)
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(info, content[1])
            else:
                info.external_attr = (stat.S_IFREG | mode) << 16
                zf.writestr(info, content)
    return buf.getvalue()


def _extract_zip(tmp_path, data: bytes):
    archive = tmp_path / "a.zip"
    archive.write_bytes(data)
    dest = tmp_path / "out"
    eu.extract_zip(archive, dest, lambda f: None, threading.Event())
    return dest


@pytest.mark.parametrize("evil", ["../escape.txt", "a/../../escape.txt", "/abs/escape.txt", "C:/escape.txt", "..\\escape.txt"])
def test_zip_path_traversal_is_rejected(tmp_path, evil):
    with pytest.raises(Problem):
        _extract_zip(tmp_path, _zip_bytes({evil: b"x"}))
    assert not (tmp_path / "escape.txt").exists()


@posix_only
def test_zip_symlink_escape_is_rejected_but_inner_links_work(tmp_path):
    with pytest.raises(Problem):
        _extract_zip(tmp_path, _zip_bytes({"ok.txt": b"x", "link": ("symlink", "../../etc/passwd")}))
    (tmp_path / "second").mkdir()
    dest = _extract_zip(tmp_path / "second", _zip_bytes({"dir/real.txt": b"hello", "dir/alias": ("symlink", "real.txt")}))
    assert (dest / "dir" / "alias").read_text() == "hello"


@posix_only
def test_zip_keeps_executable_bit(tmp_path):
    dest = _extract_zip(tmp_path, _zip_bytes({"tool/run": b"#!/bin/sh\n", "tool/data": b"d"}, {"tool/run": 0o755}))
    assert os.access(dest / "tool" / "run", os.X_OK) and not os.access(dest / "tool" / "data", os.X_OK)


def _tar(tmp_path: Path, build) -> Path:
    path = tmp_path / "a.tar.xz"
    with tarfile.open(path, "w:xz") as tf:
        build(tf)
    return path


def _add_file(tf: tarfile.TarFile, name: str, data: bytes = b"x", mode: int = 0o644):
    info = tarfile.TarInfo(name)
    info.size, info.mode = len(data), mode
    tf.addfile(info, io.BytesIO(data))


def test_tar_traversal_special_files_and_link_escape_are_rejected(tmp_path):
    for name in ("../escape", "/etc/escape"):
        with pytest.raises(Problem):
            eu.extract_tar(_tar(tmp_path, lambda tf, n=name: _add_file(tf, n)), tmp_path / "o1", lambda f: None, threading.Event())

    def fifo(tf):
        info = tarfile.TarInfo("pipe")
        info.type = tarfile.FIFOTYPE
        tf.addfile(info)

    def link(tf):
        info = tarfile.TarInfo("evil")
        info.type, info.linkname = tarfile.SYMTYPE, "../../outside"
        tf.addfile(info)

    for builder in (fifo, link):
        with pytest.raises(Problem):
            eu.extract_tar(_tar(tmp_path, builder), tmp_path / "o2", lambda f: None, threading.Event())
    assert not (tmp_path / "escape").exists()


@posix_only
def test_tar_extracts_regular_tree_with_exec_bit(tmp_path):
    archive = _tar(tmp_path, lambda tf: (_add_file(tf, "blender-1/blender", b"#!/bin/sh\n", 0o755), _add_file(tf, "blender-1/lib/x.so", b"y")))
    eu.extract_tar(archive, tmp_path / "out", lambda f: None, threading.Event())
    assert os.access(tmp_path / "out" / "blender-1" / "blender", os.X_OK)


def test_zip_bomb_is_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(eu, "MAX_EXTRACT_BYTES", 100)
    with pytest.raises(Problem):
        _extract_zip(tmp_path, _zip_bytes({"big": b"x" * 5000}))


def test_cancel_during_extraction(tmp_path):
    archive = tmp_path / "a.zip"
    archive.write_bytes(_zip_bytes({"a": b"1", "b": b"2"}))
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        eu.extract_zip(archive, tmp_path / "out", lambda f: None, ev)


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


def test_download_resumes_from_part_file_and_renames_atomically(tmp_path, monkeypatch):
    payload = os.urandom(300_000)
    dest = tmp_path / "dl" / "f.zip"
    dest.parent.mkdir()
    (tmp_path / "dl" / "f.zip.part").write_bytes(payload[:100_000])
    seen: list = []
    monkeypatch.setattr(eu, "_open_stream", _server(payload, seen))
    out = eu.download_file("https://github.com/x/f.zip", dest, lambda d, t: None, threading.Event())
    assert out.read_bytes() == payload and not (tmp_path / "dl" / "f.zip.part").exists()
    assert seen[0]["Range"] == "bytes=100000-"


def test_download_restarts_when_server_ignores_range(tmp_path, monkeypatch):
    payload = os.urandom(50_000)
    dest = tmp_path / "f.zip"
    (tmp_path / "f.zip.part").write_bytes(b"stale-garbage")
    monkeypatch.setattr(eu, "_open_stream", _server(payload, supports_range=False))
    assert eu.download_file("https://github.com/x/f.zip", dest, lambda d, t: None, threading.Event()).read_bytes() == payload


def test_truncated_download_keeps_part_file_for_resume(tmp_path, monkeypatch):
    payload = b"x" * 1000

    def open_stream(url, headers=None, timeout=0):
        resp = _FakeResponse(payload[:400])
        resp.headers["Content-Length"] = "1000"  # connection dropped early
        return resp

    monkeypatch.setattr(eu, "_open_stream", open_stream)
    with pytest.raises(eu.FetchError):
        eu.download_file("https://github.com/x/f.zip", tmp_path / "f.zip", lambda d, t: None, threading.Event())
    assert (tmp_path / "f.zip.part").exists() and not (tmp_path / "f.zip").exists()


def test_download_refuses_when_disk_is_too_small(tmp_path, monkeypatch):
    monkeypatch.setattr(eu.shutil, "disk_usage", lambda p: type("U", (), {"free": 1000})())
    monkeypatch.setattr(eu, "_open_stream", _server(b"x" * 10_000))
    with pytest.raises(Problem) as exc:
        eu.download_file("https://github.com/x/f.zip", tmp_path / "f.zip", lambda d, t: None, threading.Event())
    assert exc.value.status == 507


def _wait_job(job_id: str, timeout: float = 20.0) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        job = eu.get_job(job_id)
        if job and job["state"] in ("done", "error", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish: " + json.dumps(eu.get_job(job_id)))


def _setup_godot_install(tmp_path, monkeypatch, *, checksum_ok=True, version="4.8"):
    monkeypatch.setattr(editors, "_host_os", lambda: "linux")
    monkeypatch.setattr(eu, "host_platform", lambda: ("linux", "x64"))
    name = f"Godot_v{version}-stable_linux.x86_64"
    archive = _zip_bytes({name: f"#!/bin/sh\necho {version}.stable.official.abc\n".encode()}, {name: 0o755})
    digest = hashlib.sha512(archive).hexdigest() if checksum_ok else "0" * 128
    monkeypatch.setattr(eu, "_http_get", _fake_http({eu.GODOT_DOWNLOAD_BASE: f"{digest}  {name}.zip\n"}))
    monkeypatch.setattr(eu, "_open_stream", _server(archive))
    return Store(tmp_path / "core"), archive


@posix_only
def test_managed_godot_install_end_to_end(tmp_path, monkeypatch):
    store, _ = _setup_godot_install(tmp_path, monkeypatch)
    # a user's own Godot (saved path) must survive untouched
    own = _script(tmp_path / "mine" / "godot", 'echo "4.2.1.stable.official.zzz"')
    editors.save_editor_override(store, "godot", str(own))

    job = eu.start_install(store, "godot", version="4.8")
    done = _wait_job(job["id"])
    assert done["state"] == "done", done
    final = editors.managed_root(store) / "godot" / "4.8"
    exe = final / "Godot_v4.8-stable_linux.x86_64"
    assert exe.is_file() and os.access(exe, os.X_OK) and Path(done["path"]) == exe.resolve()
    assert editors.load_saved_editors(store)["godot"] == str(exe.resolve())  # saved path now points at the managed build
    info = editors.discover_editor("godot", store, probe_version=True)
    assert info["managed"] is True and info["versionNumber"] == "4.8"
    assert own.read_text().startswith("#!/bin/sh") and own.exists()  # user's install untouched
    manifest = json.loads((editors.managed_root(store) / "managed.json").read_text(encoding="utf-8"))
    assert manifest["godot"]["4.8"]["previousSavedPath"] == str(own.resolve())
    assert not list((editors.managed_root(store) / ".staging").glob("*"))  # staging cleaned up
    assert eu._active_job_id("godot") is None


@posix_only
def test_install_rejects_checksum_mismatch_and_installs_nothing(tmp_path, monkeypatch):
    store, _ = _setup_godot_install(tmp_path, monkeypatch, checksum_ok=False)
    done = _wait_job(eu.start_install(store, "godot", version="4.8")["id"])
    assert done["state"] == "error" and "校验" in done["error"]
    assert not (editors.managed_root(store) / "godot").exists()
    assert not (editors.managed_root(store) / ".downloads" / "Godot_v4.8-stable_linux.x86_64.zip").exists()
    assert "godot" not in editors.load_saved_editors(store)


@posix_only
def test_install_never_overwrites_an_existing_managed_version(tmp_path, monkeypatch):
    store, _ = _setup_godot_install(tmp_path, monkeypatch)
    final = editors.managed_root(store) / "godot" / "4.8"
    exe = _script(final / "Godot_v4.8-stable_linux.x86_64", 'echo "4.8.stable.official.keepme"')
    before = exe.read_text()
    done = _wait_job(eu.start_install(store, "godot", version="4.8")["id"])
    assert done["state"] == "done" and exe.read_text() == before  # reused, not replaced
    broken = editors.managed_root(store) / "godot" / "4.9"
    broken.mkdir(parents=True)
    (broken / "junk.txt").write_text("partial")
    store2, _ = _setup_godot_install(tmp_path, monkeypatch, version="4.9")
    failed = _wait_job(eu.start_install(store2, "godot", version="4.9")["id"])
    assert failed["state"] == "error" and (broken / "junk.txt").read_text() == "partial"


@posix_only
def test_only_one_install_per_editor_and_cancel(tmp_path, monkeypatch):
    store, archive = _setup_godot_install(tmp_path, monkeypatch)
    gate = threading.Event()

    def slow(url, headers=None, timeout=0):
        resp = _FakeResponse(archive)
        real_read = resp.read

        def read(n=-1):
            gate.wait(5)
            return real_read(n)

        resp.read = read
        return resp

    monkeypatch.setattr(eu, "_open_stream", slow)
    job = eu.start_install(store, "godot", version="4.8")
    with pytest.raises(Problem) as dup:
        eu.start_install(store, "godot", version="4.8")
    assert dup.value.status == 409
    eu.cancel_job(job["id"])
    gate.set()
    assert _wait_job(job["id"])["state"] == "cancelled"
    assert not (editors.managed_root(store) / "godot" / "4.8").exists()


def test_install_is_only_offered_for_blender_and_godot(tmp_path):
    for kind in ("unity", "unreal", "maya"):
        with pytest.raises(Problem):
            eu.start_install(Store(tmp_path / "core"), kind, version="1.0")
    with pytest.raises(Problem):
        eu.start_install(Store(tmp_path / "core"), "godot", channel="nightly", version="4.8")
    with pytest.raises(Problem):
        eu.start_install(Store(tmp_path / "core"), "godot", version="not-a-version")


def test_install_without_a_known_version_while_offline_is_a_clean_error(tmp_path, monkeypatch):
    _install_fetchers(monkeypatch, {}, fail=True)
    with pytest.raises(Problem) as exc:
        eu.start_install(Store(tmp_path / "core"), "blender")
    assert exc.value.status == 503


# --------------------------------------------------------------------------- Unity / Unreal: open vendor tools, never silent

def test_unity_update_opens_hub_deep_link_for_the_chosen_channel(tmp_path, monkeypatch):
    store = Store(tmp_path / "core")
    monkeypatch.setattr(eu, "_FETCHERS", {"unity": lambda: {"source": "t", "latest": {"version": "6000.7.0f1", "hubUrl": "unityhub://6000.7.0f1/ea2b73bb28cf"},
                                                                  "tested": {"version": "6000.3.30f1", "hubUrl": "unityhub://6000.3.30f1/2fdaaa454674"}}})
    opened: list[str] = []
    monkeypatch.setattr(eu, "_open_external", lambda url: opened.append(url) or True)
    res = eu.start_update(store, "unity", "tested")
    assert res["kind"] == "opened" and opened == ["unityhub://6000.3.30f1/2fdaaa454674"] and res["result"]["opened"] is True
    opened.clear()
    eu.start_update(store, "unity", "latest")
    assert opened == ["unityhub://6000.7.0f1/ea2b73bb28cf"]


def test_unity_falls_back_to_the_download_page_without_hub(tmp_path, monkeypatch):
    store = Store(tmp_path / "core")
    monkeypatch.setattr(eu, "_FETCHERS", {"unity": lambda: {"source": "t", "latest": {"version": "6000.7.0f1", "hubUrl": "unityhub://6000.7.0f1/ea2b73bb28cf"}, "tested": None}})
    opened: list[str] = []
    monkeypatch.setattr(eu, "_open_external", lambda url: opened.append(url) or url.startswith("https://"))  # no Hub handler
    res = eu.start_update(store, "unity", "latest")["result"]
    assert res["type"] == "open_page" and res["url"] == "https://unity.com/download" and opened[-1] == "https://unity.com/download"


def test_unity_hub_url_from_the_feed_is_validated_before_opening(tmp_path, monkeypatch):
    monkeypatch.setattr(eu, "_FETCHERS", {"unity": lambda: {"source": "t", "latest": {"version": "6000.7.0f1", "hubUrl": "unityhub://x/../../evil"}, "tested": None}})
    opened: list[str] = []
    monkeypatch.setattr(eu, "_open_external", lambda url: opened.append(url) or True)
    eu.start_update(Store(tmp_path / "core"), "unity", "latest")
    assert opened == ["https://unity.com/download"]


def test_unreal_update_opens_launcher_on_windows_and_page_on_linux(tmp_path, monkeypatch):
    opened: list[str] = []
    monkeypatch.setattr(eu, "_open_external", lambda url: opened.append(url) or True)
    monkeypatch.setattr(editors, "_host_os", lambda: "windows")
    res = eu.start_update(Store(tmp_path / "core"), "unreal")["result"]
    assert res["type"] == "open_launcher" and opened == ["com.epicgames.launcher://"]
    opened.clear()
    monkeypatch.setattr(editors, "_host_os", lambda: "linux")
    res = eu.start_update(Store(tmp_path / "core"), "unreal")["result"]
    assert res["type"] == "open_page" and opened == ["https://www.unrealengine.com/download"]


def test_open_external_only_allows_known_schemes(monkeypatch):
    launched: list = []
    monkeypatch.setattr(eu.subprocess, "Popen", lambda *a, **k: launched.append(a))
    assert eu._open_external("file:///etc/passwd") is False
    assert eu._open_external("javascript:alert(1)") is False
    assert eu._open_external("http://unity.com/download") is False
    assert launched == []


# --------------------------------------------------------------------------- HTTP endpoints + MCP

def _client(tmp_path):
    token = "test-editor-updates-token-123456"
    app = create_app(Store(tmp_path / "core"), token)
    return TestClient(app), {"Authorization": f"Bearer {token}"}


def test_http_status_is_cache_only_and_check_is_offline_safe(tmp_path, monkeypatch):
    client, headers = _client(tmp_path)
    monkeypatch.setattr(eu, "_http_get", _network_forbidden)
    r = client.get("/production/editors/updates", headers=headers)
    assert r.status_code == 200
    data = r.json()["editors"]
    assert set(data) == {"blender", "godot", "unity", "unreal"}
    assert data["blender"]["check"]["status"] == "unknown" and data["unreal"]["check"]["status"] == "manual"
    assert data["blender"]["supported"]["tested"] == "5.2" and data["godot"]["action"]["type"] in ("managed_install", "open_page")

    def offline(url, **kw):
        raise eu.FetchError("网络不可用")

    monkeypatch.setattr(eu, "_http_get", offline)
    r = client.post("/production/editors/updates/check", json={"refresh": True}, headers=headers)
    assert r.status_code == 200
    assert r.json()["editors"]["blender"]["check"]["status"] == "unknown"
    assert r.json()["editors"]["blender"]["check"]["error"]


def test_http_check_returns_versions_and_update_state(tmp_path, monkeypatch):
    client, headers = _client(tmp_path)
    _install_fetchers(monkeypatch, {})
    fake = _script(tmp_path / "bin" / "blender", 'echo "Blender 4.5.17 LTS"') if os.name != "nt" else None
    if fake:
        r = client.post("/production/editors/config", json={"editor": "blender", "path": str(fake)}, headers=headers)
        assert r.status_code == 200
    r = client.post("/production/editors/updates/check", json={"refresh": True, "editors": ["blender"]}, headers=headers)
    blender = r.json()["editors"]["blender"]
    assert list(r.json()["editors"]) == ["blender"] and blender["check"]["latest"]["version"] == "5.3.1"
    if fake:
        assert blender["state"] == "update_available" and blender["recommendedChannel"] == "tested"
        assert blender["supported"]["state"] == "older_than_tested"


def test_http_update_validation_and_jobs(tmp_path, monkeypatch):
    client, headers = _client(tmp_path)
    assert client.post("/production/editors/update", json={"editor": "maya"}, headers=headers).status_code == 422
    assert client.post("/production/editors/update", json={}, headers=headers).status_code == 422
    assert client.get("/production/editors/update/jobs/0123456789abcdef", headers=headers).status_code == 404
    assert client.get("/production/editors/update/jobs/not-hex", headers=headers).status_code == 404
    assert client.post("/production/editors/update/jobs/0123456789abcdef/cancel", headers=headers).status_code == 404
    assert client.get("/production/editors/updates").status_code in (401, 403)  # auth still required
    opened: list[str] = []
    monkeypatch.setattr(eu, "_open_external", lambda url: opened.append(url) or True)
    r = client.post("/production/editors/update", json={"editor": "unreal"}, headers=headers)
    assert r.status_code == 200 and r.json()["kind"] == "opened" and opened


@posix_only
def test_http_managed_install_job_roundtrip(tmp_path, monkeypatch):
    store, _ = _setup_godot_install(tmp_path, monkeypatch)
    app = create_app(store, "test-editor-updates-token-123456")
    client = TestClient(app)
    headers = {"Authorization": "Bearer test-editor-updates-token-123456"}
    monkeypatch.setattr(eu, "_FETCHERS", {"godot": lambda: {"source": "t", "latest": {"version": "4.8"}, "tested": {"version": "4.8"}}})
    r = client.post("/production/editors/update", json={"editor": "godot", "channel": "latest"}, headers=headers)
    assert r.status_code == 200 and r.json()["kind"] == "job"
    job_id = r.json()["job"]["id"]
    end = time.time() + 20
    state = ""
    while time.time() < end and state not in ("done", "error"):
        state = client.get(f"/production/editors/update/jobs/{job_id}", headers=headers).json()["job"]["state"]
        time.sleep(0.05)
    assert state == "done"
    status = client.get("/production/editors/updates", headers=headers).json()["editors"]["godot"]
    assert status["managed"] is True and status["versionNumber"] == "4.8"


def test_mcp_editor_updates_action_is_read_only_status(tmp_path, monkeypatch):
    from core_daemon.mcp_compact import create_compact_mcp

    _install_fetchers(monkeypatch, {})
    server = create_compact_mcp(Store(tmp_path / "core"))
    res = asyncio.run(server.call_tool("studio_info", {"action": "editor_updates"}))
    blocks = res[0] if isinstance(res, tuple) else res
    payload = json.loads(blocks[0].text)
    assert payload["ok"] is True
    assert payload["data"]["editors"]["blender"]["check"]["latest"]["version"] == "5.3.1"
    assert payload["data"]["editors"]["unreal"]["check"]["status"] == "manual"
    # no install action is exposed through MCP
    actions = server._tool_manager.get_tool("studio_info").parameters["properties"]["action"]["enum"]
    assert "editor_updates" in actions and not any("install" in a for a in actions)
