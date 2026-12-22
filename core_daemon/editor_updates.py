"""Latest-version checks for Blender / Godot / Unity / Unreal and user-triggered updates.

Checking is read-only and cached (12h). Nothing is ever downloaded or launched without an explicit call:
Blender and Godot are installed from their official portable archives into an app-managed directory
(<data dir>/editors/<kind>/<version>/), never over a user's own install; Unity and Unreal can only be
updated through Unity Hub / the Epic Games Launcher, so we just open them (or the official download page).
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import platform
import posixpath
import re
import secrets
import shutil
import socket
import stat
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from . import damaged_files, editors
from .editor_versions import compare_versions, normalize_version, parse_version, pick_newest, series_of
from .editors import EDITOR_ORDER, EDITOR_SPECS, EditorKind
from .i18n import current_locale, tr, use_locale
from .store import Problem

LATEST_TTL_SECONDS = 12 * 3600
HTTP_TIMEOUT_SECONDS = 8
FAILURE_BACKOFF_SECONDS = 60
MAX_METADATA_BYTES = 8 * 1024 * 1024
MAX_EXTRACT_BYTES = 8 * 1024 ** 3
DOWNLOAD_CHUNK = 256 * 1024
USER_AGENT = "AssetStudio-EditorUpdates/1.0"

# Hosts we are willing to talk to (including redirect targets of the release downloads)
_ALLOWED_HOST_SUFFIXES = ("blender.org", "github.com", "githubusercontent.com", "unity.com", "unity3d.com")

BLENDER_RELEASE_INDEX = "https://download.blender.org/release/"
GODOT_RELEASES_API = "https://api.github.com/repos/godotengine/godot/releases?per_page=30"
GODOT_DOWNLOAD_BASE = "https://github.com/godotengine/godot/releases/download/"
UNITY_RELEASE_API = "https://services.api.unity.com/unity/editor/release/v1/releases"

def unreal_manual_note() -> str:
    return tr("Epic 没有公开、可靠的版本查询接口（GitHub 仓库需账号授权，文档站为动态页面且不含补丁号），请在 Epic Games Launcher 的「库 → 引擎版本」中查看并更新")

_BLENDER_SERIES_RE = re.compile(r'href="Blender(\d+)\.(\d+)/"')
_BLENDER_FILE_RE = re.compile(r'href="blender-(\d+\.\d+\.\d+)-[a-z0-9]+-[a-z0-9]+\.[a-z0-9.]+"')
_GODOT_TAG_RE = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?-stable$")
_UNITY_VERSION_RE = re.compile(r"^\d{4}\.\d+\.\d+[abfp]\d+(?:c\d+)?$")
_UNITY_REVISION_RE = re.compile(r"^[0-9a-f]{12}$")

_CACHE_LOCK = threading.Lock()
_FAIL_UNTIL: dict[str, float] = {}
_JOBS: dict[str, dict[str, Any]] = {}
_JOB_CANCEL: dict[str, threading.Event] = {}
_ACTIVE_JOB: dict[str, str] = {}
_JOBS_LOCK = threading.Lock()
MAX_JOB_HISTORY = 16


class FetchError(Exception):
    """A latest-version source could not be reached or returned something unusable."""


# ---------------------------------------------------------------------------------------------
# HTTP helpers (monkeypatched in tests; nothing else in this module touches the network)
# ---------------------------------------------------------------------------------------------

def _host_allowed(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        return False
    return any(host == s or host.endswith("." + s) for s in _ALLOWED_HOST_SUFFIXES)


def _connect_ipv4_first(address: tuple[str, int], timeout: float | None = None, source_address: Any = None) -> socket.socket:
    """socket.create_connection, but IPv4 first: on machines with a dead IPv6 route the stock order burns the whole timeout per address."""
    host, port = address
    infos = sorted(socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM), key=lambda i: i[0] != socket.AF_INET)
    last: OSError | None = None
    for family, socktype, proto, _, sockaddr in infos:
        sock = socket.socket(family, socktype, proto)
        try:
            sock.settimeout(timeout)
            sock.connect(sockaddr)
            return sock
        except OSError as exc:
            last = exc
            sock.close()
    raise last or OSError(f"cannot connect to {host}")


class _IPv4FirstHTTPS(http.client.HTTPSConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = _connect_ipv4_first  # type: ignore[assignment]  # http.client sets this per instance


class _IPv4FirstHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):  # type: ignore[override]
        return self.do_open(_IPv4FirstHTTPS, req, context=self._context)


_OPENER = urllib.request.build_opener(_IPv4FirstHandler)


def _open_stream(url: str, headers: dict[str, str] | None = None, timeout: float = HTTP_TIMEOUT_SECONDS):
    """Open an official download URL (https, allow-listed host, also after redirects)."""
    if not _host_allowed(url):
        raise FetchError(tr("拒绝访问非官方来源：{url}", url=url))
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        resp = _OPENER.open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416:
            raise
        raise FetchError(tr("HTTP {code}（{hostname}）", code=exc.code, hostname=urlparse(url).hostname)) from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise FetchError(tr("网络不可用（{hostname}）：{reason}", hostname=urlparse(url).hostname, reason=getattr(exc, 'reason', exc))) from exc
    if not _host_allowed(resp.geturl()):
        resp.close()
        raise FetchError(tr("下载被重定向到非官方来源，已中止"))
    return resp


def _http_get(url: str, *, headers: dict[str, str] | None = None, timeout: float = HTTP_TIMEOUT_SECONDS,
              max_bytes: int = MAX_METADATA_BYTES) -> bytes:
    try:
        with _open_stream(url, headers, timeout) as resp:
            data = resp.read(max_bytes + 1)
    except FetchError:
        raise
    except urllib.error.HTTPError as exc:
        raise FetchError(f"HTTP {exc.code}") from exc
    except Exception as exc:  # socket timeouts, ssl errors, truncated reads
        raise FetchError(tr("读取失败：{exc}", exc=exc)) from exc
    if len(data) > max_bytes:
        raise FetchError(tr("响应过大，已忽略"))
    return data


def _http_json(url: str, **kw: Any) -> Any:
    try:
        return json.loads(_http_get(url, **kw).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise FetchError(tr("响应不是有效的 JSON")) from exc


# ---------------------------------------------------------------------------------------------
# Host platform
# ---------------------------------------------------------------------------------------------

def host_platform() -> tuple[str, str]:
    """('windows'|'macos'|'linux', 'x64'|'arm64'|<raw machine>)."""
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64" if machine in ("x86_64", "amd64", "x64") else machine
    return editors._host_os(), arch


# ---------------------------------------------------------------------------------------------
# Latest-version sources
# ---------------------------------------------------------------------------------------------

def _tested_series(kind: EditorKind) -> tuple[int, int] | None:
    return series_of(EDITOR_SPECS[kind]["supported"].get("tested"), kind)


def _blender_series_versions(series: tuple[int, int]) -> list[str]:
    html = _http_get(f"{BLENDER_RELEASE_INDEX}Blender{series[0]}.{series[1]}/").decode("utf-8", "replace")
    return sorted(set(_BLENDER_FILE_RE.findall(html)), key=lambda v: parse_version(v) or (0,) * 5)


def fetch_blender_latest() -> dict[str, Any]:
    """download.blender.org/release/ is the canonical, checksummed release index."""
    index = _http_get(BLENDER_RELEASE_INDEX).decode("utf-8", "replace")
    series_list = sorted({(int(a), int(b)) for a, b in _BLENDER_SERIES_RE.findall(index)}, reverse=True)
    if not series_list:
        raise FetchError(tr("Blender 发布索引中没有版本目录"))
    listings: dict[tuple[int, int], list[str]] = {}
    latest: str | None = None
    for series in series_list[:4]:  # the newest directory can be empty while a release is being published
        listings[series] = _blender_series_versions(series)
        if listings[series]:
            latest = listings[series][-1]
            break
    if latest is None:
        raise FetchError(tr("Blender 发布索引中没有可用的正式版"))
    tested_series = _tested_series("blender")
    tested = None
    if tested_series is not None:
        if tested_series not in listings:
            listings[tested_series] = _blender_series_versions(tested_series)
        tested = listings[tested_series][-1] if listings[tested_series] else None
    return {
        "source": BLENDER_RELEASE_INDEX,
        "latest": {"version": latest},
        "tested": {"version": tested} if tested else None,
    }


def fetch_godot_latest() -> dict[str, Any]:
    """GitHub 'latest' is unreliable (a 3.x maintenance release can be newer than 4.x), so list and pick the max stable 4.x."""
    data = _http_json(GODOT_RELEASES_API, headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"})
    if not isinstance(data, list):
        raise FetchError(tr("GitHub 返回格式异常（可能被限流）"))
    found: dict[str, dict[str, Any]] = {}
    for rel in data:
        if not isinstance(rel, dict) or rel.get("draft") or rel.get("prerelease"):
            continue
        m = _GODOT_TAG_RE.match(str(rel.get("tag_name") or ""))
        if not m or int(m.group(1)) < 4:
            continue
        version = normalize_version(str(rel["tag_name"]).removesuffix("-stable"), "godot")
        if version:
            found[version] = {"version": version, "tag": rel["tag_name"], "releaseDate": rel.get("published_at"), "url": rel.get("html_url")}
    if not found:
        raise FetchError(tr("GitHub 发布列表中没有 Godot 4.x 稳定版"))
    tested_series = _tested_series("godot")
    latest = found[pick_newest(list(found), "godot")]
    tested_v = pick_newest(list(found), "godot", series=tested_series) if tested_series else None
    return {
        "source": "https://github.com/godotengine/godot/releases",
        "latest": latest,
        "tested": found[tested_v] if tested_v else None,
    }


def _unity_release_query(extra: str) -> list[dict[str, Any]]:
    host, arch = host_platform()
    plat = {"windows": "WINDOWS", "macos": "MAC_OS", "linux": "LINUX"}[host]
    arch_q = "ARM64" if arch == "arm64" else "X86_64"
    data = _http_json(f"{UNITY_RELEASE_API}?stream=LTS&order=RELEASE_DATE_DESC&platform={plat}&architecture={arch_q}&{extra}")
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        raise FetchError(tr("Unity 发布接口返回格式异常"))
    return [r for r in results if isinstance(r, dict) and _UNITY_VERSION_RE.match(str(r.get("version") or ""))]


def _unity_entry(rel: dict[str, Any]) -> dict[str, Any]:
    rev = str(rel.get("shortRevision") or "")
    entry: dict[str, Any] = {"version": rel["version"], "releaseDate": rel.get("releaseDate")}
    if _UNITY_REVISION_RE.match(rev):
        entry["revision"] = rev
        entry["hubUrl"] = f"unityhub://{rel['version']}/{rev}"
    return entry


def fetch_unity_latest() -> dict[str, Any]:
    """Unity's public release API (the one Unity Hub / the archive page use), LTS stream, limited to this OS/arch."""
    recent = _unity_release_query("limit=10")
    if not recent:
        raise FetchError(tr("Unity 发布接口没有返回 LTS 版本"))
    best = max(recent, key=lambda r: parse_version(r["version"], "unity") or (0,) * 5)
    tested_series = _tested_series("unity")
    tested = None
    if tested_series is not None:
        tested_rows = _unity_release_query(f"limit=5&version={tested_series[0]}.{tested_series[1]}")
        tested_rows = [r for r in tested_rows if series_of(r["version"], "unity") == tested_series]
        if tested_rows:
            tested = _unity_entry(max(tested_rows, key=lambda r: parse_version(r["version"], "unity") or (0,) * 5))
    return {"source": UNITY_RELEASE_API, "latest": _unity_entry(best), "tested": tested}


_FETCHERS: dict[str, Callable[[], dict[str, Any]]] = {
    "blender": fetch_blender_latest,
    "godot": fetch_godot_latest,
    "unity": fetch_unity_latest,
}


# ---------------------------------------------------------------------------------------------
# Cache (<data dir>/editor_latest.json)
# ---------------------------------------------------------------------------------------------

def _cache_path(store: Any = None) -> Path:
    return editors._config_path(store).with_name("editor_latest.json")


def _load_cache(store: Any = None) -> dict[str, dict[str, Any]]:
    path = _cache_path(store)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise Problem(500, tr("无法读取编辑器版本缓存文件：{exc}", exc=exc)) from exc
    try:
        raw = json.loads(raw_text)
    except ValueError as exc:
        raise Problem(500, tr("编辑器版本缓存文件格式损坏：{exc}", exc=exc)) from exc
    if not isinstance(raw, dict):
        raise Problem(500, tr("编辑器版本缓存文件格式无效"))
    entries = raw.get("entries")
    if entries is None:
        return {}
    if not isinstance(entries, dict):
        raise Problem(500, tr("编辑器版本缓存文件格式无效"))
    return {k: v for k, v in entries.items() if k in EDITOR_SPECS and isinstance(v, dict)}


def _save_cache(store: Any, entries: dict[str, dict[str, Any]]) -> None:
    path = _cache_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_text(json.dumps({"version": 1, "entries": entries}, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _iso(ts: float | None) -> str | None:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds") if ts else None


def _record(kind: str, status: str, *, data: dict[str, Any] | None = None, fetched_at: float | None = None,
            error: str | None = None, stale: bool = False, from_cache: bool = False, note: str | None = None) -> dict[str, Any]:
    data = data or {}
    return {
        "status": status,
        "source": data.get("source"),
        "latest": data.get("latest"),
        "tested": data.get("tested"),
        "checkedAt": _iso(fetched_at),
        "stale": stale,
        "fromCache": from_cache,
        "error": error,
        "note": note,
    }


def _from_entry(kind: str, entry: dict[str, Any], *, stale: bool, error: str | None = None) -> dict[str, Any]:
    return _record(kind, "ok", data=entry.get("data"), fetched_at=entry.get("fetchedAt"), error=error, stale=stale, from_cache=True)


def _is_fresh(entry: dict[str, Any] | None, now: float) -> bool:
    return bool(entry and isinstance(entry.get("fetchedAt"), (int, float)) and isinstance(entry.get("data"), dict)
                and 0 <= now - float(entry["fetchedAt"]) < LATEST_TTL_SECONDS)


def cached_latest(store: Any = None) -> dict[str, dict[str, Any]]:
    """Cache-only view: never touches the network. Expired entries are returned flagged stale."""
    now = time.time()
    entries = _load_cache(store)
    out: dict[str, dict[str, Any]] = {}
    for kind in EDITOR_ORDER:
        if kind == "unreal":
            out[kind] = _record(kind, "manual", note=unreal_manual_note())
        elif isinstance(entries.get(kind), dict) and isinstance(entries[kind].get("data"), dict):
            out[kind] = _from_entry(kind, entries[kind], stale=not _is_fresh(entries[kind], now))
        else:
            out[kind] = _record(kind, "unknown", note=tr("尚未检查"))
    return out


def check_latest(store: Any = None, kinds: list[str] | None = None, *, force: bool = False) -> dict[str, dict[str, Any]]:
    """Latest versions per editor. Uses the 12h cache unless force; any failure degrades to cached/unknown, never raises."""
    wanted = [k for k in EDITOR_ORDER if kinds is None or k in kinds]
    now = time.time()
    with _CACHE_LOCK:
        entries = damaged_files.for_saving(store, _cache_path(store), lambda: _load_cache(store))
        result = cached_latest(store)
        todo = []
        for kind in wanted:
            if kind not in _FETCHERS:
                continue
            if not force and _is_fresh(entries.get(kind), now):
                continue
            if not force and _FAIL_UNTIL.get(kind, 0) > now:
                continue  # recently failed (offline): do not hammer the network on every UI refresh
            todo.append(kind)
        if todo:
            locale = current_locale()

            def run(kind: str) -> tuple[str, dict[str, Any] | None, str | None]:
                with use_locale(locale):  # pool threads do not inherit the request's language
                    try:
                        return kind, _FETCHERS[kind](), None
                    except FetchError as exc:
                        return kind, None, str(exc)
                    except Exception as exc:  # parser surprises must not leak to the UI
                        return kind, None, tr("解析失败：{exc}", exc=exc)

            with ThreadPoolExecutor(max_workers=len(todo)) as pool:
                outcomes = list(pool.map(run, todo))
            changed = False
            for kind, data, error in outcomes:
                if data is not None:
                    entries[kind] = {"fetchedAt": time.time(), "data": data}
                    _FAIL_UNTIL.pop(kind, None)
                    result[kind] = _from_entry(kind, entries[kind], stale=False)
                    result[kind]["fromCache"] = False
                    changed = True
                else:
                    _FAIL_UNTIL[kind] = time.time() + FAILURE_BACKOFF_SECONDS
                    if kind in entries and isinstance(entries[kind].get("data"), dict):
                        result[kind] = _from_entry(kind, entries[kind], stale=True, error=error)
                    else:
                        result[kind] = _record(kind, "unknown", error=error, note=tr("无法连接官方来源，已离线"))
            if changed:
                _save_cache(store, entries)
    return {k: result[k] for k in wanted}


# ---------------------------------------------------------------------------------------------
# Status = installed + latest + supported range + what the update button will do
# ---------------------------------------------------------------------------------------------

def _target_version(check: dict[str, Any], channel: str) -> dict[str, Any] | None:
    return check.get("tested" if channel == "tested" else "latest")


def compare_installed(kind: str, installed: str | None, check: dict[str, Any]) -> dict[str, Any]:
    """Separate 'a newer version exists' from 'installed is outside the product's supported range'."""
    latest = (check.get("latest") or {}).get("version")
    tested = (check.get("tested") or {}).get("version")
    out: dict[str, Any] = {"state": "unknown", "updateAvailable": False, "newerExists": False, "recommendedChannel": None}
    if check.get("status") == "manual":
        out["state"] = "manual"
        return out
    if installed is None:
        out["state"] = "unknown" if check.get("status") != "ok" else "not_installed"
        out["recommendedChannel"] = "tested" if tested else ("latest" if latest else None)
        return out
    if latest is None:
        return out
    behind_tested = tested is not None and compare_versions(installed, tested, kind) == -1
    # Below the newest tested build: recommend that one; at/above it: the newest overall build is the only update
    channel = "tested" if behind_tested else "latest"
    target = tested if behind_tested else latest
    cmp_target = compare_versions(installed, target, kind)
    if cmp_target is None:
        return out
    out["recommendedChannel"] = channel
    out["updateAvailable"] = cmp_target == -1
    out["newerExists"] = compare_versions(installed, latest, kind) == -1
    out["state"] = "update_available" if out["updateAvailable"] else "up_to_date"
    return out


def describe_action(kind: str) -> dict[str, Any]:
    """What the per-app update button will do on this machine (honest about what cannot be automated)."""
    host, arch = host_platform()
    spec = EDITOR_SPECS[kind]  # type: ignore[index]
    if kind == "blender":
        if blender_asset_name("0.0.0", host, arch):
            return {"type": "managed_install", "label": tr("下载并安装到应用目录"), "available": True}
        return {"type": "open_page", "label": tr("前往官网下载"), "available": True, "url": spec["downloadUrl"],
                "reason": tr("Blender 官方未提供 {host}/{arch} 的便携包", host=host, arch=arch)}
    if kind == "godot":
        if godot_asset_candidates("0.0", host, arch):
            return {"type": "managed_install", "label": tr("下载并安装到应用目录"), "available": True}
        return {"type": "open_page", "label": tr("前往官网下载"), "available": True, "url": spec["downloadUrl"],
                "reason": tr("Godot 官方未提供 {host}/{arch} 的便携包", host=host, arch=arch)}
    if kind == "unity":
        return {"type": "open_hub", "label": tr("在 Unity Hub 中安装"), "available": True, "url": spec["downloadUrl"],
                "reason": tr("Unity 无法静默安装，将通过 Unity Hub 深链接打开该版本的安装页面")}
    if host == "linux":
        return {"type": "open_page", "label": tr("前往官网下载"), "available": True, "url": spec["downloadUrl"],
                "reason": tr("Linux 上没有 Epic Games Launcher，请从官网获取")}
    return {"type": "open_launcher", "label": tr("打开 Epic Games Launcher"), "available": True, "url": spec["downloadUrl"],
            "reason": tr("Unreal 无法静默安装，请在启动器的「库 → 引擎版本」中更新")}


def get_update_status(store: Any = None, *, check: bool = False, force: bool = False,
                      kinds: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Per-editor status. check=False never touches the network (cache only)."""
    latest = check_latest(store, kinds, force=force) if check else cached_latest(store)
    out: dict[str, dict[str, Any]] = {}
    for kind in EDITOR_ORDER:
        if kinds is not None and kind not in kinds:
            continue
        info = editors.discover_editor(kind, store=store, probe_version=True)
        rec = latest[kind]
        cmp = compare_installed(kind, info["versionNumber"] if info["available"] else None, rec)
        if info["available"] and not info["versionNumber"] and cmp["state"] == "not_installed":
            cmp["state"] = "unknown"  # found on disk but the version could not be read
        job_id = _active_job_id(kind)
        out[kind] = {
            **info,
            "check": rec,
            **cmp,
            "action": describe_action(kind),
            "installRoot": str(editors.managed_root(store) / kind) if kind in ("blender", "godot") else None,
            "activeJob": get_job(job_id) if job_id else None,
        }
    return out


# ---------------------------------------------------------------------------------------------
# Archive selection (per OS / arch) and checksums
# ---------------------------------------------------------------------------------------------

def blender_asset_name(version: str, host: str, arch: str) -> str | None:
    table = {
        ("linux", "x64"): "blender-{v}-linux-x64.tar.xz",
        ("windows", "x64"): "blender-{v}-windows-x64.zip",
        ("windows", "arm64"): "blender-{v}-windows-arm64.zip",
        ("macos", "arm64"): "blender-{v}-macos-arm64.dmg",
        ("macos", "x64"): "blender-{v}-macos-x64.dmg",  # only exists for older releases; the checksum list decides
    }
    tpl = table.get((host, arch))
    return tpl.format(v=version) if tpl else None


def godot_asset_candidates(version: str, host: str, arch: str) -> list[str]:
    tag = f"{version}-stable"
    table = {
        ("linux", "x64"): [f"Godot_v{tag}_linux.x86_64.zip"],
        ("linux", "arm64"): [f"Godot_v{tag}_linux.arm64.zip"],
        ("windows", "x64"): [f"Godot_v{tag}_win64.exe.zip"],
        ("windows", "arm64"): [f"Godot_v{tag}_windows_arm64.exe.zip"],
        ("macos", "arm64"): [f"Godot_v{tag}_macos.arm64.zip", f"Godot_v{tag}_macos.universal.zip"],
        ("macos", "x64"): [f"Godot_v{tag}_macos.x86_64.zip", f"Godot_v{tag}_macos.universal.zip"],
    }
    return table.get((host, arch), [])


def parse_checksums(text: str) -> dict[str, str]:
    """'<hex>  <file>' / '<hex> *<file>' lines (sha256sum / sha512sum format)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"^([0-9a-fA-F]{32,128})\s+\*?(\S.*?)\s*$", line)
        if m:
            out[posixpath.basename(m.group(2))] = m.group(1).lower()
    return out


def plan_install(kind: str, version: str, host: str | None = None, arch: str | None = None) -> dict[str, Any]:
    """Resolve archive name, URL and upstream checksum for one version (network: the checksum list only)."""
    host_, arch_ = (host, arch) if host and arch else host_platform()
    if parse_version(version, kind) is None:
        raise Problem(422, tr("无效的版本号：{version}", version=version))
    if kind == "blender":
        v = normalize_version(version, "blender") or version
        major, minor = (series_of(v, "blender") or (0, 0))
        name = blender_asset_name(v, host_, arch_)
        base = f"{BLENDER_RELEASE_INDEX}Blender{major}.{minor}/"
        checksum_url, algo = f"{base}blender-{v}.sha256", "sha256"
        names = [name] if name else []
    elif kind == "godot":
        v = normalize_version(version, "godot") or version
        base = f"{GODOT_DOWNLOAD_BASE}{v}-stable/"
        checksum_url, algo = f"{base}SHA512-SUMS.txt", "sha512"
        names = godot_asset_candidates(v, host_, arch_)
    else:
        raise Problem(422, tr("该编辑器不支持应用内托管安装"))
    if not names:
        raise Problem(422, tr("官方没有提供适用于 {host_}/{arch_} 的 {name} 便携包，请前往官网下载", host_=host_, arch_=arch_, name=EDITOR_SPECS[kind]['name']))  # type: ignore[index]
    try:
        sums = parse_checksums(_http_get(checksum_url).decode("utf-8", "replace"))
    except FetchError as exc:
        raise Problem(502, tr("无法获取官方校验和（{exc}），为安全起见已取消安装", exc=exc)) from None
    for name in names:
        if name in sums:
            return {"kind": kind, "version": v, "filename": name, "url": base + name, "algo": algo,
                    "checksum": sums[name], "checksumUrl": checksum_url, "host": host_, "arch": arch_}
    raise Problem(404, tr("官方校验和清单中没有 {file}，该版本可能尚未发布适用于当前系统的包", file=names[0]))


# ---------------------------------------------------------------------------------------------
# Managed install (download -> verify -> safe extract -> atomic move -> point saved path at it)
# ---------------------------------------------------------------------------------------------

class _Cancelled(Exception):
    pass


def _within(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _safe_rmtree(root: Path, target: Path) -> None:
    """Delete a directory only if it lives strictly inside the managed root (never a user's own install)."""
    if target.resolve() == root.resolve() or not _within(root, target):
        raise RuntimeError(f"refusing to delete outside the managed directory: {target}")
    shutil.rmtree(target, ignore_errors=True)


def _safe_member_path(dest: Path, name: str) -> Path:
    norm = posixpath.normpath(name.replace("\\", "/"))
    parts = norm.split("/")
    if norm.startswith("/") or ".." in parts or re.match(r"^[A-Za-z]:", norm):
        raise Problem(422, tr("压缩包包含不安全的路径：{name}", name=name))
    target = dest.joinpath(*[p for p in parts if p not in ("", ".")])
    if not _within(dest, target.parent):
        raise Problem(422, tr("压缩包包含不安全的路径：{name}", name=name))
    return target


def _check_link(dest: Path, link_path: Path, link_target: str, *, from_root: bool = False) -> None:
    """A symlink target is relative to the link's folder; a tar hardlink target is relative to the archive root."""
    if posixpath.isabs(link_target) or re.match(r"^[A-Za-z]:", link_target):
        raise Problem(422, tr("压缩包包含指向外部的链接：{link_target}", link_target=link_target))
    base = dest if from_root else link_path.parent
    if not _within(dest, Path(os.path.normpath(base / link_target))):
        raise Problem(422, tr("压缩包包含指向外部的链接：{link_target}", link_target=link_target))


def extract_zip(archive: Path, dest: Path, progress: Callable[[float], None], cancel: threading.Event) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        total = sum(i.file_size for i in infos)
        if total > MAX_EXTRACT_BYTES:
            raise Problem(422, tr("压缩包解压后体积异常，已中止"))
        done = 0
        for info in infos:
            if cancel.is_set():
                raise _Cancelled()
            target = _safe_member_path(dest, info.filename)
            mode = (info.external_attr >> 16) & 0xFFFF
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if stat.S_ISLNK(mode):
                link = zf.read(info).decode("utf-8", "replace")
                _check_link(dest, target, link)
                os.symlink(link, target)
                continue
            with zf.open(info) as src, open(target, "wb") as dst:
                while True:
                    chunk = src.read(DOWNLOAD_CHUNK)
                    if not chunk:
                        break
                    dst.write(chunk)
                    done += len(chunk)
                    if done > MAX_EXTRACT_BYTES:
                        raise Problem(422, tr("压缩包解压后体积异常，已中止"))
            if mode:
                os.chmod(target, (mode & 0o777) | 0o600)
            progress(done / total if total else 1.0)


def extract_tar(archive: Path, dest: Path, progress: Callable[[float], None], cancel: threading.Event) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    size = max(archive.stat().st_size, 1)
    total = 0
    with open(archive, "rb") as raw, tarfile.open(fileobj=raw, mode="r:*") as tf:
        for member in tf:
            if cancel.is_set():
                raise _Cancelled()
            target = _safe_member_path(dest, member.name)
            if member.issym() or member.islnk():
                _check_link(dest, target, member.linkname, from_root=member.islnk())
            elif not (member.isfile() or member.isdir()):
                raise Problem(422, tr("压缩包包含不支持的文件类型：{name}", name=member.name))
            total += max(member.size, 0)
            if total > MAX_EXTRACT_BYTES:
                raise Problem(422, tr("压缩包解压后体积异常，已中止"))
            tf.extract(member, dest, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
            progress(min(raw.tell() / size, 1.0))


def extract_dmg(archive: Path, dest: Path, progress: Callable[[float], None], cancel: threading.Event) -> None:
    """macOS only: mount read-only, copy the .app bundle(s), detach. Needs hdiutil (always present on macOS)."""
    mount = dest.parent / (dest.name + "-mnt")
    mount.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["hdiutil", "attach", "-nobrowse", "-readonly", "-noverify", "-noautoopen", "-mountpoint", str(mount), str(archive)],
                       check=True, capture_output=True, timeout=180, stdin=subprocess.DEVNULL)
        apps = [p for p in mount.iterdir() if p.suffix == ".app"]
        if not apps:
            raise Problem(422, tr("dmg 中没有找到 .app"))
        for i, app in enumerate(apps):
            if cancel.is_set():
                raise _Cancelled()
            shutil.copytree(app, dest / app.name, symlinks=True)
            progress((i + 1) / len(apps))
    except subprocess.SubprocessError as exc:
        raise Problem(500, tr("挂载 dmg 失败：{exc}", exc=exc)) from None
    finally:
        subprocess.run(["hdiutil", "detach", str(mount), "-force"], capture_output=True, timeout=60, stdin=subprocess.DEVNULL, check=False)
        shutil.rmtree(mount, ignore_errors=True)


def _extract(archive: Path, dest: Path, progress: Callable[[float], None], cancel: threading.Event) -> None:
    name = archive.name.lower()
    if name.endswith(".zip"):
        extract_zip(archive, dest, progress, cancel)
    elif name.endswith((".tar.xz", ".tar.gz", ".tgz", ".tar.bz2")):
        extract_tar(archive, dest, progress, cancel)
    elif name.endswith(".dmg"):
        extract_dmg(archive, dest, progress, cancel)
    else:
        raise Problem(422, tr("不支持的压缩包格式：{name}", name=archive.name))


def _hash_file(path: Path, algo: str, cancel: threading.Event) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            if cancel.is_set():
                raise _Cancelled()
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, progress: Callable[[int, int], None], cancel: threading.Event) -> Path:
    """Resumable download into <dest>.part, then atomic rename to dest. Returns dest."""
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(2):
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            resp = _open_stream(url, headers, timeout=20)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and attempt == 0:  # our partial file is no longer valid for the server
                part.unlink(missing_ok=True)
                continue
            raise FetchError(f"HTTP {exc.code}") from None
        with resp:
            status = getattr(resp, "status", 200)
            length = int(resp.headers.get("Content-Length") or 0)
            if status == 206 and offset:
                total = offset + length
                mode = "ab"
            else:
                offset, total, mode = 0, length, "wb"
            _check_disk(dest.parent, total)
            done = offset
            try:
                with open(part, mode) as fh:
                    while True:
                        if cancel.is_set():
                            raise _Cancelled()
                        chunk = resp.read(DOWNLOAD_CHUNK)
                        if not chunk:
                            break
                        fh.write(chunk)
                        done += len(chunk)
                        progress(done, total)
            except (OSError, urllib.error.URLError) as exc:
                raise FetchError(tr("下载中断，可重试以断点续传：{exc}", exc=exc)) from None
        if total and done != total:
            raise FetchError(tr("下载不完整，可重试以断点续传"))
        os.replace(part, dest)
        return dest
    raise FetchError(tr("下载失败"))


def _check_disk(directory: Path, archive_bytes: int) -> None:
    if not archive_bytes:
        return
    free = shutil.disk_usage(directory).free
    if free < archive_bytes * 4:
        raise Problem(507, tr("磁盘空间不足：需要约 {required_mb} MB，可用 {available_mb} MB", required_mb=archive_bytes * 4 // 2 ** 20, available_mb=free // 2 ** 20))


def _content_root(staging: Path, kind: EditorKind) -> Path:
    """Archives wrap everything in one top-level folder (blender-5.2.5-linux-x64/); .app bundles sit at the top."""
    if editors.managed_exe_in(kind, staging):
        return staging
    children = [c for c in staging.iterdir() if not c.name.startswith(".")]
    if len(children) == 1 and children[0].is_dir() and editors.managed_exe_in(kind, children[0]):
        return children[0]
    raise Problem(422, tr("解压后没有找到可执行文件，安装包结构异常"))


def _managed_manifest_path(store: Any) -> Path:
    return editors.managed_root(store) / "managed.json"


def _managed_editors(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Problem(500, tr("无法读取托管编辑器清单文件：{exc}", exc=exc)) from exc
    if not isinstance(data, dict):
        raise Problem(500, tr("托管编辑器清单文件格式无效"))
    return data


def _record_managed(store: Any, kind: str, version: str, exe: Path, previous_saved: str | None) -> None:
    path = _managed_manifest_path(store)
    data = damaged_files.for_saving(store, path, lambda: _managed_editors(path))
    data.setdefault(kind, {})[version] = {
        "path": str(exe),
        "installedAt": _iso(time.time()),
        "previousSavedPath": previous_saved,
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _set_job(job_id: str, **fields: Any) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None:
            job.update(fields)
            job["updatedAt"] = _iso(time.time())


def _active_job_id(kind: str) -> str | None:
    with _JOBS_LOCK:
        return _ACTIVE_JOB.get(kind)


def get_job(job_id: str) -> dict[str, Any] | None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        return dict(job) if job else None


def cancel_job(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        ev = _JOB_CANCEL.get(job_id)
        job = _JOBS.get(job_id)
    if job is None or ev is None:
        raise Problem(404, tr("找不到该更新任务"))
    ev.set()
    return get_job(job_id) or {}


def _run_install(store: Any, job_id: str, kind: EditorKind, version: str, cancel: threading.Event) -> None:
    root = editors.managed_root(store)
    staging: Path | None = None
    try:
        _set_job(job_id, state="resolving", message=tr("正在获取官方下载地址与校验和…"))
        plan = plan_install(kind, version)
        version = plan["version"]
        final = root / kind / version
        _set_job(job_id, version=version, filename=plan["filename"], url=plan["url"])
        if final.exists():
            exe = editors.managed_exe_in(kind, final)
            if exe is None:
                raise Problem(409, tr("目录已存在但内容不完整，请手动检查后删除：{final}", final=final))
            _set_job(job_id, state="finalizing", message=tr("该版本已在应用目录中，直接启用"))
        else:
            downloads = root / ".downloads"
            archive = downloads / plan["filename"]
            if archive.is_file() and _hash_file(archive, plan["algo"], cancel) == plan["checksum"]:
                _set_job(job_id, state="verifying", message=tr("已找到校验通过的安装包，跳过下载"))
            else:
                archive.unlink(missing_ok=True)
                _set_job(job_id, state="downloading", message=tr("正在下载…"))

                def on_bytes(done: int, total: int) -> None:
                    _set_job(job_id, bytesDone=done, bytesTotal=total, percent=round(done * 100 / total, 1) if total else None)

                download_file(plan["url"], archive, on_bytes, cancel)
                _set_job(job_id, state="verifying", message=tr("正在校验 {algo}…", algo=plan["algo"].upper()), percent=100.0)
                if _hash_file(archive, plan["algo"], cancel) != plan["checksum"]:
                    archive.unlink(missing_ok=True)
                    raise Problem(422, tr("安装包校验失败（与官方校验和不一致），已删除，请重试"))
            staging = root / ".staging" / f"{kind}-{version}-{secrets.token_hex(4)}"
            _set_job(job_id, state="extracting", message=tr("正在解压…"), percent=0.0)
            _extract(archive, staging, lambda f: _set_job(job_id, percent=round(f * 100, 1)), cancel)
            content = _content_root(staging, kind)
            _set_job(job_id, state="finalizing", message=tr("正在安装…"))
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.exists():
                raise Problem(409, tr("目标目录已存在，已拒绝覆盖：{final}", final=final))
            os.rename(content, final)  # same filesystem (both under the managed root): atomic, never overwrites
            exe = editors.managed_exe_in(kind, final)
            if exe is None:
                raise Problem(500, tr("安装后找不到可执行文件"))
            if editors._host_os() != "windows":
                exe.chmod(exe.stat().st_mode | 0o755)  # some zips do not carry the executable bit
            installed = editors._probe_version(kind, exe)
            if installed is None:
                _safe_rmtree(root, final)
                raise Problem(500, tr("安装的程序无法运行（--version 无输出），已回滚"))
        previous = editors.load_saved_editors(store).get(kind)
        editors.save_editor_override(store, kind, str(exe))
        _record_managed(store, kind, version, exe, previous)
        env_var = "ASSET_STUDIO_" + kind.upper()
        warning = tr("环境变量 {env_var} 仍在生效并覆盖了这次安装，请移除后重启", env_var=env_var) if (os.environ.get(env_var) or "").strip() else None
        _set_job(job_id, state="done", percent=100.0, path=str(exe), message=tr("已安装 {version} 并设为当前使用的 {name}", version=version, name=EDITOR_SPECS[kind]['name']),
                 previousSavedPath=previous, warning=warning)
    except _Cancelled:
        _set_job(job_id, state="cancelled", message=tr("已取消（已下载的部分会保留，下次可断点续传）"))
    except Problem as exc:
        _set_job(job_id, state="error", error=str(exc), message=str(exc))
    except FetchError as exc:
        _set_job(job_id, state="error", error=str(exc), message=str(exc))
    except Exception as exc:
        _set_job(job_id, state="error", error=f"{type(exc).__name__}: {exc}", message=tr("安装失败：{exc}", exc=exc))
    finally:
        if staging is not None and staging.exists():
            try:
                _safe_rmtree(root, staging)
            except RuntimeError:
                pass
        with _JOBS_LOCK:
            if _ACTIVE_JOB.get(kind) == job_id:
                _ACTIVE_JOB.pop(kind, None)


def start_install(store: Any, kind: str, channel: str = "tested", version: str | None = None) -> dict[str, Any]:
    """Begin a managed install in a background thread; the caller polls get_job()."""
    if kind not in ("blender", "godot"):
        raise Problem(422, tr("{kind} 不支持应用内托管安装", kind=kind))
    if channel not in ("tested", "latest"):
        raise Problem(422, tr("channel 必须为 tested 或 latest"))
    target = version
    if target is None:
        rec = check_latest(store, [kind])[kind]
        picked = _target_version(rec, channel) or _target_version(rec, "latest")
        if not picked:
            raise Problem(503, rec.get("error") or tr("无法确定最新版本（可能处于离线状态），请联网后重试"))
        target = picked["version"]
    if parse_version(target, kind) is None:
        raise Problem(422, tr("无效的版本号：{target}", target=target))
    job_id = secrets.token_hex(8)
    with _JOBS_LOCK:
        if kind in _ACTIVE_JOB:
            raise Problem(409, tr("{name} 已有进行中的更新任务", name=EDITOR_SPECS[kind]['name']))  # type: ignore[index]
        _ACTIVE_JOB[kind] = job_id
        _JOBS[job_id] = {
            "id": job_id, "kind": kind, "channel": channel, "version": target, "state": "queued", "message": tr("排队中…"),
            "bytesDone": 0, "bytesTotal": 0, "percent": None, "error": None, "warning": None, "path": None,
            "createdAt": _iso(time.time()), "updatedAt": _iso(time.time()),
        }
        _JOB_CANCEL[job_id] = threading.Event()
        for old in list(_JOBS)[:-MAX_JOB_HISTORY]:
            if _JOBS[old]["state"] in ("done", "error", "cancelled"):
                _JOBS.pop(old, None)
                _JOB_CANCEL.pop(old, None)
        cancel = _JOB_CANCEL[job_id]
    locale = current_locale()

    def install_in_locale() -> None:
        with use_locale(locale):
            _run_install(store, job_id, kind, target, cancel)  # type: ignore[arg-type]

    threading.Thread(target=install_in_locale, name=f"editor-install-{kind}", daemon=True).start()
    return get_job(job_id) or {}


# ---------------------------------------------------------------------------------------------
# Unity / Unreal: open the vendor tool (never silent)
# ---------------------------------------------------------------------------------------------

_OPENABLE_SCHEMES = ("https", "unityhub", "com.epicgames.launcher")


def _open_external(url: str) -> bool:
    """Ask the OS to open a URL / deep link in the user's session. False if nothing handled it."""
    scheme = urlparse(url).scheme.lower()
    if scheme not in _OPENABLE_SCHEMES:
        return False
    host = editors._host_os()
    try:
        if host == "windows":
            os.startfile(url)  # type: ignore[attr-defined]
            return True
        opener = "open" if host == "macos" else "xdg-open"
        if not shutil.which(opener):
            return False
        proc = subprocess.Popen([opener, url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            return proc.wait(timeout=4) == 0
        except subprocess.TimeoutExpired:
            return True  # still running = handler launched
    except OSError:
        return False


def open_vendor_update(store: Any, kind: str, channel: str = "tested") -> dict[str, Any]:
    """Unity: Unity Hub deep link to the chosen release. Unreal: Epic Games Launcher (Linux: the download page)."""
    if kind not in ("unity", "unreal"):
        raise Problem(422, tr("{kind} 请使用应用内更新", kind=kind))
    spec = EDITOR_SPECS[kind]  # type: ignore[index]
    page = spec["downloadUrl"]
    host = editors._host_os()
    if kind == "unity":
        rec = check_latest(store, ["unity"])["unity"]
        picked = _target_version(rec, channel) or _target_version(rec, "latest")
        hub_url = (picked or {}).get("hubUrl")
        if hub_url and re.match(r"^unityhub://\d{4}\.\d+\.\d+[abfp]\d+(?:c\d+)?/[0-9a-f]{12}$", hub_url):
            if _open_external(hub_url):
                return {"type": "open_hub", "opened": True, "url": hub_url, "version": picked["version"],
                        "message": tr("已在 Unity Hub 中打开 {version} 的安装页面，请在 Hub 中确认安装", version=picked['version'])}
        opened = _open_external(page)
        return {"type": "open_page", "opened": opened, "url": page, "version": (picked or {}).get("version"),
                "message": tr("未能调起 Unity Hub，已打开官方下载页") if opened else tr("无法自动打开，请手动访问官方下载页")}
    if host == "windows":
        if _open_external("com.epicgames.launcher://"):
            return {"type": "open_launcher", "opened": True, "url": "com.epicgames.launcher://",
                    "message": tr("已打开 Epic Games Launcher，请在「库 → 引擎版本」中更新 Unreal Engine")}
    elif host == "macos":
        try:
            if subprocess.run(["open", "-a", "Epic Games Launcher"], capture_output=True, timeout=10, stdin=subprocess.DEVNULL).returncode == 0:
                return {"type": "open_launcher", "opened": True, "url": None,
                        "message": tr("已打开 Epic Games Launcher，请在「库 → 引擎版本」中更新 Unreal Engine")}
        except (OSError, subprocess.SubprocessError):
            pass
    opened = _open_external(page)
    return {"type": "open_page", "opened": opened, "url": page,
            "message": tr("已打开 Unreal Engine 官方下载页") if opened else tr("无法自动打开，请手动访问官方下载页")}


def start_update(store: Any, kind: str, channel: str = "tested") -> dict[str, Any]:
    """Single entry point for the UI's per-app update button."""
    if kind not in EDITOR_SPECS:
        raise Problem(422, tr("不支持的编辑器类型：{kind}", kind=kind))
    if kind in ("blender", "godot"):
        host, arch = host_platform()
        if not (blender_asset_name("0.0.0", host, arch) if kind == "blender" else godot_asset_candidates("0.0", host, arch)):
            page = EDITOR_SPECS[kind]["downloadUrl"]  # type: ignore[index]
            opened = _open_external(page)
            return {"kind": "page", "result": {"type": "open_page", "opened": opened, "url": page,
                                               "message": tr("当前系统没有官方便携包，已打开官方下载页")}}
        return {"kind": "job", "job": start_install(store, kind, channel)}
    return {"kind": "opened", "result": open_vendor_update(store, kind, channel)}
