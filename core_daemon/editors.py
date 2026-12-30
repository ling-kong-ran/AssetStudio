"""Unified local external editor discovery (Windows registry/Steam, macOS app bundles, Linux PATH/opt/snap/flatpak), version probing and persisted user overrides."""
from __future__ import annotations

import glob
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Literal

from . import damaged_files
from .editor_versions import normalize_version, parse_version, support_summary
from .i18n import tr
from .store import Problem, default_root

EditorKind = Literal["blender", "godot", "unity", "unreal"]

EDITOR_ORDER: tuple[EditorKind, ...] = ("blender", "godot", "unity", "unreal")

EDITOR_SPECS: dict[EditorKind, dict[str, Any]] = {
    "blender": {
        "id": "blender",
        "name": "Blender",
        "required": True,
        "recommended": "4.2+ / 5.x LTS",
        "downloadUrl": "https://www.blender.org/download/",
        "purpose": "四边面重拓扑、AI 五官环形布线、PBR 烘焙、减面 LOD、武器挂装、骨架体检与 UE5 FBX 转换",
        # min: the "4.2+" recommendation above; tested: agent modelling measured on Blender 5.2.2 LTS
        "supported": {"min": "4.2", "tested": "5.2", "note": "最低 4.2；开发与实测基于 5.2.x LTS"},
        "exeNames": ("blender.exe", "blender") if os.name == "nt" else ("blender", "Blender"),
    },
    "godot": {
        "id": "godot",
        "name": "Godot Engine",
        "required": False,
        "recommended": "4.2+",
        "downloadUrl": "https://godotengine.org/download/",
        "purpose": "一键将模型/特效/动作导入 Godot 工程（可选）",
        # min: the "4.2+" recommendation above; tested: headless effect runs on Godot 4.7.2
        "supported": {"min": "4.2", "tested": "4.7", "note": "最低 4.2（沿用推荐版本，未逐版验证）；实测 4.7.2"},
        "exeNames": ("godot.exe", "Godot_v4.exe", "godot") if os.name == "nt" else ("godot", "godot4", "Godot"),
    },
    "unity": {
        "id": "unity",
        "name": "Unity Editor",
        "required": False,
        "recommended": "2022 LTS / Unity 6",
        "downloadUrl": "https://unity.com/download",
        "purpose": "一键将模型/特效/动作导入 Unity 工程（可选）",
        # min: the "2022 LTS / Unity 6" recommendation above; tested: bridges/unity header + effect runs on 6000.3.27f1
        "supported": {"min": "2022.3", "tested": "6000.3", "note": "桥接脚本与特效实测基于 Unity 6000.3（含 glTFast）；2022.3 为推荐下限，未逐版验证"},
        "exeNames": ("Unity.exe", "Unity") if os.name == "nt" else ("Unity",),
    },
    "unreal": {
        "id": "unreal",
        "name": "Unreal Engine 5",
        "required": False,
        "recommended": "UE 5.3+",
        "downloadUrl": "https://www.unrealengine.com/download",
        "purpose": "一键导入 UE5 工程（可选；不指定工程时只生成 UE5 交换包）",
        # min: the "UE 5.3+" recommendation above; tested: bridges/unreal + effect runs on UE 5.8.3
        "supported": {"min": "5.3", "tested": "5.8", "note": "最低 5.3（沿用推荐版本，未逐版验证）；导入脚本与特效实测基于 UE 5.8.3"},
        "exeNames": ("UnrealEditor-Cmd.exe", "UnrealEditor.exe") if os.name == "nt" else ("UnrealEditor-Cmd", "UnrealEditor"),
    },
}

_VERSION_CACHE: dict[tuple[str, float], str | None] = {}
_VERSION_LOCK = threading.Lock()
_CONFIG_LOCK = threading.Lock()
_BLENDER_VER_RE = re.compile(r"Blender\s+([0-9]+\.[0-9]+(?:\.[0-9]+)?(?:[ \t]+[A-Za-z]+)?)", re.IGNORECASE)


def running_unity() -> dict:
    """Expose only interactive editors and the project root, never the full command line."""
    import psutil

    editors, unavailable = [], []
    for proc in psutil.process_iter(["name"]):
        if proc.info["name"] not in EDITOR_SPECS["unity"]["exeNames"]:
            continue
        try:
            args = proc.cmdline()[1:]
            if "-batchmode" in args or "-b" in args:
                continue
            if "-projectPath" in args:
                path = Path(args[args.index("-projectPath") + 1])
                if not path.is_absolute():
                    path = Path(proc.cwd()) / path
            else:
                path = Path(proc.cwd())
            project = path.resolve()
            if not (project / "ProjectSettings" / "ProjectVersion.txt").is_file():
                unavailable.append(proc.pid)
                continue
            editors.append({"pid": proc.pid, "session": f"{proc.pid}:{proc.create_time()}",
                            "projectPath": str(project)})
        except psutil.NoSuchProcess:
            continue
        except (psutil.Error, OSError, IndexError, ValueError, RuntimeError):
            unavailable.append(proc.pid)
    return {"editors": editors, "unavailable": unavailable}


def _config_path(store: Any = None) -> Path:
    root = Path(store.root) if store is not None and getattr(store, "root", None) else default_root()
    return root / "editors.json"


def _read_config(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Problem(500, tr("无法读取编辑器配置文件：{exc}", exc=exc)) from exc
    if not isinstance(raw, dict):
        raise Problem(500, tr("编辑器配置文件格式无效"))
    return {kind: raw[kind].strip() for kind in EDITOR_ORDER if isinstance(raw.get(kind), str) and raw[kind].strip()}


def load_saved_editors(store: Any = None) -> dict[str, str]:
    try:
        path = _config_path(store)
    except RuntimeError:
        return {}
    with _CONFIG_LOCK:
        saved = _read_config(path)
    if store is None or not hasattr(store, "resolve"):
        return saved
    return {kind: str(store.resolve(value)) for kind, value in saved.items()}


def save_editor_override(store: Any, kind: str, exe_path: str | None) -> dict[str, dict[str, Any]]:
    clean_kind = (kind or "").strip().lower()
    if clean_kind not in EDITOR_SPECS:
        raise Problem(422, tr("不支持的编辑器类型：{kind}", kind=kind))
    spec = EDITOR_SPECS[clean_kind]  # type: ignore[index]

    resolved_str: str | None = None
    if exe_path is not None and str(exe_path).strip():
        candidate = _resolve_candidate(Path(str(exe_path).strip()), spec["exeNames"])
        if candidate is None:
            raise Problem(422, tr("未找到有效的 {name} 可执行文件：{exe_path}", name=spec['name'], exe_path=exe_path))
        resolved_str = str(candidate)

    cfg_path = _config_path(store)
    with _CONFIG_LOCK:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        current = damaged_files.for_saving(store, cfg_path, lambda: _read_config(cfg_path))
        if resolved_str:
            current[clean_kind] = resolved_str
        else:
            current.pop(clean_kind, None)
        cfg_path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")

    return list_editors(store)


def _host_os() -> str:
    if os.name == "nt":
        return "windows"
    return "macos" if sys.platform == "darwin" else "linux"


def _resolve_candidate(p: Path, exe_names: tuple[str, ...]) -> Path | None:
    try:
        if p.is_file():
            return p.resolve()
        if p.is_dir():
            for name in exe_names:
                cand = p / name
                if cand.is_file():
                    return cand.resolve()
            # macOS application bundle (Blender.app, Godot.app, Unity.app): the binary lives in Contents/MacOS
            macos_dir = p / "Contents" / "MacOS"
            if p.suffix.lower() == ".app" and macos_dir.is_dir():
                for name in exe_names:
                    cand = macos_dir / name
                    if cand.is_file():
                        return cand.resolve()
                others = sorted(f for f in macos_dir.iterdir() if f.is_file() and os.access(f, os.X_OK))
                if others:
                    return others[0].resolve()
    except OSError:
        return None
    return None


_PATH_VERSION_RE = re.compile(r"\d+(?:\.\d+)+")


def _path_version_key(p: Path) -> tuple[tuple[int, ...], str]:
    """Sort key so that .../UE_5.10 outranks .../UE_5.9 and Hub/Editor/6000.3.27f1 outranks 2022.3.1f1."""
    text = str(p)
    tokens = _PATH_VERSION_RE.findall(text)
    nums = tuple(int(x) for x in tokens[-1].split(".")) if tokens else ()
    return nums, text.lower()


def _extract_exe_from_command(cmd: str) -> Path | None:
    if not cmd:
        return None
    text = cmd.strip()
    if text.startswith('"'):
        end = text.find('"', 1)
        if end > 1:
            p = Path(text[1:end])
            if p.is_file():
                return p.resolve()
    for token in text.split():
        cleaned = token.strip('"')
        if cleaned.lower().endswith(".exe"):
            p = Path(cleaned)
            if p.is_file():
                return p.resolve()
    return None


def _discover_windows_registry(kind: EditorKind) -> Path | None:
    if os.name != "nt":
        return None
    try:
        import winreg
    except Exception:
        return None

    spec = EDITOR_SPECS[kind]
    candidates: list[Path] = []

    if kind == "blender":
        # 1. File association for .blend
        for root_key, subkey in (
            (winreg.HKEY_CLASSES_ROOT, r"blendfile\shell\open\command"),
            (winreg.HKEY_CURRENT_USER, r"Software\Classes\blendfile\shell\open\command"),
        ):
            try:
                with winreg.OpenKey(root_key, subkey) as key:
                    val, _ = winreg.QueryValueEx(key, "")
                    if isinstance(val, str):
                        exe = _extract_exe_from_command(val)
                        if exe and exe.name.lower() == "blender.exe":
                            candidates.append(exe)
            except OSError:
                pass
        # 2. Uninstall registry entries (MSI / Official installer on ANY drive or custom path)
        for root_key in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            for sub in (
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
                r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall",
            ):
                try:
                    with winreg.OpenKey(root_key, sub) as parent:
                        count = winreg.QueryInfoKey(parent)[0]
                        for i in range(count):
                            try:
                                name = winreg.EnumKey(parent, i)
                                with winreg.OpenKey(parent, name) as entry:
                                    disp = ""
                                    try:
                                        disp = str(winreg.QueryValueEx(entry, "DisplayName")[0] or "")
                                    except OSError:
                                        continue
                                    if "blender" not in disp.lower():
                                        continue
                                    for field in ("InstallLocation", "DisplayIcon"):
                                        try:
                                            raw = str(winreg.QueryValueEx(entry, field)[0] or "").split(",")[0].strip().strip('"')
                                            if raw:
                                                found = _resolve_candidate(Path(raw), spec["exeNames"])
                                                if found:
                                                    candidates.append(found)
                                        except OSError:
                                            pass
                            except OSError:
                                continue
                except OSError:
                    pass
    elif kind == "unreal":
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\EpicGames\Unreal Engine") as parent:
                count = winreg.QueryInfoKey(parent)[0]
                for i in range(count):
                    try:
                        ver_key = winreg.EnumKey(parent, i)
                        with winreg.OpenKey(parent, ver_key) as entry:
                            inst_dir = str(winreg.QueryValueEx(entry, "InstalledDirectory")[0] or "").strip()
                            if inst_dir:
                                exe = Path(inst_dir) / "Engine" / "Binaries" / "Win64" / "UnrealEditor-Cmd.exe"
                                if exe.is_file():
                                    candidates.append(exe.resolve())
                    except OSError:
                        continue
        except OSError:
            pass
        candidates.extend(_launcher_manifest_candidates())
    elif kind == "unity":
        candidates.extend(_unity_hub_candidates())
    elif kind == "godot":
        for root_key in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                with winreg.OpenKey(root_key, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall") as parent:
                    count = winreg.QueryInfoKey(parent)[0]
                    for i in range(count):
                        try:
                            name = winreg.EnumKey(parent, i)
                            with winreg.OpenKey(parent, name) as entry:
                                disp = str(winreg.QueryValueEx(entry, "DisplayName")[0] or "")
                                if "godot" not in disp.lower():
                                    continue
                                for field in ("InstallLocation", "DisplayIcon"):
                                    try:
                                        raw = str(winreg.QueryValueEx(entry, field)[0] or "").split(",")[0].strip().strip('"')
                                        if raw:
                                            found = _resolve_candidate(Path(raw), spec["exeNames"])
                                            if found:
                                                candidates.append(found)
                                    except OSError:
                                        pass
                        except OSError:
                            continue
            except OSError:
                pass

    if not candidates:
        return None
    # Prefer newest version folder name (e.g. Blender 5.2 > Blender 4.3, UE_5.10 > UE_5.9)
    candidates.sort(key=_path_version_key, reverse=True)
    return candidates[0]


def _discover_disk_scan(kind: EditorKind) -> Path | None:
    if os.name != "nt":
        return None
    # `os.path` says no about a drive that is locked, where `Path` would raise and keep the other drives from being looked at.
    roots = [Path(d + ":/") for d in "CDEFGH" if os.path.isdir(d + ":/")]
    local_app = os.environ.get("LOCALAPPDATA", "")
    extra_roots = [Path(local_app)] if os.path.isdir(local_app) else []

    patterns: dict[EditorKind, list[str]] = {
        "blender": [
            "Program Files/Blender Foundation/Blender*/blender.exe",
            "Program Files/Blender Foundation/blender.exe",
            "Programs/Blender Foundation/Blender*/blender.exe",
            "Program Files (x86)/Steam/steamapps/common/Blender/blender.exe",
            "SteamLibrary/steamapps/common/Blender/blender.exe",
            "Steam/steamapps/common/Blender/blender.exe",
            "bl*/blender.exe",
        ],
        "godot": [
            "Godot*/Godot*_console.exe",
            "Godot*stable*.exe",
            "Program Files/Godot*/Godot*.exe",
            "Program Files (x86)/Steam/steamapps/common/Godot Engine/godot*.exe",
            "SteamLibrary/steamapps/common/Godot Engine/godot*.exe",
        ],
        "unity": [
            "Program Files/Unity/Hub/Editor/*/Editor/Unity.exe",
            "Apps/Unity/Editors/*/Editor/Unity.exe",
        ],
        "unreal": [
            "Program Files/Epic Games/UE_5.*/Engine/Binaries/Win64/UnrealEditor-Cmd.exe",
            "Epic Games/UE_5.*/Engine/Binaries/Win64/UnrealEditor-Cmd.exe",
            "UE_5.*/Engine/Binaries/Win64/UnrealEditor-Cmd.exe",
        ],
    }

    found: list[Path] = []
    for base in roots + extra_roots:
        for pat in patterns[kind]:
            for match in glob.glob(str(base / pat)):
                if os.path.isfile(match):
                    found.append(Path(match).resolve())
    if not found:
        return None
    found.sort(key=_path_version_key, reverse=True)
    return found[0]


def _unity_hub_dir() -> Path | None:
    host = _host_os()
    home = Path.home()
    if host == "windows":
        appdata = os.environ.get("APPDATA", "")
        return Path(appdata) / "UnityHub" if appdata else None
    if host == "macos":
        return home / "Library" / "Application Support" / "UnityHub"
    return Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "UnityHub"


def _unity_editor_exe_in(install_dir: Path) -> Path | None:
    """Locate the Unity binary inside one Hub editor folder (<ver>/Editor/Unity[.exe] or <ver>/Unity.app)."""
    for rel in (("Editor", "Unity.exe"), ("Editor", "Unity"), ("Unity.app", "Contents", "MacOS", "Unity")):
        cand = install_dir.joinpath(*rel)
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    return None


def _unity_hub_candidates() -> list[Path]:
    """Editors registered in Unity Hub (editors.json) plus those under a custom install path (secondaryInstallPath.json)."""
    hub = _unity_hub_dir()
    if hub is None:
        return []
    exe_names = EDITOR_SPECS["unity"]["exeNames"]
    found: list[Path] = []
    hub_json = hub / "editors.json"
    if os.path.isfile(hub_json):
        try:
            data = json.loads(hub_json.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for item in data.values():
                    locs = item.get("location") if isinstance(item, dict) else None
                    if isinstance(locs, list):
                        for loc in locs:
                            hit = _resolve_candidate(Path(str(loc)), exe_names)
                            if hit:
                                found.append(hit)
        except Exception:
            pass
    secondary = hub / "secondaryInstallPath.json"
    if os.path.isfile(secondary):
        try:
            base = json.loads(secondary.read_text(encoding="utf-8"))
            if isinstance(base, str) and base.strip():
                for child in sorted(Path(base).glob("*")):
                    hit = _unity_editor_exe_in(child)
                    if hit:
                        found.append(hit)
        except Exception:
            pass
    return found


def _unreal_exe_in(engine_root: Path) -> Path | None:
    """Locate UnrealEditor-Cmd (preferred, headless) or the editor itself under <root>/Engine/Binaries/<platform>."""
    rels = (
        ("Engine", "Binaries", "Win64", "UnrealEditor-Cmd.exe"),
        ("Engine", "Binaries", "Linux", "UnrealEditor-Cmd"),
        ("Engine", "Binaries", "Mac", "UnrealEditor-Cmd"),
        ("Engine", "Binaries", "Mac", "UnrealEditor.app", "Contents", "MacOS", "UnrealEditor"),
        ("Engine", "Binaries", "Win64", "UnrealEditor.exe"),
    )
    for rel in rels:
        cand = engine_root.joinpath(*rel)
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    return None


def _launcher_manifest_candidates() -> list[Path]:
    """Unreal installs recorded by the Epic Games Launcher (LauncherInstalled.dat), wherever the user put them."""
    host = _host_os()
    home = Path.home()
    if host == "windows":
        manifests = [Path(os.environ.get("PROGRAMDATA", "C:/ProgramData")) / "Epic" / "UnrealEngineLauncher" / "LauncherInstalled.dat"]
    elif host == "macos":
        manifests = [
            home / "Library" / "Application Support" / "Epic" / "UnrealEngineLauncher" / "LauncherInstalled.dat",
            Path("/Users/Shared/Epic Games/UnrealEngineLauncher/LauncherInstalled.dat"),
        ]
    else:
        manifests = [home / ".config" / "Epic" / "UnrealEngineLauncher" / "LauncherInstalled.dat"]
    found: list[Path] = []
    for manifest in manifests:
        try:
            if not manifest.is_file():
                continue
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = data.get("InstallationList") if isinstance(data, dict) else None
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict) or not str(item.get("AppName", "")).upper().startswith("UE_5"):
                continue
            hit = _unreal_exe_in(Path(str(item.get("InstallLocation") or "")))
            if hit:
                found.append(hit)
    return found


def _steam_common_dirs(home: Path) -> list[str]:
    if _host_os() == "macos":
        roots = [home / "Library" / "Application Support" / "Steam"]
    else:
        roots = [
            home / ".steam" / "steam",
            home / ".local" / "share" / "Steam",
            home / ".var" / "app" / "com.valvesoftware.Steam" / ".local" / "share" / "Steam",
        ]
    return [f"{r}/steamapps/common" for r in roots]


def _posix_scan_patterns(kind: EditorKind, host: str, home: Path) -> list[str]:
    h = str(home)
    steam = _steam_common_dirs(home)
    if host == "macos":
        apps = ["/Applications", f"{h}/Applications"]
        mac: dict[EditorKind, list[str]] = {
            "blender": [f"{a}/Blender*.app/Contents/MacOS/Blender" for a in apps]
            + [f"{s}/Blender/Blender.app/Contents/MacOS/Blender" for s in steam],
            "godot": [f"{a}/Godot*.app/Contents/MacOS/Godot" for a in apps]
            + [f"{s}/Godot Engine/Godot.app/Contents/MacOS/Godot" for s in steam],
            "unity": [f"{a}/Unity/Hub/Editor/*/Unity.app/Contents/MacOS/Unity" for a in apps]
            + [f"{a}/Unity/Unity.app/Contents/MacOS/Unity" for a in apps],
            "unreal": [
                f"{base}/UE_5.*/Engine/Binaries/Mac/{tail}"
                for base in ("/Users/Shared/Epic Games", f"{h}/Epic Games", "/Applications/Epic Games")
                for tail in ("UnrealEditor-Cmd", "UnrealEditor.app/Contents/MacOS/UnrealEditor")
            ],
        }
        return mac[kind]
    linux: dict[EditorKind, list[str]] = {
        "blender": [
            "/opt/blender*/blender", "/opt/Blender*/blender", "/usr/local/blender*/blender",
            f"{h}/blender*/blender", f"{h}/Applications/blender*/blender", f"{h}/.local/blender*/blender",
            f"{h}/.local/share/blender*/blender", f"{h}/.local/bin/blender",
            "/snap/bin/blender",
            "/var/lib/flatpak/exports/bin/org.blender.Blender", f"{h}/.local/share/flatpak/exports/bin/org.blender.Blender",
        ] + [f"{s}/Blender/blender" for s in steam],
        "godot": [
            "/opt/godot*/godot*", "/opt/Godot*/Godot*", "/opt/godot*", "/opt/Godot*", "/usr/local/bin/godot*",
            f"{h}/.local/bin/godot*", f"{h}/.local/bin/Godot*", f"{h}/Applications/Godot*", f"{h}/Applications/godot*",
            f"{h}/godot*/Godot*", f"{h}/.local/share/godot*/Godot*",
            "/snap/bin/godot*",
            "/var/lib/flatpak/exports/bin/org.godotengine.Godot", f"{h}/.local/share/flatpak/exports/bin/org.godotengine.Godot",
        ] + [f"{s}/Godot Engine/godot*" for s in steam],
        "unity": [
            f"{h}/Unity/Hub/Editor/*/Editor/Unity", "/opt/Unity/Hub/Editor/*/Editor/Unity",
            "/opt/Unity/Editor/Unity", "/opt/unity*/Editor/Unity", f"{h}/Unity/Editor/Unity",
        ],
        "unreal": [
            f"{base}/Engine/Binaries/Linux/UnrealEditor-Cmd"
            for base in (
                "/opt/UnrealEngine*", "/opt/UE_5.*", "/opt/Epic Games/UE_5.*", f"{h}/UnrealEngine*", f"{h}/UE_5.*",
                f"{h}/Epic Games/UE_5.*", f"{h}/Epic/UE_5.*", f"{h}/.local/share/Epic/UE_5.*",
            )
        ],
    }
    return linux[kind]


def _discover_posix_scan(kind: EditorKind) -> Path | None:
    """macOS /Applications + Unity Hub + Epic Shared dir; Linux /opt, ~/.local, snap, flatpak, Steam, Unity Hub."""
    host = _host_os()
    if host == "windows":
        return None
    found: list[Path] = []
    for pat in _posix_scan_patterns(kind, host, Path.home()):
        for match in glob.glob(pat):
            p = Path(match)
            try:
                if p.is_file() and os.access(p, os.X_OK):
                    found.append(p.resolve())
            except OSError:
                continue
    if kind == "unity":
        found.extend(_unity_hub_candidates())
    elif kind == "unreal":
        found.extend(_launcher_manifest_candidates())
    if not found:
        return None
    found.sort(key=_path_version_key, reverse=True)
    return found[0]


# ---- AssetStudio-managed installs (downloaded by editor_updates.py into <data dir>/editors/<kind>/<version>/) ----

def managed_root(store: Any = None) -> Path:
    root = Path(store.root) if store is not None and getattr(store, "root", None) else default_root()
    return root / "editors"


def managed_exe_in(kind: EditorKind, install_dir: Path) -> Path | None:
    """Executable inside one managed install directory (only Blender and Godot are ever managed)."""
    host = _host_os()
    try:
        if kind == "blender":
            rels = {"windows": ["blender.exe"], "macos": ["Blender.app/Contents/MacOS/Blender"], "linux": ["blender"]}[host]
            for rel in rels:
                cand = install_dir / rel
                if cand.is_file():
                    return cand.resolve()
        elif kind == "godot":
            if host == "windows":
                # the *_console.exe build is the one that prints --version to stdout, so prefer it
                for pattern in ("Godot*_console.exe", "Godot*.exe", "godot*.exe"):
                    hits = sorted(install_dir.glob(pattern))
                    if hits:
                        return hits[0].resolve()
            elif host == "macos":
                cand = install_dir / "Godot.app" / "Contents" / "MacOS" / "Godot"
                if cand.is_file():
                    return cand.resolve()
            else:
                for pattern in ("Godot_v*", "godot*"):
                    for hit in sorted(install_dir.glob(pattern)):
                        if hit.is_file() and not hit.name.lower().endswith((".zip", ".txt", ".sha512", ".sha256")):
                            return hit.resolve()
    except OSError:
        return None
    return None


def discover_managed(kind: EditorKind, store: Any = None) -> Path | None:
    """Newest app-managed install of this editor, if any."""
    try:
        base = managed_root(store) / kind
    except RuntimeError:
        return None
    try:
        if not base.is_dir():
            return None
        dirs = [d for d in base.iterdir() if d.is_dir() and not d.name.startswith(".")]
    except OSError:
        return None
    dirs.sort(key=lambda d: parse_version(d.name, kind) or (0, 0, 0, 0, 0), reverse=True)
    for d in dirs:
        hit = managed_exe_in(kind, d)
        if hit is not None:
            return hit
    return None


def is_managed_path(exe: Path | str | None, store: Any = None) -> bool:
    if not exe:
        return False
    try:
        Path(exe).resolve().relative_to(managed_root(store).resolve())
        return True
    except (ValueError, OSError, RuntimeError):
        return False


# ---- Installed version probing (never launches a GUI; subprocess probes have a short timeout) ----

PROBE_TIMEOUT_SECONDS = 5

_UNITY_PATH_VER_RE = re.compile(r"\d{4}\.\d+\.\d+[abfp]\d+(?:c\d+)?")
_GODOT_NAME_VER_RE = re.compile(r"v?(\d+\.\d+(?:\.\d+)?)[-_.]?(stable|beta\d*|rc\d*|dev\d*|alpha\d*)", re.IGNORECASE)


def _run_version_probe(args: list[str]) -> str:
    """What a program prints about its version. Raises TimeoutExpired when it has not said anything in time."""
    try:
        proc = subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=PROBE_TIMEOUT_SECONDS,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return proc.stdout or ""
    except subprocess.TimeoutExpired:
        raise
    except Exception:
        return ""


def _probe_godot_version(exe: Path) -> str | None:
    late = None
    try:
        out = _run_version_probe([str(exe), "--version"]).strip()
    except subprocess.TimeoutExpired as exc:
        out, late = "", exc
    # "4.7.2.stable.official.0123abc" -> "4.7.2"; the GUI-only Windows build prints nothing, so fall back to the file name
    version = normalize_version(out.splitlines()[0], "godot") if out else None
    if version is None:
        m = _GODOT_NAME_VER_RE.search(exe.name) or _GODOT_NAME_VER_RE.search(exe.parent.name)
        if m:
            version = normalize_version(f"{m.group(1)}.{m.group(2)}", "godot")
    if version is None and late:
        raise late
    return version


def _unity_version_from_path(exe: Path) -> str | None:
    """Unity Hub installs live in a folder named after the version (…/Hub/Editor/6000.3.27f1/Editor/Unity)."""
    hits = _UNITY_PATH_VER_RE.findall(str(exe))
    if hits:
        return normalize_version(hits[-1], "unity")
    # macOS bundle metadata: Unity.app/Contents/Info.plist carries the editor version
    for parent in exe.parents[:4]:
        if parent.name != "Contents":
            continue
        try:
            data = plistlib.loads((parent / "Info.plist").read_bytes())
        except Exception:
            break
        for field in ("UnityBuildNumber", "CFBundleVersion", "CFBundleShortVersionString"):
            version = normalize_version(str(data.get(field) or ""), "unity")
            if version and _UNITY_PATH_VER_RE.fullmatch(version):
                return version
        break
    # Unity Hub's own registry of installed editors maps install location -> version
    hub = _unity_hub_dir()
    hub_json = hub / "editors.json" if hub else None
    if hub_json is not None and os.path.isfile(hub_json):
        try:
            data = json.loads(hub_json.read_text(encoding="utf-8"))
            for key, item in (data.items() if isinstance(data, dict) else []):
                locs = item.get("location") if isinstance(item, dict) else None
                if isinstance(locs, list) and any(str(loc) and Path(str(loc)).resolve() in (exe, *exe.parents) for loc in locs):
                    version = normalize_version(str(item.get("version") or key), "unity")
                    if version:
                        return version
        except Exception:
            pass
    return None


def _unreal_version_from_build_file(exe: Path) -> str | None:
    """Engine/Build/Build.version is Epic's own JSON manifest: {MajorVersion, MinorVersion, PatchVersion, ...}."""
    for parent in exe.parents[:8]:
        build = parent / "Build" / "Build.version"
        try:
            if not build.is_file():
                continue
            data = json.loads(build.read_text(encoding="utf-8"))
            return f"{int(data['MajorVersion'])}.{int(data['MinorVersion'])}.{int(data.get('PatchVersion', 0))}"
        except (OSError, ValueError, KeyError, TypeError):
            return None
    return None


def _probe_version(kind: EditorKind, exe: Path) -> str | None:
    try:
        mtime = exe.stat().st_mtime
    except OSError:
        return None
    cache_key = (f"{kind}:{exe}", mtime)
    with _VERSION_LOCK:
        if cache_key in _VERSION_CACHE:
            return _VERSION_CACHE[cache_key]
    version: str | None = None
    try:
        if kind == "blender":
            m = _BLENDER_VER_RE.search(_run_version_probe([str(exe), "--version"]))
            version = m.group(1).strip() if m else None
        elif kind == "godot":
            version = _probe_godot_version(exe)
        elif kind == "unity":
            version = _unity_version_from_path(exe)
        elif kind == "unreal":
            version = _unreal_version_from_build_file(exe)
    except subprocess.TimeoutExpired:
        return None  # a busy computer: it is asked again the next time
    except Exception:
        version = None
    with _VERSION_LOCK:
        _VERSION_CACHE[cache_key] = version
    return version


def _probe_blender_version(exe: Path) -> str | None:
    return _probe_version("blender", exe)


def discover_editor(kind: EditorKind, store: Any = None, *, probe_version: bool = False) -> dict[str, Any]:
    if kind not in EDITOR_SPECS:
        raise Problem(422, tr("不支持的编辑器类型：{kind}", kind=kind))
    spec = EDITOR_SPECS[kind]
    saved = load_saved_editors(store)

    exe: Path | None = None
    source = "missing"
    detail = ""

    # 1. Explicit env override takes priority for CLI / test harnesses
    env_var = "ASSET_STUDIO_" + kind.upper()
    env_val = (os.environ.get(env_var) or "").strip()
    if env_val:
        cand = _resolve_candidate(Path(env_val), spec["exeNames"])
        if cand is None:
            detail = tr("{name} 路径无效，请检查环境变量 {env_var}", name=spec['name'], env_var=env_var)
        else:
            exe = cand
            source = "env"

    # 2. User-saved path from UI (editors.json)
    if exe is None and not env_val and kind in saved:
        cand = _resolve_candidate(Path(saved[kind]), spec["exeNames"])
        if cand is not None:
            exe = cand
            source = "saved"
        else:
            detail = tr("已保存的 {name} 路径已失效，请重新定位或恢复自动探测", name=spec['name'])

    # 3. PATH lookup
    if exe is None and not env_val:
        for name in spec["exeNames"]:
            hit = shutil.which(name)
            if hit:
                p = Path(hit)
                if kind == "unity" and os.name == "nt" and p.parent.name.lower() != "editor":
                    continue
                if p.is_file():
                    exe = p.resolve()
                    source = "path"
                    break

    # 4. Windows Registry / Unity Hub / Epic Games lookup
    if exe is None and not env_val:
        reg_hit = _discover_windows_registry(kind)
        if reg_hit is not None:
            exe = reg_hit
            source = "registry"

    # 5. Generic multi-drive & Steam directory scan (Windows) / app bundles, /opt, snap, flatpak, Hub (macOS, Linux)
    if exe is None and not env_val:
        scan_hit = _discover_disk_scan(kind) or _discover_posix_scan(kind)
        if scan_hit is not None:
            exe = scan_hit
            source = "scan"

    # 6. Builds that AssetStudio itself downloaded (editors/<kind>/<version>/), lowest priority
    if exe is None and not env_val:
        managed_hit = discover_managed(kind, store)
        if managed_hit is not None:
            exe = managed_hit
            source = "managed"

    raw_version = _probe_version(kind, exe) if (exe is not None and probe_version) else None
    version_number = normalize_version(raw_version, kind)
    supported = dict(spec["supported"])
    available = exe is not None
    if not available and not detail:
        detail = tr("未检测到本地 {name}，可在「运行环境」中免费下载或手动定位可执行文件", name=spec['name'])

    return {
        "id": spec["id"],
        "name": spec["name"],
        "available": available,
        "path": str(exe) if exe is not None else None,
        "savedPath": saved.get(kind),
        "source": source,
        "version": raw_version,
        "versionNumber": version_number,
        "managed": is_managed_path(exe, store),
        "supported": support_summary(supported, version_number, kind),
        "required": spec["required"],
        "recommended": spec["recommended"],
        "downloadUrl": spec["downloadUrl"],
        "purpose": spec["purpose"],
        "detail": detail,
    }


def resolve_editor_path(kind: EditorKind, store: Any = None) -> str:
    info = discover_editor(kind, store=store, probe_version=False)
    if info["available"] and info["path"]:
        return str(info["path"])
    raise Problem(503, info["detail"] or tr("找不到 {kind} 编辑器", kind=kind), code="EDITOR_NOT_FOUND")


def list_editors(store: Any = None, *, probe_version: bool = True) -> dict[str, dict[str, Any]]:
    return {
        kind: discover_editor(kind, store=store, probe_version=probe_version)
        for kind in EDITOR_ORDER
    }
