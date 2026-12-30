"""Puts what was made in this app into a game project, and later a new version where the last one is.

    place(store, kind="sfx", ident=sound_id, title="Door", target="godot", project_path=folder, files={...}, grant=grant)

A delivery is one folder of the project, `<title>_<id>` below AssetStudioAssets (in Unity below Assets). It keeps the name it
got at first and stays where people move it. Files need names that stay too, whatever the title becomes; `{name}` in a path
stands for the first name of the folder, for files that people pick from a list: "{name}.wav". In a file that is given as a
`str` it stands for the same, for a file that names others. RECORD in the folder says what lies there and with which content;
it is the receipt, and it travels with the project.

Identities. Every file gets the GUID or uid that `unity_guid(kind, ident, path)` and `godot_uid(kind, ident, path)` give, with
`{name}` as it was given, so one that is deleted and sent again is still the same to the project. A file may contain them to
refer to another one of the delivery, or to a shared one, which has the kind "shared" and its folder as ident. In Godot a path
relative to the file will do: `[ext_resource path="hit.wav" ...]`. Where the project already has another identity, that one is
kept and written into the files instead. Import settings can come along as `hit.wav.meta` or `hit.wav.import`, with the
identity in them. Those of Unity follow every version like the files, and only while they are as we wrote them last. Godot
writes them anew itself when it imports, so there they are written only when the project has none.

Unreal. The files themselves lie beside Content. What a game uses is made of them by `import_with(run_script, destination,
receipt)`: it starts a Python script in the editor with `run_script(script, job)` and returns the assets that now are below
`destination`, a folder like /Game/AssetStudioAssets/Door_1a2b3c4d, as [{"path": object path, "class": name}]. One with
"filled": true is for people to complete: a change in it is none that stops an update, and the script has to keep what they
put there. `receipt["assets"]` are the assets of the last version. The script reads `job` from the file named in
ASSETSTUDIO_JOB and writes its answer, an object, or {"error": text}, to the file named in ASSETSTUDIO_ANSWER.
`unreal_import` is such a step for files that the editor can import by itself.

Shared files, such as a player, are given as `Shared`, in Unity below Assets and in Unreal below Plugins. They are placed once
per project, never replaced by those of an older version of the app, and removed with the last delivery that needs them.

`grant` is what `paid_export.authorize_export` answered for the content; nothing is placed without one, and paid content goes
through `grant.apply_export_bytes` first. Models are delivered by `publish.publish`, which shares the lock, the project
checks and the undo of this module.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unicodedata
import uuid
from collections.abc import Callable, Iterable
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from . import const, engine_projects, run_program, shared_files
from .i18n import tr
from .skill_packages import app_version, parse_semver
from .store import Problem, Store
from .workflow import procs

KINDS = ("vfx", "sfx", "ui", "scene", "motion")
ROOT = {"unity": "Assets/AssetStudioAssets", "godot": "AssetStudioAssets", "unreal": "AssetStudioAssets"}
SEARCH = {"unity": ("Assets",), "godot": (".",), "unreal": ("AssetStudioAssets", "Plugins")}  # where people may have moved it
NAME = "{name}"
RECORD = ".assetstudio.json"  # Unity and Godot do not look at names that start with a dot
UNDO = ".assetstudio-undo"
SHARED = "shared"
RESERVED = {"con", "prn", "aux", "nul", *(f"{port}{i}" for port in ("com", "lpt") for i in range(1, 10))}  # Windows has no such files
STAGED = len(".12345678.tmp")  # the name of a file while `write_file` writes it

GODOT_TEXTS = (".tscn", ".tres")  # carry their identity themselves
GODOT_SCRIPTS = (".gd", ".cs", ".gdshader", ".gdshaderinc")  # have it in a .uid file
GODOT_IMPORTERS = {  # have it in an .import file, which must name the importer
    ".png": "texture", ".jpg": "texture", ".jpeg": "texture", ".webp": "texture", ".svg": "texture",
    ".hdr": "texture", ".wav": "wav", ".ogg": "oggvorbisstr", ".mp3": "mp3", ".glb": "scene", ".gltf": "scene",
    ".ttf": "font_data_dynamic", ".otf": "font_data_dynamic", ".woff": "font_data_dynamic", ".woff2": "font_data_dynamic",
}

Content = bytes | Path


@dataclass(frozen=True)
class Shared:
    """Files several deliveries need: `folder` below the project and what lies in it, as for `place`."""

    folder: str
    files: dict[str, Content]


# --------------------------------------------------------------------------------------------------- editors and projects
def bridge_scripts():
    frozen_root = getattr(sys, "_MEIPASS", None)
    base = Path(frozen_root) if frozen_root else Path(__file__).resolve().parents[1]
    if frozen_root:
        # The packaged core's --self-test resolves this directory before probing its bridges.
        for relative in ("unreal/import_asset.py", "blender_deliver.py", "blender_refine.py"):
            if not (base / "bridges" / relative).is_file():
                raise Problem(503, tr("缺少打包的桥接脚本：{relative}", relative=relative))
    return Path(os.environ.get("ASSET_STUDIO_BRIDGES") or base / "bridges")


def editor_path(kind, store):
    """Needs the store: the editor a person chose is saved in its library."""
    from .editors import resolve_editor_path
    return resolve_editor_path(kind, store=store)


def run(args, *, env=None, reads=()):
    """An editor without a window: what it printed. With big files in `reads` it may take longer. In a workflow a stop of the run
    ends it: `workflow.types.Cancelled`."""
    seconds = const.time_for("wait.engine", *reads)
    try:
        # A crash reporter can outlive the editor on Windows.
        code, said, _, timed_out = run_program.run(args, cwd=Path.cwd(), env=env, timeout=seconds, output_to_file=True)
    except OSError as exc:
        raise Problem(503, tr("编辑器启动失败: {exc}", exc=exc)) from exc
    if timed_out:
        raise Problem(504, tr("编辑器处理超过 {minutes} 分钟，已停止。工程第一次打开时要导入全部资源：请先用编辑器打开一次，等它导入完再交付，或在「设置 → 运行限制」里把「{limit}」改长",
                              minutes=f"{seconds / 60:.3g}", limit=const.shown("wait.engine")))
    output = run_program.text(said)
    if code:
        raise Problem(502, tr("编辑器返回 {returncode}: {value}", returncode=code, value=output[-1600:]),
                      extra={"editorExitCode": code})
    return output


def plain_name(title: str) -> str:
    """The letters and digits of a title, which every engine and file system takes. "" when it has none."""
    text = unicodedata.normalize("NFC", title.strip())
    return "_".join("".join(c if c.isalnum() else " " for c in text).split())[:40].strip("_")


class Names:
    """What things are called in an engine: their names in the app with letters and digits only, each once in its group. `kept`:
    the names of an earlier delivery, which stay whatever has been renamed, so that what a game says about them still holds."""

    def __init__(self, kept: dict[str, str]):
        self.all = dict(kept)

    def of(self, group: str, key: str, wanted: str) -> str:
        whole = f"{group}/{key}"
        if whole not in self.all:
            taken = {name.casefold() for other, name in self.all.items() if other.startswith(group + "/")} | RESERVED
            name = plain_name(wanted) or plain_name(group)
            self.all[whole] = next(one for i in range(1, len(taken) + 2) if (one := name if i == 1 else f"{name}_{i}").casefold() not in taken)
        return self.all[whole]


def folder_name(title: str, key: str) -> str:
    """Readable for the user, and unique by its end. Nothing is read back from it."""
    return "_".join(filter(None, (plain_name(title), key[:8])))


def first_name(kind: str, ident: str, title: str) -> str:
    """The name a delivery gets when it comes into a project for the first time."""
    return folder_name(title, hashlib.sha256(f"{kind}/{ident}".encode()).hexdigest())


def with_name(files: dict[str, Content | str], name: str) -> dict[str, Content]:
    """The files with `{name}` resolved in what they contain. Their paths keep it: identities are derived from them."""
    return {path: content.replace(NAME, name).encode() if isinstance(content, str) else content for path, content in files.items()}


def delivery_project(store: Store, target: str, project_path) -> tuple[Path, Path]:
    """The project a delivery goes to, as it was given, and its folder: Unreal's may be given by its .uproject file."""
    project = (Path(project_path) if project_path else store.exports / target).resolve()
    descriptor = target == "unreal" and project.suffix.lower() == ".uproject" and project.is_file()
    if project_path and not project.is_dir() and not descriptor:
        raise Problem(422, tr("目标路径必须是已有工程目录或 Unreal 的 .uproject 文件"))
    # Explicit files and their directory share one lock because both write under Content/.
    return project, project.parent if descriptor else project


def unreal_descriptor(project: Path) -> Path | None:
    """The .uproject file of a project given by its folder or by that file."""
    if project.is_file():
        return project
    found = sorted(p for p in project.glob("*.uproject") if p.is_file())
    if len(found) > 1:
        raise Problem(422, tr("目录中有多个 Unreal 工程，请指定目标 .uproject 文件"))
    return found[0] if found else None


def unreal_has_open(descriptor: Path) -> bool:
    """Whether an Unreal editor has the project open: a running one holds its log for writing."""
    log = descriptor.parent / "Saved" / "Logs" / (descriptor.stem + ".log")
    try:
        with log.open("r+b") as stream:
            if os.name != "nt":
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
    except FileNotFoundError:
        return False
    except (PermissionError, BlockingIOError):
        return True


def unreal_file(root: Path, object_path: str, kind: str = "") -> Path:
    """Where the editor saves an asset of the class `kind`."""
    return root / "Content" / (object_path.rpartition(".")[0][len("/Game/"):] + (".umap" if kind == "World" else ".uasset"))


def run_in_unreal(editor, descriptor: Path, script: Path, env: dict[str, str], *, run=run, reads=()) -> None:
    """Runs a Python script inside the project, without a window; it gets `env` as environment variables."""
    # UE's commandlet tokenizes -script again. A constant expression also handles spaced project paths.
    launch = "__import__('runpy').run_path(__import__('os').environ['ASSETSTUDIO_UE_SCRIPT'],run_name='__main__')"
    run([editor, str(descriptor), "-run=pythonscript", "-script=" + launch, "-EnablePlugins=PythonScriptPlugin,SequencerScripting",
         "-unattended", "-nop4", "-nosplash", "-nullrhi", "-nosound"],
        env={**os.environ, **env, "ASSETSTUDIO_UE_SCRIPT": str(script)}, reads=reads)


def _game_project(store: Store, target: str, project_path) -> tuple[Path, Path | None]:
    """The folder of a project that is there, and its .uproject file."""
    if target not in ROOT:
        raise Problem(422, tr("不支持的引擎 {target}，可用 {names}", target=target, names="、".join(ROOT)))
    if not project_path:
        raise Problem(422, tr("请先选择目标工程的文件夹"))
    project, root = delivery_project(store, target, project_path)
    if target == "unreal":
        descriptor = unreal_descriptor(project)
        if descriptor is None:
            raise Problem(422, tr("请选择含 .uproject 的 Unreal 工程"))
        return root, descriptor
    if target == "godot" and not (root / "project.godot").is_file():
        raise Problem(422, tr("请选择含 project.godot 的 Godot 工程"))
    if target == "unity" and not (root / "ProjectSettings" / "ProjectVersion.txt").is_file():
        raise Problem(422, tr("请选择含 ProjectSettings 的 Unity 工程根目录"))
    return root, None


# -------------------------------------------------------------------------------------------------------- lock and undo
class _Programs:
    """The programs of the delivery that has a project, noted in the folder of its lease."""

    def __init__(self, folder: Path):
        self.folder = folder

    def _note(self, pid: int, started: float) -> Path:
        return self.folder / f"{pid}-{started!r}.program"

    def add_proc(self, pid: int, started: float, run_id: str, node_id: str, name: str) -> None:
        self._note(pid, started).write_text(name, encoding="utf-8")

    def remove_proc(self, pid: int, started: float) -> None:
        with suppress(OSError):  # a note that stays names a program that has ended, which nobody ends again
            self._note(pid, started).unlink()

    def procs(self) -> list[dict]:
        notes = [(note, note.stem.split("-", 1)) for note in self.folder.glob("*.program")]
        return [{"pid": pid, "started": started, "name": note.read_text(encoding="utf-8")} for note, (pid, started) in notes]


@contextmanager
def alone(store: Store, project: Path):
    """The folder of a project, for one delivery at a time, however long it takes. A daemon that ends gives it back, and the editor
    it leaves running is ended before the next delivery writes there."""
    folder = store.root / "delivery_leases" / hashlib.sha256(str(project).encode()).hexdigest()[:32]
    folder.mkdir(parents=True, exist_ok=True)
    held = shared_files.lease(folder)
    if held is None:
        raise Problem(409, tr("目标工程正在接收另一份资产"))
    with closing(held):
        programs = _Programs(folder)
        procs.kill_leftovers(programs)
        try:
            with procs.recorded(programs):
                yield
        except OSError as exc:
            if not any(isinstance(name, (str, os.PathLike)) and Path(name).is_relative_to(project) for name in (exc.filename, exc.filename2)):
                raise
            raise Problem(409, tr("读写工程里的文件时出错：{detail}。请检查工程文件夹的读写权限，关闭正在使用这些文件的程序，再试一次", detail=exc)) from exc


def longest_path() -> int | None:
    """Characters a whole path may have here. Windows allows more only where that was turned on for the computer."""
    if os.name != "nt":
        return None
    more = ctypes.WinDLL("ntdll").RtlAreLongPathsEnabled
    more.restype = ctypes.c_ubyte
    return None if more() else 259


def check_paths(files: Iterable[Path]) -> None:
    """Before anything is written: a file beyond the limit cannot be written, and in a folder that is moved there nothing can open it."""
    most = longest_path()
    count, path = max(((max(len(str(file)), len(str(file.parent)) + 1 + STAGED), str(file)) for file in files), default=(0, ""))
    if most is not None and count > most:
        raise Problem(422, tr("没有写入：有的文件路径会有 {count} 个字符，这台电脑最多允许 {most} 个。请把名称改短，或者把目标文件夹移到路径更短的地方。最长的是 {path}", count=count, most=most, path=path),
                      code="PATH_TOO_LONG")


def write_file(content: Content, destination: Path) -> None:
    """Puts a file in its place in one step: whoever reads it sees the old one or the new one."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.with_name("." + uuid.uuid4().hex[:8] + ".tmp")
    try:
        if isinstance(content, bytes):
            staged.write_bytes(content)
        else:
            shutil.copyfile(content, staged)
        os.replace(staged, destination)
    finally:
        staged.unlink(missing_ok=True)


def put_back(root: Path, journal: Path) -> None:
    """Undo a replacement from the copies made before it, also one that was cut short with the daemon."""
    record = journal / "journal.json"
    if record.is_file():
        for index, (name, was_there) in enumerate(json.loads(record.read_text(encoding="utf-8")).items()):
            if was_there:
                kept, there = journal / str(index), root / name
                if not there.is_file() or there.read_bytes() != kept.read_bytes():  # a file that cannot be written is still as it was
                    write_file(kept, there)
            else:
                (root / name).unlink(missing_ok=True)
        record.unlink()
    shutil.rmtree(journal, ignore_errors=True)


@contextmanager
def undo_on_failure(root: Path, journal: Path, files, *folders: Path):
    """Whatever the body does to these files of the project, they are as before when it fails, and files it added to the
    folders are gone. Call `put_back` first, for a replacement that was cut short."""
    journal.mkdir(parents=True)
    record = {}
    for index, file in enumerate(dict.fromkeys(files)):  # `put_back` counts every file once
        record[file.relative_to(root).as_posix()] = file.is_file()
        if file.is_file():
            shutil.copyfile(file, journal / str(index))
    staged = journal / "journal.tmp"
    staged.write_text(json.dumps(record), encoding="utf-8")
    before = {f for folder in folders for f in folder.rglob("*") if f.is_file()}
    os.replace(staged, journal / "journal.json")  # the copies are complete once this name exists
    try:
        yield
    except BaseException as exc:
        try:
            for f in [f for folder in folders for f in folder.rglob("*")]:
                if f.is_file() and f not in before:
                    f.unlink()
            put_back(root, journal)
        except OSError as undo:
            raise Problem(500, tr("更新没有完成，也没能恢复原来的文件，请检查 {path}：{detail}", path=str(journal), detail=f"{exc}; {undo}")) from exc
        if isinstance(exc, OSError):
            raise Problem(409, tr("无法写入工程里的文件，原来的版本没有改动：{detail}", detail=exc)) from exc
        raise
    (journal / "journal.json").unlink()
    shutil.rmtree(journal, ignore_errors=True)


# ----------------------------------------------------------------------------------------------------------- identities
def _number(kind: str, ident: str, path: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{kind}/{ident}/{path}".encode()).digest()[:16])


def unity_guid(kind: str, ident: str, path: str) -> str:
    return f"{_number(kind, ident, path):032x}"


def unity_text(value: str) -> str:
    """A text in a YAML file of Unity, which stops reading at the halves that JSON writes for a character beyond 16 bits."""
    return "".join(json.dumps(char)[1:-1] if char <= "\uffff" else f"\\U{ord(char):08x}" for char in value).join('""')


def godot_uid(kind: str, ident: str, path: str) -> str:
    """As Godot writes a uid: 63 bits to the base of 34."""
    number, text = _number(kind, ident, path) & (2 ** 63 - 1), ""
    while number:
        number, digit = divmod(number, 34)
        text = "abcdefghijklmnopqrstuvwxy012345678"[digit] + text
    return "uid://" + text


def _side(target: str, path: str) -> str:
    """The ending of the file beside this one in which the engine keeps its identity and how it imports it, "" for none."""
    end = PurePosixPath(path).suffix.lower()
    if target == "unity":
        return ".meta"
    if target == "godot" and end in GODOT_SCRIPTS:
        return ".uid"
    return ".import" if target == "godot" and end in GODOT_IMPORTERS else ""


def _side_text(target: str, path: str, identity: str) -> str:
    if target == "unity":
        return f"fileFormatVersion: 2\nguid: {identity}\n"
    importer = GODOT_IMPORTERS.get(PurePosixPath(path).suffix.lower())
    return f'[remap]\n\nimporter="{importer}"\nuid="{identity}"\n' if importer else identity + "\n"


def unpacked(target: str, kind: str, ident: str, files: dict[str, Content]) -> dict[str, Content]:
    """The files for an archive that people unpack into a project. In Unity they refer to each other by GUID, so they bring
    theirs along: other ones than `place` gives a delivery, for a project may get both, and the same for shared files."""
    if target != "unity":
        return files
    own = ident if kind == SHARED else f"{ident}/unpacked"
    given = [path for path in files if not path.endswith(".meta")]
    there = {unity_guid(kind, ident, path): unity_guid(kind, own, path) for path in given}
    sides = {path + ".meta": _side_text(target, path, unity_guid(kind, ident, path)).encode() for path in given if path + ".meta" not in files}
    return {path: content if isinstance(content, Path) else _with_those(content, there) for path, content in {**files, **sides}.items()}


def as_part(target: str, files: dict[str, Content | str], name: str, was: tuple[str, str], home: tuple[str, str], folder: str) -> dict[str, Content]:
    """The files of a delivery `was` (kind, ident) as a part of the delivery `home`, in a folder of its own there: by their paths
    in it, called `name`, and with the identities they have there wherever a file names one."""
    if target == "unreal":
        there = {}
    else:
        identity = unity_guid if target == "unity" else godot_uid
        there = {identity(*was, path): identity(*home, f"{folder}/{path.replace(NAME, name)}") for path in files if not path.endswith((".meta", ".import"))}
    return {f"{folder}/{path.replace(NAME, name)}": content if isinstance(content, Path) else _with_those(content, there)
            for path, content in with_name(files, name).items()}


def _identity_in(text: bytes) -> str | None:
    found = re.search(rb"^guid: *([0-9a-f]{32})|(uid://[a-y0-8]+)", text, re.MULTILINE)
    return (found[1] or found[2]).decode() if found else None


def _bytes(content: Content) -> bytes:
    return content if isinstance(content, bytes) else content.read_bytes()


def digest(content: Content) -> str:
    """SHA-256 of a file. Line ends do not count in text: version control may change them. Nor does how a material of Unity is
    written: the editor saves one again when somebody has only looked at it."""
    data = _bytes(content)
    if b"\0" not in data:
        data = data.replace(b"\r\n", b"\n")
        data = _as_values(data) if data.startswith(UNITY_MATERIAL) else data
    return hashlib.sha256(data).hexdigest()


UNITY_MATERIAL = b"%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n--- !u!21 "


def _as_values(material: bytes) -> bytes:
    """The values of a material, however Unity writes them: numbers of 32 bits, text without its marks, nothing about where the file
    comes from, and without the copy of the base colour that URP makes."""
    text = re.sub(rb"^ *(?:m_(?:Name|EditorClassIdentifier|CorrespondingSourceObject|PrefabInstance|PrefabAsset):.*)\n", b"", material, flags=re.MULTILINE)
    if b"\n    - _BaseColor: " in text:
        text = re.sub(rb"\n    - _Color: .*", b"", text)

    def number(found) -> bytes:
        value = ctypes.c_float(float(found[0])).value
        return (b"%d" % value) if value.is_integer() else repr(value).encode()

    return re.sub(rb"(?<=: )-?\d+(?:\.\d+(?:e[-+]\d+)?|e[-+]\d+)(?=[,}\n])", number, text.replace(b'"', b""))


@dataclass
class _Part:
    """One folder of a delivery: its own, or one of shared files."""

    folder: Path
    files: dict[str, Content] = field(default_factory=dict)
    sides: dict[str, bytes] = field(default_factory=dict)  # .meta, .uid and .import files the project does not have yet
    known: dict[str, str] = field(default_factory=dict)  # what we wrote before: path -> digest
    settings: dict[str, bytes] = field(default_factory=dict)  # import settings that came along and follow every version
    known_settings: dict[str, str] = field(default_factory=dict)
    record: bytes | None = None  # to write
    write: list[str] = field(default_factory=list)
    remove: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)  # what someone else wrote

    def __post_init__(self):
        self.digests = {path: digest(content) for path, content in sorted(self.files.items())}

    def compare(self) -> None:
        """Finds what has to be written and removed, and what is not as we left it."""
        for path in sorted({*self.files, *self.known}):
            there = self.folder / path
            if not there.is_file():
                if path in self.files:
                    self.write.append(path)
                continue
            now = digest(there)
            if now == self.digests.get(path):
                continue
            (self.changed if now != self.known.get(path) else self.write if path in self.files else self.remove).append(path)
        for path, text in self.settings.items():
            there, new, was = self.folder / path, _how(text), self.known_settings.get(path)
            # With nothing new, or when nobody knows whose they are, they stay.
            if not there.is_file() or was in (None, new) or (now := _how(there)) == new:
                continue
            if now == was:
                self.sides[path] = text
            else:
                self.changed.append(path)

    def touched(self, target: str) -> list[Path]:
        return [self.folder / path for path in (*self.write, *self.sides, *self.remove, *(path + _side(target, path) for path in self.remove), RECORD)]

    def put(self, target: str) -> None:
        for path in self.write:
            write_file(self.files[path], self.folder / path)
        for path, text in self.sides.items():
            write_file(text, self.folder / path)
        for path in self.remove:
            for gone in (path, path + _side(target, path)):
                (self.folder / gone).unlink(missing_ok=True)
        if self.record:
            write_file(self.record, self.folder / RECORD)

    def said(self) -> dict[str, str]:
        """The import settings as we know them after this version: path -> digest."""
        return {path: new for path, text in sorted(self.settings.items())
                if (new := _how(text)) == self.known_settings.get(path) or path in self.sides or _how(self.folder / path) == new}


def _how(settings: Content) -> str:
    """SHA-256 of a .meta file without the identity in it."""
    return digest(re.sub(rb"^guid: .*\r?\n", b"", _bytes(settings), flags=re.MULTILINE))


def _with_identities(target: str, kind: str, ident: str, folder: Path, files: dict[str, Content], name: str = "") -> tuple[dict, dict, dict, dict]:
    """The files by their real paths and with their identities, the files beside them that the project does not have, the import
    settings that follow every version, and {identity as derived: the one it has there}."""
    sides_given = {path + side for path in files if (side := _side(target, path))} & files.keys()
    own, sides, settings, there = {}, {}, {}, {}
    for given, content in files.items():
        if given in sides_given:
            continue
        path = given.replace(NAME, name)
        own[path], side = content, _side(target, path)
        identity = (unity_guid if target == "unity" else godot_uid)(kind, ident, given)
        found = None
        if side:
            text = _bytes(files[given + side]) if given + side in files else _side_text(target, path, identity).encode()
            if identity.encode() not in text:
                raise ValueError(f"{given + side} does not contain {identity}, the identity of {given}")
            if target == "unity" and given + side in files:
                settings[path + side] = text
            if (folder / (path + side)).is_file():
                found = _identity_in((folder / (path + side)).read_bytes())
            else:
                sides[path + side] = text
        elif target == "godot" and PurePosixPath(path).suffix.lower() in GODOT_TEXTS:
            head, _, rest = _bytes(content).partition(b"\n")
            if b" uid=" not in head:
                own[path] = head.rstrip().removesuffix(b"]") + f' uid="{identity}"]\n'.encode() + rest
            if (folder / path).is_file():
                found = _identity_in((folder / path).read_bytes().partition(b"\n")[0])
        if found and found != identity:
            there[identity] = found
    return own, sides, settings, there


# ------------------------------------------------------------------------------------------------------------- records
def _inside(path) -> bool:
    """Whether a path from a record or a caller stays below its folder, on every system."""
    return (isinstance(path, str) and path != "" and not re.search(r'[\\:\x00-\x1f]', path)
            and all(part not in ("", ".", "..") for part in path.split("/")))


def _read_record(folder: Path) -> dict:
    """What a folder says about itself. Raises ValueError for something that is not one of our records."""
    record = json.loads((folder / RECORD).read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or any(not isinstance(record.get(key), str) for key in ("kind", "ident"))
            or not all(isinstance(rows, dict) and all(map(_inside, rows)) for rows in (record.get("files"), record.get("settings", {})))):
        raise ValueError("not a record of AssetStudio")
    if record["kind"] == SHARED:
        parse_semver(record.get("app"))
        whole = isinstance(record.get("version"), str) and isinstance(record.get("unpacked"), bool)
    else:
        whole = (isinstance(record.get("title"), str) and _inside(record.get("name")) and "/" not in record["name"] and isinstance(record.get("shared"), list)
                 and all(isinstance(a, dict) and _inside(str(a.get("path")).removeprefix("/Game/")) for a in record.get("assets", [])))
    if not whole:
        raise ValueError("the record is not complete")
    return record


def _records(root: Path, target: str) -> tuple[dict[str, dict], list[str]]:
    """What lies in a project, by the folder it lies in, and the records that cannot be read."""
    found, unreadable = {}, []
    for place in SEARCH[target]:
        for at, folders, names in os.walk(root / place):
            folders[:] = sorted(f for f in folders if not f.startswith("."))
            if RECORD in names:
                folder = Path(at).relative_to(root).as_posix()
                try:
                    found[folder] = _read_record(Path(at))
                except (OSError, ValueError) as exc:
                    unreadable.append(f"{folder}/{RECORD}: {exc}")
    return found, unreadable


def _where(records: dict[str, dict], kind: str, ident: str) -> str | None:
    """The folder of a delivery. Of copies that someone made in the project, the first by name is it."""
    return next((folder for folder, r in sorted(records.items()) if (r["kind"], r["ident"]) == (kind, ident)), None)


def _as_json(record: dict) -> bytes:
    return json.dumps(record, ensure_ascii=False, indent=1).encode()


def shared_record(shared: Shared, *, unpacked: bool, stays: dict[str, str] = {}) -> bytes:
    """RECORD of a folder of shared files. `unpacked`: they came in an archive, so who else needs them is not known, and they
    are never removed. `stays`: files of an earlier version that something still needs, with their digests."""
    digests = {path: digest(content) for path, content in sorted(shared.files.items())}
    return _as_json({"schemaVersion": 1, "kind": SHARED, "ident": shared.folder, "app": app_version(), "version": _version(digests),
                     "unpacked": unpacked, "files": {**digests, **stays}})


def _version(digests: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(sorted(digests.items())).encode()).hexdigest()[:16]


def _still_named(root: Path, target: str, where: str, paths: list[str], others: list[str], records: dict[str, dict]) -> list[str]:
    """Which files of a shared folder the deliveries `others` name in theirs. They were made for these and are not written again now."""
    names = {}
    for path in paths:
        side = root / where / (path + _side(target, path))
        identity = _identity_in(side.read_bytes()) if side.is_file() else None
        names[path] = [name.encode() for name in (identity, f"res://{where}/{path}") if name]
    found = set()
    for other in others if paths else ():
        for file in (root / other / path for path in records[other]["files"]):
            if file.is_file():
                text = file.read_bytes()
                found |= {path for path, said in names.items() if any(name in text for name in said)}
    return sorted(found)


def _shared_part(root: Path, target: str, shared: Shared, records: dict[str, dict], notes: list[str], wanted_by: str) -> tuple[_Part, dict[str, str]]:
    """`wanted_by`: the folder of the delivery that is being made."""
    where = _where(records, SHARED, shared.folder) or shared.folder
    record, folder = records.get(where), root / where
    files, sides, _, there = _with_identities(target, SHARED, shared.folder, folder, shared.files)
    if where != shared.folder:
        there[f"res://{shared.folder}/"] = f"res://{where}/"
    part, known = _Part(folder, files, sides), record["files"] if record else {}
    others = [other for other, row in records.items() if other != wanted_by and shared.folder in row.get("shared", [])]
    stays = {path: known[path] for path in _still_named(root, target, where, [path for path in known if path not in files], others, records)}
    if record and record["version"] == _version(part.digests) and known.keys() - files.keys() == stays.keys():
        part.write = [path for path in files if not (folder / path).is_file()]
    elif record and parse_semver(record["app"]) > parse_semver(app_version()):
        notes.append(tr("工程里的 {folder} 来自更新的 AssetStudio {version}，没有换成这个版本里较旧的。", folder=where, version=record["app"]))
        part.sides = {}
    else:
        part.known = {path: digest for path, digest in known.items() if path not in stays}
        part.compare()
        unpacked = record["unpacked"] if record else any((folder / path).is_file() for path in files)
        part.record = shared_record(Shared(shared.folder, files), unpacked=unpacked, stays=stays)
    return part, there


# ----------------------------------------------------------------------------------------------------------- deliveries
def check_ready(store: Store, target: str, project_path) -> None:
    """The project and what has to run for it are there. For who has to pay for the content before `place` looks."""
    _game_project(store, target, project_path)
    if target == "unreal":
        editor_path("unreal", store)


def deliveries(store: Store, *, kind: str, ident: str, target: str, project_path) -> dict:
    """Whether this is in the project, and everything of its kind there whose place it could take."""
    _check_kind(kind)
    root, _ = _game_project(store, target, project_path)
    records, unreadable = _records(root, target)
    rows = [{"ident": r["ident"], "name": r["title"], "path": str(root / folder)} for folder, r in records.items() if r["kind"] == kind]
    return {"delivered": any(row["ident"] == ident for row in rows), "updatable": rows, "unreadable": unreadable}


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise Problem(422, tr("不支持的类型 {kind}，可用 {names}", kind=kind, names="、".join(KINDS)))


ImportWith = Callable[[Callable[[Path, dict], dict], str, dict], list[dict]]


def place(store: Store, *, kind: str, ident: str, title: str, target: str, project_path, files: dict[str, Content | str], grant,
          replaces: str | None = None, shared: tuple[Shared, ...] = (), import_with: ImportWith | None = None) -> dict:
    """Puts files into a game project the user has chosen, or replaces those an earlier call put there. See the module.

    kind          what it is, one of KINDS; with `ident`, its id in this app, it says which delivery this is
    title         what people call it
    target        unity | godot | unreal
    files         {path below the folder of the delivery: bytes, a str or the Path of a file}, all of them every time
    replaces      ident of another delivery of the kind in the project: this one takes its place, its folder and identities
    shared        files that several deliveries need
    import_with   for Unreal, and only there: makes the assets

    Returns the receipt: kind, ident, title, name, target, status, path (the folder), projectPath, files (path -> SHA-256), shared
    (folders), for Unreal assets, the licence, and reused (nothing had to be done), updated, replaced and notes for people.
    Raises 409 FILES_CHANGED, with the names in `files`, when someone changed one of the files, and leaves the project as it
    was, like after every other error.
    """
    _check_kind(kind)
    root, descriptor = _game_project(store, target, project_path)
    engine_projects.require_approved(store, project_path)
    bad = [path for path in [*files, *(s.folder for s in shared), *(p for s in shared for p in s.files)] if not _inside(path)]
    bad += [s.folder for s in shared if not any(PurePosixPath(s.folder).is_relative_to(place) for place in SEARCH[target])]
    if not ident or not files or bad or (import_with is None) == (target == "unreal"):
        raise ValueError(f"place needs an ident, files with paths below their folder and, for Unreal alone, import_with: {bad}")
    with alone(store, root):
        put_back(root, root / UNDO)
        return _place(store, root, descriptor, kind, ident, title, target, files, grant, replaces, shared, import_with)


def _place(store, root, descriptor, kind, ident, title, target, files, grant, replaces, shared, import_with) -> dict:
    records, unreadable = _records(root, target)
    where = _where(records, kind, ident)
    if replaces not in (None, ident):
        if where:
            raise Problem(409, tr("这个版本已经在工程里：{path}", path=str(root / where)))
        where = _where(records, kind, replaces)
        if where is None:
            raise Problem(404, tr("工程里没有 {id} 的交付记录，不能更新它", id=replaces))
    before = records.get(where, {})
    name = before.get("name") or first_name(kind, ident, title)
    where = where or f"{ROOT[target]}/{name}"
    if not before and where in records:  # another one took its place
        raise Problem(409, tr("工程里它原来的位置现在是 {name}，请选择更新那一个", name=records[where]["title"]))
    folder = root / where

    notes, parts = [], []
    own, sides, settings, there = _with_identities(target, kind, ident, folder, with_name(files, name), name)
    for one in shared:
        part, more = _shared_part(root, target, one, records, notes, where)
        parts.append(part)
        there |= more
    if there:
        own, sides, settings = ({path: _with_those(content, there) for path, content in some.items()} for some in (own, sides, settings))
    mine = _Part(folder, own, sides, before.get("files", {}), settings, before.get("settings", {}))
    mine.compare()
    parts += [mine, *_unneeded(root, where, before, shared, records, unreadable, notes)]

    assets = {unreal_file(root, a["path"], a["class"]): a for a in before.get("assets", [])}
    changed = [part.folder / path for part in parts for path in part.changed]
    changed += [file for file, a in assets.items() if file.is_file() and digest(file) != a["sha256"] and not a.get("filled")]
    if changed:
        raise _not_ours(root, changed)

    record = {"schemaVersion": 1, "kind": kind, "ident": ident, "title": title, "name": name, "target": target, **grant.manifest_fields(),
              "files": mine.digests, "shared": sorted(s.folder for s in shared), **({"settings": said} if (said := mine.said()) else {})}
    receipt = {**record, "status": "succeeded", "path": str(folder), "projectPath": str(root), "licenceNotice": grant.report_line(), "notes": notes}
    due = any(part.write or part.sides or part.remove or part.record for part in parts)
    if not due and record == {k: v for k, v in before.items() if k != "assets"} and all(f.is_file() for f in assets):
        return {**receipt, **({"assets": before["assets"]} if assets else {}), "reused": True}

    editor = None
    if target == "unreal":
        editor = editor_path("unreal", store=store)
        if unreal_has_open(descriptor):
            raise Problem(409, tr("Unreal 编辑器正开着这个工程，请先保存并关闭它再更新"))
    content = root / "Content" / "AssetStudioAssets" / name
    touched = [file for part in parts for file in part.touched(target)]
    folders = [content, *(part.folder for part in parts)]
    check_paths([*touched, folder / RECORD])
    try:
        with undo_on_failure(root, root / UNDO, [*touched, *(f for f in content.rglob("*") if f.is_file())], *folders):
            for part in parts:
                part.put(target)
            if import_with:
                record["assets"] = receipt["assets"] = _imported(store, editor, descriptor, import_with, {**receipt, "assets": before.get("assets", [])}, content, assets)
            write_file(_as_json(record), folder / RECORD)
    finally:
        for some in folders:
            _without_empty(some)
    return {**receipt, "reused": False, **({"updated": True} if before else {}), **({"replaced": replaces} if before and before["ident"] != ident else {})}


def _with_those(content: Content, there: dict[str, str]) -> bytes:
    data = _bytes(content)
    for derived, kept in there.items():
        data = data.replace(derived.encode(), kept.encode())
    return data


def _not_ours(root: Path, files: list[Path]) -> Problem:
    names = [file.relative_to(root).as_posix() for file in files]
    return Problem(409, tr("工程里的这些文件不是 AssetStudio 上次写入的内容，没有覆盖：{names}。要保留就移到别处，不要就删掉，然后重新发送。",
                           names="、".join(names[:8]) + (f" … ({len(names)})" if len(names) > 8 else "")),
                   code="FILES_CHANGED", extra={"files": names})


def _unneeded(root, where, before, shared, records, unreadable, notes) -> list[_Part]:
    """The folders of shared files that this was the last delivery to need."""
    parts = []
    for ident in sorted({*before.get("shared", [])} - {s.folder for s in shared}):
        folder = _where(records, SHARED, ident)
        needed = unreadable or any(ident in r.get("shared", []) for other, r in records.items() if other != where)
        if needed or folder is None or records[folder]["unpacked"]:
            continue
        part = _Part(root / folder, known=records[folder]["files"])
        part.compare()
        if part.changed:
            notes.append(tr("{folder} 已经没有内容在用，但里面有改动过的文件，所以留在工程里。", folder=folder))
        else:
            part.remove.append(RECORD)
            parts.append(part)
    return parts


def _without_empty(folder: Path) -> None:
    for path in sorted((f for f in folder.rglob("*") if f.is_dir()), reverse=True):
        if not any(path.iterdir()):
            path.rmdir()
    if folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()


# ------------------------------------------------------------------------------------------------------ beside a model
@dataclass
class Beside:
    """What `beside` found. The files are written by `write`, or by `written` for as long as its body succeeds."""

    root: Path
    target: str
    parts: list[_Part]
    before: dict  # what the folder said about itself
    record: dict
    kept: list[str]  # what someone else wrote, which stays
    left: list[str]  # what an earlier version brought and this one does not; other things in the project may use it
    notes: list[str]

    def files(self) -> list[Path]:
        """All of ours that are there now, the settings beside them included."""
        mine = self.parts[-1].folder
        return [file for path in self.record["files"] for file in (mine / path, mine / (path + _side(self.target, path))) if file.is_file()]

    def write(self) -> None:
        check_paths(file for part in self.parts for file in part.touched(self.target))
        for part in self.parts:
            part.put(self.target)

    @contextmanager
    def written(self):
        folders = [part.folder for part in self.parts]
        try:
            with undo_on_failure(self.root, self.root / UNDO, [file for part in self.parts for file in part.touched(self.target)], *folders):
                self.write()
                yield
        except BaseException:
            for folder in folders:
                _without_empty(folder)
            raise


def beside(root: Path, target: str, folder: Path, *, kind: str, ident: str, title: str, files: dict[str, Content], shared: tuple[Shared, ...] = (), about: dict | None = None) -> Beside:
    """Files that `publish.publish` puts beside a model, in a folder of their own whose place does not change. They are recorded and get
    their identities as those of `place` do, but nothing here stops a new version of the model: a file that someone changed stays, and so
    does one that the new version no longer has. `kept` and `left` name them, for people. `about`: what else the record says.
    The caller holds the lock of the project."""
    put_back(root, root / UNDO)
    records, _ = _records(root, target)
    before, notes, parts = records.get(folder.relative_to(root).as_posix(), {}), [], []
    known = before.get("files", {})
    own, sides, settings, there = _with_identities(target, kind, ident, folder, files)
    for one in shared:
        part, more = _shared_part(root, target, one, records, notes, folder.relative_to(root).as_posix())
        parts.append(part)
        there |= more
    if there:
        own, sides, settings = ({path: _with_those(content, there) for path, content in some.items()} for some in (own, sides, settings))
    mine = _Part(folder, own, sides, known, settings, before.get("settings", {}))
    mine.compare()
    left = [path for path in known if path not in own and (folder / path).is_file()]
    kept = [path for part in parts for path in part.changed] + [path for path in mine.changed if path not in left]
    mine.remove = []
    digests = {**{path: known[path] for path in left}, **{path: known.get(path) if path in kept else digest for path, digest in mine.digests.items()}}
    record = {"schemaVersion": 1, "kind": kind, "ident": ident, "title": title, "name": folder.name, "target": target, **(about or {}),
              "files": {path: digest for path, digest in sorted(digests.items()) if digest}, "settings": mine.said(),
              # What stays may still need what it was written for.
              "shared": sorted({*before.get("shared", []), *(one.folder for one in shared)})}
    mine.record = _as_json(record)
    return Beside(root, target, [*parts, mine], before, record, kept, left, notes)


# -------------------------------------------------------------------------------------------------------------- Unreal
def _imported(store: Store, editor, descriptor: Path, import_with: ImportWith, receipt: dict, content: Path, before: dict[Path, dict]) -> list[dict]:
    """Has the editor make the assets, checks that they are where they belong, and removes those that are no longer made."""
    root, destination = descriptor.parent, "/Game/AssetStudioAssets/" + content.name
    foreign = {f for f in content.rglob("*") if f.is_file()} - {*before}
    with tempfile.TemporaryDirectory(dir=store.stage, ignore_cleanup_errors=True) as tmp:
        def run_script(script: Path, job: dict) -> dict:
            given, answer = Path(tmp) / "job.json", Path(tmp) / "answer.json"
            given.write_text(json.dumps(job), encoding="utf-8")
            answer.unlink(missing_ok=True)
            detail = tr("脚本没有写出结果")
            try:
                run_in_unreal(editor, descriptor, script, {"ASSETSTUDIO_JOB": str(given), "ASSETSTUDIO_ANSWER": str(answer)},
                              reads=[file for file in Path(receipt["path"]).rglob("*") if file.is_file()])
            except Problem as exc:
                if not answer.is_file():
                    raise
                detail = str(exc)
            try:
                said = json.loads(answer.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise Problem(502, tr("Unreal 没有完成导入：{detail}", detail=detail)) from exc
            if said.get("error"):
                raise Problem(502, tr("Unreal 没有完成导入：{detail}", detail=said["error"]))
            return said

        made = import_with(run_script, destination, receipt)
    if not made:
        raise Problem(502, tr("Unreal 没有完成导入：{detail}", detail=tr("没有生成任何资产")))
    assets = []
    for row in sorted(made, key=lambda row: row["path"]):
        file = unreal_file(root, row["path"], row["class"])
        if not row["path"].startswith(destination + "/") or not _inside(row["path"][1:]) or not file.is_file():
            raise Problem(502, tr("UE5 资源文件校验失败 {name}", name=row["path"]))
        if file in foreign:
            raise _not_ours(root, [file])
        assets.append({"path": row["path"], "class": row["class"], "sha256": digest(file), **({"filled": True} if row.get("filled") else {})})
    for file in {*before} - {unreal_file(root, a["path"], a["class"]) for a in assets}:
        file.unlink(missing_ok=True)
    return assets


def unreal_import(files: dict[str, str]) -> ImportWith:
    """`import_with` for files the editor has an importer for: {path below the folder of the delivery: name of the asset}."""
    def import_with(run_script, destination, receipt):
        job = {"destination": destination, "files": {
            str(Path(receipt["path"]) / path.replace(NAME, receipt["name"])): asset.replace(NAME, receipt["name"]) for path, asset in files.items()}}
        return run_script(bridge_scripts() / "unreal" / "import_files.py", job)["assets"]

    return import_with
