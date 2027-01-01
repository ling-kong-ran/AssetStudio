import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import struct
import sys
import tempfile
import time
import uuid
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from typing import Iterator, Sequence

from . import glb_file, turn_work
from .i18n import tr


LEASE_SECONDS = 60
# When the desktop app's provider worker (desktop/providerCommands.cjs) last asked for a job, per store
# root. It polls every 0.4 s while idle, so a few seconds of silence means the desktop app is not running.
_PROVIDER_SEEN: dict[str, float] = {}
# The same for the app window's command receiver (src/useCommandReceiver.ts, every 0.5 s while idle).
_WORKSPACE_SEEN: dict[str, float] = {}
# Commands only the desktop app's provider worker may claim.
PROVIDER_COMMANDS = ("provider.browser",)
_PROVIDER_COMMANDS_SQL = "(" + ",".join(f"'{name}'" for name in PROVIDER_COMMANDS) + ")"
PROVIDER_SEEN_WINDOW_S = 10.0
_SEALED = "sealedAnswer"  # field of a stored command: its answer keeps the design of a paid effect, sealed
_CHANGED_DESIGN = "vfx-change"  # what the envelope of a paid design in an `item.update` belongs to
# A command waits in one field of the database, and SQLite holds no more than this in one.
MAX_COMMAND_BYTES = 1_000_000_000


class Problem(Exception):
    def __init__(self, status: int, detail: str, *, code: str | None = None, extra: dict | None = None):
        super().__init__(detail)
        self.status = status
        self.code = code
        self.extra = dict(extra or {})


PASSING_ANSWERS = frozenset({429, 502, 503, 504, 529})  # HTTP statuses of a service that is overloaded or just starting


class Passing(Problem):
    """A failure that goes away by itself, so that asking again a little later helps: a service that is down or overloaded, a
    connection that broke, a browser that crashed. Only for what is known to pass; everything else counts as lasting.

    `reason`: only the words of the service, for the line that says why it takes longer. `begun`: what was asked for has already
    changed something, so only a caller that knows how to go on from there asks again: a step of a workflow. `waited` is set by
    whoever has waited and asked again until giving up, so that nobody above does all of it once more. `again` belongs to the step
    of a workflow that failed with this: whether it is done once more (`workflow/gates.py`)."""

    def __init__(self, status: int, detail: str, *, code: str | None = None, extra: dict | None = None, reason: str = "", begun: bool = False):
        super().__init__(status, detail, code=code, extra=extra)
        self.reason, self.begun, self.waited, self.again = reason or detail, begun, False, False


class ProductionError(RuntimeError):
    """A job step that failed: `user_message` is for the user, `detail` (its text for logs and agents) says why."""

    def __init__(self, user_message: str, detail: str = "") -> None:
        super().__init__(detail or user_message)
        self.user_message = user_message
        self.detail = detail


def _inspect_glb_stream(src, size: int, *, document=False) -> dict:
    if size < 28:
        raise Problem(422, tr("GLB 文件大小无效"))
    if size > glb_file.MAX_BYTES:
        raise Problem(413, glb_file.too_large(size))
    magic, version, total, length, chunk = struct.unpack("<4sIII4s", src.read(20))
    if (magic, version, total, chunk) != (b"glTF", 2, size, b"JSON"):
        raise Problem(422, tr("需要完整的 glTF 2.0 二进制 GLB"))
    if length % 4 or length > size - 20:
        raise Problem(422, tr("GLB 的 JSON 区段长度无效"))
    try:
        data = json.loads(src.read(length).decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise Problem(422, tr("GLB 元数据无法读取")) from exc
    if (not isinstance(data, dict) or not isinstance(data.get("asset"), dict)
            or data["asset"].get("version") != "2.0"):
        raise Problem(422, tr("缺少 glTF 2.0 资产描述"))
    for field in ("images", "buffers"):
        descriptors = data.get(field, [])
        if not isinstance(descriptors, list):
            raise Problem(422, tr("GLB 素材描述无效"))
        for resource in descriptors:
            if not isinstance(resource, dict):
                raise Problem(422, tr("GLB 素材描述无效"))
            uri = resource.get("uri")
            if uri is not None and (not isinstance(uri, str) or not uri.startswith("data:")):
                raise Problem(422, tr("请将外部贴图与缓冲区嵌入 GLB 后导入"))
    while src.tell() < size:
        header = src.read(8)
        if len(header) != 8:
            raise Problem(422, tr("GLB 数据区段不完整"))
        length, _ = struct.unpack("<I4s", header)
        if length % 4 or length > size - src.tell():
            raise Problem(422, tr("GLB 数据区段越界"))
        src.seek(length, 1)
    if document:
        return data
    skins = data.get("skins") if isinstance(data.get("skins"), list) else []
    joints: set[int] = set()
    for skin in skins:
        if isinstance(skin, dict) and isinstance(skin.get("joints"), list):
            for j in skin["joints"]:
                if isinstance(j, int):
                    joints.add(j)
    animations = data.get("animations") if isinstance(data.get("animations"), list) else []
    meshes = data.get("meshes") if isinstance(data.get("meshes"), list) else []
    return {
        "joint_count": len(joints),
        "skin_count": len(skins),
        "animation_count": len(animations),
        "mesh_count": len(meshes),
    }


def inspect_glb_document(path: Path) -> dict:
    """Read the checked JSON and skip binary chunks, including embedded textures."""
    with path.open("rb") as src:
        return _inspect_glb_stream(src, path.stat().st_size, document=True)


def inspect_glb_meta(path: Path) -> dict:
    size = path.stat().st_size
    with path.open("rb") as src:
        return _inspect_glb_stream(src, size)


def inspect_glb_bytes_meta(data: bytes) -> dict:
    return _inspect_glb_stream(io.BytesIO(data), len(data))


def inspect_glb(path: Path) -> None:
    inspect_glb_meta(path)


def file_digest(path: Path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def user_config_dir() -> Path:
    """App configuration directory (Electron userData), holding only small pointer/settings files."""
    configured = (os.getenv("ASSET_STUDIO_CONFIG_DIR") or "").strip()
    if configured:
        return Path(configured)
    if os.name == "nt":
        base = Path(os.getenv("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        return base / "AssetStudio"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "AssetStudio"
    base = Path(os.getenv("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return base / "AssetStudio"


def pointer_file() -> Path:
    return user_config_dir() / "library.json"


def read_pointer(config_dir: Path | None = None) -> Path | None:
    target = (config_dir / "library.json") if config_dir is not None else pointer_file()
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Library pointer file unreadable ({target}): {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Library pointer file corrupt ({target}): expected JSON object")
    raw = data.get("path")
    if isinstance(raw, str) and raw.strip():
        return Path(raw.strip())
    return None


def default_root() -> Path:
    configured = (os.getenv("ASSET_STUDIO_DATA_DIR") or "").strip()
    if configured:
        return Path(configured)
    pointed = read_pointer()
    if pointed is not None:
        return pointed
    raise RuntimeError(
        tr(
            "未配置资产库位置：请设置环境变量 ASSET_STUDIO_DATA_DIR、传入 --data-dir，或先通过桌面应用创建指针文件 {pointer}。",
            pointer=str(pointer_file()),
        )
    )


def _split_prefix_rel(raw: str, prefix: str) -> str | None:
    r_norm = raw.replace("\\", "/").rstrip("/")
    p_norm = prefix.replace("\\", "/").rstrip("/")
    if not p_norm:
        return None
    win_like = os.name == "nt" or (len(p_norm) >= 2 and p_norm[1] == ":")
    r_cmp = r_norm.lower() if win_like else r_norm
    p_cmp = p_norm.lower() if win_like else p_norm
    if r_cmp == p_cmp:
        return ""
    if r_cmp.startswith(p_cmp + "/"):
        return r_norm[len(p_norm) + 1 :]
    return None


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def record_previous_root(library_root: Path, old_root: str | Path) -> dict:
    """Append old_root to <library_root>/library.json previousRoots atomically."""
    root = library_root.resolve()
    meta_path = root / "library.json"
    data: dict = {}
    if meta_path.is_file():
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Library metadata corrupt ({meta_path}): expected JSON object")
        data = loaded
    if not isinstance(data.get("id"), str) or not data["id"].strip():
        data["id"] = uuid.uuid4().hex
    if not isinstance(data.get("createdAt"), str):
        data["createdAt"] = datetime.now(timezone.utc).isoformat()
    prev = [str(p).strip() for p in (data.get("previousRoots") or []) if isinstance(p, str) and p.strip()]
    old_str = str(old_root).strip()
    if old_str and _split_prefix_rel(old_str, str(root)) != "":
        if not any(_split_prefix_rel(old_str, existing) == "" for existing in prev):
            prev.append(old_str)
    data["previousRoots"] = [p for p in prev if _split_prefix_rel(p, str(root)) != ""]
    _write_json_atomic(meta_path, data)
    return data


def read_token(root: Path) -> str:
    configured = os.getenv("ASSET_STUDIO_TOKEN")
    if configured is not None:
        if len(configured) < 24:
            raise ValueError("ASSET_STUDIO_TOKEN 至少 24 字符")
        return configured
    root.mkdir(parents=True, exist_ok=True)
    target = root / "token"
    if not target.exists():
        token = secrets.token_urlsafe(32)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            tmp.write(token.encode("ascii"))
        temp = Path(tmp.name)
        try:
            os.link(temp, target)
        except FileExistsError:
            pass
        finally:
            temp.unlink(missing_ok=True)
    value = target.read_text(encoding="ascii").strip()
    if len(value) < 24:
        raise ValueError("本地服务凭据不完整")
    return value


def _envelope(stored: dict) -> dict:
    """The sealed design in a stored command or answer; empty when it has none."""
    for place in (stored, stored.get("patch"), stored.get("data")):
        if isinstance(place, dict) and isinstance(place.get("vfxProtected"), dict):
            return place["vfxProtected"]
    return {}


def canonical(data) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


ASSET_CATEGORIES = (
    "character_anim",  # 角色成品动画
    "motion_clip",     # 纯动作骨架
    "rigged_char",     # 绑定角色底模
    "weapon_prop",     # 武器与挂件
    "scene_prop",      # 场景与道具
    "draft",           # 待清理/草稿
    "uncategorized",   # 未分类
)


MOTION_CATEGORIES = ("locomotion", "combat", "interact")


def motion_fields(skeleton_standard: str | None, motion_category: str | None) -> tuple[str, str]:
    """The explicit skeleton standard and motion category a producer records; unknown values are rejected."""
    if skeleton_standard:
        from .motion_edit import KNOWN_SKELETON_STANDARDS

        if skeleton_standard not in KNOWN_SKELETON_STANDARDS:
            raise ValueError(f"unknown skeletonStandard {skeleton_standard!r}; allowed: {', '.join(sorted(KNOWN_SKELETON_STANDARDS))}")
    if motion_category and motion_category not in MOTION_CATEGORIES:
        raise ValueError(f"unknown motionCategory {motion_category!r}; allowed: {', '.join(MOTION_CATEGORIES)}")
    return skeleton_standard or "", motion_category or ""


def normalize_category(raw: str | None) -> str:
    if raw is None:
        return ""
    val = str(raw).strip().lower()
    if not val:
        return ""
    if val in ASSET_CATEGORIES:
        return val
    raise Problem(422, tr("不支持的分类：{raw}（可选：{categories}）", raw=raw, categories=', '.join(ASSET_CATEGORIES)))


def normalize_tags(raw) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [part.strip() for part in raw.replace("，", ",").split(",")]
    elif isinstance(raw, (list, tuple)):
        items = [str(part).strip() for part in raw]
    else:
        raise Problem(422, tr("标签必须为字符串列表"))
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not item:
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(item)
    return cleaned


def _parse_tags(raw: str | None) -> list[str]:
    if not raw:
        return []
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("assets.tags must be a JSON array")
    return [str(t) for t in parsed if isinstance(t, str) and t.strip()]


def _parse_origin_presets(raw: str | None) -> list[str]:
    if not raw:
        return []
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("assets.origin_presets must be a JSON array")
    return sorted({str(p).strip() for p in parsed if isinstance(p, str) and p.strip()})


def _parse_origin_versions(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("assets.origin_versions must be a JSON object")
    return {str(k): str(v) for k, v in parsed.items() if k and v}


# What `assets.workflow_only` says of an asset that is kept but not listed: 1 an intermediate of a workflow, this one a
# version that a newer one took the place of.
REPLACED = 2


def _format_asset_row(row) -> dict:
    d = dict(row)
    if unmet := d.pop("unmet", None):  # the checks a person kept the model in spite of
        d["unmet"] = json.loads(unmet)
    unlisted = d.pop("workflow_only", 0)
    if unlisted == REPLACED:
        d["replaced"] = True
    elif unlisted:
        d["workflowIntermediate"] = True
    d["category"] = d.get("category") or ""
    d["tags"] = _parse_tags(d.get("tags"))
    origins = _parse_origin_presets(d.pop("origin_presets", None))
    versions = _parse_origin_versions(d.pop("origin_versions", None))
    mode = str(d.pop("storage_mode", None) or "plain")
    d["protected"] = bool(origins) or mode != "plain"
    if origins:
        d["originPresets"] = origins
    if versions:
        d["originVersions"] = versions
    d["storageMode"] = mode
    skel_std = str(d.pop("skeleton_standard", None) or "").strip()
    if skel_std:
        d["skeletonStandard"] = skel_std
    motion_cat = str(d.pop("motion_category", None) or "").strip()
    if motion_cat:
        d["motionCategory"] = motion_cat
    return d


class Store:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.objects = self.root / "objects"
        self.stage = self.root / "staging"
        self.exports = self.root / "exports"
        for directory in (self.objects, self.stage, self.exports):
            directory.mkdir(parents=True, exist_ok=True)
        self._meta_mtime: float = -1.0
        self.library_id: str = ""
        self._previous_roots: tuple[str, ...] = ()
        self._ensure_library_meta()
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
              CREATE TABLE IF NOT EXISTS assets(
                id TEXT PRIMARY KEY, name TEXT NOT NULL, sha256 TEXT UNIQUE NOT NULL,
                size INTEGER NOT NULL, source TEXT NOT NULL, createdAt REAL NOT NULL,
                category TEXT NOT NULL DEFAULT '', tags TEXT NOT NULL DEFAULT '[]');
              CREATE TABLE IF NOT EXISTS imports(
                asset_id TEXT NOT NULL, name TEXT NOT NULL, source TEXT NOT NULL, at REAL NOT NULL,
                PRIMARY KEY(asset_id,name,source));
              CREATE TABLE IF NOT EXISTS revisions(
                id TEXT PRIMARY KEY,asset TEXT NOT NULL,parent TEXT,operation TEXT NOT NULL,
                name TEXT NOT NULL,source TEXT NOT NULL,created REAL NOT NULL);
              CREATE INDEX IF NOT EXISTS revision_asset ON revisions(asset,created);
              CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, body TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL,
                client TEXT, lease TEXT, until REAL, result TEXT);
              CREATE INDEX IF NOT EXISTS job_queue ON jobs(status,created);
              CREATE TABLE IF NOT EXISTS publications(
                asset_id TEXT PRIMARY KEY, owner TEXT, since REAL, receipt TEXT);
              CREATE TABLE IF NOT EXISTS joints(
                asset_id TEXT PRIMARY KEY, body TEXT NOT NULL, at REAL NOT NULL);
            """)
            # Versions before kept the lock of a project here: a row without a receipt that named its `owner`.
            if db.execute("SELECT 1 FROM publications WHERE receipt IS NULL").fetchone():
                db.execute("DELETE FROM publications WHERE receipt IS NULL")
            # Safe forward migration for existing catalog.sqlite3 databases
            cols = {row["name"] for row in db.execute("PRAGMA table_info(assets)").fetchall()}
            if "category" not in cols:
                db.execute("ALTER TABLE assets ADD COLUMN category TEXT NOT NULL DEFAULT ''")
            if "tags" not in cols:
                db.execute("ALTER TABLE assets ADD COLUMN tags TEXT NOT NULL DEFAULT '[]'")
            if "origin_presets" not in cols:
                db.execute("ALTER TABLE assets ADD COLUMN origin_presets TEXT NOT NULL DEFAULT '[]'")
            if "origin_versions" not in cols:
                db.execute("ALTER TABLE assets ADD COLUMN origin_versions TEXT NOT NULL DEFAULT '{}'")
            if "storage_mode" not in cols:
                db.execute("ALTER TABLE assets ADD COLUMN storage_mode TEXT NOT NULL DEFAULT 'plain'")
            if "workflow_only" not in cols:
                db.execute("ALTER TABLE assets ADD COLUMN workflow_only INTEGER NOT NULL DEFAULT 0")
            if "skeleton_standard" not in cols:
                db.execute("ALTER TABLE assets ADD COLUMN skeleton_standard TEXT NOT NULL DEFAULT ''")
            if "motion_category" not in cols:
                db.execute("ALTER TABLE assets ADD COLUMN motion_category TEXT NOT NULL DEFAULT ''")

    @staticmethod
    def _register_visibility(db, ident, was_new, operation, source, filename, cat, tag_json):
        # GLBs are content addressed. Never demote a visible model when a later build
        # produces the same bytes. An explicit import or delivery promotes a draft.
        op = operation if isinstance(operation, dict) else {}
        approval = op.get("userApproval") or {}
        accepted = (isinstance(approval, dict) and approval.get("channel") in ("in_app", "desktop_os")
                    and approval.get("interruptId") and ident == f"glb-{approval.get('modelSha256')}")
        draft = (op.get("workflowIntermediate") is True or str(source).startswith("workflow:")
                 or (source == "workflow" and op.get("node") in ("join","iface","render"))
                 or (op.get("kind") == "highpoly_master" and bool(op.get("runId"))
                     and op.get("masterOnly") is not True and not accepted))
        if draft and was_new:
            db.execute("UPDATE assets SET workflow_only=1 WHERE id=?", (ident,))
        elif not draft and not was_new:
            db.execute("UPDATE assets SET workflow_only=0,name=?,source=?,category=?,tags=? "
                       "WHERE id=? AND workflow_only<>0", (filename, source, cat, tag_json, ident))

    def _ensure_library_meta(self) -> None:
        meta_path = self.root / "library.json"
        if not meta_path.is_file():
            data = {
                "id": uuid.uuid4().hex,
                "createdAt": datetime.now(timezone.utc).isoformat(),
                "previousRoots": [],
            }
            _write_json_atomic(meta_path, data)
        self._load_library_meta()

    def _load_library_meta(self) -> None:
        meta_path = self.root / "library.json"
        if not meta_path.is_file():
            self._meta_mtime = -1.0
            self._previous_roots = ()
            return
        mtime = meta_path.stat().st_mtime
        if mtime == self._meta_mtime:
            return
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Library metadata corrupt ({meta_path}): expected JSON object")
        if isinstance(data, dict):
            self.library_id = str(data.get("id") or self.library_id or "")
            raw_prev = data.get("previousRoots")
            if isinstance(raw_prev, list):
                cleaned = [
                    str(p).strip()
                    for p in raw_prev
                    if isinstance(p, str) and p.strip() and _split_prefix_rel(str(p).strip(), str(self.root)) != ""
                ]
                # Match longest prefix first so nested previous roots resolve accurately.
                cleaned.sort(key=lambda p: len(p.replace("\\", "/").rstrip("/")), reverse=True)
                self._previous_roots = tuple(cleaned)
            else:
                self._previous_roots = ()
        self._meta_mtime = mtime

    @property
    def previous_roots(self) -> tuple[str, ...]:
        self._load_library_meta()
        return self._previous_roots

    def resolve(self, raw_path: str | Path) -> Path:
        """Map an absolute path stored under any previous library root to the current root.

        Paths outside the library (external engine projects, user-installed editors) are returned untouched.
        """
        if isinstance(raw_path, Path):
            text = str(raw_path)
        else:
            text = str(raw_path or "")
        if not text:
            return Path(text)
        for prev in self.previous_roots:
            rel = _split_prefix_rel(text, prev)
            if rel is not None:
                return self.root if not rel else self.root.joinpath(*rel.split("/"))
        return Path(text)

    def connect(self):
        db = sqlite3.connect(self.root / "catalog.sqlite3", timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def write(self):
        with closing(self.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def _parent_origins(self, db: sqlite3.Connection, parent_id: str | None) -> tuple[str | None, list[str]]:
        if not parent_id:
            return None, []
        rev = db.execute("SELECT id, asset FROM revisions WHERE id=? OR asset=? ORDER BY created DESC LIMIT 1",
                         (parent_id, parent_id)).fetchone()
        if not rev:
            raise Problem(404, tr("父版本不存在"))
        row = db.execute("SELECT origin_presets FROM assets WHERE id=?", (rev["asset"],)).fetchone()
        return rev["id"], _parse_origin_presets(row["origin_presets"] if row else None)

    def _origins(self, ident: str, parent_id: str | None, named: Sequence[str] | None) -> tuple[list[str], bool]:
        """The paid presets a file belongs to: those named, those of its parent and, when this very file lies here
        already, those it has. Also whether that one simply stays as it is, because this copy comes without any origin."""
        with closing(self.connect()) as db:
            _, inherited = self._parent_origins(db, parent_id)
            row = db.execute("SELECT sha256, storage_mode, origin_presets FROM assets WHERE id=?", (ident,)).fetchone()
        mode = row["storage_mode"] if row else "plain"
        had = _parse_origin_presets(row["origin_presets"]) if mode != "plain" else []
        given = {*(str(p).strip() for p in named or () if str(p).strip()), *inherited}
        intact = bool(had) and (mode == "preset_ref" or (self.objects / (row["sha256"] + ".asenc")).is_file())
        return sorted(given | {*had}), intact and not given

    def _write_encrypted_object(self, digest: str, enc_blob: bytes) -> Path:
        dest = self.objects / (digest + ".asenc")
        fd, tmp_name = tempfile.mkstemp(dir=self.stage, prefix=".enc-", suffix=".tmp")
        tmp = Path(tmp_name)
        try:
            if os.name != "nt":
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(enc_blob)
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        # Never keep a clear copy alongside the encrypted object.
        (self.objects / (digest + ".glb")).unlink(missing_ok=True)
        return dest

    def add_protected_preset_ref(
        self,
        preset_asset_id: str,
        data: bytes,
        name: str,
        source: str = "builtin",
        parent_id: str | None = None,
        operation=None,
        category: str | None = None,
        tags: list[str] | None = None,
        skeleton_standard: str | None = None,
        motion_category: str | None = None,
    ) -> dict:
        """Record an unmodified paid cloud preset in the library without writing a clear GLB to disk.
        Its bytes are loaded through preset_store.open(preset_asset_id) on every use."""
        from . import projects

        inspect_glb_bytes_meta(data)
        digest = hashlib.sha256(data).hexdigest()
        ident = "glb-" + digest
        filename = name.strip() or tr("模型.glb")
        size = len(data)
        cat = normalize_category(category) or "uncategorized"
        tag_json = json.dumps(normalize_tags(tags), ensure_ascii=False)
        target_project = projects.resolve_write_project(self)
        origins_json = json.dumps([preset_asset_id], ensure_ascii=False)
        with self.write() as db:
            parent, _ = self._parent_origins(db, parent_id)
            operation = operation if operation is not None else {"type": "import"}
            op = canonical(operation)
            revision = hashlib.sha256(canonical([parent, ident, filename, source, operation]).encode()).hexdigest()
            now = time.time()
            existing = db.execute("SELECT storage_mode FROM assets WHERE id=?", (ident,)).fetchone()
            was_new = existing is None
            skel_std, mot_cat = motion_fields(skeleton_standard, motion_category)
            if was_new:
                db.execute(
                    "INSERT INTO assets(id,name,sha256,size,source,createdAt,category,tags,origin_presets,origin_versions,storage_mode,skeleton_standard,motion_category)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?,'preset_ref',?,?)",
                    (ident, filename, digest, size, source, now, cat, tag_json, origins_json, "{}", skel_std, mot_cat),
                )
                projects.record_item_in_tx(db, "asset", ident, target_project)
            else:
                if existing["storage_mode"] != "preset_ref":
                    db.execute(
                        "UPDATE assets SET origin_presets=?, origin_versions='{}', storage_mode='preset_ref' WHERE id=?",
                        (origins_json, ident),
                    )
                if skel_std:
                    db.execute("UPDATE assets SET skeleton_standard=? WHERE id=?", (skel_std, ident))
                if mot_cat:
                    db.execute("UPDATE assets SET motion_category=? WHERE id=?", (mot_cat, ident))
            (self.objects / (digest + ".glb")).unlink(missing_ok=True)
            db.execute("INSERT OR IGNORE INTO imports VALUES(?,?,?,?)", (ident, filename, source, now))
            db.execute("INSERT OR IGNORE INTO revisions VALUES(?,?,?,?,?,?,?)",
                       (revision, ident, parent, op, filename, source, now))
            result = _format_asset_row(db.execute("SELECT * FROM assets WHERE id=?", (ident,)).fetchone())
            return {**result, "revisionId": revision, "parentRevision": parent, "projectId": target_project}

    def add_staged(self, temp: Path, name: str, source: str, parent_id: str | None = None,
                   operation=None, category: str | None = None, tags: list[str] | None = None,
                   origin_presets: Sequence[str] | None = None, *,
                   skeleton_standard: str | None = None, motion_category: str | None = None):
        from . import projects
        from .presets import store as preset_store

        inspect_glb_meta(temp)
        digest = file_digest(temp)
        ident = "glb-" + digest
        filename = name.strip() or tr("模型.glb")
        size = temp.stat().st_size
        cat = normalize_category(category) or "uncategorized"
        tag_json = json.dumps(normalize_tags(tags), ensure_ascii=False)
        target_project = projects.resolve_write_project(self)
        # Check inherited protection before sealing so we can encrypt outside the write lock if needed.
        origins, kept = self._origins(ident, parent_id, origin_presets)
        enc_blob: bytes | None = None
        origin_versions: dict[str, str] = {}
        if origins and not kept:
            enc_blob, origin_versions = preset_store.seal_derivative(origins, temp.read_bytes(), ident)
        with self.write() as db:
            parent, _ = self._parent_origins(db, parent_id)
            operation = operation if operation is not None else {"type": "import"}
            op = canonical(operation)
            revision = hashlib.sha256(canonical([parent, ident, filename, source, operation]).encode()).hexdigest()
            if origins:
                if enc_blob is not None:
                    self._write_encrypted_object(digest, enc_blob)
                temp.unlink(missing_ok=True)
                mode = "encrypted"
            else:
                dest = self.objects / (digest + ".glb")
                if not dest.exists() or dest.stat().st_size != size or file_digest(dest) != digest:
                    os.replace(temp, dest)
                mode = "plain"
            now = time.time()
            was_new = db.execute("SELECT 1 FROM assets WHERE id=?", (ident,)).fetchone() is None
            origins_json = json.dumps(origins, ensure_ascii=False)
            versions_json = json.dumps(origin_versions, ensure_ascii=False)
            skel_std, mot_cat = motion_fields(skeleton_standard, motion_category)
            db.execute(
                "INSERT OR IGNORE INTO assets(id,name,sha256,size,source,createdAt,category,tags,origin_presets,origin_versions,storage_mode,skeleton_standard,motion_category)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ident, filename, digest, size, source, now, cat, tag_json, origins_json, versions_json, mode, skel_std, mot_cat),
            )
            if not was_new:
                if origins and not kept:
                    db.execute(
                        "UPDATE assets SET origin_presets=?, origin_versions=?, storage_mode='encrypted' WHERE id=?",
                        (origins_json, versions_json, ident),
                    )
                if skel_std:
                    db.execute("UPDATE assets SET skeleton_standard=? WHERE id=?", (skel_std, ident))
                if mot_cat:
                    db.execute("UPDATE assets SET motion_category=? WHERE id=?", (mot_cat, ident))
            if was_new:
                projects.record_item_in_tx(db, "asset", ident, target_project)
            else:
                turn_work.note_in_tx(db, "asset", ident)  # the same file again is still what the turn brought in
            db.execute("INSERT OR IGNORE INTO imports VALUES(?,?,?,?)", (ident, filename, source, now))
            self._register_visibility(db, ident, was_new, operation, source, filename, cat, tag_json)
            db.execute("INSERT OR IGNORE INTO revisions VALUES(?,?,?,?,?,?,?)",
                       (revision, ident, parent, op, filename, source, now))
            result = _format_asset_row(db.execute("SELECT * FROM assets WHERE id=?", (ident,)).fetchone())
            return {**result, "revisionId": revision, "parentRevision": parent, "projectId": target_project}

    def import_path(self, path: Path, source: str = "local", parent_id: str | None = None,
                    operation=None, name: str | None = None,
                    category: str | None = None, tags: list[str] | None = None,
                    origin_presets: Sequence[str] | None = None, *,
                    skeleton_standard: str | None = None, motion_category: str | None = None):
        from . import storage

        if not path.is_file():
            raise Problem(404, tr("找不到要导入的 GLB 文件"))
        if path.suffix.lower() != ".glb":
            raise Problem(422, tr("请选择 .glb 模型文件"))
        storage.need_room(self.stage, path.stat().st_size)
        with tempfile.NamedTemporaryFile(dir=self.stage, delete=False) as target:
            temp = Path(target.name)
        try:
            with path.open("rb") as src, temp.open("wb") as target:
                shutil.copyfileobj(src, target, 1024 * 1024)
            return self.add_staged(temp, name or path.name, source, parent_id, operation,
                                   category=category, tags=tags, origin_presets=origin_presets,
                                   skeleton_standard=skeleton_standard, motion_category=motion_category)
        finally:
            temp.unlink(missing_ok=True)

    def import_bytes(self, data: bytes, name: str, source: str = "local", parent_id: str | None = None,
                     operation=None, category: str | None = None, tags: list[str] | None = None,
                     origin_presets: Sequence[str] | None = None,
                     skeleton_standard: str | None = None, motion_category: str | None = None):
        """A GLB held in memory. Plain for free/local assets; encrypted in memory without touching disk in the clear
        when derived from a paid cloud preset."""
        from . import projects
        from .presets import store as preset_store

        digest = hashlib.sha256(data).hexdigest()
        ident = "glb-" + digest
        origins, kept = self._origins(ident, parent_id, origin_presets)
        if origins:
            inspect_glb_bytes_meta(data)
            filename = name.strip() or tr("模型.glb")
            size = len(data)
            cat = normalize_category(category) or "uncategorized"
            tag_json = json.dumps(normalize_tags(tags), ensure_ascii=False)
            target_project = projects.resolve_write_project(self)
            enc_blob, origin_versions = (None, {}) if kept else preset_store.seal_derivative(origins, data, ident)
            with self.write() as db:
                parent, _ = self._parent_origins(db, parent_id)
                operation = operation if operation is not None else {"type": "import"}
                op = canonical(operation)
                revision = hashlib.sha256(canonical([parent, ident, filename, source, operation]).encode()).hexdigest()
                if enc_blob is not None:
                    self._write_encrypted_object(digest, enc_blob)
                now = time.time()
                was_new = db.execute("SELECT 1 FROM assets WHERE id=?", (ident,)).fetchone() is None
                origins_json = json.dumps(origins, ensure_ascii=False)
                versions_json = json.dumps(origin_versions, ensure_ascii=False)
                skel_std, mot_cat = motion_fields(skeleton_standard, motion_category)
                db.execute(
                    "INSERT OR IGNORE INTO assets(id,name,sha256,size,source,createdAt,category,tags,origin_presets,origin_versions,storage_mode,skeleton_standard,motion_category)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?,'encrypted',?,?)",
                    (ident, filename, digest, size, source, now, cat, tag_json, origins_json, versions_json, skel_std, mot_cat),
                )
                if not was_new:
                    if not kept:
                        db.execute(
                            "UPDATE assets SET origin_presets=?, origin_versions=?, storage_mode='encrypted' WHERE id=?",
                            (origins_json, versions_json, ident),
                        )
                    if skel_std:
                        db.execute("UPDATE assets SET skeleton_standard=? WHERE id=?", (skel_std, ident))
                    if mot_cat:
                        db.execute("UPDATE assets SET motion_category=? WHERE id=?", (mot_cat, ident))
                if was_new:
                    projects.record_item_in_tx(db, "asset", ident, target_project)
                else:
                    turn_work.note_in_tx(db, "asset", ident)  # the same file again is still what the turn brought in
                db.execute("INSERT OR IGNORE INTO imports VALUES(?,?,?,?)", (ident, filename, source, now))
                self._register_visibility(db, ident, was_new, operation, source, filename, cat, tag_json)
                db.execute("INSERT OR IGNORE INTO revisions VALUES(?,?,?,?,?,?,?)",
                           (revision, ident, parent, op, filename, source, now))
                result = _format_asset_row(db.execute("SELECT * FROM assets WHERE id=?", (ident,)).fetchone())
                return {**result, "revisionId": revision, "parentRevision": parent, "projectId": target_project}
        with tempfile.NamedTemporaryFile(dir=self.stage, delete=False) as target:
            temp = Path(target.name)
            target.write(data)
        try:
            return self.add_staged(temp, name, source, parent_id, operation, category=category, tags=tags,
                                   skeleton_standard=skeleton_standard, motion_category=motion_category)
        finally:
            temp.unlink(missing_ok=True)

    def list_assets(self, category: str | None = None, tag: str | None = None,
                    query: str | None = None, project: str | None = None):
        from . import projects

        with closing(self.connect()) as db:
            rows = [_format_asset_row(r) for r in db.execute("""
              SELECT assets.*,
                (SELECT id FROM revisions WHERE asset=assets.id ORDER BY created DESC LIMIT 1) AS revisionId,
                (SELECT p.asset FROM revisions r JOIN revisions p ON r.parent=p.id
                 WHERE r.asset=assets.id AND r.parent IS NOT NULL ORDER BY r.created DESC LIMIT 1) AS parentAssetId,
                (SELECT CASE WHEN json_valid(operation) THEN json_extract(operation, '$.unmet') END FROM revisions WHERE asset=assets.id
                 ORDER BY created DESC LIMIT 1) AS unmet
              FROM assets WHERE workflow_only=0 ORDER BY createdAt DESC,id""")]
        if category and category != "all":
            cat = normalize_category(category)
            rows = [r for r in rows if r["category"] == cat]
        if tag:
            t_low = tag.strip().lower()
            rows = [r for r in rows if any(t.lower() == t_low for t in r["tags"])]
        if query:
            q = query.strip().lower()
            rows = [
                r for r in rows
                if q in r["name"].lower()
                or q in r["source"].lower()
                or q in r["category"].lower()
                or any(q in t.lower() for t in r["tags"])
            ]
        return projects.filter_items(self, "asset", rows, project=project)

    def update_asset_meta(self, ident: str, *, name: str | None = None,
                          category: str | None = None, tags: list[str] | None = None,
                          skeleton_standard: str | None = None,
                          motion_category: str | None = None) -> dict:
        with self.write() as db:
            row = db.execute("SELECT * FROM assets WHERE id=?", (ident,)).fetchone()
            if not row:
                raise Problem(404, tr("模型未入库"))
            new_name = row["name"]
            if name is not None:
                cleaned_name = name.strip()
                if not cleaned_name:
                    raise Problem(422, tr("资产名称不能为空"))
                new_name = cleaned_name
            new_cat = row["category"] if category is None else (normalize_category(category) or "uncategorized")
            new_tags = row["tags"] if tags is None else json.dumps(normalize_tags(tags), ensure_ascii=False)
            new_skel = row["skeleton_standard"] if skeleton_standard is None else str(skeleton_standard).strip()
            new_mcat = row["motion_category"] if motion_category is None else str(motion_category).strip()
            db.execute(
                "UPDATE assets SET name=?, category=?, tags=?, skeleton_standard=?, motion_category=? WHERE id=?",
                (new_name, new_cat, new_tags, new_skel, new_mcat, ident),
            )
            updated = _format_asset_row(db.execute("""
              SELECT assets.*, (SELECT id FROM revisions WHERE asset=assets.id
                ORDER BY created DESC LIMIT 1) AS revisionId FROM assets WHERE id=?""", (ident,)).fetchone())
            return updated

    def set_aside(self, ident: str) -> None:
        """Takes a version that a newer one replaces out of the list. It stays in the history of that one."""
        self.asset(ident)
        with self.write() as db:
            db.execute("UPDATE assets SET workflow_only=? WHERE id=?", (REPLACED, ident))

    def bring_back(self, ident: str) -> None:
        self.asset(ident)
        with self.write() as db:
            db.execute("UPDATE assets SET workflow_only=0 WHERE id=? AND workflow_only=?", (ident, REPLACED))

    @staticmethod
    def _replaced_with(db, ident: str, gone: set[str]) -> list[str]:
        """The replaced versions of `ident`, unless an asset that stays was made from them too."""
        def line(start: str, step: str) -> set[str]:
            return {row["asset"] for row in db.execute(f"""
              WITH RECURSIVE line(id) AS (SELECT id FROM revisions WHERE asset=? UNION {step})
              SELECT DISTINCT r.asset FROM revisions r JOIN line ON r.id=line.id""", (start,))} - {start}

        up = "SELECT r.parent FROM revisions r JOIN line ON r.id=line.id WHERE r.parent IS NOT NULL"
        down = "SELECT r.id FROM revisions r JOIN line ON r.parent=line.id"
        state = {row["id"]: row["workflow_only"] for row in db.execute("SELECT id, workflow_only FROM assets")}
        return [found for found in sorted(line(ident, up) | line(ident, down)) if state.get(found) == REPLACED
                and not any(state.get(later, REPLACED) != REPLACED for later in line(found, down) - gone)]

    def delete_assets(self, idents: list[str]) -> dict:
        """Deletes assets with the replaced versions only they were made from. A motion that the keys of another one lie on is
        only taken out of the list, and deleted with that one."""
        from . import motion_doc

        cleaned = [str(i).strip() for i in idents if str(i).strip()]
        if not cleaned:
            raise Problem(422, tr("请至少选择一个要删除的资产"))
        deleted: list[str] = []
        skipped: list[str] = []
        reclaim_shas: list[str] = []
        bases = motion_doc.bases(self)
        with self.write() as db:
            asked = set(cleaned)
            older = [found for ident in asked for found in self._replaced_with(db, ident, asked)]
            for ident in dict.fromkeys([*cleaned, *older]):
                row = db.execute("SELECT id, sha256 FROM assets WHERE id=?", (ident,)).fetchone()
                if not row:
                    skipped.append(ident)
                    continue
                if any(db.execute("SELECT 1 FROM assets WHERE id=?", (other,)).fetchone() for other in bases.get(ident, set()) - asked - set(older)):
                    db.execute("UPDATE assets SET workflow_only=? WHERE id=?", (REPLACED, ident))
                    deleted.append(ident)
                    continue
                sha = row["sha256"]
                db.execute("DELETE FROM assets WHERE id=?", (ident,))
                db.execute("DELETE FROM imports WHERE asset_id=?", (ident,))
                db.execute("DELETE FROM revisions WHERE asset=?", (ident,))
                # publish.py stores receipts keyed by json.dumps([lock_project, target, ident]);
                # match both that JSON array form and any legacy bare asset_id rows.
                db.execute(
                    "DELETE FROM publications WHERE asset_id=? OR (json_valid(asset_id) AND json_type(asset_id)='array' AND json_extract(asset_id, '$[2]')=?)",
                    (ident, ident),
                )
                db.execute("DELETE FROM joints WHERE asset_id=?", (ident,))
                still_used = db.execute("SELECT 1 FROM assets WHERE sha256=? LIMIT 1", (sha,)).fetchone()
                if not still_used:
                    reclaim_shas.append(sha)
                deleted.append(ident)
            if deleted:
                from . import projects
                projects.remove_items_in_tx(db, "asset", deleted)
        freed_bytes = 0
        warnings: list[str] = []
        for sha in reclaim_shas:
            for ext in (".glb", ".asenc"):
                blob = self.objects / (sha + ext)
                if blob.is_file():
                    try:
                        size = blob.stat().st_size
                        blob.unlink(missing_ok=True)
                        freed_bytes += size
                    except OSError as exc:
                        warnings.append(f"{blob.name}: {exc}")
        return {
            "ok": True,
            "deleted": deleted,
            "skipped": skipped,
            "freedBytes": freed_bytes,
            **({"warnings": warnings} if warnings else {}),
        }

    def delete_asset(self, ident: str) -> dict:
        res = self.delete_assets([ident])
        if not res["deleted"]:
            raise Problem(404, tr("模型未入库"))
        return res

    def history(self, ident):
        """The versions an asset was made from, and the replaced ones made from those; `replaced` marks what the list hides."""
        self.asset(ident)
        with closing(self.connect()) as db:
            rows = db.execute("""
              WITH RECURSIVE lineage(id) AS (
                SELECT id FROM revisions WHERE asset=:own
                UNION SELECT revisions.parent FROM revisions JOIN lineage ON revisions.id=lineage.id
                WHERE revisions.parent IS NOT NULL
                UNION SELECT later.id FROM revisions AS later JOIN lineage ON later.parent=lineage.id
                JOIN revisions AS made_from ON made_from.id=lineage.id
                JOIN assets AS a ON a.id=made_from.asset JOIN assets AS b ON b.id=later.asset
                WHERE b.workflow_only=:replaced AND (a.workflow_only=:replaced OR a.id=:own))
              SELECT rev.*, assets.workflow_only=:replaced AS replaced FROM revisions AS rev JOIN lineage ON rev.id=lineage.id
              LEFT JOIN assets ON assets.id=rev.asset ORDER BY created DESC
            """, {"own": ident, "replaced": REPLACED})
            return [{**dict(r), "operation": json.loads(r["operation"]), "replaced": bool(r["replaced"])} for r in rows]

    def versions(self, ident: str) -> tuple[set[str], set[str]]:
        """Assets made from one another by editing or processing: (those `ident` was made from or that were made from it, the
        whole family, which also has the other results made from its sources). Neither includes `ident` itself."""
        def walk(db, start: set[str], step: str) -> set[str]:
            marks = ",".join("?" * len(start))
            return {r["id"] for r in db.execute(
                f"WITH RECURSIVE line(id) AS (SELECT id FROM revisions WHERE id IN ({marks}) UNION {step}) SELECT id FROM line",
                tuple(start))}

        up = "SELECT r.parent FROM revisions r JOIN line ON r.id=line.id WHERE r.parent IS NOT NULL"
        down = "SELECT r.id FROM revisions r JOIN line ON r.parent=line.id"

        def assets(db, ids: set[str]) -> set[str]:
            marks = ",".join("?" * len(ids))
            return {r["asset"] for r in db.execute(f"SELECT DISTINCT asset FROM revisions WHERE id IN ({marks})", tuple(ids))} - {ident}

        with closing(self.connect()) as db:
            own = {r["id"] for r in db.execute("SELECT id FROM revisions WHERE asset=?", (ident,))}
            sources = walk(db, own, up)
            return assets(db, sources | walk(db, own, down)), assets(db, walk(db, sources, down))

    def operation(self, ident: str) -> dict:
        """The record of what made the asset itself, not one of its sources. `asset()` does not carry it."""
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT operation FROM revisions WHERE asset=? ORDER BY created DESC LIMIT 1", (ident,)
            ).fetchone()
        if row is None:
            raise Problem(404, tr("模型未入库"))
        return json.loads(row["operation"])

    def asset(self, ident: str):
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM assets WHERE id=?", (ident,)).fetchone()
            if not row:
                raise Problem(404, tr("模型未入库"))
            out = _format_asset_row(row)
            return out

    def joints(self, ident: str) -> list:
        """Checked joints in glTF world, see core_daemon/joints.py. Empty when none were declared."""
        with closing(self.connect()) as db:
            row = db.execute("SELECT body FROM joints WHERE asset_id=?", (ident,)).fetchone()
        return json.loads(row["body"]) if row else []

    def set_joints(self, ident: str, records: list):
        with self.write() as db:
            if records:
                db.execute("INSERT OR REPLACE INTO joints VALUES(?,?,?)", (ident, canonical(records), time.time()))
            else:
                db.execute("DELETE FROM joints WHERE asset_id=?", (ident,))

    def is_protected(self, ident: str) -> bool:
        try:
            asset = self.asset(ident)
        except Problem:
            return False
        return bool(asset.get("protected"))

    def origin_presets(self, ident: str | None) -> list[str]:
        if not ident:
            return []
        try:
            asset = self.asset(ident)
        except Problem:
            return []
        return list(asset.get("originPresets") or [])

    def combined_origin_presets(self, *idents: str | None, extra: Sequence[str] | None = None) -> list[str]:
        combined: set[str] = set()
        for ident in idents:
            if ident:
                combined.update(self.origin_presets(ident))
        for pid in extra or []:
            if pid:
                combined.add(str(pid))
        return sorted(combined)

    def check_asset_access(self, ident: str) -> dict:
        """Verify an asset exists and, when derived from a paid cloud preset, currently holds a live cloud grant."""
        from .presets import store as preset_store

        asset = self.asset(ident)
        mode = asset.get("storageMode") or "plain"
        origins = list(asset.get("originPresets") or [])
        if mode == "preset_ref":
            if not origins:
                raise Problem(409, tr("源模型文件缺失或校验失败，请重新导入"))
            preset_store.require_live_grant(origins[0])
            return asset
        if mode == "encrypted":
            enc_path = self.objects / (asset["sha256"] + ".asenc")
            if not enc_path.is_file() or not origins:
                raise Problem(409, tr("源模型文件缺失或校验失败，请重新导入"))
            for pid in origins:
                preset_store.require_live_grant(pid)
            return asset
        path = self.objects / (asset["sha256"] + ".glb")
        if not path.is_file() or path.stat().st_size != asset["size"] or file_digest(path) != asset["sha256"]:
            raise Problem(409, tr("源模型文件缺失或校验失败，请重新导入"))
        return asset

    def read_asset_bytes(self, ident: str, *, purpose: str = "viewport") -> bytes:
        """Return the GLB bytes in memory. Plain assets read from disk; protected references and encrypted
        derivatives require a live grant through preset_store and are decrypted in memory only."""
        from .presets import store as preset_store

        asset = self.asset(ident)
        mode = asset.get("storageMode") or "plain"
        origins = list(asset.get("originPresets") or [])
        if mode == "preset_ref":
            if not origins:
                raise Problem(409, tr("源模型文件缺失或校验失败，请重新导入"))
            return preset_store.open(origins[0], purpose=purpose)
        if mode == "encrypted":
            enc_path = self.objects / (asset["sha256"] + ".asenc")
            if not enc_path.is_file() or not origins:
                raise Problem(409, tr("源模型文件缺失或校验失败，请重新导入"))
            plain = preset_store.open_derivative(origins, asset.get("originVersions") or {}, enc_path.read_bytes(), ident)
            if len(plain) != asset["size"] or hashlib.sha256(plain).hexdigest() != asset["sha256"]:
                raise Problem(409, tr("源模型文件缺失或校验失败，请重新导入"))
            if purpose in ("viewport", "export"):
                return preset_store.apply_decrypted_bytes_hook(
                    plain,
                    purpose=purpose,
                    asset_id=ident,
                    origin_presets=origins,
                    family="model",
                )
            return plain
        path = self.objects / (asset["sha256"] + ".glb")
        if not path.is_file() or path.stat().st_size != asset["size"] or file_digest(path) != asset["sha256"]:
            raise Problem(409, tr("源模型文件缺失或校验失败，请重新导入"))
        return path.read_bytes()

    @contextmanager
    def open_asset_path(self, ident: str, *, purpose: str = "internal") -> Iterator[Path]:
        """Yield a filesystem Path for an asset. Plain assets yield their stored file directly; protected assets
        decrypt into an owner-only (0600) temporary file removed in `finally`."""
        asset = self.asset(ident)
        mode = asset.get("storageMode") or "plain"
        if mode == "plain":
            yield self.asset_path(ident)
            return
        data = self.read_asset_bytes(ident, purpose=purpose)
        fd, name = tempfile.mkstemp(prefix="as_prot_", suffix=".glb", dir=self.stage)
        path = Path(name)
        try:
            if os.name != "nt":
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as out:
                out.write(data)
            yield path
        finally:
            path.unlink(missing_ok=True)

    def asset_path(self, ident: str):
        asset = self.asset(ident)
        mode = asset.get("storageMode") or "plain"
        if mode != "plain":
            self.check_asset_access(ident)
            raise Problem(409, tr("受保护的付费资产不能直接暴露本地明文路径，请通过受控接口读取"), code="PROTECTED_ASSET")
        path = self.objects / (asset["sha256"] + ".glb")
        if not path.is_file() or path.stat().st_size != asset["size"] or file_digest(path) != asset["sha256"]:
            raise Problem(409, tr("源模型文件缺失或校验失败，请重新导入"))
        return path

    @staticmethod
    def job_row(row):
        if not row:
            raise Problem(404, tr("未找到命令"))
        status = row["status"]
        if status == "dispatched" and row["until"] < time.time():
            status = "outcome_unknown"
        return {"id": row["id"], "status": status,
                "result": json.loads(row["result"]) if row["result"] else None}

    def _seal_command_for_storage(self, command: dict, origin: str | None) -> tuple[dict, str | None]:
        """Seal any paid VFX design graph inside a queued workspace command so catalog.sqlite3 holds no clear copy."""
        from . import scenes

        if origin is None and (command.get("type") != "item.add" or not isinstance(command.get("vfx"), dict) or not scenes._item_paid_origin(command)):
            return command, None
        plain_hash = hashlib.sha256(canonical(command).encode("utf-8")).hexdigest()
        if origin is not None:
            patch = dict(command["patch"])
            envelope = scenes.seal_design(patch.pop("vfx"), origin, _CHANGED_DESIGN)
            return {**command, "patch": {**patch, "vfxProtected": {**envelope, "plainHash": plain_hash}}}, plain_hash
        sealed_item = scenes._protect_scene_for_storage({"items": [command]})["items"][0]
        if isinstance(sealed_item.get("vfxProtected"), dict):
            sealed_item["vfxProtected"]["plainHash"] = plain_hash
        return sealed_item, plain_hash

    def submit(self, ident: str, command: dict, *, provider: bool = False, origin: str | None = None, sealed: bool = False):
        """Queue a command. `provider`: it is one for the pages of the model websites, which `website_task` alone sends.
        The other two are for a step of a run that changes a placed effect of a paid preset: `origin`, the preset that the design
        in an `item.update` came from, and `sealed`, that the answer to an `item.read` keeps the design, sealed, instead of leaving it out."""
        if not ident or len(ident) > 128 or not isinstance(command.get("type"), str):
            raise Problem(422, tr("命令需要 id 与 type"))
        if _SEALED in command:
            raise Problem(422, tr("不认识的输入：{names}", names=_SEALED))
        if (command["type"] in PROVIDER_COMMANDS) != provider:
            raise Problem(422, tr("命令 {type} 不能直接发送。要在建模网站上生成模型，请启动工作流 {workflow}",
                                  type=command["type"], workflow="model_3d.standard"))
        if command["type"] == "item.update":
            from . import scenes

            scenes.refuse_origin(command.get("patch"))
        try:
            canonical(command)  # before a design in it is sealed
        except (TypeError, ValueError):
            raise Problem(422, tr("命令不是合法 JSON"))
        stored_cmd, sealed_hash = self._seal_command_for_storage(command, origin)
        body = canonical({**stored_cmd, _SEALED: True} if sealed else stored_cmd)
        if len(body.encode()) > MAX_COMMAND_BYTES:
            raise Problem(413, tr("命令超过 {limit_mib} MiB", limit_mib=MAX_COMMAND_BYTES // 2**20))
        with self.write() as db:
            old = db.execute("SELECT * FROM jobs WHERE id=?", (ident,)).fetchone()
            if old:
                if sealed_hash is not None:
                    if _envelope(json.loads(old["body"])).get("plainHash") != sealed_hash:
                        raise Problem(409, tr("该命令 ID 已用于其他输入"))
                elif old["body"] != body:
                    raise Problem(409, tr("该命令 ID 已用于其他输入"))
            if not old:
                db.execute("INSERT INTO jobs(id,body,status,created) VALUES(?,?,'queued',?)",
                           (ident, body, time.time()))
            return self.job_row(db.execute("SELECT * FROM jobs WHERE id=?", (ident,)).fetchone())

    def claim(self, client: str, *, consumer: str = "workspace"):
        (_PROVIDER_SEEN if consumer == "provider" else _WORKSPACE_SEEN)[str(self.root)] = time.time()
        with self.write() as db:
            old = db.execute(f"""
              SELECT id,body FROM jobs WHERE status='queued'
                AND (json_extract(body,'$.type') IN {_PROVIDER_COMMANDS_SQL})=?
              ORDER BY created,id LIMIT 1
            """, (consumer == "provider",)).fetchone()
            if not old:
                return None
            lease = secrets.token_urlsafe(24)
            db.execute("UPDATE jobs SET status='dispatched',client=?,lease=?,until=? WHERE id=?",
                       (client, lease, time.time() + LEASE_SECONDS, old["id"]))
        cmd = json.loads(old["body"])
        cmd.pop(_SEALED, None)
        if envelope := _envelope(cmd):
            from . import scenes

            if cmd["type"] == "item.update":
                patch = {key: value for key, value in cmd["patch"].items() if key != "vfxProtected"}
                try:
                    cmd["patch"] = {**patch, "vfx": scenes.open_design(envelope, envelope["originPreset"], _CHANGED_DESIGN)}
                except Problem as exc:  # without its design the change would take the one that is there away
                    self.ack(old["id"], client, lease, {"ok": False, "code": exc.code, "error": str(exc)})
                    return None
            else:
                cmd = scenes.opened_item(cmd)
        return {"id": old["id"], "command": cmd, "lease": lease}

    def provider_worker(self) -> dict:
        """Is the desktop app's provider worker connected? It stops polling while it carries out a
        command, so a command it holds a live lease on also counts."""
        return self._worker(_PROVIDER_SEEN, provider=True)

    def workspace_window(self) -> dict:
        """Is an app window taking workspace commands? Counted like the provider worker."""
        return self._worker(_WORKSPACE_SEEN, provider=False)

    def _worker(self, seen_at: dict[str, float], *, provider: bool) -> dict:
        now = time.time()
        seen = seen_at.get(str(self.root), 0.0)
        with closing(self.connect()) as db:
            busy = db.execute(f"""
              SELECT COUNT(*) FROM jobs WHERE status='dispatched' AND until>?
                AND (json_extract(body,'$.type') IN {_PROVIDER_COMMANDS_SQL})=?
            """, (now, provider)).fetchone()[0]
        return {"online": bool(busy) or now - seen < PROVIDER_SEEN_WINDOW_S, "busy": bool(busy),
                "lastSeenS": round(now - seen, 1) if seen else None}

    def withdraw(self, ident: str, reason: str) -> bool:
        """Fail a command nobody has claimed yet, so a worker that connects later never runs it (a click on
        a website may spend the user's credits). False when it was already claimed or finished."""
        body = canonical({"ok": False, "code": "WITHDRAWN", "error": reason})
        with self.write() as db:
            return db.execute("UPDATE jobs SET status='failed',result=? WHERE id=? AND status='queued'",
                              (body, ident)).rowcount == 1

    def drop_finished(self, ident: str) -> None:
        """Forget a finished command whose result was read. Replies with a picture are large."""
        with self.write() as db:
            db.execute("DELETE FROM jobs WHERE id=? AND status IN ('succeeded','failed')", (ident,))

    def drop_provider_commands(self) -> int:
        """Forget every command for the provider worker, whatever became of it; how many nobody had claimed yet."""
        with self.write() as db:
            queued = db.execute(f"SELECT COUNT(*) FROM jobs WHERE status='queued' AND json_extract(body,'$.type') IN {_PROVIDER_COMMANDS_SQL}")
            count = queued.fetchone()[0]
            db.execute(f"DELETE FROM jobs WHERE json_extract(body,'$.type') IN {_PROVIDER_COMMANDS_SQL}")
        return count

    def renew(self, ident, client, lease):
        with self.write() as db:
            changed = db.execute("""
              UPDATE jobs SET until=? WHERE id=? AND status='dispatched' AND client=? AND lease=?
            """, (time.time() + LEASE_SECONDS, ident, client, lease))
            if not changed.rowcount:
                raise Problem(409, tr("命令归属或租约不匹配"))
            return {"ok": True}

    def ack(self, ident, client, lease, result):
        from . import scenes

        # A paid preset's design never goes into a jobs row in clear: what the app read back is stored without it, or sealed
        # for the step of a run that asked for it.
        with closing(self.connect()) as db:
            asked = db.execute("SELECT body FROM jobs WHERE id=?", (ident,)).fetchone()
        item = result.get("data") if asked and json.loads(asked["body"]).get(_SEALED) else None
        if isinstance(item, dict):
            plain_hash, result = hashlib.sha256(canonical(result).encode("utf-8")).hexdigest(), {**result, "data": scenes.sealed_item(item)}
            if envelope := _envelope(result):
                envelope["plainHash"] = plain_hash
        else:
            plain_hash, result = None, scenes.redact_paid_vfx(result)
        body = canonical(result)
        with self.write() as db:
            old = db.execute("SELECT * FROM jobs WHERE id=?", (ident,)).fetchone()
            if not old:
                raise Problem(404, tr("未找到命令"))
            if old["client"] != client or old["lease"] != lease:
                raise Problem(409, tr("命令归属或回执凭据不匹配"))
            # Sealed twice the same answer reads differently.
            if old["result"] and old["result"] != body and (plain_hash is None or _envelope(json.loads(old["result"])).get("plainHash") != plain_hash):
                raise Problem(409, tr("命令已有不同的回执"))
            status = "succeeded" if result.get("ok") is True else "failed"
            db.execute("UPDATE jobs SET status=?,result=? WHERE id=?", (status, body, ident))
            return self.job_row(db.execute("SELECT * FROM jobs WHERE id=?", (ident,)).fetchone())

    def job(self, ident):
        with closing(self.connect()) as db:
            return self.job_row(db.execute("SELECT * FROM jobs WHERE id=?", (ident,)).fetchone())
