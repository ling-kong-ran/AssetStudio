"""Shared fixtures of the 3D workflow tests: a run context for node functions and a fake CLI (the only fake there is)."""

from __future__ import annotations

import contextlib
import functools
import json
import math
import threading
from pathlib import Path
from typing import Any, Callable

from core_daemon import const
from core_daemon.ai import agent, answer as answers
from core_daemon.ai.work import Helper
from core_daemon.motion_edit import _load_glb
from core_daemon.workflow import gates, registry
from core_daemon.workflow.model3d import deliver_steps
from core_daemon.workflow.records import Records
from core_daemon.workflow.runtime import RunCtx


class FakeStore:
    def __init__(self, root: Path):
        self.root = root


class FakeCtx:
    """What `gates.context()` gives a node, with the effects kept for the test to look at. `receipts` gives it the real
    record of what was already done."""

    def __init__(self, store: Any, mode: str = "auto", max_rework: int = 2, receipts: bool = False,
                 program: str | None = None):
        self.store = store
        self.run_id = self.root_run_id = "run1"
        self.run_dir = Path(store.root) / "workflow_runs" / self.run_id
        self.workflow_id = "model_3d.standard"
        self.domain = "model_3d"
        self.project_id = None
        self.component_id = None
        self.node_id = "node"
        self.program = program
        self.models: dict[str, str] = {}
        self.cancel = threading.Event()
        self.mode = mode
        self.max_rework = max_rework
        self.doubts: list[dict[str, Any]] = []
        self.marks: set[str] = set()
        self.logs: list[str] = []
        self.spent_tokens = 0
        self.unsure: set[str] = set()  # keys of `once` whose action was cut off by a crash
        self._counter = 0
        self.receipts = receipts
        self.records = Records(store)
        if receipts:
            self.once, self.kept, self.mark, self.marked = (
                functools.partial(method, self) for method in (RunCtx.once, RunCtx.kept, RunCtx.mark, RunCtx.marked))

    def check_cancelled(self) -> None:
        pass

    def log(self, text: str, **data: Any) -> None:
        self.logs.append(text)

    def tool(self, name: str, text: str = "", ok: bool | None = None) -> None:
        pass

    def skills(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        registry.load_builtin()
        spec = registry.get(self.workflow_id).node(self.node_id)
        return (spec.skills, spec.skills) if spec else ((), ())

    guidance = RunCtx.guidance

    def doubt(self, doubt: dict[str, Any]) -> None:
        self.doubts.append(doubt)
        if self.receipts:
            self.records.add_doubt(self.root_run_id, self.run_id, {**doubt, "nodeId": self.node_id})

    def mark(self, key: str, *, lasting: bool = False) -> None:
        self.marks.add(key)

    def marked(self, key: str) -> bool:
        return key in self.marks

    def policy(self) -> dict[str, Any]:
        return {"mode": self.mode, "stops": {}, "maxRework": self.max_rework, "spendCap": {}}

    def unattended(self) -> bool:
        return self.mode == "auto"

    def parallel_capacity(self) -> int:
        return 6

    def spend(self, kind: str, amount: float) -> None:
        self.spent_tokens += amount

    def spent(self) -> dict[str, float]:
        return {}

    def new_dir(self) -> Path:
        self._counter += 1
        path = self.run_dir / self.node_id / "_" / str(self._counter)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def once(self, key: str, action: Callable[[], Any]) -> Any:
        if key in self.unsure:
            raise gates.Unsure(key)
        return self.kept(key, action)

    def kept(self, key: str, action: Callable[[], Any]) -> Any:
        if key not in self.done:
            self.done[key] = action()
        return self.done[key]

    @property
    def done(self) -> dict[str, Any]:
        """What `once` and `kept` have run. It lives as long as the run: the next context of the same run on the same library has it too."""
        return vars(self.store).setdefault("kept", {}).setdefault(self.run_id, {})


@contextlib.contextmanager
def run_context(store: Any, **kwargs: Any):
    ctx = FakeCtx(store, **kwargs)
    token = gates.set_context(ctx)  # type: ignore[arg-type]
    try:
        yield ctx
    finally:
        gates.reset_context(token)


def said(work_dir: Path, text: str | None) -> agent.Said:
    """What a session came to that ends with `text` or leaves its answer as result.json."""
    result = Path(work_dir) / "result.json"
    return agent.Said(result.read_text(encoding="utf-8") if result.is_file() else text or "", Helper("program", "claude", "Claude Code"))


class FakeCli:
    """Stands in for `ai.agent.run_session`. `replies` are texts or functions of (instruction, work_dir)."""

    def __init__(self, replies: list[Any]):
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, ctx: Any, instruction: str, work_dir: Path, *, program=None, scope, schema=None, **_options) -> agent.Said:
        (work_dir / "result.json").unlink(missing_ok=True)
        self.calls.append({
            "instruction": instruction, "dir": work_dir, "cli": program or ctx.program, "scope": scope, "schema": schema,
            "files": sorted(p.name for p in Path(work_dir).iterdir()),
        })
        if not self.replies:
            raise AssertionError("the node asked the CLI more often than the test expected")
        reply = self.replies.pop(0)
        return said(work_dir, reply(instruction, work_dir) if callable(reply) else reply)


def install_cli(monkeypatch: Any, replies: list[Any]) -> FakeCli:
    fake = FakeCli(replies)
    monkeypatch.setattr(agent, "run_session", fake)
    return fake


def answered(value: Any) -> answers.Answer:
    """What `ai.ask` returns, for a test that puts something in its place."""
    return answers.Answer(value, Helper("program", "claude", "Claude Code"), 0)


def answer(data: dict[str, Any]) -> str:
    return json.dumps(data)


def given_pictures(folder: Path, count: int = 3) -> list[dict[str, Any]]:
    """What a person gave beside the concept, as a run keeps it: each of its own colour, the last one a moment of a video."""
    from PIL import Image

    rows = []
    for number in range(count):
        path = folder / f"given{number}.png"
        Image.new("RGB", (96, 64), (250, 10 * number, 5)).save(path)
        rows.append({"path": str(path), **({"seconds": 1.5, "video": 1} if number == count - 1 else {"seconds": None})})
    return rows


def assert_shown(call: dict[str, Any], pictures: list[dict[str, Any]]) -> None:
    """The session of `call` had these very pictures in its folder, and its question says of each what it is."""
    had = {path.read_bytes(): path.name for path in Path(call["dir"]).glob("*.png")}
    for row in pictures:
        name = had[Path(row["path"]).read_bytes()]
        what = "a picture the person gave" if row["seconds"] is None else f"the moment at {row['seconds']:g} s of a video the person gave"
        assert f"{name} is {what}." in call["instruction"]


def allow_kinds(monkeypatch: Any, count: int) -> None:
    """The person allows this many kinds of parts in Settings > Limits."""
    monkeypatch.setitem(const.ENTRIES["model3d.part_kinds"], "value", count)


def fortress_parts() -> dict[str, Any]:
    """The ice fortress of the design (3.7): 14 part types, 40 placements, in a 20 m model."""
    parts = []

    def part(pid: str, counts: int, size: list[float], ring: float, **extra: Any) -> None:
        places = []
        for i in range(counts):
            angle = 2 * math.pi * i / counts
            x, z = (round(ring * math.cos(angle), 3), round(ring * math.sin(angle), 3)) if counts > 1 else (0.0, 0.0)
            places.append({
                "id": f"{pid}_{i + 1}", "centerYUp": [x, size[1] / 2, z], "sizeYUp": size, "rotationYDeg": 0,
                "mirrorX": i % 2 == 1,
            })
        parts.append({
            "id": pid, "label": pid.replace("_", " "), "assembly": extra.pop("assembly", "main"),
            "description": f"A {pid.replace('_', ' ')}.", "details": [f"{pid} detail"], "material": "steel",
            "formType": "hard_surface",
            "embedIn": extra.pop("embedIn", []), "thin": extra.pop("thin", False), "inferred": extra.pop("inferred", []),
            "cropBox": [0.1, 0.1, 0.4, 0.4], "placements": places,
        })

    part("wall", 1, [14, 3, 14], 0, inferred=["back side"])
    part("corner_tower", 4, [2, 5, 2], 7, assembly="walls")
    part("twin_gun", 4, [1, 1, 2], 6, assembly="walls")
    part("command_tower", 1, [3, 8, 3], 0)
    part("radar", 1, [2, 1, 2], 0)
    part("antenna", 1, [0.2, 4, 0.2], 0, thin=True)
    part("railgun", 2, [1, 1, 6], 3)
    part("inner_turret", 4, [1.5, 1.5, 1.5], 2)
    part("rocket_rack", 2, [2, 2, 2], 4)
    part("gate", 1, [3, 3, 1], 0)
    part("gate_gun", 2, [0.5, 0.5, 1], 1)
    part("crates", 4, [1, 1, 1], 5)
    part("ice_skirt", 1, [16, 1, 16], 0, embedIn=["wall"])
    part("ice_spikes", 12, [0.6, 2, 0.6], 8, embedIn=["ice_skirt"])
    return {"title": "Ice fortress", "visibleKinds": 14, "targetLength": 20.0, "notes": "ice fortress", "parts": parts}


def fake_sheet_png(size: list[float], *, wrong_top: bool = False, n: int = 512) -> bytes:
    """A 2x2 four-view sheet of a grey box (iso, top / front, right) on white, as the image model would draw it."""
    import io

    from PIL import Image, ImageDraw

    x, y, z = size
    scale = (n / 2 * 0.8) / max(size)
    image = Image.new("RGB", (n, n), (255, 255, 255))
    pen = ImageDraw.Draw(image)
    half = n // 2

    def box(cx: float, cy: float, width: float, height: float) -> None:
        pen.rectangle([cx - width * scale / 2, cy - height * scale / 2, cx + width * scale / 2,
                       cy + height * scale / 2], fill=(90, 90, 100))

    box(half / 2, half / 2, x, y * 0.8 + z * 0.3)
    box(half + half / 2, half / 2, *((z, x) if wrong_top else (x, z)))
    box(half / 2, half + half / 2, x, y)
    box(half + half / 2, half + half / 2, z, y)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def same_after_export(glb: Path, work_dir: Path, engines: list[str], **kwargs: Any) -> list[dict[str, Any]]:
    """What Blender reports when nothing was lost on the way through the exchange formats."""
    stats, gltf = deliver_steps._measure_glb_mesh_stats(glb), _load_glb(glb).gltf
    names = sorted(node["name"] for node in gltf["nodes"] if "mesh" in node)
    materials = sorted(m.get("name") or f"Mat_{i}" for i, m in enumerate(gltf.get("materials") or []))
    snap = {"triangles": stats["triangles"], "ngons": 0, "lodCount": 1, "longest": stats["longest"], "size": stats["size"],
            "names": names, "materialSlots": materials, "materialCount": len(materials),
            "textureRefCount": len(gltf.get("textures") or []), "nodeScales": [[1.0, 1.0, 1.0] for _ in names]}
    return [{"engine": engine, "format": "fbx" if engine in ("unity", "unreal") else "glb",
             "expected": dict(snap), "reimported": dict(snap)} for engine in engines]


def even_light(glb: Path, folder: Path, **kwargs: Any) -> dict[str, Any]:
    """What the lighting check says about a model without seams."""
    return {"passed": True, "failures": [], "untexturedParts": []}
