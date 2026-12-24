"""Shared helpers and scripted fake Agent CLI for component-parallel test files."""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from core_daemon import agent_cli, component_contracts, component_parallel, component_parallel_assembly
from core_daemon.store import Store, file_digest


def make_box_glb(
    path: Path,
    *,
    size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    color: tuple[int, int, int, int] = (110, 155, 215, 255),
) -> Path:
    """Create a clean watertight, UV-mapped, PBR-textured unit box GLB (~12 tris, fast for tests)."""
    sx, sy, sz = (float(size[0]), float(size[1]), float(size[2]))
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    mesh = trimesh.creation.box(extents=[sx, sy, sz])
    mesh.apply_translation([cx, cy, cz])
    # Assign clean per-face non-degenerate UVs by unwelding vertices per face
    mesh = mesh.copy()
    verts = mesh.vertices[mesh.faces].reshape(-1, 3)
    faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    uvs = np.tile(np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], dtype=np.float32), (len(faces), 1))
    tex_img = Image.new("RGBA", (32, 32), color)
    mat = trimesh.visual.material.PBRMaterial(
        name="PartMat",
        baseColorTexture=tex_img,
        metallicFactor=0.2,
        roughnessFactor=0.6,
    )
    textured = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=mat),
        process=False,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(textured.export(file_type="glb"))
    return path


def make_dummy_sheet(path: Path, color: tuple[int, int, int] = (90, 140, 210)) -> Path:
    im = Image.new("RGB", (256, 256), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    for ox, oy in ((0, 0), (128, 0), (0, 128), (128, 128)):
        dr.rectangle([ox + 28, oy + 28, ox + 100, oy + 100], fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def make_manifest(
    job_id: str,
    tmp_path: Path,
    specs: list[dict[str, Any]],
    *,
    target_length: float = 2.0,
    overall_budget: int = 12000,
) -> dict[str, Any]:
    raw_components = []
    for idx, sp in enumerate(specs):
        cid = sp["id"]
        sheet = make_dummy_sheet(tmp_path / f"sheet_{cid}.png", color=(60 + (idx * 30) % 160, 110, 180))
        row: dict[str, Any] = {
            "id": cid,
            "label": sp.get("label", cid),
            "description": sp.get("description", f"Isolated component {cid}"),
            "details": sp.get("details", [f"detail_{cid}_a", f"detail_{cid}_b"]),
            "centerYUp": sp.get("centerYUp", [idx * 0.5, 0.5, 0.0]),
            "sizeYUp": sp.get("sizeYUp", [0.5, 0.5, 0.5]),
            "sheetPath": str(sheet),
            "sheetSha256": file_digest(sheet),
            "method": sp.get("method", "auto"),
        }
        for opt in ("placements", "interfaces", "mirrorOf", "instanceOf", "rotationYDeg"):
            if opt in sp:
                row[opt] = sp[opt]
        raw_components.append(row)
    comp_set = {
        "id": None,
        "targetLength": target_length,
        "components": raw_components,
        "specs": [],
    }
    return component_contracts.build_contracts_from_component_set(
        comp_set,
        job_id=job_id,
        overall_budget=overall_budget,
        platform="pc",
        category="medium_prop",
    )


def write_fake_parallel_cli(
    script_path: Path,
    *,
    trace_file: Path,
    glb_source: Path,
    sleep_s: float = 0.0,
    fail_once_id: str | None = None,
    send_back_once_id: str | None = None,
    send_back_mismatch: str = "",
    review_reject_once_id: str | None = None,
    custom_step_glb: Path | None = None,
) -> Path:
    code = textwrap.dedent(
        f"""\
        import json
        import os
        import shutil
        import sys
        import time
        from pathlib import Path

        trace_file = Path({str(trace_file)!r})
        glb_source = Path({str(glb_source)!r})
        sleep_s = {float(sleep_s)!r}
        fail_once_id = {fail_once_id!r}
        send_back_once_id = {send_back_once_id!r}
        send_back_mismatch = {send_back_mismatch!r}
        review_reject_once_id = {review_reject_once_id!r}
        custom_step_glb = {str(custom_step_glb) if custom_step_glb else None!r}
        cwd = Path.cwd()
        instruction = " ".join(sys.argv[1:])
        mcp_url = os.environ.get("ASSETSTUDIO_MCP_URL", "")

        def log_event(ev):
            trace_file.parent.mkdir(parents=True, exist_ok=True)
            payload = (json.dumps(ev, ensure_ascii=False) + "\\n").encode("utf-8")
            # Concurrent Windows appends can overwrite the previous process's
            # tail. Lock a separate byte until the whole record is closed.
            if os.name == "nt":
                import msvcrt
                with trace_file.with_suffix(".lock").open("a+b") as lock:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
                    with trace_file.open("ab") as fh:
                        fh.write(payload)
            else:
                with trace_file.open("ab") as fh:
                    fh.write(payload)

        # 1. Assembly run
        if (cwd / "assembly_contracts.json").is_file():
            contracts = json.loads((cwd / "assembly_contracts.json").read_text(encoding="utf-8"))
            iface = json.loads((cwd / "interface_report.json").read_text(encoding="utf-8"))
            comp_glbs = sorted(p.name for p in (cwd / "components").glob("*.glb"))
            marker = trace_file.parent / "asm_sent_back.flag"
            log_event({{
                "kind": "assembly",
                "cwd": str(cwd),
                "mcp_url": mcp_url,
                "components": comp_glbs,
                "contract_ids": [c["id"] for c in contracts.get("components", [])],
                "has_concept": (cwd / "concept.png").is_file(),
                "has_candidate_glb": (cwd / "candidate_assembly.glb").is_file(),
                "interface_ok": iface.get("ok"),
                "ts": time.time(),
            }})
            if send_back_once_id and not marker.exists():
                marker.write_text("1", encoding="utf-8")
                (cwd / "assembly_result.json").write_text(json.dumps({{
                    "accept": False,
                    "send_back": [{{
                        "component_id": send_back_once_id,
                        "mismatch": send_back_mismatch,
                    }}],
                    "notes": "Send back mismatched part only",
                }}), encoding="utf-8")
            elif not iface.get("ok", True):
                (cwd / "assembly_result.json").write_text(json.dumps({{
                    "accept": False,
                    "send_back": [
                        {{"component_id": sb["componentId"], "mismatch": sb["mismatch"]}}
                        for sb in (iface.get("sendBacks") or [])
                    ],
                    "notes": "Deterministic interface mismatch",
                }}), encoding="utf-8")
            else:
                (cwd / "assembly_result.json").write_text(json.dumps({{
                    "accept": True,
                    "notes": "Assembly verified",
                }}), encoding="utf-8")
            sys.exit(0)

        # 2. Fresh post-modeling step run (component_review or custom fresh_run step)
        if (cwd / "checks.json").is_file():
            contract = json.loads((cwd / "contract.json").read_text(encoding="utf-8"))
            cid = contract["id"]
            if (cwd / "master.glb").is_file() and custom_step_glb:
                log_event({{
                    "kind": "fresh_custom_step",
                    "component_id": cid,
                    "cwd": str(cwd),
                    "ts": time.time(),
                }})
                shutil.copy2(Path(custom_step_glb), cwd / "output.glb")
                (cwd / "component_result.json").write_text(json.dumps({{
                    "glb_path": "output.glb",
                    "notes": "custom material step updated glb",
                }}), encoding="utf-8")
                (cwd / "review.json").write_text(json.dumps({{"accept": True, "issues": [], "details": ["material baked"]}}), encoding="utf-8")
                sys.exit(0)

            marker = trace_file.parent / f"review_rejected_{{cid}}.flag"
            log_event({{
                "kind": "review",
                "component_id": cid,
                "cwd": str(cwd),
                "ts": time.time(),
            }})
            if review_reject_once_id == cid and not marker.exists():
                marker.write_text("1", encoding="utf-8")
                (cwd / "review.json").write_text(json.dumps({{
                    "accept": False,
                    "issues": ["Bevel depth too shallow on front face"],
                    "details": ["Front bevel needs deeper cut"],
                }}), encoding="utf-8")
            else:
                (cwd / "review.json").write_text(json.dumps({{
                    "accept": True,
                    "issues": [],
                    "details": ["All details verified"],
                }}), encoding="utf-8")
            sys.exit(0)

        # 3. Isolated component modeling run
        contract = json.loads((cwd / "contract.json").read_text(encoding="utf-8"))
        cid = contract["id"]
        attempt_counter = trace_file.parent / f"attempt_count_{{cid}}.txt"
        prev_count = int(attempt_counter.read_text(encoding="utf-8")) if attempt_counter.is_file() else 0
        cur_count = prev_count + 1
        attempt_counter.write_text(str(cur_count), encoding="utf-8")

        log_event({{
            "kind": "component_start",
            "component_id": cid,
            "attempt": cur_count,
            "cwd": str(cwd),
            "mcp_url": mcp_url,
            "files": sorted(p.name for p in cwd.iterdir()),
            "contract": contract,
            "instruction": instruction,
            "ts": time.time(),
        }})
        if sleep_s > 0:
            time.sleep(sleep_s)

        if cid == fail_once_id and cur_count == 1:
            print(f"SIMULATED_FAILURE {{cid}}", flush=True)
            sys.exit(2)

        shutil.copy2(glb_source, cwd / "output.glb")
        (cwd / "component_result.json").write_text(json.dumps({{
            "glb_path": "output.glb",
            "notes": f"built {{cid}} attempt {{cur_count}}",
        }}), encoding="utf-8")
        log_event({{"kind": "component_end", "component_id": cid, "attempt": cur_count, "cwd": str(cwd), "ts": time.time()}})
        sys.exit(0)
        """
    )
    script_path.write_text(code, encoding="utf-8")
    return script_path


def patched_builder(fake_script: Path):
    """Run real `agent_cli.build_mcp_command` (workdir=, native skills, env) but swap the subprocess to fake_script."""
    orig = agent_cli.build_mcp_command

    def _build(store, cli_name, cli_exe, instruction, work_dir, mcp_url, mcp_token, **kwargs):
        _cmd, extra_env, cfg = orig(store, cli_name, cli_exe, instruction, work_dir, mcp_url, mcp_token, **kwargs)
        return [sys.executable, str(fake_script), instruction], extra_env, cfg

    return _build


def read_trace(trace_file: Path) -> list[dict[str, Any]]:
    if not trace_file.is_file():
        return []
    return [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]


class ParallelJob:
    """A component-parallel job on a real store; only the Agent CLI subprocess is scripted."""

    def __init__(self, tmp_path: Path, specs: list[dict[str, Any]], *, job_id: str = "am_aabbccdd1122", **cli: Any) -> None:
        self.store = Store(tmp_path / "data")
        self.id = job_id
        self.dir = self.store.root / "agent_model_jobs" / job_id
        self.dir.mkdir(parents=True)
        self.trace_file = tmp_path / "trace.jsonl"
        self.glb = make_box_glb(tmp_path / "box.glb", size=(0.5, 0.5, 0.5))
        self.fake = write_fake_parallel_cli(
            tmp_path / "fake_cli.py", trace_file=self.trace_file, glb_source=self.glb, **cli
        )
        self.manifest = make_manifest(job_id, tmp_path, specs)
        self.decision = component_contracts.decide_parallel_mode(self.manifest, job_mode_override="parallel")
        self.state = component_parallel.init_parallel_state(self.dir, self.manifest, decision=self.decision)

    def write_job_json(self) -> None:
        job = {"id": self.id, "name": "Parallel job", "stage": "modeling", "source": "ui", "componentWorkflow": True,
               "input": {"kind": "image", "prompt": "test"}, "rounds": []}
        (self.dir / "job.json").write_text(json.dumps(job), encoding="utf-8")

    def _common(self) -> dict[str, Any]:
        return {"job_id": self.id, "job_dir": self.dir, "manifest": self.manifest, "cli_name": "claude",
                "cli_exe": sys.executable, "component_timeout_s": 30.0, "build_cmd_fn": patched_builder(self.fake)}

    def run_components(self, **kwargs: Any) -> dict[str, dict[str, Any]]:
        options = {**self._common(), "state": self.state, "run_post_steps": False, **kwargs}
        component_parallel.run_components_parallel(self.store, **options)
        return self.state["components"]

    def run_pipeline(self, **kwargs: Any) -> dict[str, Any]:
        """Component runs followed by the assembly run."""
        return component_parallel_assembly.execute_component_parallel_pipeline(
            self.store, **self._common(), decision=self.decision, concurrency=2, assembly_timeout_s=30.0,
            run_post_steps=False, run_assembly_agent=True, **kwargs,
        )

    def events(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in read_trace(self.trace_file) if e["kind"] == kind]
