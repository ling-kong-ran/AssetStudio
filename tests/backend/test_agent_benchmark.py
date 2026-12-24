"""Unit tests for M7: agent_benchmark report formatting, Row B on Tripo's website, and C/D include_skills wiring."""
from __future__ import annotations

import json
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from core_daemon import agent_model_jobs, blender
from core_daemon.fidelity import load_construction_views
from core_daemon.store import Store

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import agent_benchmark  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_env import install_session_stand_in  # noqa: E402
from glb_fixture import sample_glb  # noqa: E402
from joint_fixtures import chest  # noqa: E402
from test_fidelity import _renders, _shape, _sheet, _views  # noqa: E402


class Desktop:
    """The provider worker of the desktop app: `answers[type]` is what it reports for a command."""

    def __init__(self, store: Store, answers: dict):
        self.store, self.answers, self.commands, self.stop = store, answers, [], threading.Event()
        store.claim("desktop", consumer="provider")
        self.thread = threading.Thread(target=self.run)

    def run(self) -> None:
        while not self.stop.wait(0.01):
            if claim := self.store.claim("desktop", consumer="provider"):
                self.commands.append(claim["command"])
                self.store.ack(claim["id"], "desktop", claim["lease"], self.answers[claim["command"]["type"]])

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(5)


def test_row_b_says_why_it_did_not_run(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    case = {"id": "demo_studio", "refSheet": str(_sheet(_views(_shape()), tmp_path / "s.png"))}
    alone = agent_benchmark.run_row_b(store, case, tmp_path / "out")
    assert (alone["row"], alone["status"]) == ("B", "未运行") and "桌面版没有连到基准测试的资料库" in alone["reason"]
    assert store.claim("desktop", consumer="provider") is None, "nothing that costs credits waits in the queue"

    with Desktop(store, {"provider.login": {"ok": True, "loggedIn": False}}) as desktop:
        signed_out = agent_benchmark.run_row_b(store, case, tmp_path / "out")
    assert signed_out["status"] == "未运行" and "没有登录 Tripo" in signed_out["reason"]
    assert [c["type"] for c in desktop.commands] == ["provider.login"]


def test_row_b_finds_out_about_the_sign_in_only_when_it_tries(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    case = {"id": "demo", "refSheet": str(_sheet(_views(_shape()), tmp_path / "s.png"))}
    refused = {"ok": False, "code": "LOGIN_REQUIRED", "error": "Tripo is not signed in", "submitted": False}
    with Desktop(store, {"provider.login": {"ok": True, "loggedIn": None}, "provider.automate": refused}):
        row = agent_benchmark.run_row_b(store, case, tmp_path / "out")
    assert (row["status"], row["reason"]) == ("未运行", "Tripo is not signed in")


def test_row_b_leaves_no_paid_task_behind_when_nobody_takes_it(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    picture = tmp_path / "p.png"
    picture.write_bytes(b"x")
    monkeypatch.setattr(agent_benchmark, "SITE_WAIT_S", 0.0)
    with pytest.raises(RuntimeError, match="桌面版没有接任务"):
        agent_benchmark._generate_on_site(store, picture)
    assert store.claim("desktop", consumer="provider") is None


def test_row_b_scores_the_model_tripo_made_from_the_iso_panel(tmp_path: Path, monkeypatch) -> None:
    import numpy as np
    from PIL import Image

    store = Store(tmp_path / "data")
    sheet = _sheet(_views(_shape()), tmp_path / "s.png")
    made = store.import_path(chest(tmp_path / "model.glb"), source="tripo")
    answers = {"provider.login": {"ok": True, "loggedIn": True}, "provider.automate": {"ok": True, "asset": {"id": made["id"]}}}
    renders = _renders(_views(_shape()), tmp_path / "r")
    captures = {**renders, "iso": renders["side"]}  # what _sheet draws in the iso panel
    aligned = tmp_path / "aligned.glb"
    aligned.write_bytes(sample_glb())
    requests = install_session_stand_in(monkeypatch, captures, aligned)
    case = {"id": "demo", "refSheet": str(sheet)}
    with Desktop(store, answers) as desktop:
        row = agent_benchmark.run_row_b(store, case, tmp_path / "out")
        assert row["status"] == "ok" and row["passed"], row
        assert row["isoOverall"] >= 90.0 and row["orthoGeometry"] >= 95.0 and row["ceiling"] >= 95.0
        assert row["lod0Triangles"] == 1200
        assert [Path(r["base_glb_spec"]["baseGlbPath"]) for r in requests] == [store.asset_path(made["id"])]
        assert load_construction_views(store.root / "blender_sessions" / "bench_B_demo") == ["iso"]
        assert sum(a["source"] == "tripo" for a in store.list_assets()) == 2, "the download and the aligned model"
        # Tripo gets the object on white: a shadow on the ground would be modelled as part of it.
        command = desktop.commands[-1]
        assert (command["type"], command["provider"]) == ("provider.automate", "tripo")
        panel = np.asarray(Image.open(command["imagePath"]).convert("RGB")).astype(int)
        assert min(panel.shape[:2]) >= 512 and min(panel[y, x].min() for y in (2, -3) for x in (2, -3)) >= 250
        assert (np.abs(panel - 255).max(axis=2) > 40).mean() > 0.2, "the object fills the crop"
        captures.update(_renders(_views(_shape(stretch_l=1.3)), tmp_path / "long"))
        other = agent_benchmark.run_row_b(store, case, tmp_path / "out")
        assert other["status"] == "ok" and not other["passed"] and other["orthoGeometry"] < row["orthoGeometry"]

        def missing(*_args, **_options):
            raise blender.NotInstalled("Blender is missing")

        monkeypatch.setattr(blender, "run", missing)
        broken = agent_benchmark.run_row_b(store, case, tmp_path / "out")
        assert broken["status"] == "failed" and "Blender is missing" in broken["reason"]
        answers["provider.automate"] = {"ok": False, "code": "GENERATION_FAILED", "error": "the website refused", "submitted": True}
        failed = agent_benchmark.run_row_b(store, case, tmp_path / "out")
        assert (failed["status"], failed["reason"]) == ("failed", "the website refused")


def test_rows_c_and_d_toggle_include_skills_and_write_report(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    sheet = _sheet(_views(_shape()), tmp_path / "s.png")
    seen_skills: dict[str, bool] = {}

    fake_script = tmp_path / "fake_bench_cli.py"
    fake_script.write_text(
        textwrap.dedent(
            f"""\
            import asyncio, json, re, sys
            from pathlib import Path
            sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
            from core_daemon.mcp_compact import create_compact_mcp
            from core_daemon.store import Store

            m = re.search(r"am_[a-f0-9]{{12}}", " ".join(sys.argv[1:]))
            tid = m.group(0)
            store = Store(Path({str(store.root)!r}))
            mcp = create_compact_mcp(store)

            async def run():
                t = mcp._tool_manager.get_tool("model_3d")
                g = await t.fn(action="task_get", params={{"task_id": tid}})
                has_sk = bool(g["data"].get("skillsIndex"))
                (Path({str(tmp_path)!r}) / f"seen_{{tid}}.txt").write_text("1" if has_sk else "0", encoding="utf-8")
                # Stands in for the server scoring session renders (audit_diff).
                from core_daemon import agent_model_jobs
                agent_model_jobs.record_server_score(store.root / "blender_sessions" / tid, {{
                    "isoScored": True,
                    "overallScore": 91.5 if has_sk else 78.0,
                    "orthoGeometryScore": 92.0,
                    "constructionViews": ["top", "side", "front"],
                    "perView": {{"iso": {{"overall": 91.5 if has_sk else 78.0, "role": "held_out"}}}},
                }})
                await t.fn(action="task_update", params={{
                    "task_id": tid, "stage": "modeling", "progress": 80, "round": {{"round": 1}},
                }})
                asset = store.import_path(Path({str(chest(tmp_path / "model.glb"))!r}), source="test")
                r = await t.fn(action="task_complete", params={{"task_id": tid, "asset_id": asset["id"]}})
                assert r["ok"], r

            asyncio.run(run())
            """
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(agent_model_jobs, "_which_cli", lambda name: sys.executable if name == "claude" else None)
    monkeypatch.setattr(
        agent_model_jobs,
        "_build_cli_command",
        lambda store, cli_name, cli_exe, instruction, job_dir, mcp_url, mcp_token: ([sys.executable, str(fake_script), instruction], {}, None),
    )

    case = {"id": "demo_studio", "refSheet": str(sheet), "gtMeshNpz": None}
    rc = agent_benchmark.run_row_agent(store, case, "C", tmp_path / "out", mcp_port=4178, timeout_s=60.0)
    rd = agent_benchmark.run_row_agent(store, case, "D", tmp_path / "out", mcp_port=4178, timeout_s=60.0)

    assert rc["status"] == "ok" and rd["status"] == "ok"
    assert (tmp_path / f"seen_{rc['taskId']}.txt").read_text(encoding="utf-8") == "0"
    assert (tmp_path / f"seen_{rd['taskId']}.txt").read_text(encoding="utf-8") == "1"
    assert rc["passed"] is False and rd["passed"] is True

    md_p, json_p = agent_benchmark.write_report(
        tmp_path / "rep",
        {"generatedAt": "2026-12-11", "rows": ["C", "D"], "cases": ["demo_studio"], "notes": [], "results": [rc, rd]},
    )
    assert md_p.is_file() and json_p.is_file()
    md_text = md_p.read_text(encoding="utf-8")
    assert "demo_studio" in md_text and "91.5" in md_text and "78.0" in md_text
