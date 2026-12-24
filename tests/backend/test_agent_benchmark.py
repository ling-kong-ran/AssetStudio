"""Unit tests for M7: agent_benchmark report formatting, Row B with a model made on Tripo's website, and C/D include_skills wiring."""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path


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


def test_row_b_says_which_picture_to_use_and_where_the_model_belongs(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    case = {"id": "demo_studio", "refSheet": str(_sheet(_views(_shape()), tmp_path / "s.png"))}
    row = agent_benchmark.run_row_b(store, case, tmp_path / "out")
    picture = tmp_path / "out" / "runs" / "B" / "demo_studio" / "tripo_input.png"
    assert (row["row"], row["status"]) == ("B", "未运行") and picture.is_file()
    assert str(picture) in row["reason"] and str(tmp_path / "out" / "site_models" / "demo_studio.glb") in row["reason"]
    assert store.claim("desktop", consumer="provider") is None, "the benchmark orders nothing"


def test_row_b_scores_the_model_a_person_made_from_the_iso_panel(tmp_path: Path, monkeypatch) -> None:
    import numpy as np
    from PIL import Image

    store = Store(tmp_path / "data")
    sheet = _sheet(_views(_shape()), tmp_path / "s.png")
    (tmp_path / "out" / "site_models").mkdir(parents=True)
    made = store.import_path(chest(tmp_path / "out" / "site_models" / "demo.glb"), source="tripo")
    renders = _renders(_views(_shape()), tmp_path / "r")
    captures = {**renders, "iso": renders["side"]}  # what _sheet draws in the iso panel
    aligned = tmp_path / "aligned.glb"
    aligned.write_bytes(sample_glb())
    requests = install_session_stand_in(monkeypatch, captures, aligned)
    case = {"id": "demo", "refSheet": str(sheet)}
    row = agent_benchmark.run_row_b(store, case, tmp_path / "out")
    assert row["status"] == "ok" and row["passed"], row
    assert row["isoOverall"] >= 90.0 and row["orthoGeometry"] >= 95.0 and row["ceiling"] >= 95.0
    assert row["lod0Triangles"] == 1200
    assert [Path(r["base_glb_spec"]["baseGlbPath"]) for r in requests] == [store.asset_path(made["id"])]
    assert load_construction_views(store.root / "blender_sessions" / "bench_B_demo") == ["iso"]
    assert sum(a["source"] == "tripo" for a in store.list_assets()) == 2, "the download and the aligned model"
    # Tripo gets the object on white: a shadow on the ground would be modelled as part of it.
    panel = np.asarray(Image.open(tmp_path / "out" / "runs" / "B" / "demo" / "tripo_input.png").convert("RGB")).astype(int)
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
