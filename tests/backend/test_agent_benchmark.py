"""Unit tests for M7: agent_benchmark report formatting, Row B unconfigured handling, and C/D include_skills wiring."""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

from core_daemon import agent_model_jobs, tripo_client
from core_daemon.store import Store

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import agent_benchmark  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint_fixtures import chest  # noqa: E402
from test_fidelity import _shape, _sheet, _views  # noqa: E402


def test_row_b_reports_unrun_when_tripo_unconfigured(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    monkeypatch.setattr(tripo_client, "resolve_settings", lambda s: {"configured": False, "apiKey": "", "baseUrl": "", "model": ""})
    sheet = _sheet(_views(_shape()), tmp_path / "s.png")
    res = agent_benchmark.run_row_b(store, {"id": "demo_studio", "refSheet": str(sheet)}, tmp_path / "out")
    assert res["row"] == "B"
    assert res["status"] == "未运行"
    assert "Tripo" in res["reason"]


def test_row_b_scores_the_model_tripo_made_from_the_iso_panel(tmp_path: Path, monkeypatch) -> None:
    import numpy as np
    from PIL import Image

    store = Store(tmp_path / "data")
    sheet = _sheet(_views(_shape()), tmp_path / "s.png")
    monkeypatch.setattr(tripo_client, "resolve_settings", lambda s: {"configured": True, "apiKey": "k", "baseUrl": "", "model": "m"})
    seen: dict = {}

    def generate(self, image_path, out_glb, **_):
        seen["panel"] = np.asarray(Image.open(image_path).convert("RGB")).astype(int)
        return {"glbPath": str(out_glb)}

    async def tool(mcp, action, params):
        seen.update(params, action=action)
        return seen["answer"]

    monkeypatch.setattr(tripo_client.TripoClient, "image_to_glb", generate)
    monkeypatch.setattr(agent_benchmark, "_call_mcp_tool", tool)
    seen["answer"] = {"ok": True, "data": {"baseImport": {"triangles": 1200}, "fidelity": {
        "perView": {"iso": {"overall": 93.0}}, "orthoGeometryScore": 91.0, "reference": {"geometryCeiling": 98.0}}}}
    row = agent_benchmark.run_row_b(store, {"id": "demo", "refSheet": str(sheet)}, tmp_path / "out")
    assert row["status"] == "ok" and row["passed"] and (row["isoOverall"], row["orthoGeometry"], row["ceiling"]) == (93.0, 91.0, 98.0)
    assert row["lod0Triangles"] == 1200
    assert seen["action"] == "reference_to_3d" and seen["base_glb_path"].endswith("tripo.glb") and seen["construction_views"] == ["iso"]
    # Tripo gets the object on white: a shadow on the ground would be modelled as part of it.
    panel = seen["panel"]
    assert min(panel.shape[:2]) >= 512 and min(panel[y, x].min() for y in (2, -3) for x in (2, -3)) >= 250
    assert (np.abs(panel - 255).max(axis=2) > 40).mean() > 0.2, "the object fills the crop"
    seen["answer"] = {"ok": False, "error": {"message": "Blender is missing"}}
    broken = agent_benchmark.run_row_b(store, {"id": "demo", "refSheet": str(sheet)}, tmp_path / "out")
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
