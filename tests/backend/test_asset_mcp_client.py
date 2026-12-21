import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, call

import pytest
from mcp.types import CallToolResult, TextContent

from scripts import asset_mcp_client as client


@pytest.mark.parametrize("terminal", ["review", "incomplete"])
def test_polling_keeps_binding_and_publishes_every_snapshot(
    tmp_path, monkeypatch, terminal
):
    output = tmp_path / "nested" / "result.json"
    submit = {
        "action": "component_views",
        "job_id": "parent",
        "params": {"task_id": "t", "components": [{"id": "case"}], "remove": ["base"]},
        "detail": "full",
    }
    poll = {
        "action": "component_views",
        "job_id": "revision",
        "params": {"task_id": "t"},
        "detail": "full",
    }
    results = [
        {
            "ok": True,
            "data": {"stage": stage, "id": "revision", "activeComponent": part},
        }
        for stage, part in [
            ("generating", "case"),
            ("generating", "lid"),
            (terminal, None),
        ]
    ]
    session = AsyncMock()
    session.call_tool.side_effect = [
        CallToolResult(content=[], structuredContent=data) for data in results
    ]
    snapshots = []

    async def check_snapshot(seconds):
        assert seconds == 2
        snapshots.append(json.loads(output.read_text(encoding="utf-8")))

    monkeypatch.setattr(asyncio, "sleep", check_snapshot)
    assert asyncio.run(client.execute(session, submit, output, 2)) == 0
    assert session.call_tool.await_args_list == [
        call("model_3d", args) for args in (submit, poll, poll)
    ]
    assert snapshots == results[:2]
    assert json.loads(output.read_text(encoding="utf-8")) == results[-1]


@pytest.mark.parametrize(
    "action, ok", [("list_presets", True), ("component_views", False)]
)
def test_single_response_preserved_without_polling(tmp_path, capsys, action, ok):
    request = {"action": action}
    payload = {"ok": ok, "data": {"stage": "generating"}, "nextHint": "只写入文件"}
    session = AsyncMock()
    session.call_tool.return_value = CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload))]
    )
    output = tmp_path / "result.json"
    assert asyncio.run(client.execute(session, request, output, 10)) == int(not ok)
    session.call_tool.assert_awaited_once_with("model_3d", request)
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    assert payload["nextHint"] not in capsys.readouterr().out


def test_atomic_write_keeps_last_snapshot_on_failure(tmp_path, monkeypatch):
    output = tmp_path / "result.json"
    client.save_result(output, {"revision": 1})

    def fail_replace(source, target):
        assert source.parent == target.parent
        assert json.loads(source.read_text(encoding="utf-8")) == {"revision": 2}
        assert json.loads(target.read_text(encoding="utf-8")) == {"revision": 1}
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        client.save_result(output, {"revision": 2})
    assert list(tmp_path.iterdir()) == [output]
    assert json.loads(output.read_text(encoding="utf-8")) == {"revision": 1}
