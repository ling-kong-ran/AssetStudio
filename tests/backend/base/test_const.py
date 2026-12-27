"""The limits of the app stand in one file, each with its reason; each is used, and a person can change it."""
import json
import re

import pytest
from fastapi.testclient import TestClient
from places import ROOT

from core_daemon import const, damaged_files, glb_file, image_limits, skill_packages
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store
from core_daemon.vfx import gas

TOKEN = "t" * 32


@pytest.fixture
def limits(tmp_path):
    store = Store(tmp_path)
    with TestClient(create_app(store, TOKEN), headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        yield store, client
    const.use(tmp_path / "nobody")


def row(answer, name):
    return next(row for group in answer.json()["groups"] for row in group["limits"] if row["id"] == name)


def test_every_limit_says_how_much_of_what_and_why(subtests):
    for name in const.ENTRIES:
        with subtests.test(name):
            entry = const.ENTRIES[name]
            assert {"name", "value", "unit", "why"} <= set(entry) <= {"name", "value", "unit", "why", "least", "most", "fixed"}
            assert const.fits(name, entry["value"]) and const.const(name) >= entry["value"]
            assert all(entry[field].strip() for field in ("name", "unit", "why"))


def test_every_limit_is_used_and_every_name_that_is_used_exists():
    used = {name for path in (ROOT / "core_daemon").rglob("*.py")
            for name in re.findall(rf"""["']((?:{"|".join(const.GROUPS)})\.\w+)["']""", path.read_text(encoding="utf-8"))}
    assert used == set(const.ENTRIES)


def test_a_name_that_is_not_there_is_refused():
    for name in ("format.width", "nothing.at_all", "format"):
        with pytest.raises(KeyError, match="const.json"):
            const.const(name)


def test_what_is_given_by_a_format_agrees_with_it():
    assert image_limits.MAX_TEXTURE_SIDE == 2**14 and glb_file.MAX_BYTES == 2**32 - 4


def test_a_change_counts_from_the_next_use_and_can_be_taken_back(limits):
    store, client = limits
    assert const.const("wait.blender") == 600 and const.const("disk.gas") == 2 << 30
    changed = client.put("/production/limits/wait.blender", json={"value": 12.5})
    assert (row(changed, "wait.blender")["value"], row(changed, "wait.blender")["standard"]) == (12.5, 10)
    assert const.const("wait.blender") == 750 and const.const("disk.gas") == 2 << 30
    assert json.loads((store.root / "limits.json").read_text(encoding="utf-8")) == {"wait.blender": 12.5}
    with TestClient(create_app(Store(store.root), TOKEN), headers={"Authorization": f"Bearer {TOKEN}"}) as again:  # the app was started anew
        assert row(again.get("/production/limits"), "wait.blender")["value"] == 12.5 and const.const("wait.blender") == 750
    assert row(client.put("/production/limits/wait.blender", json={"value": None}), "wait.blender")["value"] == 10
    assert const.const("wait.blender") == 600


def test_a_server_for_agents_alone_uses_the_limits_of_its_library(limits, tmp_path, monkeypatch):
    store = Store(tmp_path / "other")
    (store.root / "limits.json").write_text('{"model3d.part_kinds": 12}', encoding="utf-8")
    assert const.const("model3d.part_kinds") == 6
    create_compact_mcp(store)
    assert const.const("model3d.part_kinds") == 12
    monkeypatch.setattr(skill_packages, "_CACHED_VALID_ACTIONS", None)
    assert "component_views" in skill_packages.live_mcp_actions()["model_3d"]  # a skill from the cloud is checked against the tools
    assert const.const("model3d.part_kinds") == 12 and gas.folder() == store.root / "vfx_gas"


def test_what_cannot_be_is_refused_and_changes_nothing(limits, subtests):
    for name, value, status in [
        ("wait.blender", 0, 422), ("wait.blender", -3, 422), ("wait.blender", "5", 422), ("wait.blender", True, 422),
        ("again.answer", 1.5, 422), ("model3d.part_kinds", 6.5, 422), ("format.glb", 8, 409), ("wait.nothing", 5, 404)]:
        with subtests.test(name, value=value):
            store, client = limits
            assert client.put(f"/production/limits/{name}", json={"value": value}).status_code == status
            assert not (store.root / "limits.json").exists()


def test_a_file_that_cannot_be_read_is_told_and_the_next_change_repairs_it(limits):
    store, client = limits
    file = store.root / "limits.json"
    file.write_text('{"wait.blender": "long"}', encoding="utf-8")
    answer = client.get("/production/limits")
    assert "limits.json" in answer.json()["unreadable"] and row(answer, "wait.blender")["value"] == 10
    assert const.const("wait.blender") == 600 and any("limits.json" in one["path"] for one in damaged_files.listed(store))
    answer = client.put("/production/limits/disk.gas", json={"value": 3})
    assert answer.json()["unreadable"] is None and const.const("disk.gas") == 3 << 30
