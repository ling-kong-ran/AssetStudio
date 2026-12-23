"""Finished VFX presets are cloud presets of the family `vfx` (docs/PRESET_DELIVERY.md): the library list with what
each preset is for this account, using one (the design fetched through the preset store, never written to disk as a
preset), the account-side unlock, logged-out and offline behaviour, the volume a design draws, the MCP vfx tool on the
same path, and the seed check of the content pack. A real HTTP cloud is seeded from the designs of vfx_designs.py: no
content pack, no network beyond loopback."""
from __future__ import annotations

import asyncio
import io
import json
import re
import zipfile
from copy import deepcopy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cloud_fixture import _serve, closed_url, make_cloud, preset_account, seed_volume, seed_vfx_preset
from core_daemon import api, cloud_client, preset_store, vfx_library, vfx_volume
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.vfx import item as effect_item, native
from test_vfx_volume_delivery import FLAME, atlas
from vfx_designs import planned, synthetic, textured

ROOT = Path(__file__).resolve().parents[2]
import seed_cloud_assets  # noqa: E402

TOKEN = "local-token-0123456789abcdef0123"
HEADERS = {"Authorization": "Bearer " + TOKEN}
TAGS = ("科幻", "护盾")


def torch_camp() -> dict:
    """An effect whose recorded gas is the delivered volume test_flame."""
    item = synthetic("projectile_impact")
    for layer in item["graph"]["layers"]:
        if layer["kind"] == "volume" and layer["field"]["type"] == "recorded":
            layer["field"]["name"] = "test_flame"
    return item


@pytest.fixture(scope="module")
def designs() -> dict[str, dict]:
    return {"free_shield": synthetic("shield"), "plan_rain": synthetic("weather"), "credits_vortex": textured("shield"),
            "credits_beam": synthetic("lightning"), "torch_camp": torch_camp()}


@pytest.fixture(scope="module")
def vfx_cloud(tmp_path_factory, designs):
    patch = pytest.MonkeyPatch()
    made = make_cloud(tmp_path_factory.mktemp("vfx_cloud"), patch)
    stop = _serve(made)
    seed_volume(made, "test_flame", FLAME, atlas(FLAME), zh="测试火焰", en="Test flame")
    plans = {"free_shield": dict(), "plan_rain": dict(tier="plan"), "credits_vortex": dict(tier="credits", price=15),
             "credits_beam": dict(tier="credits", price=10, plan_free=True), "torch_camp": dict()}
    for slug, item in designs.items():
        german = {"de": [f"de Schild {i}" for i in range(len(TAGS))]} if slug == "free_shield" else None
        seed_vfx_preset(made, slug, item["graph"], category=item["category"], tags=TAGS, zh="中文名 " + slug, en="Name " + slug, tag_texts=german, **plans[slug])
    try:
        yield made
    finally:
        stop()
        patch.undo()


def _use(store: Store, **options) -> None:
    preset_store.configure(**{"store": store, "root": None, "client": None, "cache_limit": None, "pinned": True, **options})


def _release() -> None:
    preset_store.configure(store=None, root=None, client=None, cache_limit=None, pinned=False)


@pytest.fixture
def client(vfx_cloud, tmp_path, monkeypatch) -> Store:
    """A client store signed in as a fresh free account with 30 credits."""
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", vfx_cloud.url)
    store = Store(tmp_path / "client")
    preset_account(vfx_cloud, store, credits=30)
    _use(store)
    yield store
    _release()


@pytest.fixture
def subscriber(vfx_cloud, tmp_path, monkeypatch) -> Store:
    """A client store signed in as an account with the commercial licence and 30 credits."""
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", vfx_cloud.url)
    store = Store(tmp_path / "subscriber")
    preset_account(vfx_cloud, store, plan="commercial", credits=30)
    _use(store)
    yield store
    _release()


@pytest.fixture
def stranger(tmp_path, monkeypatch) -> Store:
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", closed_url())
    store = Store(tmp_path / "stranger")
    _use(store)
    yield store
    _release()


def rows() -> dict[str, dict]:
    """The cloud presets of the library. What ships with the app comes before them (test_presets_bundled.py)."""
    return delivered(vfx_library.presets())


def shipped() -> list[str]:
    return [e["slug"] for e in preset_store.bundled(vfx_library.FAMILY).values()]


def delivered(presets) -> dict[str, dict]:
    return {r["id"]: r for r in presets if r["assetId"] not in preset_store.bundled(vfx_library.FAMILY)}


def code(fn, *args) -> str | None:
    with pytest.raises(Problem) as err:
        fn(*args)
    return err.value.code


def go_offline(monkeypatch) -> None:
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", closed_url())
    preset_store.configure(client=None)


# ------------------------------------------------------------------------------------------------------ the list
def test_the_list_says_what_each_preset_is_for_this_account(client, designs):
    listed = rows()
    assert set(listed) == set(designs)
    free = listed["free_shield"]
    assert (free["assetId"], free["access"], free["state"], free["price"]) == ("vfx.free_shield", "granted", "download", 0)
    assert free["color"] == designs["free_shield"]["color"]
    assert free["category"] == designs["free_shield"]["category"] and free["thumb"] is True
    assert free["name"] == "中文名 free_shield" and free["i18n"]["en"]["name"] == "Name free_shield"
    assert free["phases"] == [{"id": "hold", "frames": 90, "loop": True}]
    vortex, beam, plan = listed["credits_vortex"], listed["credits_beam"], listed["plan_rain"]
    # Free accounts must subscribe to Commercial first; credit prices remain secondary metadata.
    assert (vortex["access"], vortex["state"], vortex["price"], vortex["yourPrice"]) == ("plan", "locked", 15, 15)
    assert (beam["access"], beam["state"], beam["planFree"]) == ("plan", "locked", True)
    assert (plan["access"], plan["state"]) == ("plan", "locked")
    assert listed["torch_camp"]["volumes"] == ["test_flame"] and listed["free_shield"]["volumes"] == effect_item.facts(designs["free_shield"]["graph"])["volumes"]
    # Listing downloads nothing and reveals no design.
    assert not list((Path(preset_store._root()) / "blobs").iterdir())
    assert "graph" not in free and "design" not in free


def test_the_list_gives_tag_text_in_the_interface_language_or_english_never_chinese(client, designs):
    """`tags` stay the stable values; `tagLabels` is what to show: the language's own text, else English."""
    import re

    from core_daemon import i18n

    web = TestClient(api.create_app(client, TOKEN), headers=HEADERS)

    def labels(locale: str, slug: str) -> list[str]:
        rows = web.get("/production/vfx/presets", headers={**HEADERS, "X-Studio-Locale": locale}).json()["presets"]
        row = next(r for r in rows if r["id"] == slug)
        assert row["tags"] == list(TAGS)  # the stable values are the same in every language
        return row["tagLabels"]

    count = len(TAGS)
    assert labels("de", "free_shield") == [f"de Schild {i}" for i in range(count)]   # German exists for this one
    english = [f"plan_rain tag {i}" for i in range(len(list(TAGS)))]
    for locale in ("de", "ru", "ja", "fr"):
        assert labels(locale, "plan_rain") == english                                 # no German here: English
    assert labels("zh-CN", "plan_rain") == list(TAGS)
    for locale in ("de", "ru", "pl"):
        assert not any(re.search(r"[㐀-鿿]", text) for text in labels(locale, "plan_rain"))
    # The MCP listing says the same.
    server = create_compact_mcp(client)
    with i18n.use_locale("ru"):
        out = asyncio.run(server.call_tool("vfx", {"action": "list_presets"}))
    data = out[1] if isinstance(out, tuple) else json.loads(out[0].text)
    row = next(r for r in data["data"]["items"] if r["id"] == "plan_rain")
    assert row["tagLabels"] == english


def test_display_tags_per_tag_fallback():
    from core_daemon.i18n import display_tags

    block = {"en": {"tags": ["a", "b", "c"]}, "de": {"tags": ["A", "", "C"]}, "zh-CN": {"tags": ["甲", "乙", "丙"]}}
    stable = ["甲", "乙", "丙"]
    assert display_tags(block, stable, "de") == ["A", "b", "C"]      # per tag: German, else English
    assert display_tags(block, stable, "ru") == ["a", "b", "c"]
    assert display_tags(block, stable, "zh-CN") == stable
    assert display_tags(block, stable, "zh-TW") == stable            # no Traditional list: the Simplified source
    assert display_tags({"zh-CN": {"tags": stable}}, stable, "de") == ["", "", ""]  # no English: nothing Chinese shown
    assert display_tags(None, stable, "en") == ["", "", ""]


def test_routes_of_the_library(client, designs):
    web = TestClient(api.create_app(client, TOKEN), headers=HEADERS)
    body = web.get("/production/vfx/presets").json()
    assert set(delivered(body["presets"])) == set(designs) and body["store"]["loggedIn"] is True
    thumb = web.get("/production/presets/vfx.free_shield/thumbnail")
    assert thumb.status_code == 200 and thumb.content[:4] == b"\x89PNG"
    ok = web.get("/production/vfx/presets/free_shield/design")
    assert ok.status_code == 200 and ok.headers["cache-control"] == "no-store"
    assert ok.json()["graph"] == designs["free_shield"]["graph"] and ok.json()["preset"]["id"] == "free_shield"
    denied = web.get("/production/vfx/presets/credits_vortex/design")
    assert (denied.status_code, denied.json()["code"], denied.json()["price"]) == (403, "NOT_ENTITLED", 15)
    assert web.get("/production/vfx/presets/no_such_preset/design").json()["code"] == "PRESET_NOT_FOUND"


# ----------------------------------------------------------------------------------- using a preset, and unlocking
def test_the_design_placed_is_the_payload_and_never_written_as_a_preset(client, designs):
    for slug in ("free_shield", "torch_camp"):
        found = vfx_library.design(slug)
        assert found["graph"] == designs[slug]["graph"]
        assert found["preset"]["assetId"] == "vfx." + slug and found["preset"]["state"] in ("ready", "download")
    assert rows()["free_shield"]["state"] == "ready"
    for path in Path(client.root).rglob("*"):
        if path.is_file():
            assert b'"layers"' not in path.read_bytes(), path


def test_a_credits_preset_is_refused_then_unlocked_and_placed(client, vfx_cloud, designs):
    assert rows()["credits_vortex"]["state"] == "locked"
    with pytest.raises(Problem) as err:
        vfx_library.design("credits_vortex")
    assert err.value.code == "NOT_ENTITLED" and err.value.extra["price"] == 15
    # Free account cannot unlock a credits or plan preset without Commercial subscription.
    assert code(preset_store.unlock, "vfx.credits_vortex", 15) == "NOT_ENTITLED"
    assert code(preset_store.unlock, "vfx.plan_rain") == "NOT_ENTITLED"

    # With an active Commercial subscription: 20% credit discount (15 -> 12), stale expected price is refused.
    account_id = cloud_client.commercial_status(client)["account"]["accountId"]
    vfx_cloud.grant(account_id, plan="commercial")
    cloud_client.refresh(client)
    assert code(preset_store.unlock, "vfx.credits_vortex", 99) == "PRICE_CHANGED"
    result = preset_store.unlock("vfx.credits_vortex", 12)
    assert result["cost"] == 12 and result["credits"] == 18
    assert rows()["credits_vortex"]["access"] == "granted"
    found = vfx_library.design("credits_vortex")
    # A design with a texture picture travels as a zip (design.json plus textures/<name>.png) and arrives whole.
    assert found["graph"] == designs["credits_vortex"]["graph"]
    assert found["graph"]["textures"]["ramp"]["url"].startswith("data:image/png;base64,")
    assert preset_store.unlock("vfx.credits_vortex")["cost"] == 0
    # Plan-free credits preset and plan-tier preset cost 0 while subscribed.
    assert preset_store.unlock("vfx.credits_beam")["cost"] == 0
    assert preset_store.unlock("vfx.plan_rain")["cost"] == 0


def test_the_payload_format(designs):
    plain, ext = vfx_library.pack_payload(designs["free_shield"]["graph"])
    assert ext == "json" and vfx_library.parse_payload(plain) == designs["free_shield"]["graph"]
    zipped, ext = vfx_library.pack_payload(designs["credits_vortex"]["graph"])
    assert ext == "zip"
    with zipfile.ZipFile(io.BytesIO(zipped)) as packed:
        assert sorted(packed.namelist()) == ["design.json", "textures/ramp.png"]
        stored = json.loads(packed.read("design.json"))
        assert "url" not in stored["textures"]["ramp"]
    assert vfx_library.parse_payload(zipped) == designs["credits_vortex"]["graph"]
    for broken in (b"not json", b"PK\x03\x04junk", json.dumps({"layers": []}).encode()):
        with pytest.raises(ValueError):
            vfx_library.parse_payload(broken)


# ------------------------------------------------------------------------------------ signed out and offline
def test_signed_out_the_list_says_login_and_nothing_opens(client, designs):
    rows()
    cloud_client.logout(client)
    listed = rows()
    assert set(listed) == set(designs) and {r["state"] for r in listed.values()} == {"login"}
    assert listed["free_shield"]["name"] == "中文名 free_shield" and listed["free_shield"]["thumb"]
    assert code(vfx_library.design, "free_shield") == "AUTH_REQUIRED"
    assert code(vfx_library.check_access, "free_shield") == "AUTH_REQUIRED"
    assert preset_store.thumbnail("vfx.free_shield")[:4] == b"\x89PNG"  # public, so the last account's picture stays
    web = TestClient(api.create_app(client, TOKEN), headers=HEADERS)
    assert web.get("/production/vfx/presets/free_shield/design").json()["code"] == "AUTH_REQUIRED"
    assert {p["state"] for p in delivered(web.get("/production/vfx/presets").json()["presets"]).values()} == {"login"}


def test_an_installation_that_never_signed_in_lists_what_it_ships(stranger):
    assert [r["id"] for r in vfx_library.presets()] == shipped()
    assert code(vfx_library.design, "free_shield") == "AUTH_REQUIRED"
    # The workshop still has everything it ships: the two basic volumes and the design tools.
    assert set(vfx_volume.manifest()) == {"rise", "blast"}


def test_never_signed_in_online_browses_public_catalog_but_cannot_open(vfx_cloud, tmp_path, monkeypatch, designs):
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", vfx_cloud.url)
    store = Store(tmp_path / "visitor")
    _use(store)
    try:
        listed = rows()
        assert set(listed) == set(designs) and {r["state"] for r in listed.values()} == {"login"}
        assert listed["free_shield"]["name"] == "中文名 free_shield" and listed["free_shield"]["thumb"]
        assert preset_store.thumbnail("vfx.free_shield")[:4] == b"\x89PNG"
        assert code(vfx_library.design, "free_shield") == "AUTH_REQUIRED"
        assert code(vfx_library.check_access, "free_shield") == "AUTH_REQUIRED"
    finally:
        _release()


def test_offline_a_downloaded_preset_opens_and_the_rest_say_so(client, designs, monkeypatch):
    vfx_library.design("free_shield")
    rows()
    go_offline(monkeypatch)
    assert vfx_library.design("free_shield")["graph"] == designs["free_shield"]["graph"]
    assert code(vfx_library.design, "torch_camp") == "OFFLINE_NOT_CACHED"
    listed = rows()
    assert listed["free_shield"]["state"] == "ready" and listed["torch_camp"]["state"] == "offline"
    assert code(vfx_library.check_access, "torch_camp") == "OFFLINE_NOT_CACHED"


# ------------------------------------------------------------------------------------- a preset with a delivered volume
def test_a_preset_that_needs_a_delivered_volume_places_and_exports(client, designs):
    found = vfx_library.design("torch_camp")
    item = {**{k: found["preset"][k] for k in ("name", "color", "category")}, "graph": found["graph"]}
    assert native.package(item, "godot").startswith(b"PK")
    # The placed design is the user's: it stays valid after signing out, but exporting it needs the volume.
    cloud_client.logout(client)
    with pytest.raises(Problem) as err:
        native.package(item, "godot")
    assert (err.value.code, err.value.extra["volume"]) == ("AUTH_REQUIRED", "test_flame")


# ------------------------------------------------------------------------------------------------------ the MCP tool
def test_the_mcp_tool_reports_the_same_states_and_places_through_the_same_path(client, vfx_cloud, designs, tmp_path):
    mcp = create_compact_mcp(client)

    def call(args: dict) -> dict:
        res = asyncio.run(mcp.call_tool("vfx", args))
        return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)

    listed = call({"action": "list_presets"})["data"]["items"]
    by_id = {r["id"]: r for r in listed}
    assert {k: (by_id[k]["state"], by_id[k]["access"]) for k in by_id if k not in shipped()} == {
        k: (r["state"], r["access"]) for k, r in rows().items()}
    assert call({"action": "list_presets", "category": "no-such-category"})["data"]["items"] == []
    refused = call({"action": "add_to_scene", "preset_id": "credits_vortex"})
    assert refused["ok"] is False and refused["error"]["details"]["code"] == "NOT_ENTITLED" and refused["error"]["details"]["price"] == 15
    # Free account cannot unlock without Commercial subscription.
    free_unlock = call({"action": "unlock_preset", "preset_id": "credits_vortex", "params": {"expectedCredits": 15}})
    assert free_unlock["ok"] is False and code_of(free_unlock) == "NOT_ENTITLED"
    # Subscribe to Commercial -> unlock with 20% discount (12 credits) and place.
    account_id = cloud_client.commercial_status(client)["account"]["accountId"]
    vfx_cloud.grant(account_id, plan="commercial")
    cloud_client.refresh(client)
    unlocked = call({"action": "unlock_preset", "preset_id": "credits_vortex", "params": {"expectedCredits": 12}})
    assert unlocked["ok"] is True and unlocked["data"]["cost"] == 12 and unlocked["data"]["preset"]["access"] == "granted"
    assert "licence" not in unlocked["data"]
    placed = call({"action": "add_to_scene", "preset_id": "credits_vortex", "params": {"waitSeconds": 0, "x": 1.5}})
    assert placed["data"]["job"]["status"] == "queued"
    with TestClient(api.create_app(client, TOKEN), headers=HEADERS) as web:
        command = web.get("/commands/next", params={"clientId": "vfx-test"}).json()["job"]["command"]
    assert command["type"] == "item.add" and command["assetId"] == "vfx.credits_vortex" and command["x"] == 1.5
    # A paid preset is placed by reference (the app fetches the design with its own session); nothing of it is queued.
    assert "vfx" not in command and command["originPreset"] == "vfx.credits_vortex"
    assert command["preset"]["category"] == designs["credits_vortex"]["category"] and command["preset"]["name"] == "中文名 credits_vortex"
    # A free preset travels with its design.
    assert call({"action": "add_to_scene", "preset_id": "free_shield", "params": {"waitSeconds": 0}})["data"]["job"]["status"] == "queued"
    with TestClient(api.create_app(client, TOKEN), headers=HEADERS) as web:
        free_command = web.get("/commands/next", params={"clientId": "vfx-test"}).json()["job"]["command"]
    assert free_command["vfx"] == designs["free_shield"]["graph"] and "originPreset" not in free_command
    assert code_of(call({"action": "unlock_preset", "preset_id": "no_such_preset"})) == "PRESET_NOT_FOUND"


def code_of(reply: dict) -> str | None:
    return (reply.get("error") or {}).get("details", {}).get("code")


# ------------------------------------------------------------------------------------------- the seed check
def good_pack(tmp_path: Path, graph: dict, *, meta: dict | None = None, thumb: bool = True, volumes: dict | None = None,
              payload: bytes | None = None, ext: str | None = None, tags_i18n: dict | None = None) -> Path:
    pack = tmp_path / "pack"
    (pack / "vfx" / "test_design").mkdir(parents=True, exist_ok=True)
    body, kind_ext = vfx_library.pack_payload(graph)
    folder = pack / "vfx" / "test_design"
    (folder / f"payload.{ext or kind_ext}").write_bytes(payload if payload is not None else body)
    doc = {"slug": "test_design", "family": "vfx", "tier": "free", "price": 0, "planFree": False,
           "i18n": {"zh-CN": {"name": "测试", "description": "测试用", "tags": ["测试"]},
                    "en": {"name": "Test", "description": "for tests", "tags": ["test"]}},
           "meta": meta or vfx_library.meta_of(graph, category="战斗特效", tags=["测试"])}
    for locale, tags in (tags_i18n or {}).items():
        if tags is None:
            doc["i18n"][locale].pop("tags", None)
        else:
            doc["i18n"].setdefault(locale, {"name": "n", "description": "d"})["tags"] = tags
    (folder / "meta.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    if thumb:
        Image.new("RGB", (64, 64), (30, 60, 90)).save(folder / "thumb.png")
    families = ["vfx"]
    for name, (entry, png) in (volumes or {}).items():
        (pack / "vfx_volume" / name).mkdir(parents=True, exist_ok=True)
        (pack / "vfx_volume" / name / "payload.png").write_bytes(png)
        (pack / "vfx_volume" / name / "meta.json").write_text(json.dumps(
            {"slug": name, "family": "vfx_volume", "tier": "free", "price": 0, "planFree": False,
             "i18n": {"zh-CN": {"name": "名", "description": "述"}, "en": {"name": "N", "description": "D"}},
             "meta": entry}), encoding="utf-8")
        families.append("vfx_volume")
    (pack / "pack.json").write_text(json.dumps({"version": 1, "families": families}), encoding="utf-8")
    return pack


def test_the_seed_check_accepts_a_good_design_with_and_without_pictures(tmp_path):
    graph = synthetic("shield")["graph"]
    _, items = seed_cloud_assets.load_pack(good_pack(tmp_path / "a", graph), families=["vfx"])
    assert items[0]["family"] == "vfx" and items[0]["meta"]["phases"] == [{"id": "hold", "frames": 90, "loop": True}]
    zipped = textured()["graph"]
    _, items = seed_cloud_assets.load_pack(good_pack(tmp_path / "b", zipped), families=["vfx"])
    assert items[0]["payloadName"].endswith(".zip")


def test_the_seed_check_knows_the_volumes_of_the_pack(tmp_path):
    graph = torch_camp()["graph"]
    with pytest.raises(seed_cloud_assets.PackError, match="test_flame"):
        seed_cloud_assets.load_pack(good_pack(tmp_path / "a", graph), families=["vfx"])
    pack = good_pack(tmp_path / "b", graph, volumes={"test_flame": ({k: v for k, v in FLAME.items()}, atlas(FLAME))})
    _, items = seed_cloud_assets.load_pack(pack)
    assert {i["family"] for i in items} == {"vfx", "vfx_volume"}
    assert next(i for i in items if i["family"] == "vfx")["meta"]["volumes"] == ["test_flame"]


@pytest.mark.parametrize("tags_i18n,message", [
    ({"en": None}, "i18n\\['en'\\] needs tags"),
    ({"zh-CN": None}, "i18n\\['zh-CN'\\] needs tags"),
    ({"en": ["a", "b"]}, "must have 1 non-empty texts"),
    ({"de": ["a", "b"]}, "i18n\\['de'\\].tags must have 1"),
    ({"en": ["中文标签"]}, "must be English"),
    ({"zh-CN": ["别的"]}, "must equal meta.tags"),
])
def test_the_seed_check_wants_the_display_text_of_the_tags_in_zh_cn_and_english(tmp_path, tags_i18n, message):
    """Tags are shown in the interface language like the name: a preset without English tag text is rejected."""
    pack = good_pack(tmp_path, synthetic("shield")["graph"], tags_i18n=tags_i18n)
    with pytest.raises(seed_cloud_assets.PackError, match=message):
        seed_cloud_assets.load_pack(pack, families=["vfx"])


def test_the_seed_check_accepts_more_languages_when_they_are_complete(tmp_path):
    pack = good_pack(tmp_path, synthetic("shield")["graph"], tags_i18n={"de": ["Test"], "ja": ["テスト"]})
    _, items = seed_cloud_assets.load_pack(pack, families=["vfx"])
    assert items[0]["i18n"]["de"]["tags"] == ["Test"]


@pytest.mark.parametrize("case,message", [
    ("broken", "layers\\[0\\]"),
    ("not_a_design", "graph: "),
    ("wrong_phases", "meta.phases"),
    ("wrong_volumes", "meta.volumes"),
    ("wrong_color", "meta.color"),
    ("bad_category", "category must be"),
    ("no_thumb", "thumb.png"),
    ("extra_meta", "exactly"),
])
def test_the_seed_check_refuses(tmp_path, case, message):
    graph = synthetic("shield")["graph"]
    meta = vfx_library.meta_of(graph, category="战斗特效", tags=["测试"])
    kw: dict = {}
    if case == "broken":
        graph["layers"][0]["kind"] = "sparkle"
    elif case == "not_a_design":
        kw = dict(payload=json.dumps({"hello": 1}).encode())
    elif case == "wrong_phases":
        meta = {**meta, "phases": []}
    elif case == "wrong_volumes":
        meta = {**meta, "volumes": ["blast"]}
    elif case == "wrong_color":
        meta = {**meta, "color": "#123456"}
    elif case == "bad_category":
        meta = {**meta, "category": "其他"}
    elif case == "no_thumb":
        kw = dict(thumb=False)
    elif case == "extra_meta":
        meta = {**meta, "about": "x"}
    pack = good_pack(tmp_path, graph, meta=meta, **kw)
    with pytest.raises(seed_cloud_assets.PackError, match=message):
        seed_cloud_assets.load_pack(pack, families=["vfx"])


def test_the_cloud_refuses_a_payload_that_is_not_a_design(vfx_cloud):
    item = dict(family="vfx", slug="not_json", tier="free", price=0, planFree=False, meta={},
                i18n={"en": {"name": "n", "description": "d"}}, payloadName="not_json.png")
    res = vfx_cloud.client.post("/ops/assets/upload", params={"filename": "not_json.zip"},
                                content=seed_cloud_assets.package(item, b"\x89PNG....."),
                                headers={**vfx_cloud.ops, "Content-Type": "application/zip"})
    assert res.status_code == 422 and res.json()["code"] == "BAD_PAYLOAD"


# ----------------------------------------------------------------------------------------------- compose a scene
def compose(store, *ids, **params):
    from core_daemon.scene_compose import compose_scene

    return compose_scene(store, {"vfxIds": list(ids), **params})


def scene_items(store, result):
    from core_daemon import scenes

    return scenes.get_scene(store, result["sceneId"])["scene"]["items"]


def test_compose_uses_the_cloud_preset_when_the_account_can_open_it(client, designs):
    result = compose(client, "free_shield")
    assert result["effects"] == [] and result["counts"]["vfx"] == 1
    (item,) = scene_items(client, result)
    assert item["assetId"] == "free_shield" and item["vfx"] == designs["free_shield"]["graph"]


def test_a_composed_scene_holding_a_paid_preset_has_no_plain_design_on_disk(subscriber, designs):
    """The scene file in exports/scenes is the stored form: the paid design is sealed, never written in plain."""
    result = compose(subscriber, "free_shield", "plan_rain")
    assert result["effects"] == []
    free, paid = scene_items(subscriber, result)  # read back through the store: opened with a live grant
    assert paid["vfx"] == designs["plan_rain"]["graph"] and paid["originPreset"] == "vfx.plan_rain"
    text = Path(result["scenePath"]).read_text(encoding="utf-8")
    stored = json.loads(text)["items"]
    sealed = next(i for i in stored if i["assetId"] == "plan_rain")
    assert "vfx" not in sealed and sealed["vfxProtected"]["originPreset"] == "vfx.plan_rain"
    plain = json.dumps(designs["plan_rain"]["graph"]["layers"][0], ensure_ascii=False, separators=(",", ":"))
    assert plain not in text and '"layers"' not in json.dumps(sealed)
    assert next(i for i in stored if i["assetId"] == "free_shield")["vfx"] == designs["free_shield"]["graph"]  # free: as is


def test_compose_keeps_an_explicit_reference_it_cannot_open_and_marks_it(client, designs):
    """A preset named by id is never replaced by another effect: the item keeps the reference with the reason."""
    result = compose(client, "free_shield", "credits_vortex", "plan_rain", target="godot")
    assert result["counts"]["vfx"] == 1  # what went into the bundle
    assert [(n["assetId"], n["status"], n["code"]) for n in result["effects"]] == [
        ("credits_vortex", "unavailable", "NOT_ENTITLED"), ("plan_rain", "unavailable", "NOT_ENTITLED")]
    free, vortex, rain = scene_items(client, result)
    assert free["vfx"] == designs["free_shield"]["graph"] and "unavailable" not in free
    for item, slug in ((vortex, "credits_vortex"), (rain, "plan_rain")):
        assert item["assetId"] == slug and item["originPreset"] == "vfx." + slug and item["vfx"] is None
        assert item["unavailable"]["code"] == "NOT_ENTITLED" and item["unavailable"]["assetId"] == "vfx." + slug
        assert item["unavailable"]["detail"]
    assert all(n["message"] in result["warnings"] for n in result["effects"])
    # Only the free preset was downloaded and only it went into the bundle: no paid design reached this account.
    assert len(list((Path(preset_store._root()) / "blobs").iterdir())) == 1
    manifest = json.loads(Path(result["manifestPath"]).read_text(encoding="utf-8"))
    assert len(manifest["vfxItems"]) == 1


def test_compose_signed_out_or_offline_keeps_the_references_and_still_succeeds(client, stranger, monkeypatch):
    _use(client)
    go_offline(monkeypatch)
    offline = compose(client, "free_shield")  # signed in, but not downloaded and no cloud
    assert [(n["status"], n["code"]) for n in offline["effects"]] == [("unavailable", "OFFLINE_NOT_CACHED")]
    _use(stranger)
    out = compose(stranger, "free_shield", "credits_vortex")
    assert [(n["status"], n["code"]) for n in out["effects"]] == [("unavailable", "AUTH_REQUIRED")] * 2
    assert out["counts"]["vfx"] == 2 and all(i["vfx"] is None for i in scene_items(stranger, out))


def test_compose_a_wrong_id_is_refused_when_the_catalogue_is_known(client):
    with pytest.raises(Problem) as err:
        compose(client, "no_such_preset")
    assert err.value.code == "PRESET_NOT_FOUND"


def choose_row(store, **row):
    from core_daemon.scene_compose import compose_scene

    return compose_scene(store, {"items": [row]})


def _fixed_design(monkeypatch):
    from core_daemon.vfx import api as effects

    answer = planned("lightning")
    monkeypatch.setattr(effects, "planned", lambda *a, **k: deepcopy(answer))
    return answer


def test_compose_designs_a_described_effect_with_the_design_model(client, designs, monkeypatch):
    answer = _fixed_design(monkeypatch)
    # A description, not a preset id: the design model's graph goes into the scene; no preset is picked by its words.
    described = choose_row(client, prompt="一团旋转的能量")
    (item,) = scene_items(client, described)
    assert item["assetId"].startswith("designed.") and item["vfx"] == answer["graph"]


def test_compose_signed_out_designs_from_a_description(stranger, monkeypatch):
    answer = _fixed_design(monkeypatch)
    signed_out = choose_row(stranger, prompt="一圈法阵")
    assert scene_items(stranger, signed_out)[0]["vfx"] == answer["graph"]


def test_the_agent_and_the_mcp_tool_place_an_explicit_preset_or_fail_with_the_store_code(client, designs):
    from core_daemon import studio_agent

    _use(client)
    command = vfx_library.place_command("free_shield", x=1.0)
    assert command["vfx"] == designs["free_shield"]["graph"] and command["x"] == 1.0
    assert command["preset"]["category"] == designs["free_shield"]["category"]
    with pytest.raises(Problem) as err:
        vfx_library.place_command("credits_vortex")
    assert err.value.code == "NOT_ENTITLED"
    commands, logs = [], []
    out = studio_agent._exec_tool(client, "add_vfx", {"assetId": "credits_vortex"}, {}, commands, logs)
    assert out["ok"] is False and out["code"] == "NOT_ENTITLED" and not commands


# ------------------------------------------------------------------------------------ nothing is bundled
def test_no_finished_preset_ships_in_the_repository():
    data = ROOT / "core_daemon" / "data"
    assert not list(data.glob("vfx_*presets*.json")) and not (data / "vfx_preset_masks").exists()
    with pytest.raises(ImportError):
        __import__("core_daemon.vfx_catalog")
    library = (ROOT / "src" / "library.ts").read_text(encoding="utf-8")
    assert "export const assets" not in library and "vaultProtected" not in library
    spec = (ROOT / "build" / "core.spec").read_text(encoding="utf-8")
    assert "vfx_presets" not in spec and "vfx_hero_presets" not in spec and "vfx_preset_masks" not in spec
    assert not any(p.suffix == ".png" for p in (ROOT / "public" / "vfx" / "volume").iterdir() if p.stem not in ("rise", "blast"))
    # The starter drops that used to be generated in code are not in the installer either.
    from core_daemon import commercial, vfx_delivery
    assert not hasattr(commercial, "STARTER_OFFICIAL_DROPS") and not hasattr(vfx_delivery, "starter_spec")


@pytest.mark.parametrize("case,message", [
    ("broken", "layers\\[0\\]"),
    ("wrong_phases", "meta.phases"),
    ("wrong_volumes", "meta.volumes"),
    ("wrong_color", "meta.color"),
    ("bad_category", "category must be"),
    ("no_thumb", "thumb.png"),
    ("extra_meta", "exactly"),
    ("no_english_tags", "i18n\\['en'\\] needs tags"),
    ("chinese_english_tags", "must be English"),
])
def test_the_console_upload_refuses_what_the_seed_check_refuses(vfx_cloud, tmp_path, case, message):
    """One implementation (core_daemon/asset_checks.py) behind both doors: the operator console's upload with publish
    runs the checks of the seed script, design, metadata, tag text and thumbnail."""
    graph = synthetic("shield")["graph"]
    meta = vfx_library.meta_of(graph, category="战斗特效", tags=["测试"])
    if case == "broken":
        graph["layers"][0]["kind"] = "sparkle"
    elif case == "wrong_phases":
        meta = {**meta, "phases": []}
    elif case == "wrong_volumes":
        meta = {**meta, "volumes": ["blast"]}
    elif case == "wrong_color":
        meta = {**meta, "color": "#123456"}
    elif case == "bad_category":
        meta = {**meta, "category": "其他"}
    elif case == "extra_meta":
        meta = {**meta, "about": "x"}
    en_tags = {"no_english_tags": None, "chinese_english_tags": ["中文标签"]}.get(case, ["test"])
    body, ext = vfx_library.pack_payload(graph)
    item = {"family": "vfx", "slug": "refused_" + case, "tier": "free", "price": 0, "planFree": False, "meta": meta,
            "payloadName": f"refused.{ext}",
            "i18n": {"zh-CN": {"name": "测试", "description": "测试用", "tags": ["测试"]},
                     "en": {"name": "Test", "description": "for tests"}}}
    if en_tags is not None:
        item["i18n"]["en"]["tags"] = en_tags
    if case != "no_thumb":
        picture = tmp_path / "thumb.png"
        Image.new("RGB", (64, 64), (30, 60, 90)).save(picture)
        item["thumbPath"] = str(picture)
    res = vfx_cloud.client.post("/ops/assets/upload", params={"filename": "refused.zip"},
                                content=seed_cloud_assets.package(item, body),
                                headers={**vfx_cloud.ops, "Content-Type": "application/zip"})
    assert res.status_code == 422 and res.json()["code"] == "BAD_ASSET", res.text
    assert re.search(message, res.json()["detail"]), res.json()["detail"]
    shown = vfx_cloud.client.get(f"/ops/assets/vfx.refused_{case}", headers=vfx_cloud.ops)
    assert shown.status_code == 404 or shown.json()["asset"]["status"] != "published"


def test_the_console_upload_keeps_a_draft_checked_as_far_as_it_goes(vfx_cloud):
    """A draft without metadata passes only the design check; a design that fails it is refused even as a draft."""
    vfx_cloud.client.post("/ops/assets", json={"family": "vfx", "slug": "draft_only"}, headers=vfx_cloud.ops)
    body, _ = vfx_library.pack_payload(synthetic("shield")["graph"])
    res = vfx_cloud.client.post("/ops/assets/vfx.draft_only/versions", params={"filename": "d.json"}, content=body, headers=vfx_cloud.ops)
    assert res.status_code == 200, res.text
    published = vfx_cloud.client.post("/ops/assets/vfx.draft_only/publish", json={}, headers=vfx_cloud.ops)
    assert published.status_code == 422 and published.json()["code"] == "BAD_ASSET"
    broken = synthetic("shield")["graph"]
    broken["layers"][0]["kind"] = "sparkle"
    res = vfx_cloud.client.post("/ops/assets/vfx.draft_only/versions", params={"filename": "d.json"}, content=json.dumps(broken), headers=vfx_cloud.ops)
    assert res.status_code == 422 and "layers[0].kind" in res.json()["detail"]


def test_an_effect_can_be_an_official_drop_like_a_model_or_a_motion(tmp_path):
    """The optional `drop` block {badge, version, author} in meta is what lists an effect among the official drops."""
    graph = synthetic("shield")["graph"]
    block = {"badge": "官方上新", "version": "2026.12.W3", "author": "AssetStudio 官方团队"}
    meta = vfx_library.meta_of(graph, category="战斗特效", tags=["测试"], drop=block)
    _, items = seed_cloud_assets.load_pack(good_pack(tmp_path / "a", graph, meta=meta), families=["vfx"])
    assert items[0]["meta"]["drop"] == block
    assert vfx_library.describe({"id": "vfx.x", "slug": "x", "meta": items[0]["meta"], "i18n": items[0]["i18n"]})["drop"] == block
    assert vfx_library.describe({"id": "vfx.x", "slug": "x", "meta": {}})["drop"] is None
    for number, bad in enumerate(({"badge": "官方上新"}, {**block, "extra": "x"}, {**block, "version": ""},
                                  {**block, "author": "x" * 41}, "drop")):
        with pytest.raises(seed_cloud_assets.PackError, match="drop"):
            seed_cloud_assets.load_pack(good_pack(tmp_path / f"bad{number}", graph, meta={**meta, "drop": bad}), families=["vfx"])


def test_an_effect_drop_reaches_the_library_rows_of_a_signed_in_account(vfx_cloud, client):
    block = {"badge": "官方上新", "version": "2026.12.W3", "author": "AssetStudio 官方团队"}
    seed_vfx_preset(vfx_cloud, "dropped_effect", synthetic("shield")["graph"], tier="credits", price=12, drop=block)
    preset_store.invalidate_catalog()
    listed = rows()
    assert listed["dropped_effect"]["drop"] == block and listed["free_shield"]["drop"] is None


def test_a_delisted_effect_leaves_the_official_drops_list(vfx_cloud, client):
    """Library rows (including the official drops list) drop a delisted or withdrawn asset, and keyword_rules is gone."""
    block = {"badge": "官方上新", "version": "2026.12.W3", "author": "AssetStudio 官方团队"}
    seed_vfx_preset(vfx_cloud, "delist_probe", synthetic("shield")["graph"], tier="credits", price=12, drop=block)
    preset_store.invalidate_catalog()
    listed = rows()
    assert listed["delist_probe"]["drop"] == block
    assert not hasattr(preset_store, "keyword_rules")

    for off_sale in ("delist", "withdraw"):
        if off_sale == "delist":
            assert vfx_cloud.client.post("/ops/assets/vfx.delist_probe/delist", headers=vfx_cloud.ops).status_code == 200
        else:
            done = vfx_cloud.client.post("/ops/assets/vfx.delist_probe/withdraw", json={"expected": {"accounts": 0, "credits": 0}},
                                         headers=vfx_cloud.ops)
            assert done.status_code == 200, done.text
        preset_store.invalidate_catalog()
        assert "delist_probe" not in rows(), off_sale
