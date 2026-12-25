"""Finished VFX presets are cloud presets of the family `vfx` (docs/PRESET_DELIVERY.md): the library list with what
each preset is for this account, using one (the design fetched through the preset store, never written to disk as a
preset), the account-side unlock, logged-out and offline behaviour, the MCP vfx tool on the same path, composed scenes,
and the checks before an effect is published. A real HTTP cloud is seeded from the designs of vfx_designs.py: no
content pack, no network beyond loopback."""
from __future__ import annotations

import asyncio
import io
import json
import zipfile
from copy import deepcopy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cloud_fixture import _serve, closed_url, make_cloud, preset_account, seed_vfx_preset
from core_daemon import api, cloud_client, i18n, scene_compose, scenes, studio_agent, vfx_library
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.presets import asset_checks, library, store as preset_store
from core_daemon.store import Problem, Store
from scene_fixtures import effect, scene as whole_scene
from vfx_designs import synthetic, textured

import seed_cloud_assets

TOKEN = "local-token-0123456789abcdef0123"
HEADERS = {"Authorization": "Bearer " + TOKEN}
TAGS = ("科幻", "护盾")
DROP = {"badge": "官方上新", "version": "2026.12.W3", "author": "AssetStudio 官方团队"}


@pytest.fixture(scope="module")
def designs() -> dict[str, dict]:
    return {"free_shield": synthetic("shield"), "plan_rain": synthetic("weather"), "credits_vortex": textured("shield"),
            "credits_beam": synthetic("lightning"), "torch_camp": synthetic("projectile_impact")}


@pytest.fixture(scope="module")
def vfx_cloud(tmp_path_factory, designs):
    patch = pytest.MonkeyPatch()
    made = make_cloud(tmp_path_factory.mktemp("vfx_cloud"), patch)
    stop = _serve(made)
    made.offer_subscription()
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
    """The cloud presets of the library. What ships with the app comes before them (test_bundled_presets.py)."""
    return delivered(library.rows("vfx"))


def shipped() -> list[str]:
    return [e["slug"] for e in preset_store.bundled(vfx_library.FAMILY).values()]


def delivered(presets) -> dict[str, dict]:
    return {r["id"]: r for r in presets if r["assetId"] not in preset_store.bundled(vfx_library.FAMILY)}


def code(fn, *args) -> str | None:
    with pytest.raises(Problem) as err:
        fn(*args)
    return err.value.code


def vfx_tool(server, **args) -> dict:
    res = asyncio.run(server.call_tool("vfx", args))
    return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)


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
    # Listing downloads nothing and reveals no design.
    assert not list((Path(preset_store._root()) / "blobs").iterdir())
    assert "graph" not in free and "design" not in free


def test_the_list_gives_tag_text_in_the_interface_language_or_english_never_chinese(client):
    """`tags` stay the stable values; `tagLabels` is what to show: the language's own text, else English."""
    web = TestClient(api.create_app(client, TOKEN), headers=HEADERS)

    def labels(locale: str, slug: str) -> list[str]:
        listed = web.get("/production/presets?family=vfx", headers={**HEADERS, "X-Studio-Locale": locale}).json()["presets"]
        row = next(r for r in listed if r["id"] == slug)
        assert row["tags"] == list(TAGS)
        return row["tagLabels"]

    english = ["plan_rain tag 0", "plan_rain tag 1"]
    assert labels("de", "free_shield") == ["de Schild 0", "de Schild 1"]
    assert labels("de", "plan_rain") == labels("ru", "plan_rain") == english
    assert labels("zh-CN", "plan_rain") == list(TAGS)
    with i18n.use_locale("ru"):
        listed = vfx_tool(create_compact_mcp(client), action="list_presets")["data"]["items"]
    assert next(r for r in listed if r["id"] == "plan_rain")["tagLabels"] == english


def test_display_tags_per_tag_fallback():
    block = {"en": {"tags": ["a", "b", "c"]}, "de": {"tags": ["A", "", "C"]}, "zh-CN": {"tags": ["甲", "乙", "丙"]}}
    stable = ["甲", "乙", "丙"]
    assert i18n.display_tags(block, stable, "de") == ["A", "b", "C"]      # per tag: German, else English
    assert i18n.display_tags(block, stable, "ru") == ["a", "b", "c"]
    assert i18n.display_tags(block, stable, "zh-CN") == stable
    assert i18n.display_tags(block, stable, "zh-TW") == stable            # no Traditional list: the Simplified source
    assert i18n.display_tags({"zh-CN": {"tags": stable}}, stable, "de") == ["", "", ""]  # no English: nothing Chinese shown
    assert i18n.display_tags(None, stable, "en") == ["", "", ""]


def test_routes_of_the_library(client, designs):
    web = TestClient(api.create_app(client, TOKEN), headers=HEADERS)
    body = web.get("/production/presets?family=vfx").json()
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

    # With an active Commercial subscription it costs the listed price; an expected price that is not the current one is refused.
    account_id = cloud_client.commercial_status(client)["account"]["accountId"]
    vfx_cloud.grant(account_id, plan="commercial")
    cloud_client.refresh(client)
    assert code(preset_store.unlock, "vfx.credits_vortex", 99) == "PRICE_CHANGED"
    result = preset_store.unlock("vfx.credits_vortex", 15)
    assert result["cost"] == 15 and result["credits"] == 15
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
@pytest.fixture(params=["signed out", "never signed in"])
def visitor(request, vfx_cloud, tmp_path, monkeypatch) -> Store:
    """A client store without an account, with the cloud in reach."""
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", vfx_cloud.url)
    store = Store(tmp_path / "visitor")
    _use(store)
    if request.param == "signed out":
        preset_account(vfx_cloud, store, credits=30)
        rows()
        cloud_client.logout(store)
    yield store
    _release()


def test_without_an_account_the_library_can_be_browsed_and_nothing_opens(visitor, designs):
    listed = rows()
    assert set(listed) == set(designs) and {r["state"] for r in listed.values()} == {"login"}
    assert listed["free_shield"]["name"] == "中文名 free_shield" and listed["free_shield"]["thumb"]
    assert preset_store.thumbnail("vfx.free_shield")[:4] == b"\x89PNG"
    assert code(vfx_library.design, "free_shield") == "AUTH_REQUIRED"
    assert code(library.check, "vfx.free_shield") == "AUTH_REQUIRED"
    web = TestClient(api.create_app(visitor, TOKEN), headers=HEADERS)
    assert web.get("/production/vfx/presets/free_shield/design").json()["code"] == "AUTH_REQUIRED"
    assert {p["state"] for p in delivered(web.get("/production/presets?family=vfx").json()["presets"]).values()} == {"login"}


def test_an_installation_that_never_signed_in_lists_what_it_ships(stranger):
    assert [r["id"] for r in library.rows("vfx")] == shipped()
    assert code(vfx_library.design, "free_shield") == "AUTH_REQUIRED"


def test_offline_a_downloaded_preset_opens_and_the_rest_say_so(client, designs, monkeypatch):
    vfx_library.design("free_shield")
    rows()
    go_offline(monkeypatch)
    assert vfx_library.design("free_shield")["graph"] == designs["free_shield"]["graph"]
    assert code(vfx_library.design, "torch_camp") == "OFFLINE_NOT_CACHED"
    listed = rows()
    assert listed["free_shield"]["state"] == "ready" and listed["torch_camp"]["state"] == "offline"
    assert code(library.check, "vfx.torch_camp") == "OFFLINE_NOT_CACHED"


# ------------------------------------------------------------------------------------------------------ the MCP tool
def test_the_mcp_tool_reports_the_same_states_and_unlocks_like_the_library(client, vfx_cloud):
    mcp = create_compact_mcp(client)

    def refused(**args) -> dict:
        reply = vfx_tool(mcp, **args)
        assert reply["ok"] is False, args
        return reply["error"]["details"]

    listed = {r["id"]: r for r in vfx_tool(mcp, action="list_presets")["data"]["items"]}
    assert {k: (r["state"], r["access"]) for k, r in listed.items() if k not in shipped()} == {
        k: (r["state"], r["access"]) for k, r in rows().items()}
    assert vfx_tool(mcp, action="list_presets", category="no-such-category")["data"]["items"] == []
    placed = refused(action="add_to_scene", preset_id="credits_vortex")
    assert (placed["code"], placed["price"]) == ("NOT_ENTITLED", 15)
    assert refused(action="unlock_preset", preset_id="no_such_preset")["code"] == "PRESET_NOT_FOUND"
    # A free account cannot unlock without the Commercial subscription; with it the listed price is what it costs.
    assert refused(action="unlock_preset", preset_id="credits_vortex", params={"expectedCredits": 15})["code"] == "NOT_ENTITLED"
    vfx_cloud.grant(cloud_client.commercial_status(client)["account"]["accountId"], plan="commercial")
    cloud_client.refresh(client)
    unlocked = vfx_tool(mcp, action="unlock_preset", preset_id="credits_vortex", params={"expectedCredits": 15})
    assert unlocked["ok"] is True and unlocked["data"]["cost"] == 15 and unlocked["data"]["preset"]["access"] == "granted"
    assert "licence" not in unlocked["data"]


def test_a_refused_placement_carries_the_store_code_and_queues_nothing(client, designs):
    command = vfx_library.place_command("free_shield", x=1.0)
    assert command["x"] == 1.0 and command["preset"]["category"] == designs["free_shield"]["category"]
    assert code(vfx_library.place_command, "credits_vortex") == "NOT_ENTITLED"
    commands: list[dict] = []
    out = studio_agent._exec_tool(client, "add_vfx", {"assetId": "credits_vortex"}, {}, commands, [])
    assert out["ok"] is False and out["code"] == "NOT_ENTITLED" and not commands


# ----------------------------------------------------------------------------------------------- compose a scene
def compose(store, *ids, **params):
    return scene_compose.compose_scene(store, {"vfxIds": list(ids), **params})


def scene_items(store, result):
    return scenes.get_scene(store, result["sceneId"])["scene"]["items"]


def test_a_composed_scene_holding_a_paid_preset_has_no_plain_design_on_disk(subscriber, designs):
    """The scene file in exports/scenes is the stored form: the paid design is sealed, never written in plain."""
    result = compose(subscriber, "free_shield", "plan_rain")
    assert result["effects"] == [] and result["counts"]["vfx"] == 2
    free, paid = scene_items(subscriber, result)  # read back through the store: opened with a live grant
    assert free["vfx"] == designs["free_shield"]["graph"] and "originPreset" not in free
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
    result = compose(client, "free_shield", "credits_vortex", "plan_rain")
    assert result["counts"]["vfx"] == 3
    assert [(n["assetId"], n["status"], n["code"]) for n in result["effects"]] == [
        ("credits_vortex", "unavailable", "NOT_ENTITLED"), ("plan_rain", "unavailable", "NOT_ENTITLED")]
    free, vortex, rain = scene_items(client, result)
    assert free["vfx"] == designs["free_shield"]["graph"] and "unavailable" not in free
    for item, slug in ((vortex, "credits_vortex"), (rain, "plan_rain")):
        assert item["assetId"] == slug and item["originPreset"] == "vfx." + slug and item["vfx"] is None
        assert item["unavailable"]["code"] == "NOT_ENTITLED" and item["unavailable"]["assetId"] == "vfx." + slug
        assert item["unavailable"]["detail"]
    assert all(n["message"] in result["warnings"] for n in result["effects"])
    # Only the free preset was downloaded: no paid design reached this account.
    assert len(list((Path(preset_store._root()) / "blobs").iterdir())) == 1


def test_a_scene_is_not_exported_without_an_effect_it_names_and_is_once_the_account_may_open_it(client, subscriber, designs):
    from core_daemon import scene_director, scenes

    _use(client)
    with pytest.raises(Problem) as err:
        compose(client, "free_shield", "plan_rain", target="godot")
    assert err.value.code == "NOT_ENTITLED" and [row["name"] for row in err.value.extra["effects"]] == ["中文名 plan_rain"]
    assert "中文名 plan_rain" in str(err.value) and "中文名 free_shield" not in str(err.value)
    assert not [p for p in (client.root / "exports/scenes").iterdir() if p.is_dir()]
    scene = scenes.get_scene(client, err.value.extra["sceneId"])["scene"]

    # The same scene with an account that has the licence: the design is fetched, though the scene says it is unavailable.
    _use(subscriber)
    assert scene["items"][1]["unavailable"]["code"] == "NOT_ENTITLED"
    done = scene_director.export_scene_bundle(subscriber, {"scene": scene, "target": "godot"})
    manifest = json.loads(Path(done["manifestPath"]).read_text(encoding="utf-8"))
    assert [item["originPreset"] if "originPreset" in item else None for item in manifest["vfxItems"]] == [None, "vfx.plan_rain"]


def test_a_sealed_effect_is_opened_from_the_scene_and_a_preview_from_the_store(subscriber, designs, monkeypatch):
    """The scene's own copy of a paid design may have been changed; it is never replaced by the design of the shop."""
    from core_daemon import scenes

    own = deepcopy(designs["plan_rain"]["graph"])
    own["layers"][0]["name"] = "changed by the user"
    item = effect("rain", assetId="vfx.plan_rain", originPreset="vfx.plan_rain", name="Rain", vfx=own)
    with monkeypatch.context() as offline:
        saved = scenes.save_scene(subscriber, name="Yard", scene=whole_scene(items=[item]))["id"]
        preset_store.clear_grants()
        go_offline(offline)
        items = scenes.get_scene(subscriber, saved)["scene"]["items"]
        assert items[0]["vfx"] is None and items[0]["unavailable"]["code"] == "ONLINE_REQUIRED"
        with pytest.raises(Problem) as err:
            scenes.open_effects(items)
        assert err.value.code == "ONLINE_REQUIRED" and "Rain" in str(err.value)
    scenes.open_effects(items)
    assert items[0]["vfx"]["layers"][0]["name"] == "changed by the user" and "unavailable" not in items[0]
    preview = {**item, "previewOnly": True}
    notes = scenes.open_effects([preview])
    assert preview["vfx"] == designs["plan_rain"]["graph"] and "previewOnly" not in preview and "Rain" in notes[0]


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
    assert code(compose, client, "no_such_preset") == "PRESET_NOT_FOUND"


# --------------------------------------------------------------------------------- the checks before publishing
def check(*, layer: dict | None = None, payload: bytes | None = None, thumbnail: bool = True,
          tags: dict[str, list[str] | None] | None = None, **meta) -> None:
    """Runs the checks on a good effect with the given changes."""
    graph = synthetic("shield")["graph"]
    good = vfx_library.meta_of(graph, category="战斗特效", tags=["测试"])
    graph["layers"][0].update(layer or {})
    texts = {"zh-CN": ["测试"], "en": ["test"], **(tags or {})}
    i18n_rows = {locale: {"name": "n", "description": "d", "tags": shown} for locale, shown in texts.items()}
    asset_checks.check_vfx_asset(payload or vfx_library.pack_payload(graph)[0], {**good, **meta}, i18n_rows, thumbnail=thumbnail)


def test_a_complete_effect_passes_the_checks():
    check(tags={"de": ["Test"], "ja": ["テスト"]}, drop=DROP)


@pytest.mark.parametrize("change,message", [
    pytest.param({"layer": {"kind": "sparkle"}}, r"layers\[0\]", id="broken layer"),
    pytest.param({"payload": b'{"hello": 1}'}, "graph: ", id="not a design"),
    pytest.param({"phases": []}, "meta.phases", id="phases differ from the design"),
    pytest.param({"color": "#123456"}, "meta.color", id="color differs from the design"),
    pytest.param({"category": "其他"}, "category must be", id="unknown category"),
    pytest.param({"thumbnail": False}, "thumb.png", id="no thumbnail"),
    pytest.param({"about": "x"}, "exactly", id="unknown meta key"),
    pytest.param({"tags": {"en": None}}, r"i18n\['en'\] needs tags", id="no English tags"),
    pytest.param({"tags": {"zh-CN": None}}, r"i18n\['zh-CN'\] needs tags", id="no Chinese tags"),
    pytest.param({"tags": {"de": ["a", "b"]}}, r"i18n\['de'\].tags must have 1", id="tag count differs"),
    pytest.param({"tags": {"en": ["中文标签"]}}, "must be English", id="Chinese as English tags"),
    pytest.param({"tags": {"zh-CN": ["别的"]}}, "must equal meta.tags", id="Chinese tags differ from meta.tags"),
    pytest.param({"drop": {"badge": "官方上新"}}, "drop", id="incomplete drop"),
    pytest.param({"drop": {**DROP, "extra": "x"}}, "drop", id="unknown drop key"),
    pytest.param({"drop": {**DROP, "version": ""}}, "drop", id="empty drop version"),
    pytest.param({"drop": {**DROP, "author": "x" * 41}}, "drop", id="drop author too long"),
    pytest.param({"drop": "drop"}, "drop", id="drop is not an object"),
])
def test_an_effect_that_is_not_ready_is_refused_by_name(change, message):
    with pytest.raises(ValueError, match=message):
        check(**change)


def content_pack(root: Path, graph: dict) -> Path:
    """A content pack with one free effect; returns the folder of the effect."""
    folder = root / "vfx" / "test_design"
    folder.mkdir(parents=True)
    body, ext = vfx_library.pack_payload(graph)
    (folder / f"payload.{ext}").write_bytes(body)
    doc = {"slug": "test_design", "family": "vfx", "tier": "free", "price": 0, "planFree": False,
           "i18n": {"zh-CN": {"name": "测试", "description": "测试用", "tags": ["测试"]},
                    "en": {"name": "Test", "description": "for tests", "tags": ["test"]}},
           "meta": vfx_library.meta_of(graph, category="战斗特效", tags=["测试"])}
    (folder / "meta.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    Image.new("RGB", (64, 64), (30, 60, 90)).save(folder / "thumb.png")
    (root / "pack.json").write_text(json.dumps({"version": 1, "families": ["vfx"]}), encoding="utf-8")
    return folder


def test_the_seed_script_takes_only_what_passes_the_checks(tmp_path):
    folder = content_pack(tmp_path / "plain", synthetic("shield")["graph"])
    _, (item,) = seed_cloud_assets.load_pack(tmp_path / "plain")
    assert item["payloadName"] == "test_design.json" and item["meta"]["phases"] == [{"id": "hold", "frames": 90, "loop": True}]
    content_pack(tmp_path / "pictures", textured()["graph"])
    _, (item,) = seed_cloud_assets.load_pack(tmp_path / "pictures")
    assert item["payloadName"] == "test_design.zip"
    (folder / "thumb.png").unlink()
    with pytest.raises(seed_cloud_assets.PackError, match="thumb.png"):
        seed_cloud_assets.load_pack(tmp_path / "plain")


def test_the_console_upload_publishes_only_what_passes_the_checks(vfx_cloud, tmp_path):
    folder = content_pack(tmp_path, synthetic("shield")["graph"])
    _, (item,) = seed_cloud_assets.load_pack(tmp_path)
    body = (folder / "payload.json").read_bytes()

    def upload(slug: str, payload: bytes = body, **change) -> tuple[int, dict]:
        packed = seed_cloud_assets.package({**item, "slug": slug, **change}, payload)
        res = vfx_cloud.client.post("/ops/assets/upload", params={"filename": "refused.zip"}, content=packed,
                                    headers={**vfx_cloud.ops, "Content-Type": "application/zip"})
        shown = vfx_cloud.client.get(f"/ops/assets/vfx.{slug}", headers=vfx_cloud.ops)
        assert shown.status_code == 404 or shown.json()["asset"]["status"] != "published", slug
        return res.status_code, res.json()

    status, reply = upload("not_json", b"\x89PNG.....", payloadName="not_json.png")
    assert (status, reply["code"]) == (422, "BAD_PAYLOAD")
    for slug, change, message in (("wrong_meta", {"meta": {**item["meta"], "color": "#123456"}}, "meta.color"),
                                  ("no_thumb", {"thumbPath": None}, "thumb.png")):
        status, reply = upload(slug, **change)
        assert (status, reply["code"]) == (422, "BAD_ASSET") and message in reply["detail"], (slug, reply)


def test_a_console_draft_without_metadata_is_checked_as_far_as_it_goes(vfx_cloud):
    def post(route: str, **body):
        return vfx_cloud.client.post("/ops/assets" + route, headers=vfx_cloud.ops, **body)

    post("", json={"family": "vfx", "slug": "draft_only"})
    graph = synthetic("shield")["graph"]
    saved = post("/vfx.draft_only/versions", params={"filename": "d.json"}, content=vfx_library.pack_payload(graph)[0])
    assert saved.status_code == 200, saved.text
    published = post("/vfx.draft_only/publish", json={})
    assert published.status_code == 422 and published.json()["code"] == "BAD_ASSET"
    graph["layers"][0]["kind"] = "sparkle"
    refused = post("/vfx.draft_only/versions", params={"filename": "d.json"}, content=json.dumps(graph))
    assert refused.status_code == 422 and "layers[0].kind" in refused.json()["detail"]


def test_an_effect_can_be_an_official_drop(vfx_cloud, client):
    """The optional `drop` block in the metadata is what lists an effect among the official drops."""
    seed_vfx_preset(vfx_cloud, "dropped_effect", synthetic("shield")["graph"], tier="credits", price=12, drop=DROP)
    preset_store.invalidate_catalog()
    listed = rows()
    assert listed["dropped_effect"]["drop"] == DROP and listed["free_shield"]["drop"] is None
