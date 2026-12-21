"""Gas volumes beyond rise and blast are cloud presets of the family vfx_volume (docs/PRESET_DELIVERY.md): the merged
list, what each state says, the layer check, the export that refuses what it cannot load, the routes the workshop
uses, the seed script's payload check and the bake option that writes a content pack asset. Runs against a real
cloud over HTTP seeded from a tiny synthetic pack built here (no content pack, no network beyond loopback)."""
from __future__ import annotations

import asyncio
import copy
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cloud_fixture import _serve, closed_url, make_cloud, preset_account
from vfx_designs import synthetic
from core_daemon import api, cloud_client, preset_store, vfx_design, vfx_native, vfx_volume, vfx_volume_bake
from core_daemon.store import Problem, Store
from test_vfx_volume_library import dump

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import seed_cloud_assets  # noqa: E402

FLAME = dict(size=[8, 8, 8], frames=4, fps=12, burst=False, fire=True, smoke=[0.5, 0.5, 0.5])
PUFF = dict(size=[8, 6, 8], frames=3, fps=16.0, burst=True, fire=False, smoke=[1.5, 1.4, 1.2])
TEXT = {
    "test_flame": {"zh-CN": ("测试火焰", "测试用的循环火焰"), "en": ("Test flame", "a looping test flame")},
    "test_puff": {"zh-CN": ("测试烟团", "测试用的单次烟团"), "en": ("Test puff", "a one-shot test puff")},
}


def atlas(entry: dict, *, cut: bool = False) -> bytes:
    """A volume PNG for `entry`: a small blob in the middle of the box, or gas filling the box (cut by every wall)."""
    x, y, z = entry["size"]
    grid = np.zeros((entry["frames"], y, z, x, 3), "u1")
    if cut:
        grid[..., :2] = 200
    else:
        grid[:, y // 4:y // 2, z // 2 - 1:z // 2 + 1, x // 2 - 1:x // 2 + 1, :2] = 200
    out = io.BytesIO()
    Image.fromarray(grid.reshape(entry["frames"] * y, z * x, 3)).save(out, "PNG")
    return out.getvalue()


def write_asset(pack: Path, slug: str, entry: dict, png: bytes, *, meta: dict | None = None, text: dict | None = None,
                thumb: bool = True) -> Path:
    folder = pack / "vfx_volume" / slug
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "payload.png").write_bytes(png)
    if thumb:
        try:
            small = vfx_volume_bake.thumbnail(entry, png)
        except (ValueError, OSError):  # a payload that does not fit its meta is the point of some tests
            small = b"x"
        (folder / "thumb.png").write_bytes(small)
    names = TEXT.get(slug, {"zh-CN": ("名", "述"), "en": ("Name", "About")})
    doc = dict(slug=slug, family="vfx_volume", tier="free", price=0, planFree=False, keywords=[],
               i18n={loc: dict(name=n, description=d) for loc, (n, d) in (text or names).items()},
               meta=entry if meta is None else meta)
    (folder / "meta.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def pack(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("volume_pack")
    (path / "pack.json").write_text(json.dumps({"version": 1, "families": ["vfx_volume"]}), encoding="utf-8")
    write_asset(path, "test_flame", FLAME, atlas(FLAME))
    write_asset(path, "test_puff", PUFF, atlas(PUFF), thumb=False)  # the seed script makes this thumbnail
    return path


@pytest.fixture(scope="module")
def volume_cloud(tmp_path_factory, pack):
    patch = pytest.MonkeyPatch()
    made = make_cloud(tmp_path_factory.mktemp("volume_cloud"), patch)
    stop = _serve(made)
    report = seed_cloud_assets.seed(made.client, made.ops["X-Ops-Token"], pack, log=lambda _m: None)
    assert report["uploaded"] == 2 and report["thumbnails"] == 2
    try:
        yield made
    finally:
        stop()
        patch.undo()


def _use(store: Store, **options) -> None:
    preset_store.configure(**{"store": store, "root": None, "client": None, "cache_limit": None, "pinned": True, **options})


@pytest.fixture
def client(volume_cloud, tmp_path, monkeypatch) -> Store:
    """A client store signed in as a fresh free account, preset_store using it."""
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", volume_cloud.url)
    store = Store(tmp_path / "client")
    preset_account(volume_cloud, store)
    _use(store)
    yield store
    preset_store.configure(store=None, root=None, client=None, cache_limit=None, pinned=False)


@pytest.fixture
def stranger(tmp_path, monkeypatch) -> Store:
    """An installation that was never signed in (and cannot reach any cloud)."""
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", closed_url())
    store = Store(tmp_path / "stranger")
    _use(store)
    yield store
    preset_store.configure(store=None, root=None, client=None, cache_limit=None, pinned=False)


def states() -> dict[str, str]:
    return {row["name"]: row["state"] for row in vfx_volume.library()}


def go_offline(monkeypatch) -> None:
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", closed_url())
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    preset_store.configure(client=None)  # resets the online state and the catalogue timers


def code(fn, *args) -> str | None:
    with pytest.raises(Problem) as err:
        fn(*args)
    return err.value.code


def design(volume: str | None = None) -> dict:
    """A looping campfire design; every layer drawn as a volume names `volume` when given."""
    item = synthetic("campfire")
    graph = copy.deepcopy(item["graph"])
    for layer in graph["layers"]:
        if volume and vfx_volume.volume_layer(layer):
            layer["volume"] = volume
    return {**item, "graph": graph}


def package_files(item: dict, engine: str = "godot") -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(vfx_native.package(item, engine))) as zipped:
        return {n.partition("/")[2] or n: zipped.read(n) for n in zipped.namelist()}


# ------------------------------------------------------------------------------------------------ the merged list
def test_without_an_account_only_the_basic_volumes_exist(stranger):
    rows = vfx_volume.library()
    assert [(r["name"], r["bundled"], r["state"]) for r in rows] == [("rise", True, "available"), ("blast", True, "available")]
    assert set(vfx_volume.manifest()) == {"rise", "blast"}
    assert rows[0]["i18n"]["en"]["name"] and rows[1]["i18n"]["zh-CN"]["description"]
    # A name nobody has heard of, with no account to ask: the store's login error, not "unknown".
    assert code(vfx_volume.require, ["test_flame"]) == "AUTH_REQUIRED"


def test_signed_in_list_merges_bundled_and_delivered(client):
    rows = vfx_volume.library()
    assert [r["name"] for r in rows] == ["rise", "blast", "test_flame", "test_puff"]
    assert [r["bundled"] for r in rows] == [True, True, False, False]
    assert {r["state"] for r in rows} == {"available"}
    flame = rows[2]
    assert flame["entry"] == {"file": "test_flame.png", **FLAME, "asset": "vfx_volume.test_flame"}
    assert flame["i18n"]["en"] == {"name": "Test flame", "description": "a looping test flame"}
    assert flame["i18n"]["zh-CN"]["name"] == "测试火焰"
    assert vfx_volume.manifest()["test_puff"]["burst"] is True
    # Nothing is downloaded by listing.
    assert not list((Path(preset_store._root()) / "blobs").iterdir())


def test_the_ai_tool_text_is_built_from_the_list(client, tmp_path):
    text = vfx_volume.agent_text()
    assert "rise a steadily burning camp fire" in text and "test_flame a looping test flame" in text
    assert text.index("looping:") < text.index("test_flame") < text.index("One-shot:") < text.index("test_puff")
    from core_daemon.mcp_compact import create_compact_mcp

    mcp = create_compact_mcp(Store(tmp_path / "mcp"))
    guide = asyncio.run(mcp.read_resource("assetstudio://guide"))
    guide = guide[0].content if isinstance(guide, list) else str(guide)
    assert "assetstudio-vfx" in guide
    cloud_client.logout(client)
    assert "test_flame a looping test flame (needs sign-in)" in vfx_volume.agent_text()


def test_signed_out_the_known_volumes_need_a_login(client):
    vfx_volume.manifest()  # the catalogue is fetched
    cloud_client.logout(client)
    assert states() == {"rise": "available", "blast": "available", "test_flame": "login", "test_puff": "login"}
    # The installation still knows what they are, so a design that names one stays valid; only export is refused.
    assert vfx_volume.manifest()["test_flame"]["fire"] is True
    assert code(vfx_volume.require, ["test_flame"]) == "AUTH_REQUIRED"
    vfx_volume.require(["rise", "blast"])


def test_offline_downloaded_volumes_work_and_the_others_say_so(client, monkeypatch):
    assert vfx_volume.gas_png("test_flame") == atlas(FLAME)
    go_offline(monkeypatch)
    assert states() == {"rise": "available", "blast": "available", "test_flame": "available", "test_puff": "offline"}
    assert vfx_volume.gas_png("test_flame") == atlas(FLAME)
    refused = pytest.raises(Problem, vfx_volume.gas_png, "test_puff").value
    assert (refused.code, refused.extra["volume"], refused.extra["assetId"]) == ("OFFLINE_NOT_CACHED", "test_puff", "vfx_volume.test_puff")
    vfx_volume.require(["test_flame"])
    assert code(vfx_volume.require, ["test_puff"]) == "OFFLINE_NOT_CACHED"


def test_an_expired_licence_is_its_own_state(client):
    from core_daemon import commercial

    vfx_volume.manifest()
    state = commercial._read_state(client)
    state["licence"] = None
    commercial._write_state(client, state)
    assert states()["test_flame"] == "licence"
    assert code(vfx_volume.require, ["test_flame"]) == "LICENCE_EXPIRED"


# --------------------------------------------------------------------------------------------- bytes in memory only
def test_delivered_bytes_are_the_payload_and_never_on_disk(client):
    png = atlas(FLAME)
    assert vfx_volume.gas_png("test_flame") == png
    strips = vfx_volume.gas_frames("test_flame")
    assert len(strips) == FLAME["frames"]
    with Image.open(io.BytesIO(strips[0])) as strip:
        assert strip.size == (64, 8)
    for path in Path(client.root).rglob("*"):
        if path.is_file():
            assert png[:2048] not in path.read_bytes(), path
    assert vfx_volume.gas_png("rise") == (vfx_volume.ROOT / "rise.png").read_bytes()


# ---------------------------------------------------------------------------------------------------- layer check
def test_layer_check_knows_delivered_volumes(client):
    base = dict(shape="flame", motion="burn", layout="center", visible=True)
    vfx_volume.check_layer({**base, "volume": "test_flame"})
    with pytest.raises(ValueError, match="单次"):
        vfx_volume.check_layer({**base, "volume": "test_puff"})
    with pytest.raises(ValueError, match="火焰数据"):
        vfx_volume.check_layer(dict(shape="flame", motion="billow", layout="center", volume="test_puff"))
    with pytest.raises(ValueError, match="未知体积"):
        vfx_volume.check_layer({**base, "volume": "no_such_volume"})
    with pytest.raises(ValueError, match="未知体积"):
        vfx_volume.check_layer({**base, "volume": 3})
    # The same design validates through the design check, volume name and all.
    graph = design("test_flame")["graph"]
    vfx_design.validate(graph)


def test_layer_check_signed_out(client, stranger):
    layer = dict(shape="flame", motion="burn", layout="center", volume="test_flame")
    assert code(vfx_volume.check_layer, layer) == "AUTH_REQUIRED"  # never saw the catalogue: cannot tell


def test_layer_check_signed_out_with_a_remembered_catalogue(client):
    vfx_volume.manifest()
    cloud_client.logout(client)
    vfx_volume.check_layer(dict(shape="flame", motion="burn", layout="center", volume="test_flame"))
    with pytest.raises(ValueError, match="单次"):
        vfx_volume.check_layer(dict(shape="flame", motion="burn", layout="center", volume="test_puff"))


# --------------------------------------------------------------------------------------------------------- export
def test_export_carries_a_delivered_volume(client):
    item = design("test_flame")
    pack = package_files(item)
    assert pack["volume_test_flame.png"] == atlas(FLAME)
    assert 'gas = {"test_flame": ExtResource("volume_test_flame")}' in pack["Effect.tscn"].decode()
    tracks = vfx_volume.tracks(item["graph"], [1, 0.5, 0.2])
    assert {t["gas"] for t in tracks} == {"test_flame"} and all(t["grid"] == [8, 8, 8] and t["gasFrames"] == 4 for t in tracks)
    assert all(t["smoke"] == [0.5, 0.5, 0.5] for t in tracks)
    unreal = package_files(item, "unreal")
    assert len([n for n in unreal if "/Volume/test_flame_" in n or n.startswith("Volume/test_flame_")]) == 4


def test_export_is_refused_when_the_volume_cannot_be_loaded(client, monkeypatch):
    item = design("test_flame")
    package_files(item)
    # Signed out: auth required, naming the volume (the same code the preset store raises).
    vfx_volume.manifest()
    cloud_client.logout(client)
    with pytest.raises(Problem) as err:
        vfx_native.package(item, "godot")
    assert (err.value.status, err.value.code, err.value.extra["volume"]) == (401, "AUTH_REQUIRED", "test_flame")
    assert "test_flame" in str(err.value)
    assert code(vfx_volume.tracks, item["graph"], [1, 1, 1]) == "AUTH_REQUIRED"
    # The basic volumes still export without any account.
    assert package_files(design())["volume_rise.png"] == (vfx_volume.ROOT / "rise.png").read_bytes()


def test_export_is_refused_offline_for_a_volume_that_was_never_downloaded(client, monkeypatch):
    item = design("test_flame")
    vfx_volume.manifest()
    go_offline(monkeypatch)
    err = pytest.raises(Problem, vfx_native.package, item, "godot").value
    assert (err.status, err.code, err.extra["volume"]) == (503, "OFFLINE_NOT_CACHED", "test_flame")


def test_export_works_offline_once_the_volume_is_downloaded(client, monkeypatch):
    item = design("test_flame")
    package_files(item)
    go_offline(monkeypatch)
    assert package_files(item)["volume_test_flame.png"] == atlas(FLAME)


# --------------------------------------------------------------------------------------------------------- routes
def _app(store: Store) -> TestClient:
    app = api.create_app(store, "local-token-0123456789abcdef0123")
    return TestClient(app, headers={"Authorization": "Bearer local-token-0123456789abcdef0123"})


def test_routes_for_the_workshop(client, tmp_path):
    web = _app(client)
    body = web.get("/production/vfx/volumes").json()["volumes"]
    assert [(v["name"], v["state"]) for v in body] == [("rise", "available"), ("blast", "available"),
                                                        ("test_flame", "available"), ("test_puff", "available")]
    assert body[0]["entry"]["file"] == "rise.png" and body[2]["entry"]["size"] == [8, 8, 8]
    res = web.get("/production/vfx/volumes/test_flame/png")
    assert res.status_code == 200 and res.content == atlas(FLAME)
    assert res.headers["content-type"] == "image/png" and res.headers["cache-control"] == "no-store"
    # Bundled volumes are static files, unknown names are not found.
    assert web.get("/production/vfx/volumes/rise/png").status_code == 404
    assert web.get("/production/vfx/volumes/no_such_volume/png").json()["code"] == "PRESET_NOT_FOUND"
    cloud_client.logout(client)
    denied = web.get("/production/vfx/volumes/test_flame/png")
    assert (denied.status_code, denied.json()["code"]) == (401, "AUTH_REQUIRED")
    assert {v["name"]: v["state"] for v in web.get("/production/vfx/volumes").json()["volumes"]}["test_flame"] == "login"


# ------------------------------------------------------------------------------------------------- the seed check
def one(tmp_path: Path, slug: str = "test_flame", **kw) -> Path:
    pack = tmp_path / "p"
    pack.mkdir(exist_ok=True)
    (pack / "pack.json").write_text(json.dumps({"version": 1, "families": ["vfx_volume"]}), encoding="utf-8")
    entry = kw.pop("entry", FLAME)
    write_asset(pack, slug, entry, kw.pop("png", atlas(entry)), **kw)
    return pack


def test_seed_check_accepts_a_good_volume(tmp_path):
    declared, items = seed_cloud_assets.load_pack(one(tmp_path))
    assert declared == ["vfx_volume"] and items[0]["meta"] == FLAME


@pytest.mark.parametrize(
    "case,message",
    [
        (dict(png=atlas({**FLAME, "frames": 3})), "体积图片需要是"),  # one frame short
        (dict(png=atlas({**FLAME, "size": [8, 8, 4]})), "体积图片需要是"),  # width is size[0]*size[2]
        (dict(png=b"not a png"), "无法读取"),
        (dict(png=atlas(FLAME, cut=True)), "cut by its box"),
        (dict(slug="rise"), "basic volume"),
        (dict(meta={k: v for k, v in FLAME.items() if k != "fire"}), "needs exactly"),
        (dict(meta={**FLAME, "about": "extra"}), "needs exactly"),
        (dict(meta={**FLAME, "smoke": [1, 1, 9]}), "体积清单条目无效"),
        (dict(meta={**FLAME, "size": [8, 8.0, 8]}), "体积清单条目无效"),
        (dict(slug="Bad-Name"), "体积名称无效"),
        (dict(text={"zh-CN": ("名", "述")}), "i18n['en']"),
        (dict(text={"zh-CN": ("名", ""), "en": ("Name", "About")}), "i18n['zh-CN']"),
    ],
)
def test_seed_check_refuses(tmp_path, case, message):
    pack = one(tmp_path, **case)
    with pytest.raises(seed_cloud_assets.PackError, match=re.escape(message)):
        seed_cloud_assets.load_pack(pack)


def test_seed_into_a_data_directory_and_thumbnails(tmp_path, pack):
    report = seed_cloud_assets.seed_data_dir(tmp_path / "cloud", pack, log=lambda _m: None)
    assert report["uploaded"] == 2 and report["thumbnails"] == 2
    again = seed_cloud_assets.seed_data_dir(tmp_path / "cloud", pack, log=lambda _m: None)
    assert again["uploaded"] == 0 and again["unchanged"] == 2
    thumb = vfx_volume_bake.thumbnail(PUFF, atlas(PUFF))
    with Image.open(io.BytesIO(thumb)) as image:
        assert image.height == 128 and image.width == round(8 * 128 / 6)


def test_the_cloud_refuses_a_volume_payload_that_is_not_a_png(volume_cloud, tmp_path):
    pack = one(tmp_path, slug="not_png", png=b"GIF89a....", thumb=False)
    # The seed script's own check refuses it first.
    with pytest.raises(seed_cloud_assets.PackError):
        seed_cloud_assets.load_pack(pack)
    # Straight through the upload route (the operator page), the cloud's own check says no.
    item = dict(family="vfx_volume", slug="not_png", tier="free", price=0, planFree=False, meta=FLAME,
                i18n={"en": {"name": "n", "description": "d"}}, keywords=[], payloadName="not_png.png")
    res = volume_cloud.client.post("/ops/assets/upload", params={"filename": "not_png.zip"},
                                   content=seed_cloud_assets.package(item, b"GIF89a...."),
                                   headers={**volume_cloud.ops, "Content-Type": "application/zip"})
    assert res.status_code == 422 and res.json()["code"] == "BAD_PAYLOAD"


# ------------------------------------------------------------------------------------------------------- the bake
def test_bake_writes_a_content_pack_asset(tmp_path):
    entry, _ = vfx_volume_bake.write(dump(tmp_path / "d", shape=(32, 40, 32)), tmp_path / "x" / "blob.png", crop=False)
    png = (tmp_path / "x" / "blob.png").read_bytes()
    pack = tmp_path / "pack"
    (pack / "vfx_volume").mkdir(parents=True)
    (pack / "pack.json").write_text(json.dumps({"version": 1, "families": ["vfx_volume"]}), encoding="utf-8")
    text = {"zh-CN": {"name": "团", "description": "一团"}, "en": {"name": "Blob", "description": "a blob"}}
    folder = vfx_volume_bake.write_pack_asset(pack, "blob", png, entry["blob"], text)
    assert sorted(p.name for p in folder.iterdir()) == ["meta.json", "payload.png", "thumb.png"]
    doc = json.loads((folder / "meta.json").read_text("utf8"))
    assert (doc["family"], doc["tier"], doc["price"]) == ("vfx_volume", "free", 0)
    assert doc["meta"] == {k: v for k, v in entry["blob"].items() if k != "file"}
    assert seed_cloud_assets.load_pack(pack)[1][0]["slug"] == "blob"
    with pytest.raises(ValueError):
        vfx_volume_bake.write_pack_asset(pack, "blob", png, entry["blob"], {"zh-CN": text["zh-CN"]})


def run_bake(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "bake_vfx_volume.py"), *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)


def test_bake_cli_pack_option(tmp_path):
    folder, pack = dump(tmp_path / "d", shape=(32, 40, 32)), tmp_path / "pack"
    texts = ["--title-zh", "团", "--title-en", "Blob", "--about-zh", "一团", "--about-en", "a blob"]
    done = run_bake(folder, "blob.png", "--no-crop", "--pack", pack, *texts)
    assert done.returncode == 0, done.stderr
    assert (pack / "vfx_volume" / "blob" / "payload.png").is_file()
    assert not (tmp_path / "blob.png").exists() and not (ROOT / "blob.png").exists()
    # The texts are required with --pack.
    assert run_bake(folder, "blob.png", "--pack", pack).returncode == 2
    # A volume whose box cuts the gas is refused and nothing is written.
    full = dump(tmp_path / "full", shape=(32, 40, 32))
    for frame in range(8):
        for name in ("density", "temperature", "flame"):
            np.ones(32 * 40 * 32, "<f4").tofile(full / f"{name}_{frame:04d}.f32")
    refused = run_bake(full, "cut.png", "--no-crop", "--pack", pack, *texts)
    assert refused.returncode != 0 and not (pack / "vfx_volume" / "cut").exists()
