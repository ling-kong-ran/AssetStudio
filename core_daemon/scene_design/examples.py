"""Materialize a bundled production into independent, editable library projects."""
import json
from typing import Any

from .. import model_library, scenes, ui_vector
from ..i18n import current_locale, tr
from ..presets import store as preset_store
from ..sound_design import make
from ..store import Problem, Store


def own_fields(entry: dict[str, Any]) -> dict[str, Any]:
    return {}


def _source(family: str, ident: str):
    entry = preset_store.bundled(family).get(ident)
    if entry is None:
        raise Problem(404, tr("缺少场景素材 {id}", id=ident))
    text = entry["i18n"].get(current_locale()) or entry["i18n"]["zh-CN"]
    return entry, text


def open_example(store: Store, asset_id: str) -> dict[str, Any]:
    _, title = _source("scene", asset_id)
    scene = json.loads(preset_store.open(asset_id))
    scenes.check_scene(scene)
    sources = {}
    for table, key, family in (("actors", "assetId", "model"), ("ui", "projectId", "ui"), ("audioClips", "audioId", "sfx")):
        for row in scene[table]:
            sources[row[key]] = _source(family, row[key])
    imported = {}
    for key, (entry, words) in sources.items():
        if entry["family"] == "model":
            imported[key] = model_library.generate_builtin_model(store, entry["slug"], name=words["name"])["asset"]["id"]
        elif entry["family"] == "ui":
            doc = json.loads(preset_store.open(key))
            doc.pop("projectId", None)
            imported[key] = ui_vector.save_document(store, {**doc, "name": words["name"]}, make_active=False)["projectId"]
        elif entry["family"] == "sfx":
            imported[key] = make.save(store, json.loads(preset_store.open(key)), {}, name=words["name"],
                                      category=entry["meta"]["category"])[0]
    for actor in scene["actors"]:
        actor["assetId"] = imported[actor["assetId"]]
    for overlay in scene["ui"]:
        overlay["projectId"] = imported[overlay["projectId"]]
    for sound in scene["audioClips"]:
        saved = imported[sound["audioId"]]
        sound.update(audioId=saved["id"], url=saved["url"], durationSec=saved["durationSec"], name=saved["name"])
    return scenes.save_scene(store, name=title["name"], description=title["description"], scene=scene)
