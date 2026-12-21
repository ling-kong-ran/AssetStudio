"""A volume layer can be valid in a design and still never draw: a burst smoke whose
opacity curve ends before the hit. The design check reports it as not seen, and the
exports draw nothing for it, like the workshop (no fallback quads)."""

import copy

from vfx_designs import form
from core_daemon import vfx_native, vfx_raster, vfx_volume


def _portal_with_smoke(keys):
    blast = form("explosion", "shockwave")
    smoke = copy.deepcopy(next(l for l in blast["graph"]["layers"] if l["motion"] == "billow" and l["shape"] == "mist"))
    item = form("portal", "portal")
    graph = item["graph"]
    graph["design"].update(frames=179, event=70)
    ident = f"form{len(graph['layers'])}"
    smoke["id"] = smoke["nodes"][0]["id"] = ident
    smoke["nodes"][0]["keys"] = keys
    graph["layers"].append(smoke)
    return item, ident


def test_smoke_that_ends_before_the_hit_is_reported_and_not_exported():
    # The explosion's opacity curve (60 frames) ends before the portal's hit (frame 70).
    item, ident = _portal_with_smoke({"opacity": [{"frame": 0, "value": 0.0}, {"frame": 8, "value": 0.83},
                                                  {"frame": 53, "value": 0.58}, {"frame": 60, "value": 0.0}]})
    assert vfx_volume.silent(item["graph"]) == [ident]
    assert ident in vfx_raster.review(item["graph"])["missing"]
    data = vfx_native.scene(item, "godot")
    assert ident not in [l["id"] for l in data["layers"]] and not data.get("volumes")


def test_smoke_visible_after_the_hit_is_drawn():
    item, ident = _portal_with_smoke({})
    assert vfx_volume.silent(item["graph"]) == []
    assert [v["id"] for v in vfx_native.scene(item, "godot")["volumes"]] == [ident]
