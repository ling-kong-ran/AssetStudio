"""Small, self-contained mesh with a material and a one-second location animation."""
import json
import struct


def sample_glb():
    vertices = struct.pack("<9f",-0.5,0,0, 0.5,0,0, 0,1,0)
    times = struct.pack("<2f",0,1)
    translations = struct.pack("<6f",0,0,0, 0.25,0,0)
    data = vertices + times + translations
    scene = {
        "asset":{"version":"2.0","generator":"AssetStudio integration fixture"},
        "scenes":[{"nodes":[0]}],"scene":0,"nodes":[{"name":"Signal","mesh":0}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
        "materials":[{"name":"Jade","pbrMetallicRoughness":{"baseColorFactor":[0.1,0.8,0.5,1]}}],
        "animations":[{"name":"signal-rise","channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}],
                       "samplers":[{"input":1,"output":2}]}],
        "buffers":[{"byteLength":len(data)}],
        "bufferViews":[{"buffer":0,"byteLength":36,"byteOffset":0},{"buffer":0,"byteLength":8,"byteOffset":36},
                       {"buffer":0,"byteLength":24,"byteOffset":44}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-0.5,0,0],"max":[0.5,1,0]},
                     {"bufferView":1,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]},
                     {"bufferView":2,"componentType":5126,"count":2,"type":"VEC3"}],
    }
    raw = json.dumps(scene, separators=(",",":")).encode()
    raw += b" " * (-len(raw) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28+len(raw)+len(data),len(raw),b"JSON")
            + raw + struct.pack("<I4s",len(data),b"BIN\0")+data)


def _split_glb(data: bytes) -> tuple[dict, bytes]:
    assert len(data) >= 20 and data[:4] == b"glTF", "not a valid GLB"
    version, total_len, chunk_len, chunk_type = struct.unpack("<III4s", data[4:20])
    assert version == 2 and chunk_type == b"JSON" and 20 + chunk_len <= total_len <= len(data)
    doc = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    assert isinstance(doc, dict)
    return doc, data[20 + chunk_len : total_len]


def assert_glb_matches_except_licence(
    exported: bytes,
    source: bytes,
    expected_licence: str,
    expected_licence_until: str | None = None,
) -> None:
    """Assert `exported` is identical to `source` except for `asset.extras.assetstudio` licence fields,
    and that `source` itself carries no licence mark."""
    exp_doc, exp_tail = _split_glb(exported)
    src_doc, src_tail = _split_glb(source)

    src_asset = src_doc.get("asset") or {}
    src_extras = src_asset.get("extras") if isinstance(src_asset.get("extras"), dict) else {}
    src_ns = src_extras.get("assetstudio") if isinstance(src_extras.get("assetstudio"), dict) else {}
    assert "licence" not in src_ns and "licenceUntil" not in src_ns

    exp_extras = (exp_doc.get("asset") or {}).get("extras")
    assert isinstance(exp_extras, dict) and isinstance(exp_extras.get("assetstudio"), dict)
    exp_ns = exp_extras["assetstudio"]
    assert exp_ns.pop("licence", None) == expected_licence
    assert exp_ns.pop("licenceUntil", None) == expected_licence_until
    if not exp_ns and "assetstudio" not in src_extras:
        exp_extras.pop("assetstudio", None)
    if not exp_extras and "extras" not in src_asset:
        exp_doc["asset"].pop("extras", None)

    assert exp_doc == src_doc
    assert exp_tail == src_tail
