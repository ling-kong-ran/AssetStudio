"""Numpy reference of the effect material (docs/VFX_EFFECT_MATERIAL.md): the same lines as
src/vfxArt/material.ts, bridges/vfx/effect.gd and bridges/vfx/Effect.shader, evaluated on
arrays of surface points. The GLB export bakes per-vertex colours with it; the fitting tool
(tools/vfx_verify/effect_fit.py) fitted the weights with it."""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "public/vfx/art"
TAU = 2 * math.pi


@lru_cache(maxsize=None)
def _field(name):
    img = np.asarray(Image.open(ROOT / f"{name}.png").convert("RGB")).astype(np.float64) / 255
    # three's Texture flips Y on upload: v = 0 is the image bottom row.
    return img[::-1].copy()


class _Fields(dict):
    def __missing__(self, name):
        return _field(name)


FIELDS = _Fields()


def sample_tex(tex, uv):
    h, w, _ = tex.shape
    x = (uv[:, 0] % 1) * w - 0.5
    y = (uv[:, 1] % 1) * h - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]

    def at(i, j):
        return tex[j % h, i % w]

    return (at(x0, y0) * (1 - fx) * (1 - fy) + at(x0 + 1, y0) * fx * (1 - fy)
            + at(x0, y0 + 1) * (1 - fx) * fy + at(x0 + 1, y0 + 1) * fx * fy)


def norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def bell(x):
    return np.exp2(-x * x)


def sat(x):
    return np.clip(x, 0, 1)


def smoothstep(a, b, x):
    t = sat((x - a) / np.where(b - a == 0, 1e-9, b - a))
    return t * t * (3 - 2 * t)


def reflect(i, n):
    return i - 2 * dot(n, i)[:, None] * n


def refract(i, n, eta):
    d = dot(n, i)
    k = 1 - eta * eta * (1 - d * d)
    out = eta * i - (eta * d + np.sqrt(np.maximum(k, 0)))[:, None] * n
    return np.where((k < 0)[:, None], 0, out)


def hit_source(seed):
    return norm(np.stack([-0.45 + 0.19 * np.sin(seed), np.full(len(seed), 0.48), np.full(len(seed), 0.83)], 1))


def deform(P, UV, D, m, st):
    """The vertex displacements of the material (and of the old DISC / PLATES programs)."""
    P = P.copy()
    w1, w2 = m.get("wave1", [0, 0, 0, 0]), m.get("wave2", [0, 0, 0, 0])
    if w1[0] or w2[0]:
        r0 = np.linalg.norm(P[..., :2], axis=-1) * 2
        a0 = TAU * UV[..., 0]
        ph = st["phase"][:, None]
        P[..., 2] += r0 * (w1[0] * np.sin(w1[1] * a0 - w1[2] * r0 + TAU * w1[3] * ph)
                           + w2[0] * np.cos(w2[1] * a0 - w2[2] * r0 + TAU * w2[3] * ph))
    P[..., :2] *= m.get("xyScale", 1)
    imp = m.get("impact", [0, 0, 0])
    if imp[0] or imp[1]:
        src = hit_source(st["seed"])[:, None, :]
        d = np.linalg.norm(D - src, axis=-1) - st["pulse"][:, None] * 2.36
        shock = np.exp2(-49 * d * d) * (1 - smoothstep(0.84, 1, st["pulse"][:, None]))
        release = st["fade"][:, None] * (imp[1] + imp[2] * ((D @ np.array([16.0, 17.0, 19.0])) % 1))
        P += D * (imp[0] * shock + release)[..., None]
    return P


def view_space(s):
    back = norm(s["cam"])
    up0 = np.tile([0, 1, 0.0], (len(back), 1))
    right = norm(np.cross(up0, back))
    up = np.cross(back, right)
    return lambda v: np.stack([dot(v, right), dot(v, up), dot(v, back)], 1)


def common(s, paint):
    to_view = view_space(s)
    eye = s["cam"] - s["pos"]
    V = norm(to_view(eye))
    N_raw = to_view(s["n_obj"])
    N = np.where((dot(N_raw, V) < 0)[:, None], -N_raw, N_raw)
    light = paint + (1 - paint) * 0.55
    deep = paint * (np.array([0.59, 0.46, 0.43]) + (np.array([0.23, 0.32, 1.0]) - np.array([0.59, 0.46, 0.43])) * sat(paint[:, 2:3] * 2))
    return dict(V=V, N=N, N_raw=N_raw, eye=eye, light=light, deep=deep)


def edge_near(det, fw=0.08):
    return np.min(det / fw, axis=1)


FEATURES = ["one", "rim", "rimp", "fr", "fg", "fb", "gr", "gg", "gb", "band", "edge", "bevel",
            "gleam", "spark", "top", "bottom", "ring1", "ring2", "ndl", "thick", "bandf", "ff", "band2",
            "front", "hitFront", "hitWake", "hitFlash", "rand", "rimp2", "facing", "window", "node", "unfade", "near"]


def features(s, c, tex, m):
    """The material's generic features (same lines as src/vfxArt/material.ts) and the
    alpha multiplier of its window and dissolve switches."""
    V, n, pos, st, det, idv, phase = c["V"], c["N"], s["pos"], s["uv"], s["det"], s["idv"], s["phase"]
    nv = np.minimum(np.abs(dot(n, V)), 1.0)
    rim = 1 - nv
    refl = reflect(-V, n)
    ray = refract(-V, n, 0.763)
    r = np.linalg.norm(pos[:, :2], axis=1) * m["radius"]
    ang = np.arctan2(pos[:, 1], pos[:, 0]) / TAU
    if m["map"] == 0:
        base = np.stack([dot(pos, np.array(m["mapU"])), dot(pos, np.array(m["mapV"]))], 1)
    elif m["map"] == 1:
        base = np.stack([st[:, 0] - m["twist"][0] * (1 - r) + m["twist"][1] * np.log(m.get("twistEps", 0.026) + r), 1 - r], 1)
    elif m["map"] == 2:
        base = st.copy()
    else:
        base = refl[:, :2].copy()
    id2 = np.stack([idv, 0.7 * idv], 1) * m["idShift"]
    uv1 = base * np.array(m["scale1"]) + np.outer(phase, m["scroll1"]) + m["parallax1"] * ray[:, :2] + id2 + np.array(m.get("offset1", [0, 0]))
    uv2 = base * np.array(m["scale2"]) + np.outer(phase, m["scroll2"]) - m["parallax2"] * refl[:, :2] + id2 * m["scale2"][0] + np.array(m.get("offset2", [0, 0]))
    f = sample_tex(tex, uv1)
    uv2[:, 0] += m.get("warp2", 0) * (f[:, 2] - 0.5)
    uv2[:, 1] += m.get("warp2y", 0) * (f[:, 2] - 0.5)
    g = sample_tex(tex, uv2)
    height = sat(pos[:, 1])
    bd = np.array(m.get("bandDir", [0, 1, 0]))
    coord = {0: height, 1: ang, 2: base[:, 0], 3: pos @ bd, 4: det @ bd}[m["bandCoord"]]
    band = (0.5 + 0.5 * np.cos(TAU * (coord * m["band"][0] - m["band"][1] * phase + m["band"][3] * idv + m["bandWarp"] * f[:, 0]
                                     + m.get("bandWarpB", 0) * g[:, 2]))) ** m["band"][2]
    b2 = m.get("band2", [0, 0, 1, 0])
    band2 = (0.5 + 0.5 * np.cos(TAU * (coord * b2[0] - b2[1] * phase + b2[3] * idv + m["bandWarp"] * g[:, 0]))) ** b2[2]
    zero = np.zeros(len(pos))
    edge, bevel, node = zero, zero, zero
    if m["edge"] == 1:
        nearest = edge_near(det)
        edge = 1 - smoothstep(0.04, 0.68, nearest)
        bevel = np.exp2(-1.42 * nearest)
    elif m["edge"] == 2:
        edge = 1 - smoothstep(0.03, 0.09, np.minimum(st[:, 0], 1 - st[:, 0]))
        bevel = bell((st[:, 1] - 0.5) * 4)
    elif m["edge"] == 3:
        pixel = 0.02
        to_edge = 1 - st[:, 0]
        edge = 1 - smoothstep(0.009, 0.024 + pixel * 0.64, to_edge)
        bevel = bell((to_edge - 0.115) / (0.019 + 0.39 * pixel))
        node = smoothstep(0.77, 0.97, np.abs(st[:, 1]))
    gleam = bell((dot(refl, np.array(m["gleam"][:3])) - m["gleam"][3]) * m["gleamWidth"])
    spark = np.maximum(0, dot(refl, norm(np.array(m["spark"][:3])))) ** m["spark"][3]
    ndl = dot(n, norm(np.array(m["light"])))
    if m.get("ringSpace", 0) == 1:
        sight = norm(s["cam"] - pos)
        t = -pos[:, 2] / np.where(np.abs(sight[:, 2]) < 1e-3, 1e-3, sight[:, 2])
        rr = np.linalg.norm(pos[:, :2] + t[:, None] * sight[:, :2], axis=1) * m["radius"]
    else:
        rr = r
    rr = rr + m.get("ringWarp", 0) * f[:, 2]
    ring1 = bell((rr - m["rings"][0]) * m["rings"][1])
    ring2 = bell((rr - m["rings"][2]) * m["rings"][3])
    hp = norm(pos) if m.get("hitSpace", 0) == 0 else det
    dist = np.linalg.norm(hp - hit_source(s["seed"]), axis=1) - s["pulse"] * 2.36
    live = 1 - smoothstep(0.82, 1, s["pulse"])
    rand = (det @ np.array([11.7, 21.33, 43.31])) % 1
    wnd = m.get("window", [0, 0, 0, 0])
    win = smoothstep(wnd[0], wnd[1], r) * (1 - smoothstep(wnd[2], wnd[3], r)) if any(wnd) else np.ones(len(pos))
    fc = m.get("facing", [0, 0])
    cols = dict(one=np.ones(len(pos)), rim=rim, rimp=rim ** m["rimPower"], fr=f[:, 0], fg=f[:, 1], fb=f[:, 2],
                gr=g[:, 0], gg=g[:, 1], gb=g[:, 2], band=band, edge=edge, bevel=bevel, gleam=gleam, spark=spark,
                top=height ** 3, bottom=(1 - height) ** 7, ring1=ring1, ring2=ring2, ndl=ndl, thick=nv,
                bandf=band * f[:, 0], ff=f[:, 0] * g[:, 0], band2=band2,
                front=s["front"].astype(float), hitFront=bell(dist * 18) * live, hitWake=bell((dist + m.get("hitWake", [0.09, 4.5])[0]) * m.get("hitWake", [0.09, 4.5])[1]) * live,
                hitFlash=bell(np.hypot(dist, s["pulse"] * 0.87) * 5), rand=rand, rimp2=rim ** m.get("rimPower2", 1),
                facing=bell((nv - fc[0]) * fc[1]), window=win, node=node, unfade=1 - s["fade"], near=s["near"])
    mult = np.ones(len(pos))
    if wnd[3] > 0:
        mult *= win
    dis = m.get("dissolve", [0, 0, 0, 0])
    if dis[0] > 0:
        hy = 0.5 + 0.5 * norm(pos)[:, 1]
        x = np.stack([f[:, 0], hy, rand], 1) @ np.array(m.get("dissolveMix", [0, 0, 0]))
        mult *= smoothstep(s["fade"] * dis[0] - dis[1], s["fade"] * dis[0] + dis[2], x)
    return np.stack([cols[k] for k in FEATURES], 1), mult


def evaluate(phi, w, c, paint, mult):
    """rgb = deep (D.phi + d1 b) + paint (P.phi + p1 b + p2 b^2) + light (L.phi + l1 b + l2 b^2 + l3 b^3),
    a = sat(A.phi + a1 b) x switches, with b = (B.phi)(C.phi)."""
    k = len(FEATURES)
    D, P, L, A, B, C = (w[i * k:(i + 1) * k] for i in range(6))
    p2, l2, l3, d1, p1, l1 = w[6 * k:6 * k + 6]
    a1 = w[6 * k + 6] if len(w) > 6 * k + 6 else 0.0
    b = (phi @ B) * (phi @ C)
    rgb = (c["deep"] * (phi @ D + d1 * b)[:, None] + paint * (phi @ P + p1 * b + p2 * b * b)[:, None]
           + c["light"] * (phi @ L + l1 * b + l2 * b * b + l3 * b * b * b)[:, None])
    return rgb, sat(phi @ A + a1 * b) * mult


@lru_cache(maxsize=None)
def vertex_factors(name, geometry):
    """Per vertex of a pass's (non-indexed) mesh: how much deep, paint and light colour the
    material gives and its coverage, averaged over seven views around the surface normal
    (head-on and tilted 50 degrees six ways) at clock 0 with no hit and no fade. Players
    without custom shaders (GLB) draw these as vertex colours; the view-dependent part
    (rim, highlights, scrolling) is averaged away. Returns an (n, 4) array: deep, paint,
    light (coverage weighted) and coverage."""
    from . import vfx_art

    entry = vfx_art.materials()["passes"][name]
    m = entry["settings"]
    k = len(FEATURES)
    surface = vfx_art.GEOMETRY[geometry]()
    P = np.array(surface.position, dtype=float).reshape(-1, 3, 3)
    UV = np.array(surface.uv, dtype=float).reshape(-1, 3, 2)
    D = np.array(surface.detail, dtype=float).reshape(-1, 3, 3)
    t = len(P)
    clock = dict(phase=np.zeros(t), pulse=np.ones(t), fade=np.zeros(t), seed=np.zeros(t))
    P = deform(P, UV, D, m, clock)
    face = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    face = norm(np.where(np.linalg.norm(face, axis=1, keepdims=True) > 1e-12, face, [[0, 0, 1.0]]))
    pos, uv, det = P.reshape(-1, 3), UV.reshape(-1, 2), D.reshape(-1, 3)
    n = len(pos)
    normal = np.repeat(face, 3, axis=0)
    if m.get("smooth"):
        normal = norm(pos * np.array(m["smooth"]))
    # A tangent frame per vertex for the tilted views.
    helper = np.where(np.abs(normal[:, 1:2]) < 0.9, [[0, 1.0, 0]], [[1.0, 0, 0]])
    u = norm(np.cross(helper, normal))
    v = np.cross(normal, u)
    views = [normal] + [norm(normal * math.cos(0.87) + math.sin(0.87) * (u * math.cos(a) + v * math.sin(a)))
                        for a in np.arange(6) * TAU / 6]
    tex = FIELDS[entry["field"]]
    regions = det[:, 0].round().astype(int) if m.get("regions") else np.zeros(n, int)
    total = np.zeros((n, 4))
    for d in views:
        s = dict(pos=pos, uv=uv, det=det, n_obj=normal, cam=pos + d * 4.0, front=np.ones(n, bool),
                 phase=np.zeros(n), pulse=np.ones(n), fade=np.zeros(n), seed=np.zeros(n),
                 idv=np.full(n, 0.5), near=np.full(n, 0.5))
        c = common(s, np.ones((n, 3)))
        phi, mult = features(s, c, tex, m)
        for region, w in entry["regions"].items():
            w = np.array(w)
            sel = regions == int(region)
            if not sel.any():
                continue
            f = phi[sel]
            Dw, Pw, Lw, Aw, Bw, Cw = (f @ w[i * k:(i + 1) * k] for i in range(6))
            p2, l2, l3, d1, p1, l1 = w[6 * k:6 * k + 6]
            a1 = w[6 * k + 6] if len(w) > 6 * k + 6 else 0.0
            b = Bw * Cw
            a = sat(Aw + a1 * b) * mult[sel]
            total[sel, 0] += a * (Dw + d1 * b)
            total[sel, 1] += a * (Pw + p1 * b + p2 * b * b)
            total[sel, 2] += a * (Lw + l1 * b + l2 * b * b + l3 * b * b * b)
            total[sel, 3] += a
    coverage = total[:, 3:4]
    out = np.concatenate([total[:, :3] / np.maximum(coverage, 1e-6), coverage / len(views)], 1)
    # Vertices sit on edges and corners, where thin lines and nodes are brightest (shield
    # plates): keep the pattern but match the coverage measured over the whole surface.
    area = entry.get("standard", {}).get("alpha")
    mean = float(out[:, 3].mean())
    if area is not None and mean > 1e-6:
        out[:, 3] = np.clip(out[:, 3] * min(1.0, area / mean), 0, 1)
    return out


@lru_cache(maxsize=None)
def plane_factors(name, size=128):
    """vertex_factors for a flat pass on the unit plane (frost, ground), on a size x size
    grid over its uv square instead of per vertex: row r is v = (r + 0.5) / size, the glTF
    image order for the plane's uv."""
    from . import vfx_art

    entry = vfx_art.materials()["passes"][name]
    m = entry["settings"]
    k = len(FEATURES)
    g = (np.arange(size) + 0.5) / size
    uu, vv = np.meshgrid(g, g)
    uv = np.stack([uu.ravel(), vv.ravel()], 1)
    n = len(uv)
    pos = np.stack([uv[:, 0] - 0.5, uv[:, 1] - 0.5, np.zeros(n)], 1)
    normal = np.tile([0, 0, 1.0], (n, 1))
    views = [normal] + [norm(normal * math.cos(0.87) + math.sin(0.87) * np.array([[math.cos(a), math.sin(a), 0]]))
                        for a in np.arange(6) * TAU / 6]
    tex = FIELDS[entry["field"]]
    w = np.array(entry["regions"]["0"])
    total = np.zeros((n, 4))
    for d in views:
        s = dict(pos=pos, uv=uv, det=np.zeros((n, 3)), n_obj=normal, cam=pos + d * 4.0, front=np.ones(n, bool),
                 phase=np.zeros(n), pulse=np.ones(n), fade=np.zeros(n), seed=np.zeros(n),
                 idv=np.full(n, 0.5), near=np.full(n, 0.5))
        phi, mult = features(s, common(s, np.ones((n, 3))), tex, m)
        Dw, Pw, Lw, Aw, Bw, Cw = (phi @ w[i * k:(i + 1) * k] for i in range(6))
        p2, l2, l3, d1, p1, l1 = w[6 * k:6 * k + 6]
        a1 = w[6 * k + 6] if len(w) > 6 * k + 6 else 0.0
        b = Bw * Cw
        a = sat(Aw + a1 * b) * mult
        total += np.stack([a * (Dw + d1 * b), a * (Pw + p1 * b + p2 * b * b),
                           a * (Lw + l1 * b + l2 * b * b + l3 * b * b * b), a], 1)
    coverage = total[:, 3:4]
    out = np.concatenate([total[:, :3] / np.maximum(coverage, 1e-6), coverage / len(views)], 1)
    return out.reshape(size, size, 4)


BLOCKS = ("deep", "paint", "light", "alpha", "patternB", "patternC")
SCALARS = ("p2", "l2", "l3", "d1", "p1", "l1", "a1")


def named_weights(region):
    """One region's weight list from named entries, for writing a look by hand
    (docs/VFX_EFFECT_MATERIAL.md, "Making a new look"):
    {"paint": {"one": 0.3, "fr": 0.6}, "alpha": {"rimp": 0.8}, "p1": 0.4, ...}. Blocks are
    deep, paint, light, alpha and the two factors of the product b (patternB, patternC);
    features not named weigh zero."""
    unknown = set(region) - set(BLOCKS) - set(SCALARS)
    if unknown:
        raise ValueError(f"unknown weight blocks {sorted(unknown)}")
    out = []
    for block in BLOCKS:
        named = region.get(block, {})
        bad = set(named) - set(FEATURES)
        if bad:
            raise ValueError(f"unknown features {sorted(bad)} in {block}")
        out += [float(named.get(f, 0.0)) for f in FEATURES]
    return out + [float(region.get(s, 0.0)) for s in SCALARS]
