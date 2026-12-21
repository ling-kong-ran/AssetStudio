"""Offline per-component comparisons made from the exported mesh and its own generated sheet."""

from __future__ import annotations

from dataclasses import replace
from html import escape

import numpy as np
from PIL import Image

from .delivery_audit import _INPUT_ERRORS
from .i18n import current_locale, tr
from .quality_render import load_scene, orbit_frame, render
from .store import Problem

def _views():
    """View ids to display titles, in the current language (resolved when used, not at import)."""
    return {
        "iso": tr("斜视"),
        "top": tr("俯视"),
        "front": tr("正视"),
        "right": tr("右视"),
        "reverse": tr("背面"),
        "underside": tr("底部"),
    }


_ANGLES = {"iso": (46, 28), "reverse": (-134, 20), "underside": (114, -32)}
_SIZE = 704


def _camera(scene, low, high, view, *, check_overlap=False):
    if view in _ANGLES:
        return orbit_frame(scene, *_ANGLES[view], size=_SIZE, check_overlap=check_overlap)
    return render(scene, low, high, view, "y_horiz", (False, False), size=_SIZE, check_overlap=check_overlap)


def _passes(scene, solid, low, high, view, overlaps=None):
    color = _camera(scene, low, high, view, check_overlap=overlaps is not None)
    if overlaps is not None and (hit := color.depth_conflict()):
        overlaps[view] = {**hit, "message": tr("{view}有异色表面深度重合，可能闪烁，请核对共面区域。", view=_views()[view])}
    # A transparent decal can create the illusion of an aperture, including
    # in a normal pass that respects alpha. Show the actual opaque geometry.
    shape = _camera(solid, low, high, view) if solid else color
    if not shape.rgba[:, :, 3].any() or not color.rgba[:, :, 3].any():
        raise ValueError(tr("视角缺少可见表面"))
    # A neutral fill keeps untextured geometry legible without fabricating
    # environment reflections or specular highlights from a guessed material.
    clay = shape.clay()
    diffuse = clay if shape is color else color.clay()
    lit = color.rgba.copy()
    gain = 0.52 + diffuse[:, :, :1].astype(np.float32) / 440
    lit[:, :, :3] = np.rint(np.clip(lit[:, :, :3] * gain, 0, 255)).astype(np.uint8)
    # Front-facing parallel surfaces look identical under directional light.
    # Mark depth steps only inside the mesh, never from paint or texture edges.
    for axis in (0, 1):
        z = shape.depth.swapaxes(0, axis)
        p = clay.swapaxes(0, axis)
        inside = p[..., 3] > 0
        step = (np.abs(np.diff(z, n=2, axis=0)) > 1.5) & inside[:-2] & inside[1:-1] & inside[2:]
        p[1:-1, :, :3][step] //= 2
    return {"color": lit, "clay": clay}


_STYLE = """
*{box-sizing:border-box}
body{max-width:1500px;margin:auto;padding:2vw 3vw;color:#1a2c39;background:#f0f3f6;font:15px/1.6 system-ui,sans-serif}
header,section,nav{margin-bottom:18px;padding:20px;background:white;border:1px solid #d8e1e7;border-radius:10px}
header{overflow-wrap:anywhere}
h1,h2,p{margin:0 0 8px}h1{font-size:24px}h2{font-size:18px}p{color:#405869}
ul{display:flex;flex-wrap:wrap;gap:6px 32px;margin:6px 0 0;padding-left:20px}
nav{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:12px 20px;position:sticky;top:0;z-index:1}
a{color:#006963;text-underline-offset:4px}header a{margin-right:20px}
label{margin-left:auto}input{vertical-align:middle;accent-color:#006963}
section{scroll-margin-top:90px}.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
figure{margin:0;min-width:0}figcaption{font-size:14px;margin-bottom:4px}
.window{display:block;overflow:hidden;aspect-ratio:1;background:#f5f6f9;border-radius:6px}
.zoom{position:relative;display:block;height:100%;transform:scale(var(--scale,1));transform-origin:var(--point,center)}
img{position:absolute;width:100%;height:100%;object-fit:contain}
.sheet{width:200%;height:200%}
@media(max-width:760px){nav{position:static}.panels{grid-template-columns:1fr 1fr}figure:first-child:nth-last-child(3){grid-column:1/-1;width:75%;margin:auto}label{margin:0}}
"""

_ZOOM = """
const scale = document.querySelector("input");
scale.oninput = () => {
  document.body.style.setProperty("--scale", scale.value);
  document.querySelector("output").value = scale.value + "×";
};
for (const win of document.querySelectorAll(".window")) {
  win.onpointermove = event => {
    const b = win.getBoundingClientRect();
    const x = (event.clientX-b.left)/b.width;
    const y = (event.clientY-b.top)/b.height;
    win.closest("section").style.setProperty("--point", x*100+"% "+y*100+"%");
  };
}
"""


def _panel(title, name, style=""):
    return (
        f'<figure><figcaption>{title}</figcaption><a href="{name}" class="window">'
        f'<span class="zoom"><img src="{name}" alt="{title}" {style}></span></a></figure>'
    )


def _page(item, renders, counts, overlaps):
    details = "".join(f"<li>{escape(text)}</li>" for text in item.get("details", []))
    checklist = f"<strong>{escape(tr('逐项核对'))}</strong><ul>{details}</ul>" if details else ""
    links = "".join(f'<a href="#{v}">{title}</a>' for v, title in _views().items())
    sections = []
    for i, (view, title) in enumerate(_views().items()):
        panels = ""
        if i < 4:
            # Display one quadrant of the generated component reference in CSS.
            # The original assembly image is never an input to this module.
            style = f'class="sheet" style="left:{-100 * (i % 2)}%;top:{-100 * (i // 2)}%"'
            panels += _panel(tr("{title} · 生成参考", title=title), "sheet.png", style)
        for key, caption in (("color", tr("彩色预览")), ("clay", tr("白模与深度边界"))):
            panels += _panel(f"{title} · {caption}", renders[view][key].name)
        note = ""
        if view in counts:
            row = counts[view]
            note = "<p>" + tr("环形阵列预期 {expected} 个。白模{message}。", expected=row["expected"], message=row["message"]) + "</p>"
        if view in overlaps:
            warning = overlaps[view]
            note += "<p>" + tr("{message} 检查框 {bbox}，单位为像素。", message=warning["message"], bbox=warning["bboxPx"]) + "</p>"
        sections.append(f'<section id="{view}"><h2>{title}</h2>{note}<div class="panels">{panels}</div></section>')
    heading = escape(tr("{label} · 组件细节核对", label=item["label"]))
    return f"""<!doctype html><html lang="{current_locale()}"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{heading}</title><style>{_STYLE}</style>
<header><h1>{heading}</h1>
<p><a href="sheet.png">{escape(tr("完整生成四视图"))}</a><a href="master.glb">{escape(tr("下载组件母版"))}</a></p>
<p>{escape(tr("逐件检查外形与内部结构。轮廓相似仍可能缺少细节。切到白模后若开孔、凹槽或凸起消失，请排查是否仅靠贴图表现。"))}</p>
<p>{escape(tr("彩色图显示基础色与漫反射。白模关闭透明裁切并加深深度突变处。斜视机位可能与生成图有差异，背面和底部仅供检查。调整倍率后移动指针，点击可查看原图。"))}</p>
{checklist}</header>
<nav>{links}<label>{escape(tr("同步放大"))} <input type="range" min="1" max="4" step=".25" value="1"></label><output>1×</output></nav>
<main>{"".join(sections)}</main><script>{_ZOOM}</script></html>"""


def inspect_component(folder, path, item):
    """Write portable evidence next to the GLB. Missing views cannot count as reviewed."""
    renders, warnings = {}, []
    counts, overlaps = {}, {}
    targets = item.get("check", {}).get("radialCounts", {})
    page = path.with_name("inspection.html")
    try:
        scene, low, high = load_scene(path)[:3]
        solid = None
        if any(prim.alpha_mode != "OPAQUE" for prim, _ in scene):
            solid = [(replace(prim, alpha_mode="OPAQUE", colors=None, image=None), n) for prim, n in scene]
        for view, title in _views().items():
            try:
                images = _passes(scene, solid, low, high, view, overlaps)
            except ValueError as exc:
                warnings.append(tr("{title}缺少完整检查图。{reason}", title=title, reason=exc))
                continue
            if view in targets:
                from .component_repeat import radial_repeat

                # Texture or transparency alone cannot satisfy a geometric repeat.
                clay = images["clay"]
                result = radial_repeat(clay[:, :, :3], clay[:, :, 3] > 0)
                expected = int(targets[view]["expected"])
                if result:
                    status = "match" if result["count"] == expected else "mismatch"
                    message = tr("检测到 {count} 个重复单元", count=result["count"])
                else:
                    status, message = "uncertain", tr("无法可靠计数，请放大检查结构")
                counts[view] = {"expected": expected, "status": status, "message": message, **(result or {})}
            files = {}
            for mode, pixels in images.items():
                dest = path.with_name(f"{view}-{mode}.png")
                Image.fromarray(pixels).save(dest, compress_level=3)
                files[mode] = dest
            renders[view] = files
        if not warnings:
            page.write_text(_page(item, renders, counts, overlaps), encoding="utf-8")
    except (*_INPUT_ERRORS, Problem, np.linalg.LinAlgError) as exc:
        missing = "、".join(title for view, title in _views().items() if view not in renders)
        warnings.append(
            tr("组件细节对照不可用。{reason} 缺少{missing}。", reason=exc, missing=missing)
            if missing
            else tr("组件细节对照不可用。{reason}", reason=exc)
        )
    return {
        "details": item.get("details", []),
        "clayRadialCounts": counts,
        "inspectionPath": None if warnings else page.relative_to(folder).as_posix(),
        "inspectionRenders": {
            view: {k: file.relative_to(folder).as_posix() for k, file in files.items()}
            for view, files in renders.items()
        },
        "depthConflicts": overlaps,
        "inspectionWarnings": warnings + [hit["message"] for hit in overlaps.values()],
    }
