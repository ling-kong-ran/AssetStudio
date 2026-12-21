"""Lower a resolved UI artboard into editable engine controls and local resources."""
import hashlib
import json
import math
import re
from xml.etree import ElementTree as ET

from PIL import ImageColor

from . import ui_raster
from .store import Problem


def _id(value):
    return re.sub(r"[^\w]", "_", str(value))[:100] or "element"


def _rgba(value):
    if not value or value in ("none", "transparent"):
        return (0,0,0,0)
    try:
        if isinstance(value,str) and value.startswith("rgba("):
            channels = list(map(float,value[5:-1].split(",")))
            if len(channels) != 4:
                raise ValueError(f"invalid rgba color: {value!r}")
            channels[3] *= 255
            return tuple(max(0,min(255,round(c))) for c in channels)
        return ImageColor.getcolor(str(value), "RGBA")
    except (ValueError,OverflowError) as exc:
        raise Problem(422, f"Invalid UI color value: {value!r}") from exc


def _controls(ab,tokens,files):
    from .ui_vector import VECTOR_ICONS, _layout_children, resolve_token
    names = set()
    def image(blob):
        key = "ui_"+hashlib.sha256(blob).hexdigest()[:16]+".png"
        files[key] = blob
        return key

    def color(value):
        return _rgba(resolve_token(value,tokens,"transparent"))

    def element(name,kind,x,y,w,h,**props):
        key = _id(name)
        while key in names:
            key += "_"
        names.add(key)
        return dict(id=key, type=kind, x=x, y=y, w=max(1,w), h=max(1,h), children=[], **props)

    def label(name,text,x,y,w,h,fs=11,ink="$text",align="center",bold=False):
        return element(name,"label",x,y,w,h,text=str(text),color=color(ink),fs=fs,align=align,bold=bold)

    def glyph(name,icon,x,y,size,ink,path=None):
        d = path or VECTOR_ICONS.get(str(icon),VECTOR_ICONS["diamond"])
        return element(name,"image",x,y,size,size,image=image(ui_raster.icon(d,color(ink))))

    def decorate(parent,cell,w,h):
        key = parent["id"]
        add = parent["children"].append
        active = bool(cell.get("active"))
        if cell.get("icon"):
            sz = min(24,w*.63,h*.54)
            add(glyph(key+"_icon",cell["icon"],(w-sz)/2,(h-sz)/2-4,sz,"$accent" if active else "$text"))
        if cell.get("label"):
            add(label(key+"_label",cell["label"],0,h-16,w,14,10,"$accent" if active else "$textMuted"))
        if cell.get("qty") is not None:
            add(label(key+"_qty","×"+str(cell["qty"]),0,1,w-4,14,10,"$accent","right",True))

    def render(node,x,y,w,h):
        key,kind = node.get("id","element"),node.get("type","frame")
        ctrl = element(key,"panel",x,y,w,h)
        add = ctrl["children"].append
        if kind == "text":
            ctrl.update(type="label",text=str(node.get("text","")),fs=float(node.get("fontSize",12)),
                        bold=node.get("fontWeight",500)>=600,color=color(node.get("color","$text")),align="left")
        elif kind == "path":
            ctrl.update(type="image",image=glyph(key+"_icon",node.get("icon"),0,0,min(w,h),
                        node.get("fill","$accent"),node.get("d"))["image"])
        elif kind == "progress":
            value = float(node.get("value",75))
            maximum = max(1,float(node.get("max",100)))
            track = color(node.get("trackFill","rgba(255,255,255,0.09)"))
            bar_h = float(node.get("height",10))
            oy = 16 if node.get("label") else 0
            if oy:
                add(label(key+"_label",node["label"],0,0,w,14,11,"$textMuted","left"))
                if node.get("showText"):
                    add(label(key+"_reading",f"{value:g}/{maximum:g}",0,0,w,14,11,"$text","right",True))
            add(element(key+"_value","progress",0,oy,w,bar_h,value=value,maximum=maximum,
                        track=track,fill=color(node.get("fill","$accent")),radius=bar_h/2))
        elif kind == "slot_grid":
            cols, rows = max(1,int(node.get("columns",4))), max(1,int(node.get("rows",1)))
            if rows*cols > 1024:
                raise Problem(422,"单个格网最多支持 1024 个槽位")
            size, gap = float(node.get("slotSize",60)),float(node.get("gap",6))
            ctrl.update(type="grid",columns=cols,gap=gap)
            cells = {int(c.get("index",-1)):c for c in node.get("cells",[]) if isinstance(c,dict)}
            for i in range(cols*rows):
                cell = cells.get(i,{})
                active = cell.get("active")
                slot = element(f"{key}_slot_{i}","button",i%cols*(size+gap),i//cols*(size+gap),size,size,
                               fill=color("$accentSoft" if active else "$surfaceAlt"),
                               stroke=color("$accent" if active else "$border"),sw=2 if active else 1,radius=5)
                decorate(slot,cell,size,size)
                add(slot)
        elif kind == "radial":
            size = float(node.get("size",min(w,h)))
            inner,outer = float(node.get("innerRadius",size*.2)),float(node.get("outerRadius",size*.46))
            slices,active = node.get("slices",[]),int(node.get("activeIndex",0))
            if len(slices) > 64:
                raise Problem(422,"轮盘最多支持 64 个分区")
            palette = [color(v) for v in ("$surfaceAlt","$borderStrong","$accentSoft","$accent")]
            ctrl.update(type="image",image=image(ui_raster.wheel(len(slices),active,inner,outer,size,palette)))
            mid = (inner+outer)/2
            for i,cell in enumerate(slices):
                a = -math.pi/2 + math.tau*i/len(slices)
                bw = max(20,min(78,outer-inner,mid*math.tau/len(slices)*.83))
                bh = min(54,bw)
                button = element(f"{key}_sector_{i}","button",size/2+mid*math.cos(a)-bw/2,
                                 size/2+mid*math.sin(a)-bh/2,bw,bh)
                decorate(button,{**cell,"active":i==active},bw,bh)
                add(button)
            add(label(key+"_title",node.get("centerTitle",""),0,size/2-18,size,20,14,"$text","center",True))
            add(label(key+"_subtitle",node.get("centerSubtitle",""),0,size/2+2,size,16,10,"$accent"))
        else:
            radius = min(w,h)/2 if kind=="ellipse" else float(resolve_token(node.get("radius"),tokens,0))
            ctrl.update(fill=color(node.get("fill")), stroke=color(node.get("stroke")),
                        sw=float(node.get("strokeWidth",0)),radius=radius)
            for child in _layout_children(node,0,0,w,h,tokens):
                add(render(*child))
        ctrl["opacity"] = min(1,max(0,float(node.get("opacity",1))))
        return ctrl
    return render(ab["root"],0,0,float(ab.get("width",960)),float(ab.get("height",540)))


def _unity(root,stem):
    uxml = ET.Element("ui:UXML",{"xmlns:ui":"UnityEngine.UIElements"})
    ET.SubElement(uxml,"Style",src=stem+".uss")
    rules = []
    def col(rgba):
        r,g,b,a = rgba
        return f"rgba({r}, {g}, {b}, {a/255:.4f})"

    def emit(c,parent):
        key,kind = c["id"],c["type"]
        # Numeric class names avoid special CSS identifiers in designer-supplied ids.
        cls = f"as-{len(rules)}"
        tag = {"label":"Label","button":"Button","progress":"ProgressBar"}.get(kind,"VisualElement")
        el = ET.SubElement(parent,"ui:"+tag,{"name":key,"class":cls})
        if kind!="button":
            el.set("picking-mode","Ignore")
        s = ["position: absolute",f"left: {c['x']:.2f}px",f"top: {c['y']:.2f}px",
             f"width: {c['w']:.2f}px",f"height: {c['h']:.2f}px","margin: 0","padding: 0",
             "min-width: 0","min-height: 0",f"opacity: {c.get('opacity',1):.3f}"]
        if kind=="label":
            el.set("text",c["text"])
            align = "center" if c["align"]=="center" else c["align"]
            s.extend([f"font-size: {c['fs']:g}px",f"color: {col(c['color'])}",f"-unity-text-align: middle-{align}"])
            if c["bold"]:
                s.append("-unity-font-style: bold")
        if kind=="progress":
            el.attrib.update({"low-value":"0","high-value":str(c["maximum"]),"value":str(c["value"])})
            for part,ink in (("background",c["track"]),("progress",c["fill"])):
                rules.append(f".{cls} .unity-progress-bar__{part} {{ background-color: {col(ink)}; border-width: 0; }}")
        else:
            s.extend([f"border-radius: {c.get('radius',0):g}px",f"border-width: {c.get('sw',0):g}px"])
            if c.get("stroke"):
                s.append("border-color: "+col(c["stroke"]))
            if c.get("fill") or kind=="button":
                s.append("background-color: "+col(c.get("fill",(0,0,0,0))))
            if kind=="button":
                s.append("background-image: none")
            if c.get("image"):
                s.append(f"background-image: url(\"{c['image']}\")")
        rules.append(f".{cls} {{ "+"; ".join(s)+"; }")
        for child in c["children"]:
            emit(child,el)
    emit(root,uxml)
    rules.extend(["Button:hover { border-color: rgb(222, 231, 244); }",
                  "Button:focus { border-width: 2px; border-color: rgb(255, 241, 193); }"])
    ET.indent(uxml)
    return {stem+".uxml":ET.tostring(uxml,encoding="utf-8"),stem+".uss":"\n".join(rules).encode()}


def _godot(root,stem,images):
    resources,lines = [],[]
    textures = {}
    for i,key in enumerate(images):
        textures[key] = f"tex_{i}"
        resources.append(f'[ext_resource type="Texture2D" path="{key}" id="tex_{i}"]')
    styles = {}
    def col(ink):
        return "Color("+", ".join(f"{v/255:.5f}" for v in ink)+")"

    def style(c,ink):
        stroke,sw,radius = c.get("stroke",(0,0,0,0)),round(c.get("sw",0)),round(c.get("radius",0))
        key = (ink,stroke,sw,radius)
        if key not in styles:
            ident = f"style_{len(styles)}"
            styles[key] = ident
            resources.extend(["",f'[sub_resource type="StyleBoxFlat" id="{ident}"]',"bg_color = "+col(ink),
                              "border_color = "+col(stroke)])
            resources.extend(f"border_width_{edge} = {sw}" for edge in ("left","top","right","bottom"))
            resources.extend(f"corner_radius_{corner} = {radius}" for corner in ("top_left","top_right","bottom_right","bottom_left"))
        return f'SubResource("{styles[key]}")'

    def emit(c,parent,grid=False):
        key,kind = c["id"],c["type"]
        klass = {"panel":"Panel","grid":"GridContainer","image":"TextureRect","button":"Button",
                 "label":"Label","progress":"ProgressBar"}[kind]
        attrs = f' parent="{parent}"' if parent else ""
        lines.extend(["",f'[node name="{key}" type="{klass}"{attrs}]'])
        if grid:
            lines.append(f"custom_minimum_size = Vector2({c['w']:g}, {c['h']:g})")
        else:
            lines.extend([f"offset_left = {c['x']:.3f}",f"offset_top = {c['y']:.3f}",
                          f"offset_right = {c['x']+c['w']:.3f}",f"offset_bottom = {c['y']+c['h']:.3f}"])
        if kind!="button":
            lines.append("mouse_filter = 2")
        if c.get("opacity",1)<1:
            lines.append(f"modulate = Color(1, 1, 1, {c['opacity']:.3f})")
        if kind=="label":
            lines.extend(["text = "+json.dumps(c["text"],ensure_ascii=False),
                          "theme_override_colors/font_color = "+col(c["color"]),
                          f"theme_override_font_sizes/font_size = {round(c['fs'])}",
                          "horizontal_alignment = "+str({"left":0,"center":1,"right":2}[c["align"]]),
                          "vertical_alignment = 1"])
        elif kind=="progress":
            lines.extend([f"value = {c['value']:g}",f"max_value = {c['maximum']:g}","show_percentage = false",
                          "theme_override_styles/background = "+style(c,c["track"]),
                          "theme_override_styles/fill = "+style(c,c["fill"])])
        elif kind=="grid":
            lines.extend([f"columns = {c['columns']}",f"theme_override_constants/h_separation = {round(c['gap'])}",
                          f"theme_override_constants/v_separation = {round(c['gap'])}"])
        elif kind=="image":
            lines.extend([f'texture = ExtResource("{textures[c["image"]]}")',"expand_mode = 1","stretch_mode = 5"])
        else:
            box = style(c,c.get("fill",(0,0,0,0)))
            if kind=="panel":
                lines.append("theme_override_styles/panel = "+box)
            else:
                lines.extend(["theme_override_styles/normal = "+box,
                              "theme_override_styles/hover = "+style(c,(99,135,168,110)),
                              "theme_override_styles/pressed = "+style(c,(90,135,176,180))])
        for child in c["children"]:
            emit(child, "." if not parent else (key if parent=="." else parent+"/"+key),kind=="grid")
    emit(root,None)
    return {stem+".tscn":"\n".join(['[gd_scene format=3]', *resources, *lines,""]).encode()}


def build_files(ab,tokens,engine):
    images = {}
    root = _controls(ab,tokens,images)
    stem = _id(ab.get("id","ui"))
    if engine=="unity":
        files = _unity(root,stem+"_unity")
    else:
        files = _godot(root,stem+"_godot4",images)
    return next(iter(files)), {**files,**images}
