"""An interface as scenes of Godot 4.8: its own controls in its own containers, one scene for every screen and component.

Containers do the layout, so that a developer can put something in between. The few things Godot has no property for are in
the scripts of bridges/ui/godot: the page that fits the window (StudioScreen), the look of a control in several states at once
and with transitions (StudioLook), and a style with gradients, soft shadows and fine lines (StudioBox).
"""

from __future__ import annotations

import csv
import io
import json
import math
import posixpath
from dataclasses import replace
from pathlib import Path
from typing import Any

from ...engine_place import Shared, bridge_scripts, godot_uid
from ...i18n import tr
from ..tree import walk
from .abilities import NATIVE, PICTURE, Ability
from .describe import Design, file_name, whole
from .godot_nodes import ADDON, IGNORE_MOUSE, Maker, script
from .godot_scene import File, Item, Made, Raw, name, path, resource, scene
from .pictures import Painter

ABILITIES: dict[str, Ability] = {
    "gradient": NATIVE, "shadow": PICTURE,
    "thumb-shadow": lambda: tr("内边距放不下阴影时不带阴影，因为 Godot 会让把手离开两端"),
    "blur": NATIVE, "blur-control": lambda: tr("没有带出，Godot 的控件后面不能模糊"),
    "uneven-radius": NATIVE, "uneven-stroke": NATIVE, "fine-stroke": NATIVE,
    "clip": NATIVE, "round-clip": NATIVE, "round-clip-inside": lambda: tr("里面的一层按直角裁切，Godot 不能把圆角裁切放进另一个里"),
    "scroll": NATIVE, "wrap": NATIVE, "wrap-between": lambda: tr("每一行改为靠前排列"),
    "turn": NATIVE, "scale-move": NATIVE, "group-opacity": lambda: tr("Godot 让每个部分各自变淡，重叠的地方会透出下面的部分"), "change": NATIVE,
    "text-outline": NATIVE, "text-shadow": NATIVE, "text-shrink": NATIVE, "text-ellipsis": NATIVE, "text-lines": NATIVE,
    "text-between-px": lambda: tr("Godot 只有整像素的字号和字距，已取最近的整数，文字会略宽或略窄"),
    "text-language": NATIVE, "image-slice": NATIVE, "image-tint": NATIVE, "vector": NATIVE, "toggle-group": NATIVE,
    "slider-left": NATIVE, "slider-down": lambda: tr("改为向上增长，Godot 的竖滑块只能向上"),
    "slider-any-value": lambda: tr("键盘和手柄每次移动全程的二十分之一"),
    "track-open": lambda: tr("和把手一样粗，Godot 的滑轨粗细是固定的"), "bar-inside": NATIVE, "bar-children": NATIVE,
    "input-most": NATIVE, "input-upper": lambda: tr("按输入的大小写显示"), "focus-links": NATIVE,
}


FOLDER = "assetstudio_ui/{name}"


def shared() -> Shared:
    root = bridge_scripts() / "ui" / "godot"
    return Shared(ADDON, {place.name: place for place in sorted(root.iterdir()) if place.suffix in (".gd", ".gdshader")})


def build(design: Design, painter: Painter, ident: str) -> dict[str, Any]:
    """{files, screens}: see engines.Package. `ident`: of the delivery, for the identities inside of import settings."""
    return _Package(design, painter, ident).all()


def usage(design: Design) -> list[str]:
    lines = [
        tr("Godot 4.8 以上 · 每个画板是一个场景，放进 CanvasLayer 或任何 Control 里就能用。画面按设计时的比例缩放，根节点的 {scaled} 可以关掉它。", scaled="`scaled`"),
        tr("控件都是 Godot 自带的，有名称的在场景里用 {unique} 找到：按钮有 {button}，开关有 {toggle}，滑块和进度条有 {range}，输入框有 {input}。", unique="`%name`",
           button="`pressed`", toggle="`button_pressed`、`toggled`", range="`value`、`value_changed`", input="`text`、`text_changed`"),
        tr("控件平时和各个状态的样子在它自己的 Theme Overrides → Styles 里改；状态里其他的变化在它下面的 {look} 节点里。", look="`Look`"),
        tr("直接改过这里的文件以后，再次从 AssetStudio 发送会停下来，不会覆盖它们：要保留就移到别处，不要就删掉，然后重新发送。"),
    ]
    if design.components:
        lines.append(tr("{folder} 里的部件也是场景，可以直接放进别的画面。部件里的名称在每个部件里各有一份，要连同部件一起找：{call}", folder="`components/`", call='`get_node("path/to/part/%name")`'))
    if design.texts:
        lines.append(tr("语言：{languages}。游戏运行时用 {call} 切换；{file} 可以直接修改。", languages=", ".join(design.texts), file="`texts.csv`",
                        call=f'`TranslationServer.set_locale("{_locale(next(iter(design.texts)))}")`'))
    return lines


class _Names:
    """Names that are used once each."""

    def __init__(self):
        self.given: dict[str, str] = {}

    def of(self, key: str, wanted: str) -> str:
        if key not in self.given:
            taken = {one.casefold() for one in self.given.values()}
            count = next(i for i in range(1, len(taken) + 2) if (wanted if i == 1 else f"{wanted}_{i}").casefold() not in taken)
            self.given[key] = wanted if count == 1 else f"{wanted}_{count}"
        return self.given[key]


class _Package:
    def __init__(self, design, painter, ident):
        self.design, self.painter, self.ident = design, painter, ident
        self.files: dict[str, bytes | Path] = {}
        self.styles, self.vectors, self.scenes = _Names(), _Names(), _Names()

    def all(self):
        self._theme()
        self._translations()
        components: dict[str, tuple[str, Item]] = {}
        for part in self.design.components:
            root = Maker(self, part.root, whole_screen=False).made()
            place = f"components/{self.scenes.of('component ' + part.id, file_name(part.id))}.tscn"
            # With the theme it can stand in any other scene, too.
            self.files[place] = scene(place, replace(root, props={**root.props, "theme": File("theme.tres", "Theme")}), components)
            components[part.id] = (place, root)
        screens = []
        for screen in self.design.screens:
            root = self._screen(screen)
            place = f"{self.scenes.of('screen ' + screen.id, file_name(screen.id))}.tscn"
            self.files[place] = scene(place, root, components)
            screens.append({"id": screen.id, "name": screen.name, "path": place, "nodes": {item.id: at for at, item in root.walk() if item.id}})
        return {"files": self.files, "screens": screens}

    def _screen(self, screen) -> Item:
        page = Maker(self, screen.root, whole_screen=True).made()
        width, height = screen.sizes[0]
        page.props = {**{key: value for key, value in page.props.items() if not key.startswith(("anchor_", "grow_"))},
                      "offset_right": float(width), "offset_bottom": float(height), "oversampling_with_scale": 2}
        places = {item.id: at for at, item in page.walk() if item.id}
        focus = {"first": path(posixpath.join(page.name, places[screen.focus]) if places[screen.focus] != "." else page.name)} if screen.focus else {}
        words = {"translations": [File(f"texts.{_locale(locale)}.translation", "Translation") for locale in self.design.texts]} if self.design.texts else {}
        return Item("Control", file_name(screen.name), {
            "anchor_right": 1.0, "anchor_bottom": 1.0, "mouse_filter": IGNORE_MOUSE, "theme": File("theme.tres", "Theme"), "script": script("studio_screen"),
            "sizes": Raw("Array[Vector2]([" + ", ".join(f"Vector2({w:g}, {h:g})" for w, h in screen.sizes) + "])"), **focus, **words}, [page])

    # -------------------------------------------------------------------------------------------------- texts
    def _theme(self):
        """The text styles as variations of a label, and controls that show nothing by themselves."""
        empty = Made("StyleBoxEmpty", {})
        props: dict[str, Any] = {}

        def variation(kind, base, styles=(), **more):
            props[f"{kind}/base_type"] = name(base)
            props.update({f"{kind}/styles/{one}": empty for one in styles})
            props.update({f"{kind}/{key}": value for key, value in more.items()})

        variation("StudioButton", "Button", ("normal", "hover", "pressed", "hover_pressed", "disabled", "focus"))
        variation("StudioInput", "LineEdit", ("normal", "read_only", "focus"), **{"constants/minimum_character_width": 0})
        for kind in ("HSlider", "VSlider"):
            variation(f"Studio{kind}", kind, ("slider", "grabber_area", "grabber_area_highlight"), **{"constants/center_grabber": 0})
        variation("StudioProgress", "ProgressBar", ("background", "fill"))
        variation("StudioScroll", "ScrollContainer", ("panel", "focus"))
        for ident, style in self.design.styles.items():
            size, line = max(1, whole(style.size)), max(1, whole(style.line))
            above, below = math.ceil(style.face.ascent * size), math.ceil(style.face.descent * size)
            top = whole((style.line - style.face.ascent * style.size - style.face.descent * style.size) / 2 + style.face.ascent * style.size) - above
            spacing = {"spacing_glyph": whole(style.spacing), "spacing_top": top, "spacing_bottom": line - above - below - top}
            place = self.font(ident)
            self.files[place] = resource(place, Made("FontVariation", {"base_font": self._face(style.face), **{key: value for key, value in spacing.items() if value}}))
            variation(self.text_type(ident), "Label", **{"fonts/font": File(place, "FontVariation"), "font_sizes/font_size": size, "constants/line_spacing": 0,
                                                         "constants/shadow_outline_size": 0})
        self.files["theme.tres"] = resource("theme.tres", Made("Theme", props))

    def text_type(self, ident) -> str:
        return "Text_" + self.styles.of(ident, ident.replace("-", "_"))

    def font(self, ident) -> str:
        return f"fonts/{self.styles.of(ident, ident.replace('-', '_'))}.tres"

    def _face(self, face) -> File | Made:
        if not face.embeddable:
            return Made("SystemFont", {"font_names": Raw(f"PackedStringArray({json.dumps(face.family, ensure_ascii=False)})"), "font_weight": face.weight})
        place = f"fonts/{face.name}"
        self.files[place] = face.source
        # Letters stand where they stand in a browser: no hinting, and quarters of a px.
        self._settings(place, "font_data_dynamic", "FontFile", {"hinting": 0, "subpixel_positioning": 3})
        return File(place, "FontFile")

    def _settings(self, place, importer, kind, params):
        """How Godot reads a file, for the ones that it would read differently by itself."""
        lines = [f"{key}={value}" for key, value in params.items()]
        self.files[place + ".import"] = "\n".join(["[remap]", "", f'importer="{importer}"', f'type="{kind}"', f'uid="{godot_uid("ui", self.ident, place)}"', "", "[params]", "",
                                                   *lines, ""]).encode()

    def _translations(self):
        """The text of the document is the message, its key the context, so that a missing translation shows the text."""
        texts = self.design.texts
        if not texts:
            return
        rows = list(dict.fromkeys((node["text"] if "text" in node else node["placeholder"], node["key"])
                                  for tree in self.design.trees() for node in walk(tree) if "key" in node))
        self.design.notes += [tr("{key} 在原文里是空的，Godot 只翻译有原文的文字，所以它一直是空的", key=key) for message, key in rows if not message]
        out = io.StringIO()
        table = csv.writer(out, lineterminator="\n")
        table.writerow(["keys", "?context", *map(_locale, texts)])
        for message, key in filter(all, rows):
            table.writerow([message, key, *(texts[locale].get(key, "") for locale in texts)])
        self.files["texts.csv"] = out.getvalue().encode()

    # -------------------------------------------------------------------------------------------------- pictures
    def picture(self, file_id) -> File:
        place = f"pictures/{file_id}"
        self.files[place] = self.design.pictures[file_id]
        return File(place, "Texture2D")

    def painted(self, picture) -> File:
        return File(f"pictures/{picture.name}", "Texture2D")

    def vector(self, wanted: str, text: str) -> File:
        place = f"vectors/{self.vectors.of(text, wanted)}.svg"
        self.files[place] = text.encode()
        self._settings(place, "svg", "DPITexture", {"base_scale": 1.0})
        return File(place, "DPITexture")


def _locale(locale: str) -> str:
    return locale.replace("-", "_")
