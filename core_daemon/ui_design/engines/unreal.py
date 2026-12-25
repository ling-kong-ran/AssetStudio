"""An interface for Unreal's UMG: a widget blueprint for every screen and component, with pictures, fonts and a string table.

Only the editor can write such assets, so the files of a delivery are what it makes them from: `interface.studioui`, which
names every widget with its properties, and the pictures and fonts beside it. The plugin below bridges/vfx/unreal, the same
that plays effects, reads it and brings the widgets that UMG lacks: controls with a look for every state, soft shadows,
gradients, texts with their line height, and the screen that is scaled to its place.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image

from ...engine_place import ImportWith, Shared, bridge_scripts
from ...i18n import tr
from ...vfx import native as plugin
from .abilities import NATIVE, PICTURE, Ability
from .describe import Design, file_name
from .pictures import Painter
from .unreal_blueprint import ROOT, STUDIO, Blueprint, Names, asset, written
from .unreal_nodes import CLEAR, Kin, Maker, linear, quoted, widget_name, xy

ABILITIES: dict[str, Ability] = {
    "gradient": NATIVE, "shadow": PICTURE, "thumb-shadow": PICTURE, "blur": NATIVE, "blur-control": NATIVE,
    "uneven-radius": NATIVE, "uneven-stroke": PICTURE, "fine-stroke": NATIVE, "clip": NATIVE, "round-clip": NATIVE, "round-clip-inside": NATIVE,
    "scroll": NATIVE, "wrap": NATIVE, "wrap-between": lambda: tr("每一行改为靠前排列"), "turn": NATIVE, "scale-move": NATIVE,
    "group-opacity": lambda: tr("Unreal 让每个部分各自变淡，重叠的地方会透出下面的部分"), "change": NATIVE,
    "text-outline": lambda: tr("Unreal 只有整像素的描边，已取最近的整数，最细 1 像素"), "text-shadow": NATIVE, "text-shrink": NATIVE, "text-ellipsis": NATIVE, "text-lines": NATIVE,
    "text-between-px": lambda: tr("Unreal 让每个字占整像素的宽度，字距不足 1 像素的部分不显示，文字会略宽或略窄"),
    "text-language": NATIVE, "image-slice": NATIVE, "image-tint": NATIVE, "vector": PICTURE, "toggle-group": NATIVE, "slider-left": NATIVE, "slider-down": NATIVE,
    "slider-any-value": lambda: tr("键盘和手柄每次移动全程的二十分之一"),
    "track-open": NATIVE, "bar-inside": NATIVE, "bar-children": NATIVE, "input-most": NATIVE, "input-upper": lambda: tr("按输入的大小写显示"), "focus-links": NATIVE,
}

FOLDER = "AssetStudio/Interfaces/{name}"
FILE = "interface.studioui"
LARGEST_SCREEN = 2160  # px of the shorter side up to which painted pictures stay sharp


def shared() -> Shared:
    return plugin.shared_player("unreal")


def build(design: Design, painter: Painter, ident: str) -> dict[str, Any]:
    """{files, screens}: see engines.Package. `ident`: of the delivery, for the names under which Unreal knows its texts."""
    return _Package(design, painter, ident).all()


def check_project(store, folder: Path) -> None:
    """Refuses an editor that cannot load the plugin as it comes."""
    plugin.check_plays_in_unreal(store)


def import_with(made) -> ImportWith:
    """Has the plugin make the assets."""
    def run(run_script, destination, receipt):
        rows = run_script(bridge_scripts() / "ui" / "unreal" / "build_interface.py", {"file": str(Path(receipt["path"]) / FILE), "destination": destination})["assets"]
        filled = {f"{destination}/{path}.{path.rpartition('/')[2]}" for path in for_the_game(made)}
        return [{**row, "filled": True} if row["path"] in filled else row for row in rows]

    return run


def for_the_game(made) -> list[str]:
    """The fonts of a package that lack files the app must not pass on. People put theirs into them."""
    return [row["path"].removeprefix("{root}/") for row in json.loads(made.files[FILE])["assets"] if row["kind"] == "font" and any("file" not in face for face in row["faces"])]


def usage(design: Design) -> list[str]:
    lines = [
        tr("Unreal Engine 5.8 · 每个画板是一个控件蓝图 {name}：用 Create Widget 创建它，再 Add to Viewport。画面按设计时的比例缩放，{scaled} 可以关掉它。", name="`WBP_…`", scaled="`Scaled`"),
        tr("直接发送到工程时，资产已经在内容浏览器的 AssetStudioAssets 里同名的文件夹中。用压缩包时，关闭编辑器，解到工程根目录，再把 {file} 拖进内容浏览器；以后更新时拖到同一个地方。", file=f"`{FILE}`"),
        *plugin.compile_notes(),
        tr("控件都是 UMG 自带控件的扩展，有名称的在蓝图里是同名变量：按钮有 {button}，开关有 {toggle}，滑块和进度条有 {range}，输入框有 {input}。", button="`OnClicked`",
           toggle="`IsChecked`、`OnCheckStateChanged`", range="`Value`、`OnValueChanged`", input="`Text`、`OnTextChanged`"),
        tr("控件平时、悬停、按下和停用的样子在它的 Style 里改，焦点的样子和里面各部分的变化在 {states} 里。键盘和手柄需要把输入模式设为 UI 或 Game and UI。", states="`States`"),
        tr("Unreal 里每个字的宽度是整像素，所以一行字会比设计时略宽或略窄，每个字最多差 1 像素左右。"),
        tr("游戏逻辑写在自己的控件蓝图里：新建时把 {name} 选作父类，或者把它放进去。直接改过这里的资产以后，再次发送会停下来，要先把改过的文件移走或删掉；重新拖入 {file} 则会覆盖这些改动。", name="`WBP_…`", file=f"`{FILE}`"),
    ]
    if design.components:
        lines.append(tr("{folder} 里的部件也是控件蓝图，可以直接放进别的画面，每次不同的地方是它的变量；游戏运行时改了变量，要再调用 {apply}。部件里的控件可以这样找：{call}", folder="`Parts`",
                        apply="`ApplySettings`", call='`FindWidget("Slot_3/Amount")`'))
    if design.texts:
        lines += [tr("语言：{languages}。游戏运行时用 {call} 切换；原文在字符串表 {table} 里，译文在 {translations} 里，都可以直接修改。", languages=", ".join(design.texts),
                     call=f"`Set Current Language(\"{next(iter(design.texts))}\")`", table="`Texts`", translations="`Translations`"),
                  tr("打包好的游戏只认识打包时选上的语言，默认只有英文：先在 {setting} 里选一个包含这些语言的选项。", setting="Project Settings → Packaging → Internationalization Support")]
    return lines


def lacking(font: str, letters: str) -> str:
    return tr("字体 {font} 里没有这些字：{letters}。在 Unreal 里，中文、日文和韩文会用引擎自带的字体 DroidSansFallback 显示，和这里看到的不一样；它也没有的字，例如表情和阿拉伯文，会显示成方框。给文字样式换一个包含它们的字体，就和这里一致。",
              font=font, letters=letters)


def typeface(face) -> str:
    """Its name within the family: the weight, and more for a second file of the same weight."""
    return face.name.rpartition(".")[0].removeprefix(f"{file_name(face.family)}-")


def outward(value: float) -> int:
    """The next whole number away from zero."""
    return math.ceil(value) if value > 0 else math.floor(value)


class _Package:
    def __init__(self, design, painter, ident):
        self.design, self.painter, self.ident = design, painter, ident
        self.kin = Kin(design)
        self.files: dict[str, bytes | Path] = {}
        self.assets: dict[str, dict[str, Any]] = {}  # by path, in the order they are asked for
        self.texts: dict[tuple[str, str], str] = {}
        self.limited: dict[str, bool] = {}  # nodes with something Unreal shows differently, in their order
        self.uneven: dict[str, bool] = {}
        self.scale = min(4, math.ceil(LARGEST_SCREEN / min(min(screen.sizes[0]) for screen in design.screens)))
        self.roots = {part.id: part.root for part in design.components}
        self.root_names = {name: widget_name(root, None) for name, root in self.roots.items()}
        families: dict[str, list] = {}
        for style in design.styles.values():
            faces = families.setdefault(style.face.family, [])
            if style.face not in faces:
                faces.append(style.face)
        named = Names()
        self.families = {family: (f"Fonts/F_{named.of(file_name(family))}", faces) for family, faces in families.items()}

    def all(self) -> dict[str, Any]:
        named, parts = Names(), {}
        for part in self.design.components:
            parts[part.id] = Blueprint(f"Parts/WBP_{named.of(file_name(part.id))}", Maker(self, part.root, part=True).root, parts)
        named, screens = Names(), []
        for screen in self.design.screens:
            maker = Maker(self, screen.root, part=False)
            screens.append((screen, maker, Blueprint(f"WBP_{named.of(file_name(screen.id))}", maker.root, parts)))
        self._fonts()
        words = self._words()
        made = [*self.assets.values(), *(parts[part.id].asset(parent=STUDIO + "StudioWidget", defaults={"DesignSizeMode": "Desired"}) for part in self.design.components),
                *(blueprint.asset(parent=STUDIO + "StudioScreen", defaults={
                    "DesignSizeMode": "Custom", "DesignTimeSize": xy(*screen.sizes[0]), "Sizes": [xy(*size) for size in screen.sizes], "Links": maker.links(blueprint.places),
                    "FirstFocus": blueprint.places[screen.focus] if screen.focus else "", "Texts": words}) for screen, maker, blueprint in screens)]
        self.files[FILE] = written({"version": 1, "folder": file_name(self.design.name), "assets": made})
        self._notes([blueprint for _, _, blueprint in screens])
        return {"files": self.files, "screens": [{"id": screen.id, "name": screen.name, "path": blueprint.path, "nodes": blueprint.places} for screen, _, blueprint in screens]}

    def _notes(self, blueprints):
        apart: dict[str, list[str]] = {}
        for blueprint in blueprints:
            for item in blueprint.root.walk():
                if item.part and "/" not in blueprint.paths[id(item)]:
                    apart.setdefault(item.part, []).append(next(one.id for one in item.walk() if one.id is not None))
        names = {part.id: part.name for part in self.design.components}
        self.design.notes += [
            *(tr("这里的部件 {component} 和它的原件差别太大，直接写进了画面，改原件时它们不会跟着变：{nodes}", component=names[name], nodes=", ".join(ids)) for name, ids in apart.items()),
            *([tr("会撑满又有最大尺寸，后面还有内容：在 Unreal 里，后面的内容不会补上它让出的空位（{nodes}）", nodes=", ".join(self.limited))] if self.limited else []),
            *([tr("滑轨、进度或把手既是渐变，四边描边又不同：在 Unreal 里没有描边（{nodes}）", nodes=", ".join(self.uneven))] if self.uneven else [])]

    def _asset(self, kind: str, path: str, **more) -> str:
        self.assets.setdefault(path, {"kind": kind, "path": f"{ROOT}/{path}", **more})
        return asset(path)

    # -------------------------------------------------------------------------------------------------- texts
    def _fonts(self):
        for path, faces in self.families.values():
            given = [{"name": typeface(face), **({"file": f"fonts/{face.name}", "path": f"{ROOT}/{path}_{typeface(face)}"} if face.embeddable else {})} for face in faces]
            if missing := [typeface(face) for face in faces if not face.embeddable]:
                self.design.notes.append(tr("字体 {font} 的授权不允许随游戏分发，没有放进来，在 Unreal 里会显示成别的字体。自己取得授权后，把字体文件拖进内容浏览器，再打开 {asset}，在 Default Font Family 里加上它，名称填 {names}；再次发送时会保留。",
                                            font=faces[0].family, asset=f"`{path}`", names=", ".join(f"`{name}`" for name in missing)))
            self.files |= {f"fonts/{face.name}": face.source for face in faces if face.embeddable}
            self._asset("font", path, faces=given)

    def font(self, ident: str, outline) -> dict[str, Any]:
        style = self.design.styles[ident]
        line = {"OutlineSize": max(1, round(outline["width"])), "OutlineColor": linear(outline["color"]), "bSeparateFillAlpha": True} if outline else {"OutlineSize": 0, "OutlineColor": linear(CLEAR)}
        return {"FontObject": asset(self.families[style.face.family][0]), "TypefaceFontName": typeface(style.face), "Size": round(style.size * 0.75, 4),  # points of 96 px to the inch
                "LetterSpacing": outward(style.spacing / (style.size * 0.75) * 1000), "OutlineSettings": line}  # the engine drops what is not a whole px

    def text(self, key: str, said: str) -> str:
        """A text of the string table. The same key may stand for two different texts of the document."""
        if (key, said) not in self.texts:
            taken = {*self.texts.values()}
            self.texts[key, said] = next(one for one in (key, *(f"{key}_{i}" for i in range(2, len(taken) + 3))) if one not in taken)
        return f"LOCTABLE({quoted(asset('Texts'))}, {quoted(self.texts[key, said])})"

    def _words(self) -> str:
        """The texts and their translations. Without any the screens name no translations."""
        if not self.texts:
            return ""
        space = f"AssetStudio/{self.ident}"
        # Unreal passes over the translations of a text that is empty itself. A space without width is not, and shows nothing.
        entries = {name: said or "\u200b" for (_, said), name in self.texts.items()}
        self._asset("strings", "Texts", namespace=space, entries=entries)
        rows = [{"Category": "Game", "NativeCulture": "", "Namespace": space, "Key": name, "NativeString": entries[name], "LocalizedStrings": {locale: table[key] for locale, table in self.design.texts.items() if key in table}}
                for (key, _), name in self.texts.items()]
        return self._asset("object", "Translations", **{"class": STUDIO + "StudioTexts"}, props={"Texts": [row for row in rows if row["LocalizedStrings"]]})

    # -------------------------------------------------------------------------------------------------- pictures
    def gradient(self, fill) -> str:
        path = f"Gradients/G_{fill['type']}_{hashlib.sha256(json.dumps(fill, sort_keys=True).encode()).hexdigest()[:10]}"
        stops = [{"Position": round(at, 6), "Color": linear(color)} for at, color in fill["stops"]]
        return self._asset("object", path, **{"class": STUDIO + "StudioGradient"}, props={"Stops": stops, "bRadial": fill["type"] == "radial", "Angle": float(fill.get("angle", 0))})

    def picture(self, file_id: str, cut: bool) -> str:
        """`cut`: its edges keep their size, so the smaller copies that Unreal draws a small picture from would only blur them."""
        source, (stem, _, kind) = self.design.pictures[file_id], file_id.rpartition(".")
        if kind == "webp":  # which Unreal cannot read
            file_id, out = stem + ".png", io.BytesIO()
            if f"pictures/{file_id}" not in self.files:
                with Image.open(source) as picture:
                    picture.save(out, "PNG")
                source = out.getvalue()
        self.files.setdefault(f"pictures/{file_id}", source)
        return self._asset("texture", f"Pictures/T_{stem}{'_Cut' if cut else ''}", file=f"pictures/{file_id}", **({"props": {"MipGenSettings": "TMGS_NoMipmaps"}} if cut else {}))

    def painted(self, picture) -> str:
        return self._asset("texture", f"Pictures/T_{picture.name.removesuffix('.png').replace('-', '_')}", file=f"pictures/{picture.name}")
