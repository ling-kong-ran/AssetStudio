"""An interface for Unity's UI Toolkit: UXML and USS that open in the UI Builder, a template for every component, and a prefab
with a UIDocument for every screen.

What USS has no word for is in the scripts of bridges/ui/unity: the screen that fits the window, finds elements by name and
switches the language (StudioScreen), texts with their line height, grids, and controls that count in steps or know a group.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image

from ...engine_place import SHARED, Shared, bridge_scripts, unity_guid, unity_text
from ...editor_versions import series_of
from ...i18n import tr
from ...store import Problem
from ..tree import walk
from . import abilities
from .abilities import NATIVE, PICTURE, Ability
from .describe import Design, file_name
from .pictures import Painter
from .unity_files import Component, Element, Writer, document, number, px, sheet
from .unity_nodes import Maker

ABILITIES: dict[str, Ability] = {
    "gradient": PICTURE, "shadow": PICTURE, "thumb-shadow": PICTURE,
    "blur": lambda: tr("没有带出，UI Toolkit 只能模糊元素自己，不能模糊它后面的画面"),
    "blur-control": lambda: tr("没有带出，UI Toolkit 只能模糊元素自己，不能模糊它后面的画面"),
    "uneven-radius": NATIVE, "uneven-stroke": NATIVE, "fine-stroke": NATIVE, "clip": NATIVE, "round-clip": NATIVE, "round-clip-inside": NATIVE,
    "scroll": NATIVE, "wrap": NATIVE, "wrap-between": NATIVE, "turn": NATIVE, "scale-move": NATIVE, "group-opacity": NATIVE, "change": NATIVE,
    "text-outline": NATIVE, "text-shadow": NATIVE, "text-shrink": NATIVE, "text-ellipsis": NATIVE, "text-lines": NATIVE, "text-language": NATIVE,
    "text-between-px": NATIVE,  # but for the sizes, of which _lettering tells
    "image-slice": NATIVE, "image-tint": NATIVE, "vector": NATIVE, "toggle-group": NATIVE, "slider-left": NATIVE, "slider-down": NATIVE,
    "slider-any-value": lambda: tr("键盘和手柄每次移动全程的二十分之一"),
    "track-open": NATIVE, "bar-inside": NATIVE, "bar-children": NATIVE, "input-most": NATIVE, "input-upper": lambda: tr("按输入的大小写显示"), "focus-links": NATIVE,
}

RUNTIME = "Assets/AssetStudioUi/Runtime"
FOLDER = "Assets/AssetStudioUi/Screens/{name}"
OLDEST = (6000, 3)  # filters, vectors and the attributes of UXML elements
WAYS = {"left": 1, "up": 2, "right": 3, "down": 4, "next": 5, "previous": 6}  # NavigationMoveEvent.Direction
MAIN = {".png": 2800000, ".jpg": 2800000, ".svg": 7388822144124034973, ".ttf": 12800000, ".otf": 12800000, ".uss": 7433441132597879392, ".uxml": 9197481963319205126}  # what is in a file, for Unity
PANEL, STYLES, TEXTS = "Panel.asset", "styles.uss", "texts.json"


def shared() -> Shared:
    root = bridge_scripts() / "ui" / "unity"
    return Shared(RUNTIME, {place.name: place for place in sorted(root.iterdir()) if place.suffix in (".cs", ".asmdef", ".uss", ".tss")})


def check_project(store, folder: Path) -> None:
    """Refuses a project of an older editor: the scripts would not compile there, and with them no other script of the game."""
    settings = folder / "ProjectSettings" / "ProjectVersion.txt"
    if settings.is_file():  # `place` says what a folder without it is
        said = re.search(r"^m_EditorVersion: *(\S+)", settings.read_text(encoding="utf-8"), re.M)
        if (series_of(said and said[1], "unity") or (0, 0)) < OLDEST:
            raise Problem(422, tr("界面需要 Unity {oldest} 或更新的版本，这个工程是 {version} 的：随附的脚本在那里编译不了，整个工程都会报错。请先升级工程", oldest="%d.%d" % OLDEST,
                                  version=said[1] if said else "?"), code="UI_UNITY_VERSION")


def build(design: Design, painter: Painter, ident: str) -> dict[str, Any]:
    """{files, screens}: see engines.Package. `ident`: of the delivery, for the identities by which the files refer to each other."""
    return _Package(design, painter, ident).all()


def usage(design: Design) -> list[str]:
    lines = [
        tr("Unity 6000.3 以上 · 每个画板是一个预制体，拖进场景就能用。画面按设计时的比例缩放，{screen} 组件的 {scaled} 可以关掉它。", screen="`StudioScreen`", scaled="`Scaled`"),
        tr("控件都是 UI Toolkit 自带的，有名称的这样找到：{call}。按钮有 {button}，开关、滑块和输入框有 {value}，进度条有 {bar}。", call='`GetComponent<StudioScreen>().Find<Button>("name")`',
           button="`clicked`", value="`value`、`RegisterValueChangedCallback`", bar="`value`"),
        tr("样子写在每个画面和部件自己的 {uss} 里，状态是 {pseudo} 这样的伪类；{uxml} 可以用 UI Builder 打开和修改。", uss="`.uss`", pseudo="`:hover`、`:focus`、`:checked`", uxml="`.uxml`"),
        tr("在脚本里用这些类型要写 {using}；自己的程序集还要引用 {assembly}。鼠标、键盘和手柄不用另外接线，新旧两套输入系统都行；点一下控件也会让它得到焦点。", using="`using AssetStudio.Ui;`", assembly="`AssetStudio.Ui`"),
        tr("直接改过这里的文件以后，再次从 AssetStudio 发送会停下来，不会覆盖它们：要保留就移到别处，不要就删掉，然后重新发送。"),
    ]
    if design.components:
        lines.append(tr("{folder} 里的部件是模板，可以放进别的 UXML。部件里的名称前面加上这个部件的名称：{call}", folder="`components/`", call='`Find<Label>("slot1/amount")`'))
    if design.texts:
        lines.append(tr("语言：{languages}。游戏运行时用 {call} 切换；{file} 可以直接修改。", languages=", ".join(design.texts), file=f"`{TEXTS}`",
                        call=f'`GetComponent<StudioScreen>().Language = "{next(iter(design.texts))}"`'))
    return lines


class _Package:
    def __init__(self, design, painter, ident):
        self.design, self.painter, self.ident = design, painter, ident
        self.files: dict[str, bytes | Path] = {}
        self._names: dict[str, dict[str, str]] = {}
        self.common = {self.text_class(name): self._lettering(name, style) for name, style in design.styles.items()}

    def all(self) -> dict[str, Any]:
        self._file(STYLES, sheet({f".{name}": style for name, style in self.common.items()}))
        self._file(PANEL, _PANEL.format(theme=self._shared("Studio.tss"), width=int(self.design.screens[0].sizes[0][0]), height=int(self.design.screens[0].sizes[0][1])))
        if self.design.texts:
            table = [{"language": language, "texts": [{"key": key, "text": text} for key, text in words.items()]} for language, words in self.design.texts.items()]
            self._file(TEXTS, json.dumps({"languages": table}, ensure_ascii=False, indent=1))
        known: dict[str, Component] = {}
        apart: dict[str, list[str]] = {}
        for part in self.design.components:
            root = _told_apart(Maker(self, part.root).made())
            writer = self._write(f"components/{self._stem(part.id)}", self._stem(part.id), root, known, component=True)
            known[part.id] = Component(f"components/{self._stem(part.id)}.uxml", root, writer.leads, writer.templates)
        screens = []
        for screen in self.design.screens:
            root, stem = _told_apart(Maker(self, screen.root).made()), self._stem("screen " + screen.id, screen.id)
            writer = self._write(stem, stem, root, known, component=False)
            for one in writer.apart:
                apart.setdefault(one.of, []).append(one.id)
            nodes = _paths(root, writer.templates)
            self._prefab(stem, screen, nodes)
            screens.append({"id": screen.id, "name": screen.name, "path": f"{stem}.prefab", "nodes": nodes})
        if any(map(_is_sheer, abilities.spots(self.design))):
            self._note(tr("工程的颜色空间是 Linear 时（新工程都是），Unity 按线性颜色混合半透明的颜色和阴影，看起来比工坊里浅。工程里只有界面时，可以在 {place} 把它改成 {gamma}；有三维画面时不要改，那会让所有灯光和材质都变样",
                          place="`Project Settings › Player › Color Space`", gamma="`Gamma`"))
        names = {part.id: part.name for part in self.design.components}
        self.design.notes += [tr("这里的部件 {component} 和它的原件差别太大，直接写进了画面，改原件时它们不会跟着变：{nodes}", component=names[name], nodes=", ".join(ids)) for name, ids in apart.items()]
        return {"files": self.files, "screens": screens}

    def _write(self, place: str, block: str, root: Element, known, *, component: bool) -> Writer:
        writer = Writer(_word(block), root, known, self.common, component=component)
        self._file(f"{place}.uss", sheet(writer.rules))
        self._file(f"{place}.uxml", document(writer, [_reference("Studio.uss", self._shared("Studio.uss")), *map(self._reach, (STYLES, f"{place}.uss"))], self._reach))
        return writer

    def _stem(self, key: str, wanted: str | None = None) -> str:
        return self._called("files", key, file_name(wanted or key))

    def _called(self, kind: str, key: str, wanted: str) -> str:
        """A name that is used once in its kind."""
        given = self._names.setdefault(kind, {})
        if key not in given:
            taken = {one.casefold() for one in given.values()}
            given[key] = next(one for one in (wanted, *(f"{wanted}_{i}" for i in range(2, len(taken) + 3))) if one.casefold() not in taken)
        return given[key]

    # -------------------------------------------------------------------------------------------------- files and what they are to Unity
    def _file(self, place: str, content: str | bytes | Path, settings: str = "") -> str:
        """`settings`: how Unity imports it, for the kinds that it would import differently by itself."""
        self.files[place] = content.encode() if isinstance(content, str) else content
        self._settings(place, settings)
        return place

    def _settings(self, place: str, settings: str) -> None:
        self.files[place + ".meta"] = f"fileFormatVersion: 2\nguid: {self._guid(place)}\n{settings}".encode()

    def _reach(self, place: str) -> str:
        return _reference(place, self._guid(place))

    def _guid(self, place: str) -> str:
        return unity_guid("ui", self.ident, place)

    @staticmethod
    def _shared(name: str) -> str:
        return unity_guid(SHARED, RUNTIME, name)

    def picture(self, file_id: str) -> str:
        source = self.design.pictures[file_id]
        stem, _, end = file_id.rpartition(".")
        if end not in ("png", "jpg"):  # Unity reads neither of the others
            with io.BytesIO() as out, Image.open(source) as image:
                image.save(out, "PNG")
                source, end = out.getvalue(), "png"
        return self._url(self._file(f"pictures/{stem}.{end}", source, _TEXTURE.format(mips=1, form=_BY_ITSELF, compression=2, filter=2)))

    def painted(self, picture) -> str:
        place = f"pictures/{picture.name}"
        self._settings(place, _TEXTURE.format(mips=0, form=_RGBA32, compression=0, filter=1))
        return self._url(place)

    def vector(self, wanted: str, text: str) -> str:
        return self._url(self._file(f"vectors/{self._called('vectors', text, wanted)}.svg", text, _VECTOR))

    def _url(self, place: str) -> str:
        return f'url("{self._reach(place)}")'

    def _note(self, text: str) -> None:
        if text not in self.design.notes:
            self.design.notes.append(text)

    # -------------------------------------------------------------------------------------------------- texts
    def text_class(self, ident: str) -> str:
        return self._called("styles", ident, "text-" + ident)

    def _lettering(self, ident: str, style) -> dict[str, str]:
        face = style.face
        font = ({"-unity-font-definition": self._url(self._file("fonts/" + face.name, face.source))} if face.embeddable
                else {f"--studio-font-{what}": json.dumps(said, ensure_ascii=False) for what, said in (("family", face.family), ("style", face.style))})
        if not face.embeddable:
            self._note(tr("字体 {font} 的授权不允许随游戏分发，没有放进来：电脑上装了它才会用它显示，否则用 Unity 的默认字体。自己取得授权后，把字体文件放进工程，在 {file} 里把 {named} 换成指向它的 {property}",
                          font=face.family, file=f"`{STYLES}`", named="`--studio-font-family`", property="`-unity-font-definition`"))
        if style.size % 1:
            self.design.notes.append(tr("Unity 只有整像素的字号，{size} 会取最近的整数，文字会略宽或略窄：{style}", size=number(style.size), style=ident))
        return {**font, "font-size": px(style.size), "--studio-line-height": number(style.line), **({"--studio-letter-spacing": number(style.spacing)} if style.spacing else {})}

    # -------------------------------------------------------------------------------------------------- prefabs
    def _prefab(self, stem: str, screen, nodes: dict[str, str]) -> None:
        aims = {(node["id"], way): target for node in walk(screen.root) for way, target in (node.get("focus") or {}).items()}
        for (here, way), target in list(aims.items()):
            if way == "next":
                aims.setdefault((target, "previous"), here)
        links = "".join(f"\n  - from: {unity_text(nodes[here])}\n    way: {WAYS[way]}\n    to: {unity_text(nodes[target])}" for (here, way), target in aims.items())
        sizes = "".join(f"\n  - {{x: {round(width)}, y: {round(height)}}}" for width, height in screen.sizes)
        texts = f"{{fileID: 4900000, guid: {self._guid(TEXTS)}, type: 3}}" if self.design.texts else "{fileID: 0}"
        self._file(f"{stem}.prefab", _PREFAB.format(name=unity_text(stem), panel=self._guid(PANEL), uxml=self._guid(f"{stem}.uxml"), script=self._shared("StudioScreen.cs"), sizes=sizes, texts=texts,
                                                    focus=unity_text(nodes[screen.focus]) if screen.focus else "", links=links or " []"))


def panel_at(panel: bytes, name: str, above: int) -> bytes:
    """The Panel.asset of a package under another name, for screens that lie over those of every panel with a lower `above`."""
    return panel.replace(b"\n  m_Name: Panel\n", f"\n  m_Name: {name}\n".encode()).replace(b"\n  m_SortingOrder: 0\n", f"\n  m_SortingOrder: {above}\n".encode())


def _reference(place: str, guid: str) -> str:
    """How Unity writes a reference in UXML and USS, without the path, which it would only take as a hint: relative ones do not
    work for it in a folder whose name is not in Latin letters."""
    file = PurePosixPath(place)
    return f"?fileID={MAIN[file.suffix]}&guid={guid}&type=3#{file.stem}"


def _is_sheer(spot: abilities.Spot) -> bool:
    """Whether what is behind the node shines through some of its paint."""
    def sheer(value) -> bool:
        if isinstance(value, str):
            return value.startswith("#") and value[7:] not in ("00", "FF")
        if isinstance(value, dict):
            return any(map(sheer, value.values())) or value.get("blur", 0) > 0 or len({tone[7:] for _, tone in value.get("stops", ())}) > 1
        return isinstance(value, list) and any(map(sheer, value))

    painted = ("fill", "stroke", "shadow", "color", "ink", "tint", "outline", "placeholderColor", "track", "bar", "thumb", "paths")
    return any(0 < value < 1 for value in spot.every("opacity")) or any(sheer(value) for field in painted for value in spot.every(field))


def _word(name: str) -> str:
    """A name that can be a class: one that begins with a digit cannot."""
    return name if name[0].isalpha() or name[0] == "_" else "_" + name


def _told_apart(root: Element) -> Element:
    """Children of one element that would have the same name get different ones."""
    for element in root.walk():
        taken: set[str] = set()
        for child in element.children:
            if child.name:
                child.name = next(one for one in (child.name, *(f"{child.name}_{i}" for i in range(2, len(taken) + 3))) if one not in taken)
                taken.add(child.name)
    return root


def _paths(root: Element, templates: set[Element]) -> dict[str, str]:
    """How StudioScreen.Find reaches every node: by its name behind those of the instances it lies in, and of more that it lies in
    where that alone would find another one."""
    above = {child: element for element in root.walk() for child in element.children}

    def within(element, wanted):
        for child in element.children:
            if child.name == wanted:
                return child
            if child not in templates and (found := within(child, wanted)):
                return found
        return None

    def leads(path, target):
        at = Element("", "", children=[root])
        for one in path:
            at = at and within(at, one.name)
        return at is target

    out = {}
    for target in root.walk():
        if target.id is None:
            continue
        around, one = [], target
        while one := above.get(one):
            around.insert(0, one)
        named = [one for one in around if one.name]
        kept = {one for one in named if one.of}
        spare = [one for one in reversed(named) if one not in kept]
        while not leads([*(one for one in named if one in kept), target], target) and spare:
            kept.add(spare.pop(0))
        out[target.id] = "/".join(one.name for one in (*(one for one in named if one in kept), target))
    return out


# -------------------------------------------------------------------------------------------------------------- what Unity writes itself
_TEXTURE = """TextureImporter:
  serializedVersion: 13
  mipmaps:
    mipMapMode: 0
    enableMipMap: {mips}
    sRGBTexture: 1
  textureSettings:
    serializedVersion: 2
    filterMode: {filter}
    aniso: 1
    mipBias: 0
    wrapU: 1
    wrapV: 1
    wrapW: 1
  nPOTScale: 0
  maxTextureSize: 16384
  alphaUsage: 1
  alphaIsTransparency: 1
  textureType: 0
  textureShape: 1
  platformSettings:
  - serializedVersion: 4
    buildTarget: DefaultTexturePlatform
    maxTextureSize: 16384
    resizeAlgorithm: 0
    textureFormat: {form}
    textureCompression: {compression}
    compressionQuality: 50
    overridden: 0
"""
# Without a word about it, a picture that is not compressed and lets nothing through has no alpha, and UI Toolkit shows such a one
# too light in a project in linear color space.
_BY_ITSELF, _RGBA32 = -1, 4
_VECTOR = """ScriptedImporter:
  serializedVersion: 2
  script: {fileID: 12408, guid: 0000000000000000e000000000000000, type: 0}
  svgType: 3
  svgPixelsPerUnit: 100
  gradientResolution: 64
  preserveViewport: 1
  tessellationMode: 1
  predefinedResolutionIndex: 1
  targetResolution: 1080
  resolutionMultiplier: 1
  stepDistance: 10
  samplingStepDistance: 100
"""
_PANEL = """%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!114 &11400000
MonoBehaviour:
  m_ObjectHideFlags: 0
  m_GameObject: {{fileID: 0}}
  m_Enabled: 1
  m_EditorHideFlags: 0
  m_Script: {{fileID: 19101, guid: 0000000000000000e000000000000000, type: 0}}
  m_Name: Panel
  m_EditorClassIdentifier: UnityEngine.dll::UnityEngine.UIElements.PanelSettings
  themeUss: {{fileID: -4733365628477956816, guid: {theme}, type: 3}}
  m_ScaleMode: 2
  m_ReferenceSpritePixelsPerUnit: 100
  m_PixelsPerUnit: 100
  m_Scale: 1
  m_ReferenceDpi: 96
  m_FallbackDpi: 96
  m_ReferenceResolution: {{x: {width}, y: {height}}}
  m_ScreenMatchMode: 2
  m_SortingOrder: 0
  m_ClearDepthStencil: 1
  m_AtlasBlitShader: {{fileID: 9101, guid: 0000000000000000f000000000000000, type: 0}}
  m_DefaultShader: {{fileID: 9100, guid: 0000000000000000f000000000000000, type: 0}}
  m_RuntimeGaussianBlurShader: {{fileID: 20300, guid: 0000000000000000f000000000000000, type: 0}}
  m_RuntimeColorEffectShader: {{fileID: 20301, guid: 0000000000000000f000000000000000, type: 0}}
  m_SDFShader: {{fileID: 19011, guid: 0000000000000000f000000000000000, type: 0}}
  m_BitmapShader: {{fileID: 9001, guid: 0000000000000000f000000000000000, type: 0}}
  m_SpriteShader: {{fileID: 19012, guid: 0000000000000000f000000000000000, type: 0}}
  forceGammaRendering: 0
"""
_PREFAB = """%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!1 &3025802214702045767
GameObject:
  m_ObjectHideFlags: 0
  serializedVersion: 6
  m_Component:
  - component: {{fileID: 2581552890016429675}}
  - component: {{fileID: 5011684295449889604}}
  - component: {{fileID: 8320638437690016825}}
  m_Layer: 0
  m_Name: {name}
  m_TagString: Untagged
  m_IsActive: 1
--- !u!4 &2581552890016429675
Transform:
  m_ObjectHideFlags: 0
  m_GameObject: {{fileID: 3025802214702045767}}
  serializedVersion: 2
  m_LocalRotation: {{x: 0, y: 0, z: 0, w: 1}}
  m_LocalPosition: {{x: 0, y: 0, z: 0}}
  m_LocalScale: {{x: 1, y: 1, z: 1}}
  m_Children: []
  m_Father: {{fileID: 0}}
--- !u!114 &5011684295449889604
MonoBehaviour:
  m_ObjectHideFlags: 0
  m_GameObject: {{fileID: 3025802214702045767}}
  m_Enabled: 1
  m_Script: {{fileID: 19102, guid: 0000000000000000e000000000000000, type: 0}}
  m_EditorClassIdentifier: UnityEngine.dll::UnityEngine.UIElements.UIDocument
  m_PanelSettings: {{fileID: 11400000, guid: {panel}, type: 2}}
  m_ParentUI: {{fileID: 0}}
  sourceAsset: {{fileID: 9197481963319205126, guid: {uxml}, type: 3}}
  m_SortingOrder: 0
--- !u!114 &8320638437690016825
MonoBehaviour:
  m_ObjectHideFlags: 0
  m_GameObject: {{fileID: 3025802214702045767}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {script}, type: 3}}
  m_EditorClassIdentifier: AssetStudio.Ui::AssetStudio.Ui.StudioScreen
  sizes:{sizes}
  scaled: 1
  focus: {focus}
  links:{links}
  texts: {texts}
  language: 
"""
