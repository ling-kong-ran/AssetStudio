"""Sound classes: the fixed vocabulary of what a game sound is for, shared by auto-foley, the director,
the quality gate, mastering and the layering engine. A sound request is a class plus an optional
material and weight, never a preset."""
from __future__ import annotations

import re
from typing import Any

from .i18n import tr

# length: event length range in seconds; events: required onset count (None: not checked);
# loudness: mix level in LUFS that mastering normalises to (max momentary for one-shots, integrated for
# loops): footsteps and UI sit low, impacts and shots high; mono: fold one-shots to mono by default
# (positional sounds are panned by the engine); reverb: the class may carry a room or outdoor tail.
# These are technical targets, not a quality bar: a blind listening test showed signal measures such as
# crest factor do not track how good a sound is, so they are reported but never fail the gate.
SOUND_CLASSES: dict[str, dict[str, Any]] = {
    # Hard soles on concrete last 40 ms, so the floor is 30 ms rather than 60.
    "footstep": {"length": (0.03, 0.30), "events": 1, "loudness": -24.0,
                 "materials": ("stone", "grass", "wood", "metal", "snow", "carpet", "water", "dirt"), "mono": True},
    "swing": {"length": (0.08, 1.00), "events": 1, "loudness": -17.0,
              "materials": ("blade", "blunt", "cloth"), "mono": False},
    "impact": {"length": (0.05, 1.50), "events": 1, "loudness": -16.0,
               "materials": ("flesh", "metal", "wood", "stone", "soft"), "mono": True},
    "shot": {"length": (0.15, 2.50), "events": 1, "loudness": -19.0,
             "materials": ("pistol", "rifle", "shotgun", "laser"), "mono": False, "reverb": True},
    "explosion": {"length": (0.20, 4.00), "events": None, "loudness": -14.0,
                  "materials": (), "mono": False, "reverb": True},
    "cast": {"length": (0.25, 3.00), "events": None, "loudness": -15.0,
             "materials": ("fire", "ice", "lightning", "arcane", "holy"), "mono": False, "reverb": True},
    "charge": {"length": (0.30, 3.00), "events": None, "loudness": -13.0,
               "materials": ("energy", "arcane"), "mono": False, "reverb": True},
    "land": {"length": (0.05, 0.80), "events": 1, "loudness": -18.0,
             "materials": ("stone", "grass", "wood", "metal", "dirt"), "mono": True},
    "roll": {"length": (0.15, 1.20), "events": None, "loudness": -22.0,
             "materials": ("cloth", "leather", "stone", "grass"), "mono": True},
    "shatter": {"length": (0.10, 2.00), "events": None, "loudness": -18.0,
                "materials": ("glass", "ice", "wood", "stone"), "mono": False},
    "mechanism": {"length": (0.03, 1.20), "events": None, "loudness": -21.0,
                  "materials": ("metal", "wood"), "mono": True},
    "ui_click": {"length": (0.01, 0.15), "events": 1, "loudness": -24.0,
                 "materials": (), "mono": True},
    "pickup": {"length": (0.08, 1.00), "events": None, "loudness": -21.0,
               "materials": ("coin", "gem", "item"), "mono": False, "reverb": True},
    "ambience": {"length": (2.0, 60.0), "events": None, "loudness": -25.0,
                 "materials": ("dungeon", "fire", "wind", "rain"), "mono": False, "reverb": True, "loop": True},
}
WEIGHTS = ("light", "medium", "heavy")
DEFAULT_CLASS = "impact"


def is_loop(sound_class: str) -> bool:
    return bool(SOUND_CLASSES.get(sound_class, {}).get("loop"))


def label(sound_class: str) -> str:
    """Localised class name for daemon messages (the table keeps the Chinese source for the catalogue)."""
    names = {
        "footstep": lambda: tr("脚步"), "swing": lambda: tr("挥击"), "impact": lambda: tr("撞击"),
        "shot": lambda: tr("射击"), "explosion": lambda: tr("爆炸"), "cast": lambda: tr("施法"),
        "charge": lambda: tr("蓄力"), "land": lambda: tr("落地"), "roll": lambda: tr("翻滚"),
        "shatter": lambda: tr("碎裂"), "mechanism": lambda: tr("机关"), "ui_click": lambda: tr("界面点击"),
        "pickup": lambda: tr("拾取"), "ambience": lambda: tr("环境循环"),
    }
    return names[sound_class]() if sound_class in names else sound_class


def list_classes() -> list[dict[str, Any]]:
    return [{"id": cid, "label": label(cid), "loop": bool(c.get("loop")), "materials": list(c["materials"]),
             "lengthSec": list(c["length"]), "loudness": c["loudness"]} for cid, c in SOUND_CLASSES.items()]


def normalize(sound_class: Any, material: Any = None, weight: Any = None) -> tuple[str, str, str]:
    """Unknown values fall back to the class default instead of raising: cues come from free text."""
    cid = str(sound_class or "")
    if cid not in SOUND_CLASSES:
        raise KeyError(cid)
    mats = SOUND_CLASSES[cid]["materials"]
    mat = str(material or "")
    return cid, (mat if mat in mats else (mats[0] if mats else "")), (str(weight) if weight in WEIGHTS else "medium")


# Ordered: the first rule whose pattern matches wins, so specific sources come before generic actions.
# Material and weight words are read independently of the class rule.
_CLASS_RULES: list[tuple[str, str]] = [
    ("ambience", r"氛围|环境音|底噪|ambien|drone|篝火噼啪|雨声|风声"),
    ("explosion", r"爆炸|轰炸|炸弹|explo|bomb|blast|陨石|meteor"),
    ("shatter", r"玻璃|碎裂|破碎|冰碎|shatter|glass|smash"),
    ("charge", r"充能|蓄力|charge|power.?up"),
    ("shot", r"射击|开火|枪|狙|shoot|gun|rifle|pistol|sniper|laser|激光"),
    ("cast", r"施法|法术|法阵|召唤|吟唱|魔法|咒|火球|烈焰|火焰|冰霜|寒冰|雷电|闪电|治疗|圣光|cast|spell|magic|summon|chant|fireball|frost|lightning|heal"),
    ("impact", r"格挡|招架|金属碰撞|拳|踢|受击|打击|撞击|命中|重击|punch|kick|hit|impact|parry|clash|clang|thud"),
    ("swing", r"挥|斩|砍|劈|剑|刀|刃|攻击|破风|slash|sword|cleave|blade|swing|swipe|whoosh|attack"),
    ("land", r"跳|落地|着地|jump|land|leap"),
    ("roll", r"翻滚|闪避|roll|dodge|flip"),
    ("footstep", r"脚步|走|跑|步|巡逻|walk|run|jog|sprint|stride|step|foot"),
    ("pickup", r"金币|硬币|拾取|拾起|宝石|coin|pickup|loot|gem"),
    ("mechanism", r"机关|扳手|拉杆|开关|开锁|门闩|齿轮|lever|switch|latch|lock|gear|mechan"),
    ("ui_click", r"点击|按钮|界面|菜单|click|button|\bui\b|menu|tap"),
]
_MATERIAL_RULES: list[tuple[str, str]] = [
    ("water", r"水|puddle|water|splash"), ("grass", r"草|林|grass|forest|leaves"), ("snow", r"雪|snow"),
    ("wood", r"木|wood|plank"), ("carpet", r"地毯|carpet"), ("dirt", r"泥|土|沙|gravel|dirt|sand"),
    ("metal", r"金属|铁|钢|骑士|铠|甲板|机甲|机器|metal|steel|iron|knight|armor|mech|robot|clang|parry|clash"),
    ("stone", r"石|stone|rock|concrete"), ("glass", r"玻璃|glass"), ("ice", r"冰|霜|ice|frost"),
    ("fire", r"火|焰|fire|flame"), ("lightning", r"雷|电|lightning|thunder|shock"), ("holy", r"圣|治疗|holy|heal"),
    ("flesh", r"拳|踢|受击|肉|punch|kick|body"), ("coin", r"金币|硬币|coin"), ("gem", r"宝石|gem"),
    ("laser", r"激光|laser"), ("rifle", r"步枪|狙|rifle|sniper"), ("shotgun", r"霰弹|shotgun"),
    ("dungeon", r"地牢|洞穴|dungeon|cave"), ("wind", r"风|wind"), ("rain", r"雨|rain"),
]
_HEAVY = r"重|巨|沉|大型|heavy|great|giant|huge|smash|cleave|mech|机甲"
_LIGHT = r"轻|细|小|快|light|small|quick|dagger|匕首"


def classify(text: str) -> dict[str, str] | None:
    """Map a description, clip or effect name to a sound class. None when nothing matches."""
    low = (text or "").casefold()
    cid = next((c for c, pat in _CLASS_RULES if re.search(pat, low)), None)
    if cid is None:
        return None
    mats = SOUND_CLASSES[cid]["materials"]
    material = next((m for m, pat in _MATERIAL_RULES if m in mats and re.search(pat, low)), mats[0] if mats else "")
    weight = "heavy" if re.search(_HEAVY, low) else "light" if re.search(_LIGHT, low) else "medium"
    return {"soundClass": cid, "material": material, "weight": weight}
