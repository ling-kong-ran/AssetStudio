"""AssetStudio UI Vector Studio Engine — Declarative Vector Scene Graph, Auto-Layout,
Design Tokens, AAA Game UI Templates, and Multi-Engine Exporters (SVG / UE5 UMG / Unity / Godot).

Designed for dual-mode operation:
1. AI Agents via compact MCP (`ui` domain): batch_design, token theming, tree inspection,
   live canvas screenshot feedback, and 1-click engine export.
2. Human Designers via the interactive infinite vector canvas in the Desktop UI.
"""
from __future__ import annotations

import base64
import copy
import io
import re
import zipfile
import json
import math
from pathlib import Path
import threading
import time
from typing import Any
import uuid
import xml.sax.saxutils as xmlutils

from . import damaged_files, turn_work
from .i18n import tr
from .store import Problem, Store


# ============================================================================
# 1. Built-in Crisp Game Vector Icon Library (24x24 viewBox SVG paths)
# ============================================================================

VECTOR_ICONS: dict[str, str] = {
    "rifle": "M2 13h14l2-2h4v2h-3l-2 2h-4l-1 4h-2l1-4H7l-2 3H3l1-3H2v-2zm5-3h7v2H7v-2z",
    "pistol": "M3 9h14l2 2v2h-6l-2 6H8l1.5-6H5L3 11V9zm10 0V7h3v2h-3z",
    "melee": "M19 3l2 2-9 9 2 2-1.5 1.5-2-2-3.5 3.5L5 21l-2-2 2-2 3.5-3.5-2-2L8 10l2 2 9-9z",
    "grenade": "M10 3h4v2h2l1 2-1.5 1.5A6 6 0 1 1 8.5 8.5L10 7V3zm2 7a4 4 0 1 0 0 8 4 4 0 0 0 0-8z",
    "medkit": "M9 4h6a1 1 0 0 1 1 1v2h4a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1h4V5a1 1 0 0 1 1-1zm1 3h4V6h-4v1zm1 3v2H9v2h2v2h2v-2h2v-2h-2v-2h-2z",
    "optic": "M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16zm0 2a6 6 0 1 1 0 12 6 6 0 0 1 0-12zm-1 2v3H8v2h3v3h2v-3h3v-2h-3V8h-2z",
    "helmet": "M12 4a8 8 0 0 0-8 8v5h4v-3h8v3h4v-5a8 8 0 0 0-8-8zm-4 7a4 4 0 0 1 8 0H8z",
    "armor": "M7 4l5 2 5-2 3 4-2 3v9H6v-9L4 8l3-4zm2 5v8h6V9l-3 1.2L9 9z",
    "backpack": "M8 6a4 4 0 0 1 8 0h2a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h2zm2 0h4a2 2 0 0 0-4 0zm-2 6v5h8v-5H8z",
    "shield": "M12 3l8 3v6c0 5-3.4 8.7-8 10-4.6-1.3-8-5-8-10V6l8-3zm0 2.2L6 7.4V12c0 3.8 2.5 6.8 6 7.9 3.5-1.1 6-4.1 6-7.9V7.4l-6-2.2z",
    "heart": "M12 20.5l-1.4-1.3C5.4 14.6 2 11.5 2 7.8 2 5 4.2 3 7 3c1.7 0 3.4.8 4.4 2.1L12 5.9l.6-.8C13.6 3.8 15.3 3 17 3c2.8 0 5 2 5 4.8 0 3.7-3.4 6.8-8.6 11.4L12 20.5z",
    "bolt": "M13 2L4 14h6l-1 8 9-12h-6l1-8z",
    "droplet": "M12 2.5C12 2.5 5 10 5 14.5a7 7 0 1 0 14 0C19 10 12 2.5 12 2.5z",
    "flame": "M12 2c2 3.2 5 5.4 5 10a5 5 0 1 1-10 0c0-2.1.9-4.1 2.2-5.6-.1 1.6.7 2.8 1.6 3.2C10.5 6.8 11 4.4 12 2z",
    "radiation": "M12 10a2 2 0 1 0 0 4 2 2 0 0 0 0-4zm-6.5-4.2l3.8 4.4a3.5 3.5 0 0 0-1.3 2.8H2.2a9.8 9.8 0 0 1 3.3-7.2zm13 0a9.8 9.8 0 0 1 3.3 7.2h-5.8a3.5 3.5 0 0 0-1.3-2.8l3.8-4.4zM9.2 15.6a3.5 3.5 0 0 0 5.6 0l2.9 5A9.8 9.8 0 0 1 6.3 20.6l2.9-5z",
    "compass": "M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zm4.2 5.8l-2.1 6.3-6.3 2.1 2.1-6.3 6.3-2.1z",
    "hammer": "M14 3l7 7-2.5 2.5-2-2L8 19l-3-3 8.5-8.5-2-2L14 3z",
    "wrench": "M21 6.5a5.5 5.5 0 0 1-7.5 5.1L6.6 18.5a2 2 0 1 1-2.8-2.8l6.9-6.9A5.5 5.5 0 0 1 17.5 3l-3 3 2.5 2.5 3-3c.6.9 1 2 1 3z",
    "pickaxe": "M14 4c3 0 6 1.5 7 4l-2 2c-1-1.5-2.5-2.5-4.5-2.8L6 20l-2-2 8.5-12.5C11 5.2 9.5 6 8 7.5L6 5.5C8 3.8 11 4 14 4z",
    "blueprint": "M4 4h16v16H4V4zm2 2v12h12V6H6zm2 2h8v2H8V8zm0 4h5v2H8v-2zm0 4h8v1H8v-1z",
    "lock": "M7 10V7a5 5 0 0 1 10 0v3h2v10H5V10h2zm2 0h6V7a3 3 0 0 0-6 0v3zm2 4v3h2v-3h-2z",
    "c4": "M4 7h16v10H4V7zm3 2v6h10V9H7zm2 2h6v2H9v-2z",
    "bandage": "M5 9l4-4 10 10-4 4L5 9zm4-1l1.5 1.5-1.5 1.5L7.5 9.5 9 8zm4 4l1.5 1.5-1.5 1.5-1.5-1.5L13 12z",
    "crosshair": "M11 2h2v3.1A7 7 0 0 1 18.9 11H22v2h-3.1A7 7 0 0 1 13 18.9V22h-2v-3.1A7 7 0 0 1 5.1 13H2v-2h3.1A7 7 0 0 1 11 5.1V2zm1 5a5 5 0 1 0 0 10 5 5 0 0 0 0-10z",
    "star": "M12 2l2.9 6.3 6.9.8-5.1 4.7 1.4 6.8L12 17.3 5.9 20.6l1.4-6.8-5.1-4.7 6.9-.8L12 2z",
    "diamond": "M12 2l10 10-10 10L2 12 12 2zm0 3.2L5.2 12 12 18.8 18.8 12 12 5.2z",
    "gear": "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zm-1.5-6h3l.6 2.5c.7.2 1.3.5 1.9.9l2.3-1.2 2.1 2.1-1.2 2.3c.4.6.7 1.2.9 1.9L22 10.5v3l-2.5.6c-.2.7-.5 1.3-.9 1.9l1.2 2.3-2.1 2.1-2.3-1.2c-.6.4-1.2.7-1.9.9L13.5 22h-3l-.6-2.5a7.3 7.3 0 0 1-1.9-.9l-2.3 1.2-2.1-2.1 1.2-2.3a7.3 7.3 0 0 1-.9-1.9L2 13.5v-3l2.5-.6c.2-.7.5-1.3.9-1.9L4.2 5.7l2.1-2.1 2.3 1.2c.6-.4 1.2-.7 1.9-.9L10.5 2z",
    "leaf": "M20 4C11 4 5 9 4 20c5-1 11-3 14-8 1.4-2.3 2-5.1 2-8zm-9 11c2.5-2.5 5-5 7-7-3 1.5-6 3.8-8.5 6.5L11 15z",
    "ammo": "M6 19V9l2-5 2 5v10H6zm8 0V9l2-5 2 5v10h-4z",
    "door": "M5 3h14v18H5V3zm2 2v14h10V5H7zm7 6h2v2h-2v-2z",
    "wall": "M3 4h18v16H3V4zm2 2v3h6V6H5zm8 0v3h6V6h-6zM5 11v3h3v-3H5zm5 0v3h6v-3h-6zm8 0v3h1v-3h-1zM5 16v2h6v-2H5zm8 0v2h6v-2h-6z",
    "skull": "M12 3a8 8 0 0 0-8 8c0 3 1.6 5.5 4 6.8V21h8v-3.2c2.4-1.3 4-3.8 4-6.8a8 8 0 0 0-8-8zm-3 8a1.5 1.5 0 1 1 0 3 1.5 1.5 0 0 1 0-3zm6 0a1.5 1.5 0 1 1 0 3 1.5 1.5 0 0 1 0-3z",
    "potion": "M9 3h6v2h-1v3.2l4.8 8.3A3 3 0 0 1 16.2 21H7.8a3 3 0 0 1-2.6-4.5L10 8.2V5H9V3z",
}


# ============================================================================
# 2. Curated Game UI Design Token Themes
# ============================================================================

UI_THEMES: dict[str, dict[str, Any]] = {
    "tactical_slate": {
        "id": "tactical_slate",
        "name": "末日废土 · Tactical Slate",
        "desc": "深石板蓝灰毛玻璃 + 1px 极细边框 + 米白高亮激活胶囊（《末日重启》风格）",
        "tokens": {
            "bg": "#0C1016",
            "surface": "rgba(18, 24, 34, 0.86)",
            "surfaceAlt": "rgba(26, 34, 48, 0.92)",
            "glass": "rgba(15, 21, 30, 0.74)",
            "border": "rgba(186, 204, 228, 0.16)",
            "borderStrong": "rgba(218, 228, 242, 0.34)",
            "accent": "#E8DFC8",
            "accentSoft": "rgba(232, 223, 200, 0.16)",
            "accentText": "#11161F",
            "text": "#ECF1F8",
            "textMuted": "#8B98AB",
            "danger": "#E05252",
            "success": "#58C88A",
            "warning": "#E6A94C",
            "info": "#5EB2E8",
            "radiusSm": 4,
            "radiusMd": 8,
            "radiusLg": 12,
            "fontFamily": "Inter, 'PingFang SC', 'Microsoft YaHei', sans-serif",
            "monoFont": "'JetBrains Mono', ui-monospace, monospace",
        },
    },
    "cyber_neon": {
        "id": "cyber_neon",
        "name": "赛博霓虹 · Cyber HUD",
        "desc": "暗夜深空底 + 电光青/霓虹品红扫描描边 + 等宽战术读数",
        "tokens": {
            "bg": "#070912",
            "surface": "rgba(12, 18, 34, 0.88)",
            "surfaceAlt": "rgba(18, 28, 52, 0.92)",
            "glass": "rgba(10, 16, 30, 0.72)",
            "border": "rgba(34, 211, 238, 0.24)",
            "borderStrong": "rgba(34, 211, 238, 0.56)",
            "accent": "#22D3EE",
            "accentSoft": "rgba(34, 211, 238, 0.18)",
            "accentText": "#061018",
            "text": "#ECFEFF",
            "textMuted": "#7DD3FC",
            "danger": "#F43F5E",
            "success": "#34D399",
            "warning": "#FBBF24",
            "info": "#A855F7",
            "radiusSm": 2,
            "radiusMd": 4,
            "radiusLg": 6,
            "fontFamily": "Inter, 'PingFang SC', 'Microsoft YaHei', sans-serif",
            "monoFont": "'JetBrains Mono', ui-monospace, monospace",
        },
    },
    "dark_fantasy": {
        "id": "dark_fantasy",
        "name": "暗黑奇幻 · Dark Fantasy",
        "desc": "黑曜石暗底 + 圣金徽章描边 + 羊皮暖白高级史诗排版",
        "tokens": {
            "bg": "#0F0C0A",
            "surface": "rgba(26, 20, 17, 0.90)",
            "surfaceAlt": "rgba(38, 29, 24, 0.94)",
            "glass": "rgba(22, 16, 13, 0.78)",
            "border": "rgba(212, 175, 106, 0.24)",
            "borderStrong": "rgba(212, 175, 106, 0.52)",
            "accent": "#D4AF6A",
            "accentSoft": "rgba(212, 175, 106, 0.18)",
            "accentText": "#18110A",
            "text": "#F5ECE0",
            "textMuted": "#A89882",
            "danger": "#DC4C4C",
            "success": "#63B878",
            "warning": "#E8A646",
            "info": "#7AA4D8",
            "radiusSm": 3,
            "radiusMd": 6,
            "radiusLg": 10,
            "fontFamily": "'Noto Serif SC', Georgia, 'Microsoft YaHei', serif",
            "monoFont": "'JetBrains Mono', ui-monospace, monospace",
        },
    },
    "clean_scifi": {
        "id": "clean_scifi",
        "name": "星际极简 · Clean Sci-Fi",
        "desc": "深海钛灰 + 冰蓝高亮胶囊 + 极细航空级网格系统",
        "tokens": {
            "bg": "#0B111A",
            "surface": "rgba(17, 25, 38, 0.88)",
            "surfaceAlt": "rgba(25, 36, 54, 0.92)",
            "glass": "rgba(14, 22, 34, 0.72)",
            "border": "rgba(148, 184, 230, 0.18)",
            "borderStrong": "rgba(96, 165, 250, 0.45)",
            "accent": "#60A5FA",
            "accentSoft": "rgba(96, 165, 250, 0.18)",
            "accentText": "#07111E",
            "text": "#F1F5F9",
            "textMuted": "#94A3B8",
            "danger": "#F87171",
            "success": "#4ADE80",
            "warning": "#FBBF24",
            "info": "#38BDF8",
            "radiusSm": 4,
            "radiusMd": 8,
            "radiusLg": 12,
            "fontFamily": "Inter, 'PingFang SC', 'Microsoft YaHei', sans-serif",
            "monoFont": "'JetBrains Mono', ui-monospace, monospace",
        },
    },
}


# ============================================================================
# 3. Built-in AAA Game UI Vector Templates (100% Editable ASTs)
# ============================================================================

def _top_nav_bar(active_tab: str, id_prefix: str) -> dict[str, Any]:
    tabs = ["物品栏", "属性与技能", "制作", "蓝图", "日志", "设置"]
    children: list[dict[str, Any]] = []
    for idx, label in enumerate(tabs):
        is_active = label == active_tab
        children.append(
            {
                "id": f"{id_prefix}_tab_{idx}",
                "type": "frame",
                "name": f"Tab · {label}",
                "layout": "horizontal",
                "align": "center",
                "justify": "center",
                "padding": [6, 16, 6, 16],
                "height": 30,
                "fill": "$accent" if is_active else "transparent",
                "stroke": "$border" if not is_active else "none",
                "strokeWidth": 1 if not is_active else 0,
                "radius": "$radiusSm",
                "children": [
                    {
                        "id": f"{id_prefix}_tab_{idx}_lbl",
                        "type": "text",
                        "name": label,
                        "text": label,
                        "fontSize": 12,
                        "fontWeight": 700 if is_active else 500,
                        "color": "$accentText" if is_active else "$textMuted",
                    }
                ],
            }
        )
    return {
        "id": f"{id_prefix}_topbar",
        "type": "frame",
        "name": "顶部主导航栏",
        "layout": "horizontal",
        "align": "center",
        "justify": "between",
        "width": "100%",
        "height": 46,
        "padding": [0, 18, 0, 18],
        "fill": "$surface",
        "stroke": "$border",
        "strokeWidth": 1,
        "radius": "$radiusMd",
        "children": [
            {
                "id": f"{id_prefix}_nav_group",
                "type": "frame",
                "name": "标签组",
                "layout": "horizontal",
                "align": "center",
                "gap": 8,
                "children": children,
            },
            {
                "id": f"{id_prefix}_nav_esc",
                "type": "text",
                "name": "退出提示",
                "text": "ESC 关闭",
                "fontSize": 11,
                "fontWeight": 600,
                "mono": True,
                "color": "$textMuted",
            },
        ],
    }


def _build_artboard_inventory(x: int = 0, y: int = 0) -> dict[str, Any]:
    return {
        "id": "ab_inventory",
        "name": "01 · 物品栏与毛玻璃装备",
        "x": x,
        "y": y,
        "width": 960,
        "height": 540,
        "backdrop": "factory",
        "root": {
            "id": "inv_root",
            "type": "frame",
            "name": "物品栏画板",
            "layout": "vertical",
            "width": 960,
            "height": 540,
            "padding": 18,
            "gap": 12,
            "fill": "$glass",
            "blur": 14,
            "stroke": "$border",
            "strokeWidth": 1,
            "radius": "$radiusLg",
            "children": [
                _top_nav_bar("物品栏", "inv"),
                {
                    "id": "inv_body",
                    "type": "frame",
                    "name": "主工作区",
                    "layout": "horizontal",
                    "width": "100%",
                    "flex": 1,
                    "gap": 14,
                    "children": [
                        {
                            "id": "inv_left",
                            "type": "frame",
                            "name": "左侧装备与快捷轮盘",
                            "layout": "vertical",
                            "width": 440,
                            "height": "100%",
                            "padding": 14,
                            "gap": 10,
                            "fill": "$surface",
                            "stroke": "$border",
                            "strokeWidth": 1,
                            "radius": "$radiusMd",
                            "children": [
                                {
                                    "id": "inv_left_head",
                                    "type": "frame",
                                    "name": "装备标题栏",
                                    "layout": "horizontal",
                                    "justify": "between",
                                    "align": "center",
                                    "width": "100%",
                                    "children": [
                                        {
                                            "id": "inv_left_title",
                                            "type": "text",
                                            "name": "装备标题",
                                            "text": "个人装备 · LOADOUT",
                                            "fontSize": 13,
                                            "fontWeight": 700,
                                            "color": "$text",
                                        },
                                        {
                                            "id": "inv_left_badge",
                                            "type": "text",
                                            "name": "护甲值",
                                            "text": "护甲 68 · 抗辐射 42%",
                                            "fontSize": 11,
                                            "mono": True,
                                            "color": "$accent",
                                        },
                                    ],
                                },
                                {
                                    "id": "inv_equip_split",
                                    "type": "frame",
                                    "name": "装备槽与快捷轮盘",
                                    "layout": "horizontal",
                                    "align": "center",
                                    "justify": "between",
                                    "width": "100%",
                                    "flex": 1,
                                    "gap": 10,
                                    "children": [
                                        {
                                            "id": "inv_equip_slots",
                                            "type": "slot_grid",
                                            "name": "护甲装备槽",
                                            "columns": 2,
                                            "rows": 3,
                                            "slotSize": 66,
                                            "gap": 8,
                                            "cells": [
                                                {"index": 0, "label": "战术头盔", "icon": "helmet", "active": True},
                                                {"index": 1, "label": "夜视仪", "icon": "optic"},
                                                {"index": 2, "label": "防弹衣", "icon": "armor", "active": True},
                                                {"index": 3, "label": "战术背包", "icon": "backpack"},
                                                {"index": 4, "label": "主武器", "icon": "rifle", "rarity": "epic"},
                                                {"index": 5, "label": "副武器", "icon": "pistol"},
                                            ],
                                        },
                                        {
                                            "id": "inv_quick_wheel",
                                            "type": "radial",
                                            "name": "已装备快捷轮盘",
                                            "size": 244,
                                            "innerRadius": 44,
                                            "outerRadius": 108,
                                            "centerTitle": "TR15",
                                            "centerSubtitle": "5.56mm · 30发",
                                            "activeIndex": 0,
                                            "slices": [
                                                {"label": "步枪", "icon": "rifle", "badge": "1"},
                                                {"label": "手枪", "icon": "pistol", "badge": "2"},
                                                {"label": "近战", "icon": "melee", "badge": "3"},
                                                {"label": "手雷", "icon": "grenade", "badge": "4"},
                                                {"label": "医疗包", "icon": "medkit", "badge": "5"},
                                                {"label": "绷带", "icon": "bandage", "badge": "6"},
                                            ],
                                        },
                                    ],
                                },
                            ],
                        },
                        {
                            "id": "inv_right",
                            "type": "frame",
                            "name": "右侧随身物资背包",
                            "layout": "vertical",
                            "flex": 1,
                            "height": "100%",
                            "padding": 14,
                            "gap": 10,
                            "fill": "$surface",
                            "stroke": "$border",
                            "strokeWidth": 1,
                            "radius": "$radiusMd",
                            "children": [
                                {
                                    "id": "inv_right_head",
                                    "type": "frame",
                                    "name": "背包标题与负重",
                                    "layout": "horizontal",
                                    "justify": "between",
                                    "align": "center",
                                    "width": "100%",
                                    "children": [
                                        {
                                            "id": "inv_bag_title",
                                            "type": "text",
                                            "name": "随身物资",
                                            "text": "随身物资 · BACKPACK",
                                            "fontSize": 13,
                                            "fontWeight": 700,
                                            "color": "$text",
                                        },
                                        {
                                            "id": "inv_bag_weight",
                                            "type": "text",
                                            "name": "负重读数",
                                            "text": "40.6 / 50.0 kg  [整理]",
                                            "fontSize": 11,
                                            "mono": True,
                                            "color": "$warning",
                                        },
                                    ],
                                },
                                {
                                    "id": "inv_bag_grid",
                                    "type": "slot_grid",
                                    "name": "6×5 随身背包网格",
                                    "columns": 6,
                                    "rows": 5,
                                    "slotSize": 66,
                                    "gap": 7,
                                    "cells": [
                                        {"index": 0, "label": "TR15", "icon": "rifle", "qty": 1, "active": True, "rarity": "epic"},
                                        {"index": 1, "label": "5.56弹", "icon": "ammo", "qty": 120},
                                        {"index": 2, "label": "急救箱", "icon": "medkit", "qty": 3, "rarity": "rare"},
                                        {"index": 3, "label": "绷带", "icon": "bandage", "qty": 8},
                                        {"index": 4, "label": "破片雷", "icon": "grenade", "qty": 4},
                                        {"index": 5, "label": "采矿镐", "icon": "pickaxe", "qty": 1},
                                        {"index": 6, "label": "建筑锤", "icon": "hammer", "qty": 1},
                                        {"index": 7, "label": "密码锁", "icon": "lock", "qty": 2},
                                        {"index": 8, "label": "C4炸药", "icon": "c4", "qty": 2, "rarity": "legendary"},
                                        {"index": 9, "label": "图纸", "icon": "blueprint", "qty": 5},
                                        {"index": 10, "label": "净水", "icon": "droplet", "qty": 6},
                                        {"index": 11, "label": "电池", "icon": "bolt", "qty": 4},
                                    ],
                                },
                            ],
                        },
                    ],
                },
                {
                    "id": "inv_vitals",
                    "type": "frame",
                    "name": "底部五维生存状态条",
                    "layout": "horizontal",
                    "width": "100%",
                    "height": 46,
                    "padding": [8, 14, 8, 14],
                    "gap": 14,
                    "align": "center",
                    "fill": "$surface",
                    "stroke": "$border",
                    "strokeWidth": 1,
                    "radius": "$radiusMd",
                    "children": [
                        {"id": "inv_hp", "type": "progress", "name": "生命", "label": "生命", "value": 92, "max": 100, "fill": "$success", "flex": 1, "height": 10, "showText": True},
                        {"id": "inv_stam", "type": "progress", "name": "体力", "label": "体力", "value": 78, "max": 100, "fill": "$accent", "flex": 1, "height": 10, "showText": True},
                        {"id": "inv_thirst", "type": "progress", "name": "口渴", "label": "口渴", "value": 64, "max": 100, "fill": "$info", "flex": 1, "height": 10, "showText": True},
                        {"id": "inv_hunger", "type": "progress", "name": "饥饿", "label": "饥饿", "value": 55, "max": 100, "fill": "$warning", "flex": 1, "height": 10, "showText": True},
                        {"id": "inv_rad", "type": "progress", "name": "辐射", "label": "辐射", "value": 18, "max": 100, "fill": "$danger", "flex": 1, "height": 10, "showText": True},
                    ],
                },
            ],
        },
    }


def _build_artboard_radial(x: int = 1020, y: int = 0) -> dict[str, Any]:
    return {
        "id": "ab_radial_wheel",
        "name": "02 · 战术武器与建造轮盘",
        "x": x,
        "y": y,
        "width": 960,
        "height": 540,
        "backdrop": "dark_scene",
        "root": {
            "id": "rad_root",
            "type": "frame",
            "name": "轮盘叠加画板",
            "layout": "vertical",
            "align": "center",
            "justify": "between",
            "width": 960,
            "height": 540,
            "padding": 20,
            "fill": "$glass",
            "blur": 10,
            "stroke": "$border",
            "strokeWidth": 1,
            "radius": "$radiusLg",
            "children": [
                {
                    "id": "rad_top_compass",
                    "type": "frame",
                    "name": "顶部战术罗盘",
                    "layout": "horizontal",
                    "align": "center",
                    "justify": "between",
                    "width": 440,
                    "height": 30,
                    "padding": [0, 16, 0, 16],
                    "fill": "$surface",
                    "stroke": "$border",
                    "strokeWidth": 1,
                    "radius": "$radiusSm",
                    "children": [
                        {"id": "rad_c_w", "type": "text", "name": "NW", "text": "NW", "fontSize": 11, "mono": True, "color": "$textMuted"},
                        {"id": "rad_c_n", "type": "text", "name": "N 015°", "text": "▼ N · 015°", "fontSize": 12, "fontWeight": 700, "mono": True, "color": "$accent"},
                        {"id": "rad_c_e", "type": "text", "name": "NE", "text": "NE", "fontSize": 11, "mono": True, "color": "$textMuted"},
                    ],
                },
                {
                    "id": "rad_wheels_row",
                    "type": "frame",
                    "name": "双轮盘对比展示",
                    "layout": "horizontal",
                    "align": "center",
                    "justify": "center",
                    "gap": 42,
                    "children": [
                        {
                            "id": "rad_weapon_wheel",
                            "type": "radial",
                            "name": "6 扇区武器轮盘",
                            "size": 340,
                            "innerRadius": 62,
                            "outerRadius": 152,
                            "centerTitle": "AK205",
                            "centerSubtitle": "5.45mm · 30/120",
                            "activeIndex": 0,
                            "slices": [
                                {"label": "主步枪", "icon": "rifle", "badge": "1"},
                                {"label": "瞄具", "icon": "optic", "badge": "2"},
                                {"label": "战术手枪", "icon": "pistol", "badge": "3"},
                                {"label": "近战匕首", "icon": "melee", "badge": "4"},
                                {"label": "破片手雷", "icon": "grenade", "badge": "5"},
                                {"label": "急救包", "icon": "medkit", "badge": "6"},
                            ],
                        },
                        {
                            "id": "rad_build_wheel",
                            "type": "radial",
                            "name": "8 扇区建造轮盘",
                            "size": 340,
                            "innerRadius": 62,
                            "outerRadius": 152,
                            "centerTitle": "建造轮盘",
                            "centerSubtitle": "铁丝网铁门",
                            "activeIndex": 2,
                            "slices": [
                                {"label": "地基", "icon": "wall"},
                                {"label": "墙体", "icon": "shield"},
                                {"label": "铁门", "icon": "door"},
                                {"label": "密码锁", "icon": "lock"},
                                {"label": "工作台", "icon": "hammer"},
                                {"label": "熔炉", "icon": "flame"},
                                {"label": "储物箱", "icon": "backpack"},
                                {"label": "拆除", "icon": "wrench"},
                            ],
                        },
                    ],
                },
                {
                    "id": "rad_bottom_hud",
                    "type": "frame",
                    "name": "底部极简战斗 HUD",
                    "layout": "horizontal",
                    "align": "center",
                    "justify": "between",
                    "width": "100%",
                    "height": 42,
                    "padding": [0, 14, 0, 14],
                    "fill": "$surface",
                    "stroke": "$border",
                    "strokeWidth": 1,
                    "radius": "$radiusMd",
                    "children": [
                        {"id": "rad_hp", "type": "progress", "name": "血量", "label": "HP", "value": 100, "max": 100, "fill": "$success", "width": 210, "height": 10, "showText": True},
                        {"id": "rad_keys", "type": "text", "name": "键位提示", "text": "[Tab] 装备轮盘   [B] 基地建造   [C] 物品栏", "fontSize": 11, "mono": True, "color": "$textMuted"},
                        {"id": "rad_ammo", "type": "text", "name": "弹药读数", "text": "30 / 120", "fontSize": 16, "fontWeight": 700, "mono": True, "color": "$accent"},
                    ],
                },
            ],
        },
    }


def _build_artboard_tech_tree(x: int = 0, y: int = 600) -> dict[str, Any]:
    columns_spec = [
        ("生存", "flame", [("营火", "flame", True), ("净水器", "droplet", True), ("防辐射服", "radiation", False), ("避难核心", "shield", False)]),
        ("武器", "rifle", [("土制手枪", "pistol", True), ("全息瞄具", "optic", True), ("TR15步枪", "rifle", False), ("C4爆破包", "c4", False)]),
        ("农业", "leaf", [("种植箱", "leaf", True), ("灌溉系统", "droplet", False), ("基因种子", "star", False), ("温室穹顶", "shield", False)]),
        ("医疗", "medkit", [("止血绷带", "bandage", True), ("抗辐药剂", "potion", True), ("战地急救", "medkit", False), ("肾上腺素", "heart", False)]),
        ("工具", "hammer", [("采矿镐", "pickaxe", True), ("建筑锤", "hammer", True), ("密码锁", "lock", False), ("便携机床", "gear", False)]),
    ]
    col_nodes: list[dict[str, Any]] = []
    for c_idx, (cat_name, cat_icon, items) in enumerate(columns_spec):
        cards: list[dict[str, Any]] = [
            {
                "id": f"tt_col_{c_idx}_head",
                "type": "frame",
                "name": f"列头 · {cat_name}",
                "layout": "horizontal",
                "align": "center",
                "justify": "center",
                "gap": 6,
                "width": "100%",
                "height": 32,
                "fill": "$surfaceAlt",
                "stroke": "$borderStrong",
                "strokeWidth": 1,
                "radius": "$radiusSm",
                "children": [
                    {"id": f"tt_col_{c_idx}_ico", "type": "path", "name": cat_icon, "icon": cat_icon, "size": 14, "fill": "$accent"},
                    {"id": f"tt_col_{c_idx}_txt", "type": "text", "name": cat_name, "text": cat_name, "fontSize": 12, "fontWeight": 700, "color": "$text"},
                ],
            }
        ]
        for r_idx, (item_name, item_icon, unlocked) in enumerate(items):
            cards.append(
                {
                    "id": f"tt_node_{c_idx}_{r_idx}",
                    "type": "frame",
                    "name": f"T{r_idx + 1} · {item_name}",
                    "layout": "horizontal",
                    "align": "center",
                    "gap": 10,
                    "width": "100%",
                    "height": 74,
                    "padding": [10, 12, 10, 12],
                    "fill": "$accentSoft" if unlocked else "$surface",
                    "stroke": "$accent" if unlocked else "$border",
                    "strokeWidth": 1.5 if unlocked else 1,
                    "radius": "$radiusMd",
                    "children": [
                        {
                            "id": f"tt_node_{c_idx}_{r_idx}_ico",
                            "type": "path",
                            "name": item_icon,
                            "icon": item_icon,
                            "size": 22,
                            "fill": "$accent" if unlocked else "$textMuted",
                        },
                        {
                            "id": f"tt_node_{c_idx}_{r_idx}_meta",
                            "type": "frame",
                            "name": "卡片信息",
                            "layout": "vertical",
                            "gap": 3,
                            "flex": 1,
                            "children": [
                                {"id": f"tt_node_{c_idx}_{r_idx}_name", "type": "text", "name": item_name, "text": item_name, "fontSize": 12, "fontWeight": 700, "color": "$text"},
                                {
                                    "id": f"tt_node_{c_idx}_{r_idx}_st",
                                    "type": "text",
                                    "name": "状态",
                                    "text": "已解锁" if unlocked else f"需要 {(r_idx + 1) * 5} 蓝图点",
                                    "fontSize": 10,
                                    "mono": True,
                                    "color": "$success" if unlocked else "$textMuted",
                                },
                            ],
                        },
                    ],
                }
            )
        col_nodes.append(
            {
                "id": f"tt_col_{c_idx}",
                "type": "frame",
                "name": f"分类列 · {cat_name}",
                "layout": "vertical",
                "flex": 1,
                "gap": 10,
                "children": cards,
            }
        )

    return {
        "id": "ab_tech_tree",
        "name": "03 · 5×4 科技蓝图树",
        "x": x,
        "y": y,
        "width": 960,
        "height": 540,
        "backdrop": "dark_scene",
        "root": {
            "id": "tt_root",
            "type": "frame",
            "name": "蓝图树画板",
            "layout": "vertical",
            "width": 960,
            "height": 540,
            "padding": 18,
            "gap": 12,
            "fill": "$glass",
            "blur": 14,
            "stroke": "$border",
            "strokeWidth": 1,
            "radius": "$radiusLg",
            "children": [
                _top_nav_bar("蓝图", "tt"),
                {
                    "id": "tt_subbar",
                    "type": "frame",
                    "name": "蓝图点数栏",
                    "layout": "horizontal",
                    "align": "center",
                    "justify": "between",
                    "width": "100%",
                    "height": 34,
                    "padding": [0, 14, 0, 14],
                    "fill": "$surface",
                    "stroke": "$border",
                    "strokeWidth": 1,
                    "radius": "$radiusSm",
                    "children": [
                        {"id": "tt_sub_title", "type": "text", "name": "科技树副标题", "text": "科技蓝图研究 · TIER 1–4", "fontSize": 12, "fontWeight": 700, "color": "$text"},
                        {"id": "tt_points", "type": "text", "name": "可用蓝图点", "text": "可用蓝图点：99 BP", "fontSize": 12, "fontWeight": 700, "mono": True, "color": "$accent"},
                    ],
                },
                {
                    "id": "tt_grid_row",
                    "type": "frame",
                    "name": "5 列科技矩阵",
                    "layout": "horizontal",
                    "width": "100%",
                    "flex": 1,
                    "gap": 10,
                    "children": col_nodes,
                },
            ],
        },
    }


def _build_artboard_combat_hud(x: int = 1020, y: int = 600) -> dict[str, Any]:
    return {
        "id": "ab_combat_hud",
        "name": "04 · 实机极简战斗 HUD",
        "x": x,
        "y": y,
        "width": 960,
        "height": 540,
        "backdrop": "factory",
        "root": {
            "id": "hud_root",
            "type": "frame",
            "name": "战斗 HUD 画板",
            "layout": "vertical",
            "justify": "between",
            "width": 960,
            "height": 540,
            "padding": 22,
            "fill": "transparent",
            "stroke": "$border",
            "strokeWidth": 1,
            "radius": "$radiusLg",
            "children": [
                {
                    "id": "hud_top",
                    "type": "frame",
                    "name": "顶部指南针与任务",
                    "layout": "horizontal",
                    "justify": "between",
                    "align": "start",
                    "width": "100%",
                    "children": [
                        {
                            "id": "hud_quest",
                            "type": "frame",
                            "name": "任务追踪卡",
                            "layout": "vertical",
                            "width": 220,
                            "padding": [10, 12, 10, 12],
                            "gap": 4,
                            "fill": "$glass",
                            "blur": 10,
                            "stroke": "$border",
                            "strokeWidth": 1,
                            "radius": "$radiusMd",
                            "children": [
                                {"id": "hud_q_tag", "type": "text", "name": "任务类型", "text": "◆ 主线目标 · 沿海补给", "fontSize": 11, "fontWeight": 700, "color": "$accent"},
                                {"id": "hud_q_desc", "type": "text", "name": "任务说明", "text": "前往废弃码头搜寻净水滤芯 (1/3)", "fontSize": 11, "color": "$text"},
                            ],
                        },
                        {
                            "id": "hud_compass",
                            "type": "frame",
                            "name": "方位罗盘",
                            "layout": "horizontal",
                            "align": "center",
                            "justify": "between",
                            "width": 320,
                            "height": 30,
                            "padding": [0, 16, 0, 16],
                            "fill": "$glass",
                            "blur": 10,
                            "stroke": "$border",
                            "strokeWidth": 1,
                            "radius": "$radiusSm",
                            "children": [
                                {"id": "hud_cw", "type": "text", "name": "W", "text": "W · 270", "fontSize": 10, "mono": True, "color": "$textMuted"},
                                {"id": "hud_cn", "type": "text", "name": "NW", "text": "▼ NW · 312°", "fontSize": 12, "fontWeight": 700, "mono": True, "color": "$accent"},
                                {"id": "hud_ce", "type": "text", "name": "N", "text": "N · 000", "fontSize": 10, "mono": True, "color": "$textMuted"},
                            ],
                        },
                        {
                            "id": "hud_env_badge",
                            "type": "frame",
                            "name": "环境告警",
                            "layout": "horizontal",
                            "align": "center",
                            "gap": 6,
                            "padding": [6, 12, 6, 12],
                            "fill": "$glass",
                            "blur": 10,
                            "stroke": "$border",
                            "strokeWidth": 1,
                            "radius": "$radiusSm",
                            "children": [
                                {"id": "hud_rad_ico", "type": "path", "name": "radiation", "icon": "radiation", "size": 14, "fill": "$warning"},
                                {"id": "hud_rad_txt", "type": "text", "name": "辐射值", "text": "0.14 mSv/h", "fontSize": 11, "mono": True, "color": "$warning"},
                            ],
                        },
                    ],
                },
                {
                    "id": "hud_center_reticle",
                    "type": "frame",
                    "name": "中心准星",
                    "layout": "horizontal",
                    "align": "center",
                    "justify": "center",
                    "width": "100%",
                    "children": [
                        {"id": "hud_crosshair", "type": "path", "name": "准星", "icon": "crosshair", "size": 28, "fill": "$accent", "opacity": 0.78},
                    ],
                },
                {
                    "id": "hud_bottom",
                    "type": "frame",
                    "name": "底部战斗状态栏",
                    "layout": "horizontal",
                    "align": "end",
                    "justify": "between",
                    "width": "100%",
                    "gap": 16,
                    "children": [
                        {
                            "id": "hud_vitals",
                            "type": "frame",
                            "name": "左下生命体力卡",
                            "layout": "vertical",
                            "width": 230,
                            "padding": 12,
                            "gap": 8,
                            "fill": "$glass",
                            "blur": 10,
                            "stroke": "$border",
                            "strokeWidth": 1,
                            "radius": "$radiusMd",
                            "children": [
                                {"id": "hud_hp_bar", "type": "progress", "name": "生命值", "label": "生命", "value": 100, "max": 100, "fill": "$success", "height": 10, "showText": True},
                                {"id": "hud_st_bar", "type": "progress", "name": "体力值", "label": "体力", "value": 84, "max": 100, "fill": "$accent", "height": 8, "showText": True},
                            ],
                        },
                        {
                            "id": "hud_hotbar",
                            "type": "slot_grid",
                            "name": "5 格快捷栏",
                            "columns": 5,
                            "rows": 1,
                            "slotSize": 56,
                            "gap": 6,
                            "cells": [
                                {"index": 0, "label": "1", "icon": "rifle", "active": True},
                                {"index": 1, "label": "2", "icon": "pistol"},
                                {"index": 2, "label": "3", "icon": "melee"},
                                {"index": 3, "label": "4", "icon": "medkit", "qty": 3},
                                {"index": 4, "label": "5", "icon": "grenade", "qty": 4},
                            ],
                        },
                        {
                            "id": "hud_ammo_card",
                            "type": "frame",
                            "name": "右下弹药与键位",
                            "layout": "vertical",
                            "align": "end",
                            "width": 230,
                            "padding": 12,
                            "gap": 4,
                            "fill": "$glass",
                            "blur": 10,
                            "stroke": "$border",
                            "strokeWidth": 1,
                            "radius": "$radiusMd",
                            "children": [
                                {"id": "hud_ammo_num", "type": "text", "name": "弹药", "text": "08 / 12", "fontSize": 22, "fontWeight": 800, "mono": True, "color": "$text"},
                                {"id": "hud_ammo_wpn", "type": "text", "name": "武器模式", "text": "TR15 · 全自动 · 5.56mm", "fontSize": 10, "mono": True, "color": "$accent"},
                                {"id": "hud_ammo_keys", "type": "text", "name": "快捷键", "text": "Tab 轮盘 · B 建造 · C 背包", "fontSize": 10, "color": "$textMuted"},
                            ],
                        },
                    ],
                },
            ],
        },
    }


def _build_artboard_crafting(x: int = 0, y: int = 0) -> dict[str, Any]:
    recipes = [
        ("采矿镐", "pickaxe", "铁锭×4 · 木柄×2", False),
        ("建筑锤", "hammer", "铁锭×2 · 木材×3", False),
        ("密码锁", "lock", "精钢×3 · 电路×1", False),
        ("C4 炸药", "c4", "火药×8 · 芯片×2", False),
        ("止血绷带", "bandage", "布料×2 · 酒精×1", True),
    ]
    recipe_rows: list[dict[str, Any]] = []
    for idx, (rname, ricon, rcost, selected) in enumerate(recipes):
        recipe_rows.append(
            {
                "id": f"cr_rec_{idx}",
                "type": "frame",
                "name": f"配方 · {rname}",
                "layout": "horizontal",
                "align": "center",
                "gap": 10,
                "width": "100%",
                "height": 54,
                "padding": [8, 12, 8, 12],
                "fill": "$accentSoft" if selected else "$surfaceAlt",
                "stroke": "$accent" if selected else "$border",
                "strokeWidth": 1.5 if selected else 1,
                "radius": "$radiusSm",
                "children": [
                    {"id": f"cr_rec_{idx}_ico", "type": "path", "name": ricon, "icon": ricon, "size": 20, "fill": "$accent" if selected else "$textMuted"},
                    {
                        "id": f"cr_rec_{idx}_txt",
                        "type": "frame",
                        "name": "配方文本",
                        "layout": "vertical",
                        "gap": 2,
                        "flex": 1,
                        "children": [
                            {"id": f"cr_rec_{idx}_n", "type": "text", "name": rname, "text": rname, "fontSize": 12, "fontWeight": 700, "color": "$text"},
                            {"id": f"cr_rec_{idx}_c", "type": "text", "name": rcost, "text": rcost, "fontSize": 10, "mono": True, "color": "$textMuted"},
                        ],
                    },
                ],
            }
        )
    return {
        "id": "ab_crafting",
        "name": "05 · 随身制作台",
        "x": x,
        "y": y,
        "width": 960,
        "height": 540,
        "backdrop": "factory",
        "root": {
            "id": "cr_root",
            "type": "frame",
            "name": "制作台画板",
            "layout": "vertical",
            "width": 960,
            "height": 540,
            "padding": 18,
            "gap": 12,
            "fill": "$glass",
            "blur": 14,
            "stroke": "$border",
            "strokeWidth": 1,
            "radius": "$radiusLg",
            "children": [
                _top_nav_bar("制作", "cr"),
                {
                    "id": "cr_body",
                    "type": "frame",
                    "name": "三栏制作区",
                    "layout": "horizontal",
                    "width": "100%",
                    "flex": 1,
                    "gap": 14,
                    "children": [
                        {
                            "id": "cr_list",
                            "type": "frame",
                            "name": "配方列表",
                            "layout": "vertical",
                            "width": 290,
                            "height": "100%",
                            "padding": 14,
                            "gap": 8,
                            "fill": "$surface",
                            "stroke": "$border",
                            "strokeWidth": 1,
                            "radius": "$radiusMd",
                            "children": [
                                {"id": "cr_list_t", "type": "text", "name": "分类", "text": "全部 | 工具 | 装备 | 医疗", "fontSize": 11, "fontWeight": 600, "color": "$accent"},
                                *recipe_rows,
                            ],
                        },
                        {
                            "id": "cr_detail",
                            "type": "frame",
                            "name": "当前配方详情",
                            "layout": "vertical",
                            "justify": "between",
                            "flex": 1,
                            "height": "100%",
                            "padding": 18,
                            "gap": 12,
                            "fill": "$surface",
                            "stroke": "$border",
                            "strokeWidth": 1,
                            "radius": "$radiusMd",
                            "children": [
                                {
                                    "id": "cr_det_head",
                                    "type": "frame",
                                    "name": "物品主标题",
                                    "layout": "horizontal",
                                    "align": "center",
                                    "gap": 14,
                                    "children": [
                                        {"id": "cr_det_ico", "type": "path", "name": "bandage", "icon": "bandage", "size": 44, "fill": "$accent"},
                                        {
                                            "id": "cr_det_meta",
                                            "type": "frame",
                                            "name": "说明",
                                            "layout": "vertical",
                                            "gap": 4,
                                            "children": [
                                                {"id": "cr_det_name", "type": "text", "name": "止血绷带", "text": "无菌止血绷带", "fontSize": 18, "fontWeight": 700, "color": "$text"},
                                                {"id": "cr_det_sub", "type": "text", "name": "效果", "text": "立即止血并在 6 秒内恢复 35 点生命值", "fontSize": 12, "color": "$textMuted"},
                                            ],
                                        },
                                    ],
                                },
                                {
                                    "id": "cr_mat_box",
                                    "type": "frame",
                                    "name": "材料需求",
                                    "layout": "vertical",
                                    "gap": 8,
                                    "padding": 12,
                                    "fill": "$surfaceAlt",
                                    "stroke": "$border",
                                    "strokeWidth": 1,
                                    "radius": "$radiusSm",
                                    "children": [
                                        {"id": "cr_m1", "type": "progress", "name": "布料", "label": "洁净布料 (拥有 14 / 需 2)", "value": 100, "max": 100, "fill": "$success", "height": 8, "showText": False},
                                        {"id": "cr_m2", "type": "progress", "name": "酒精", "label": "医用酒精 (拥有 6 / 需 1)", "value": 100, "max": 100, "fill": "$success", "height": 8, "showText": False},
                                    ],
                                },
                                {
                                    "id": "cr_cta_row",
                                    "type": "frame",
                                    "name": "制作操作栏",
                                    "layout": "horizontal",
                                    "align": "center",
                                    "justify": "between",
                                    "gap": 12,
                                    "children": [
                                        {"id": "cr_qty", "type": "text", "name": "数量", "text": "[ - ]   × 3   [ + ]   最大", "fontSize": 13, "fontWeight": 700, "mono": True, "color": "$text"},
                                        {
                                            "id": "cr_btn",
                                            "type": "frame",
                                            "name": "制作按钮",
                                            "layout": "horizontal",
                                            "align": "center",
                                            "justify": "center",
                                            "width": 148,
                                            "height": 38,
                                            "fill": "$accent",
                                            "radius": "$radiusSm",
                                            "children": [
                                                {"id": "cr_btn_lbl", "type": "text", "name": "立即制作", "text": "立即制作 (2.0s)", "fontSize": 13, "fontWeight": 700, "color": "$accentText"},
                                            ],
                                        },
                                    ],
                                },
                            ],
                        },
                    ],
                },
            ],
        },
    }


UI_TEMPLATES: dict[str, dict[str, Any]] = {
    "apocalypse_suite": {
        "id": "apocalypse_suite",
        "name": "《末日生存》全套 4 联画板",
        "category": "完整系统",
        "themeId": "tactical_slate",
        "desc": "一次在无限画布平铺 4 张 16:9 矢量稿：装备背包 + 武器/建造双轮盘 + 5×4 科技树 + 极简战斗 HUD",
        "artboardCount": 4,
    },
    "inventory_backpack": {
        "id": "inventory_backpack",
        "name": "毛玻璃装备与 6×5 背包",
        "category": "核心界面",
        "themeId": "tactical_slate",
        "desc": "6 标签导航 + 左侧装备槽 + 快捷轮盘 + 6×5 负重网格 + 底部五维状态条",
        "artboardCount": 1,
    },
    "radial_wheel": {
        "id": "radial_wheel",
        "name": "战术武器 & 建造双轮盘",
        "category": "HUD 交互",
        "themeId": "tactical_slate",
        "desc": "6 扇区武器轮盘 + 8 扇区建造轮盘 + 顶部指南针与底部极简 HUD",
        "artboardCount": 1,
    },
    "tech_tree": {
        "id": "tech_tree",
        "name": "5 列 × 4 层科技蓝图树",
        "category": "成长系统",
        "themeId": "tactical_slate",
        "desc": "生存 / 武器 / 农业 / 医疗 / 工具 5 分类 4 阶科技解锁矩阵",
        "artboardCount": 1,
    },
    "combat_hud": {
        "id": "combat_hud",
        "name": "第一人称极简战斗 HUD",
        "category": "HUD 交互",
        "themeId": "tactical_slate",
        "desc": "顶部罗盘 + 任务卡 + 辐射告警 + 准星 + 5 格快捷栏 + 弹药与键位",
        "artboardCount": 1,
    },
    "crafting_station": {
        "id": "crafting_station",
        "name": "随身制作与配方台",
        "category": "核心界面",
        "themeId": "tactical_slate",
        "desc": "配方筛选列表 + 材料需求进度 + 数量步进与制作 CTA 按钮",
        "artboardCount": 1,
    },
}


def build_template_document(
    template_id: str,
    theme_id: str,
    *,
    name: str | None = None,
    game_tag: str = "",
    project_id: str | None = None,
) -> dict[str, Any]:
    if not template_id or template_id not in UI_TEMPLATES:
        raise Problem(
            422,
            f"Unknown or missing UI template: {template_id!r} (allowed: {', '.join(UI_TEMPLATES)})",
        )
    if not theme_id or theme_id not in UI_THEMES:
        raise Problem(
            422,
            f"Unknown or missing UI theme: {theme_id!r} (allowed: {', '.join(UI_THEMES)})",
        )
    meta = UI_TEMPLATES[template_id]
    theme = UI_THEMES[theme_id]

    if template_id == "apocalypse_suite":
        artboards = [
            _build_artboard_inventory(0, 0),
            _build_artboard_radial(1020, 0),
            _build_artboard_tech_tree(0, 600),
            _build_artboard_combat_hud(1020, 600),
        ]
    elif template_id == "inventory_backpack":
        artboards = [_build_artboard_inventory(0, 0)]
    elif template_id == "radial_wheel":
        artboards = [_build_artboard_radial(0, 0)]
    elif template_id == "tech_tree":
        artboards = [_build_artboard_tech_tree(0, 0)]
    elif template_id == "combat_hud":
        artboards = [_build_artboard_combat_hud(0, 0)]
    elif template_id == "crafting_station":
        artboards = [_build_artboard_crafting(0, 0)]
    else:
        raise Problem(422, f"Unsupported UI template builder: {template_id!r}")

    return {
        "projectId": project_id or f"ui_{uuid.uuid4().hex[:8]}",
        "name": (name or meta["name"]).strip() or meta["name"],
        "gameTag": str(game_tag or "").strip(),
        "templateId": template_id,
        "themeId": theme_id,
        "revision": 1,
        "updatedAt": round(time.time(), 3),
        "tokens": copy.deepcopy(theme["tokens"]),
        "artboards": artboards,
    }


# ============================================================================
# 4. Multi-Game UI Suite Persistence & Atomic Scene Graph Mutations (Thread-Safe)
# ============================================================================

_UI_LOCK = threading.RLock()
_HISTORY_MAX = 50
_UNDO_STACKS: dict[tuple[str, str], list[dict[str, Any]]] = {}
_REDO_STACKS: dict[tuple[str, str], list[dict[str, Any]]] = {}


def _hist_key(store: Store, project_id: str) -> tuple[str, str]:
    return (str(store.root.resolve()), str(project_id))


def _push_undo_locked(store: Store, project_id: str, prev_doc: dict[str, Any]) -> None:
    key = _hist_key(store, project_id)
    stack = _UNDO_STACKS.setdefault(key, [])
    stack.append(copy.deepcopy(prev_doc))
    if len(stack) > _HISTORY_MAX:
        del stack[:-_HISTORY_MAX]
    _REDO_STACKS[key] = []


def _history_meta_locked(store: Store, project_id: str) -> dict[str, Any]:
    key = _hist_key(store, project_id)
    u = len(_UNDO_STACKS.get(key) or [])
    r = len(_REDO_STACKS.get(key) or [])
    return {"canUndo": u > 0, "canRedo": r > 0, "undoCount": u, "redoCount": r}


def history_status(store: Store, project_id: str | None = None) -> dict[str, Any]:
    with _UI_LOCK:
        idx = _read_index_locked(store)
        pid = project_id or idx["activeProjectId"]
        return _history_meta_locked(store, pid)


def undo_project(store: Store, project_id: str | None = None) -> dict[str, Any]:
    with _UI_LOCK:
        idx = _read_index_locked(store)
        pid = project_id or idx["activeProjectId"]
        key = _hist_key(store, pid)
        ustack = _UNDO_STACKS.get(key) or []
        if not ustack:
            raise Problem(400, tr("没有可撤销的操作"))
        cur = _load_project_locked(store, pid)
        prev = ustack.pop()
        rstack = _REDO_STACKS.setdefault(key, [])
        rstack.append(copy.deepcopy(cur))
        if len(rstack) > _HISTORY_MAX:
            del rstack[:-_HISTORY_MAX]
        prev["revision"] = int(cur.get("revision", 0)) + 1
        prev["updatedAt"] = round(time.time(), 3)
        _write_json_atomic(_project_path(store, pid), prev)
        hist = _history_meta_locked(store, pid)
        restored = copy.deepcopy(prev)
    return {"document": restored, **list_projects(store), **hist}


def redo_project(store: Store, project_id: str | None = None) -> dict[str, Any]:
    with _UI_LOCK:
        idx = _read_index_locked(store)
        pid = project_id or idx["activeProjectId"]
        key = _hist_key(store, pid)
        rstack = _REDO_STACKS.get(key) or []
        if not rstack:
            raise Problem(400, tr("没有可重做的操作"))
        cur = _load_project_locked(store, pid)
        nxt = rstack.pop()
        ustack = _UNDO_STACKS.setdefault(key, [])
        ustack.append(copy.deepcopy(cur))
        if len(ustack) > _HISTORY_MAX:
            del ustack[:-_HISTORY_MAX]
        nxt["revision"] = int(cur.get("revision", 0)) + 1
        nxt["updatedAt"] = round(time.time(), 3)
        _write_json_atomic(_project_path(store, pid), nxt)
        hist = _history_meta_locked(store, pid)
        restored = copy.deepcopy(nxt)
    return {"document": restored, **list_projects(store), **hist}


def _projects_dir(store: Store) -> Path:
    folder = store.root / "ui_projects"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _index_path(store: Store) -> Path:
    return _projects_dir(store) / "index.json"


def _project_path(store: Store, project_id: str) -> Path:
    safe_id = "".join(ch for ch in str(project_id) if ch.isalnum() or ch in ("_", "-"))
    if not safe_id:
        raise Problem(422, "Invalid project_id")
    return _projects_dir(store) / f"{safe_id}.json"


def _exports_dir(store: Store) -> Path:
    folder = store.root / "ui_exports"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read_index_locked(store: Store) -> dict[str, Any]:
    idx_path = _index_path(store)
    if not idx_path.is_file():
        return {"activeProjectId": "", "order": []}
    try:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Problem(500, f"Corrupted UI project index: {exc}") from exc
    if not isinstance(idx, dict) or not isinstance(idx.get("order"), list):
        raise Problem(500, "Corrupted UI project index: expected object with order list")
    valid = [pid for pid in idx["order"] if _project_path(store, pid).is_file()]
    if valid:
        active = idx.get("activeProjectId")
        if active not in valid:
            active = valid[0]
        return {"activeProjectId": active, "order": valid}
    return {"activeProjectId": "", "order": []}


def _load_project_locked(store: Store, project_id: str) -> dict[str, Any]:
    path = _project_path(store, project_id)
    if not path.is_file():
        raise Problem(404, f"UI project not found: {project_id}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("artboards"), list):
        raise Problem(500, f"Corrupted UI project: {project_id}")
    data.setdefault("gameTag", "")
    return data


def _project_card_meta(doc: dict[str, Any], active_id: str) -> dict[str, Any]:
    abs_list = doc.get("artboards") or []
    total_nodes = sum(_count_nodes(ab["root"]) for ab in abs_list if isinstance(ab.get("root"), dict))
    toks = doc.get("tokens") or {}
    return {
        "projectId": doc.get("projectId"),
        "name": doc.get("name"),
        "gameTag": str(doc.get("gameTag") or ""),
        "templateId": doc.get("templateId"),
        "themeId": doc.get("themeId"),
        "artboardCount": len(abs_list),
        "totalNodes": total_nodes,
        "revision": doc.get("revision", 1),
        "updatedAt": doc.get("updatedAt", 0),
        "accent": toks.get("accent", ""),
        "bg": toks.get("bg", ""),
        "active": doc.get("projectId") == active_id,
    }


def list_projects(store: Store, *, project: str | None = None) -> dict[str, Any]:
    from . import projects as studio_projects

    with _UI_LOCK:
        idx = _read_index_locked(store)
        active_id = idx["activeProjectId"]
        items: list[dict[str, Any]] = []
        for pid in idx["order"]:
            try:
                doc = _load_project_locked(store, pid)
            except (OSError, ValueError, Problem) as exc:
                damaged_files.skipped(store, _project_path(store, pid), exc)
                continue
            items.append(_project_card_meta(doc, active_id))
    filtered = studio_projects.filter_items(
        store, "ui_doc", items, id_key="projectId", project_key="studioProjectId", project=project
    )
    visible_ids = {item["projectId"] for item in filtered}
    if active_id not in visible_ids:
        active_id = filtered[0]["projectId"] if filtered else ""
    for item in filtered:
        item["active"] = item["projectId"] == active_id
    return {"activeProjectId": active_id, "total": len(filtered), "projects": filtered}


def load_document(store: Store, project_id: str | None = None) -> dict[str, Any]:
    with _UI_LOCK:
        idx = _read_index_locked(store)
        pid = project_id or idx["activeProjectId"]
        if not pid:
            raise Problem(404, tr("当前没有可用的 UI 工程，请先创建 UI 工程"))
        return _load_project_locked(store, pid)


def save_document(
    store: Store,
    doc: dict[str, Any],
    *,
    make_active: bool = True,
    record_undo: bool = False,
) -> dict[str, Any]:
    with _UI_LOCK:
        idx = _read_index_locked(store)
        pid = str(doc.get("projectId") or idx["activeProjectId"] or f"ui_{uuid.uuid4().hex[:8]}")
        prev_doc = _load_project_locked(store, pid) if _project_path(store, pid).is_file() else {}
        if record_undo and prev_doc:
            _push_undo_locked(store, pid, prev_doc)
        doc["projectId"] = pid
        doc.setdefault("gameTag", "")
        doc["revision"] = int(doc.get("revision", 0)) + 1
        doc["updatedAt"] = round(time.time(), 3)
        _write_json_atomic(_project_path(store, pid), doc)
        is_new = pid not in idx["order"]
        if is_new:
            idx["order"].insert(0, pid)
        if make_active:
            idx["activeProjectId"] = pid
        _write_json_atomic(_index_path(store), idx)
        saved = copy.deepcopy(doc)
    if is_new:
        from . import projects as studio_projects
        studio_projects.record_item(store, "ui_doc", pid)
    before = {ab.get("id"): ab for ab in prev_doc.get("artboards") or []}
    looks = [prev_doc.get(key) != saved.get(key) for key in ("tokens", "themeId")]
    for board in saved.get("artboards") or []:
        # A theme or token change shows on every artboard of the document.
        if any(looks) or before.get(board.get("id")) != board:
            turn_work.note(store, "ui_artboard", f"{pid}/{board.get('id')}")
    if set(before) - {board.get("id") for board in saved.get("artboards") or []}:
        turn_work.note(store, "workspace", "ui")  # taking an artboard away is work too, with nothing left to show for it
    return saved


def create_project(
    store: Store,
    *,
    name: str,
    template_id: str,
    theme_id: str,
    game_tag: str = "",
) -> dict[str, Any]:
    doc = build_template_document(
        template_id,
        theme_id=theme_id,
        name=name,
        game_tag=game_tag,
    )
    saved = save_document(store, doc, make_active=True)
    return {"document": saved, **list_projects(store)}


def switch_project(store: Store, project_id: str) -> dict[str, Any]:
    with _UI_LOCK:
        idx = _read_index_locked(store)
        if project_id not in idx["order"] or not _project_path(store, project_id).is_file():
            raise Problem(404, f"UI project not found: {project_id}")
        idx["activeProjectId"] = project_id
        _write_json_atomic(_index_path(store), idx)
        doc = _load_project_locked(store, project_id)
        hist = _history_meta_locked(store, project_id)
    return {"document": doc, **list_projects(store), **hist}


def duplicate_project(store: Store, project_id: str, *, name: str | None = None) -> dict[str, Any]:
    src = load_document(store, project_id)
    cloned = copy.deepcopy(src)
    cloned["projectId"] = f"ui_{uuid.uuid4().hex[:8]}"
    cloned["name"] = (name or tr("{name} (副本)", name=src.get("name", tr("UI 套件")))).strip()
    cloned["revision"] = 0
    saved = save_document(store, cloned, make_active=True)
    return {"document": saved, **list_projects(store)}


def rename_project(
    store: Store,
    project_id: str,
    *,
    name: str | None = None,
    game_tag: str | None = None,
) -> dict[str, Any]:
    doc = load_document(store, project_id)
    if name is not None and name.strip():
        doc["name"] = name.strip()
    if game_tag is not None:
        doc["gameTag"] = game_tag.strip()
    saved = save_document(store, doc, make_active=False)
    return {"document": saved, **list_projects(store)}


def delete_project(store: Store, project_id: str) -> dict[str, Any]:
    with _UI_LOCK:
        idx = _read_index_locked(store)
        if project_id not in idx["order"]:
            raise Problem(404, f"UI project not found: {project_id}")
        if len(idx["order"]) <= 1:
            raise Problem(400, tr("至少保留一份界面稿（可先新建另一份界面稿后再删除）"))
        idx["order"] = [p for p in idx["order"] if p != project_id]
        _project_path(store, project_id).unlink(missing_ok=True)
        key = _hist_key(store, project_id)
        _UNDO_STACKS.pop(key, None)
        _REDO_STACKS.pop(key, None)
        if idx["activeProjectId"] == project_id:
            idx["activeProjectId"] = idx["order"][0]
        _write_json_atomic(_index_path(store), idx)
        active_doc = _load_project_locked(store, idx["activeProjectId"])
        hist = _history_meta_locked(store, idx["activeProjectId"])
    from . import projects as studio_projects
    studio_projects.remove_item(store, "ui_doc", project_id)
    return {"deletedProjectId": project_id, "document": active_doc, **list_projects(store), **hist}


def apply_template_to_project(
    store: Store,
    template_id: str,
    *,
    theme_id: str,
    project_id: str | None = None,
) -> dict[str, Any]:
    cur = load_document(store, project_id)
    fresh = build_template_document(
        template_id,
        theme_id=theme_id,
        name=cur.get("name"),
        game_tag=str(cur.get("gameTag") or ""),
        project_id=str(cur.get("projectId")),
    )
    fresh["revision"] = int(cur.get("revision", 0))
    saved = save_document(store, fresh, make_active=(project_id is None), record_undo=True)
    return {"document": saved, **list_projects(store), **history_status(store, saved["projectId"])}


def append_template_to_project(
    store: Store,
    template_id: str,
    *,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Non-destructively append a template's artboard(s) onto the current project canvas."""
    cur = load_document(store, project_id)
    cur_theme = str(cur.get("themeId") or "").strip()
    tpl_doc = build_template_document(template_id, theme_id=cur_theme)
    existing = cur.setdefault("artboards", [])
    existing_ids = {str(a.get("id")) for a in existing}
    max_x = max((int(a.get("x", 0)) + int(a.get("width", 960)) for a in existing), default=-60)
    base_x = max_x + 60 if existing else 0
    added_ids: list[str] = []

    for idx, src_ab in enumerate(tpl_doc.get("artboards") or []):
        ab = copy.deepcopy(src_ab)
        ab_id = str(ab.get("id") or f"ab_{uuid.uuid4().hex[:6]}")
        if ab_id in existing_ids:
            ab_id = f"{ab_id}_{uuid.uuid4().hex[:5]}"
            if isinstance(ab.get("root"), dict):
                ab["root"] = _reid_tree(ab["root"])
        ab["id"] = ab_id
        existing_ids.add(ab_id)
        ab["x"] = base_x + (idx % 2) * 1020
        ab["y"] = (idx // 2) * 600
        existing.append(ab)
        added_ids.append(ab_id)

    saved = save_document(store, cur, make_active=(project_id is None), record_undo=True)
    return {"document": saved, "addedArtboardIds": added_ids, **list_projects(store), **history_status(store, saved["projectId"])}


def _reid_tree(node: dict[str, Any]) -> dict[str, Any]:
    cloned = copy.deepcopy(node)
    base = str(cloned.get("id") or "n").split("_dup_")[0]
    cloned["id"] = f"{base}_dup_{uuid.uuid4().hex[:5]}"
    if isinstance(cloned.get("children"), list):
        cloned["children"] = [_reid_tree(ch) for ch in cloned["children"] if isinstance(ch, dict)]
    return cloned


def _duplicate_node_in_tree(parent: dict[str, Any], node_id: str) -> str | None:
    children = parent.get("children")
    if not isinstance(children, list):
        return None
    for idx, ch in enumerate(children):
        if isinstance(ch, dict):
            if ch.get("id") == node_id:
                dup = _reid_tree(ch)
                if dup.get("name"):
                    dup["name"] = tr("{name} 副本", name=dup["name"])
                children.insert(idx + 1, dup)
                return dup["id"]
            sub = _duplicate_node_in_tree(ch, node_id)
            if sub:
                return sub
    return None


def _find_node(node: dict[str, Any], node_id: str) -> dict[str, Any] | None:
    if node.get("id") == node_id:
        return node
    for ch in node.get("children") or []:
        if isinstance(ch, dict):
            found = _find_node(ch, node_id)
            if found is not None:
                return found
    return None


def _delete_node(parent: dict[str, Any], node_id: str) -> bool:
    children = parent.get("children")
    if not isinstance(children, list):
        return False
    for idx, ch in enumerate(children):
        if isinstance(ch, dict):
            if ch.get("id") == node_id:
                children.pop(idx)
                return True
            if _delete_node(ch, node_id):
                return True
    return False


def _count_nodes(node: dict[str, Any]) -> int:
    total = 1
    for ch in node.get("children") or []:
        if isinstance(ch, dict):
            total += _count_nodes(ch)
    return total


def summarize_document(doc: dict[str, Any]) -> dict[str, Any]:
    abs_summary = []
    total_nodes = 0
    for ab in doc.get("artboards") or []:
        cnt = _count_nodes(ab["root"]) if isinstance(ab.get("root"), dict) else 0
        total_nodes += cnt
        abs_summary.append(
            {
                "id": ab.get("id"),
                "name": ab.get("name"),
                "x": ab.get("x", 0),
                "y": ab.get("y", 0),
                "width": ab.get("width", 960),
                "height": ab.get("height", 540),
                "backdrop": ab.get("backdrop", "dark_scene"),
                "rootId": (ab.get("root") or {}).get("id"),
                "nodeCount": cnt,
            }
        )
    return {
        "projectId": doc.get("projectId"),
        "name": doc.get("name"),
        "gameTag": str(doc.get("gameTag") or ""),
        "templateId": doc.get("templateId"),
        "themeId": doc.get("themeId"),
        "revision": doc.get("revision", 1),
        "updatedAt": doc.get("updatedAt"),
        "artboardCount": len(abs_summary),
        "totalNodes": total_nodes,
        "artboards": abs_summary,
        "tokens": doc.get("tokens") or {},
    }


def apply_operations(
    store: Store,
    operations: list[dict[str, Any]],
    *,
    project_id: str | None = None,
) -> dict[str, Any]:
    # Serialize the entire read/modify/write transition for desktop and MCP editors.
    with _UI_LOCK:
        return _apply_operations_locked(store, operations, project_id)


def _apply_operations_locked(store: Store, operations: list[dict[str, Any]], project_id: str | None):
    if not isinstance(operations, list) or not operations:
        raise Problem(422, "operations must be a non-empty list")
    doc = load_document(store, project_id)
    applied: list[dict[str, Any]] = []

    for idx, op in enumerate(operations):
        if not isinstance(op, dict):
            raise Problem(422, f"operation[{idx}] must be an object")
        kind = str(op.get("op") or "").strip().lower()

        if kind == "apply_theme":
            tid = str(op.get("themeId") or "")
            if tid not in UI_THEMES:
                raise Problem(404, f"Unknown themeId: {tid}")
            doc["themeId"] = tid
            doc["tokens"] = copy.deepcopy(UI_THEMES[tid]["tokens"])
            applied.append({"op": kind, "themeId": tid})

        elif kind == "set_tokens":
            patch = op.get("tokens")
            if not isinstance(patch, dict):
                raise Problem(422, "set_tokens requires tokens object")
            tokens = doc.setdefault("tokens", {})
            for k, v in patch.items():
                if isinstance(k, str) and k.strip():
                    tokens[k.strip()] = v
            applied.append({"op": kind, "keys": list(patch.keys())})

        elif kind == "create_artboard":
            ab_id = str(op.get("id") or f"ab_{uuid.uuid4().hex[:6]}")
            w = max(200, min(3840, int(op.get("width", 960))))
            h = max(120, min(2160, int(op.get("height", 540))))
            existing = doc.get("artboards") or []
            default_x = (len(existing) % 2) * 1020
            default_y = (len(existing) // 2) * 600
            root_node = op.get("root")
            if not isinstance(root_node, dict):
                root_node = {
                    "id": f"{ab_id}_root",
                    "type": "frame",
                    "name": str(op.get("name") or tr("新画板")),
                    "layout": "vertical",
                    "width": w,
                    "height": h,
                    "padding": 18,
                    "gap": 12,
                    "fill": "$glass",
                    "blur": 12,
                    "stroke": "$border",
                    "strokeWidth": 1,
                    "radius": "$radiusLg",
                    "children": [],
                }
            ab = {
                "id": ab_id,
                "name": str(op.get("name") or tr("画板 {index}", index=len(existing) + 1)),
                "x": int(op.get("x", default_x)),
                "y": int(op.get("y", default_y)),
                "width": w,
                "height": h,
                "backdrop": str(op.get("backdrop") or "dark_scene"),
                "root": root_node,
            }
            doc.setdefault("artboards", []).append(ab)
            applied.append({"op": kind, "artboardId": ab_id})

        elif kind == "update_artboard":
            ab_id = str(op.get("artboardId") or "")
            target_ab = next((a for a in doc.get("artboards") or [] if a.get("id") == ab_id), None)
            if not target_ab:
                raise Problem(404, f"Artboard not found: {ab_id}")
            for field in ("name", "x", "y", "width", "height", "backdrop"):
                if field in op and op[field] is not None:
                    target_ab[field] = op[field]
            if "width" in op and isinstance(target_ab.get("root"), dict):
                target_ab["root"]["width"] = int(target_ab["width"])
            if "height" in op and isinstance(target_ab.get("root"), dict):
                target_ab["root"]["height"] = int(target_ab["height"])
            applied.append({"op": kind, "artboardId": ab_id})

        elif kind == "delete_artboard":
            ab_id = str(op.get("artboardId") or "")
            before = len(doc.get("artboards") or [])
            doc["artboards"] = [a for a in doc.get("artboards") or [] if a.get("id") != ab_id]
            if len(doc["artboards"]) == before:
                raise Problem(404, f"Artboard not found: {ab_id}")
            applied.append({"op": kind, "artboardId": ab_id})

        elif kind == "duplicate_artboard":
            ab_id = str(op.get("artboardId") or "")
            src_ab = next((a for a in doc.get("artboards") or [] if a.get("id") == ab_id), None)
            if not src_ab:
                raise Problem(404, f"Artboard not found: {ab_id}")
            new_ab_id = f"ab_{uuid.uuid4().hex[:6]}"
            cloned_ab = copy.deepcopy(src_ab)
            cloned_ab["id"] = new_ab_id
            cloned_ab["name"] = str(op.get("name") or tr("{name} 副本", name=src_ab.get("name") or tr("画板")))
            cloned_ab["x"] = int(src_ab.get("x", 0)) + int(src_ab.get("width", 960)) + 60
            if isinstance(cloned_ab.get("root"), dict):
                cloned_ab["root"] = _reid_tree(cloned_ab["root"])
            doc.setdefault("artboards", []).append(cloned_ab)
            applied.append({"op": kind, "artboardId": new_ab_id, "sourceId": ab_id})

        elif kind == "add_node":
            parent_id = str(op.get("parentId") or "")
            node_spec = op.get("node")
            if not isinstance(node_spec, dict):
                raise Problem(422, "add_node requires node object")
            node = copy.deepcopy(node_spec)
            if not node.get("id"):
                node["id"] = f"n_{uuid.uuid4().hex[:8]}"
            parent_node = None
            for ab in doc.get("artboards") or []:
                if ab.get("id") == parent_id:
                    parent_node = ab.get("root")
                    break
                if isinstance(ab.get("root"), dict):
                    parent_node = _find_node(ab["root"], parent_id)
                    if parent_node is not None:
                        break
            if parent_node is None:
                raise Problem(404, f"Parent node/artboard not found: {parent_id}")
            children = parent_node.setdefault("children", [])
            if not isinstance(children, list):
                children = []
                parent_node["children"] = children
            ins_idx = op.get("index")
            if isinstance(ins_idx, int) and 0 <= ins_idx <= len(children):
                children.insert(ins_idx, node)
            else:
                children.append(node)
            applied.append({"op": kind, "nodeId": node["id"], "parentId": parent_id})

        elif kind == "update_node":
            node_id = str(op.get("nodeId") or "")
            patch = op.get("patch") if isinstance(op.get("patch"), dict) else {
                k: v for k, v in op.items() if k not in ("op", "nodeId")
            }
            target_node = None
            for ab in doc.get("artboards") or []:
                if isinstance(ab.get("root"), dict):
                    target_node = _find_node(ab["root"], node_id)
                    if target_node is not None:
                        break
            if target_node is None:
                raise Problem(404, f"Node not found: {node_id}")
            for k, v in patch.items():
                if k != "id":
                    target_node[k] = v
            applied.append({"op": kind, "nodeId": node_id, "keys": list(patch.keys())})

        elif kind == "delete_node":
            node_id = str(op.get("nodeId") or "")
            removed = False
            for ab in doc.get("artboards") or []:
                if isinstance(ab.get("root"), dict) and _delete_node(ab["root"], node_id):
                    removed = True
                    break
            if not removed:
                raise Problem(404, f"Node not found (or is artboard root): {node_id}")
            applied.append({"op": kind, "nodeId": node_id})

        elif kind == "duplicate_node":
            node_id = str(op.get("nodeId") or "")
            new_id = None
            for ab in doc.get("artboards") or []:
                if isinstance(ab.get("root"), dict):
                    new_id = _duplicate_node_in_tree(ab["root"], node_id)
                    if new_id:
                        break
            if not new_id:
                raise Problem(404, f"Node not found (or is artboard root): {node_id}")
            applied.append({"op": kind, "nodeId": new_id, "sourceId": node_id})

        elif kind == "rename_project":
            doc["name"] = str(op.get("name") or doc.get("name") or tr("未命名 UI 工程"))
            if "gameTag" in op and op["gameTag"] is not None:
                doc["gameTag"] = str(op["gameTag"]).strip()
            applied.append({"op": kind, "name": doc["name"], "gameTag": doc.get("gameTag")})

        else:
            raise Problem(422, f"Unsupported UI mutation op: {kind}")

    saved = save_document(store, doc, make_active=(project_id is None), record_undo=True)
    return {"document": saved, "applied": applied, **list_projects(store), **history_status(store, saved["projectId"])}


# ============================================================================
# 5. Token Resolver + Deterministic Auto-Layout Engine + SVG / Engine Exporters
# ============================================================================

def resolve_token(value: Any, tokens: dict[str, Any], default: Any = "") -> Any:
    if value is None:
        return default
    if isinstance(value, str) and value.startswith("$"):
        key = value[1:]
        if key not in tokens:
            raise Problem(422, f"Missing UI design token: {value}")
        return tokens[key]
    return value


def _pad4(padding: Any) -> tuple[float, float, float, float]:
    if isinstance(padding, (int, float)):
        v = float(padding)
        return (v, v, v, v)
    if isinstance(padding, list) and len(padding) == 4:
        return tuple(float(x) for x in padding)  # type: ignore[return-value]
    return (0.0, 0.0, 0.0, 0.0)


def _measure_intrinsic(node: dict[str, Any], tokens: dict[str, Any]) -> tuple[float, float]:
    ntype = node.get("type", "frame")
    w = node.get("width")
    h = node.get("height")
    iw = float(w) if isinstance(w, (int, float)) else 0.0
    ih = float(h) if isinstance(h, (int, float)) else 0.0

    if ntype == "text":
        txt = str(node.get("text") or "")
        fs = float(node.get("fontSize", 12))
        est_w = max(24.0, sum(fs * (0.98 if ord(ch) > 127 else 0.58) for ch in txt))
        return (iw or est_w, ih or (fs * 1.4))
    if ntype == "path":
        sz = float(node.get("size", 20))
        return (iw or sz, ih or sz)
    if ntype == "progress":
        lbl = node.get("label")
        return (iw or 160.0, (ih or 10.0) + (18.0 if lbl else 0.0))
    if ntype == "radial":
        sz = float(node.get("size", 280))
        return (iw or sz, ih or sz)
    if ntype == "slot_grid":
        cols = max(1, int(node.get("columns", 4)))
        rows = max(1, int(node.get("rows", 1)))
        ss = float(node.get("slotSize", 60))
        gap = float(node.get("gap", 6))
        return (iw or (cols * ss + (cols - 1) * gap), ih or (rows * ss + (rows - 1) * gap))
    if ntype in ("rect", "ellipse"):
        return (iw or 48.0, ih or 48.0)

    # Frame intrinsic size from children
    pt, pr, pb, pl = _pad4(node.get("padding", 0))
    gap = float(node.get("gap", 0))
    layout = node.get("layout", "vertical")
    children = [c for c in (node.get("children") or []) if isinstance(c, dict)]
    if not children:
        return (iw or (pl + pr + 40), ih or (pt + pb + 30))
    child_sizes = [_measure_intrinsic(c, tokens) for c in children]
    if layout == "horizontal":
        cw = sum(s[0] for s in child_sizes) + gap * max(0, len(child_sizes) - 1) + pl + pr
        ch = max(s[1] for s in child_sizes) + pt + pb
    else:
        cw = max(s[0] for s in child_sizes) + pl + pr
        ch = sum(s[1] for s in child_sizes) + gap * max(0, len(child_sizes) - 1) + pt + pb
    return (iw or cw, ih or ch)


def _svg_radial_sector(cx: float, cy: float, r_in: float, r_out: float, a0: float, a1: float) -> str:
    x1, y1 = cx + r_out * math.cos(a0), cy + r_out * math.sin(a0)
    x2, y2 = cx + r_out * math.cos(a1), cy + r_out * math.sin(a1)
    x3, y3 = cx + r_in * math.cos(a1), cy + r_in * math.sin(a1)
    x4, y4 = cx + r_in * math.cos(a0), cy + r_in * math.sin(a0)
    large = 1 if (a1 - a0) > math.pi else 0
    return (
        f"M {x1:.2f} {y1:.2f} A {r_out:.2f} {r_out:.2f} 0 {large} 1 {x2:.2f} {y2:.2f} "
        f"L {x3:.2f} {y3:.2f} A {r_in:.2f} {r_in:.2f} 0 {large} 0 {x4:.2f} {y4:.2f} Z"
    )


def _layout_children(node, x, y, w, h, tokens):
    """Resolve child rectangles once for SVG, Godot and Unity layouts."""
    children = [c for c in (node.get("children") or []) if isinstance(c, dict)]
    if not children:
        return
    pt, pr, pb, pl = _pad4(node.get("padding", 0))
    gap = float(node.get("gap", 0))
    layout = node.get("layout", "vertical")
    align = node.get("align", "stretch")
    justify = node.get("justify", "start")
    inner_x, inner_y = x + pl, y + pt
    inner_w, inner_h = max(1.0, w - pl - pr), max(1.0, h - pt - pb)

    if layout == "absolute":
        for ch in children:
            iw, ih = _measure_intrinsic(ch, tokens)
            cw = inner_w if ch.get("width") == "100%" else iw
            ch_h = inner_h if ch.get("height") == "100%" else ih
            yield (ch, inner_x + float(ch.get("x", 0)), inner_y + float(ch.get("y", 0)), cw, ch_h)
        return

    is_row = layout == "horizontal"
    main_avail = inner_w if is_row else inner_h
    cross_avail = inner_h if is_row else inner_w

    fixed_total = 0.0
    flex_total = 0.0
    measured: list[tuple[float, float]] = []
    for ch in children:
        iw, ih = _measure_intrinsic(ch, tokens)
        measured.append((iw, ih))
        fl = float(ch.get("flex", 0) or 0)
        if fl > 0:
            flex_total += fl
        else:
            if is_row:
                fixed_total += inner_w if ch.get("width") == "100%" else iw
            else:
                fixed_total += inner_h if ch.get("height") == "100%" else ih

    total_gaps = gap * max(0, len(children) - 1)
    rem = max(0.0, main_avail - fixed_total - total_gaps)
    eff_gap = gap
    cursor = inner_x if is_row else inner_y
    if flex_total == 0:
        if justify == "center":
            cursor += rem / 2.0
        elif justify == "end":
            cursor += rem
        elif justify == "between" and len(children) > 1:
            eff_gap = gap + rem / (len(children) - 1)

    for ch, (iw, ih) in zip(children, measured):
        fl = float(ch.get("flex", 0) or 0)
        if is_row:
            cw = (rem * (fl / flex_total)) if fl > 0 else (inner_w if ch.get("width") == "100%" else iw)
            ch_h = cross_avail if (ch.get("height") == "100%" or (align == "stretch" and not ch.get("height") and ch.get("type") == "frame")) else ih
            cy_pos = inner_y + (cross_avail - ch_h) / 2.0 if align == "center" else (inner_y + cross_avail - ch_h if align == "end" else inner_y)
            yield (ch, cursor, cy_pos, cw, ch_h)
            cursor += cw + eff_gap
        else:
            ch_h = (rem * (fl / flex_total)) if fl > 0 else (inner_h if ch.get("height") == "100%" else ih)
            cw = cross_avail if (ch.get("width") == "100%" or (align == "stretch" and not ch.get("width") and ch.get("type") in ("frame", "progress"))) else iw
            cx_pos = inner_x + (cross_avail - cw) / 2.0 if align == "center" else (inner_x + cross_avail - cw if align == "end" else inner_x)
            yield (ch, cx_pos, cursor, cw, ch_h)
            cursor += ch_h + eff_gap


def _render_node_svg(
    node: dict[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
    tokens: dict[str, Any],
    out: list[str],
) -> None:
    ntype = node.get("type", "frame")
    nid = xmlutils.escape(str(node.get("id") or ""))
    op = float(node.get("opacity", 1.0))
    op_attr = f' opacity="{op:.2f}"' if op < 0.999 else ""

    if ntype == "frame":
        fill = resolve_token(node.get("fill"), tokens, "none")
        stroke = resolve_token(node.get("stroke"), tokens, "none")
        sw = float(node.get("strokeWidth", 0))
        rad = float(resolve_token(node.get("radius"), tokens, 0) or 0)
        if fill not in ("", "none", "transparent") or (stroke not in ("", "none") and sw > 0):
            f_attr = "none" if fill in ("", "none", "transparent") else fill
            s_attr = "none" if stroke in ("", "none") else stroke
            out.append(
                f'  <rect id="{nid}" x="{x:.1f}" y="{y:.1f}" width="{max(1.0, w):.1f}" height="{max(1.0, h):.1f}" '
                f'rx="{rad:.1f}" fill="{xmlutils.escape(str(f_attr))}" stroke="{xmlutils.escape(str(s_attr))}" '
                f'stroke-width="{sw:.1f}"{op_attr} />'
            )

        for child, cx, cy, cw, ch in _layout_children(node, x, y, w, h, tokens):
            _render_node_svg(child, cx, cy, cw, ch, tokens, out)

    elif ntype == "rect":
        fill = resolve_token(node.get("fill"), tokens, "$surfaceAlt")
        stroke = resolve_token(node.get("stroke"), tokens, "none")
        sw = float(node.get("strokeWidth", 0))
        rad = float(resolve_token(node.get("radius"), tokens, 0) or 0)
        out.append(
            f'  <rect id="{nid}" x="{x:.1f}" y="{y:.1f}" width="{max(1.0, w):.1f}" height="{max(1.0, h):.1f}" '
            f'rx="{rad:.1f}" fill="{xmlutils.escape(str(fill))}" stroke="{xmlutils.escape(str(stroke))}" stroke-width="{sw:.1f}"{op_attr} />'
        )

    elif ntype == "ellipse":
        fill = resolve_token(node.get("fill"), tokens, "$accentSoft")
        stroke = resolve_token(node.get("stroke"), tokens, "$accent")
        sw = float(node.get("strokeWidth", 1))
        out.append(
            f'  <ellipse id="{nid}" cx="{x + w / 2:.1f}" cy="{y + h / 2:.1f}" rx="{max(1.0, w / 2):.1f}" ry="{max(1.0, h / 2):.1f}" '
            f'fill="{xmlutils.escape(str(fill))}" stroke="{xmlutils.escape(str(stroke))}" stroke-width="{sw:.1f}"{op_attr} />'
        )

    elif ntype == "path":
        if node.get("d"):
            d = node["d"]
        else:
            icon_name = str(node.get("icon") or "").strip()
            if icon_name not in VECTOR_ICONS:
                raise Problem(
                    422,
                    f"Unknown or missing UI vector icon: {icon_name!r} (allowed: {', '.join(sorted(VECTOR_ICONS))})",
                )
            d = VECTOR_ICONS[icon_name]
        sz = float(node.get("size", min(w, h) or 20))
        scale = sz / 24.0
        fill = resolve_token(node.get("fill"), tokens, "$accent")
        out.append(
            f'  <g id="{nid}" transform="translate({x:.1f},{y:.1f}) scale({scale:.3f})"{op_attr}>'
            f'<path d="{xmlutils.escape(str(d))}" fill="{xmlutils.escape(str(fill))}" /></g>'
        )

    elif ntype == "text":
        txt = xmlutils.escape(str(node.get("text") or ""))
        fs = float(node.get("fontSize", 12))
        fw = int(node.get("fontWeight", 500))
        color = resolve_token(node.get("color"), tokens, "$text")
        ff = resolve_token("$monoFont" if node.get("mono") else "$fontFamily", tokens, "sans-serif")
        out.append(
            f'  <text id="{nid}" x="{x:.1f}" y="{y + fs * 1.05:.1f}" fill="{xmlutils.escape(str(color))}" '
            f'font-family="{xmlutils.escape(str(ff))}" font-size="{fs:.1f}" font-weight="{fw}"{op_attr}>{txt}</text>'
        )

    elif ntype == "progress":
        val = float(node.get("value", 75))
        mx = max(1.0, float(node.get("max", 100)))
        pct = max(0.0, min(1.0, val / mx))
        bar_h = float(node.get("height", 10))
        fill = resolve_token(node.get("fill"), tokens, "$accent")
        track = resolve_token(node.get("trackFill"), tokens, "rgba(255,255,255,0.08)")
        txt_col = resolve_token("$text", tokens, "#fff")
        muted = resolve_token("$textMuted", tokens, "#94a3b8")
        lbl = node.get("label")
        bar_y = y
        if lbl:
            out.append(f'  <text x="{x:.1f}" y="{y + 11:.1f}" fill="{muted}" font-size="10.5" font-weight="600">{xmlutils.escape(str(lbl))}</text>')
            if node.get("showText"):
                out.append(f'  <text x="{x + w:.1f}" y="{y + 11:.1f}" text-anchor="end" fill="{txt_col}" font-size="10.5" font-weight="700">{int(val)}/{int(mx)}</text>')
            bar_y = y + 16
        out.append(f'  <rect x="{x:.1f}" y="{bar_y:.1f}" width="{max(2.0, w):.1f}" height="{bar_h:.1f}" rx="{bar_h / 2:.1f}" fill="{track}" />')
        out.append(f'  <rect id="{nid}" x="{x:.1f}" y="{bar_y:.1f}" width="{max(2.0, w * pct):.1f}" height="{bar_h:.1f}" rx="{bar_h / 2:.1f}" fill="{fill}" />')

    elif ntype == "radial":
        sz = float(node.get("size", min(w, h) or 280))
        cx, cy = x + sz / 2.0, y + sz / 2.0
        r_in = float(node.get("innerRadius", sz * 0.2))
        r_out = float(node.get("outerRadius", sz * 0.46))
        slices = node.get("slices") or []
        n = max(1, len(slices))
        active_idx = int(node.get("activeIndex", 0))
        gap_rad = 0.04
        surf = resolve_token("$surfaceAlt", tokens, "#1c2432")
        accent = resolve_token("$accent", tokens, "#E8DFC8")
        accent_soft = resolve_token("$accentSoft", tokens, "rgba(232,223,200,0.2)")
        border = resolve_token("$borderStrong", tokens, "rgba(255,255,255,0.28)")
        txt_col = resolve_token("$text", tokens, "#fff")
        muted = resolve_token("$textMuted", tokens, "#94a3b8")
        out.append(f'  <g id="{nid}"{op_attr}>')
        for idx, sl in enumerate(slices):
            a0 = -math.pi / 2.0 + (2 * math.pi * idx / n) - (math.pi / n) + gap_rad / 2.0
            a1 = -math.pi / 2.0 + (2 * math.pi * (idx + 1) / n) - (math.pi / n) - gap_rad / 2.0
            is_act = idx == active_idx
            d = _svg_radial_sector(cx, cy, r_in, r_out, a0, a1)
            out.append(
                f'    <path d="{d}" fill="{accent_soft if is_act else surf}" stroke="{accent if is_act else border}" stroke-width="{2.0 if is_act else 1.0}" />'
            )
            mid = (a0 + a1) / 2.0
            mr = (r_in + r_out) / 2.0
            ix, iy = cx + mr * math.cos(mid), cy + mr * math.sin(mid)
            sl_icon = str(sl.get("icon") or "").strip()
            if sl_icon:
                if sl_icon not in VECTOR_ICONS:
                    raise Problem(
                        422,
                        f"Unknown UI vector icon in radial slice: {sl_icon!r} (allowed: {', '.join(sorted(VECTOR_ICONS))})",
                    )
                ico_d = VECTOR_ICONS[sl_icon]
                out.append(f'    <g transform="translate({ix - 10:.1f},{iy - 14:.1f}) scale(0.83)"><path d="{ico_d}" fill="{accent if is_act else txt_col}" /></g>')
            out.append(
                f'    <text x="{ix:.1f}" y="{iy + 16:.1f}" text-anchor="middle" fill="{accent if is_act else muted}" font-size="10" font-weight="600">{xmlutils.escape(str(sl.get("label") or ""))}</text>'
            )
        out.append(f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_in - 4:.1f}" fill="{surf}" stroke="{border}" stroke-width="1" />')
        out.append(f'    <text x="{cx:.1f}" y="{cy - 2:.1f}" text-anchor="middle" fill="{txt_col}" font-size="14" font-weight="800">{xmlutils.escape(str(node.get("centerTitle") or ""))}</text>')
        out.append(f'    <text x="{cx:.1f}" y="{cy + 14:.1f}" text-anchor="middle" fill="{accent}" font-size="10">{xmlutils.escape(str(node.get("centerSubtitle") or ""))}</text>')
        out.append("  </g>")

    elif ntype == "slot_grid":
        cols = max(1, int(node.get("columns", 4)))
        rows = max(1, int(node.get("rows", 1)))
        ss = float(node.get("slotSize", 60))
        gap = float(node.get("gap", 6))
        cell_map = {int(c.get("index", -1)): c for c in (node.get("cells") or []) if isinstance(c, dict)}
        surf = resolve_token("$surfaceAlt", tokens, "#1c2432")
        accent = resolve_token("$accent", tokens, "#E8DFC8")
        accent_soft = resolve_token("$accentSoft", tokens, "rgba(232,223,200,0.16)")
        border = resolve_token("$border", tokens, "rgba(255,255,255,0.16)")
        txt_col = resolve_token("$text", tokens, "#fff")
        muted = resolve_token("$textMuted", tokens, "#94a3b8")
        out.append(f'  <g id="{nid}"{op_attr}>')
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                sx = x + c * (ss + gap)
                sy = y + r * (ss + gap)
                cell = cell_map.get(idx)
                is_act = bool(cell and cell.get("active"))
                out.append(
                    f'    <rect x="{sx:.1f}" y="{sy:.1f}" width="{ss:.1f}" height="{ss:.1f}" rx="5" '
                    f'fill="{accent_soft if is_act else surf}" stroke="{accent if is_act else border}" stroke-width="{1.5 if is_act else 1}" />'
                )
                if cell:
                    cell_icon = str(cell.get("icon") or "").strip()
                    if cell_icon:
                        if cell_icon not in VECTOR_ICONS:
                            raise Problem(
                                422,
                                f"Unknown UI vector icon in slot_grid cell: {cell_icon!r} (allowed: {', '.join(sorted(VECTOR_ICONS))})",
                            )
                        ico_d = VECTOR_ICONS[cell_icon]
                        out.append(f'    <g transform="translate({sx + ss / 2 - 11:.1f},{sy + ss / 2 - 14:.1f}) scale(0.92)"><path d="{ico_d}" fill="{accent if is_act else txt_col}" /></g>')
                    if cell.get("label"):
                        out.append(f'    <text x="{sx + ss / 2:.1f}" y="{sy + ss - 6:.1f}" text-anchor="middle" fill="{muted}" font-size="9">{xmlutils.escape(str(cell["label"]))}</text>')
                    if cell.get("qty") is not None:
                        out.append(f'    <text x="{sx + ss - 5:.1f}" y="{sy + 12:.1f}" text-anchor="end" fill="{accent}" font-size="9.5" font-weight="700">×{cell["qty"]}</text>')
        out.append("  </g>")


def export_artboard_svg(doc: dict[str, Any], artboard_id: str | None = None) -> tuple[str, str]:
    artboards = doc.get("artboards") or []
    if not artboards:
        raise Problem(404, "No artboards in document")
    ab = next((a for a in artboards if a.get("id") == artboard_id), artboards[0]) if artboard_id else artboards[0]
    tokens = doc.get("tokens")
    if not isinstance(tokens, dict) or not tokens:
        raise Problem(422, tr("UI 文档缺少设计令牌 tokens"))
    w = float(ab.get("width", 960))
    h = float(ab.get("height", 540))
    bg = resolve_token("$bg", tokens, "#0C1016")
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(w)}" height="{int(h)}" viewBox="0 0 {int(w)} {int(h)}">',
        f'  <title>{xmlutils.escape(str(ab.get("name") or "AssetStudio UI"))}</title>',
        f'  <rect width="{int(w)}" height="{int(h)}" fill="{xmlutils.escape(str(bg))}" />',
    ]
    if isinstance(ab.get("root"), dict):
        _render_node_svg(ab["root"], 0.0, 0.0, w, h, tokens, lines)
    lines.append("</svg>")
    return (f"{ab.get('id', 'ui')}.svg", "\n".join(lines))


def export_ue5_umg_python(doc: dict[str, Any], artboard_id: str | None = None) -> tuple[str, str]:
    """Generate an executable Unreal Engine 5 Editor Python script that builds native UMG WidgetBlueprint."""
    artboards = doc.get("artboards") or []
    if not artboards:
        raise Problem(404, "No artboards in document")
    ab = next((a for a in artboards if a.get("id") == artboard_id), artboards[0]) if artboard_id else artboards[0]
    safe_name = "WBP_" + "".join(ch if ch.isalnum() else "_" for ch in str(ab.get("id") or "AssetStudioUI")).strip("_")
    payload_json = json.dumps({"artboard": ab, "tokens": doc.get("tokens") or {}}, ensure_ascii=False, indent=2)
    script = f'''"""Auto-generated by AssetStudio UI Vector Studio -> Unreal Engine 5 UMG Builder.
Run inside UE5 Python Console: exec(open(r"<path_to_script>", encoding="utf-8").read())
Creates: /Game/UI/{safe_name}
"""
import json
import unreal

PACKAGE_PATH = "/Game/UI"
ASSET_NAME = "{safe_name}"

UI_SPEC = json.loads(r"""{payload_json}""")


def parse_hex_color(val, tokens, default=(0.12, 0.16, 0.22, 0.9)):
    if isinstance(val, str) and val.startswith("$"):
        val = tokens.get(val[1:], "")
    if not isinstance(val, str) or not val or val in ("none", "transparent"):
        return unreal.LinearColor(0.0, 0.0, 0.0, 0.0)
    if val.startswith("#") and len(val) in (7, 9):
        r = int(val[1:3], 16) / 255.0
        g = int(val[3:5], 16) / 255.0
        b = int(val[5:7], 16) / 255.0
        a = int(val[7:9], 16) / 255.0 if len(val) == 9 else 1.0
        return unreal.LinearColor(r, g, b, a)
    if val.startswith("rgba("):
        parts = [float(p.strip()) for p in val[5:-1].split(",")]
        return unreal.LinearColor(parts[0] / 255.0, parts[1] / 255.0, parts[2] / 255.0, parts[3])
    return unreal.LinearColor(*default)


def build_widget_node(tree, node, tokens):
    ntype = node.get("type", "frame")
    wname = str(node.get("id") or "Widget").replace("-", "_")
    if ntype == "text":
        tb = tree.construct_widget(unreal.TextBlock, wname)
        tb.set_text(str(node.get("text") or ""))
        tb.set_color_and_opacity(unreal.SlateColor(parse_hex_color(node.get("color", "$text"), tokens)))
        return tb
    if ntype == "progress":
        pb = tree.construct_widget(unreal.ProgressBar, wname)
        val = float(node.get("value", 50))
        mx = max(1.0, float(node.get("max", 100)))
        pb.set_percent(val / mx)
        pb.set_fill_color_and_opacity(parse_hex_color(node.get("fill", "$accent"), tokens))
        return pb
    if ntype == "slot_grid":
        grid = tree.construct_widget(unreal.UniformGridPanel, wname)
        cols = max(1, int(node.get("columns", 4)))
        rows = max(1, int(node.get("rows", 1)))
        for r in range(rows):
            for c in range(cols):
                slot_b = tree.construct_widget(unreal.Border, f"{{wname}}_cell_{{r}}_{{c}}")
                slot_b.set_brush_color(parse_hex_color("$surfaceAlt", tokens))
                grid.add_child_to_uniform_grid(slot_b, r, c)
        return grid
    if ntype == "radial":
        ov = tree.construct_widget(unreal.Overlay, wname)
        title = tree.construct_widget(unreal.TextBlock, f"{{wname}}_center")
        title.set_text(str(node.get("centerTitle") or ""))
        ov.add_child_to_overlay(title)
        return ov
    if ntype == "frame":
        layout = node.get("layout", "vertical")
        box = tree.construct_widget(unreal.HorizontalBox if layout == "horizontal" else unreal.VerticalBox, f"{{wname}}_box")
        for ch in node.get("children") or []:
            child_w = build_widget_node(tree, ch, tokens)
            if child_w is not None:
                box.add_child(child_w)
        if node.get("blur"):
            blur = tree.construct_widget(unreal.BackgroundBlur, f"{{wname}}_blur")
            blur.set_blur_strength(float(node.get("blur", 10)))
            blur.set_content(box)
            return blur
        border = tree.construct_widget(unreal.Border, wname)
        border.set_brush_color(parse_hex_color(node.get("fill", "transparent"), tokens))
        border.set_content(box)
        return border
    return tree.construct_widget(unreal.Border, wname)


def run():
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    factory = unreal.WidgetBlueprintFactory()
    wbp = asset_tools.create_asset(ASSET_NAME, PACKAGE_PATH, unreal.WidgetBlueprint, factory)
    tree = wbp.widget_tree
    canvas = tree.construct_widget(unreal.CanvasPanel, "RootCanvas")
    tree.root_widget = canvas
    root_widget = build_widget_node(tree, UI_SPEC["artboard"]["root"], UI_SPEC["tokens"])
    slot = canvas.add_child_to_canvas(root_widget)
    slot.set_auto_size(False)
    slot.set_size(unreal.Vector2D(UI_SPEC["artboard"]["width"], UI_SPEC["artboard"]["height"]))
    unreal.EditorAssetLibrary.save_loaded_asset(wbp)
    unreal.log(f"[AssetStudio UI] Built {{PACKAGE_PATH}}/{{ASSET_NAME}} successfully.")


if __name__ == "__main__":
    run()
'''
    return (f"{safe_name}_ue5_umg.py", script)


def _engine_files(doc: dict[str, Any], artboard_id: str | None, engine: str):
    from .ui_engine import build_files
    boards = doc.get("artboards") or []
    ab = next((item for item in boards if not artboard_id or item.get("id") == artboard_id), None)
    if not ab:
        raise Problem(404, tr("找不到要导出的画板，请重新选择"))
    tokens = doc.get("tokens")
    if not isinstance(tokens, dict) or not tokens:
        raise Problem(422, tr("UI 文档缺少设计令牌 tokens"))
    return build_files(ab, tokens, engine)


def export_unity_uitoolkit(doc: dict[str, Any], artboard_id: str | None = None) -> tuple[str, str]:
    filename, files = _engine_files(doc, artboard_id, "unity")
    return filename, files[filename].decode("utf-8")


def export_godot_tscn(doc: dict[str, Any], artboard_id: str | None = None) -> tuple[str, str]:
    filename, files = _engine_files(doc, artboard_id, "godot")
    return filename, files[filename].decode("utf-8")


def export_ui(
    store: Store,
    *,
    fmt: str = "svg",
    artboard_id: str | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    doc = load_document(store, project_id)
    fmt_low = fmt.strip().lower()
    files = {}
    if artboard_id and not any(ab.get("id") == artboard_id for ab in doc.get("artboards", [])):
        raise Problem(404, tr("找不到要导出的画板，请重新选择"))
    if fmt_low == "svg":
        filename, content = export_artboard_svg(doc, artboard_id)
        mime = "image/svg+xml"
    elif fmt_low in ("ue5", "unreal", "umg"):
        filename, content = export_ue5_umg_python(doc, artboard_id)
        mime = "text/x-python"
    elif fmt_low in ("unity", "uxml"):
        filename, files = _engine_files(doc, artboard_id, "unity")
        content = files[filename].decode("utf-8")
        mime = "application/xml"
    elif fmt_low in ("godot", "tscn"):
        filename, files = _engine_files(doc, artboard_id, "godot")
        content = files[filename].decode("utf-8")
        mime = "text/plain"
    elif fmt_low == "json":
        ab_label = artboard_id or doc.get("projectId", "ui_doc")
        filename = f"{ab_label}.ui.json"
        content = json.dumps(doc, ensure_ascii=False, indent=2)
        mime = "application/json"
    else:
        raise Problem(422, f"Unsupported UI export format: {fmt}. Use svg, ue5, unity, godot, or json.")

    out_dir = _exports_dir(store)
    filename = re.sub(r"[^\w.-]", "_", filename)[:180]
    if not filename or filename.startswith("."):
        raise Problem(422, tr("画板名称无效"))
    # Keep exports and sidecars from different projects and revisions separate.
    out_dir = out_dir / f"{Path(filename).stem}_{uuid.uuid4().hex[:10]}"
    out_dir.mkdir()
    from . import commercial
    from .presets import licence_mark

    licence, licence_until = commercial.OWN_WORK["licence"], commercial.OWN_WORK["licenceUntil"]
    licence_fields = licence_mark.manifest_fields(licence, licence_until)
    licence_line = licence_mark.report_line(licence, licence_until)
    bundle = {}
    if files:
        manifest = []
        buffer = io.BytesIO()
        manifest_bytes = json.dumps(
            {"schemaVersion": 1, "target": fmt_low, **licence_fields, "licenceNotice": licence_line},
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8")
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", manifest_bytes)
            for key, data in files.items():
                path = out_dir / key
                path.write_bytes(data)
                archive.writestr(key, data)
                manifest.append({"filename": key, "path": str(path), "bytes": len(data)})
        (out_dir / "manifest.json").write_bytes(manifest_bytes)
        zipped = buffer.getvalue()
        archive_path = out_dir / f"{Path(filename).stem}.zip"
        archive_path.write_bytes(zipped)
        bundle = {"files": manifest, "archivePath": str(archive_path), "archiveBytes": len(zipped),
                  "archiveBase64": base64.b64encode(zipped).decode("ascii")}
    else:
        (out_dir / filename).write_text(content, encoding="utf-8")
    out_path = out_dir / filename
    return {
        **bundle,
        **licence_fields,
        "licenceNotice": licence_line,
        "format": fmt_low,
        "filename": filename,
        "mime": mime,
        "path": str(out_path),
        "bytes": len(content.encode("utf-8")),
        "content": content,
    }
