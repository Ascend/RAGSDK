import streamlit as st
import requests
import json
import math
import os
import re
import time
import threading
import hashlib
import uuid
import html
from typing import List, Optional
from urllib.parse import urlsplit

# ==================== 设计令牌（Design Tokens） ====================
# 全站统一设计规范：色彩、间距、圆角、阴影、字体层级
THEME = {
    # 语义色（取自“知栈”高保真稿：柔和纸面 + 紫罗兰品牌色）
    "primary": "#6146df",
    "primary_hover": "#5034ce",
    "secondary": "#626b81",
    "success": "#13815e",
    "warning": "#b26a1b",
    "danger": "#bd3e58",
    "info": "#3c68c8",
    # 中性色（表面层）
    "bg_page": "#f7f8fc",
    "bg_surface": "#ffffff",
    "bg_subtle": "#f6f5fb",
    "border": "#e8eaf2",
    "border_strong": "#dce0ed",
    # 文本色
    "text_primary": "#1b2032",
    "text_secondary": "#626b81",
    "text_disabled": "#788197",
    # 图谱专用（浅色画布）
    "graph_bg": "#f7f8fc",
    "graph_font": "#1b2032",
    # 间距（8dp 栅格）
    "space_xs": "8px",
    "space_sm": "16px",
    "space_md": "24px",
    "space_lg": "32px",
    "space_xl": "48px",
    # 圆角
    "radius_sm": "6px",
    "radius_md": "8px",
    "radius_lg": "14px",
}

# 图谱配色规范（按节点类型 / 关系语义区分）
GRAPH_THEME = {
    # 节点配色：按 type 属性区分颜色 + 形状（与工作台紫/绿/琥珀色系一致）
    "node_colors": {
        "entity":   {"background": "#6146df", "border": "#5034ce",
                     "shape": "dot",     "size": 18},
        "event":    {"background": "#d08a2e", "border": "#a86a17",
                     "shape": "diamond", "size": 16},
        "raw_text": {"background": "#9aa1b5", "border": "#777f95",
                     "shape": "box",     "size": 12},
        "default":  {"background": "#7c8499", "border": "#5f6678",
                     "shape": "dot",     "size": 16},
    },
    # 边配色：按 relation 语义分类
    "edge_colors": {
        "spatial":  "#3f9e7c",
        "temporal": "#8b6cf0",
        "belong":   "#4f8fbf",
        "event":    "#d08a2e",
        "text":     "#9aa1b5",
        "default":  "#7c8499",
    },
    # 关系类型→分类映射（关键词匹配）
    "relation_keywords": {
        "spatial":  ["位于", "坐落", "地处", "地址", "所在"],
        "temporal": ["成立", "发生", "创建", "before", "after", "同时", "时间"],
        "belong":   ["隶属", "属于", "子公司", "控股", "下属", "包含"],
        "event":    ["participate", "导致", "because", "结果", "参与"],
        "text":     ["text_conclude"],
    },
}

# Lucide 图标 SVG path 数据（线性风格，stroke-width=1.5，圆角线帽）
_ICONS = {
    "book-open": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>',
    "settings": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/></svg>',
    "plug-zap": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12.56 6.08 9 9.6l-3.5-3.5L2 9.6"/><path d="m6 15 6-6"/><path d="M18 9V3"/><path d="M6 18h12"/><path d="m15 6 3 3-3 3"/></svg>',
    "upload": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/></svg>',
    "message-circle": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M7.9 20A9 9 0 1 0 4 16.1L2 22Z"/></svg>',
    "folder-open": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.55 6a2 2 0 0 1-1.94 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2"/></svg>',
    "git-merge": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="18" cy="18" r="3"/><circle cx="6" cy="6" r="3"/><path d="M6 21V9a9 9 0 0 0 9 9"/></svg>',
    "git-fork": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="18" r="3"/><circle cx="6" cy="6" r="3"/><circle cx="18" cy="6" r="3"/><path d="M18 9v2c0 .6-.4 1-1 1H7c-.6 0-1-.4-1-1V9"/><path d="M12 12v3"/></svg>',
    "refresh-cw": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M3 21v-5h5"/></svg>',
    "plus": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14"/><path d="M12 5v14"/></svg>',
    "play": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polygon points="6 3 20 12 6 21 6 3"/></svg>',
    "file-text": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/></svg>',
    "list": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12h.01"/><path d="M3 18h.01"/><path d="M3 6h.01"/><path d="M8 12h13"/><path d="M8 18h13"/><path d="M8 6h13"/></svg>',
    "clipboard-list": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect width="8" height="4" x="8" y="2" rx="1" ry="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="M12 11h4"/><path d="M12 16h4"/><path d="M8 11h.01"/><path d="M8 16h.01"/></svg>',
    "trash-2": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" x2="10" y1="11" y2="17"/><line x1="14" x2="14" y1="11" y2="17"/></svg>',
    "eye": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>',
    "eye-off": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9.88 9.88a3 3 0 1 0 4.24 4.24"/><path d="M10.73 5.08A10.43 10.43 0 0 1 12 5c7 0 10 7 10 7a13.16 13.16 0 0 1-1.67 2.68"/><path d="M6.61 6.61A13.526 13.526 0 0 0 2 12s3 7 10 7a9.74 9.74 0 0 0 5.39-1.61"/><line x1="2" x2="22" y1="2" y2="22"/></svg>',
    "network": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="16" y="16" width="6" height="6" rx="1"/><rect x="2" y="16" width="6" height="6" rx="1"/><rect x="9" y="2" width="6" height="6" rx="1"/><path d="M5 16v-3a1 1 0 0 1 1-1h12a1 1 0 0 1 1 1v3"/><path d="M12 12V8"/></svg>',
    "shuffle": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="m18 14 4 4-4 4"/><path d="m18 2 4 4-4 4"/><path d="M2 18h1.973a4 4 0 0 0 3.3-1.7l5.454-8.6a4 4 0 0 1 3.3-1.7H22"/><path d="M2 6h1.972a4 4 0 0 1 3.6 2.2"/><path d="M22 18h-6.041a4 4 0 0 1-3.3-1.8l-.359-.45"/></svg>',
    "lightbulb": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg>',
    "pin": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/></svg>',
    "check-circle": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21.801 10A10 10 0 1 1 17 3.335"/><path d="m9 11 3 3L22 4"/></svg>',
    "x-circle": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/></svg>',
    "layers": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 12.18-9.17 4.16a2 2 0 0 1-1.66 0L2 12.18"/><path d="m22 17.18-9.17 4.16a2 2 0 0 1-1.66 0L2 17.18"/></svg>',
    "image": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="18" x="3" y="3" rx="2" ry="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/></svg>',
    "audio-lines": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M2 10v3"/><path d="M6 6v11"/><path d="M10 3v18"/><path d="M14 8v7"/><path d="M18 5v13"/><path d="M22 10v3"/></svg>',
    "video": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="m16 13 5.223 3.482a.5.5 0 0 0 .777-.416V7.87a.5.5 0 0 0-.752-.432L16 10.5"/><rect x="2" y="6" width="14" height="12" rx="2"/></svg>',
    "search": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>',
    "database": '<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg>',
}


def icon(name: str, size: int = 18, color: str = "currentColor") -> str:
    """返回内联 SVG 图标 HTML 字符串，用于 st.markdown(unsafe_allow_html=True)。

    Args:
        name: 图标名称（见 _ICONS 字典键）
        size: 图标尺寸（px）
        color: 描边颜色（CSS 颜色值或 currentColor）
    """
    svg_template = _ICONS.get(name, "")
    if not svg_template:
        return ""
    return svg_template.replace("{size}", str(size)).replace("{color}", color)


def icon_md(name: str, size: int = 18, color: str = THEME["primary"]) -> str:
    """返回可用于 Markdown 文本的图标 HTML（带 inline-block 对齐）。"""
    svg = icon(name, size, color)
    if not svg:
        return ""
    return f'<span style="display:inline-block;vertical-align:middle;margin-right:6px;">{svg}</span>'


# ==================== 图谱渲染辅助函数 ====================
def _truncate_label(text: str, max_len: int = 10) -> str:
    """截断文本，超长加省略号。"""
    text = str(text).strip()
    if len(text) <= max_len:
        return text
    return text[:max_len] + "…"


def _format_tooltip(node_name: str, attrs: dict) -> str:
    """格式化节点 tooltip 为纯文本。

    pyvis 将 title 传入 vis.js 时会进行 JSON 序列化，
    HTML 标签（如 <b>、<br>、<hr>）会被转义为字面文本而非渲染。
    因此使用纯文本 + 换行符（\\n）格式。
    """
    if not attrs:
        return node_name
    node_type = attrs.get("type", "")
    header = f"[{node_type}] {node_name}" if node_type else node_name
    rows = []
    for k, v in attrs.items():
        # file_id 可能很长，截断显示
        if k == "file_id" and len(str(v)) > 80:
            v = str(v)[:80] + "…"
        rows.append(f"  {k}: {v}")
    attrs_text = "\n".join(rows)
    return f"{header}\n{attrs_text}"


def _classify_relation(relation: str) -> str:
    """根据关系名称匹配语义分类。"""
    relation_lower = str(relation).lower()
    for category, keywords in GRAPH_THEME["relation_keywords"].items():
        if any(kw.lower() in relation_lower for kw in keywords):
            return category
    return "default"


def _get_node_style(node_type: str) -> dict:
    """获取节点类型的样式配置。"""
    return GRAPH_THEME["node_colors"].get(node_type,
                                           GRAPH_THEME["node_colors"]["default"])


def _build_graph_legend() -> str:
    """生成图谱图例 HTML（颜色随主题自适应：使用 CSS 变量）。"""
    # 节点类型图例
    node_items = []
    for ntype, style in GRAPH_THEME["node_colors"].items():
        if ntype == "default":
            continue
        shape = style["shape"]
        color = style["background"]
        label_map = {"entity": "实体", "event": "事件", "raw_text": "文本块"}
        label = label_map.get(ntype, ntype)
        node_items.append(
            f'<span style="display:inline-flex;align-items:center;margin-right:16px;'
            f'font-size:12px;color:var(--text-secondary);">'
            f'<span style="display:inline-block;width:12px;height:12px;background:{color};'
            f'margin-right:4px;'
            f'{"border-radius:50%;" if shape == "dot" else "transform:rotate(45deg);" if shape == "diamond" else ""}'
            f'"></span>{label}</span>'
        )
    # 关系类型图例
    edge_items = []
    edge_label_map = {"spatial": "空间关系", "temporal": "时间关系", "belong": "归属关系",
                      "event": "事件关系", "text": "文本关系"}
    for cat, color in GRAPH_THEME["edge_colors"].items():
        if cat == "default":
            continue
        label = edge_label_map.get(cat, cat)
        edge_items.append(
            f'<span style="display:inline-flex;align-items:center;margin-right:16px;'
            f'font-size:12px;color:var(--text-secondary);">'
            f'<span style="display:inline-block;width:16px;height:2px;background:{color};'
            f'margin-right:4px;"></span>{label}</span>'
        )
    return (f'<div style="padding:8px 12px;background:var(--badge-bg);'
            f'border:1px solid var(--border-color);'
            f'border-radius:6px;margin-top:8px;">'
            f'<div style="margin-bottom:4px;">{"".join(node_items)}</div>'
            f'<div>{"".join(edge_items)}</div></div>')


# ==================== 全局样式注入（已迁移至 inject_custom_css 主题系统） ====================

st.set_page_config(
    page_title="GraphRAG · 多模态知识工作台",
    layout="wide",
    initial_sidebar_state="auto"
)

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "light"


# -----------------------------------------------------------------------------
# JS 注入：左上角控制台按钮 + 右上角平齐圆形主题切换按钮
# -----------------------------------------------------------------------------
def inject_top_bar_buttons():
    is_dark = st.session_state.theme_mode == "dark"
    theme_hint = "切换至日间模式" if is_dark else "切换至夜间模式"

    _dark_vars = json.dumps({
        "bg-main": "#100e18", "bg-card": "#181624", "bg-sidebar": "#15131f",
        "bg-subtle": "#201d2e", "bg-input": "#14121e",
        "border-color": "#282436", "strong-line": "#37324a",
        "text-primary": "#eef0f8", "text-secondary": "#a6acc0", "text-muted": "#8189a1",
        "accent-color": "#8b6cf0", "accent-dark": "#9b80f5", "accent-ink": "#b9a7ff",
        "accent-44": "rgba(139, 108, 240, 0.30)", "accent-55": "rgba(139, 108, 240, 0.40)",
        "wash": "#241d3a", "badge-bg": "#14121e", "btn-bg": "#1d1a2a",
        "btn-hover-bg": "#241d3a", "field-bg": "#14121e", "field-line": "#353048",
        "focus-ring": "rgba(139, 108, 240, 0.24)",
        "card-shadow": "0 1px 2px rgba(0, 0, 0, 0.25)",
        "header-grad": "linear-gradient(180deg, #181624 0%, #15131f 100%)",
        "success": "#4fbf96", "success-bg": "#15291f",
        "danger": "#ec7a8e", "danger-bg": "#2c161c",
        "warning": "#e0a35c", "warning-bg": "#2a2115",
        "info": "#7fa3ed", "info-bg": "#161f31",
        "hero-bg1": "#1d1830", "hero-bg2": "#191a2c", "hero-line": "#332b4d",
        "orbit-glow": "rgba(120, 96, 220, 0.22)",
        "orbit-line": "rgba(139, 108, 240, 0.35)",
        "orbit-grid": "rgba(180, 160, 255, 0.09)",
    })
    _light_vars = json.dumps({
        "bg-main": "#f7f8fc", "bg-card": "#ffffff", "bg-sidebar": "#ffffff",
        "bg-subtle": "#f6f5fb", "bg-input": "#ffffff",
        "border-color": "#e8eaf2", "strong-line": "#dce0ed",
        "text-primary": "#1b2032", "text-secondary": "#626b81", "text-muted": "#697286",
        "accent-color": "#6146df", "accent-dark": "#5034ce", "accent-ink": "#5236c4",
        "accent-44": "rgba(97, 70, 223, 0.27)", "accent-55": "rgba(97, 70, 223, 0.33)",
        "wash": "#f0ebff", "badge-bg": "#f6f5fb", "btn-bg": "#ffffff",
        "btn-hover-bg": "#f0ebff", "field-bg": "#ffffff", "field-line": "#dce0ed",
        "focus-ring": "rgba(97, 70, 223, 0.14)",
        "card-shadow": "0 1px 2px rgba(27, 32, 50, 0.04)",
        "header-grad": "linear-gradient(180deg, #ffffff 0%, #f6f5fb 100%)",
        "success": "#13815e", "success-bg": "#e9f7ef",
        "danger": "#bd3e58", "danger-bg": "#fff0f2",
        "warning": "#b26a1b", "warning-bg": "#fdf3e7",
        "info": "#3c68c8", "info-bg": "#eaf0fe",
        "hero-bg1": "#f1edff", "hero-bg2": "#edf0ff", "hero-line": "#e6defa",
        "orbit-glow": "rgba(211, 196, 255, 0.68)",
        "orbit-line": "rgba(172, 153, 239, 0.62)",
        "orbit-grid": "rgba(119, 96, 213, 0.11)",
    })
    _initial_mode = "dark" if is_dark else "light"

    sun_svg = """<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"></circle><path d="M12 2v2M12 20v2M4.93 4.93l1.42 1.42M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.42-1.42M17.66 6.34l1.41-1.41"></path></svg>"""
    moon_svg = """<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>"""
    theme_icon = sun_svg if is_dark else moon_svg

    st.iframe(f"""
    <style>html,body{{margin:0;padding:0;overflow:hidden;background:transparent;}}</style>
    <script>
    (function() {{
        const parentDoc = window.parent.document;
        const root = parentDoc.documentElement;

        let bar = parentDoc.getElementById('ks-topbar');
        if (!bar) {{
            bar = parentDoc.createElement('header');
            bar.id = 'ks-topbar';
            parentDoc.body.appendChild(bar);
        }}

        // 旧版控制台按钮：热更新时移除，避免与新顶栏重复。
        // 主题按钮可能还存在于旧版 body 上，跳过顶栏内的同名新按钮。
        const legacySidebarBtn = parentDoc.getElementById('custom-sidebar-toggle-btn');
        if (legacySidebarBtn) {{ legacySidebarBtn.remove(); }}
        parentDoc.querySelectorAll('#custom-theme-toggle-btn').forEach(function(el) {{
            if (!bar.contains(el)) {{ el.remove(); }}
        }});

        bar.innerHTML = `
            <div class="ks-tb-left">
                <button type="button" id="ks-sidebar-toggle" aria-label="打开或收起控制台">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/></svg>
                </button>
                <span class="ks-brand-mark">{icon("layers", 17, "#ffffff")}</span>
                <b class="ks-brand-name">GraphRAG</b>
                <span class="ks-brand-divider"></span>
                <span class="ks-brand-label">多模态知识工作台</span>
            </div>
            <div class="ks-tb-right">
                <span class="ks-demo-pill">RAGSDK · 演示工作区</span>
                <button type="button" id="custom-theme-toggle-btn" title="{theme_hint}" aria-label="{theme_hint}">{theme_icon}</button>
            </div>
        `;

        // 侧栏开关：复用 Streamlit 原生按钮，保持布局状态一致
        const sidebarBtn = parentDoc.getElementById('ks-sidebar-toggle');
        sidebarBtn.onclick = function() {{
            const selectors = [
                '[data-testid="stSidebarCollapseButton"] button',
                '[data-testid="stSidebarCollapsedControl"] button',
                'button[aria-label="Close sidebar"]',
                'button[aria-label="Expand sidebar"]',
                '[data-testid="stHeader"] button'
            ];
            for (const selector of selectors) {{
                const nativeBtn = parentDoc.querySelector(selector);
                if (nativeBtn) {{ nativeBtn.click(); break; }}
            }}
        }};

        // 主题切换：先瞬时切换 CSS 变量，再触发 rerun 同步 session_state
        // 只在顶栏内查找，避免命中旧版遗留在 body 上的同名按钮
        const themeBtn = bar.querySelector('#custom-theme-toggle-btn');
        const hideBtn = (function() {{
            const buttons = parentDoc.querySelectorAll('button');
            for (const btn of buttons) {{
                if (btn.innerText && btn.innerText.trim() === 'toggle_theme_trigger_btn') {{
                    btn.style.position = 'absolute';
                    btn.style.top = '-9999px';
                    btn.style.left = '-9999px';
                    btn.style.opacity = '0';
                    btn.style.pointerEvents = 'none';
                    return btn;
                }}
            }}
            return null;
        }})();
        themeBtn.onclick = function() {{
            const isDarkNow = parentDoc.documentElement.getAttribute('data-theme-mode') === 'dark';
            const nextIsDark = !isDarkNow;
            const darkVars = {_dark_vars};
            const lightVars = {_light_vars};
            const nextVars = nextIsDark ? darkVars : lightVars;
            for (const key in nextVars) {{ root.style.setProperty('--' + key, nextVars[key]); }}
            parentDoc.documentElement.setAttribute('data-theme-mode', nextIsDark ? 'dark' : 'light');
            if (hideBtn) {{ hideBtn.click(); }}
        }};

        // 文件上传组件默认英文文案：同步为中文，避免中英混排
        function localizeUploaders() {{
            parentDoc.querySelectorAll('[data-testid="stFileUploaderDropzone"]').forEach(function(zone) {{
                const btnLabel = zone.querySelector('button p');
                if (btnLabel) {{
                    const labelText = (btnLabel.textContent || '').trim();
                    if (labelText === 'Upload' || labelText === 'Browse files') {{
                        btnLabel.textContent = '选择文件';
                    }}
                }}
                zone.querySelectorAll('[data-testid="stFileUploaderDropzoneInstructions"] span').forEach(function(el) {{
                    const text = (el.textContent || '').trim();
                    const limit = text.match(/^(\d+(?:\.\d+)?\s?(?:KB|MB|GB)) per file(?: • (.*))?$/);
                    if (limit) {{
                        el.textContent = '单个文件 ' + limit[1] + (limit[2] ? ' · ' + limit[2] : '');
                    }} else if (/^Limit \d+(?:\.\d+)?\s?(?:KB|MB|GB) per file/.test(text)) {{
                        el.textContent = text.replace('Limit ', '单个文件上限 ').replace(' per file', '');
                    }} else if (/^Drag and drop/.test(text)) {{
                        el.textContent = '拖拽文件到此处';
                    }}
                }});
            }});
        }}
        localizeUploaders();
        // iframe 会在每次 rerun 时重建，观察器与事件监听需随之刷新，
        // 并保存在父窗口上，避免上下文销毁后旧监听失效。
        const parentWindow = window.parent;
        if (parentWindow.__ksUploaderObserver) {{
            parentWindow.__ksUploaderObserver.disconnect();
        }}
        let uploaderFrame = null;
        const uploaderObserver = new MutationObserver(function() {{
            if (uploaderFrame) return;
            uploaderFrame = requestAnimationFrame(function() {{
                uploaderFrame = null;
                localizeUploaders();
            }});
        }});
        uploaderObserver.observe(parentDoc.body, {{ childList: true, subtree: true }});
        parentWindow.__ksUploaderObserver = uploaderObserver;

        // Hero 快捷入口：点击后切到对应标签页（仅前端切换，不触发 rerun）
        if (parentWindow.__ksTabHandler) {{
            parentDoc.removeEventListener('click', parentWindow.__ksTabHandler);
        }}
        const tabHandler = function(event) {{
            const trigger = event.target.closest('[data-tab-target]');
            if (!trigger) return;
            const target = trigger.getAttribute('data-tab-target');
            const tab = Array.from(parentDoc.querySelectorAll('[data-testid="stTab"]'))
                .find(function(el) {{ return (el.innerText || '').trim() === target; }});
            if (tab) {{
                tab.click();
                tab.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
            }}
        }};
        parentDoc.addEventListener('click', tabHandler);
        parentWindow.__ksTabHandler = tabHandler;
    }})();
    </script>
    """, height=1, width=1, tab_index=-1)



# -----------------------------------------------------------------------------
# 日/夜间模式 CSS —— CSS 自定义属性 + JS 动态切换变量值
#    核心思路：CSS 规则一次注入（用 var() 引用动态变量），
#    主题切换时 JS 只更新 :root 上的 CSS 变量值，无需重新注入样式。
# -----------------------------------------------------------------------------
def inject_custom_css():
    is_dark = st.session_state.theme_mode == "dark"

    css_content = """/* =====================================================================
   知栈式多模态知识工作台 · 全局视觉系统
   纸面 / 紫罗兰品牌色 / 细线面板 / 低饱和语义色
   ===================================================================== */

/* ---------- 画布与基础排版 ---------- */
html, body {
    background: var(--bg-main) !important;
}
[data-testid="stAppViewContainer"] {
    background: var(--bg-main) !important;
    color: var(--text-primary) !important;
    font-family: "PingFang SC", "Microsoft YaHei", "Inter", -apple-system,
        BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}
[data-testid="stDecoration"],
footer {
    display: none !important;
}
/* 保留 stHeader / stToolbar / stStatusWidget：长任务运行时仍需 Stop / Rerun。
   把运行时控件固定在顶栏下方右侧，不参与页面布局。 */
[data-testid="stHeader"],
.stAppHeader {
    display: block !important;
    height: 0 !important;
    visibility: hidden !important;
    pointer-events: none !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
[data-testid="stToolbar"] {
    display: flex !important;
    visibility: visible !important;
    pointer-events: auto !important;
    position: fixed !important;
    top: 62px !important;
    right: 18px !important;
    left: auto !important;
    width: auto !important;
    height: auto !important;
    min-height: 0 !important;
    max-height: none !important;
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    z-index: 999999 !important;
    flex-direction: row !important;
    align-items: center !important;
    justify-content: flex-end !important;
}
[data-testid="stToolbar"] > div {
    width: auto !important;
    height: auto !important;
    flex: 0 0 auto !important;
}
[data-testid="stStatusWidget"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 0.72;
}
[data-testid="stStatusWidget"]:hover {
    opacity: 1;
}
/* Streamlit 原生主菜单与新顶栏重复，隐藏；主题切换已由顶栏按钮承载。 */
[data-testid="stMainMenuButton"],
[data-testid="stAppDeployButton"] {
    display: none !important;
}
[data-testid="stMainBlockContainer"] {
    max-width: 1320px !important;
    padding: 82px 28px 56px !important;
}
@media (min-width: 1600px) {
    [data-testid="stMainBlockContainer"] { max-width: 1460px !important; }
}
[data-testid="stVerticalBlock"] { gap: 0.8rem !important; }
[data-testid="stHorizontalBlock"] { gap: 0.8rem !important; }
[data-testid="stElementContainer"] { min-width: 0; }

/* ---------- 顶栏（由 inject_top_bar_buttons 注入） ---------- */
#ks-topbar {
    position: fixed;
    inset: 0 0 auto 0;
    height: 58px;
    z-index: 1000000;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 0 20px 0 14px;
    background: var(--bg-card);
    background: color-mix(in srgb, var(--bg-card) 94%, transparent);
    -webkit-backdrop-filter: saturate(140%) blur(12px);
    backdrop-filter: saturate(140%) blur(12px);
    border-bottom: 1px solid var(--border-color);
}
#ks-topbar .ks-tb-left,
#ks-topbar .ks-tb-right {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
}
#ks-topbar #ks-sidebar-toggle {
    width: 32px;
    height: 32px;
    padding: 0;
    border: 1px solid transparent;
    border-radius: 8px;
    background: transparent;
    color: var(--text-secondary);
    display: inline-grid;
    place-items: center;
    cursor: pointer;
    flex: none;
}
#ks-topbar #ks-sidebar-toggle:hover {
    background: var(--wash);
    color: var(--accent-ink);
    border-color: var(--accent-44);
}
#ks-topbar .ks-brand-mark {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    display: inline-grid;
    place-items: center;
    color: #fff;
    background: linear-gradient(155deg, #8566ff, var(--accent-color));
    box-shadow: 0 2px 5px rgba(97, 70, 223, 0.25);
    flex: none;
}
#ks-topbar .ks-brand-name {
    font-size: 18px;
    font-weight: 760;
    letter-spacing: -0.045em;
    color: var(--text-primary);
    white-space: nowrap;
}
#ks-topbar .ks-brand-divider {
    width: 1px;
    height: 16px;
    background: var(--border-color);
    margin: 0 2px;
    flex: none;
}
#ks-topbar .ks-brand-label {
    font-size: 12px;
    color: var(--text-secondary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
#ks-topbar .ks-demo-pill {
    font-size: 11px;
    letter-spacing: 0.02em;
    color: var(--accent-ink);
    background: var(--wash);
    border: 1px solid var(--accent-44);
    border-radius: 6px;
    padding: 4px 8px;
    white-space: nowrap;
}
#ks-topbar #custom-theme-toggle-btn {
    width: 32px;
    height: 32px;
    padding: 0;
    border-radius: 50%;
    display: inline-grid;
    place-items: center;
    cursor: pointer;
    color: var(--text-secondary);
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    transition: color 0.15s ease, border-color 0.15s ease, background 0.15s ease;
}
#ks-topbar #custom-theme-toggle-btn:hover {
    color: var(--accent-ink);
    border-color: var(--accent-44);
    background: var(--wash);
}

/* ---------- 侧边栏 ---------- */
[data-testid="stSidebar"] {
    background: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-color) !important;
    z-index: 999991 !important;
}
[data-testid="stSidebarHeader"],
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}
[data-testid="stSidebarContent"] {
    padding-top: 74px !important;
    padding-bottom: 22px !important;
}
[data-testid="stSidebar"] .stVerticalBlock { gap: 0.55rem !important; }
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stMarkdown li {
    color: var(--text-secondary) !important;
    font-size: 12px !important;
}
[data-testid="stSidebar"] .stMarkdown p strong {
    color: var(--text-primary) !important;
    font-size: 12.5px !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em;
}
[data-testid="stSidebar"] hr {
    margin: 10px 0 !important;
}
[data-testid="stSidebar"] [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {
    padding: 12px !important;
    border-radius: 10px !important;
    background: var(--bg-subtle) !important;
    box-shadow: none !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] {
    border-radius: 10px !important;
    background: var(--bg-subtle) !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary {
    background: var(--bg-subtle) !important;
    padding: 8px 10px !important;
    font-size: 12px !important;
}
[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {
    padding: 0 10px 10px !important;
    background: var(--bg-subtle) !important;
}

/* ---------- Hero ---------- */
.ks-hero {
    position: relative;
    display: flex;
    align-items: center;
    min-height: 184px;
    padding: 24px 26px;
    margin-bottom: 12px;
    overflow: hidden;
    border: 1px solid var(--hero-line);
    border-radius: 18px;
    background: linear-gradient(105deg, var(--hero-bg1) 0%, var(--hero-bg1) 42%, var(--hero-bg2) 100%);
    animation: ks-rise 0.5s cubic-bezier(0.2, 0.7, 0.2, 1) both;
}
@keyframes ks-rise {
    from { opacity: 0; transform: translateY(7px); }
    to { opacity: 1; transform: none; }
}
.ks-hero-copy {
    position: relative;
    z-index: 1;
    max-width: 64%;
}
.ks-hero-label {
    display: flex;
    align-items: center;
    gap: 6px;
    margin-bottom: 8px;
    font-size: 11px;
    font-weight: 650;
    letter-spacing: 0.06em;
    color: var(--accent-ink);
}
.ks-hero-copy h1 {
    margin: 0;
    font-size: 28px;
    line-height: 1.2;
    font-weight: 760;
    letter-spacing: -0.045em;
    color: var(--text-primary);
}
.ks-hero-copy p {
    margin: 8px 0 0;
    max-width: 58ch;
    font-size: 12.5px;
    line-height: 1.65;
    color: var(--text-secondary);
}
.ks-hero-actions {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 16px;
    flex-wrap: wrap;
}
.ks-action {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    min-height: 35px;
    padding: 7px 12px;
    border-radius: 8px;
    border: 1px solid var(--strong-line);
    background: var(--bg-card);
    background: color-mix(in srgb, var(--bg-card) 78%, transparent);
    color: var(--text-primary);
    font: inherit;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    text-decoration: none;
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}
.ks-action:hover {
    background: var(--bg-card);
    border-color: var(--accent-44);
    color: var(--accent-ink);
}
.ks-action.primary {
    background: var(--accent-color);
    border-color: var(--accent-color);
    color: #ffffff;
    box-shadow: 0 2px 3px rgba(69, 43, 182, 0.16);
}
.ks-action.primary:hover {
    background: var(--accent-dark);
    border-color: var(--accent-dark);
    color: #ffffff;
}
.ks-hero-art {
    position: absolute;
    inset: 0 0 0 auto;
    width: 44%;
    overflow: hidden;
    background: radial-gradient(ellipse at 71% 52%, var(--orbit-glow), transparent 68%);
}
.ks-hero-art .ks-gridlines {
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(90deg, var(--orbit-grid) 1px, transparent 1px),
        linear-gradient(var(--orbit-grid) 1px, transparent 1px);
    background-size: 19px 19px;
    -webkit-mask-image: linear-gradient(90deg, transparent, #000 42%);
    mask-image: linear-gradient(90deg, transparent, #000 42%);
}
.ks-orbit {
    position: absolute;
    left: 53%;
    top: 51%;
    width: 242px;
    height: 108px;
    border: 1px solid var(--orbit-line);
    border-radius: 50%;
    transform: translate(-50%, -50%) rotate(-24deg);
}
.ks-orbit.second {
    width: 198px;
    height: 64px;
    border-style: dashed;
    border-color: var(--orbit-line);
    transform: translate(-50%, -50%) rotate(24deg);
}
.ks-orbit-node {
    position: absolute;
    width: 5px;
    height: 5px;
    border-radius: 99px;
    background: var(--accent-color);
    box-shadow: 0 0 0 3px color-mix(in srgb, var(--bg-card) 55%, transparent);
}
.ks-orbit-node.one { left: 39%; top: 21%; }
.ks-orbit-node.two { right: 21%; bottom: 41%; }
.ks-hero-core {
    position: absolute;
    left: 53%;
    top: 50%;
    width: 74px;
    height: 74px;
    display: grid;
    place-items: center;
    transform: translate(-50%, -50%) rotate(-14deg);
}
.ks-hero-core::before,
.ks-hero-core::after {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: 20px;
    background: var(--accent-color);
    border: 1px solid var(--accent-44);
    transform: translate(3px, 11px);
    box-shadow: 0 10px 12px rgba(96, 53, 179, 0.22);
}
.ks-hero-core::after {
    transform: translate(2px, 6px);
    background: color-mix(in srgb, var(--accent-color) 58%, var(--bg-card));
    box-shadow: none;
}
.ks-hero-core-inner {
    position: relative;
    z-index: 1;
    width: 100%;
    height: 100%;
    border-radius: 20px;
    display: grid;
    place-items: center;
    color: var(--accent-ink);
    border: 1px solid color-mix(in srgb, var(--bg-card) 52%, transparent);
    background: linear-gradient(155deg,
        color-mix(in srgb, var(--bg-card) 92%, transparent) 4%,
        color-mix(in srgb, var(--accent-color) 26%, var(--bg-card)) 48%,
        color-mix(in srgb, var(--accent-color) 76%, var(--bg-card)) 100%);
    box-shadow: inset 0 0 13px color-mix(in srgb, var(--bg-card) 60%, transparent);
}
.ks-hero-core-inner svg { transform: rotate(14deg); }
.ks-orbit-icon {
    position: absolute;
    width: 37px;
    height: 37px;
    border-radius: 10px;
    display: grid;
    place-items: center;
    color: var(--accent-ink);
    background: color-mix(in srgb, var(--bg-card) 90%, transparent);
    border: 1px solid color-mix(in srgb, var(--bg-card) 62%, transparent);
    box-shadow: 0 5px 11px rgba(81, 58, 171, 0.13);
    transform: rotate(var(--tilt));
}
.ks-orbit-icon.doc { top: 19%; left: 19%; --tilt: -12deg; }
.ks-orbit-icon.img { top: 14%; right: 12%; --tilt: 12deg; color: #158971; }
.ks-orbit-icon.aud { bottom: 13%; left: 24%; --tilt: 10deg; color: #416cc4; }
.ks-orbit-icon.vid { bottom: 14%; right: 12%; --tilt: -9deg; color: #b06722; }

/* ---------- 指标卡 ---------- */
.ks-metrics {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 15px;
}
.ks-metric {
    display: grid;
    grid-template-columns: auto 1fr;
    align-items: center;
    gap: 10px;
    padding: 12px 14px;
    min-width: 0;
    border: 1px solid var(--border-color);
    border-radius: 14px;
    background: var(--bg-card);
}
.ks-metric .glyph {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    display: inline-grid;
    place-items: center;
    flex: none;
    color: var(--accent-ink);
    background: var(--wash);
}
.ks-metric .glyph.ok { color: var(--success); background: var(--success-bg); }
.ks-metric .glyph.warn { color: var(--danger); background: var(--danger-bg); }
.ks-metric span.ks-metric-label {
    display: block;
    font-size: 11px;
    color: var(--text-secondary);
    white-space: nowrap;
}
.ks-metric strong {
    display: block;
    margin-top: 1px;
    font-size: 21px;
    line-height: 1.1;
    font-weight: 730;
    letter-spacing: -0.04em;
    font-variant-numeric: tabular-nums;
    color: var(--text-primary);
}
.ks-metric strong.ok { color: var(--success); }
.ks-metric strong.warn { color: var(--danger); }

/* ---------- 页标题 ---------- */
.ks-page-head {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 12px;
    margin: 2px 0 12px;
}
.ks-page-head h2 {
    margin: 0;
    font-size: 19px;
    line-height: 1.25;
    font-weight: 740;
    letter-spacing: -0.03em;
    color: var(--text-primary);
}
.ks-page-head p {
    margin: 5px 0 0;
    font-size: 12px;
    color: var(--text-secondary);
}

/* ---------- 标签页 ---------- */
[data-testid="stTabs"] { margin-top: 0; }
[data-testid="stTabs"] > div { border: 0 !important; background: transparent !important; }
[data-testid="stTabs"] [role="tablist"] {
    display: flex;
    align-items: center;
    gap: 22px;
    min-height: 44px;
    padding: 0 14px;
    margin-bottom: 14px;
    overflow-x: auto;
    scrollbar-width: none;
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 12px;
}
[data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar { display: none; }
[data-testid="stTab"] {
    display: flex;
    align-items: center;
    min-height: 44px;
    padding: 0 !important;
    border: 0 !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    background: transparent !important;
    color: var(--text-secondary) !important;
    font-size: 12.5px !important;
    font-weight: 550 !important;
    white-space: nowrap;
}
[data-testid="stTab"]:hover { color: var(--text-primary) !important; }
[data-testid="stTab"][aria-selected="true"] {
    color: var(--accent-ink) !important;
    border-bottom-color: var(--accent-color) !important;
    font-weight: 650 !important;
}
[data-testid="stTab"] p { color: inherit !important; font-size: inherit !important; font-weight: inherit !important; }
[data-testid="stTabPanel"] {
    padding: 0 !important;
    border: 0 !important;
    background: transparent !important;
}

/* ---------- 面板：st.container(border=True) ---------- */
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {
    padding: 18px !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 14px !important;
    background: var(--bg-card) !important;
    box-shadow: var(--card-shadow) !important;
}
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlock"] {
    border: 0 !important;
    padding: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}

/* ---------- 标题与正文 ---------- */
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
.stMarkdown h4, .stMarkdown h5, .stMarkdown h6 {
    color: var(--text-primary) !important;
    letter-spacing: -0.02em;
}
.stMarkdown h5, [data-testid="stMarkdownContainer"] h5 {
    margin: 0 !important;
    padding: 0 0 10px !important;
    font-size: 15px !important;
    font-weight: 720 !important;
    line-height: 1.3 !important;
}
.stMarkdown h4, [data-testid="stMarkdownContainer"] h4 {
    margin: 4px 0 8px !important;
    padding: 0 !important;
    font-size: 14px !important;
    font-weight: 700 !important;
}
.stMarkdown h3, [data-testid="stMarkdownContainer"] h3 {
    margin: 0 0 8px !important;
    padding: 0 !important;
    font-size: 17px !important;
    font-weight: 740 !important;
}
.stMarkdown p, .stMarkdown li { color: var(--text-primary); }
.stMarkdown p { font-size: 13px; line-height: 1.7; }
[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] {
    color: var(--text-muted) !important;
    font-size: 11.5px !important;
    line-height: 1.6 !important;
}
.stMarkdown a { color: var(--accent-ink) !important; text-underline-offset: 2px; }
.stMarkdown hr { border: 0; border-top: 1px solid var(--border-color); margin: 16px 0; }
.stMarkdown ul, .stMarkdown ol { padding-left: 1.25rem; }
.stMarkdown code, :not(pre) > code {
    padding: 0.1em 0.36em;
    border-radius: 4px;
    border: 1px solid var(--border-color);
    background: var(--badge-bg) !important;
    color: var(--accent-ink) !important;
    font-size: 0.92em;
}
.stMarkdown pre, [data-testid="stCodeBlock"] pre {
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
    background: var(--bg-subtle) !important;
    color: var(--text-primary) !important;
}
.stMarkdown table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    display: block;
    overflow-x: auto;
}
.stMarkdown th {
    text-align: left;
    font-weight: 650;
    color: var(--text-secondary);
    background: var(--bg-subtle);
    border-bottom: 1px solid var(--strong-line);
    padding: 7px 9px;
    white-space: nowrap;
}
.stMarkdown td {
    border-bottom: 1px solid var(--border-color);
    padding: 7px 9px;
    color: var(--text-primary);
}

/* ---------- 表单控件 ---------- */
[data-testid="stWidgetLabel"] p, .stLabel p, label p {
    color: var(--text-secondary) !important;
    font-size: 11.5px !important;
    font-weight: 600 !important;
}
[data-testid="stTextInputRootElement"],
[data-testid="stNumberInputContainer"] {
    min-height: 35px;
    border: 1px solid var(--field-line) !important;
    border-radius: 8px !important;
    background: var(--field-bg) !important;
    box-shadow: none !important;
}
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stNumberInputContainer"]:focus-within {
    border-color: var(--accent-color) !important;
    box-shadow: 0 0 0 3px var(--focus-ring) !important;
}
[data-testid="stTextInputRootElement"] input,
[data-testid="stNumberInputContainer"] input,
.stTextArea textarea,
textarea {
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
    font-size: 12.5px !important;
}
input::placeholder, textarea::placeholder {
    color: var(--text-muted) !important;
    -webkit-text-fill-color: var(--text-muted) !important;
}
.stTextArea textarea, [data-testid="stTextArea"] textarea {
    border: 1px solid var(--field-line) !important;
    border-radius: 8px !important;
    background: var(--field-bg) !important;
    color: var(--text-primary) !important;
    padding: 8px 10px !important;
}
.stTextArea textarea:focus, [data-testid="stTextArea"] textarea:focus {
    border-color: var(--accent-color) !important;
    box-shadow: 0 0 0 3px var(--focus-ring) !important;
}

[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"],
[data-testid="stMultiSelect"] .react-aria-ComboBox > div[role="group"],
[data-testid="stMultiSelect"] > div > div > div:has(input) {
    min-height: 35px;
    border: 1px solid var(--field-line) !important;
    border-radius: 8px !important;
    background: var(--field-bg) !important;
    box-shadow: none !important;
}
[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"]:focus-within,
[data-testid="stMultiSelect"] .react-aria-ComboBox > div[role="group"]:focus-within {
    border-color: var(--accent-color) !important;
    box-shadow: 0 0 0 3px var(--focus-ring) !important;
}
[data-testid="stSelectbox"] input,
[data-testid="stMultiSelect"] input {
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
    font-size: 12.5px !important;
}
[data-testid="stSelectbox"] svg,
[data-testid="stMultiSelect"] svg {
    color: var(--text-muted) !important;
    fill: var(--text-muted) !important;
}
span[data-baseweb="tag"] {
    background: var(--wash) !important;
    border: 1px solid var(--accent-44) !important;
    border-radius: 5px !important;
}
span[data-baseweb="tag"] span { color: var(--accent-ink) !important; }

/* 下拉弹层（portal 层） */
div[data-baseweb="popover"],
[role="listbox"],
[data-testid="stSelectboxVirtualDropdown"] {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
    box-shadow: 0 10px 30px rgba(20, 18, 32, 0.14) !important;
}
[role="option"], li[role="option"] {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    font-size: 12.5px !important;
}
[role="option"]:hover, [role="option"][aria-selected="true"],
li[role="option"]:hover, li[role="option"][aria-selected="true"] {
    background: var(--wash) !important;
    color: var(--accent-ink) !important;
}

[data-testid="stSlider"] [role="slider"] {
    background: var(--accent-color) !important;
    border-color: var(--accent-color) !important;
}
[data-testid="stSlider"] [data-testid="stSliderTickBar"] { color: var(--text-muted) !important; }
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label p,
[data-testid="stRadio"] label,
[data-testid="stRadio"] label p {
    color: var(--text-primary) !important;
    font-size: 12.5px !important;
}
[data-testid="stCheckbox"] input,
[data-testid="stRadio"] input { accent-color: var(--accent-color); }

/* 文件上传 */
[data-testid="stFileUploaderDropzone"] {
    padding: 14px !important;
    border: 1px dashed var(--strong-line) !important;
    border-radius: 10px !important;
    background: var(--bg-subtle) !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--accent-44) !important;
    background: var(--wash) !important;
}
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span {
    color: var(--text-secondary) !important;
    font-size: 11.5px !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--strong-line) !important;
    border-radius: 8px !important;
}

/* ---------- 按钮 ---------- */
.stButton button,
[data-testid="stDownloadButton"] button,
[data-testid="stPopoverButton"],
[data-testid="stFormSubmitButton"] button {
    min-height: 35px !important;
    padding: 6px 12px !important;
    border-radius: 8px !important;
    border: 1px solid var(--strong-line) !important;
    background: var(--btn-bg) !important;
    color: var(--text-primary) !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    box-shadow: none !important;
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease !important;
}
/* 模型自动拉取按钮：与输入框底部对齐且等高；窄列下去掉横向内边距，避免「↻」被省略号裁剪 */
div[class*="st-key-"][class*="_fetch"] .stButton button {
    height: 2.5rem !important;
    min-height: 2.5rem !important;
    padding: 0 !important;
}
div[class*="st-key-"][class*="_fetch"] .stButton button p {
    font-size: 1rem !important;
    line-height: 1 !important;
    margin: 0 !important;
}
/* markdown 容器默认继承 1.6 行高，会把「↻」的基线压低；改为 1 倍行高后图标才真正垂直居中 */
div[class*="st-key-"][class*="_fetch"] .stButton button [data-testid="stMarkdownContainer"] {
    font-size: 1rem !important;
    line-height: 1 !important;
}
/* MinerU 服务URL 的「测试 / 删除」按钮：与输入框等高；窄列下去掉内边距并缩小字号，避免文字被省略号裁剪 */
div[class*="st-key-test_mineru_"] .stButton button,
div[class*="st-key-del_mineru_"] .stButton button {
    height: 2.5rem !important;
    min-height: 2.5rem !important;
    padding: 0 !important;
    font-size: 12px !important;
}
div[class*="st-key-test_mineru_"] .stButton button p,
div[class*="st-key-del_mineru_"] .stButton button p,
div[class*="st-key-test_mineru_"] .stButton button [data-testid="stMarkdownContainer"],
div[class*="st-key-del_mineru_"] .stButton button [data-testid="stMarkdownContainer"] {
    font-size: 12px !important;
    line-height: 1 !important;
    margin: 0 !important;
}
.stButton button:hover,
[data-testid="stDownloadButton"] button:hover,
[data-testid="stPopoverButton"]:hover,
[data-testid="stFormSubmitButton"] button:hover {
    background: var(--btn-hover-bg) !important;
    border-color: var(--accent-44) !important;
    color: var(--accent-ink) !important;
}
.stButton button p, .stButton button span,
[data-testid="stDownloadButton"] button p,
[data-testid="stFormSubmitButton"] button p {
    color: inherit !important;
    -webkit-text-fill-color: inherit !important;
    font-size: inherit !important;
    font-weight: inherit !important;
}
.stButton button[kind="primary"],
button[kind="primary"],
[data-testid="stBaseButton-primary"],
[data-testid="stFormSubmitButton"] button[kind="primary"] {
    background: var(--accent-color) !important;
    border-color: var(--accent-color) !important;
    color: #ffffff !important;
    box-shadow: 0 2px 3px rgba(69, 43, 182, 0.16) !important;
}
.stButton button[kind="primary"]:hover,
button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover {
    background: var(--accent-dark) !important;
    border-color: var(--accent-dark) !important;
    color: #ffffff !important;
}
.stButton button[kind="primary"] p,
.stButton button[kind="primary"] span,
[data-testid="stBaseButton-primary"] p {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}
[data-testid="stPopoverBody"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
    box-shadow: 0 12px 32px rgba(20, 18, 32, 0.16) !important;
}

/* ---------- 折叠面板 ---------- */
[data-testid="stExpander"] {
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
    background: var(--bg-card) !important;
    overflow: hidden;
}
[data-testid="stExpander"] details { border: 0 !important; background: transparent !important; }
[data-testid="stExpander"] summary {
    padding: 10px 12px !important;
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
}
[data-testid="stExpander"] summary:hover { background: var(--bg-subtle) !important; }
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span {
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
    font-size: inherit !important;
}
[data-testid="stExpanderDetails"] {
    padding: 0 12px 12px !important;
    background: var(--bg-card) !important;
}
[data-testid="stExpander"] .stMarkdown p {
    font-size: 12.5px !important;
    line-height: 1.65 !important;
    word-break: break-word;
}

/* ---------- 提示条 ---------- */
[data-testid="stAlert"] {
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] li,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
    font-size: 12.5px !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    background: var(--success-bg) !important;
    border-color: color-mix(in srgb, var(--success) 24%, transparent) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
    background: var(--warning-bg) !important;
    border-color: color-mix(in srgb, var(--warning) 24%, transparent) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
    background: var(--danger-bg) !important;
    border-color: color-mix(in srgb, var(--danger) 24%, transparent) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
    background: var(--info-bg) !important;
    border-color: color-mix(in srgb, var(--info) 24%, transparent) !important;
}
[data-testid="stAlertContainer"] {
    background: transparent !important;
    border-radius: 10px !important;
}
[data-testid="stAlertContainer"] p,
[data-testid="stAlertContainer"] li,
[data-testid="stAlertContainer"] [data-testid="stMarkdownContainer"] {
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
}

/* ---------- 轻提示 ---------- */
[data-testid="stToastContainer"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
    box-shadow: 0 10px 30px rgba(20, 18, 32, 0.16) !important;
}
[data-testid="stToast"] {
    background: transparent !important;
    color: var(--text-primary) !important;
}
[data-testid="stToast"] p,
[data-testid="stToastText"] {
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
    font-size: 12.5px !important;
}

/* ---------- 其它 ---------- */
[data-testid="stSpinner"] > div { border-top-color: var(--accent-color) !important; }
[data-testid="stSpinner"] p { color: var(--text-secondary) !important; }
progress { accent-color: var(--accent-color); }
[data-testid="stJson"] {
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
    background: var(--bg-subtle) !important;
}
[data-testid="stIframe"] iframe, iframe { border-radius: 12px; }
[data-testid="stImage"] img, .stImage img { border-radius: 10px; }
[data-testid="stAudio"], [data-testid="stVideo"] { border-radius: 10px; overflow: hidden; }

/* 滚动条 */
* { scrollbar-width: thin; scrollbar-color: var(--strong-line) transparent; }
*::-webkit-scrollbar { width: 8px; height: 8px; }
*::-webkit-scrollbar-thumb {
    background: var(--strong-line);
    border-radius: 99px;
}
*::-webkit-scrollbar-track { background: transparent; }

/* 键盘可见焦点 */
button:focus-visible,
[role="tab"]:focus-visible,
input:focus-visible,
textarea:focus-visible,
select:focus-visible,
summary:focus-visible,
a:focus-visible {
    outline: 2px solid var(--accent-color) !important;
    outline-offset: 2px !important;
}

/* ---------- 响应式 ---------- */
@media (max-width: 1100px) {
    .ks-hero-copy { max-width: 72%; }
    .ks-hero-art { width: 38%; opacity: 0.85; }
}
@media (max-width: 820px) {
    [data-testid="stMainBlockContainer"] { padding: 76px 14px 40px !important; }
    .ks-hero { min-height: 0; padding: 20px; }
    .ks-hero-copy { max-width: 100%; }
    .ks-hero-art { display: none; }
    .ks-hero-copy h1 { font-size: 24px; }
    .ks-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    #ks-topbar .ks-brand-label, #ks-topbar .ks-demo-pill { display: none; }
    [data-testid="stTabs"] [role="tablist"] { gap: 16px; padding: 0 10px; }
}

/* 动效偏好 */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}
"""

    # -- 两套 CSS 变量值 ------------------------------------------------
    if is_dark:
        vars_value = {
            "bg-main": "#100e18",
            "bg-card": "#181624",
            "bg-sidebar": "#15131f",
            "bg-subtle": "#201d2e",
            "bg-input": "#14121e",
            "border-color": "#282436",
            "strong-line": "#37324a",
            "text-primary": "#eef0f8",
            "text-secondary": "#a6acc0",
            "text-muted": "#8189a1",
            "accent-color": "#8b6cf0",
            "accent-dark": "#9b80f5",
            "accent-ink": "#b9a7ff",
            "accent-44": "rgba(139, 108, 240, 0.30)",
            "accent-55": "rgba(139, 108, 240, 0.40)",
            "wash": "#241d3a",
            "badge-bg": "#14121e",
            "btn-bg": "#1d1a2a",
            "btn-hover-bg": "#241d3a",
            "field-bg": "#14121e",
            "field-line": "#353048",
            "focus-ring": "rgba(139, 108, 240, 0.24)",
            "card-shadow": "0 1px 2px rgba(0, 0, 0, 0.25)",
            "header-grad": "linear-gradient(180deg, #181624 0%, #15131f 100%)",
            "success": "#4fbf96",
            "success-bg": "#15291f",
            "danger": "#ec7a8e",
            "danger-bg": "#2c161c",
            "warning": "#e0a35c",
            "warning-bg": "#2a2115",
            "info": "#7fa3ed",
            "info-bg": "#161f31",
            "hero-bg1": "#1d1830",
            "hero-bg2": "#191a2c",
            "hero-line": "#332b4d",
            "orbit-glow": "rgba(120, 96, 220, 0.22)",
            "orbit-line": "rgba(139, 108, 240, 0.35)",
            "orbit-grid": "rgba(180, 160, 255, 0.09)",
        }
    else:
        vars_value = {
            "bg-main": "#f7f8fc",
            "bg-card": "#ffffff",
            "bg-sidebar": "#ffffff",
            "bg-subtle": "#f6f5fb",
            "bg-input": "#ffffff",
            "border-color": "#e8eaf2",
            "strong-line": "#dce0ed",
            "text-primary": "#1b2032",
            "text-secondary": "#626b81",
            "text-muted": "#697286",
            "accent-color": "#6146df",
            "accent-dark": "#5034ce",
            "accent-ink": "#5236c4",
            "accent-44": "rgba(97, 70, 223, 0.27)",
            "accent-55": "rgba(97, 70, 223, 0.33)",
            "wash": "#f0ebff",
            "badge-bg": "#f6f5fb",
            "btn-bg": "#ffffff",
            "btn-hover-bg": "#f0ebff",
            "field-bg": "#ffffff",
            "field-line": "#dce0ed",
            "focus-ring": "rgba(97, 70, 223, 0.14)",
            "card-shadow": "0 1px 2px rgba(27, 32, 50, 0.04)",
            "header-grad": "linear-gradient(180deg, #ffffff 0%, #f6f5fb 100%)",
            "success": "#13815e",
            "success-bg": "#e9f7ef",
            "danger": "#bd3e58",
            "danger-bg": "#fff0f2",
            "warning": "#b26a1b",
            "warning-bg": "#fdf3e7",
            "info": "#3c68c8",
            "info-bg": "#eaf0fe",
            "hero-bg1": "#f1edff",
            "hero-bg2": "#edf0ff",
            "hero-line": "#e6defa",
            "orbit-glow": "rgba(211, 196, 255, 0.68)",
            "orbit-line": "rgba(172, 153, 239, 0.62)",
            "orbit-grid": "rgba(119, 96, 213, 0.11)",
        }

    escaped_css = css_content.replace("\\", "\\\\").replace("`", "\\`")
    vars_json = json.dumps(vars_value)
    mode_str = json.dumps("dark" if is_dark else "light")

    st.iframe(f"""<!DOCTYPE html>
<html>
<head>
<script>
(function() {{
    var parentDoc = window.parent.document;
    var root = parentDoc.documentElement;

    // 1. 样式标签：内容随版本更新，开发态也能即时生效
    var styleId = 'custom-theme-css-v2';
    var styleEl = parentDoc.getElementById(styleId);
    if (!styleEl) {{
        styleEl = parentDoc.createElement('style');
        styleEl.id = styleId;
        parentDoc.head.appendChild(styleEl);
    }}
    styleEl.textContent = `{escaped_css}`;

    // 2. 每次 run 都更新 :root 上的 CSS 自定义属性值
    var vars = {vars_json};
    for (var key in vars) {{
        root.style.setProperty('--' + key, vars[key]);
    }}
    root.setAttribute('data-theme-mode', {mode_str});
}})();
</script>
</head>
<body></body>
</html>
""", height=1, width=1, tab_index=-1)


def _resolve_api_base_default() -> str:
    """Resolve the backend address without hard-coding localhost for remote deployments."""
    # 部署约定：RAG_BACKEND_URL 显式指定完整后端地址（如 http://127.0.0.1:8820，
    # 容器/隔离测试场景），优先级最高
    configured = os.environ.get("RAG_BACKEND_URL", "").strip()
    if configured:
        return configured.rstrip("/")

    configured = os.environ.get("RAG_API_BASE", "").strip()
    if configured:
        return configured.rstrip("/")

    configured_host = os.environ.get("RAG_API_HOST", "").strip()
    if configured_host:
        return f"http://{configured_host}:8039"

    # When Streamlit is opened through the server IP, reuse that host for the
    # backend. This also keeps local development working when the page is
    # opened at 127.0.0.1 or localhost.
    try:
        request_host = str(st.context.headers.get("host", "")).split(":", 1)[0].strip()
        if request_host and request_host not in {"localhost", "127.0.0.1", "::1"}:
            return f"http://{request_host}:8039"
    except Exception:
        pass
    return "http://127.0.0.1:8039"


API_BASE_DEFAULT = _resolve_api_base_default()
UPLOAD_TIMEOUT = 3600
QUERY_TIMEOUT = 300

# —— 上传/入库长请求的 VPN 保活与自动重试 ——
# 上传 POST 包含完整解析流程（MinerU/VLM 可达数分钟），期间 VPN 隧道无流量，
# SSL VPN 网关（如 123.60.114.225:30010）空闲超时会断开整个会话（xshell 同时掉线）。
# 等待期间每 KEEPALIVE_INTERVAL 秒发送一次轻量请求保持隧道活跃；
# 连接类失败（隧道瞬时断开）时按 POST_RETRY_INTERVALS 自动重试。
KEEPALIVE_INTERVAL = 20
POST_RETRY_INTERVALS = (5, 15)


def _send_keepalive() -> None:
    """长任务等待期间发送轻量请求，保持 VPN/后端会话活跃（失败静默，不影响主流程）。"""
    try:
        resp = get_session().post(f"{api_base()}/get_config", timeout=15)
        if resp is not None:
            resp.close()  # 立即释放连接，避免连接池占用
    except Exception:
        pass


def _post_with_retry(url: str, *, files=None, params=None, json=None,
                     timeout=UPLOAD_TIMEOUT) -> tuple:
    """带自动重试的 POST：网络/VPN 瞬时中断（ConnectionError/Timeout）时自动重试。

    后端对同名同大小文件有磁盘复用（reuse_disk），重试不会重复写盘、仅重新解析，
    因此连接中断后重试是幂等安全的。返回 (resp_or_None, error_or_None)。
    """
    last_error = None
    attempts = 1 + len(POST_RETRY_INTERVALS)
    for attempt in range(attempts):
        try:
            resp = requests.post(url, files=files, params=params, json=json, timeout=timeout)
            return resp, None
        except requests.exceptions.ConnectionError as e:
            last_error = f"connection_error:{e}"
        except requests.exceptions.Timeout as e:
            last_error = f"timeout:{e}"
        except Exception as e:
            return None, str(e)
        if attempt < attempts - 1:
            time.sleep(POST_RETRY_INTERVALS[min(attempt, len(POST_RETRY_INTERVALS) - 1)])
    return None, last_error


def _wait_thread_with_keepalive(t: threading.Thread, progress_bar, status_container,
                                progress_stages) -> None:
    """等待后台线程结束：驱动进度动画，期间周期性发送保活请求防 VPN 空闲掉线。"""
    keepalive_next = time.time() + KEEPALIVE_INTERVAL
    stage_idx = 0
    while t.is_alive():
        try:
            val, msg = progress_stages[stage_idx % len(progress_stages)]
            progress_bar.progress(val, text=msg)
            status_container.update(label=msg)
        except Exception:
            pass  # 页面连接波动时忽略进度更新异常（不影响后端处理）
        now = time.time()
        if now >= keepalive_next:
            keepalive_next = now + KEEPALIVE_INTERVAL
            _send_keepalive()
        t.join(timeout=3.0)
        stage_idx += 1


def _new_progress_id(prefix: str) -> str:
    """生成前后端轮询进度使用的任务 ID。"""
    return f"{prefix}_{uuid.uuid4().hex}"


def _get_task_progress(progress_id: str) -> Optional[dict]:
    """查询后端长任务进度；404/异常时返回 None，避免影响原长请求。"""
    try:
        resp = get_session().get(f"{api_base()}/task_progress/{progress_id}", timeout=2)
        if resp.encoding is None or resp.encoding.lower() == "iso-8859-1":
            resp.encoding = "utf-8"
        if resp.status_code < 300:
            return resp.json()
    except Exception:
        return None
    return None


def _delete_task_progress(progress_id: str) -> None:
    """任务结束后清理后端进度缓存（失败静默）。"""
    try:
        get_session().delete(f"{api_base()}/task_progress/{progress_id}", timeout=5)
    except Exception:
        pass


def _format_progress_text(progress: dict, fallback: str) -> str:
    """格式化进度条文本。"""
    stage = progress.get("stage") or "处理中"
    current_file = progress.get("current_file") or ""
    completed = int(progress.get("completed_files", 0) or 0)
    total = int(progress.get("total_files", 0) or 0)
    failed = int(progress.get("failed_files", 0) or 0)
    count_text = f"{completed}/{total}" if total else f"{completed}"
    file_text = f"：{current_file}" if current_file else ""
    failed_text = f"，失败 {failed}" if failed else ""
    return f"{stage}{file_text}（{count_text}{failed_text}）" if stage else fallback


def _wait_thread_with_progress(t: threading.Thread, progress_id: str, progress_bar,
                               status_container, fallback_stages, stats_writer=None) -> None:
    """等待后台线程结束，并轮询后端真实进度更新前端状态栏。"""
    keepalive_next = time.time() + KEEPALIVE_INTERVAL
    stage_idx = 0
    last_message = ""
    last_detail_count = 0
    while t.is_alive():
        progress = _get_task_progress(progress_id)
        if progress:
            percent = min(max(float(progress.get("percent", 0.02) or 0.02), 0.0), 1.0)
            text = _format_progress_text(progress, "任务进行中...")
            if stats_writer:
                stats_text = stats_writer(status_container, progress)
                if stats_text:
                    text = stats_text
            progress_bar.progress(percent, text=text)
            try:
                status_container.update(label=text)
                message = progress.get("message") or text
                if message and message != last_message:
                    status_container.write(message)
                    last_message = message
                details = progress.get("details") or []
                for detail in details[last_detail_count:last_detail_count + 5]:
                    marker = "完成" if detail.get("success") else "失败"
                    status_container.write(
                        f"{marker}：{detail.get('file', '')} - {detail.get('message', '')}"
                    )
                last_detail_count = len(details)
            except Exception:
                pass
        else:
            val, msg = fallback_stages[stage_idx % len(fallback_stages)]
            if stats_writer:
                stats_text = stats_writer(status_container, None)
                if stats_text:
                    msg = stats_text
            progress_bar.progress(val, text=msg)
            try:
                status_container.update(label=msg)
            except Exception:
                pass
            stage_idx += 1

        now = time.time()
        if now >= keepalive_next:
            keepalive_next = now + KEEPALIVE_INTERVAL
            _send_keepalive()
        t.join(timeout=1.0)

    progress = _get_task_progress(progress_id)
    if progress:
        text = _format_progress_text(progress, progress.get("message", "任务结束"))
        if stats_writer:
            stats_text = stats_writer(status_container, progress)
            if stats_text:
                text = stats_text
        progress_bar.progress(min(float(progress.get("percent", 1.0) or 1.0), 1.0), text=text)
        try:
            status = progress.get("status")
            state = "complete" if status == "complete" else "error" if status == "error" else "running"
            status_container.update(label=progress.get("message") or text, state=state)
        except Exception:
            pass


def _get_active_ingest_jobs() -> dict:
    """当前页面会话中的入库任务。任务请求在后台线程中跑，页面 rerun 后继续显示进度。"""
    if "_active_ingest_jobs" not in st.session_state:
        st.session_state["_active_ingest_jobs"] = {}
    return st.session_state["_active_ingest_jobs"]


def _normalize_pending_file_name(name: str) -> str:
    """前后端对待入库文件名统一用 basename 比较。"""
    return os.path.basename(str(name or "").strip())


def _get_submitted_ingest_file_names() -> set:
    """已经提交入库的 pending 文件名集合，用于抵抗轮询旧快照回灌。"""
    if "_submitted_ingest_files" not in st.session_state:
        st.session_state["_submitted_ingest_files"] = set()
    return st.session_state["_submitted_ingest_files"]


def _get_ingest_progress_records() -> list:
    """当前页面会话中已经提交的入库批次，用于汇总跨批次入库进度。"""
    if "_ingest_progress_records" not in st.session_state:
        st.session_state["_ingest_progress_records"] = []
    return st.session_state["_ingest_progress_records"]


def _register_ingest_progress(progress_id: str, file_names: List[str]) -> None:
    if not progress_id:
        return
    records = _get_ingest_progress_records()
    if any(item.get("progress_id") == progress_id for item in records):
        return
    records.append({
        "kind": "ingest",
        "progress_id": progress_id,
        "file_names": [_normalize_pending_file_name(name) for name in file_names if _normalize_pending_file_name(name)],
        "status": "running",
        "total_files": len(file_names),
        "completed_files": 0,
        "failed_files": 0,
        "created_at": time.time(),
    })


def _store_ingest_progress_snapshot(progress_id: str, progress: Optional[dict],
                                    status: str, details: List[dict]) -> Optional[dict]:
    """把已结束的入库批次进度固化到前端，避免后端 progress 清理后总进度归零。"""
    records = _get_ingest_progress_records()
    for item in records:
        if item.get("progress_id") != progress_id:
            continue
        file_names = item.get("file_names") or []
        failed = len([d for d in details if d.get("error_info")])
        progress_snapshot = progress or {
            "progress_id": progress_id,
            "status": status,
            "stage": "完成" if status == "complete" else "失败",
            "current_file": "",
            "total_files": len(file_names),
            "completed_files": len(file_names),
            "failed_files": failed,
            "percent": 1.0,
            "message": f"入库完成：{len(file_names) - failed}/{len(file_names)} 个文件成功",
            "details": [
                {
                    "file": d.get("file") or d.get("filename") or "",
                    "success": d.get("error_info") is None,
                    "message": d.get("error_info") or d.get("info") or "入库完成",
                }
                for d in details
            ],
        }
        progress_snapshot = {
            **progress_snapshot, "status": status, "current_file": "", "percent": 1.0,
            "stage": {"complete": "完成", "warning": "部分完成"}.get(status, "失败"),
        }
        if details:
            # 最终响应是该批次权威结果，覆盖最后一次轮询可能缺失的失败数和明细。
            progress_snapshot["completed_files"] = len(details)
            progress_snapshot["failed_files"] = failed
            progress_snapshot["details"] = [
                {
                    "file": d.get("file") or d.get("filename") or "",
                    "success": d.get("error_info") is None,
                    "message": d.get("error_info") or d.get("info") or "入库完成",
                }
                for d in details
            ]
        if status == "warning":
            progress_snapshot["message"] = "文本已入库，视觉索引未完成"
        item["status"] = status
        item["total_files"] = int(progress_snapshot.get("total_files", len(file_names)) or 0)
        item["completed_files"] = int(progress_snapshot.get("completed_files", len(file_names)) or 0)
        item["failed_files"] = int(progress_snapshot.get("failed_files", failed) or 0)
        item["last_progress"] = progress_snapshot
        return progress_snapshot
    return None


def _is_ingest_detail(detail: dict, file_names: List[str]) -> bool:
    """只保留第二阶段入库明细，避免解析阶段 details 混入入库进度面板。"""
    filename = _normalize_pending_file_name(detail.get("file") or detail.get("filename"))
    expected = {
        _normalize_pending_file_name(name)
        for name in (file_names or [])
        if _normalize_pending_file_name(name)
    }
    if expected and filename not in expected:
        return False
    message = str(detail.get("message") or "")
    if message.startswith("解析完成") or message.startswith("解析失败"):
        return False
    return bool(filename)


def _summarize_ingest_progress_records(progress_by_id: Optional[dict] = None) -> dict:
    records = [
        item for item in _get_ingest_progress_records()
        if item.get("kind") == "ingest" and str(item.get("progress_id", "")).startswith("confirm_ingest_")
    ]
    progress_by_id = progress_by_id or {}
    total = 0
    completed = 0
    effective_completed = 0.0
    failed = 0
    running = 0
    current_messages = []
    kept = []
    for item in records:
        progress_id = item.get("progress_id", "")
        progress = progress_by_id.get(progress_id)
        if progress_id not in progress_by_id:
            progress = _get_task_progress(progress_id)
        file_names = item.get("file_names") or []
        fallback_total = len(file_names)
        if progress:
            item["last_progress"] = progress
        else:
            progress = item.get("last_progress") or {}

        batch_total = int(progress.get("total_files", 0) or item.get("total_files", 0) or fallback_total)
        batch_completed = int(progress.get("completed_files", 0) or item.get("completed_files", 0) or 0)
        batch_failed = int(progress.get("failed_files", 0) or item.get("failed_files", 0) or 0)
        status = progress.get("status") or item.get("status") or "running"
        total += batch_total
        completed += batch_completed
        failed += batch_failed
        current_file = _normalize_pending_file_name(progress.get("current_file"))
        if status in {"complete", "warning", "error"}:
            effective_completed += batch_total
        elif (status == "running" and current_file and batch_total > 0
              and progress.get("percent") is not None):
            file_fraction = min(max(
                float(progress["percent"]) * batch_total - batch_completed, 0.0,
            ), 1.0)
            effective_completed += min(batch_completed + file_fraction, batch_total)
        else:
            effective_completed += batch_completed
        if status == "running" and current_file:
            current_messages.append(progress.get("message") or f"{progress.get('stage') or '处理中'}：{current_file}")
        if status == "running":
            running += 1
            kept.append(item)
        else:
            if batch_completed < batch_total and status in {"complete", "warning", "error"}:
                completed += max(batch_total - batch_completed, 0)
            kept.append(item)
    st.session_state["_ingest_progress_records"] = kept
    return {
        "total": total,
        "completed": completed,
        "effective_completed": effective_completed,
        "failed": failed,
        "running_batches": running,
        "current_messages": current_messages,
    }


def _render_parse_progress(progress_id: Optional[str], pending_data: Optional[dict]) -> None:
    """渲染第一阶段解析进度，保留后端 progress 的阶段、当前文件和明细。"""
    progress = _get_task_progress(progress_id) if progress_id else None
    status = (pending_data or {}).get("status") or st.session_state.get("_pending_task_status", "")
    total = int((pending_data or {}).get("total_files", 0) or (progress or {}).get("total_files", 0) or 0)
    parsed = int((pending_data or {}).get("parsed_files", 0) or (progress or {}).get("completed_files", 0) or 0)
    failed = int((pending_data or {}).get("failed_files", 0) or (progress or {}).get("failed_files", 0) or 0)
    percent = float((progress or {}).get("percent", 0.0) or 0.0)
    if not percent and total:
        percent = parsed / max(total, 1)
    percent = min(max(percent, 0.02 if status == "running" else 0.0), 1.0)

    if progress:
        text = _format_progress_text(progress, progress.get("message", "解析进行中"))
        message = progress.get("message") or text
        details = progress.get("details") or []
    else:
        state_text = "解析运行中" if status == "running" else "解析任务结束"
        text = f"{state_text}（{parsed}/{total}，失败 {failed}）"
        message = (pending_data or {}).get("message") or text
        details = []

    with st.container(border=True):
        st.markdown("**第一阶段解析进度**")
        st.progress(percent, text=text)
        if message:
            st.caption(message)
        if details:
            with st.expander("查看解析明细", expanded=True):
                for detail in details[-20:]:
                    marker = "完成" if detail.get("success") else "失败"
                    st.write(f"{marker}：{detail.get('file', '')} - {detail.get('message', '')}")


def _mark_pending_files_submitted(file_names: List[str]) -> None:
    submitted = _get_submitted_ingest_file_names()
    submitted.update(
        _normalize_pending_file_name(name)
        for name in file_names
        if _normalize_pending_file_name(name)
    )
    hidden = st.session_state.setdefault("_hidden_pending_ingest_files", set())
    hidden.update(submitted)


def _filter_unsubmitted_pending_files(files_info: List[dict]) -> List[dict]:
    submitted = set(_get_submitted_ingest_file_names())
    submitted.update(st.session_state.get("_hidden_pending_ingest_files", set()))
    submitted.update(_active_ingest_file_names())
    return [
        item for item in (files_info or [])
        if _normalize_pending_file_name(item.get("filename")) not in submitted
    ]


def _active_ingest_file_names() -> set:
    """已提交但尚未清除的入库文件名，避免重复点击提交。"""
    names = set()
    for job in _get_active_ingest_jobs().values():
        names.update(
            _normalize_pending_file_name(name)
            for name in (job.get("file_names") or [])
            if _normalize_pending_file_name(name)
        )
    return names


def _has_other_running_ingest_job(current_job_id: str) -> bool:
    """当前 job 之外是否还有前端已提交但尚未完成汇总的入库任务。"""
    for job_id, job in _get_active_ingest_jobs().items():
        if job_id == current_job_id:
            continue
        if job.get("status") == "running":
            return True
    return False


def _summarize_confirm_response(resp, error: Optional[str]) -> tuple:
    """把 /confirm_ingest 响应规整成前端任务结果。"""
    if error:
        return "error", f"入库请求失败：{error}", [], [], False
    if resp is None:
        return "error", "入库请求失败：连接失败", [], [], False
    if resp.status_code >= 300:
        err_msg = resp.text[:500]
        try:
            resp_json = resp.json()
            err_msg = resp_json.get("error") or resp_json.get("error_info") or err_msg
        except (ValueError, AttributeError):
            pass
        return "error", f"入库失败 (HTTP {resp.status_code})：{err_msg}", [], [], False
    try:
        data = resp.json()
    except ValueError:
        return "complete", f"入库完成：{resp.text[:200]}", [], [], False

    details = data.get("details", [])
    remaining = data.get("remaining_files", [])
    task_running = data.get("task_status") == "running"

    def _metrics(detail):
        metrics = detail.get("metrics")
        return metrics if isinstance(metrics, dict) else {}

    def _multimodal_fallback(detail):
        metrics = _metrics(detail)
        parse_metrics = metrics.get("parse")
        fallback = parse_metrics.get("multimodal_fallback") if isinstance(parse_metrics, dict) else None
        if not fallback:
            fallback = metrics.get("multimodal_fallback")
        return str(fallback).strip() if fallback else ""

    fail_details = [d for d in details if d.get("error_info")]
    partial = [d for d in details if not d.get("error_info")
               and (_metrics(d).get("visual_index_error")
                    or _metrics(d).get("graph_warning")
                    or _multimodal_fallback(d))]
    success_count = len(details) - len(fail_details) - len(partial)
    msg = f"入库完成：{success_count}/{len(details)} 个文件成功"
    if fail_details:
        msg += "；失败：" + "；".join(
            f"{d.get('file', '')}: {d.get('error_info')}" for d in fail_details
        )
    visual_partial = [d for d in partial if _metrics(d).get("visual_index_error")]
    graph_partial = [d for d in partial if _metrics(d).get("graph_warning")]
    fallback_partial = [(d, _multimodal_fallback(d)) for d in partial if _multimodal_fallback(d)]
    if visual_partial:
        msg += "；文本已入库，视觉索引未完成：" + "；".join(
            f"{d.get('file', '')}（{_metrics(d)['visual_index_error']}）" for d in visual_partial
        ) + "。修复后可回填视觉索引。"
    if graph_partial:
        msg += "；文本已入库，但图谱构建不完整：" + "；".join(
            f"{d.get('file', '')}（{_metrics(d)['graph_warning']}）" for d in graph_partial
        ) + "。请按告警提示处理。"
    if fallback_partial:
        msg += "；多模态解析已降级为普通解析：" + "；".join(
            f"{d.get('file', '')}（{reason}）" for d, reason in fallback_partial
        ) + "。请检查降级原因。"
    status = "error" if fail_details else "warning" if partial else "complete"
    return status, msg, details, remaining, task_running


def _start_confirm_ingest_job(task_id: str, file_names: Optional[List[str]] = None) -> None:
    """启动一个非阻塞入库任务；页面统一渲染第二阶段总进度。"""
    file_names = list(file_names or [])
    # 在 Streamlit 脚本线程捕获地址，工作线程不读取 session_state。
    confirm_url = f"{api_base()}/confirm_ingest"
    progress_id = _new_progress_id("confirm_ingest")
    job_id = progress_id
    target_text = f"{len(file_names)} 个选中文件" if file_names else "当前全部已解析文件"
    result = {"resp": None, "error": None}
    job = {
        "job_id": job_id,
        "task_id": task_id,
        "file_names": file_names,
        "label": target_text,
        "progress_id": progress_id,
        "result": result,
        "status": "running",
        "message": f"入库任务已提交：{target_text}",
        "created_at": time.time(),
        "finished_at": None,
        "finalized": False,
    }

    def _do_post():
        payload = {"task_id": task_id}
        if file_names:
            payload["file_names"] = file_names
        try:
            result["resp"], result["error"] = _post_with_retry(
                confirm_url,
                json=payload,
                params={"progress_id": progress_id},
                timeout=UPLOAD_TIMEOUT,
            )
        except Exception as exc:
            result["error"] = f"入库提交线程异常：{exc}"

    _register_ingest_progress(progress_id, file_names)
    t = threading.Thread(target=_do_post, daemon=True)
    job["thread"] = t
    _get_active_ingest_jobs()[job_id] = job
    t.start()


def _render_active_ingest_jobs() -> None:
    """渲染第二阶段总入库进度，多个点击批次合并成一条进度。"""
    jobs = _get_active_ingest_jobs()
    records = [
        item for item in _get_ingest_progress_records()
        if item.get("kind") == "ingest" and str(item.get("progress_id", "")).startswith("confirm_ingest_")
    ]
    if not jobs and not records:
        return
    progress_by_id = {}
    for item in records:
        progress_id = item.get("progress_id", "")
        if progress_id:
            progress_by_id[progress_id] = _get_task_progress(progress_id)

    for job_id, job in list(jobs.items()):
        thread = job.get("thread")
        request_running = bool(thread and thread.is_alive())
        running = job.get("status") == "running"
        progress = progress_by_id.get(job.get("progress_id", ""))

        if running and not request_running and not job.get("finalized"):
            status, message, _details, remaining, task_running = _summarize_confirm_response(
                job.get("result", {}).get("resp"),
                job.get("result", {}).get("error"),
            )
            snapshot = _store_ingest_progress_snapshot(
                job.get("progress_id", ""), progress, status, _details,
            )
            if snapshot is not None:
                progress_by_id[job.get("progress_id", "")] = snapshot
            job["status"] = status
            job["message"] = message
            job["remaining_files"] = remaining
            job["task_running"] = task_running
            job["finished_at"] = time.time()
            job["finalized"] = True
            st.session_state["kb_list"] = []
            if status in ("complete", "warning") and not remaining and not task_running and not _has_other_running_ingest_job(job_id):
                _finish_ingest_cleanup()
            st.session_state["_ingest_result_msg"] = (
                "success" if status == "complete" else status,
                message,
            )
            _delete_task_progress(job.get("progress_id", ""))
            jobs.pop(job_id, None)
            continue

        if not running:
            jobs.pop(job_id, None)
            continue

    summary = _summarize_ingest_progress_records(progress_by_id)
    total = int(summary.get("total", 0) or 0)
    completed = int(summary.get("completed", 0) or 0)
    failed = int(summary.get("failed", 0) or 0)
    running_batches = int(summary.get("running_batches", 0) or 0)
    if not total:
        return

    percent = min(max(
        float(summary.get("effective_completed", completed)) / max(total, 1),
        0.02 if running_batches else 0.0,
    ), 1.0)
    processing = max(total - completed, 0) if running_batches else 0
    current_text = "；".join(summary.get("current_messages", [])[:2])
    text = f"第二阶段入库进度：{completed}/{total} 已完成，处理中 {processing}，失败 {failed}"
    if current_text:
        text += f"；当前：{current_text}"

    with st.container(border=True):
        st.markdown("**第二阶段入库进度**")
        st.progress(percent, text=text)
        all_details = []
        for item in records:
            progress = progress_by_id.get(item.get("progress_id", "")) or item.get("last_progress") or {}
            all_details.extend(
                detail for detail in (progress.get("details") or [])
                if _is_ingest_detail(detail, item.get("file_names") or [])
            )
        if all_details:
            with st.expander("查看入库明细", expanded=False):
                for detail in all_details[-20:]:
                    marker = "完成" if detail.get("success") else "失败"
                    st.write(f"{marker}：{detail.get('file', '')} - {detail.get('message', '')}")


def _render_ingest_result_message() -> None:
    """渲染导入流程的单次结果消息。"""
    if "_ingest_result_msg" not in st.session_state:
        return
    _msg_type, _msg_text = st.session_state.pop("_ingest_result_msg")
    if _msg_type == "success":
        st.success(_msg_text)
    elif _msg_type == "warning":
        st.warning(_msg_text)
    elif _msg_type == "info":
        st.info(_msg_text)
    else:
        st.error(_msg_text)


@st.cache_resource
def get_session() -> requests.Session:
    return requests.Session()


def api_base() -> str:
    return st.session_state.get("api_base", API_BASE_DEFAULT).rstrip("/")


def _get_pending_task_from_url() -> str:
    """从 URL 恢复 pending task，解决刷新页面后 session_state 丢失的问题。"""
    try:
        return str(st.query_params.get("pending_task_id", "") or "")
    except Exception:
        try:
            params = st.experimental_get_query_params()
            values = params.get("pending_task_id") or []
            return values[0] if values else ""
        except Exception:
            return ""


def _set_pending_task_in_url(task_id: str) -> None:
    try:
        st.query_params["pending_task_id"] = task_id
    except Exception:
        try:
            st.experimental_set_query_params(pending_task_id=task_id)
        except Exception:
            pass


def _clear_pending_task_from_url() -> None:
    try:
        if "pending_task_id" in st.query_params:
            del st.query_params["pending_task_id"]
    except Exception:
        try:
            st.experimental_set_query_params()
        except Exception:
            pass


def request(method: str, path: str, **kwargs) -> Optional[requests.Response]:
    url = f"{api_base()}{path}"
    try:
        resp = get_session().request(method, url, timeout=kwargs.pop("timeout", 60), **kwargs)
        # 修复中文乱码：requests 默认在 Content-Type 未指定 charset 时使用 ISO-8859-1，
        # 导致 resp.json()/resp.text 中文乱码。统一强制 UTF-8 解码。
        if resp.encoding is None or resp.encoding.lower() == "iso-8859-1":
            resp.encoding = "utf-8"
        return resp
    except requests.exceptions.ConnectionError:
        st.error(f"无法连接到后端服务：{url}\n请检查：\n"
                 f"1. 后端服务是否已启动（python dify_graph_jianghuai.py --port <端口>）\n"
                 f"2. 侧边栏「后端 API 地址」是否与后端实际监听端口一致（当前：{api_base()}）\n"
                 f"3. 是否有旧后端进程残留（按实际端口检查: netstat -tlnp | grep <端口>）")
    except requests.exceptions.Timeout:
        st.error(f"请求超时：{url}，请稍后重试。")
    except Exception as e:
        st.error(f"请求异常（URL={url}）：{e}")
    return None


def _response_error_detail(resp: requests.Response) -> str:
    """提取后端错误响应中的可读原因，避免只展示 HTTP 状态码与通用文案。"""
    try:
        data = resp.json()
    except ValueError:
        return resp.text[:500].strip() or f"HTTP {resp.status_code}"
    if isinstance(data, dict):
        for key in ("detail", "error", "message"):
            value = data.get(key)
            if value:
                return str(value)[:500]
    return resp.text[:500].strip() or f"HTTP {resp.status_code}"


def _do_test_connection(endpoint: str, payload: dict, render: bool = True):
    """「测试后端连接」按钮统一处理：调用后端测试接口并展示结果。

    传当前输入框值（未保存也可测试）；后端统一返回 {"success": bool, "message": str}。
    """
    with st.spinner("正在测试连接..."):
        resp = request("POST", endpoint, json=payload, timeout=30)
    if resp is None:
        result = {"success": False, "message": "无法连接到后端服务，请检查后端地址"}
    else:
        try:
            data = resp.json()
        except ValueError:
            result = {"success": False, "message": f"响应解析失败: {resp.text[:200]}"}
        else:
            result = {
                "success": bool(data.get("success")),
                "message": data.get("message", "连接成功" if data.get("success") else "连接失败"),
            }
    if render:
        if result["success"]:
            st.success(result["message"])
        else:
            st.error(result["message"])
    return result


def _pop_instance_and_shift_test_results(instances_key: str, result_prefix: str,
                                         index: int) -> None:
    """删除指定实例，并把后续实例的测试结果 key 依次前移，避免结果错位。

    测试结果按索引存放在 session_state[f"{result_prefix}_{i}"]，
    删除第 index 个实例后，原 index+1..n-1 的实例会前移一位，对应结果
    必须同步前移，否则后续实例会显示上一个实例的测试结果。
    """
    instances = st.session_state.get(instances_key, [])
    if index < 0 or index >= len(instances):
        return
    instances.pop(index)
    last = len(instances) - 1
    for j in range(index, last + 1):
        src = f"{result_prefix}_{j + 1}"
        dst = f"{result_prefix}_{j}"
        if src in st.session_state:
            st.session_state[dst] = st.session_state.pop(src)
        else:
            st.session_state.pop(dst, None)
    st.session_state.pop(f"{result_prefix}_{last + 1}", None)


def _render_url_instances(label: str,
                          urls_key: str,
                          state_prefix: str,
                          default_urls: list,
                          default_path: str,
                          test_endpoint: str,
                          test_payload_builder,
                          cfg_ver: int) -> list:
    """统一渲染服务多实例 URL 列表，返回当前输入的 URL 列表。"""
    if urls_key not in st.session_state:
        st.session_state[urls_key] = [
            s for s in default_urls
            if isinstance(s, str) and s.strip()
        ] or [""]

    updated_urls = []
    for i, server_url in enumerate(st.session_state[urls_key]):
        # 按钮列留够「测试 / 删除」两个汉字的宽度，并与输入框底部对齐（样式见主题 CSS）
        c_url, c_test, c_del = st.columns([6, 1.3, 1.3], vertical_alignment="bottom")
        with c_url:
            url_i = st.text_input(
                f"{label} 服务URL #{i + 1}",
                value=server_url,
                key=f"{state_prefix}_url_{cfg_ver}_{i}",
            )
        with c_test:
            if st.button("测试", key=f"test_{state_prefix}_{cfg_ver}_{i}", use_container_width=True):
                if not url_i.strip():
                    st.session_state[f"{state_prefix}_test_result_{i}"] = {
                        "success": False,
                        "message": "请先填写服务URL",
                    }
                else:
                    result = _do_test_connection(
                        test_endpoint,
                        test_payload_builder(url_i.strip()),
                        render=False,
                    )
                    st.session_state[f"{state_prefix}_test_result_{i}"] = result
        with c_del:
            if len(st.session_state[urls_key]) > 1:
                if st.button("删除", key=f"del_{state_prefix}_{cfg_ver}_{i}", use_container_width=True):
                    _pop_instance_and_shift_test_results(
                        urls_key, f"{state_prefix}_test_result", i)
                    st.rerun()

        result = st.session_state.get(f"{state_prefix}_test_result_{i}")
        if result:
            message = result.get("message", "")
            if result.get("success"):
                st.success(message)
            else:
                st.error(message)
        updated_urls.append(url_i)

    if st.button(f"+ 添加 {label} 实例", key=f"add_{state_prefix}_{cfg_ver}", use_container_width=True):
        st.session_state[urls_key].append("")
        st.rerun()

    return [
        _normalize_service_url(url.strip(), default_path)
        for url in updated_urls
        if url.strip()
    ]


def _load_knowledge_list():
    """从后端拉取知识库列表，存入 session_state。"""
    resp = request("POST", "/list_knowledge_bases", timeout=30)
    if resp is None:
        st.session_state["kb_list"] = []
        st.session_state["_kb_list_load_ok"] = False
        return
    if resp.status_code < 300:
        try:
            data = resp.json()
            st.session_state["kb_list"] = data.get("knowledge_bases", [])
            st.session_state["_kb_list_load_ok"] = True
        except ValueError:
            st.session_state["kb_list"] = []
            st.session_state["_kb_list_load_ok"] = False
    else:
        st.session_state["kb_list"] = []
        st.session_state["_kb_list_load_ok"] = False


def get_knowledge_name() -> str:
    """获取当前选中的知识库名称。"""
    return (st.session_state.get("knowledge_name") or "").strip()


EMPTY_SERVICE_INSTANCE = {"url": "http://", "model_name": "", "token": ""}


def _normalize_service_url(raw: str, default_path: str = "") -> str:
    """将用户输入的 ip:port 形式补全为完整服务 URL（与后端 normalize_service_url 规则一致）。

    - 未带 http(s):// 前缀时自动补 http://（如 "10.0.0.10:2025"）
    - 仅 host:port（无路径部分）时追加 default_path（如 /v1/chat/completions）；
      已含路径的输入原样保留（兼容存量完整 URL 及自定义 /v1 端点配置）
    """
    url = (raw or "").strip()
    if not url:
        return url
    if not url.lower().startswith("http://") and not url.lower().startswith("https://"):
        url = "http://" + url
    url = url.rstrip("/")
    rest = url.split("://", 1)[1] if "://" in url else url
    if "/" not in rest and default_path:
        url = url + default_path
    return url


def _init_service_instances(service_cfg: dict) -> list:
    """从持久化配置初始化界面实例，兼容旧版 url/urls 配置。"""
    instances = service_cfg.get("instances") or []
    if instances:
        return [
            {
                "url": item.get("url", ""),
                "model_name": item.get("model_name", ""),
                "token": item.get("token", ""),
            }
            for item in instances
            if isinstance(item, dict)
        ] or [dict(EMPTY_SERVICE_INSTANCE)]
    urls = service_cfg.get("urls") or [service_cfg.get("url", "")]
    return [
        {
            "url": url,
            "model_name": service_cfg.get("model_name", ""),
            "token": service_cfg.get("token", ""),
        }
        for url in urls
        if isinstance(url, str) and url.strip()
    ] or [dict(EMPTY_SERVICE_INSTANCE)]


def _service_instance_configured(url: str, model_name: str) -> bool:
    """判断服务实例是否具有有效的 HTTP(S) 地址和模型名称。"""
    url = (url or "").strip()
    model_name = (model_name or "").strip()
    if not url or not model_name:
        return False
    candidate = url
    if "://" not in candidate and not candidate.lower().startswith(("http:", "https:")):
        candidate = "http://" + candidate
    try:
        parsed = urlsplit(candidate)
        _ = parsed.port
        return parsed.scheme in {"http", "https"} and bool(parsed.hostname)
    except ValueError:
        return False


def _prepare_service_instances(drafts: list, default_path: str):
    """分离可提交实例和无效草稿，保留原始行号供界面提示。"""
    instances = []
    invalid_rows = []
    for row, item in enumerate(drafts, start=1):
        url = (item.get("url") or "").strip()
        model_name = (item.get("model_name") or "").strip()
        token = (item.get("token") or "").strip()
        if _service_instance_configured(url, model_name):
            instances.append({
                "url": _normalize_service_url(url, default_path),
                "model_name": model_name,
                "token": token,
            })
        elif url.lower() not in {"", "http://", "https://"} or model_name or token:
            invalid_rows.append(row)
    return instances, invalid_rows


def _service_section_save_action(previous_config: dict, instances: list, invalid_rows: list) -> str:
    """区分保存、清空和跳过，避免无效草稿或空白占位误清空已有服务。"""
    if instances:
        return "save"
    if invalid_rows or not isinstance(previous_config, dict):
        return "skip"

    previous_instances = previous_config.get("instances") or []
    has_previous_instance = any(
        isinstance(item, dict)
        and _service_instance_configured(item.get("url"), item.get("model_name"))
        for item in previous_instances
    )
    previous_urls = previous_config.get("urls") or []
    if isinstance(previous_urls, str):
        previous_urls = [previous_urls]
    url_candidates = [previous_config.get("url"), *previous_urls]
    has_previous_url = any(
        _service_instance_configured(url, previous_config.get("model_name"))
        for url in url_candidates
    )
    return "clear" if has_previous_instance or has_previous_url else "skip"


def _save_service_section(section: str, config_key: str, instances_key: str, drafts: list,
                          default_path: str, session_state: dict, request_fn):
    """保存单个服务区块，已生效配置与未提交的界面草稿分别维护。"""
    session_state[instances_key] = [dict(item) for item in drafts]
    instances, invalid_rows = _prepare_service_instances(drafts, default_path)
    action = _service_section_save_action(session_state.get(config_key), instances, invalid_rows)
    if action == "skip":
        return action, False, invalid_rows

    if action == "clear":
        resp = request_fn("POST", "/reset_config", params={"section": section}, timeout=30)
        if resp is None or not 200 <= resp.status_code < 300:
            return action, False, invalid_rows
        try:
            data = resp.json()
        except (AttributeError, TypeError, ValueError):
            return action, False, invalid_rows
        config = data.get("config") if isinstance(data, dict) else None
        if not isinstance(config, dict):
            return action, False, invalid_rows
        session_state[config_key] = config
        session_state[instances_key] = _init_service_instances(config)
        return action, True, invalid_rows

    urls = [item["url"] for item in instances]
    config = {
        "url": urls[0],
        "urls": urls,
        "model_name": instances[0]["model_name"],
        "token": instances[0]["token"],
        "instances": instances,
    }
    resp = request_fn("POST", "/update_config",
                      json={"section": section, "data": config}, timeout=30)
    ok = resp is not None and 200 <= resp.status_code < 300
    if ok:
        session_state[config_key] = config
    return action, ok, invalid_rows


def _resolve_models_url(base_url: str) -> str:
    """将 OpenAI 兼容的服务地址（/v1/chat/completions、/v1/embeddings、/v1/rerank 等）
    统一规整为查询模型列表的 /v1/models 端点。支持只填 ip:port（自动补 http://）。
    """
    url = _normalize_service_url(base_url)
    if not url:
        return ""
    url = url.rstrip("/")
    # 已是 /v1/models 直接返回
    if url.endswith("/v1/models"):
        return url
    # 替换常见推断端点为 /v1/models
    for seg in ("/chat/completions", "/embeddings", "/rerank", "/completions"):
        idx = url.find(seg)
        if idx != -1 and url[: idx].endswith("/v1"):
            return url[: idx] + "/models"
    # 仅含 /v1 的情况：补 /models
    if url.endswith("/v1"):
        return url + "/models"
    # 末尾 /v1/xx 形式：截断到 /v1 后补 /models
    import re as _re
    m = _re.search(r"(/v1)(/.*)?$", url)
    if m:
        return url[: m.start() + 3] + "/models"
    return url.rstrip("/") + "/v1/models"


def _fetch_models(base_url: str, timeout: int = 8) -> Optional[list]:
    """通过后端代理拉取可用模型名称列表；失败返回 None。"""
    if not (base_url or "").strip():
        return None
    try:
        resp = request("POST", "/fetch_models", json={"service_url": base_url.strip()},
                       timeout=max(timeout + 5, 15))
        if resp is None:
            return None
        if resp.status_code < 300:
            data = resp.json()
            return data.get("models", []) if isinstance(data, dict) else []
        return None
    except Exception:
        return None


def _model_autoload_field(label_url: str, label_model: str, url_value: str,
                          model_value: str, key_prefix: str) -> tuple:
    """渲染「服务URL + 模型名称 + 拉取模型按钮」组合，支持输入URL后自动加载并填充模型名称。

    设计要点：
    - 点击「拉取模型」后缓存模型列表；有列表时展示下拉选择，列表不可用时保留原输入框。
    - 「拉取模型」按钮仅显示一个刷新图标，无文字，按钮颜色随主题自适应。

    Args:
        label_url: URL 输入框标签
        label_model: 模型名称输入框标签
        url_value: URL 当前值
        model_value: 模型名称当前值
        key_prefix: 组件 key 前缀（保证唯一）

    Returns:
        (url_text, model_text) —— 用户输入/选择后的最新 URL 与模型名称
    """
    model_key = f"{key_prefix}_model"
    url_key = f"{key_prefix}_url"
    select_key = f"{key_prefix}_model_select"
    fetched_key = f"_{key_prefix}_models"          # 拉取过的模型名列表缓存
    fetched_url_key = f"_{key_prefix}_fetched_url"

    # —— 第 1 行：服务URL 输入框（全宽） ——
    # 仅当 key 尚未写入 session_state 时传 value=：避免任何 rerun 把用户手动输入的
    # URL 覆盖回配置旧值（与下方模型名称框的条件传值规则保持一致）
    _url_kwargs = {}
    if url_key not in st.session_state:
        _url_kwargs["value"] = url_value
    url_text = st.text_input(label_url, key=url_key, **_url_kwargs)

    # —— 第 2 行：模型名称输入框 + 小尺寸刷新图标按钮 ——
    # 按钮与结果同处一行：点击后旁边的模型名称框立即填充，操作-结果反馈闭环更直观
    cu, cb = st.columns([6, 1], vertical_alignment="bottom")
    with cb:
        # 仅保留刷新图标（↻），无文字；高度与输入框一致，样式见主题 CSS
        fetch_btn = st.button("↻", key=f"{key_prefix}_fetch",
                              help="输入服务URL后点击，自动拉取并填充模型名称", use_container_width=True)

    # —— 点击拉取：拉取模型列表，首个模型回写到 text_input 的 key ——
    # 必须在模型名称输入框实例化之前回写 model_key（widget 实例化后禁止修改其
    # session_state，否则抛 "cannot be modified after the widget ... is instantiated"），
    # 因此本处理块放在 with cu: 之前执行
    if fetch_btn:
        models = _fetch_models(url_text)
        if models:
            st.session_state[fetched_key] = models
            st.session_state[fetched_url_key] = url_text
            # 直接回写模型名输入框对应的 session_state，使其下次渲染自动填充
            st.session_state[model_key] = models[0]
            st.session_state[select_key] = models[0]
            st.toast(f"拉取成功，共 {len(models)} 个模型，已填充首个")
        else:
            st.session_state[fetched_key] = []
            st.session_state[fetched_url_key] = url_text
            st.error("未拉取到模型列表，请检查服务URL是否可达（自动调用 /v1/models）")
        # 触发 rerun 使 session_state 回写值生效（填充到原输入框）
        st.rerun()

    with cu:
        # 若已拉取模型列表，优先提供下拉选择；没有列表时保留原来的手动输入框。
        cached_models = st.session_state.get(fetched_key, [])
        if st.session_state.get(fetched_url_key) != url_text:
            cached_models = []
        _cur = st.session_state.get(model_key, model_value)
        if not _cur and cached_models:
            _cur = cached_models[0]
        if cached_models:
            model_options = list(dict.fromkeys([str(m) for m in cached_models if str(m).strip()]))
            if _cur and _cur not in model_options:
                model_options.insert(0, _cur)
            select_index = model_options.index(_cur) if _cur in model_options else 0
            selected_model = st.selectbox(
                label_model,
                options=model_options,
                index=select_index,
                key=select_key,
            )
            model_text = (selected_model or "").strip()
            st.session_state[model_key] = model_text
        else:
            # 首次实例化时用后端配置的模型名初始化；后续 rerun 不再传 value，
            # 由 Streamlit 保留用户当前输入，避免覆盖未保存编辑。
            _model_kwargs = {"placeholder": "点击刷新自动填充，或手动输入"}
            if model_key not in st.session_state:
                _model_kwargs["value"] = _cur
            model_text = st.text_input(label_model, key=model_key, **_model_kwargs)

    return url_text, model_text


def _get_config_cached(timeout: int = 10) -> dict:
    """统一从后端拉取一次 /get_config 并缓存到 session_state，避免多个配置面板各自重复请求后端，
    显著降低首屏加载耗时与后端不可达时的串行超时等待。返回完整配置 dict（空 dict 表示未拉取/失败）。"""
    if "_init_config" not in st.session_state:
        cfg = {}
        try:
            resp = request("POST", "/get_config", timeout=timeout)
            if resp and resp.status_code < 300:
                cfg = resp.json() or {}
        except Exception:
            cfg = {}
        st.session_state["_init_config"] = cfg
    return st.session_state.get("_init_config", {})


def _get_chunk_config_cached(timeout: int = 10) -> dict:
    """统一拉取并缓存 /get_chunk_config（避免多 rerun 重复请求）。"""
    if "_init_chunk_config" not in st.session_state:
        cfg = {}
        try:
            resp = request("POST", "/get_chunk_config", timeout=timeout)
            if resp and resp.status_code < 300:
                cfg = resp.json().get("splitters", {}) if isinstance(resp.json(), dict) else {}
        except Exception:
            cfg = {}
        st.session_state["_init_chunk_config"] = cfg
    return st.session_state.get("_init_chunk_config", {})


def _get_prompts_cached(timeout: int = 10) -> dict:
    """统一拉取并缓存 /get_prompts（避免多 rerun 重复请求）。"""
    if "_init_prompts_config" not in st.session_state:
        cfg = {}
        try:
            resp = request("POST", "/get_prompts", timeout=timeout)
            if resp and resp.status_code < 300:
                cfg = resp.json() if isinstance(resp.json(), dict) else {}
        except Exception:
            cfg = {}
        st.session_state["_init_prompts_config"] = cfg
    return st.session_state.get("_init_prompts_config", {})


def _clear_prompt_widget_state() -> None:
    """清理 Prompt 面板 widget 状态，避免导入/重置后 text_area 继续显示旧值。"""
    for _k in list(st.session_state.keys()):
        if _k == "prompt_type" or _k.startswith("prompt_field_") or _k.startswith("prompt_text_"):
            st.session_state.pop(_k, None)


def _config_widget_version() -> str:
    """配置导入/全量重置后递增版本，使配置面板 widget 重建并回显最新值。"""
    return str(st.session_state.get("_config_widget_version", 0))


def _invalidate_runtime_config_cache() -> None:
    """保存/重置运行时配置后清理前端缓存，避免后续 rerun 继续使用旧配置。"""
    st.session_state.pop("_init_config", None)
    st.session_state["_config_widget_version"] = int(st.session_state.get("_config_widget_version", 0)) + 1


# --------------------------- 侧边栏：服务配置 + 知识库管理 ---------------------------
with st.sidebar:
    _cfg_ver = _config_widget_version()
    st.markdown(f'{icon_md("settings", 22, "currentColor")}**服务配置**', unsafe_allow_html=True)
    # Replace the old hard-coded localhost value after a deployment change,
    # but preserve an intentional custom address entered by the user.
    current_api_base = st.session_state.get("api_base", "")
    if not current_api_base or current_api_base.rstrip("/") == "http://127.0.0.1:8039":
        current_api_base = API_BASE_DEFAULT
    st.session_state["api_base"] = st.text_input(
        "后端 API 地址", value=current_api_base
    )

    # 连接测试按钮
    if st.button('测试后端连接', use_container_width=True):
        test_url = f"{api_base()}/list_knowledge_bases"
        st.info(f"正在测试: {test_url}")
        try:
            resp = get_session().post(test_url, json={}, timeout=10)
            if resp.status_code < 300:
                st.success(f"连接成功！后端响应正常 (HTTP {resp.status_code})")
                try:
                    data = resp.json()
                    kb_count = len(data.get("knowledge_bases", []))
                    st.caption(f"后端返回 {kb_count} 个知识库")
                except ValueError:
                    st.caption(f"后端响应: {resp.text[:200]}")
            else:
                st.error(f"连接成功但返回错误 (HTTP {resp.status_code}): {resp.text[:200]}")
        except requests.exceptions.ConnectionError:
            st.error(f"无法连接到 {test_url}\n"
                     f"请确认后端已启动且地址正确。")
        except Exception as e:
            st.error(f"连接异常: {e}")

    st.divider()

    # ==================== 配置面板1: 抽取知识图谱模型配置（LLM） ====================
    with st.expander('抽取知识图谱模型配置', expanded=False):
        # 初始化 LLM 配置缓存
        if "llm_configs" not in st.session_state:
            cfg = _get_config_cached()
            st.session_state["llm_configs"] = cfg.get("llm", [])
            if not st.session_state.get("llm_configs"):
                st.session_state["llm_configs"] = [{
                    "base_url": "",
                    "model_name": "",
                    "token": "",
                    "max_tokens": 1024, "temperature": 0.01, "top_p": 0.9, "timeout": 180,
                }]

        st.caption("添加多个 LLM 服务地址用于并发调用。图谱构建/问答请求自动轮询分发。"
                   "服务URL 可只填 ip:port，其余自动拼接。")

        updated_llm = []
        for i, llm_cfg in enumerate(st.session_state["llm_configs"]):
            with st.container(border=True):
                st.caption(f"实例 #{i+1}")
                url, model = _model_autoload_field(
                    "服务URL", "模型名称",
                    llm_cfg.get("base_url", ""), llm_cfg.get("model_name", ""),
                    key_prefix=f"llm_{_cfg_ver}_{i}",
                )
                c3, c4 = st.columns(2)
                with c3:
                    mt = st.number_input("max_tokens", 1, 131072, value=int(llm_cfg.get("max_tokens", 1024)), key=f"llm_mt_{_cfg_ver}_{i}")
                    temp = st.number_input("temperature", 0.0, 2.0, value=float(llm_cfg.get("temperature", 0.01)), key=f"llm_temp_{_cfg_ver}_{i}")
                with c4:
                    tp = st.number_input("top_p", 0.0, 1.0, value=float(llm_cfg.get("top_p", 0.9)), key=f"llm_tp_{_cfg_ver}_{i}")
                    to = st.number_input("timeout(秒)", 1, 3600, value=int(llm_cfg.get("timeout", 180)), key=f"llm_to_{_cfg_ver}_{i}")
                token = st.text_input("Token（留空使用全局 Token）", type="password",
                                      value=llm_cfg.get("token", ""), key=f"llm_token_{_cfg_ver}_{i}")
                # 测试后端连接按钮：传当前输入框值（未保存也可测试）
                if st.button("测试后端连接", key=f"test_llm_{i}", use_container_width=True):
                    if not url.strip() or not model.strip():
                        st.error("请先填写服务URL与模型名称")
                    else:
                        _do_test_connection("/test_llm", {
                            "base_url": url.strip(),
                            "model_name": model.strip(),
                            "token": token.strip(),
                        })
                if len(st.session_state["llm_configs"]) > 1:
                    if st.button("删除此实例", key=f"del_llm_{i}"):
                        st.session_state["llm_configs"].pop(i)
                        st.rerun()
                updated_llm.append({
                    "base_url": _normalize_service_url(url, "/v1/chat/completions"),
                    "model_name": model, "token": token,
                    "max_tokens": mt, "temperature": temp, "top_p": tp, "timeout": to,
                })

        if st.button("+ 添加 LLM 实例", key="add_llm", use_container_width=True):
            st.session_state["llm_configs"].append({
                "base_url": "http://", "model_name": "",
                "token": "",
                "max_tokens": 1024, "temperature": 0.01, "top_p": 0.9, "timeout": 180,
            })
            st.rerun()

        col_save, col_reset = st.columns(2)
        with col_save:
            if st.button("保存配置", key="save_llm", use_container_width=True):
                resp = request("POST", "/update_config", json={"section": "llm", "data": updated_llm}, timeout=30)
                if resp and resp.status_code < 300:
                    st.session_state["llm_configs"] = updated_llm
                    _invalidate_runtime_config_cache()
                    st.success("LLM 配置已保存并生效")
                elif resp is not None:
                    st.error(f"保存失败: {resp.text[:200]}")
        with col_reset:
            if st.button("恢复默认", key="reset_llm", use_container_width=True):
                resp = request("POST", "/reset_config", params={"section": "llm"}, timeout=30)
                if resp and resp.status_code < 300:
                    st.session_state.pop("llm_configs", None)
                    st.session_state.pop("_init_config", None)
                    st.rerun()

    # ==================== 配置面板2: 检索问答模型（可选，默认关闭） ====================
    # 启用并配置后，检索问答（图谱/普通/融合）的回答生成使用该模型；
    # 未启用或参数不完整时回退到默认 LLM（pipeline.primary_llm），不影响原有流程。
    with st.expander('检索问答模型', expanded=False):
        if "qllm_config" not in st.session_state:
            cfg = _get_config_cached()
            st.session_state["qllm_config"] = cfg.get("query_llm", {})

        qc = st.session_state.get("qllm_config", {})
        st.caption("检索问答专用模型 — 配置后图谱/普通/融合检索的回答生成使用该模型；"
                   "未启用时使用默认 LLM，完全不影响原有流程")
        qllm_enabled = st.checkbox("启用检索问答模型", value=bool(qc.get("enabled", False)),
                                   key="qllm_enabled")
        qllm_url, qllm_model = _model_autoload_field(
            "检索问答 服务URL", "检索问答 模型名称",
            qc.get("service_url", ""), qc.get("model_name", ""),
            key_prefix=f"qllm_{_cfg_ver}",
        )
        qllm_token = st.text_input("Token（留空使用全局 Token）", type="password",
                                   value=qc.get("token", ""), key=f"qllm_token_{_cfg_ver}")

        # 测试后端连接按钮：传当前输入框值（未保存也可测试），与其它模型服务配置面板一致
        if st.button("测试后端连接", key="test_qllm", use_container_width=True):
            if not qllm_url.strip() or not qllm_model.strip():
                st.error("请先填写服务URL与模型名称")
            else:
                _do_test_connection("/test_query_llm", {
                    "service_url": qllm_url.strip(),
                    "model_name": qllm_model.strip(),
                    "token": qllm_token.strip(),
                })

        col_s2a, col_r2a = st.columns(2)
        with col_s2a:
            if st.button("保存配置", key="save_qllm", use_container_width=True):
                data = {
                    "enabled": qllm_enabled,
                    "service_url": _normalize_service_url(qllm_url.strip(), "/v1/chat/completions"),
                    "model_name": qllm_model.strip(),
                    "token": qllm_token.strip(),
                }
                resp = request("POST", "/update_config",
                               json={"section": "query_llm", "data": data}, timeout=30)
                if resp and resp.status_code < 300:
                    # 与当前配置合并：保留未在面板暴露的字段（max_tokens 等）
                    st.session_state["qllm_config"] = {**qc, **data}
                    _invalidate_runtime_config_cache()
                    st.success("检索问答模型配置已保存并生效")
                elif resp is not None:
                    st.error(f"保存失败: {resp.text[:200]}")
        with col_r2a:
            if st.button("恢复默认", key="reset_qllm", use_container_width=True):
                request("POST", "/reset_config", params={"section": "query_llm"}, timeout=30)
                st.session_state.pop("qllm_config", None)
                st.session_state.pop("_init_config", None)
                for _k in ("qllm_enabled", "qllm_url", "qllm_model", "qllm_token"):
                    st.session_state.pop(_k, None)
                st.rerun()

    # ==================== 配置面板3: Embedding / Reranker ====================
    with st.expander('Embedding / Reranker', expanded=False):
        if "emb_config" not in st.session_state:
            cfg = _get_config_cached()
            st.session_state["emb_config"] = cfg.get("embedding", {})
            st.session_state["rerank_config"] = cfg.get("reranker", {})
            st.session_state["rerank_instances"] = _init_service_instances(st.session_state["rerank_config"])
            st.session_state["emb_instances"] = _init_service_instances(st.session_state["emb_config"])

        st.caption("Embedding（服务URL 可只填 ip:port，其余自动拼接）")
        updated_emb_instances = []
        for i, item in enumerate(st.session_state.get("emb_instances", [])):
            with st.container(border=True):
                st.caption(f"Embedding 实例 #{i + 1}")
                emb_url, emb_model = _model_autoload_field(
                    "服务URL", "模型名称",
                    item.get("url", ""), item.get("model_name", ""),
                    key_prefix=f"emb_{_cfg_ver}_{i}",
                )
                emb_token = st.text_input("Token（留空使用全局 Token）", type="password",
                                          value=item.get("token", ""), key=f"emb_token_{_cfg_ver}_{i}")
                if st.button("测试后端连接", key=f"test_emb_{_cfg_ver}_{i}", use_container_width=True):
                    if not emb_url.strip() or not emb_model.strip():
                        st.error("请先填写服务URL与模型名称")
                    else:
                        _do_test_connection("/test_embedding", {
                            "url": emb_url.strip(),
                            "model_name": emb_model.strip(),
                            "token": emb_token.strip(),
                        })
                if len(st.session_state["emb_instances"]) > 1:
                    if st.button("删除此实例", key=f"del_emb_{_cfg_ver}_{i}", use_container_width=True):
                        st.session_state["emb_instances"].pop(i)
                        st.rerun()
                updated_emb_instances.append({
                    "url": emb_url,
                    "model_name": emb_model,
                    "token": emb_token,
                })

        if st.button("+ 添加 Embedding 实例", key=f"add_emb_instance_{_cfg_ver}", use_container_width=True):
            st.session_state["emb_instances"].append(dict(EMPTY_SERVICE_INSTANCE))
            st.rerun()

        st.caption("Reranker（服务URL 可只填 ip:port，其余自动拼接）")
        updated_rerank_instances = []
        for i, item in enumerate(st.session_state.get("rerank_instances", [])):
            with st.container(border=True):
                st.caption(f"Reranker 实例 #{i + 1}")
                rr_url, rr_model = _model_autoload_field(
                    "服务URL", "模型名称",
                    item.get("url", ""), item.get("model_name", ""),
                    key_prefix=f"rr_{_cfg_ver}_{i}",
                )
                rr_token = st.text_input("Token（留空使用全局 Token）", type="password",
                                         value=item.get("token", ""), key=f"rr_token_{_cfg_ver}_{i}")
                if st.button("测试后端连接", key=f"test_rr_{_cfg_ver}_{i}", use_container_width=True):
                    if not rr_url.strip() or not rr_model.strip():
                        st.error("请先填写服务URL与模型名称")
                    else:
                        _do_test_connection("/test_reranker", {
                            "url": rr_url.strip(),
                            "model_name": rr_model.strip(),
                            "token": rr_token.strip(),
                        })
                if len(st.session_state["rerank_instances"]) > 1:
                    if st.button("删除此实例", key=f"del_rr_{_cfg_ver}_{i}", use_container_width=True):
                        st.session_state["rerank_instances"].pop(i)
                        st.rerun()
                updated_rerank_instances.append({
                    "url": rr_url,
                    "model_name": rr_model,
                    "token": rr_token,
                })

        if st.button("+ 添加 Reranker 实例", key=f"add_rr_instance_{_cfg_ver}", use_container_width=True):
            st.session_state["rerank_instances"].append(dict(EMPTY_SERVICE_INSTANCE))
            st.rerun()

        col_s2, col_r2 = st.columns(2)
        with col_s2:
            if st.button("保存配置", key="save_emb", use_container_width=True):
                # 有效实例提交后端，完整原始草稿留在界面；无效行按区块独立提示。
                outcomes = []
                has_invalid_rows = False
                sections = [
                    ("reranker", "Reranker", "rerank_config", "rerank_instances",
                     updated_rerank_instances, "/v1/rerank"),
                    ("embedding", "Embedding", "emb_config", "emb_instances",
                     updated_emb_instances, "/v1/embeddings"),
                ]
                for section, label, config_key, instances_key, drafts, default_path in sections:
                    action, ok, invalid_rows = _save_service_section(
                        section, config_key, instances_key, drafts, default_path,
                        st.session_state, request,
                    )
                    for row in invalid_rows:
                        has_invalid_rows = True
                        st.warning(f"{label} 实例 #{row} 未保存：请填写有效的 HTTP(S) 服务URL与模型名称")
                    if action != "skip":
                        outcomes.append((label, action, ok))

                if not outcomes and not has_invalid_rows:
                    st.warning("请先填写 Reranker 或 Embedding 的服务URL与模型名称")
                else:
                    saved_labels = [label for label, action, ok in outcomes if ok and action == "save"]
                    cleared_labels = [label for label, action, ok in outcomes if ok and action == "clear"]
                    failed_labels = [label for label, _, ok in outcomes if not ok]
                    if saved_labels or cleared_labels:
                        _invalidate_runtime_config_cache()
                    if saved_labels:
                        st.success("已保存：" + "、".join(saved_labels))
                    if cleared_labels:
                        st.success("已清空：" + "、".join(cleared_labels))
                    if failed_labels:
                        st.error("保存失败：" + "、".join(failed_labels))
        with col_r2:
            if st.button("恢复默认", key="reset_emb", use_container_width=True):
                request("POST", "/reset_config", params={"section": "reranker"}, timeout=30)
                request("POST", "/reset_config", params={"section": "embedding"}, timeout=30)
                st.session_state.pop("emb_config", None)
                st.session_state.pop("rerank_config", None)
                st.session_state.pop("emb_instances", None)
                st.session_state.pop("rerank_instances", None)
                st.session_state.pop("_init_config", None)
                st.rerun()

    # ==================== 配置面板3: 多模态解析 ====================
    with st.expander('多模态解析', expanded=False):
        if "mm_config" not in st.session_state:
            cfg = _get_config_cached()
            st.session_state["mm_config"] = cfg.get("multimodal", {})
            st.session_state["video_configs"] = cfg.get("video", [])
            st.session_state["audio_config"] = cfg.get("audio", {})
            st.session_state["long_video_config"] = cfg.get("long_video", {})
            mm_init = st.session_state["mm_config"]
            parser_servers_init = mm_init.get("parser_servers") or [mm_init.get("parser_server", "")]
            st.session_state["mm_parser_servers"] = [
                s for s in parser_servers_init
                if isinstance(s, str) and s.strip()
            ] or [""]

        mm = st.session_state.get("mm_config", {})
        st.caption("多模态解析默认启用；服务未配置或解析失败时自动 fallback 到普通解析。")
        st.caption("文档解析（MinerU）— 负责 PDF/Word/PPTX/XLS/XLSX/图片的统一解析，输出为 Markdown")
        normalized_parser_servers = _render_url_instances(
            label="MinerU",
            urls_key="mm_parser_servers",
            state_prefix="mineru",
            default_urls=mm.get("parser_servers") or [mm.get("parser_server", "")],
            default_path="",
            test_endpoint="/test_mineru",
            test_payload_builder=lambda url: {"service_url": url},
            cfg_ver=_cfg_ver,
        )
        parser_url = normalized_parser_servers[0] if normalized_parser_servers else ""
        output_dir = st.text_input("输出目录", value=mm.get("output_folder", "./multimodal_output"), key=f"output_dir_{_cfg_ver}")
        save_mineru_zip = st.checkbox("保存 MinerU 原始 ZIP", value=mm.get("save_mineru_zip", True),
                                        key=f"save_mineru_zip_{_cfg_ver}")
        mineru_zip_dir = st.text_input("MinerU ZIP 保存目录", value=mm.get("mineru_zip_dir", "./mineru_results"),
                                      key=f"mineru_zip_dir_{_cfg_ver}")
        st.caption("每次解析独立保存，可在 MinerU 解析记录中下载。历史结果可在记录页删除；相对目录以服务器工作目录为准。")

        st.caption("VLM 推理")
        # 增加 VLM 服务URL 输入框，并支持拉取模型列表自动填充
        _vlm_servers = mm.get("vlm_servers", [])
        vlm_default_url = _vlm_servers[0][0] if _vlm_servers and _vlm_servers[0] else ""
        vlm_url, vlm_model = _model_autoload_field(
            "VLM 服务URL", "VLM 模型名称",
            vlm_default_url, mm.get("vlm_model_name", ""),
            key_prefix=f"vlm_{_cfg_ver}",
        )
        c5, c6 = st.columns(2)
        with c5:
            vlm_mt = st.number_input("max_tokens", 1, 131072, value=int(mm.get("vlm_max_tokens", 1024)), key=f"vlm_mt_{_cfg_ver}")
        with c6:
            vlm_temp = st.number_input("temperature", 0.0, 2.0, value=float(mm.get("vlm_temperature", 0.1)), key=f"vlm_temp_{_cfg_ver}")
        vlm_to = st.number_input("timeout(秒)", 1, 7200, value=int(mm.get("vlm_timeout", 300)), key=f"vlm_to_{_cfg_ver}")
        # MinerU 任务级总超时：与单次 HTTP timeout 不同，它约束整个解析任务的
        # 时长。大 PDF（上限 100MB）逐页 OCR 可能十几分钟以上，需人工可调。
        mineru_max_wait = st.number_input(
            "MinerU 任务总超时(秒)", 1, 86400,
            value=int(min(max(int(mm.get("max_wait", 1800)), 1), 86400)),
            key=f"mineru_max_wait_{_cfg_ver}",
            help="单个文件从提交到结果下载的总时长上限；超时标记该文件失败。与长视频的 max_wait_sec 同口径。",
        )
        vlm_token = st.text_input("Token（留空不携带鉴权头）", type="password",
                                  value=mm.get("vlm_token", ""), key=f"vlm_token_{_cfg_ver}")
        if st.button("测试后端连接", key="test_vlm", use_container_width=True):
            if not vlm_url.strip() or not vlm_model.strip():
                st.error("请先填写服务URL与模型名称")
            else:
                _do_test_connection("/test_vlm", {
                    "service_url": vlm_url.strip(), "model_name": vlm_model.strip(), "token": vlm_token.strip(),
                })

        col_s3, col_r3 = st.columns(2)
        with col_s3:
            if st.button("保存配置", key="save_mm", use_container_width=True):
                data = {
                    "enabled": True,
                    "parser_server": parser_url,
                    "parser_servers": normalized_parser_servers,
                    "output_folder": output_dir,
                    "save_mineru_zip": save_mineru_zip,
                    "mineru_zip_dir": mineru_zip_dir,
                    "vlm_servers": [[_normalize_service_url(vlm_url, "/v1/chat/completions")]] if vlm_url else [],
                    "vlm_model_name": vlm_model,
                    "vlm_token": vlm_token,
                    "vlm_max_tokens": vlm_mt, "vlm_temperature": vlm_temp, "vlm_timeout": vlm_to,
                    "max_wait": int(mineru_max_wait),
                }
                resp = request("POST", "/update_config", json={"section": "multimodal", "data": data}, timeout=30)
                if resp and resp.status_code < 300:
                    st.session_state["mm_config"] = data
                    st.session_state["mm_parser_servers"] = normalized_parser_servers or [""]
                    _invalidate_runtime_config_cache()
                    st.success("已保存")
                elif resp is not None:
                    st.error(f"保存失败: {resp.text[:200]}")
        with col_r3:
            if st.button("恢复默认", key="reset_mm", use_container_width=True):
                request("POST", "/reset_config", params={"section": "multimodal"}, timeout=30)
                st.session_state.pop("mm_config", None)
                st.session_state.pop("mm_parser_servers", None)
                # 面板内 number_input 键需显式清理，否则重置后仍回显旧值
                for _k in ("mineru_max_wait", "vlm_mt", "vlm_temp", "vlm_to"):
                    st.session_state.pop(f"{_k}_{_cfg_ver}", None)
                st.session_state.pop("_init_config", None)
                st.rerun()

        # ===== 长视频理解服务配置（LV-Service，KTS 语义分段）=====
        # 配置 service_url 即接管全部视频格式（旧 VideoRAG 分支已从界面移除，
        # 后端分支保留为应急回退）；清空 service_url 即回退旧分支，无 enabled 开关。
        # shared_root 为 RAG 与 LV-Service 的共享根目录（同机为本地目录，跨机为 NFS 挂载点）。
        st.divider()
        st.caption("长视频理解（LV-Service）— KTS 语义分段；配置 service_url 即接管全部视频")
        lv = st.session_state.get("long_video_config", {})
        lv_url = st.text_input(
            "LV-Service 服务URL",
            value=lv.get("service_url", ""),
            key=f"lv_url_{_cfg_ver}",
        )
        lv_shared_root = st.text_input(
            "共享根目录 shared_root（绝对路径）",
            value=lv.get("shared_root", ""),
            key=f"lv_root_{_cfg_ver}",
        )
        lvc1, lvc2 = st.columns(2)
        with lvc1:
            lv_target = st.number_input(
                "目标段长(秒)", 5.0, 600.0,
                value=float(lv.get("target_segment_duration", 25.0)),
                key=f"lv_target_{_cfg_ver}",
            )
            lv_max_frames = st.number_input(
                "单段最大代表帧数", 1, 24,
                value=int(lv.get("max_frames_per_segment", 8)),
                key=f"lv_maxf_{_cfg_ver}",
            )
        with lvc2:
            lv_tau = st.number_input(
                "选帧去重阈值 τ（越小帧越多）", 0.0, 0.99,
                value=float(lv.get("dedup_diff_threshold", 0.05)),
                key=f"lv_tau_{_cfg_ver}",
            )
            lv_conc = st.number_input(
                "描述并发度", 1, 64,
                value=int(lv.get("describe_concurrency", 8)),
                key=f"lv_conc_{_cfg_ver}",
            )
        lv_token = st.text_input(
            "Token（留空不携带鉴权头）", type="password",
            value=lv.get("token", ""),
            key=f"lv_token_{_cfg_ver}",
        )
        if st.button("测试长视频服务连接", key="test_lv", use_container_width=True):
            if not lv_url.strip():
                st.error("请先填写服务URL")
            else:
                _do_test_connection("/test_long_video", {
                    "service_url": lv_url.strip(), "token": lv_token.strip(),
                })

        col_slv, col_rlv = st.columns(2)
        with col_slv:
            if st.button("保存长视频配置", key="save_lv", use_container_width=True):
                lv_data = {
                    "service_url": _normalize_service_url(lv_url, ""),
                    "shared_root": lv_shared_root.strip(),
                    "target_segment_duration": lv_target,
                    "dedup_diff_threshold": lv_tau,
                    "max_frames_per_segment": lv_max_frames,
                    "poll_interval_sec": int(lv.get("poll_interval_sec", 5)),
                    "max_wait_sec": int(lv.get("max_wait_sec", 1800)),
                    "describe_concurrency": lv_conc,
                    "graph_build_async": bool(lv.get("graph_build_async", True)),
                    "fallback_to_legacy_video_service": bool(lv.get("fallback_to_legacy_video_service", False)),
                    "token": lv_token.strip(),
                }
                resp = request("POST", "/update_config",
                               json={"section": "long_video", "data": lv_data}, timeout=30)
                if resp and resp.status_code < 300:
                    st.session_state["long_video_config"] = lv_data
                    _invalidate_runtime_config_cache()
                    st.success("长视频理解配置已保存并生效")
                elif resp is not None:
                    st.error(f"保存失败: {resp.text[:200]}")
        with col_rlv:
            if st.button("清空长视频配置", key="reset_lv", use_container_width=True):
                lv_empty = dict(st.session_state.get("long_video_config", {}))
                lv_empty["service_url"] = ""
                resp = request("POST", "/update_config",
                               json={"section": "long_video", "data": lv_empty}, timeout=30)
                if resp and resp.status_code < 300:
                    st.session_state["long_video_config"] = lv_empty
                    _invalidate_runtime_config_cache()
                    st.success("长视频理解配置已清空（回退旧视频分支）")
                    st.rerun()
                elif resp is not None:
                    st.error(f"清空失败: {resp.text[:200]}")

        # ===== 音频解析服务配置（ASR 语音转写）=====
        # 音频文件（aac/acc/mp3/wav）经 AudioLoader 切分后调用本服务转写，
        # 转写稿按文档流程切分入库并构建知识图谱（.mp4 继续走视频解析分支）
        st.divider()
        st.caption("音频解析（ASR）— 负责 MP3/WAV/AAC 音频的语音转写，转写结果按文档流程切分入库")
        ac = st.session_state.get("audio_config", {})
        audio_enabled = st.checkbox("启用音频解析", value=bool(ac.get("enabled", False)),
                                    key=f"audio_enabled_{_cfg_ver}")
        audio_url, audio_model = _model_autoload_field(
            "音频解析 服务URL", "音频解析 模型名称",
            ac.get("service_url", ""), ac.get("model_name", ""),
            key_prefix=f"audio_{_cfg_ver}",
        )
        audio_token = st.text_input("Token（留空使用全局 Token）", type="password",
                                    value=ac.get("token", ""), key=f"audio_token_{_cfg_ver}")
        if st.button("测试后端连接", key="test_audio", use_container_width=True):
            if not audio_url.strip() or not audio_model.strip():
                st.error("请先填写服务URL与模型名称")
            else:
                _do_test_connection("/test_audio", {
                    "service_url": audio_url.strip(), "model_name": audio_model.strip(),
                    "token": audio_token.strip(),
                })
        # ASR 推理参数（与 VLM 推理区布局一致；max_tokens 上限受 Qwen3-ASR
        # max_model_len=8192 约束，后端已钳制 ≤2048，输入框范围保持一致。
        # value 同样钳制，避免存量配置（如旧版持久化的 8192）导致
        # StreamlitValueAboveMaxError 使侧边栏渲染崩溃）
        c5a, c6a = st.columns(2)
        with c5a:
            audio_mt = st.number_input("max_tokens", 1, 2048,
                                       value=int(min(ac.get("max_tokens", 1024), 2048)),
                                       key=f"audio_mt_{_cfg_ver}")
        with c6a:
            audio_temp = st.number_input(
                "temperature", 0.0, 2.0,
                value=min(max(float(ac.get("temperature", 0.1)), 0.0), 2.0),
                key=f"audio_temp_{_cfg_ver}")
        audio_to = st.number_input("timeout(秒)", 1, 600,
                                   value=min(max(int(ac.get("timeout", 300)), 1), 600),
                                   key=f"audio_to_{_cfg_ver}")
        col_s3a, col_r3a = st.columns(2)
        with col_s3a:
            if st.button("保存音频配置", key="save_audio", use_container_width=True):
                data = {
                    "enabled": audio_enabled,
                    "service_url": _normalize_service_url(audio_url, "/v1/chat/completions"),
                    "model_name": audio_model,
                    "token": audio_token,
                    "max_tokens": audio_mt,
                    "temperature": audio_temp,
                    "timeout": audio_to,
                }
                resp = request("POST", "/update_config",
                               json={"section": "audio", "data": data}, timeout=30)
                if resp and resp.status_code < 300:
                    # 与当前配置合并：保留未在面板暴露的字段（batch_size 等）
                    st.session_state["audio_config"] = {**ac, **data}
                    _invalidate_runtime_config_cache()
                    st.success("音频解析配置已保存并生效")
                elif resp is not None:
                    st.error(f"保存失败: {resp.text[:200]}")
        with col_r3a:
            if st.button("恢复默认", key="reset_audio", use_container_width=True):
                request("POST", "/reset_config", params={"section": "audio"}, timeout=30)
                st.session_state.pop("audio_config", None)
                # 清除配置缓存（与其它面板恢复默认一致），否则 rerun 后仍读到旧值
                st.session_state.pop("_init_config", None)
                # 清除本面板 widget 状态，使输入框立即回显默认值（避免显示旧值造成误解）
                for _k in ("audio_enabled", "audio_url", "audio_model", "audio_token",
                           "audio_mt", "audio_temp", "audio_to"):
                    st.session_state.pop(_k, None)
                st.rerun()

    # ==================== 配置面板4: 文档切分 ====================
    with st.expander('文档切分', expanded=False):
        if "chunk_config" not in st.session_state:
            st.session_state["chunk_config"] = _get_chunk_config_cached()

        cc = st.session_state.get("chunk_config", {})
        # 分组归属提示：各文件类型的切分参数实际由对应分组控制（修改前先确认所选分组）
        st.caption("文件类型分组：通用文档（txt / PDF / PPTX / DOCX / XLS / XLSX / 音频转写稿）、"
                   "Markdown（直接上传的 md）、CSV（csv，表格按行聚合切分）。"
                   "XLS/XLSX 经 MinerU 解析后使用通用文档参数；回退本地解析时使用 CSV 参数。")
        file_type = st.selectbox("文件类型", ["通用文档", "Markdown", "CSV"], key=f"chunk_ft_{_cfg_ver}")
        group = cc.get(file_type, {})
        # key 带分组后缀：切换分组时输入框跟随显示该组配置（Streamlit widget state
        # 会保留旧值导致 value= 不生效，动态 key 强制重建 widget 回显正确分组值）
        cs = st.number_input("chunk_size", 1, 100000,
                             value=int(group.get("chunk_size", 50)), key=f"chunk_cs_{_cfg_ver}_{file_type}")
        co = st.number_input("chunk_overlap", 0, 100000,
                             value=int(group.get("chunk_overlap", 0)), key=f"chunk_co_{_cfg_ver}_{file_type}")
        if file_type != "Markdown":
            sep = st.text_input("separator", value=group.get("separator", ""),
                                key=f"chunk_sep_{_cfg_ver}_{file_type}")
            is_regex = st.checkbox("正则分隔符", value=group.get("is_separator_regex", True),
                                   key=f"chunk_regex_{_cfg_ver}_{file_type}")

        col_s4, col_r4 = st.columns(2)
        with col_s4:
            if st.button("保存配置", key="save_chunk", use_container_width=True):
                new_group = {"chunk_size": cs, "chunk_overlap": co}
                if file_type != "Markdown":
                    new_group["separator"] = sep
                    new_group["is_separator_regex"] = is_regex
                cc[file_type] = new_group
                resp = request("POST", "/update_chunk_config", json={"splitters": cc}, timeout=30)
                if resp and resp.status_code < 300:
                    st.session_state["chunk_config"] = cc
                    st.success("切分配置已保存")
                elif resp is not None:
                    st.error(f"保存失败: {resp.text[:200]}")
        with col_r4:
            if st.button("恢复默认", key="reset_chunk", use_container_width=True):
                request("POST", "/reset_chunk_config", timeout=30)
                st.session_state.pop("chunk_config", None)
                st.session_state.pop("_init_chunk_config", None)
                # 清理动态分组 key 的 widget 状态，使输入框回显默认值
                for _k in list(st.session_state.keys()):
                    if (_k.startswith("chunk_cs_") or _k.startswith("chunk_co_")
                            or _k.startswith("chunk_sep_") or _k.startswith("chunk_regex_")):
                        st.session_state.pop(_k, None)
                st.rerun()

    # ==================== 配置面板5: 自定义 Prompt ====================
    with st.expander('自定义 Prompt', expanded=False):
        if st.session_state.pop("_clear_prompt_widget_state", False):
            _clear_prompt_widget_state()

        if "prompts_config" not in st.session_state:
            st.session_state["prompts_config"] = _get_prompts_cached()

        pc = st.session_state.get("prompts_config", {})
        prompt_type = st.selectbox("Prompt 类别", ["extraction", "retrieval"], key="prompt_type")
        # 注意：prompt_field / prompt_text 的 widget key 必须随类别/子类型变化——
        # Streamlit 的 widget state 按 key 持久化，固定 key 时切换类别后 value 参数
        # 会被旧 state 覆盖，导致 extraction 与 retrieval 显示相同内容
        if prompt_type == "extraction":
            prompt_field = st.selectbox("子类型", ["entity_relation", "event_entity", "event_relation"],
                                        key=f"prompt_field_{prompt_type}")
        else:
            prompt_field = st.selectbox("子类型", ["rag_template"],
                                        key=f"prompt_field_{prompt_type}")

        current_text = pc.get(prompt_type, {}).get(prompt_field, "")
        new_text = st.text_area("Prompt 内容", value=current_text, height=200,
                                key=f"prompt_text_{prompt_type}_{prompt_field}")
        st.caption("请确保包含必要的变量占位符（如 {text}、{context}、{question}）")

        col_s5, col_r5 = st.columns(2)
        with col_s5:
            if st.button("保存 Prompt", key="save_prompt", use_container_width=True):
                data = {prompt_type: {prompt_field: new_text}}
                resp = request("POST", "/update_prompts", json=data, timeout=30)
                if resp and resp.status_code < 300:
                    result = resp.json()
                    if result.get("warnings"):
                        st.warning("; ".join(result["warnings"]))
                    st.session_state["prompts_config"] = result.get("updated", pc)
                    if prompt_type in st.session_state["prompts_config"]:
                        st.session_state["prompts_config"][prompt_type][prompt_field] = new_text
                    st.success("Prompt 已保存")
                elif resp is not None:
                    st.error(f"保存失败: {resp.text[:200]}")
        with col_r5:
            if st.button("恢复默认", key="reset_prompt", use_container_width=True):
                request("POST", "/reset_prompts", timeout=30)
                st.session_state.pop("prompts_config", None)
                st.session_state.pop("_init_prompts_config", None)
                st.session_state["_clear_prompt_widget_state"] = True
                st.rerun()

    # ==================== 全局操作 + 知识库管理 ====================
    st.divider()

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        if st.button("导出配置", use_container_width=True):
            resp = request("POST", "/export_config", timeout=10)
            if resp and resp.status_code < 300:
                cfg_json = resp.json()
                st.download_button("下载配置JSON", data=json.dumps(cfg_json, ensure_ascii=False, indent=2),
                                   file_name="ragsdk_config.json", mime="application/json")
    with col_g2:
        if st.button("全部恢复默认", use_container_width=True):
            request("POST", "/reset_config", timeout=30)
            request("POST", "/reset_chunk_config", timeout=30)
            request("POST", "/reset_prompts", timeout=30)
            for k in ["llm_configs", "emb_config", "rerank_config", "mm_config", "video_configs", "audio_config",
                     "qllm_config",
                     "chunk_config", "prompts_config",
                     "_init_config", "_init_chunk_config", "_init_prompts_config"]:
                st.session_state.pop(k, None)
            st.session_state["_clear_prompt_widget_state"] = True
            st.session_state["_config_widget_version"] = int(st.session_state.get("_config_widget_version", 0)) + 1
            # 消息存入 session_state：st.rerun() 后仍能显示（与删除子图谱反馈同模式）
            st.session_state["global_reset_msg"] = "已全部恢复默认"
            st.rerun()

    config_file = st.file_uploader("导入配置JSON", type=["json"], key="import_config_file")
    if config_file is not None and st.button("导入配置", use_container_width=True):
        try:
            import_payload = json.loads(config_file.getvalue().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            st.error(f"配置文件解析失败: {e}")
        else:
            resp = request("POST", "/import_config", json={"config": import_payload}, timeout=30)
            if resp and resp.status_code < 300:
                result = resp.json()
                for k in ["llm_configs", "emb_config", "rerank_config", "mm_config", "video_configs",
                          "audio_config", "qllm_config", "chunk_config", "prompts_config",
                          "_init_config", "_init_chunk_config", "_init_prompts_config"]:
                    st.session_state.pop(k, None)
                st.session_state["_clear_prompt_widget_state"] = True
                st.session_state["_config_widget_version"] = int(st.session_state.get("_config_widget_version", 0)) + 1
                if result.get("warnings"):
                    st.warning("; ".join(result["warnings"]))
                st.session_state["global_import_msg"] = (
                    "配置导入成功: " + ", ".join(result.get("imported", []))
                )
                st.rerun()
            elif resp is not None:
                # 后端 400 返回 {"error": "..."}，直接取 error 字段，否则原文
                try:
                    detail = resp.json().get("error") or resp.text
                except (ValueError, AttributeError):
                    detail = resp.text
                st.error(f"导入失败（未写入任何配置）: {detail[:300]}")

    # 全局操作结果反馈（经 session_state 传递，st.rerun() 后仍可见）
    if "global_reset_msg" in st.session_state:
        st.success(st.session_state.pop("global_reset_msg"))
    if "global_import_msg" in st.session_state:
        st.success(st.session_state.pop("global_import_msg"))

    st.caption("手动修改面板参数后需点击对应「保存配置」方可生效；导入配置会立即保存并生效。")

    st.divider()
    st.markdown(f'{icon_md("book-open", 22, "currentColor")}**知识图谱数据库**', unsafe_allow_html=True)

    # 加载知识库列表
    if "kb_list" not in st.session_state:
        st.session_state["kb_list"] = []
    # 手动点击「刷新知识库列表」始终立即重试；自动刷新仅在列表为空时触发，
    # 且上次拉取失败后 10s 内不再自动重试（避免后端不可达时每次点击都阻塞等待最长 30s 超时）
    _kb_force_refresh = st.button('刷新知识库列表', use_container_width=True)
    if _kb_force_refresh or (
        not st.session_state["kb_list"]
        and (st.session_state.get("_kb_list_load_ok", False)
             or time.time() - st.session_state.get("_kb_list_last_fail", 0.0) > 10)
    ):
        _load_knowledge_list()
        if not st.session_state.get("kb_list") and not st.session_state.get("_kb_list_load_ok", False):
            st.session_state["_kb_list_last_fail"] = time.time()

    kb_list = st.session_state.get("kb_list", [])
    kb_names = [kb["knowledge_name"] for kb in kb_list]

    if kb_names:
        current_idx = 0
        current_kn = st.session_state.get("knowledge_name", "")
        if current_kn in kb_names:
            current_idx = kb_names.index(current_kn)
        selected = st.selectbox("选择数据库", kb_names, index=current_idx,
                                key="kb_selector")
        st.session_state["knowledge_name"] = selected
        # 显示当前知识库信息
        for kb in kb_list:
            if kb["knowledge_name"] == selected:
                st.caption(f'文档数: {kb.get("document_count", 0)}  |  '
                           f'ID: {kb.get("knowledge_id", "")}')
                break
    else:
        st.session_state["knowledge_name"] = st.text_input(
            "知识库名称", value=st.session_state.get("knowledge_name", "test"),
            placeholder="例如：test"
        )
        st.caption("暂无知识库，可手动输入名称或创建新库")

    # 新建数据库
    if "kb_create_msg" in st.session_state:
        msg_type, msg_text = st.session_state.pop("kb_create_msg")
        if msg_type == "success":
            st.success(msg_text)
        else:
            st.error(msg_text)

    # 新建知识库
    if "kb_create_msg" in st.session_state:
        msg_type, msg_text = st.session_state.pop("kb_create_msg")
        if msg_type == "success":
            st.success(msg_text)
        else:
            st.error(msg_text)

    with st.expander('新建知识库'):
        with st.form("create_kb_form"):
            new_name = st.text_input("数据库名称（字母/数字/下划线）", "")
            submitted = st.form_submit_button("确认创建", type="primary")
            if submitted and new_name:
                resp = request("POST", "/create_knowledge_base",
                               json={"knowledge_name": new_name}, timeout=30)
                if resp is not None:
                    if resp.status_code < 300:
                        st.session_state["kb_create_msg"] = ("success", f"数据库 '{new_name}' 创建成功！")
                        st.session_state["kb_list"] = []
                        st.rerun()
                    else:
                        try:
                            err = resp.json().get("error", resp.text)
                        except ValueError:
                            err = resp.text
                        st.session_state["kb_create_msg"] = ("error", f"创建失败：{err}")
                        st.rerun()
            elif submitted and not new_name:
                st.session_state["kb_create_msg"] = ("error", "请输入数据库名称")
                st.rerun()

    # 删除知识库（与「新建知识库」同区域、同层级，组件/间距/对齐完全统一）
    if "kb_del_msg" in st.session_state:
        msg_type, msg_text = st.session_state.pop("kb_del_msg")
        if msg_type == "success":
            st.success(msg_text)
        else:
            st.error(msg_text)

    with st.expander('删除知识库'):
        del_kb_names = [kb["knowledge_name"] for kb in st.session_state.get("kb_list", [])]
        if del_kb_names:
            del_kb = st.selectbox("选择待删除数据库", del_kb_names, key="del_kb_select")
        else:
            del_kb = st.text_input("数据库名称", value=get_knowledge_name(), key="del_kb_input")
        if st.button("删除知识库", type="primary"):
            if not del_kb:
                st.session_state["kb_del_msg"] = ("error", "请选择或输入待删除的知识库名称")
                st.rerun()
            else:
                with st.spinner(f"正在删除知识库 '{del_kb}' ..."):
                    resp = request("DELETE", "/delete_knowledge_base",
                                   params={"knowledge_name": del_kb}, timeout=120)
                if resp is None:
                    pass
                elif resp.status_code < 300:
                    st.session_state["kb_del_msg"] = ("success", f"知识库 '{del_kb}' 已删除")
                    st.session_state["kb_list"] = []
                    if st.session_state.get("knowledge_name") == del_kb:
                        st.session_state.pop("knowledge_name", None)
                    # 失效该知识库的 tab3 文件列表与相关缓存（按知识库键）
                    st.session_state.pop(f"_files_cache__{del_kb}", None)
                    for k in list(st.session_state.keys()):
                        if k.startswith(f"_chunks_{del_kb}_") or k.startswith(f"_subgraph_{del_kb}_"):
                            st.session_state.pop(k, None)
                    st.session_state.pop("subgraph_list", None)
                    st.rerun()
                else:
                    try:
                        err = resp.json().get("error", resp.text)
                    except ValueError:
                        err = resp.text
                    st.session_state["kb_del_msg"] = ("error", f"删除失败 (HTTP {resp.status_code})：{err}")
                    st.rerun()


# --------------------------- 主区域：Header 标题与数据 Banner ---------------------------
_kb_list = st.session_state.get("kb_list", [])
_current_kn = st.session_state.get("knowledge_name", "")
_files_count = 0
for _kb in _kb_list:
    if isinstance(_kb, dict) and _kb.get("knowledge_name") == _current_kn:
        try:
            _files_count = int(_kb.get("document_count") or 0)
        except (TypeError, ValueError):
            _files_count = 0
        break
_kb_count = len(_kb_list)
_total_files = 0
for _kb in _kb_list:
    if not isinstance(_kb, dict):
        continue
    try:
        _total_files += int(_kb.get("document_count") or 0)
    except (TypeError, ValueError):
        continue
_hero_title = html.escape(_current_kn or "多模态知识工作台")

st.markdown(f"""
    <section class="ks-hero" aria-label="工作区概览">
        <div class="ks-hero-copy">
            <div class="ks-hero-label">{icon("layers", 13)} 多模态知识库</div>
            <h1>{_hero_title}</h1>
            <p>把文档、图像、音视频与表格整理成可检索的知识网络，从一次提问走到原文与关系证据。</p>
            <div class="ks-hero-actions">
                <button type="button" class="ks-action primary" data-tab-target="文件上传">
                    {icon("upload", 14, "#ffffff")} 导入资源
                </button>
                <button type="button" class="ks-action" data-tab-target="知识检索与问答">
                    {icon("search", 14)} 检索测试
                </button>
            </div>
        </div>
        <div class="ks-hero-art" aria-hidden="true">
            <div class="ks-gridlines"></div>
            <div class="ks-orbit"></div>
            <div class="ks-orbit second"></div>
            <span class="ks-orbit-node one"></span>
            <span class="ks-orbit-node two"></span>
            <div class="ks-hero-core">
                <div class="ks-hero-core-inner">{icon("layers", 30)}</div>
            </div>
            <span class="ks-orbit-icon doc">{icon("file-text", 16)}</span>
            <span class="ks-orbit-icon img">{icon("image", 16)}</span>
            <span class="ks-orbit-icon aud">{icon("audio-lines", 16)}</span>
            <span class="ks-orbit-icon vid">{icon("video", 16)}</span>
        </div>
    </section>
    <section class="ks-metrics" aria-label="工作区统计">
        <div class="ks-metric">
            <span class="glyph">{icon("file-text", 16)}</span>
            <div><span class="ks-metric-label">文档总量</span><strong>{_total_files}</strong></div>
        </div>
        <div class="ks-metric">
            <span class="glyph">{icon("database", 16)}</span>
            <div><span class="ks-metric-label">知识库</span><strong>{_kb_count}</strong></div>
        </div>
        <div class="ks-metric">
            <span class="glyph">{icon("layers", 16)}</span>
            <div><span class="ks-metric-label">当前库文档</span><strong>{_files_count}</strong></div>
        </div>
        <div class="ks-metric">
            <span class="glyph ok">{icon("check-circle", 16)}</span>
            <div><span class="ks-metric-label">解析引擎</span><strong class="ok">在线</strong></div>
        </div>
    </section>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab_mineru = st.tabs(["文件上传", "知识检索与问答", "子图谱浏览", "图谱合并管理", "MinerU 解析记录"])
tab_upload, tab_query, tab_files, tab_manage = tab1, tab2, tab3, tab4


# 支持的文件扩展名（含压缩包）
SUPPORTED_EXTS = {
    "txt", "md", "docx", "pdf", "pptx", "xls", "xlsx", "csv",
    "jpg", "jpeg", "png",
    "mp4", "avi", "mov", "mkv", "flv", "wmv", "webm",
    "aac", "acc", "mp3", "wav",
    "zip", "tar", "gz", "tgz",
}


def _filter_supported_files(files):
    """过滤出受支持的文件，跳过隐藏文件和无扩展名文件。"""
    supported = []
    skipped = []
    for f in files:
        name = f.name
        base = name.rsplit("/", 1)[-1]
        if base.startswith("."):
            skipped.append(name)
            continue
        ext = base.rsplit(".", 1)[-1].lower() if "." in base else ""
        if ext in SUPPORTED_EXTS:
            supported.append(f)
        else:
            skipped.append(name)
    return supported, skipped


# pyvis 面向本地文件/Jupyter 生成模板，含相对路径资源引用（lib/bindings/utils.js 等）。
# 在 st.iframe 的 srcdoc 中相对 URL 会解析到应用源地址，Streamlit 对该路径返回自身
# index.html（HTTP 200），浏览器按 JS 解析即抛 "Unexpected identifier 'Streamlit'"
# SyntaxError；utils.js 仅服务 Jupyter 邻域高亮，与本页渲染逻辑无关，可安全移除。
_STRIP_PYVIS_RELATIVE_RE = re.compile(
    r"<script[^>]*\bsrc=[\"'](?:lib/|\.\./)[^\"']*[\"'][^>]*>\s*</script>"
)

# 节点数超过该阈值时使用预计算二维坐标，避免 vis.js 力导向收敛成团。
_GRAPH_STATIC_THRESHOLD = 120
# 节点数超过该阈值时进一步弱化边标签与细节，优先保证打开速度。
_GRAPH_BIG_THRESHOLD = 400
_GRAPH_RENDER_TIMEOUT = 60  # 图谱渲染超时（秒），超过后提示失败
_GRAPH_LAYOUT_SEED = 42
_GRAPH_LAYOUT_VERSION = 4


def _normalize_node_type(node_type) -> str:
    """兼容 str/list 等节点 type 表示，返回前端样式使用的主类型。"""
    if isinstance(node_type, (list, tuple, set)):
        values = [str(v) for v in node_type]
        for preferred in ("raw_text", "event", "entity"):
            if preferred in values:
                return preferred
        return values[0] if values else "entity"
    node_type = str(node_type or "entity")
    if "raw_text" in node_type:
        return "raw_text"
    if "event" in node_type:
        return "event"
    return node_type


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """将 #rrggbb 转为 rgba()，用于降低密集边的视觉权重。"""
    color = str(hex_color).lstrip("#")
    if len(color) != 6:
        return hex_color
    try:
        r, g, b = int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)
    except ValueError:
        return hex_color
    return f"rgba({r},{g},{b},{alpha})"


def _node_size(base_size: int, degree: int, node_type: str, static_layout: bool) -> int:
    """按连接度轻微放大核心节点，raw_text 节点保持克制。"""
    if node_type == "raw_text":
        return max(9, base_size - (2 if static_layout else 1))
    bonus_cap = 5 if static_layout else 10
    bonus_scale = 1.8 if static_layout else 3
    bonus = min(bonus_cap, int(math.log1p(max(degree, 0)) * bonus_scale))
    return max(10, base_size + bonus - (3 if static_layout else 0))


def _node_collision_radius(base_size: int, degree: int, node_type: str) -> float:
    """估算 vis 节点在 stable 布局中的占位半径，用于预先拉开坐标。"""
    size = _node_size(base_size, degree, node_type, True)
    if node_type == "raw_text":
        return max(42.0, size * 3.0)
    return max(36.0, size * 2.5)


def _stable_node_radii(nodes: list, degrees: dict) -> dict:
    radii = {}
    for node in nodes:
        attrs = node.get("attributes", {})
        node_type = _normalize_node_type(attrs.get("type", "entity"))
        style = _get_node_style(node_type)
        radii[node["name"]] = _node_collision_radius(
            style["size"], degrees.get(node["name"], 0), node_type
        )
    return radii


def _relax_static_overlaps(positions: dict, radii: dict, iterations: int = 80) -> dict:
    """对过近节点做确定性推开，降低关闭 physics 后的圆圈重叠。"""
    if len(positions) < 2:
        return positions

    names = sorted(positions)
    max_radius = max(radii.values(), default=42.0)
    cell_size = max(140.0, max_radius * 2 + 56.0)
    iteration_count = 80 if len(names) <= 300 else 45 if len(names) <= 700 else 28
    relaxed = {
        name: {"x": float(pos["x"]), "y": float(pos["y"])}
        for name, pos in positions.items()
    }
    for _ in range(min(iterations, iteration_count)):
        max_shift = 0.0
        deltas = {name: [0.0, 0.0] for name in names}

        grid = {}
        for name in names:
            pos = relaxed[name]
            cell = (int(math.floor(pos["x"] / cell_size)), int(math.floor(pos["y"] / cell_size)))
            grid.setdefault(cell, []).append(name)

        checked = set()
        for left_idx, left in enumerate(names):
            left_pos = relaxed[left]
            cx = int(math.floor(left_pos["x"] / cell_size))
            cy = int(math.floor(left_pos["y"] / cell_size))
            neighbors = []
            for gx in range(cx - 1, cx + 2):
                for gy in range(cy - 1, cy + 2):
                    neighbors.extend(grid.get((gx, gy), []))

            for right in neighbors:
                if left >= right:
                    continue
                pair = (left, right)
                if pair in checked:
                    continue
                checked.add(pair)
                right_pos = relaxed[right]
                dx = right_pos["x"] - left_pos["x"]
                dy = right_pos["y"] - left_pos["y"]
                dist = math.hypot(dx, dy)
                min_dist = radii.get(left, 42.0) + radii.get(right, 42.0) + 42.0
                if dist >= min_dist:
                    continue
                if dist < 0.001:
                    angle = ((left_idx + len(right)) % 360) * math.pi / 180
                    ux, uy = math.cos(angle), math.sin(angle)
                    dist = 1.0
                else:
                    ux, uy = dx / dist, dy / dist
                push = min((min_dist - dist) * 0.36, 120.0)
                deltas[left][0] -= ux * push
                deltas[left][1] -= uy * push
                deltas[right][0] += ux * push
                deltas[right][1] += uy * push
                max_shift = max(max_shift, push)

        for name in names:
            relaxed[name]["x"] += deltas[name][0]
            relaxed[name]["y"] += deltas[name][1]
        if max_shift < 0.5:
            break
    return relaxed


def _prepare_graph_layout(nodes: list, links: list, layout_mode: str = "stable") -> dict:
    """清理图谱数据，并为稳定拓扑生成更疏朗的二维坐标。"""
    import networkx as nx

    ordered_nodes = []
    seen = set()
    for node in nodes:
        name = str(node.get("name", "")).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        clean_node = dict(node)
        clean_node["name"] = name
        clean_node["attributes"] = dict(node.get("attributes", {}) or {})
        ordered_nodes.append(clean_node)

    node_names = {node["name"] for node in ordered_nodes}
    clean_links = []
    for link in links:
        source = str(link.get("source", "")).strip()
        target = str(link.get("target", "")).strip()
        if not source or not target or source not in node_names or target not in node_names:
            continue
        clean_link = dict(link)
        clean_link["source"] = source
        clean_link["target"] = target
        clean_links.append(clean_link)

    graph = nx.Graph()
    graph.add_nodes_from(node_names)
    graph.add_edges_from((link["source"], link["target"]) for link in clean_links)
    degrees = dict(graph.degree())
    static_layout = layout_mode == "stable" or (layout_mode == "auto" and len(ordered_nodes) > _GRAPH_STATIC_THRESHOLD)
    positions = {}

    if static_layout and ordered_nodes:
        components = sorted(nx.connected_components(graph), key=len, reverse=True)
        singleton_nodes = sorted(next(iter(component)) for component in components if len(component) == 1)
        dense_components = [component for component in components if len(component) > 1]
        layout_blocks = []

        for idx, component in enumerate(dense_components):
            subgraph = graph.subgraph(component)
            comp_size = len(component)

            if comp_size <= 5:
                radius = 420 + 100 * comp_size
                local_pos = nx.circular_layout(subgraph, scale=radius)
            else:
                radius = max(1100, min(7600, 250 * math.sqrt(comp_size)))
                local_pos = nx.spring_layout(
                    subgraph,
                    seed=_GRAPH_LAYOUT_SEED + idx,
                    scale=radius,
                    k=max(0.58, 4.2 / math.sqrt(comp_size)),
                    iterations=260 if comp_size <= 300 else 180,
                    weight=None,
                    center=(0.0, 0.0),
                )

            xs = [float(pos[0]) for pos in local_pos.values()]
            ys = [float(pos[1]) for pos in local_pos.values()]
            width = max(1500, max(xs) - min(xs) + 1200)
            height = max(1100, max(ys) - min(ys) + 950)
            layout_blocks.append({"pos": local_pos, "width": width, "height": height})

        if singleton_nodes:
            spacing = 520
            cols = max(1, math.ceil(math.sqrt(len(singleton_nodes))))
            singleton_rows = math.ceil(len(singleton_nodes) / cols)
            local_pos = {}
            for idx, name in enumerate(singleton_nodes):
                row, col = divmod(idx, cols)
                local_pos[name] = (
                    (col - (cols - 1) / 2) * spacing,
                    (row - (singleton_rows - 1) / 2) * spacing,
                )
            layout_blocks.append({
                "pos": local_pos,
                "width": max(1200, cols * spacing + 800),
                "height": max(900, singleton_rows * spacing + 700),
            })

        if layout_blocks:
            block_gap = 1200
            max_row_width = max(4200, math.sqrt(len(ordered_nodes)) * 1250)
            cursor_x = 0.0
            cursor_y = 0.0
            row_height = 0.0
            row_blocks = []
            rows = []
            for block in layout_blocks:
                if row_blocks and cursor_x + block["width"] > max_row_width:
                    rows.append((row_blocks, max(0.0, cursor_x - block_gap), row_height))
                    row_blocks = []
                    cursor_x = 0.0
                    cursor_y += row_height + block_gap
                    row_height = 0.0
                row_blocks.append((block, cursor_x, cursor_y))
                cursor_x += block["width"] + block_gap
                row_height = max(row_height, block["height"])
            if row_blocks:
                rows.append((row_blocks, max(0.0, cursor_x - block_gap), row_height))

            total_height = max(
                (blocks[0][2] + row_height for blocks, _row_width, row_height in rows if blocks),
                default=0.0,
            )

            for blocks, row_width, _row_height in rows:
                row_offset_x = -row_width / 2
                for block, x0, y0 in blocks:
                    block_center_x = row_offset_x + x0 + block["width"] / 2
                    block_center_y = y0 - total_height / 2 + block["height"] / 2
                    for name, (x, y) in block["pos"].items():
                        positions[name] = {
                            "x": float(x + block_center_x),
                            "y": float(y + block_center_y),
                        }
            positions = _relax_static_overlaps(positions, _stable_node_radii(ordered_nodes, degrees))

    return {
        "nodes": ordered_nodes,
        "links": clean_links,
        "degrees": degrees,
        "positions": positions,
        "static": static_layout,
    }


def _filter_graph_data(nodes: list, links: list, visible_types: set) -> tuple:
    """按节点类型过滤图谱，移除端点不可见的边。"""
    filtered_nodes = []
    visible_names = set()
    for node in nodes:
        attrs = node.get("attributes", {})
        node_type = _normalize_node_type(attrs.get("type", "entity"))
        if node_type not in visible_types:
            continue
        name = str(node.get("name", "")).strip()
        if not name:
            continue
        filtered_nodes.append(node)
        visible_names.add(name)

    filtered_links = [
        link for link in links
        if str(link.get("source", "")).strip() in visible_names
        and str(link.get("target", "")).strip() in visible_names
    ]
    return filtered_nodes, filtered_links


def _graph_type_options(nodes: list) -> list:
    """返回当前图谱实际包含的节点类型，按业务优先级排序。"""
    types = {
        _normalize_node_type(node.get("attributes", {}).get("type", "entity"))
        for node in nodes
    }
    preferred = ["entity", "event", "raw_text"]
    ordered = [node_type for node_type in preferred if node_type in types]
    ordered.extend(sorted(types - set(preferred)))
    return ordered


def _graph_type_label(node_type: str) -> str:
    label_map = {"entity": "实体", "event": "事件", "raw_text": "文本块"}
    return label_map.get(node_type, node_type)


def _inject_graph_focus_script(html: str, focus_query: str) -> str:
    """注入节点搜索聚焦脚本，命中后选中并居中第一个节点。"""
    query = str(focus_query or "").strip()
    if not query:
        return html
    script = f"""
    <script type="text/javascript">
    (function() {{
        var query = {json.dumps(query, ensure_ascii=False)}.toLowerCase();
        function focusMatchedNode() {{
            if (!window.network || !window.nodes || !query) {{
                return;
            }}
            var allNodes = window.nodes.get();
            var matched = allNodes.filter(function(node) {{
                var idText = String(node.id || "").toLowerCase();
                var labelText = String(node.label || "").toLowerCase();
                return idText.indexOf(query) !== -1 || labelText.indexOf(query) !== -1;
            }});
            if (!matched.length) {{
                return;
            }}
            var selectedIds = matched.slice(0, 20).map(function(node) {{ return node.id; }});
            window.network.selectNodes(selectedIds);
            window.network.focus(matched[0].id, {{
                scale: 1.55,
                animation: {{ duration: 650, easingFunction: "easeInOutQuad" }}
            }});
        }}
        if (document.readyState === "loading") {{
            document.addEventListener("DOMContentLoaded", function() {{ setTimeout(focusMatchedNode, 250); }});
        }} else {{
            setTimeout(focusMatchedNode, 250);
        }}
    }})();
    </script>
    """
    return html.replace("</body>", f"{script}</body>") if "</body>" in html else html + script


def _inject_graph_canvas_css(html: str, graph_bg: str) -> str:
    """压掉 pyvis iframe 默认白边，并让 iframe 背景与画布一致。"""
    style = f"""
    <style type="text/css">
        html, body {{
            margin: 0 !important;
            padding: 0 !important;
            width: 100% !important;
            height: 100% !important;
            overflow: hidden !important;
            background: {graph_bg} !important;
        }}
        #mynetwork {{
            margin: 0 !important;
            padding: 0 !important;
            border: 0 !important;
            background: {graph_bg} !important;
            box-sizing: border-box !important;
        }}
        #mynetwork canvas {{
            display: block !important;
            background: {graph_bg} !important;
        }}
    </style>
    """
    return html.replace("</head>", f"{style}</head>") if "</head>" in html else style + html


def _is_focus_match(name: str, label: str, focus_query: str) -> bool:
    query = str(focus_query or "").strip().lower()
    if not query:
        return False
    return query in str(name).lower() or query in str(label).lower()


def _build_graph_html(nodes: list, links: list, height: str, is_dark: bool,
                      focus_query: str = "", layout_mode: str = "stable") -> tuple:
    """生成 pyvis 图谱 HTML（纯计算，供后台线程调用）。

    Returns:
        (html, iframe_h)：html 为去除相对资源引用后的完整 iframe 内容；
        iframe_h 为画布高度 + 图例边距。
    """
    from pyvis.network import Network as PyvisNetwork

    graph_bg = "#100e18" if is_dark else THEME["graph_bg"]
    graph_font = "#eef0f8" if is_dark else THEME["graph_font"]
    net = PyvisNetwork(height=height, width="100%", directed=True,
                       bgcolor=graph_bg, font_color=graph_font)
    layout_data = _prepare_graph_layout(nodes, links, layout_mode)
    render_nodes = layout_data["nodes"]
    render_links = layout_data["links"]
    degrees = layout_data["degrees"]
    positions = layout_data["positions"]
    static_layout = layout_data["static"]
    big = len(render_nodes) > _GRAPH_BIG_THRESHOLD
    hide_edge_labels = static_layout or big
    focus_query = str(focus_query or "").strip()
    matched_names = set()
    opts = {
        "interaction": {
            "tooltipDelay": 180,
            "hover": True,
            "navigationButtons": True,
            "keyboard": True,
        },
        "layout": {"improvedLayout": not static_layout},
        "nodes": {"font": {"size": 13, "face": "arial", "strokeWidth": 2}},
        "edges": {
            "arrows": {"to": {"enabled": True, "scaleFactor": 0.45}},
            "smooth": {"enabled": not static_layout, "type": "dynamic"},
            "font": {"size": 0 if hide_edge_labels else 10, "align": "middle"},
            "width": 0.7 if hide_edge_labels else 1.0,
        },
    }
    if static_layout:
        opts["physics"] = {"enabled": False}
    else:
        opts["physics"] = {
            "enabled": True,
            "solver": "forceAtlas2Based",
            "forceAtlas2Based": {
                "gravitationalConstant": -95,
                "centralGravity": 0.006,
                "springLength": 190,
                "springConstant": 0.035,
                "damping": 0.42,
                "avoidOverlap": 0.75,
            },
            "stabilization": {"enabled": True, "iterations": 220, "fit": True},
        }
    net.set_options(json.dumps(opts))

    for node in render_nodes:
        attrs = node.get("attributes", {})
        node_type = _normalize_node_type(attrs.get("type", "entity"))
        style = _get_node_style(node_type)
        full_name = node["name"]

        # raw_text 节点特殊处理：label 显示"文本块"前缀
        if node_type == "raw_text":
            label = "文本块: " + _truncate_label(full_name, 4 if static_layout else 5)
        else:
            label = _truncate_label(full_name, 8 if big else 10)

        focus_match = _is_focus_match(full_name, label, focus_query)
        if focus_match:
            matched_names.add(full_name)
        node_color = {
            "border": style["border"],
            "background": style["background"],
            "highlight": {"background": style["background"], "border": style["border"]},
        }
        border_width = 1
        font_color = graph_font
        size = _node_size(style["size"], degrees.get(full_name, 0), node_type, static_layout)
        if focus_query:
            if focus_match:
                node_color = {
                    "border": "#fde047",
                    "background": "#fbbf24",
                    "highlight": {"background": "#fbbf24", "border": "#fde047"},
                }
                border_width = 6
                font_color = "#111827"
                size = max(size + 16, 32)
            else:
                node_color = {
                    "border": _hex_to_rgba(style["border"], 0.65),
                    "background": _hex_to_rgba(style["background"], 0.55),
                    "highlight": {"background": style["background"], "border": style["border"]},
                }
                font_color = _hex_to_rgba(graph_font, 0.72)
                size = max(8, int(size * 0.86))

        tooltip = _format_tooltip(full_name, attrs)
        node_options = {}
        if static_layout and full_name in positions:
            node_options.update({
                "x": positions[full_name]["x"],
                "y": positions[full_name]["y"],
                "physics": False,
                "fixed": {"x": True, "y": True},
            })
        net.add_node(
            full_name,
            label=label,
            color=node_color,
            shape=style["shape"],
            size=size,
            title=tooltip,
            borderWidth=border_width,
            font={"color": font_color, "size": 15 if focus_match else 13, "face": "arial", "strokeWidth": 2},
            **node_options,
        )

    for link in render_links:
        relation = link.get("relation", "")
        category = _classify_relation(relation)
        edge_color = GRAPH_THEME["edge_colors"][category]
        label = "" if hide_edge_labels else _truncate_label(relation, 6)
        tooltip = f"关系: {relation}\n分类: {category}"
        focus_edge = bool(focus_query and (link["source"] in matched_names or link["target"] in matched_names))
        faded_edge = bool(focus_query and not focus_edge)
        net.add_edge(
            link["source"], link["target"],
            label=label,
            color={
                "color": _hex_to_rgba(edge_color, 0.3 if faded_edge else 1.0 if focus_edge else 0.65 if hide_edge_labels else 0.9),
                "highlight": edge_color,
                "hover": edge_color,
            },
            width=3.0 if focus_edge else 0.55 if faded_edge else 1.2,
            title=tooltip,
        )

    html = net.generate_html(notebook=False)
    # 移除 pyvis 相对路径资源引用（lib/bindings/utils.js 等），
    # 避免 iframe 内请求落到应用源地址、加载到 Streamlit index.html 抛 JS 解析错误
    html = _STRIP_PYVIS_RELATIVE_RE.sub("", html)
    html = _inject_graph_canvas_css(html, graph_bg)
    html = _inject_graph_focus_script(html, focus_query)
    # iframe 高度随 pyvis 画布高度自适应（px 数值 + 容纳图例与边距）
    iframe_h = int(re.sub(r"[^0-9]", "", height) or "650") + 70
    return html, iframe_h


def _render_graph(nodes: list, links: list, key_suffix: str = "", height: str = "650px"):
    """使用 pyvis 渲染交互式知识图谱。

    优化点：
    - 节点按 type 属性区分颜色与形状（entity/event/raw_text）
    - 边按 relation 语义分类着色
    - 节点/边 label 超长截断，完整信息在 tooltip 展示
    - 图谱下方渲染图例
    - height 可指定画布高度，用于按场景放大显示框尺寸
    - 图谱 HTML 按「数据 + 主题 + 高度」签名缓存：数据未变化时复用上一轮生成的
      HTML，srcdoc 字符串一致 → 浏览器不重载 iframe（vis 物理引擎不重启），
      修复任何无关交互触发整页 rerun 导致图谱 iframe 反复重载的点击/切换卡顿
    - 异步渲染：HTML 生成放到后台线程，页面立即给出「正在渲染图谱中...」反馈，
      完成后自动 rerun 显示；中大图自动切换稳定二维布局，避免力导向聚成团
    """
    try:
        from pyvis.network import Network as PyvisNetwork  # noqa: F401 提前校验依赖
    except ImportError:
        st.error("缺少 pyvis 依赖，请运行：pip install pyvis")
        return

    # 画布配色随主题切换（与骨架主题色板一致）
    is_dark = st.session_state.get("theme_mode", "dark") == "dark"
    control_key = hashlib.md5(str(key_suffix).encode("utf-8")).hexdigest()[:12]
    type_options = _graph_type_options(nodes)
    default_types = type_options

    col_filter, col_layout, col_search = st.columns([2, 2, 3])
    with col_filter:
        selected_types = st.multiselect(
            "节点类型",
            options=type_options,
            default=default_types,
            format_func=_graph_type_label,
            key=f"graph_types_{control_key}",
        )
    with col_layout:
        layout_mode = st.selectbox(
            "布局模式",
            options=["stable", "dynamic"],
            index=1,
            format_func=lambda value: {
                "stable": "稳定拓扑",
                "dynamic": "动态力导向",
            }[value],
            key=f"graph_layout_{control_key}",
        )
    with col_search:
        focus_query = st.text_input(
            "节点搜索",
            placeholder="输入实体名称后自动聚焦",
            key=f"graph_search_{control_key}",
        )

    visible_types = set(selected_types)
    if not visible_types:
        st.info("请选择至少一种节点类型。")
        return

    visible_nodes, visible_links = _filter_graph_data(nodes, links, visible_types)
    if not visible_nodes:
        st.info("当前筛选条件下暂无可展示节点。")
        return
    if len(visible_nodes) != len(nodes) or len(visible_links) != len(links):
        st.caption(f"当前显示: {len(visible_nodes)} / {len(nodes)} 节点，"
                   f"{len(visible_links)} / {len(links)} 边")

    # —— 内容签名：节点/边数据、主题、画布高度任一变化才重新生成 HTML ——
    _sig = hashlib.md5(
        json.dumps({
            "n": visible_nodes,
            "l": visible_links,
            "dark": is_dark,
            "h": height,
            "layout_v": _GRAPH_LAYOUT_VERSION,
            "focus": focus_query.strip(),
            "layout_mode": layout_mode,
        },
                   ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    _cache_key = f"_graph_html_{key_suffix}"
    _cached = st.session_state.get(_cache_key)
    if _cached and _cached.get("sig") == _sig:
        html = _cached["html"]
        _iframe_h = _cached["iframe_h"]
    else:
        # 未命中缓存：后台线程生成 HTML，主线程给出渲染反馈并轮询
        _job_key = f"_graph_job_{key_suffix}"
        job = st.session_state.get(_job_key)
        if not job or job.get("sig") != _sig:
            # 启动后台渲染线程（线程只写普通 dict，主线程再写入 session_state，避免跨线程访问）
            job = {"sig": _sig, "done": False, "result": None, "error": None, "start": time.time()}
            st.session_state[_job_key] = job

            def _gen():
                try:
                    html, iframe_h = _build_graph_html(
                        visible_nodes, visible_links, height, is_dark, focus_query, layout_mode
                    )
                    job["result"] = {"html": html, "iframe_h": iframe_h}
                except Exception as e:
                    job["error"] = str(e)
                finally:
                    job["done"] = True

            threading.Thread(target=_gen, daemon=True).start()

        if job.get("done") and job.get("result"):
            # 渲染完成：缓存结果并展示
            st.session_state[_cache_key] = {"sig": _sig, **job["result"]}
            html = job["result"]["html"]
            _iframe_h = job["result"]["iframe_h"]
        elif job.get("error"):
            st.error(f"图谱渲染失败：{job['error']}")
            return
        elif time.time() - job.get("start", time.time()) > _GRAPH_RENDER_TIMEOUT:
            st.error(f"图谱渲染超时（{_GRAPH_RENDER_TIMEOUT}s），请刷新页面重试")
            return
        else:
            # 仍在渲染：给出反馈并稍后重试（st.rerun 中断脚本，下一帧再查）
            big_hint = "（节点数较多，已切换稳定二维布局，即将显示）" if len(visible_nodes) > _GRAPH_STATIC_THRESHOLD else ""
            st.info(f"⏳ 正在渲染图谱中（{len(visible_nodes)} 节点 / {len(visible_links)} 边）{big_hint}，请稍候...")
            time.sleep(1.0)
            st.rerun()

    st.iframe(html, height=_iframe_h)

    # 渲染图例
    st.markdown(_build_graph_legend(), unsafe_allow_html=True)


# ===================== Tab 1: 文件上传 =====================


def _do_upload_auto(files_to_upload, knowledge_name: str,
                    force_reprocess_set: Optional[set] = None):
    """批量上传并直接抽取入库（文件数 >5 时使用，不展示切分片段预览）。

    调用 /upload_file?ingest_mode=auto，后端一次性完成 解析→抽取→入库→建图。
    完成后以消息形式反馈结果并清理缓存。
    """
    force_reprocess_set = force_reprocess_set or set()

    total = len(files_to_upload)
    total_size_mb = sum(f.size for f in files_to_upload) / 1024 / 1024
    progress_bar = st.progress(0.05, text=f"准备上传 {total} 个文件（共 {total_size_mb:.2f} MB）...")
    status_container = st.status("批量上传入库任务进行中...", expanded=True)
    time.sleep(0.2)

    files_payload = [("files", (f.name, f.getvalue())) for f in files_to_upload]
    params = {"knowledge_name": knowledge_name, "ingest_mode": "auto"}
    if force_reprocess_set:
        params["force_reprocess"] = ",".join(sorted(force_reprocess_set))
    progress_id = _new_progress_id("upload_auto")
    params["progress_id"] = progress_id

    upload_url = f"{api_base()}/upload_file"
    upload_result = {"resp": None, "error": None}

    def _do_upload_post():
        # 连接类失败自动重试（VPN/网络瞬时中断），避免一次掉线导致整批上传失败
        upload_result["resp"], upload_result["error"] = _post_with_retry(
            upload_url, files=files_payload, params=params, timeout=UPLOAD_TIMEOUT,
        )

    t = threading.Thread(target=_do_upload_post, daemon=True)
    t.start()

    progress_stages = [
        (0.2, "正在上传文件到服务器..."),
        (0.4, "正在多模态解析与切分文档..."),
        (0.6, "正在抽取实体关系并构建知识图谱..."),
        (0.8, "即将完成，请稍候..."),
    ]
    # 等待线程结束，期间每 20s 发送保活请求防止 VPN 空闲掉线
    _wait_thread_with_progress(t, progress_id, progress_bar, status_container, progress_stages)

    if upload_result["error"]:
        st.error(f"上传失败：{upload_result['error']}\n\n"
                 "已自动重试，若仍失败通常是网络/VPN 连接中断。请检查 VPN 连接后重新上传；"
                 "已上传到服务器的文件会自动复用，不会重复写入。")
        progress_bar.empty()
        _delete_task_progress(progress_id)
        status_container.update(label="上传入库失败", state="error")
        return
    resp = upload_result.get("resp")

    if resp is not None and resp.status_code < 300:
        status, msg, _details, _remaining, _running = _summarize_confirm_response(resp, None)
        st.session_state["_ingest_result_msg"] = ("success" if status == "complete" else status, msg)
    else:
        err_msg = "连接失败"
        if resp is not None:
            try:
                resp_json = resp.json()
                err_msg = resp_json.get("error_info") or resp_json.get("error") or resp.text
            except (ValueError, AttributeError):
                err_msg = resp.text
        st.session_state["_ingest_result_msg"] = (
            "error", f"批量入库失败 (HTTP {resp.status_code if resp else 'N/A'}): {err_msg}"
        )

    progress_bar.progress(1.0, text="批量入库任务结束")
    try:
        status_container.update(label="批量入库任务结束", state="complete")
    except Exception:
        pass
    time.sleep(0.3)
    progress_bar.empty()
    _delete_task_progress(progress_id)

    # 清理两阶段状态 + 失效缓存，使侧边栏文档数与「子图谱浏览」下拉框立即更新
    st.session_state.pop("_pending_task_id", None)
    st.session_state.pop("_pending_task_files", None)
    st.session_state.pop("_pending_skipped", None)
    st.session_state["kb_list"] = []
    for _k in list(st.session_state.keys()):
        if (_k.startswith("_files_cache__") or _k.startswith("_chunks_")
                or _k.startswith("_subgraph_") or _k.startswith("_graph_html_")):
            st.session_state.pop(_k, None)
    st.rerun()


def _do_upload_parse(files_to_upload, knowledge_name: str,
                     force_reprocess_set: Optional[set] = None):
    """两阶段流水线·阶段1：启动后台解析会话，文件解析完成后可逐个确认入库。"""
    force_reprocess_set = force_reprocess_set or set()

    total = len(files_to_upload)
    total_size_mb = sum(f.size for f in files_to_upload) / 1024 / 1024
    progress_bar = st.progress(0.05, text=f"正在启动解析任务：{total} 个文件（{total_size_mb:.2f} MB）...")
    status_container = st.status("正在上传并创建解析会话...", expanded=True)
    time.sleep(0.2)

    files_payload = [("files", (f.name, f.getvalue())) for f in files_to_upload]
    params = {"knowledge_name": knowledge_name}
    if force_reprocess_set:
        params["force_reprocess"] = ",".join(sorted(force_reprocess_set))
    progress_id = _new_progress_id("upload_session")
    params["progress_id"] = progress_id

    resp, error = _post_with_retry(
        f"{api_base()}/upload_file_session",
        files=files_payload,
        params=params,
        timeout=UPLOAD_TIMEOUT,
    )
    if error:
        st.error(f"上传失败：{error}\n\n"
                 "已自动重试，若仍失败通常是网络/VPN 连接中断。请检查 VPN 连接后重新上传；"
                 "已上传到服务器的文件会自动复用，不会重复写入。")
        progress_bar.empty()
        _delete_task_progress(progress_id)
        status_container.update(label="上传解析失败", state="error")
        return None, None, error

    if resp is None or resp.status_code >= 300:
        err_msg = "连接失败"
        if resp is not None:
            try:
                resp_json = resp.json()
                err_msg = resp_json.get("error_info") or resp_json.get("error") or resp.text
            except (ValueError, AttributeError):
                err_msg = resp.text
        progress_bar.empty()
        _delete_task_progress(progress_id)
        status_container.update(label="上传解析失败", state="error")
        return None, None, f"上传解析失败 (HTTP {resp.status_code if resp else 'N/A'}): {err_msg}"

    try:
        data = resp.json()
    except ValueError:
        progress_bar.empty()
        _delete_task_progress(progress_id)
        status_container.update(label="上传解析失败", state="error")
        return None, None, f"响应解析失败：{resp.text[:200]}"

    task_id = data.get("task_id")
    if not task_id:
        progress_bar.empty()
        _delete_task_progress(progress_id)
        status_container.update(label="创建解析任务失败", state="error")
        return None, None, f"响应缺少 task_id：{resp.text[:200]}"

    st.session_state["_pending_progress_id"] = progress_id
    st.session_state["_pending_task_status"] = "running"
    _set_pending_task_in_url(task_id)
    progress_bar.progress(0.2, text="解析任务已启动，文件完成后会自动出现在下方")
    status_container.update(label="解析任务已启动", state="complete")
    time.sleep(0.3)
    return task_id, [], None


def _get_pending_ingest(task_id: str) -> Optional[dict]:
    """轮询后台解析会话，返回已解析可确认入库的文件。"""
    try:
        resp = get_session().get(f"{api_base()}/pending_ingest/{task_id}", timeout=3)
        if resp.encoding is None or resp.encoding.lower() == "iso-8859-1":
            resp.encoding = "utf-8"
        if resp.status_code < 300:
            return resp.json()
        if resp.status_code == 404:
            return {"_not_found": True}
    except Exception:
        return None
    return None


def _clear_ingest_tracking_state() -> None:
    """清理第二阶段入库跟踪状态。"""
    st.session_state.pop("_submitted_ingest_files", None)
    st.session_state.pop("_hidden_pending_ingest_files", None)
    st.session_state.pop("_ingest_progress_records", None)
    st.session_state.pop("_active_ingest_jobs", None)


def _clear_pending_task_state(clear_files: bool = True, clear_ingest_tracking: bool = False) -> None:
    """清理前端 pending 解析任务状态；不影响已经提交的入库任务进度。"""
    st.session_state.pop("_pending_task_id", None)
    if clear_files:
        st.session_state.pop("_pending_task_files", None)
    st.session_state.pop("_pending_skipped", None)
    st.session_state.pop("_pending_progress_id", None)
    st.session_state.pop("_pending_task_status", None)
    if clear_ingest_tracking:
        _clear_ingest_tracking_state()
    _clear_pending_task_from_url()


def _remove_pending_file(fname: str, keep_task: bool = False):
    """从前端待处理列表中移除已确认/已取消的文件；列表清空则清理两阶段状态。"""
    files = st.session_state.get("_pending_task_files", [])
    files = [f for f in files if f.get("filename") != fname]
    st.session_state["_pending_task_files"] = files
    if not files and not keep_task:
        _clear_pending_task_state(clear_files=True)


def _finish_ingest_cleanup():
    """全部文件处理完毕：清理两阶段状态 + 失效缓存，使侧边栏文档数与下拉框立即更新。"""
    _clear_pending_task_state(clear_files=True, clear_ingest_tracking=True)
    st.session_state["kb_list"] = []
    for _k in list(st.session_state.keys()):
        if (_k.startswith("_files_cache__") or _k.startswith("_chunks_")
                or _k.startswith("_subgraph_") or _k.startswith("_graph_html_")):
            st.session_state.pop(_k, None)


def _render_parse_preview(files_info, skipped_files=None, task_id=None):
    """渲染切分片段预览（未入库）：默认折叠，用户按需展开查看具体片段。

    每个文件下方提供独立的「确认入库」/「取消入库」按钮（task_id 非空时），
    可单独处理单个文件；其余文件继续保留待处理。
    """
    skipped_files = skipped_files or []
    files_info = _filter_unsubmitted_pending_files(files_info)
    st.markdown(f'#### {icon("file-text", 16, THEME["primary"])} 切分片段预览（未入库）',
                unsafe_allow_html=True)
    st.caption("以下为文档切分后的原始片段（尚未抽取实体、尚未入库）。"
               "勾选需要入库的文件后点击下方按钮；处理完的文件将从列表中移除。")
    choices = {}
    occurrences = {}

    # 先展示被跳过的重复文件
    for fname in skipped_files:
        st.info(f"`{fname}`：已跳过（服务器已存在相同文件，未勾选重新处理）")

    for f in files_info:
        fname = f.get("filename", "")
        if f.get("error_info"):
            st.error(f"`{fname}`：{f['error_info']}")
            continue
        if f.get("skipped"):
            st.info(f"`{fname}`：{f.get('info', '文件已在知识库中存在，已跳过')}")
            continue
        fallback_reason = str(f.get("multimodal_fallback") or "").strip()
        if fallback_reason:
            st.warning(f"`{fname}`：多模态解析已降级为普通解析（{fallback_reason}）。")
        if task_id:
            occurrence = occurrences.get(fname, 0)
            occurrences[fname] = occurrence + 1
            file_key = f"{task_id}_{occurrence}_{fname}"
            checkbox_key = f"pending_select_{file_key}"
            st.checkbox(
                "入库",
                value=True,
                key=checkbox_key,
                help="勾选后点击下方“入库选中文件”。",
            )
            choices[checkbox_key] = fname
        chunks = f.get("chunks", [])
        with st.expander(f"{fname}（{len(chunks)} 个片段）", expanded=False):
            if not chunks:
                st.warning("该文件未产生有效切分片段")
            else:
                for i, ch in enumerate(chunks, start=1):
                    with st.expander(f"片段 {i}", expanded=False):
                        st.write(ch.get("page_content", ""))
                        if ch.get("metadata"):
                            st.caption("metadata")
                            st.json(ch.get("metadata"))
            # 同名文件使用各自的序号，其他文件的到达或移除不会改变控件标识。
            if task_id:
                _c1, _c2 = st.columns([1, 1])
                with _c2:
                    if st.button("取消入库", use_container_width=True,
                                 key=f"cancel_{file_key}"):
                        _do_cancel_single(task_id, fname)
    return choices


def _do_confirm_single(task_id: str, fname: str):
    """确认单个文件入库（逐文件场景）：只入库指定文件，其余文件保留待处理。"""
    progress_bar = st.progress(0.1, text=f"正在入库「{fname}」（抽取实体关系 + 构建图谱）...")
    status_container = st.status(f"入库任务进行中：{fname}", expanded=False)
    time.sleep(0.2)

    result = {"resp": None, "error": None}
    progress_id = _new_progress_id("confirm_single")

    def _do_post():
        # 连接类失败自动重试（VPN/网络瞬时中断）
        result["resp"], result["error"] = _post_with_retry(
            f"{api_base()}/confirm_ingest",
            json={"task_id": task_id, "file_names": [fname]},
            params={"progress_id": progress_id},
            timeout=UPLOAD_TIMEOUT,
        )

    t = threading.Thread(target=_do_post, daemon=True)
    t.start()

    progress_stages = [
        (0.25, f"正在抽取「{fname}」的实体与关系..."),
        (0.5, f"正在构建「{fname}」子知识图谱..."),
        (0.75, "正在合并图谱与构建向量索引..."),
    ]
    # 等待线程结束，期间每 20s 发送保活请求防止 VPN 空闲掉线
    _wait_thread_with_progress(t, progress_id, progress_bar, status_container, progress_stages)

    if result["error"]:
        st.error(f"「{fname}」入库失败：{result['error']}\n\n"
                 "已自动重试，若仍失败通常是网络/VPN 连接中断，请检查 VPN 连接后重试。")
        progress_bar.empty()
        _delete_task_progress(progress_id)
        status_container.update(label="入库失败", state="error")
        return
    resp = result.get("resp")

    remaining = []
    task_running = False
    if resp is not None and resp.status_code < 300:
        status, msg, _details, remaining, task_running = _summarize_confirm_response(resp, None)
        st.session_state["_ingest_result_msg"] = ("success" if status == "complete" else status, msg)
    else:
        err_msg = "连接失败"
        if resp is not None:
            try:
                resp_json = resp.json()
                err_msg = resp_json.get("error") or resp_json.get("error_info") or resp.text
            except (ValueError, AttributeError):
                err_msg = resp.text
        st.session_state["_ingest_result_msg"] = (
            "error", f"「{fname}」入库失败 (HTTP {resp.status_code if resp else 'N/A'}): {err_msg}"
        )

    try:
        progress_bar.progress(1.0, text=f"「{fname}」入库任务结束")
        status_container.update(label=f"「{fname}」入库任务结束", state="complete")
        time.sleep(0.3)
        progress_bar.empty()
        _delete_task_progress(progress_id)
    except Exception:
        pass

    # 从前端列表移除已处理文件；后端任务全部处理完则清理状态与缓存
    _remove_pending_file(fname, keep_task=task_running)
    if not remaining and not task_running:
        _finish_ingest_cleanup()
    st.rerun()


def _do_cancel_single(task_id: str, fname: str):
    """取消单个文件入库（逐文件场景）：只丢弃指定文件，其余文件保留可继续确认。"""
    try:
        resp = request("POST", "/cancel_ingest",
                       json={"task_id": task_id, "file_names": [fname]}, timeout=30)
        if resp is None or resp.status_code >= 300:
            err = resp.text[:200] if resp is not None else "请求失败"
            st.session_state["_ingest_result_msg"] = ("error", f"「{fname}」取消失败：{err}")
        else:
            data = resp.json()
            remaining = data.get("remaining_files", [])
            task_running = data.get("task_status") == "running"
            st.session_state["_ingest_result_msg"] = (
                "info",
                f"「{fname}」已取消入库（未抽取、未入库）。其余文件可继续确认；"
                "若需重新处理可在左侧「文档切分」面板重新配置参数后重新上传。",
            )
            _remove_pending_file(fname, keep_task=task_running)
            if not remaining and not task_running:
                _finish_ingest_cleanup()
    except Exception as e:
        st.session_state["_ingest_result_msg"] = ("error", f"「{fname}」取消失败：{e}")
    st.rerun()


def _do_confirm_ingest(task_id: str, choices: dict) -> None:
    """点击时读取上一帧显示的复选框，后续轮询新增的文件留待下一次确认。"""
    if task_id != st.session_state.get("_pending_task_id"):
        return
    submitted = _get_submitted_ingest_file_names()
    selected_files = list(dict.fromkeys(
        name for key, name in choices.items()
        if st.session_state.get(key) and _normalize_pending_file_name(name) not in submitted
    ))
    if not selected_files:
        return
    _mark_pending_files_submitted(selected_files)
    st.session_state["_pending_task_files"] = _filter_unsubmitted_pending_files(
        st.session_state.get("_pending_task_files", [])
    )
    _start_confirm_ingest_job(task_id, selected_files)


def _do_cancel_ingest(task_id: str):
    """取消入库：丢弃后端暂存的解析结果（未抽取未入库），原始文件保留可重新上传。"""
    try:
        resp = request("POST", "/cancel_ingest", json={"task_id": task_id}, timeout=30)
        if resp is None or resp.status_code >= 300:
            err = resp.text[:200] if resp is not None else "请求失败"
            st.session_state["_ingest_result_msg"] = ("error", f"取消失败：{err}")
        else:
            st.session_state["_ingest_result_msg"] = (
                "info",
                "已取消入库（未抽取、未入库）。原始文件已保留在服务器，"
                "可在左侧「文档切分」面板重新配置切分参数后重新上传解析。",
            )
    except Exception as e:
        st.session_state["_ingest_result_msg"] = ("error", f"取消失败：{e}")
    _clear_pending_task_state(clear_files=True)
    st.rerun()


def _upload_poll_interval() -> Optional[int]:
    if st.session_state.get("_pending_task_id") and st.session_state.get("_pending_task_status") == "running":
        return 2
    return 4 if _get_active_ingest_jobs() else None


def _render_upload_task(poll_interval: Optional[int]) -> None:
    """定时刷新任务进度与待确认的文件，其他页面控件保持稳定。"""
    _render_active_ingest_jobs()
    if st.session_state.get("_pending_task_id"):
        _task_id = st.session_state["_pending_task_id"]
        _pending_data = _get_pending_ingest(_task_id)
        if _pending_data and _pending_data.get("_not_found"):
            if _filter_unsubmitted_pending_files(st.session_state.get("_pending_task_files", [])):
                st.session_state.setdefault("_ingest_result_msg", (
                    "warning", "待入库任务已失效，请检查知识库文件列表并重新上传尚未入库的文件。"
                ))
            _clear_pending_task_state(clear_files=True)
            st.rerun()
        elif _pending_data:
            st.session_state["_pending_task_files"] = _filter_unsubmitted_pending_files(
                _pending_data.get("files", [])
            )
            st.session_state["_pending_task_status"] = _pending_data.get("status", "")
        _files_info = st.session_state.get("_pending_task_files", [])
        _skipped = st.session_state.get("_pending_skipped", [])
        _status = st.session_state.get("_pending_task_status", "")
        _pending_progress_id = st.session_state.get("_pending_progress_id")
        if _status and _status != "running":
            _pending_progress_id = st.session_state.pop("_pending_progress_id", None)
            if _pending_progress_id:
                _delete_task_progress(_pending_progress_id)
            if not _files_info:
                # 文件已提交后会被隐藏；预览为空不代表后台入库完成。
                # 真正成功后的清理由 _render_active_ingest_jobs 执行。
                _clear_pending_task_state(clear_files=True)
                st.rerun()
        elif _status == "running":
            _render_parse_progress(_pending_progress_id, _pending_data)

    if poll_interval != _upload_poll_interval():
        # 仅在任务阶段切换时同步上传控件和定时器，保留最终结果到下一次渲染。
        st.rerun()
    _render_ingest_result_message()

    if st.session_state.get("_pending_task_id"):
        _active_files = _active_ingest_file_names()
        _preview_files = [
            f for f in _files_info
            if _normalize_pending_file_name(f.get("filename")) not in _active_files
        ]
        choices = _render_parse_preview(_preview_files, _skipped, _task_id) if _preview_files else {}
        if choices:
            _col_ok, _col_no = st.columns(2)
            with _col_ok:
                st.button("入库选中文件", type="primary", use_container_width=True,
                          key="confirm_ingest_btn", on_click=_do_confirm_ingest,
                          args=(_task_id, choices),
                          disabled=not any(st.session_state.get(key) for key in choices))
            with _col_no:
                if st.button("全部取消入库", use_container_width=True, key="cancel_ingest_btn"):
                    _do_cancel_ingest(_task_id)


with tab_upload:
    st.markdown("""
    <div class="ks-page-head">
        <div><h2>文件上传</h2><p>上传资料后自动解析、切片，并写入实体关联图谱。</p></div>
    </div>
    """, unsafe_allow_html=True)
    if not st.session_state.get("_pending_task_id"):
        _url_task_id = _get_pending_task_from_url()
        if _url_task_id:
            _url_pending_data = _get_pending_ingest(_url_task_id)
            if _url_pending_data and not _url_pending_data.get("_not_found"):
                st.session_state["_pending_task_id"] = _url_task_id
                st.session_state["_pending_task_files"] = _filter_unsubmitted_pending_files(
                    _url_pending_data.get("files", [])
                )
                st.session_state["_pending_task_status"] = _url_pending_data.get("status", "")
                st.session_state["_pending_skipped"] = []
            elif _url_pending_data and _url_pending_data.get("_not_found"):
                st.session_state.setdefault("_ingest_result_msg", (
                    "warning", "待入库任务已失效，请检查知识库文件列表并重新上传尚未入库的文件。"
                ))
                _clear_pending_task_from_url()

    _has_pending_task = bool(st.session_state.get("_pending_task_id"))
    _pending_status = st.session_state.get("_pending_task_status", "")
    _workflow_running = _has_pending_task

    # —— 数据导入卡片（布局严格对齐骨架 app.py 文件上传界面）——
    with st.container(border=True):
        st.markdown("##### 数据导入")
        st.caption(
            "支持 PDF, DOCX, TXT, PNG, MP4, MP3 等格式，系统将自动切片并建立实体关联图谱。"
            "支持类型：txt / md / docx / pdf / pptx / xls / xlsx / jpg / jpeg / png / "
            "mp4 / avi / mov / mkv / flv / wmv / webm / aac / acc / mp3 / wav / "
            "zip / tar / gz / tgz；"
            "非视频 ≤50MB，视频 ≤2GB。压缩包自动解压。音频经 ASR 转写后按文档流程切分入库。"
        )

        if _workflow_running and _pending_status == "error":
            uploaded_files = []
            st.warning("上一次导入任务已失败，当前不能继续上传。请先清除失败任务后重试。")
            if st.button("清除失败任务并重新上传", type="primary", use_container_width=True,
                         key="clear_failed_upload_task"):
                _do_cancel_ingest(st.session_state.get("_pending_task_id", ""))
        elif _workflow_running:
            uploaded_files = []
            st.info("当前已有导入任务运行中。解析完成的文件会出现在下方，可立即选择进入入库抽图。")
        else:
            uploaded_files = st.file_uploader(
                "拖拽或选择文件",
                type=list(SUPPORTED_EXTS),
                accept_multiple_files=True,
                label_visibility="collapsed",
            )

        # 注：原「构建子图谱」按钮为无逻辑的空按钮（未绑定任何上传动作），
        # 实际上传由下方「上传并解析」按钮触发，此处已删除该按钮布局。
        kn = get_knowledge_name()
        st.caption(f'当前后端地址: `{api_base()}`  |  知识库: `{kn or "(未选择)"}`')

    poll_interval = _upload_poll_interval()
    st.fragment(run_every=poll_interval)(_render_upload_task)(poll_interval)

    # —— 文件清单与重复校验（无重复时由「上传并解析」按钮触发上传）——
    if uploaded_files and not st.session_state.get("_pending_task_id"):
        supported_files, skipped_files = _filter_supported_files(uploaded_files)

        if skipped_files:
            st.warning(f"已跳过 {len(skipped_files)} 个不支持的文件："
                      f"{', '.join(skipped_files[:5])}{'...' if len(skipped_files) > 5 else ''}")

        if not supported_files:
            st.warning("没有可上传的受支持文件，请重新选择。")
        else:
            total_size = sum(f.size for f in supported_files) / 1024 / 1024
            st.info(f"待上传 {len(supported_files)} 个文件，共 {total_size:.2f} MB")
            with st.expander('文件清单', expanded=False):
                for f in supported_files:
                    size_mb = f.size / 1024 / 1024
                    st.write(f"- `{f.name}`  ({size_mb:.2f} MB)")

            # ===== 文件选择后立即触发重复校验（不等点击上传按钮）=====
            # 用文件指纹（文件名+大小）判断是否需要重新校验，避免每次 rerun 重复请求
            file_fingerprint = tuple(sorted((f.name, f.size) for f in supported_files))
            need_recheck = (
                st.session_state.get("_dup_check_fingerprint") != file_fingerprint
                or not st.session_state.get("_dup_check_done")
            )

            if need_recheck:
                # 文件列表变化，清除旧状态并重新校验
                st.session_state.pop("_dup_check_done", None)
                st.session_state.pop("_dup_check_result", None)
                st.session_state.pop("_force_reprocess_set", None)
                st.session_state.pop("_dup_check_all_results", None)

                if not kn:
                    st.error("请先在左侧边栏选择或创建知识库。")
                else:
                    # 立即触发 /check_files_exist 校验
                    check_payload = {
                        "knowledge_name": kn,
                        "files": [{"filename": f.name, "size": f.size} for f in supported_files],
                    }
                    with st.spinner("正在检查文件重复性..."):
                        check_resp = request("POST", "/check_files_exist", json=check_payload, timeout=60)

                    dup_files = []
                    all_check_results = []
                    if check_resp is None:
                        st.error("文件重复性检查失败，请检查后端是否启动、接口路径是否正确或网络是否可达。")
                    elif check_resp.status_code >= 300:
                        st.error(f"文件重复性检查失败 (HTTP {check_resp.status_code})：{_response_error_detail(check_resp)}")
                    else:
                        try:
                            check_data = check_resp.json()
                            all_check_results = check_data.get("files", [])
                            dup_files = [item for item in all_check_results if item.get("is_duplicate")]
                        except (ValueError, AttributeError) as e:
                            st.error(f"文件重复性检查响应解析失败：{e}，响应内容={check_resp.text[:500]}")

                    # 缓存校验结果（避免 rerun 时重复请求）
                    st.session_state["_dup_check_fingerprint"] = file_fingerprint
                    st.session_state["_dup_check_done"] = True
                    st.session_state["_dup_check_result"] = dup_files
                    st.session_state["_dup_check_all_results"] = all_check_results

            # ===== 根据校验结果显示对应 UI =====
            dup_files = st.session_state.get("_dup_check_result", [])

            if dup_files:
                # 有重复文件：显示确认 UI（不显示上传按钮，等用户确认）
                st.warning(f"检测到 {len(dup_files)} 个文件在服务器侧已存在，请确认是否重新处理：")

                force_reprocess_set = set()
                with st.container(border=True):
                    st.markdown(f'##### {icon("clipboard-list", 16, THEME["warning"])} 重复文件清单', unsafe_allow_html=True)
                    for dup in dup_files:
                        status_tags = []
                        if dup.get("disk_exists") and dup.get("disk_size_match"):
                            status_tags.append("磁盘已存在相同文件")
                        elif dup.get("disk_exists"):
                            status_tags.append("磁盘同名但大小不同")
                        if dup.get("db_exists"):
                            status_tags.append("知识库已入库")
                        tag_text = " · ".join(status_tags) if status_tags else "未知状态"
                        size_mb = dup.get("size", 0) / 1024 / 1024
                        col_a, col_b = st.columns([4, 1])
                        with col_a:
                            st.write(f"`{dup['filename']}`  ({size_mb:.2f} MB)  ·  {tag_text}")
                        with col_b:
                            if st.checkbox("重新处理", key=f"_force_{dup['filename']}"):
                                force_reprocess_set.add(dup["filename"])

                    st.session_state["_force_reprocess_set"] = force_reprocess_set

                    col_btn1, col_btn2 = st.columns(2)
                    with col_btn1:
                        if st.button('确认并上传', type="primary", use_container_width=True):
                            force_set = st.session_state.get("_force_reprocess_set", set())
                            dup_filenames = {d["filename"] for d in dup_files}
                            # 仅上传：未重复的文件 + 用户勾选重新处理的文件
                            files_to_upload = [
                                f for f in supported_files
                                if f.name not in dup_filenames or f.name in force_set
                            ]
                            skipped = [d["filename"] for d in dup_files if d["filename"] not in force_set]
                            # 清理预检查状态
                            st.session_state.pop("_dup_check_done", None)
                            st.session_state.pop("_dup_check_result", None)
                            st.session_state.pop("_force_reprocess_set", None)
                            st.session_state.pop("_dup_check_fingerprint", None)
                            if files_to_upload:
                                if len(files_to_upload) > 5:
                                    # 文件数 >5：不展示切分片段预览，直接抽取入库
                                    _do_upload_auto(files_to_upload, kn, force_set)
                                    st.rerun()
                                else:
                                    # 两阶段流程-阶段1：上传并解析切分（不入库），展示片段后逐文件确认入库
                                    _task_id, _files_info, _parse_err = _do_upload_parse(
                                        files_to_upload, kn, force_set
                                    )
                                    if _parse_err:
                                        st.error(_parse_err)
                                    elif _task_id:
                                        st.session_state["_pending_task_id"] = _task_id
                                        st.session_state["_pending_task_files"] = _files_info
                                        st.session_state["_pending_skipped"] = skipped
                                        st.rerun()
                            else:
                                st.info("没有需要上传的文件（所有重复文件均未勾选重新处理）。")
                    with col_btn2:
                        if st.button('取消上传', use_container_width=True):
                            st.session_state.pop("_dup_check_done", None)
                            st.session_state.pop("_dup_check_result", None)
                            st.session_state.pop("_force_reprocess_set", None)
                            st.session_state.pop("_dup_check_fingerprint", None)
                            st.info("已取消本次上传。")
                            st.rerun()
            else:
                # 无重复文件：显示上传按钮（文件数 ≤5 走两阶段预览确认，>5 直接入库）
                if st.button('上传并解析', type="primary", use_container_width=True):
                    if not kn:
                        st.error("请先在左侧边栏选择或创建知识库。")
                    else:
                        # 清理预检查状态
                        st.session_state.pop("_dup_check_done", None)
                        st.session_state.pop("_dup_check_result", None)
                        st.session_state.pop("_dup_check_fingerprint", None)
                        if len(supported_files) > 5:
                            # 文件数 >5：不展示切分片段预览，直接抽取入库
                            _do_upload_auto(supported_files, kn)
                            st.rerun()
                        else:
                            # 两阶段流程-阶段1：上传并解析切分（不入库），展示片段后逐文件确认入库
                            _task_id, _files_info, _parse_err = _do_upload_parse(supported_files, kn)
                            if _parse_err:
                                st.error(_parse_err)
                            elif _task_id:
                                st.session_state["_pending_task_id"] = _task_id
                                st.session_state["_pending_task_files"] = _files_info
                                st.session_state["_pending_skipped"] = []
                                st.rerun()
    elif not _workflow_running and not _get_active_ingest_jobs():
        st.warning("请先上传至少一个文件。")


def _render_multimodal_answer(markdown_text: str, sources: list) -> str:
    """Convert validated ref:// image placeholders into browser URLs."""
    # Keep the Markdown image at the citation location. Replacing only its
    # custom ref:// URL lets Streamlit render the real asset inline.
    markdown_text = re.sub(
        r"(?m)^\s*(?:相关图片证据\s*)+$",
        "",
        markdown_text,
    )
    # Some older backend responses contain a final "三、图片证据" gallery.
    # Drop that section; cited assets are restored at their [n] locations.
    markdown_text = re.sub(
        r"(?ims)(?:^|\n)\s*(?:#{1,6}\s*)?(?:[一二三四五六七八九十]+[、.]\s*)?(?:相关)?图片证据\s*[:：]?\s*\n.*\Z",
        "",
        markdown_text,
    )
    api_base = st.session_state.get("api_base", API_BASE_DEFAULT).rstrip("/")

    def browser_asset_url(value: str) -> str:
        if not value or str(value).startswith(("http://", "https://")):
            return value
        return f"{api_base}{value}" if str(value).startswith("/") else value

    ref_urls = {
        item.get("source", {}).get("ref_id"): browser_asset_url(item.get("source", {}).get("asset_url"))
        for item in sources
        if item.get("source", {}).get("ref_id") and item.get("source", {}).get("asset_url")
    }

    def replace_ref(match):
        ref_id = match.group(1)
        return ref_urls.get(ref_id, match.group(0))

    markdown_text = re.sub(r"ref://([A-Za-z0-9._:-]+)", replace_ref, markdown_text or "")

    # Some model responses accidentally prefix media markers with ``!``
    # (for example ``![video:...]``). Normalize them before parsing so the
    # exclamation mark cannot render as a stray line in the answer.
    markdown_text = re.sub(
        r"!\[(audio|video):([A-Za-z0-9._:-]+)\]",
        r"[\1:\2]",
        markdown_text,
    )

    # Only registered asset URLs are allowed to remain as Markdown images.
    # Legacy paths such as images/foo.jpg otherwise show a broken-image icon.
    allowed_asset_urls = {
        browser_asset_url(item.get("source", {}).get("asset_url"))
        for item in sources
        if item.get("source", {}).get("asset_url")
        and item.get("source", {}).get("source_type") not in {"video", "audio"}
    }

    def keep_registered_image(match):
        url = match.group(2).strip()
        if url in allowed_asset_urls:
            return f"![]({url})"
        return ""

    markdown_text = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        keep_registered_image,
        markdown_text,
    )
    # Keep the image itself but hide the filename/alt label in the answer
    # area. The source panel still shows the filename for provenance.

    # UI fallback for responses produced before the backend citation finalizer
    # was loaded: a model may output "图片证据。" after [n] but omit ref://.
    # Render the cited image from the already returned source metadata here.
    source_by_id = {item.get("citation_id"): item.get("source", {}) for item in sources}
    existing_assets = set(re.findall(r"!\[[^\]]*\]\((https?://[^)]+)\)", markdown_text))
    # Re-anchor media to citation numbers below. This prevents a backend
    # fallback or a model response that appends all media at the end from
    # separating a video from the paragraph it supports.
    markdown_text = re.sub(r"\[(?:audio|video):[A-Za-z0-9._:-]+\]", "", markdown_text)
    existing_audio_refs = set()
    existing_video_refs = set()

    def is_image_source(source: dict) -> bool:
        filename = str(source.get("file_name") or "").lower()
        return (
            source.get("source_type") == "image"
            or bool(source.get("asset_url")) and filename.endswith((".png", ".jpg", ".jpeg", ".gif", ".webp"))
        )

    def add_images_after_citation(match):
        numbers = [int(value.strip()) for value in match.group(1).split(",")]
        images = []
        audio_refs = []
        video_refs = []
        for number in numbers:
            source = source_by_id.get(number, {})
            asset_url = source.get("asset_url")
            if source.get("source_type") == "audio":
                ref_id = source.get("ref_id")
                if asset_url and ref_id and ref_id not in existing_audio_refs:
                    existing_audio_refs.add(ref_id)
                    audio_refs.append(f"[audio:{ref_id}]")
                continue
            if source.get("source_type") == "video":
                ref_id = source.get("ref_id")
                if asset_url and ref_id and ref_id not in existing_video_refs:
                    existing_video_refs.add(ref_id)
                    video_refs.append(f"[video:{ref_id}]")
                continue
            if not asset_url or not is_image_source(source):
                continue
            if not str(asset_url).startswith(("http://", "https://")):
                asset_url = f"{st.session_state.get('api_base', API_BASE_DEFAULT).rstrip('/')}{asset_url}"
            if asset_url in existing_assets:
                continue
            existing_assets.add(asset_url)
            images.append(f"![]({asset_url})")
        additions = images + audio_refs + video_refs
        return match.group(0) + ("\n\n" + "\n\n".join(additions) if additions else "")

    markdown_text = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", add_images_after_citation, markdown_text)
    # Keep punctuation with the sentence when a cited image/audio block was
    # inserted after the citation marker.
    markdown_text = re.sub(
        r"((?:!\[[^\]]*\]\(https?://[^)]+\)|\[audio:[A-Za-z0-9._:-]+\]|\[video:[A-Za-z0-9._:-]+\]))"
        r"\s*([。！？；，、：])",
        r"\2\n\n\1",
        markdown_text,
    )
    # Prevent a sentence-ending Chinese punctuation mark from appearing as a
    # standalone line after a citation or an inserted media block.
    markdown_text = re.sub(
        r"([^\n])\n[ \t]*(?:\n[ \t]*)*([。！？；，、：])",
        r"\1\2",
        markdown_text,
    )
    # Images are wide visual blocks. Keep them out of the surrounding
    # paragraph so a long image cannot share a line with citation text or
    # leave a stray punctuation mark beside it.
    image_block = r"!\[[^\]]*\]\(https?://[^)]+\)"
    markdown_text = re.sub(
        rf"[ \t]*({image_block})[ \t]*",
        r"\n\n\1\n\n",
        markdown_text,
    )
    markdown_text = re.sub(r"\n{3,}", "\n\n", markdown_text)
    return re.sub(r"(?m)^\s*(?:相关图片证据|图片证据)\s*[：:。]?\s*$", "", markdown_text)


def _render_frame_thumbnails(source: dict) -> None:
    """渲染长视频片段代表帧缩略图（数据来自 /video_frames 端点，未注册则跳过）。"""
    try:
        frame_count = int(source.get("frame_count") or 0)
    except (TypeError, ValueError):
        return
    ref_id = str(source.get("ref_id") or "")
    if frame_count <= 0 or not ref_id.startswith("video_"):
        return
    api_base = st.session_state.get("api_base", API_BASE_DEFAULT).rstrip("/")
    st.caption(f"片段关键帧（{frame_count} 帧）")
    st.image([f"{api_base}/video_frames/{ref_id}/{i}" for i in range(frame_count)])


def _render_multimodal_response(markdown_text: str, sources: list) -> None:
    """Render Markdown and media evidence in their original answer order."""
    markdown_text = _render_multimodal_answer(markdown_text, sources)
    audio_urls = {}
    audio_labels = {}
    video_urls = {}
    video_labels = {}

    def parse_media_time(value):
        if value is None or value == "":
            return None
        if isinstance(value, str) and ":" in value:
            try:
                parts = [float(part) for part in value.strip().split(":")]
                if len(parts) == 3:
                    return parts[0] * 3600 + parts[1] * 60 + parts[2]
                if len(parts) == 2:
                    return parts[0] * 60 + parts[1]
            except ValueError:
                return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def format_audio_time(value):
        seconds = parse_media_time(value)
        if seconds is None:
            return ""
        seconds = max(0, int(seconds))
        if seconds >= 3600:
            return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def media_label(source: dict, kind: str, start: str, end: str) -> str:
        """Identify a media chunk across multiple uploaded source files."""
        filename = os.path.basename(str(source.get("file_name") or "")).strip()
        generic = {"音频片段", "视频片段", "未知文件"}
        if not filename or filename in generic:
            ref_id = str(source.get("ref_id") or "")
            suffix = ref_id.rsplit("_s", 1)[-1] if "_s" in ref_id else ""
            filename = f"{kind}片段 {suffix}" if suffix else f"{kind}片段"
        chunk_index = source.get("chunk_index")
        chunk_total = source.get("chunk_total")
        if chunk_index is not None and chunk_total:
            chunk_text = f"Chunk {int(chunk_index) + 1}/{int(chunk_total)}"
        else:
            chunk_text = f"{kind}片段"
        time_text = f"{start} - {end}" if start and end else ""
        return " · ".join(part for part in (filename, chunk_text, time_text) if part)

    for item in sources:
        source = item.get("source", {})
        ref_id = source.get("ref_id")
        asset_url = source.get("asset_url")
        if source.get("source_type") != "audio" or not ref_id or not asset_url:
            continue
        if not str(asset_url).startswith(("http://", "https://")):
            asset_url = f"{st.session_state.get('api_base', API_BASE_DEFAULT).rstrip('/')}{asset_url}"
        audio_urls[ref_id] = asset_url
        start = format_audio_time(source.get("start_time"))
        end = format_audio_time(source.get("end_time"))
        audio_labels[ref_id] = media_label(source, "音频", start, end)

    for item in sources:
        source = item.get("source", {})
        ref_id = source.get("ref_id")
        asset_url = source.get("asset_url")
        if source.get("source_type") != "video" or not ref_id or not asset_url:
            continue
        if not str(asset_url).startswith(("http://", "https://")):
            asset_url = f"{st.session_state.get('api_base', API_BASE_DEFAULT).rstrip('/')}{asset_url}"
        video_urls[ref_id] = asset_url
        start = format_audio_time(source.get("start_time"))
        end = format_audio_time(source.get("end_time"))
        video_labels[ref_id] = media_label(source, "视频", start, end)

    marker = re.compile(r"\[(audio|video):([A-Za-z0-9._:-]+)\]")
    cursor = 0
    for match in marker.finditer(markdown_text):
        text_block = markdown_text[cursor:match.start()]
        if text_block.strip():
            st.markdown(text_block)
        media_type, ref_id = match.group(1), match.group(2)
        if media_type == "audio" and audio_urls.get(ref_id):
            st.audio(audio_urls[ref_id])
            label = audio_labels.get(ref_id, "音频片段")
        elif media_type == "video" and video_urls.get(ref_id):
            source = next((item.get("source", {}) for item in sources
                           if item.get("source", {}).get("ref_id") == ref_id), {})
            start_seconds = max(0, int(parse_media_time(source.get("start_time")) or 0))
            # The backend serves the clipped chunk, so playback starts at 0.
            st.video(video_urls[ref_id])
            _render_frame_thumbnails(source)
            label = video_labels.get(ref_id, "视频片段")
        else:
            cursor = match.end()
            continue
        st.markdown(
            f"<div title='{html.escape(label, quote=True)}' style='text-align:center;"
            f"color:#6b7280;font-size:0.78rem;white-space:nowrap;overflow:hidden;"
            f"text-overflow:ellipsis;margin:0.2rem auto 0.65rem;max-width:92%;'>"
            f"{html.escape(label)}</div>",
            unsafe_allow_html=True,
        )
        cursor = match.end()
    tail = markdown_text[cursor:]
    if tail.strip():
        st.markdown(tail)


def _render_source_item(item: dict, index: int) -> None:
    source = item.get("source", {}) if isinstance(item, dict) else {}
    source_type = source.get("source_type", "text")
    filename = source.get("file_name") or "未知文件"
    score = item.get("score", 0) or 0
    score_text = f"score: {score:.4f}" if score > 0 else "未评分"
    title = f"[{item.get('citation_id', index)}] {filename} · {source_type} · {score_text}"
    with st.expander(title):
        content = item.get("content", "")
        if source_type == "image":
            # Show the literal evidence too; st.write can render a legacy
            # Markdown image as an empty block when its target is unavailable.
            st.code(content, language="markdown")
        else:
            st.write(content)
        if source.get("page") is not None:
            st.caption(f"页码：{source['page']}")
        if source.get("start_time") is not None:
            st.caption(f"视频时间段：{source.get('start_time')} - {source.get('end_time')}")
        asset_url = source.get("asset_url")
        if asset_url:
            if not str(asset_url).startswith(("http://", "https://")):
                asset_url = f"{st.session_state.get('api_base', API_BASE_DEFAULT).rstrip('/')}{asset_url}"
            if source_type == "image":
                st.image(asset_url, caption=filename, use_container_width=True)
            elif source_type == "audio":
                st.audio(asset_url)
            elif source_type == "video":
                st.video(asset_url)
                _render_frame_thumbnails(source)
        elif source_type in {"image", "audio", "video"}:
            st.info("原始素材当前不可访问，已保留文本描述和溯源信息。")


def _render_visual_match(item: dict, index: int) -> None:
    """渲染纯视觉召回结果，不影响原有文本来源展示。"""
    match_labels = {
        "exact": "完全相同",
        "near_duplicate": "近重复",
        "visual": "视觉相似",
    }
    source_type = str(item.get("source_type") or "image")
    filename = str(item.get("source_file") or "未知素材")
    match_type = str(item.get("match_type") or "visual")
    score = float(item.get("score") or 0)
    title = f"[{index}] {filename} · {match_labels.get(match_type, match_type)} · {score:.4f}"

    with st.expander(title, expanded=index == 1):
        asset_url = str(item.get("asset_url") or "")
        if asset_url and not asset_url.startswith(("http://", "https://")):
            asset_url = f"{api_base()}{asset_url}"

        if source_type == "video":
            segment_index = item.get("segment_index")
            start_time = item.get("start_time")
            end_time = item.get("end_time")
            details = []
            if segment_index is not None:
                details.append(f"片段 {int(segment_index) + 1}")
            if start_time is not None and end_time is not None:
                details.append(f"{float(start_time):.2f}s - {float(end_time):.2f}s")
            if details:
                st.caption(" · ".join(details))
            if asset_url:
                st.video(asset_url)
            else:
                st.info("视频素材当前不可访问。")
        elif asset_url:
            st.image(asset_url, caption=filename, use_container_width=True)
        else:
            st.info("图片素材当前不可访问。")


# ===================== Tab 2: 知识问答 =====================
with tab_query:
    st.markdown("""
    <div class="ks-page-head">
        <div><h2>知识检索与问答</h2><p>选择检索策略，从图谱关系与原始切片中定位答案。</p></div>
    </div>
    """, unsafe_allow_html=True)
    # —— 智能混合检索卡片（布局对齐骨架 app.py 知识检索与问答界面）——
    with st.container(border=True):
        st.markdown("##### 智能混合检索")

        c1, c2 = st.columns([3, 2])
        with c1:
            query = st.text_input(
                "查询表达式", placeholder="输入问题，或上传图片/视频查找相似素材",
                label_visibility="collapsed",
            )
        with c2:
            # 检索模式改为下拉框选择形式
            mode = st.selectbox(
                "检索策略",
                options=["graph_query", "normal_query", "fusion_query"],
                format_func=lambda x: {
                    "graph_query": "图谱检索 (graph_query)",
                    "normal_query": "普通检索 (normal_query)",
                    "fusion_query": "融合检索 (fusion_query)",
                }[x],
                label_visibility="collapsed",
            )

        uploaded_query_media = st.file_uploader(
            "上传查询图片或视频（可选）",
            type=["jpg", "jpeg", "png", "mp4", "avi", "mov", "mkv", "flv", "wmv", "webm"],
            accept_multiple_files=False,
            help="图片最大 50 MiB；视频最大 100 MiB、最长 30 秒。问题留空时查找相似素材，填写问题后自动判断检索或问答。",
            key="multimodal_query_media",
        )
        st.caption("纯文字使用所选检索策略；上传图片或视频后，共用相似素材检索与多模态问答。")

        query_disabled = not query.strip() and uploaded_query_media is None
        ask_btn = st.button("执行查询", type="primary", disabled=query_disabled)

    # 高级检索参数：常驻展开（取消折叠），三个参数竖向依次排列、统一左对齐、间距均匀
    with st.container(border=True):
        st.markdown("##### 高级检索参数")
        top_k = st.slider("召回数量（top_k）", min_value=1, max_value=20, value=5)
        score_threshold = st.slider(
            "分数阈值（score_threshold）", min_value=0.0, max_value=1.0, value=0.5, step=0.05
        )
        subgraph_depth = st.slider(
            "子图深度（subgraph_depth，仅图谱/融合）", min_value=1, max_value=6, value=3
        )

    if ask_btn:
        kn = get_knowledge_name()
        if not kn:
            st.error("请先在左侧边栏选择知识库。")
        elif uploaded_query_media is not None:
            uploaded_query_media.seek(0)
            form_data = {
                "knowledge_name": kn,
                "query": query.strip(),
                "top_k": str(top_k),
                "score_threshold": str(score_threshold),
            }
            upload_type = uploaded_query_media.type or "application/octet-stream"
            files = {
                "file": (
                    uploaded_query_media.name,
                    uploaded_query_media,
                    upload_type,
                )
            }
            with st.spinner("正在理解请求并执行相似检索或问答..."):
                resp = request(
                    "POST",
                    "/multimodal_query_auto",
                    data=form_data,
                    files=files,
                    timeout=QUERY_TIMEOUT,
                )

            if resp is None:
                pass
            elif resp.status_code < 300:
                try:
                    data = resp.json()
                    if not isinstance(data, dict):
                        raise ValueError("响应格式不合法")
                except ValueError:
                    st.error(f"响应解析失败：{resp.text}")
                    data = None

                if data is not None:
                    if data.get("intent") == "unsupported":
                        st.info(data.get("answer_markdown") or "当前只支持相似素材检索与图片/视频问答。")
                    else:
                        answer = data.get("answer_markdown") or ""
                        answer_basis = data.get("answer_basis") or "none"
                        matches = data.get("matches") or []

                        if answer.strip():
                            st.markdown(
                                f'#### {icon("message-circle", 16, THEME["primary"])} 回答',
                                unsafe_allow_html=True,
                            )
                            st.markdown(answer)
                            if answer_basis == "query_media":
                                st.caption("回答仅依据本次上传的图片或视频；知识库中未找到匹配素材。")
                            elif answer_basis == "visual_and_linked_context":
                                st.caption("回答结合了本次上传媒体、视觉命中素材及其直接关联资料。")

                        st.markdown(
                            f'#### {icon("image", 16, THEME["primary"])} 视觉匹配结果',
                            unsafe_allow_html=True,
                        )
                        if matches:
                            st.caption(f"共找到 {len(matches)} 个匹配素材")
                            for i, item in enumerate(matches, start=1):
                                _render_visual_match(item, i)
                        else:
                            st.info("未在知识库中找到达到当前分数阈值的相似素材。")
            else:
                try:
                    err_json = resp.json()
                    err = (
                        err_json.get("detail")
                        or err_json.get("error_info")
                        or err_json.get("error")
                        or resp.text
                    )
                except ValueError:
                    err = resp.text
                st.error(f"查询失败 (HTTP {resp.status_code})：{err}")
        else:
            payload = {
                "query": query.strip(),
                "knowledge_name": kn,
                "retrieval_setting": {
                    "top_k": top_k,
                    "score_threshold": score_threshold,
                    "subgraph_depth": subgraph_depth,
                },
            }
            with st.spinner(f"正在调用 {mode} 检索..."):
                resp = request("POST", f"/{mode}", json=payload, timeout=QUERY_TIMEOUT)
            if resp is None:
                pass
            elif resp.status_code < 300:
                try:
                    data = resp.json()
                except ValueError:
                    st.error(f"响应解析失败：{resp.text}")
                    data = {}

                answer = data.get("answer_markdown") or data.get("answer", "")
                chunks = data.get("chunks", [])
                sources = data.get("sources", [])

                st.markdown(f'#### {icon("message-circle", 16, THEME["primary"])} 回答', unsafe_allow_html=True)
                if answer.strip():
                    _render_multimodal_response(answer, sources)
                else:
                    st.warning("模型未返回有效回答。")

                st.markdown(f'#### {icon("list", 16, THEME["primary"])} 引用与原始来源', unsafe_allow_html=True)
                if sources:
                    st.caption(f"共 {len(sources)} 个片段，回答中的 [序号] 对应以下来源")
                    for i, item in enumerate(sources, start=1):
                        _render_source_item(item, i)
                elif chunks:
                    st.caption(f"共 {len(chunks)} 个片段")
                    for i, item in enumerate(chunks, start=1):
                        text, score = item[0], item[1] if isinstance(item, (list, tuple)) else 0
                        with st.expander(f'片段 {i}　({score:.4f})'):
                            st.write(text)
                else:
                    st.info("未检索到相关片段。")
            else:
                try:
                    err_json = resp.json()
                    # FastAPI HTTPException 返回 {"detail": ...}，业务错误返回 {"error_info": ...}
                    err = err_json.get("detail") or err_json.get("error_info") or resp.text
                except ValueError:
                    err = resp.text
                st.error(f"查询失败 (HTTP {resp.status_code})：{err}")


# ===================== Tab 3: 文件浏览与子图谱 =====================
with tab_files:
    st.markdown("""
    <div class="ks-page-head">
        <div><h2>子图谱浏览</h2><p>按文件查看已抽取的实体、事件与关系结构。</p></div>
    </div>
    """, unsafe_allow_html=True)

    kn = get_knowledge_name()
    if not kn:
        st.warning("请先在左侧边栏选择知识库。")
    else:
        # 首次或知识库变更时自动拉取文件列表（原「刷新文件列表」按钮及其说明文字已移除）
        _files_cache_key = f"_files_cache__{kn}"
        if _files_cache_key not in st.session_state:
            with st.spinner("正在获取文件列表..."):
                resp = request("POST", "/list_files", json={"knowledge_name": kn}, timeout=60)
            if resp is None:
                st.session_state[_files_cache_key] = []
            elif resp.status_code < 300:
                try:
                    files = resp.json()
                    st.session_state[_files_cache_key] = files if isinstance(files, list) else []
                    if not isinstance(files, list):
                        st.error(f"响应格式异常：{resp.text}")
                except ValueError:
                    st.session_state[_files_cache_key] = []
                    st.error(f"响应解析失败：{resp.text}")
            else:
                st.session_state[_files_cache_key] = []
                try:
                    err = resp.json().get("error_info", resp.text)
                except ValueError:
                    err = resp.text
                st.error(f"获取文件列表失败 (HTTP {resp.status_code})：{err}")

        files = st.session_state.get(_files_cache_key, [])
        if not files:
            st.info("当前知识库暂无文件。")
        else:
            # 文件选择下拉框上移至标题正下方（已移除原提示文字「选择文件查看切分片段或子图谱」）
            selected_file = st.selectbox("选择目标文件", options=files, label_visibility="collapsed")

            if selected_file:
                # 选中文件后，自动加载并展示该文件对应的文档切分片段与子知识图谱
                # 切分片段：以文件名为缓存键，避免 rerun 重复请求
                _chunks_key = f"_chunks_{kn}_{selected_file}"
                if _chunks_key not in st.session_state:
                    with st.spinner("正在查询文件切分片段..."):
                        resp = request(
                            "POST", "/query_file_content",
                            json={"file_name": selected_file, "knowledge_name": kn},
                            timeout=QUERY_TIMEOUT,
                        )
                    if resp is None:
                        st.session_state[_chunks_key] = None
                    elif resp.status_code < 300:
                        try:
                            st.session_state[_chunks_key] = resp.json()
                        except ValueError:
                            st.session_state[_chunks_key] = None
                            st.error(f"响应解析失败：{resp.text}")
                    else:
                        st.session_state[_chunks_key] = None
                        try:
                            err = resp.json().get("error_info", resp.text)
                        except ValueError:
                            err = resp.text
                        st.error(f"查询失败 (HTTP {resp.status_code})：{err}")
                chunks = st.session_state.get(_chunks_key)

                # 子图谱：以文件名为缓存键，避免 rerun 重复请求
                _sg_key = f"_subgraph_{kn}_{selected_file}"
                if _sg_key not in st.session_state:
                    with st.spinner("正在获取子知识图谱..."):
                        resp = request(
                            "POST", "/get_file_subgraph",
                            json={"file_name": selected_file, "knowledge_name": kn},
                            timeout=QUERY_TIMEOUT,
                        )
                    if resp is None:
                        st.session_state[_sg_key] = None
                    elif resp.status_code < 300:
                        try:
                            st.session_state[_sg_key] = resp.json()
                        except ValueError:
                            st.session_state[_sg_key] = None
                            st.error(f"响应解析失败：{resp.text}")
                    else:
                        st.session_state[_sg_key] = None
                        try:
                            err_json = resp.json()
                            err = err_json.get("error") or err_json.get("detail") or err_json.get("error_info") or resp.text
                        except (ValueError, AttributeError):
                            err = resp.text
                        st.warning(f"获取子图谱失败 (HTTP {resp.status_code})：{err}")
                subgraph_data = st.session_state.get(_sg_key)

                # —— 文档切分片段（左）与子图谱（右）左右分栏布局 ——
                left_col, right_col = st.columns([1, 2])

                with left_col:
                    with st.container(border=True):
                        st.markdown("##### 文档切分片段")
                        if chunks is None:
                            st.info("该文件暂无切分片段。")
                        elif isinstance(chunks, str):
                            st.error(f"查询失败：{chunks}")
                        elif isinstance(chunks, list) and chunks:
                            st.caption(f"共 {len(chunks)} 个片段")
                            for i, chunk in enumerate(chunks, start=1):
                                if isinstance(chunk, dict):
                                    text = chunk.get("page_content", "")
                                    meta = chunk.get("metadata", {})
                                else:
                                    text, meta = str(chunk), {}
                                with st.expander(f"片段 {i}"):
                                    st.write(text)
                                    if meta:
                                        st.caption("metadata")
                                        st.json(meta)
                        else:
                            st.info("该文件暂无切分片段。")

                with right_col:
                    with st.container(border=True):
                        if subgraph_data is not None:
                            nodes = subgraph_data.get("nodes", [])
                            links = subgraph_data.get("links", [])
                            meta = subgraph_data.get("meta", {})
                            if nodes:
                                st.markdown(f'##### 子图谱拓扑画布：`{meta.get("file_name", selected_file)}`')
                                st.caption(f"节点数: {meta.get('node_count', len(nodes))}  |  "
                                          f"边数: {meta.get('edge_count', len(links))}")
                                # 画布默认不渲染，点击「查看图谱」后才渲染（减少切换/浏览时的渲染卡顿）；
                                # 「收起图谱」可取消渲染
                                _graph_view_key = f"_graph_view_{kn}_{selected_file}"
                                if st.session_state.get(_graph_view_key):
                                    if st.button("收起图谱", key=f"graph_hide_btn_{selected_file}",
                                                 use_container_width=True):
                                        st.session_state.pop(_graph_view_key, None)
                                        st.rerun()
                                    # 放大子图谱显示框尺寸（pyvis 画布高度提升至 620px）
                                    _render_graph(nodes, links, key_suffix=selected_file, height="620px")
                                else:
                                    if st.button("查看图谱", key=f"graph_view_btn_{selected_file}",
                                                 type="secondary", use_container_width=True):
                                        st.session_state[_graph_view_key] = True
                                        st.rerun()
                            else:
                                st.info("该文件暂无子图谱数据。")
                        else:
                            st.info("暂无子图谱数据。")


# ===================== Tab 4: 图谱合并与管理 =====================
with tab_manage:
    st.markdown("""
    <div class="ks-page-head">
        <div><h2>图谱合并管理</h2><p>跨知识库对齐实体、去重关系，生成统一图谱。</p></div>
    </div>
    """, unsafe_allow_html=True)
    # —— 图谱拓扑合并（布局/组件序排对齐参考代码 app.py 图谱合并与管理界面）——
    with st.container(border=True):
        st.markdown("##### 图谱拓扑合并")
        st.caption("勾选多个已生成的子知识图谱，执行实体对齐、关系去重与融合，生成统一合并图谱。")

        # 合并操作的结果反馈（经 session_state 传递，st.rerun() 后仍可见）
        if "merge_msg" in st.session_state:
            _m_type, _m_text = st.session_state.pop("merge_msg")
            if _m_type == "success":
                st.success(_m_text)
            else:
                st.error(_m_text)

        kb_list = st.session_state.get("kb_list", [])
        kb_names = [kb["knowledge_name"] for kb in kb_list]

        # 源/目标知识库选择
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            if kb_names:
                source_kb = st.selectbox("源知识库（子图谱来源）", kb_names, key="merge_source_kb")
            else:
                source_kb = st.text_input("源知识库名称", value=get_knowledge_name(), key="merge_source_kb")
        with col_m2:
            target_options = kb_names + ["（新建）"] if kb_names else ["（新建）"]
            target_kb_display = st.selectbox("目标知识库（合并结果存入）", target_options, key="merge_target_kb")
            if target_kb_display == "（新建）":
                target_kb = st.text_input("新知识库名称", key="new_merge_kb")
            else:
                target_kb = target_kb_display

        # 加载子图谱列表（带错误反馈）
        if st.button('加载子图谱列表', key="load_subgraphs", type="secondary", use_container_width=True):
            with st.spinner("正在获取子图谱列表..."):
                resp = request("POST", "/list_subgraphs",
                               json={"knowledge_name": source_kb}, timeout=60)
            if resp is None:
                st.session_state["subgraph_list"] = []
            elif resp.status_code < 300:
                try:
                    st.session_state["subgraph_list"] = resp.json().get("subgraphs", [])
                    loaded = st.session_state["subgraph_list"]
                    if loaded:
                        st.success(f"加载成功，共 {len(loaded)} 个子图谱")
                    else:
                        st.warning("知识库中暂无子图谱。请先上传文件并构建图谱。")
                except ValueError:
                    st.session_state["subgraph_list"] = []
                    st.error(f"响应解析失败：{resp.text}")
            else:
                st.session_state["subgraph_list"] = []
                try:
                    err_msg = resp.json().get("error", resp.json().get("error_info", resp.text))
                except (ValueError, AttributeError):
                    err_msg = resp.text
                st.error(f"加载子图谱列表失败 (HTTP {resp.status_code})：{err_msg}")

        # 子图谱列表展示与选择（始终展示区域，列表为空时显示提示）
        sg_list = st.session_state.get("subgraph_list", [])
        selected_sgs = []

        if sg_list:
            st.markdown("#### 可选子图谱")
            st.caption(f"共 {len(sg_list)} 个子图谱，勾选需要合并的子图谱（至少 2 个），可点击「查看」预览")
            for sg in sg_list:
                sg_fname = sg['file_name']
                # ambiguous=True 表示磁盘上的这个 safe 名同时对应多个原始文件
                # （如 'a b.md' 与 'a_b.md' 都归一为 'a_b_md'）。这种条目无法
                # 通过文件名区分来源，删除会被后端拒绝（400），因此在 UI 上
                # 直接标出候选原始文件名，不让用户踩到无解的报错。
                sg_ambiguous = bool(sg.get("ambiguous"))
                col_s1, col_s2 = st.columns([3, 1])
                with col_s1:
                    if sg_ambiguous:
                        candidates = " / ".join(sg.get("resolved_names") or []) or "未知"
                        checked = st.checkbox(
                            f"⚠️ {sg_fname}  ({sg.get('node_count', 0)}节点/"
                            f"{sg.get('edge_count', 0)}边) — 对应多个原始文件，不可删除",
                            key=f"sg_{sg_fname}",
                            disabled=True,
                            help=(
                                "该子图谱文件由多个原始文件归一到同一个安全名后共用，"
                                f"无法区分来源：{candidates}。\n"
                                "合并可视作这些文件的合集，但无法单独删除其中某一个。"
                            ),
                        )
                        st.caption(f"　　对应原始文件：{candidates}")
                    else:
                        checked = st.checkbox(
                            f"{sg_fname}  ({sg.get('node_count', 0)}节点/{sg.get('edge_count', 0)}边)",
                            key=f"sg_{sg_fname}",
                        )
                with col_s2:
                    view_key = f"view_sg_{sg_fname}"
                    is_viewing = view_key in st.session_state
                    btn_label = '收起' if is_viewing else '查看'
                    if st.button(btn_label, key=f"view_btn_{sg_fname}"):
                        if is_viewing:
                            del st.session_state[view_key]
                            st.rerun()
                        else:
                            with st.spinner("正在获取子图谱..."):
                                resp = request(
                                    "POST", "/get_file_subgraph",
                                    json={"file_name": sg_fname, "knowledge_name": source_kb},
                                    timeout=QUERY_TIMEOUT,
                                )
                            if resp is not None and resp.status_code < 300:
                                try:
                                    st.session_state[view_key] = resp.json()
                                    st.rerun()
                                except ValueError:
                                    st.error("响应解析失败")
                            elif resp is not None:
                                try:
                                    err = resp.json().get("error", resp.text)
                                except (ValueError, AttributeError):
                                    err = resp.text
                                st.warning(f"获取子图谱失败 (HTTP {resp.status_code})：{err}")

                # 如果正在查看，渲染图谱（在 col_s1 下方全宽显示）
                if view_key in st.session_state:
                    data = st.session_state.get(view_key)
                    if data:
                        nodes = data.get("nodes", [])
                        links = data.get("links", [])
                        if nodes:
                            st.markdown(f'##### {icon("git-fork", 14, THEME["primary"])} {sg_fname} 子知识图谱', unsafe_allow_html=True)
                            st.caption(f"节点数: {len(nodes)}  |  边数: {len(links)}")
                            _render_graph(nodes, links, key_suffix=f"view_{sg_fname}")
                        else:
                            st.info("该文件暂无子图谱数据。")

                if checked:
                    selected_sgs.append(sg_fname)
        else:
            st.info("暂无子图谱数据。请先点击「加载子图谱列表」，或先在「文件上传」Tab 上传文件构建图谱。")

        # 合并设置（常驻；组件序排：子图谱多选(上) → 合并设置下拉框 → 名称输入框 → 执行按钮）
        st.markdown(f'#### {icon("settings", 16, THEME["primary"])} 合并设置', unsafe_allow_html=True)
        # 合并设置下拉框（实体对齐策略由 radio 改为下拉框，对齐参考代码组件形式）
        strategy = st.selectbox("合并设置（实体对齐策略）", ["精确匹配", "语义近似（可选）"], key="merge_strategy")
        strategy_val = "exact" if strategy == "精确匹配" else "semantic"
        # 名称输入框
        merge_name = st.text_input("合并图谱名称", value="merged_graph",
                                   help="合并后的子图谱将以此名称注册到目标知识库", key="merge_name")

        selected_count = len(selected_sgs)
        st.caption(f"已选 {selected_count} 个子图谱" +
                   ("（需至少选择 2 个才能合并）" if selected_count < 2 else " — 可执行合并"))

        # 执行图谱融合按钮
        if st.button('执行图谱融合', type="primary",
                     disabled=selected_count < 2, use_container_width=True):
            if not target_kb or target_kb == "（新建）":
                st.error("请指定目标知识库名称或选择已有库")
            else:
                # 如果目标库不存在，先创建
                if kb_names and target_kb not in kb_names:
                    create_resp = request("POST", "/create_knowledge_base",
                                           json={"knowledge_name": target_kb}, timeout=30)
                    if create_resp is not None and create_resp.status_code >= 300:
                        try:
                            err = create_resp.json().get("error", create_resp.text)
                        except (ValueError, AttributeError):
                            err = create_resp.text
                        st.error(f"目标知识库创建失败：{err}")
                        st.stop()

                merge_result = {"resp": None, "error": None}

                def _do_merge_post():
                    # 连接类失败自动重试（VPN/网络瞬时中断）
                    merge_result["resp"], merge_result["error"] = _post_with_retry(
                        f"{api_base()}/merge_subgraphs", json={
                            "source_knowledge_name": source_kb,
                            "file_names": selected_sgs,
                            "target_knowledge_name": target_kb,
                            "alignment_strategy": strategy_val,
                            "merged_graph_name": merge_name.strip() or "merged_graph",
                        }, timeout=UPLOAD_TIMEOUT,
                    )

                t_merge = threading.Thread(target=_do_merge_post, daemon=True)
                t_merge.start()
                _merge_bar = st.progress(0.1, text="正在合并子图谱并构建向量索引...")
                _merge_status = st.status("合并任务进行中...", expanded=False)
                _merge_stages = [
                    (0.3, "正在对齐实体与关系..."),
                    (0.6, "正在合并子图谱..."),
                    (0.85, "正在构建向量索引..."),
                ]
                # 等待线程结束，期间每 20s 发送保活请求防止 VPN 空闲掉线
                _wait_thread_with_keepalive(t_merge, _merge_bar, _merge_status, _merge_stages)
                _merge_bar.empty()
                _merge_status.update(label="合并任务结束", state="complete")
                resp = merge_result.get("resp")
                if merge_result["error"]:
                    st.error(f"合并失败：{merge_result['error']}\n\n"
                             "已自动重试，若仍失败通常是网络/VPN 连接中断，请检查 VPN 连接后重试。")
                    resp = None
                elif resp is None:
                    pass
                elif resp.status_code < 300:
                    try:
                        data = resp.json()
                        stats = data.get("stats", {})
                        # 成功消息存入 session_state：st.rerun() 后仍可见，
                        # 且 rerun 使下方清理的缓存立即生效（合并图谱无需刷新网页即可在下拉框出现）
                        st.session_state["merge_msg"] = (
                            "success",
                            f"合并完成！  节点数: {stats.get('merged_node_count', 0)}  |  "
                            f"边数: {stats.get('merged_edge_count', 0)}  |  "
                            f"去重实体: {stats.get('dedup_entities', 0)}  |  "
                            f"来源子图谱: {stats.get('source_subgraphs', 0)}"
                            f"\n合并结果已存入知识库：{target_kb}",
                        )
                        st.session_state["kb_list"] = []
                        # 失效目标知识库的「子图谱浏览」缓存，使合并图谱无需刷新网页即可出现在下拉框
                        st.session_state.pop(f"_files_cache__{target_kb}", None)
                        for _k in list(st.session_state.keys()):
                            if _k.startswith(f"_chunks_{target_kb}_") or _k.startswith(f"_subgraph_{target_kb}_"):
                                st.session_state.pop(_k, None)
                        st.rerun()
                    except ValueError:
                        st.session_state["merge_msg"] = ("success", f"合并完成：{resp.text}")
                        st.rerun()
                else:
                    try:
                        err = resp.json().get("error", resp.text)
                    except (ValueError, AttributeError):
                        err = resp.text
                    st.error(f"合并失败 (HTTP {resp.status_code})：{err}")

    # —— 子图谱删除（子图谱选择下拉框 + 删除按钮，整体样式与排布对齐参考代码）——
    with st.container(border=True):
        st.markdown("##### 子图谱删除")
        st.caption("从当前源知识库中删除选中的子图谱，对应节点和边将从合并图谱中移除。")

        # 删除操作的结果反馈（经 session_state 传递，st.rerun() 后仍可见）
        if "sg_del_msg" in st.session_state:
            _msg_type, _msg_text = st.session_state.pop("sg_del_msg")
            if _msg_type == "success":
                st.success(_msg_text)
            else:
                st.error(_msg_text)

        del_sg_list = st.session_state.get("subgraph_list", [])
        if del_sg_list:
            # 有歧义的条目（一个 safe 名对应多个原始文件）无法通过文件名确定
            # 要删哪一个，后端会返回 400。这里不把它们放进可选项，避免用户
            # 选中一个注定失败的项；候选原始文件名在列表里已经展示过。
            del_sg_ambiguous = [
                sg for sg in del_sg_list if sg.get("ambiguous")
            ]
            del_sg_options = [
                sg['file_name'] for sg in del_sg_list if not sg.get("ambiguous")
            ]
            if del_sg_ambiguous:
                _amb_desc = "、".join(
                    "%s（对应 %s）" % (
                        sg['file_name'],
                        " / ".join(sg.get("resolved_names") or []) or "未知",
                    )
                    for sg in del_sg_ambiguous
                )
                st.warning(
                    f"以下子图谱对应多个原始文件，无法单独删除，已从可选项排除：{_amb_desc}"
                )
            if not del_sg_options:
                st.info("当前没有可单独删除的子图谱（全部存在文件名歧义）。")
            # 旧 session 里可能残留已被排除的歧义项，Streamlit 会因 options
            # 与 value 不一致而报错，先清理一次。
            _stale_del = st.session_state.get("del_sg_multiselect")
            if _stale_del:
                _kept = [x for x in _stale_del if x in del_sg_options]
                if len(_kept) != len(_stale_del):
                    st.session_state["del_sg_multiselect"] = _kept
            # 子图谱选择下拉框（多选，对齐参考代码下拉框形式）
            selected_del_sgs = st.multiselect(
                "选择待删除的子图谱",
                options=del_sg_options,
                key="del_sg_multiselect",
            )

            del_sg_confirm = st.checkbox("我已知晓风险，确认删除选中的子图谱", value=False, key="del_sg_confirm")
            # 删除操作按钮
            if st.button("删除选中子图谱", type="primary",
                         disabled=not selected_del_sgs or not del_sg_confirm, use_container_width=True):
                if not source_kb:
                    st.error("请先选择源知识库。")
                else:
                    with st.spinner(f"正在删除 {len(selected_del_sgs)} 个子图谱..."):
                        resp = request("POST", "/delete_subgraph", json={
                            "knowledge_name": source_kb, "file_names": selected_del_sgs,
                        }, timeout=120)
                    if resp is None:
                        pass  # 连接失败/超时等错误已由 request() 统一提示
                    elif resp.status_code < 300:
                        try:
                            data = resp.json()
                            stats = data.get("remaining_stats", {})
                            # 消息存入 session_state：st.rerun() 后仍能显示（修复删除无反馈问题）
                            st.session_state["sg_del_msg"] = (
                                "success",
                                f"已删除 {data.get('removed_count', 0)} 个子图谱。"
                                f"剩余节点: {stats.get('nodes', 0)}  |  剩余边: {stats.get('edges', 0)}",
                            )
                            st.session_state["kb_list"] = []
                            st.session_state.pop("subgraph_list", None)
                            # 失效 tab3 文件/片段/子图谱缓存（按知识库键），删除结果立即反映到下拉框
                            for k in list(st.session_state.keys()):
                                if (k.startswith("_files_cache__") or k.startswith("_chunks_")
                                        or k.startswith("_subgraph_") or k.startswith("_graph_html_")):
                                    st.session_state.pop(k, None)
                            st.rerun()
                        except ValueError:
                            st.session_state["sg_del_msg"] = ("success", f"删除成功：{resp.text}")
                            st.rerun()
                    else:
                        try:
                            payload = resp.json()
                        except ValueError:
                            payload = None
                        # 歧义 400 带 ambiguous 字段，把候选原始文件名显式列出，
                        # 否则用户只看到一条抽象错误，不知道下一步该怎么做。
                        if isinstance(payload, dict) and payload.get("ambiguous"):
                            detail = "；".join(
                                "%s → %s" % (
                                    item.get("input", ""),
                                    " / ".join(item.get("candidates") or []) or "未知",
                                )
                                for item in payload["ambiguous"]
                            )
                            st.error(
                                "删除失败：选中的子图谱文件名存在歧义，无法确定要删哪一个。\n\n"
                                f"候选原始文件：{detail}\n\n"
                                "请改用完整的原始文件名（含扩展名）重试；"
                                "若多个文件共用同一安全名，需先重新上传或单独处理。"
                            )
                        elif isinstance(payload, dict):
                            st.error(
                                f"删除失败 (HTTP {resp.status_code})："
                                f"{payload.get('error', resp.text)}"
                            )
                        else:
                            st.error(f"删除失败 (HTTP {resp.status_code})：{resp.text}")
        else:
            st.info("暂未加载子图谱列表。请先点击上方「加载子图谱列表」。")

    # —— 从合并图谱中删除子图谱（先选合并图谱，再按 file_id 摘除，保留原文件与子图谱）——
    with st.container(border=True):
        st.markdown("##### 从合并图谱中删除子图谱")
        st.caption("先选择合并图谱所在的知识库（合并结果存入的目标库），再加载合并图谱列表、"
                   "输入该图谱中某个子图谱的 file_id/文件名进行摘除；共享实体保留，"
                   "仅删除该文件专属的节点与边，原文件与其子图谱不会被删除。")

        # 删除操作的结果反馈（经 session_state 传递，st.rerun() 后仍可见）
        if "sg_merged_del_msg" in st.session_state:
            _m_type, _m_text = st.session_state.pop("sg_merged_del_msg")
            if _m_type == "success":
                st.success(_m_text)
            else:
                st.error(_m_text)

        # 合并图谱所在知识库选择（合并结果存入的目标库，独立于「源知识库」）
        if kb_names:
            _merged_kb_default_idx = 0
            if source_kb in kb_names:
                _merged_kb_default_idx = kb_names.index(source_kb)
            merged_del_kb = st.selectbox(
                "知识库（合并图谱所在库）", kb_names,
                index=_merged_kb_default_idx, key="merged_del_kb",
                help="选择合并图谱所在的知识库，即执行「图谱拓扑合并」时合并结果存入的目标库",
            )
        else:
            merged_del_kb = st.text_input(
                "知识库（合并图谱所在库）", value=get_knowledge_name(), key="merged_del_kb",
                help="选择合并图谱所在的知识库，即执行「图谱拓扑合并」时合并结果存入的目标库",
            )

        # 合并图谱选择（从后端文档记录中识别合并图谱）
        if st.button("加载合并图谱列表", key="load_merged_graphs", type="secondary",
                     use_container_width=True):
            if not merged_del_kb:
                st.error("请先选择合并图谱所在的知识库。")
            else:
                with st.spinner("正在获取合并图谱列表..."):
                    resp = request("POST", "/list_merged_graphs",
                                   json={"knowledge_name": merged_del_kb}, timeout=60)
                if resp is None:
                    st.session_state["merged_graph_list"] = []
                elif resp.status_code < 300:
                    try:
                        st.session_state["merged_graph_list"] = resp.json().get("merged_graphs", [])
                        loaded = st.session_state["merged_graph_list"]
                        if loaded:
                            st.success(f"加载成功，共 {len(loaded)} 个合并图谱")
                        else:
                            st.warning("知识库中暂无合并图谱，请先在「图谱拓扑合并」中执行合并。")
                    except ValueError:
                        st.session_state["merged_graph_list"] = []
                        st.error(f"响应解析失败：{resp.text}")
                else:
                    st.session_state["merged_graph_list"] = []
                    try:
                        err_msg = resp.json().get("error", resp.text)
                    except (ValueError, AttributeError):
                        err_msg = resp.text
                    st.error(f"加载合并图谱列表失败 (HTTP {resp.status_code})：{err_msg}")

        mg_list = st.session_state.get("merged_graph_list", [])
        if mg_list:
            mg_names = [m["name"] for m in mg_list]
            selected_mg = st.selectbox("选择合并图谱", mg_names, key="merged_graph_select")

            merged_del_target = st.text_input(
                "目标 file_id / 文件名",
                key="merged_del_target",
                placeholder="例如：/home/data/files/xxx.xls 或 xxx.xls",
                help="输入要删除的子图谱对应的 file_id（磁盘路径）或文件名（如 xxx.xls / xxx.xlsx / xxx.csv / xxx.pdf）",
            )
            merged_del_confirm = st.checkbox(
                "我已知晓风险，确认从该合并图谱中摘除该子图谱（不会删除原文件）",
                value=False, key="merged_del_confirm",
            )
            if st.button("从合并图谱中删除", type="primary", use_container_width=True,
                         disabled=not merged_del_target.strip() or not merged_del_confirm):
                target = merged_del_target.strip()
                with st.spinner(f"正在从合并图谱 '{selected_mg}' 中摘除 '{target}' ..."):
                    resp = request("POST", "/delete_merged_subgraph", json={
                        "knowledge_name": merged_del_kb, "file_name": target,
                        "merged_graph_name": selected_mg,
                    }, timeout=120)
                if resp is None:
                    pass  # 连接失败/超时等错误已由 request() 统一提示
                elif resp.status_code < 300:
                    try:
                        data = resp.json()
                        stats = data.get("remaining_stats", {})
                        st.session_state["sg_merged_del_msg"] = (
                            "success",
                            f"已从合并图谱「{selected_mg}」中摘除 {data.get('removed_nodes', 0)} 个节点 / "
                            f"{data.get('removed_edges', 0)} 条边。"
                            f"剩余: {stats.get('nodes', 0)} 节点 / {stats.get('edges', 0)} 边",
                        )
                        st.session_state["kb_list"] = []
                        # 失效 tab3 文件/片段/子图谱缓存，摘除结果立即反映到下拉框
                        for k in list(st.session_state.keys()):
                            if (k.startswith("_files_cache__") or k.startswith("_chunks_")
                                    or k.startswith("_subgraph_") or k.startswith("_graph_html_")):
                                st.session_state.pop(k, None)
                        st.rerun()
                    except ValueError:
                        st.session_state["sg_merged_del_msg"] = ("success", f"删除成功：{resp.text}")
                        st.rerun()
                else:
                    try:
                        payload = resp.json()
                    except ValueError:
                        payload = None
                    if isinstance(payload, dict) and payload.get("ambiguous"):
                        detail = "；".join(
                            "%s → %s" % (
                                item.get("input", ""),
                                " / ".join(item.get("candidates") or []) or "未知",
                            )
                            for item in payload["ambiguous"]
                        )
                        st.error(
                            "摘除失败：该文件名存在歧义，无法确定要摘除哪一个。\n\n"
                            f"候选原始文件：{detail}\n\n"
                            "请改用完整的原始文件名（含扩展名）重试。"
                        )
                    elif isinstance(payload, dict):
                        st.error(
                            f"删除失败 (HTTP {resp.status_code})："
                            f"{payload.get('error', resp.text)}"
                        )
                    else:
                        st.error(f"删除失败 (HTTP {resp.status_code})：{resp.text}")
        else:
            st.info("请先点击「加载合并图谱列表」获取合并图谱。")

    # （原「知识库删除」栏目已完整移除：知识库删除统一收敛至左侧控制台「删除知识库」模块）

# -----------------------------------------------------------------------------
# MinerU archives are independent of ingestion and knowledge-base selection.
# -----------------------------------------------------------------------------
with tab_mineru:
    from jianghuai_app.mineru_results_ui import render_mineru_results

    st.markdown("""
    <div class="ks-page-head">
        <div><h2>MinerU 解析记录</h2><p>查看保存在本地目录中的解析结果、异常与原始压缩包。</p></div>
    </div>
    """, unsafe_allow_html=True)
    with st.container(border=True):
        render_mineru_results(request, api_base)

# -----------------------------------------------------------------------------
# 隐藏触发器按钮（放在最后，确保 DOM 中存在）
# -----------------------------------------------------------------------------
if st.button("toggle_theme_trigger_btn", key="hidden_theme_btn"):
    st.session_state.theme_mode = "light" if st.session_state.theme_mode == "dark" else "dark"
    st.rerun()

# 注入自定义按钮与样式（必须在隐藏按钮之后）
inject_top_bar_buttons()
inject_custom_css()
