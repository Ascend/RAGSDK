import streamlit as st
import streamlit.components.v1 as components
import requests
import time
import os
from typing import Optional

# ==================== 设计令牌（Design Tokens） ====================
# 全站统一设计规范：色彩、间距、圆角、阴影、字体层级
THEME = {
    # 语义色
    "primary": "#2563eb",
    "primary_hover": "#1d4ed8",
    "secondary": "#64748b",
    "success": "#16a34a",
    "warning": "#d97706",
    "danger": "#dc2626",
    "info": "#0891b2",
    # 中性色（表面层）
    "bg_page": "#f8fafc",
    "bg_surface": "#ffffff",
    "bg_subtle": "#f1f5f9",
    "border": "#e2e8f0",
    "border_strong": "#cbd5e1",
    # 文本色
    "text_primary": "#0f172a",
    "text_secondary": "#475569",
    "text_disabled": "#94a3b8",
    # 图谱专用（深色画布）
    "graph_bg": "#0f172a",
    "graph_font": "#e2e8f0",
    # 间距（8dp 栅格）
    "space_xs": "8px",
    "space_sm": "16px",
    "space_md": "24px",
    "space_lg": "32px",
    "space_xl": "48px",
    # 圆角
    "radius_sm": "6px",
    "radius_md": "8px",
    "radius_lg": "12px",
}

# 图谱配色规范（按节点类型 / 关系语义区分）
GRAPH_THEME = {
    # 节点配色：按 type 属性区分颜色 + 形状
    "node_colors": {
        "entity":   {"background": "#3b82f6", "border": "#1d4ed8",
                     "shape": "dot",     "size": 18},
        "event":    {"background": "#f59e0b", "border": "#b45309",
                     "shape": "diamond", "size": 16},
        "raw_text": {"background": "#94a3b8", "border": "#64748b",
                     "shape": "box",     "size": 12},
        "default":  {"background": "#64748b", "border": "#475569",
                     "shape": "dot",     "size": 16},
    },
    # 边配色：按 relation 语义分类
    "edge_colors": {
        "spatial":  "#10b981",
        "temporal": "#8b5cf6",
        "belong":   "#06b6d4",
        "event":    "#f59e0b",
        "text":     "#94a3b8",
        "default":  "#64748b",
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
    """格式化节点 tooltip HTML，完整信息分层展示。

    注意：pyvis 将 title 传入 vis.js 时会进行 JSON 序列化，
    HTML 中的双引号(style="...")会与 JSON 字符串边界冲突，
    导致标签以纯文本形式显示。因此只使用无属性的基础 HTML 标签。
    """
    if not attrs:
        return f"<b>{node_name}</b>"
    node_type = attrs.get("type", "")
    header = f"<b>[{node_type}]</b> <b>{node_name}</b>" if node_type else f"<b>{node_name}</b>"
    rows = []
    for k, v in attrs.items():
        # file_id 可能很长，截断显示
        if k == "file_id" and len(str(v)) > 80:
            v = str(v)[:80] + "…"
        rows.append(f"{k}: {v}")
    attrs_text = "<br>".join(rows)
    return f"{header}<hr>{attrs_text}"


# tooltip 美化样式：深色背景、圆角阴影、字号层级
# 注入到 vis.js 容器内，覆盖默认白底黑字 tooltip
_TOOLTIP_CSS = """
<style>
.vis-tooltip {
    background: rgba(15, 23, 42, 0.95) !important;
    color: #e2e8f0 !important;
    border: 1px solid rgba(148, 163, 184, 0.3) !important;
    border-radius: 8px !important;
    padding: 10px 14px !important;
    font-size: 13px !important;
    line-height: 1.6 !important;
    max-width: 320px !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3) !important;
}
.vis-tooltip b { color: #60a5fa; font-weight: 600; }
.vis-tooltip hr { border: none; border-top: 1px solid rgba(148, 163, 184, 0.3); margin: 6px 0; }
</style>
"""


def _fix_tooltip_html(raw_html: str) -> str:
    """修复 pyvis generate_html 对节点/边 title 的转义，让 HTML 标签正确渲染。

    pyvis 0.3.2 实测行为：generate_html() 将 nodes/edges 序列化为 JSON 时，
    通过 json.dumps(ensure_ascii=True) 把 < > 等字符转为 \\u003c \\u003e
    Unicode 转义（而非 &lt; &gt; HTML 实体），同时中文字符也被转为 \\uXXXX。
    vis.js 读取 JSON 后以 innerHTML 渲染 title，\\u003c 会被浏览器解析为 <，
    但因整体是 JSON 字符串赋值，标签仍以纯文本显示。

    修复策略：定位 "title": "..." 字段值，将白名单标签的 Unicode 转义
    (\\u003cb\\u003e 等) 还原为原始 <b> 标签。仅处理白名单标签避免 XSS。
    若 pyvis 版本未发生转义，本函数为幂等空操作（无副作用）。
    """
    import re

    # 匹配 "title": "..."，正确处理 JSON 转义引号
    _TITLE_PATTERN = re.compile(r'("title"\s*:\s*")((?:[^"\\]|\\.)*)(")')

    def _unescape_title(m):
        prefix, title_val, suffix = m.group(1), m.group(2), m.group(3)
        # 还原 pyvis 的 Unicode 转义：< = \u003c, > = \u003e
        # 仅还原白名单标签，避免 XSS
        unescaped = (title_val
                     .replace(r"\u003cb\u003e", "<b>")
                     .replace(r"\u003c/b\u003e", "</b>")
                     .replace(r"\u003cstrong\u003e", "<strong>")
                     .replace(r"\u003c/strong\u003e", "</strong>")
                     .replace(r"\u003chr\u003e", "<hr>")
                     .replace(r"\u003chr/\u003e", "<hr/>")
                     .replace(r"\u003cbr\u003e", "<br>")
                     .replace(r"\u003cbr/\u003e", "<br/>"))
        return f"{prefix}{unescaped}{suffix}"

    return _TITLE_PATTERN.sub(_unescape_title, raw_html)


def _inject_tooltip_css(raw_html: str) -> str:
    """在 pyvis 生成的 HTML 的 </head> 前注入 tooltip 美化样式。

    若找不到 </head>，则前置注入（兜底）。
    """
    if "</head>" in raw_html:
        return raw_html.replace("</head>", f"{_TOOLTIP_CSS}</head>", 1)
    return _TOOLTIP_CSS + raw_html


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
    """生成图谱图例 HTML。"""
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
            f'font-size:12px;color:{THEME["text_secondary"]};">'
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
            f'font-size:12px;color:{THEME["text_secondary"]};">'
            f'<span style="display:inline-block;width:16px;height:2px;background:{color};'
            f'margin-right:4px;"></span>{label}</span>'
        )
    return (f'<div style="padding:8px 12px;background:{THEME["bg_subtle"]};'
            f'border-radius:{THEME["radius_sm"]};margin-top:8px;">'
            f'<div style="margin-bottom:4px;">{"".join(node_items)}</div>'
            f'<div>{"".join(edge_items)}</div></div>')


# ==================== 全局样式注入 ====================
_GLOBAL_CSS = f"""
<style>
    /* 字体栈 */
    .stApp {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
                     "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    }}
    /* 主标题层级 */
    .stApp h1 {{ font-size: 28px; font-weight: 700; color: {THEME["text_primary"]}; }}
    .stApp h2 {{ font-size: 22px; font-weight: 600; color: {THEME["text_primary"]}; }}
    .stApp h3 {{ font-size: 18px; font-weight: 600; color: {THEME["text_primary"]}; }}
    /* 卡片容器边框 */
    .stApp .stContainer > div {{
        border: 1px solid {THEME["border"]};
        border-radius: {THEME["radius_md"]};
        padding: 12px;
    }}
    /* 危险按钮红色 */
    .stApp button[kind="primary"][data-baseweb="button"]:hover {{
        border-color: {THEME["primary_hover"]};
    }}
</style>
"""

st.set_page_config(page_title="江淮 GraphRAG 知识库", layout="wide")

# 注入全局样式
st.markdown(_GLOBAL_CSS, unsafe_allow_html=True)

API_BASE_DEFAULT = "http://localhost:8039"
UPLOAD_TIMEOUT = 3600
QUERY_TIMEOUT = 300


@st.cache_resource
def get_session() -> requests.Session:
    return requests.Session()


def api_base() -> str:
    return st.session_state.get("api_base", API_BASE_DEFAULT).rstrip("/")


def request(method: str, path: str, **kwargs) -> Optional[requests.Response]:
    url = f"{api_base()}{path}"
    try:
        resp = get_session().request(method, url, timeout=kwargs.pop("timeout", 60), **kwargs)
        return resp
    except requests.exceptions.ConnectionError:
        st.error(f"无法连接到后端服务：{url}\n请检查：\n"
                 f"1. 后端服务是否已启动（python dify_graph_jianghuai.py）\n"
                 f"2. 侧边栏「后端 API 地址」是否正确（应为 http://服务器IP:8039）\n"
                 f"3. 是否有旧后端进程残留（检查端口: netstat -tlnp | grep 803）")
    except requests.exceptions.Timeout:
        st.error(f"请求超时：{url}，请稍后重试。")
    except Exception as e:
        st.error(f"请求异常（URL={url}）：{e}")
    return None


def _load_knowledge_list():
    """从后端拉取知识库列表，存入 session_state。"""
    resp = request("POST", "/list_knowledge_bases", timeout=30)
    if resp is None:
        st.session_state["kb_list"] = []
        return
    if resp.status_code < 300:
        try:
            data = resp.json()
            st.session_state["kb_list"] = data.get("knowledge_bases", [])
        except ValueError:
            st.session_state["kb_list"] = []
    else:
        st.session_state["kb_list"] = []


def get_knowledge_name() -> str:
    """获取当前选中的知识库名称。"""
    return (st.session_state.get("knowledge_name") or "").strip()


# --------------------------- 侧边栏：服务配置 + 知识库管理 ---------------------------
with st.sidebar:
    st.markdown(f'{icon_md("settings", 22, THEME["text_primary"])}**服务配置**', unsafe_allow_html=True)
    st.session_state["api_base"] = st.text_input(
        "后端 API 地址", value=st.session_state.get("api_base", API_BASE_DEFAULT)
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
    st.markdown(f'{icon_md("book-open", 22, THEME["text_primary"])}**知识图谱数据库**', unsafe_allow_html=True)

    # 加载知识库列表
    if "kb_list" not in st.session_state:
        st.session_state["kb_list"] = []
    if st.button('刷新知识库列表', use_container_width=True) or not st.session_state["kb_list"]:
        _load_knowledge_list()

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
    # 显示创建结果消息（跨 rerun 持久化，st.rerun 后仍可见）
    if "kb_create_msg" in st.session_state:
        msg_type, msg_text = st.session_state.pop("kb_create_msg")
        if msg_type == "success":
            st.success(msg_text)
        else:
            st.error(msg_text)

    with st.expander('新建数据库'):
        with st.form("create_kb_form"):
            new_name = st.text_input("数据库名称（字母/数字/下划线）", "")
            submitted = st.form_submit_button("确认创建")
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

    st.divider()
    with st.expander("接口说明"):
        st.markdown(
            """
            - `POST /upload_file` 上传文件/压缩包入库
            - `POST /graph_query` 图谱检索问答
            - `POST /normal_query` 向量+BM25 检索问答
            - `POST /fusion_query` 图谱+向量融合问答
            - `POST /list_files` 列出知识库文件
            - `POST /query_file_content` 查询文件切分片段
            - `POST /get_file_subgraph` 查看文件子图谱
            - `POST /list_subgraphs` 列出所有子图谱
            - `POST /merge_subgraphs` 合并子图谱
            - `POST /create_knowledge_base` 创建知识库
            - `POST /list_knowledge_bases` 列出知识库
            - `DELETE /delete_graph` 清空知识库
            """
        )


# --------------------------- 主区域 ---------------------------
st.markdown(f'{icon_md("book-open", 26, THEME["primary"])}**江淮 GraphRAG 知识库前端**', unsafe_allow_html=True)
st.caption("基于 dify_graph_jianghuai.py FastAPI 接口构建 · 支持多模态解析、子图谱可视化与图谱合并")

tab_upload, tab_query, tab_files, tab_manage = st.tabs(
    ['文件上传', '知识问答', '文件浏览与子图谱', '图谱合并与管理']
)


# 支持的文件扩展名（含压缩包）
SUPPORTED_EXTS = {
    "txt", "md", "docx", "pdf", "pptx", "xlsx",
    "jpg", "jpeg", "png",
    "mp4", "avi", "mov", "mkv", "flv", "wmv", "webm",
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


# ==================== 上传辅助：流式传输 + 进度回调 ====================
# MIME 类型映射（用于 multipart 上传的 Content-Type）
_MIME_MAP = {
    "txt": "text/plain", "md": "text/markdown",
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
    "mp4": "video/mp4", "avi": "video/x-msvideo", "mov": "video/quicktime",
    "mkv": "video/x-matroska", "flv": "video/x-flv",
    "wmv": "video/x-ms-wmv", "webm": "video/webm",
    "zip": "application/zip", "tar": "application/x-tar",
    "gz": "application/gzip", "tgz": "application/gzip",
}


def _guess_mime(filename: str) -> str:
    """根据扩展名猜测 MIME 类型，未知类型返回 application/octet-stream。"""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return _MIME_MAP.get(ext, "application/octet-stream")


class _ProgressFileWrapper:
    """包装 Streamlit UploadedFile，在 read() 时回调进度。

    requests 构造 multipart body 时会通过 seek(0,2)/tell() 获取总大小，
    再 seek(0) 回退，然后分块 read() 发送。包装器在 read() 时累加
    已读字节数并通过回调上报，实现上传进度反馈。

    使用普通 dict 作为线程间共享状态（非 session_state），避免与
    Streamlit rerun 冲突；主线程负责所有 st.* 调用。
    """

    def __init__(self, file, progress_cb=None):
        self._file = file
        self._progress_cb = progress_cb
        self._read_bytes = 0
        # Streamlit UploadedFile 有 size 属性；BytesIO 无则 seek 末尾获取
        try:
            self._total = file.size
        except AttributeError:
            pos = file.tell()
            file.seek(0, 2)
            self._total = file.tell()
            file.seek(pos)

    def read(self, size=-1):
        data = self._file.read(size)
        if data:
            self._read_bytes += len(data)
            if self._progress_cb:
                self._progress_cb(self._read_bytes, self._total)
        return data

    def seek(self, *args):
        pos = self._file.seek(*args)
        # 同步内部计数：seek(offset, whence)
        #   whence=2 → 到末尾，read_bytes = total
        #   whence=0 → 从开头计算，read_bytes = offset
        #   whence=1 → 从当前位置计算，read_bytes 相应增减（不精确但够用）
        whence = args[1] if len(args) >= 2 else 0
        offset = args[0] if len(args) >= 1 else 0
        if whence == 2:
            self._read_bytes = self._total
        elif whence == 0:
            self._read_bytes = max(offset, 0)
        # whence == 1 不调整，依赖 read() 累加
        return pos

    def tell(self):
        return self._file.tell()


# 服务器处理阶段的轮换文案（无真实进度时的友好提示）
_PROCESSING_MESSAGES = [
    "服务器正在解析文件（VLM/MinerU/切分）...",
    "服务器正在提取实体与关系...",
    "服务器正在构建知识图谱...",
    "服务器正在写入向量数据库...",
]


def _do_upload_in_thread(to_upload_files, kn, upload_state):
    """后台线程：执行流式上传请求，通过 upload_state 上报进度。

    upload_state 为普通 dict，包含：
      - uploaded_bytes: 已上传字节数（多文件聚合）
      - total_bytes: 待上传总字节数
      - done: 是否完成
      - resp: requests.Response 或 None
      - error: 异常信息字符串
    """
    try:
        # 为每个文件构造带进度回调的包装器
        wrapped_files = []
        per_file_progress = [0] * len(to_upload_files)

        def _make_cb(idx):
            def _cb(read_bytes, total):
                per_file_progress[idx] = read_bytes
                upload_state["uploaded_bytes"] = sum(per_file_progress)
            return _cb

        for idx, f in enumerate(to_upload_files):
            wrapped = _ProgressFileWrapper(f, _make_cb(idx))
            wrapped_files.append(("files", (f.name, wrapped, _guess_mime(f.name))))

        upload_state["resp"] = request(
            "POST", "/upload_file", files=wrapped_files,
            params={"knowledge_name": kn}, timeout=UPLOAD_TIMEOUT,
        )
    except Exception as e:
        upload_state["error"] = str(e)
    finally:
        upload_state["done"] = True


def _render_graph(nodes: list, links: list, key_suffix: str = ""):
    """使用 pyvis 渲染交互式知识图谱。

    优化点：
    - 节点按 type 属性区分颜色与形状（entity/event/raw_text）
    - 边按 relation 语义分类着色
    - 节点/边 label 超长截断，完整信息在 tooltip 展示
    - 图谱下方渲染图例
    """
    try:
        from pyvis.network import Network as PyvisNetwork
    except ImportError:
        st.error("缺少 pyvis 依赖，请运行：pip install pyvis")
        return

    net = PyvisNetwork(height="460px", width="100%", directed=True,
                       bgcolor=THEME["graph_bg"], font_color=THEME["graph_font"])
    # 确保 vis.js 使用自定义 HTML tooltip（非原生浏览器 tooltip）
    net.set_options('{"interaction": {"tooltipDelay": 200, "hover": true}}')

    for node in nodes:
        attrs = node.get("attributes", {})
        node_type = attrs.get("type", "entity")
        style = _get_node_style(node_type)
        full_name = node["name"]

        # raw_text 节点特殊处理：label 显示"文本块"前缀
        if node_type == "raw_text":
            label = "文本块: " + _truncate_label(full_name, 5)
        else:
            label = _truncate_label(full_name, 10)

        tooltip = _format_tooltip(full_name, attrs)
        net.add_node(
            full_name,
            label=label,
            color={"border": style["border"],
                   "background": style["background"],
                   "highlight": {"background": style["background"],
                                 "border": style["border"]}},
            shape=style["shape"],
            size=style["size"],
            title=tooltip,
        )

    for link in links:
        relation = link.get("relation", "")
        category = _classify_relation(relation)
        edge_color = GRAPH_THEME["edge_colors"][category]
        label = _truncate_label(relation, 6)
        tooltip = f"<b>关系</b>: {relation}<br><b>分类</b>: {category}"
        net.add_edge(
            link["source"], link["target"],
            label=label,
            color={"color": edge_color, "highlight": edge_color},
            title=tooltip,
        )

    try:
        html = net.generate_html(notebook=False)
        # 修复 pyvis 对 tooltip title 的 HTML 转义，让 <b>/<hr>/<br> 正确渲染
        html = _fix_tooltip_html(html)
        # 注入 tooltip 美化样式（深色背景、圆角阴影）
        html = _inject_tooltip_css(html)
        # 注入唯一标记触发 iframe 刷新
        import uuid
        unique_marker = f"<!-- graph_id: {key_suffix}_{uuid.uuid4().hex[:8]} -->"
        html = html.replace("</body>", f"{unique_marker}</body>", 1) if "</body>" in html else unique_marker + html
        components.html(html, height=510)
    except Exception as e:
        st.error(f"图谱渲染失败：{e}")

    # 渲染图例
    st.markdown(_build_graph_legend(), unsafe_allow_html=True)


# ===================== Tab 1: 文件上传 =====================
with tab_upload:
    st.markdown(f'{icon_md("upload", 20, THEME["primary"])}**上传文件到知识库**', unsafe_allow_html=True)
    st.caption(
        "支持类型：txt / md / docx / pdf / pptx / xlsx / jpg / jpeg / png / "
        "mp4 / avi / mov / mkv / flv / wmv / webm / **zip / tar / gz / tgz**；"
        "非视频 ≤50MB，视频 ≤2GB。压缩包自动解压。"
    )
    st.info(
        "**多文件上传**：可混合上传不同类型文件；"
        "**压缩包上传**：上传 zip/tar/gz，自动解压并对包内合规文件执行解析。"
    )

    col_u1, col_u2 = st.columns([3, 1])
    with col_u2:
        uploaded_files = st.file_uploader(
            "选择文件或拖拽文件夹",
            type=list(SUPPORTED_EXTS),
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

    with col_u1:
        if uploaded_files:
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

                # 诊断提示：显示当前后端地址
                st.caption(f'当前后端地址: `{api_base()}`  |  知识库: `{get_knowledge_name() or "(未选择)"}`')

                if st.button('开始上传并构建图谱', type="primary", use_container_width=True):
                    kn = get_knowledge_name()
                    if not kn:
                        st.error("请先在左侧边栏选择或创建知识库。")
                    else:
                        total = len(supported_files)
                        total_size_mb = sum(f.size for f in supported_files) / 1024 / 1024
                        # 进度条：上传阶段（0~50%）→ 解析入库阶段（50~100%）
                        progress_bar = st.progress(0.02, text="正在检查服务器已存在文件...")
                        status_container = st.status("批量上传任务进行中...", expanded=True)
                        time.sleep(0.2)  # 让初始状态渲染

                        # ===== 阶段0：预检——查询当前知识库已入库文件名 =====
                        # 复用现有 /list_files 端点，不改动后端
                        status_container.update(label="正在检查服务器已存在文件...")
                        print(f"[DIAG:upload] 预检开始: knowledge_name='{kn}'", flush=True)
                        existing_resp = request(
                            "POST", "/list_files",
                            json={"knowledge_name": kn}, timeout=30,
                        )
                        print(f"[DIAG:upload] /list_files 响应: "
                              f"resp is None={existing_resp is None}, "
                              f"status={existing_resp.status_code if existing_resp else 'N/A'}",
                              flush=True)
                        existing_files = set()
                        precheck_ok = False
                        if existing_resp is not None and existing_resp.status_code < 300:
                            try:
                                resp_data = existing_resp.json()
                                print(f"[DIAG:upload] /list_files 响应数据类型={type(resp_data).__name__}, "
                                      f"内容前100字符={str(resp_data)[:100]}", flush=True)
                                # /list_files 返回文件名列表 ["a.md", "b.pdf", ...]
                                if isinstance(resp_data, list):
                                    existing_files = set(resp_data)
                                    precheck_ok = True
                                else:
                                    # 异常结构，记录但不阻塞
                                    status_container.write(
                                        f"⚠ 预检响应结构异常: {str(resp_data)[:80]}"
                                    )
                            except ValueError as e:
                                status_container.write(f"⚠ 预检响应解析失败: {e}")
                                print(f"[DIAG:upload] /list_files JSON 解析失败: {e}", flush=True)
                        else:
                            # 预检请求失败，显示原因（不静默，便于排查）
                            err_detail = "连接失败"
                            if existing_resp is not None:
                                err_detail = f"HTTP {existing_resp.status_code}: {existing_resp.text[:80]}"
                            status_container.write(f"⚠ 预检失败，回退到全部上传: {err_detail}")
                            print(f"[DIAG:upload] 预检失败: {err_detail}", flush=True)

                        # 诊断输出：显示已入库文件名，便于排查比对
                        if precheck_ok:
                            status_container.write(
                                f"服务器已入库 {len(existing_files)} 个文件: "
                                + (", ".join(sorted(existing_files)[:5]) if existing_files else "(空)")
                                + ("..." if len(existing_files) > 5 else "")
                            )
                            print(f"[DIAG:upload] 预检成功: 已入库 {len(existing_files)} 个文件 = {sorted(existing_files)}",
                                  flush=True)

                        # 分类：已存在（走 /reprocess_file）vs 待上传（走 /upload_file）
                        # 比对策略：按文件名 stem（去扩展名）匹配
                        #   原因：后端对不同文件类型会做转换，入库的 document_name 可能与原始名不同：
                        #     - 图片 yui.jpg → _process_image_to_md → 入库 yui.md
                        #     - PDF  doc.pdf → MinerU 解析      → 入库 doc.md
                        #     - 视频 video.mp4 → 不转换          → 入库 video.mp4
                        #     - 文档 test.md → 不转换            → 入库 test.md
                        #   用 stem 匹配可统一覆盖所有情况：
                        #     yui.jpg(stem=yui) ↔ yui.md(stem=yui) ✓
                        #     doc.pdf(stem=doc) ↔ doc.md(stem=doc) ✓
                        #     video.mp4(stem=video) ↔ video.mp4(stem=video) ✓
                        from pathlib import Path as _Path
                        existing_stems = {_Path(f).stem for f in existing_files}
                        to_reprocess_files = []  # 原始上传文件名（basename）
                        to_upload_files = []     # 未命中的 UploadedFile 对象
                        for f in supported_files:
                            fname_base = os.path.basename(f.name)
                            f_stem = _Path(fname_base).stem
                            hit = precheck_ok and f_stem in existing_stems
                            print(f"[DIAG:upload] 文件比对: f.name='{f.name}', "
                                  f"basename='{fname_base}', stem='{f_stem}', "
                                  f"existing_stems={sorted(existing_stems)}, hit={hit}", flush=True)
                            if hit:
                                to_reprocess_files.append(fname_base)
                            else:
                                to_upload_files.append(f)

                        print(f"[DIAG:upload] 分类结果: "
                              f"to_reprocess={to_reprocess_files}, "
                              f"to_upload={[f.name for f in to_upload_files]}", flush=True)

                        reprocess_results = []
                        # ===== 阶段1：对已存在文件触发重新构建（跳过上传） =====
                        if to_reprocess_files:
                            st.info(
                                f"检测到 {len(to_reprocess_files)} 个文件已存在于服务器，跳过上传，直接重新构建：\n"
                                + "\n".join(f"- `{n}`" for n in to_reprocess_files[:10])
                                + (f"\n... 等共 {len(to_reprocess_files)} 个" if len(to_reprocess_files) > 10 else "")
                            )
                            progress_bar.progress(0.05, text=f"正在重新构建 {len(to_reprocess_files)} 个已存在文件...")
                            for fname in to_reprocess_files:
                                status_container.write(f"正在重新构建: `{fname}` ...")
                                rep_resp = request(
                                    "POST", "/reprocess_file",
                                    json={"knowledge_name": kn, "filename": fname},
                                    timeout=UPLOAD_TIMEOUT,
                                )
                                if rep_resp is not None and rep_resp.status_code < 300:
                                    try:
                                        r = rep_resp.json()
                                        reprocess_results.append({
                                            "file": r.get("file", fname),
                                            "info": r.get("info"),
                                            "error_info": r.get("error_info"),
                                        })
                                    except ValueError:
                                        reprocess_results.append({
                                            "file": fname, "info": None,
                                            "error_info": "响应解析失败",
                                        })
                                else:
                                    err = "连接失败"
                                    if rep_resp is not None:
                                        try:
                                            err = rep_resp.json().get("error_info") or rep_resp.text
                                        except (ValueError, AttributeError):
                                            err = rep_resp.text
                                    reprocess_results.append({
                                        "file": fname, "info": None,
                                        "error_info": f"重新构建失败: {err[:100]}",
                                    })
                                status_container.write(
                                    f"  ✓ 完成: `{fname}`"
                                    if reprocess_results[-1].get("error_info") is None
                                    else f"  ✗ 失败: `{fname}` - {reprocess_results[-1]['error_info'][:60]}"
                                )

                        # ===== 阶段2：对未命中文件执行流式上传（后台线程 + 主线程轮询进度） =====
                        upload_total = len(to_upload_files)
                        upload_details = []
                        upload_success_count = 0
                        upload_fail_count = 0

                        if upload_total == 0:
                            # 所有文件均已存在，无需上传
                            if to_reprocess_files:
                                progress_bar.progress(
                                    0.95,
                                    text=f"所有文件已存在，已完成 {len(to_reprocess_files)} 个重新构建",
                                )
                        else:
                            import threading
                            upload_size_bytes = sum(f.size for f in to_upload_files)
                            upload_size_mb = upload_size_bytes / 1024 / 1024
                            status_container.update(
                                label=f"正在上传 {upload_total} 个新文件到服务器（共 {upload_size_mb:.2f} MB）..."
                            )
                            progress_bar.progress(
                                0.10,
                                text=f"正在上传 {upload_total} 个文件（共 {upload_size_mb:.2f} MB）...",
                            )
                            time.sleep(0.1)

                            # 启动后台线程执行流式上传（避免阻塞 UI）
                            upload_state = {
                                "uploaded_bytes": 0,
                                "total_bytes": upload_size_bytes,
                                "done": False,
                                "resp": None,
                                "error": None,
                            }
                            thread = threading.Thread(
                                target=_do_upload_in_thread,
                                args=(to_upload_files, kn, upload_state),
                                daemon=True,
                            )
                            thread.start()

                            # 主线程轮询更新进度条（上传阶段 0.10→0.45，处理阶段 0.55→0.90）
                            processing_start_time = None
                            msg_idx = 0
                            while not upload_state["done"]:
                                uploaded = upload_state["uploaded_bytes"]
                                total_b = upload_state["total_bytes"]
                                if total_b > 0 and uploaded < total_b:
                                    # 上传阶段：按实际字节数推进 0.10→0.45
                                    pct = 0.10 + 0.35 * (uploaded / total_b)
                                    progress_bar.progress(
                                        min(pct, 0.45),
                                        text=(f"正在上传 {uploaded/1048576:.1f}/"
                                              f"{total_b/1048576:.1f} MB..."),
                                    )
                                    time.sleep(0.3)
                                else:
                                    # 服务器处理阶段：无真实进度，轮换文案缓慢推进 0.55→0.90
                                    if processing_start_time is None:
                                        processing_start_time = time.time()
                                        status_container.update(
                                            label=f"服务器正在并行解析 {upload_total} 个文件（解析阶段并行，入库阶段顺序执行）...",
                                        )
                                    elapsed = time.time() - processing_start_time
                                    # 缓慢推进，30 秒到 0.90（假进度，仅作友好提示）
                                    pct = min(0.55 + 0.35 * (elapsed / 30.0), 0.90)
                                    msg = _PROCESSING_MESSAGES[msg_idx % len(_PROCESSING_MESSAGES)]
                                    progress_bar.progress(pct, text=msg)
                                    msg_idx += 1
                                    time.sleep(3)

                            thread.join(timeout=5)

                            # 上传完成，处理响应
                            resp = upload_state.get("resp")
                            upload_error = upload_state.get("error")
                            progress_bar.progress(
                                0.50,
                                text=f"服务器正在并行解析 {upload_total} 个文件，请耐心等待...",
                            )
                            status_container.update(
                                label=f"服务器正在并行解析 {upload_total} 个文件（解析阶段并行，入库阶段顺序执行）...",
                            )

                            if upload_error is not None:
                                upload_details.append({
                                    "file": "批量上传", "info": None,
                                    "error_info": f"上传异常: {upload_error}",
                                })
                                upload_fail_count = upload_total
                                status_container.write(f"✗ 批量上传异常: {upload_error[:80]}")
                            elif resp is not None and resp.status_code < 300:
                                try:
                                    data = resp.json()
                                    upload_details = data.get("details", [])
                                    upload_success_count = sum(
                                        1 for d in upload_details if d.get("error_info") is None
                                    )
                                    upload_fail_count = len(upload_details) - upload_success_count
                                    status_container.write(
                                        f"服务器处理完成：{upload_success_count}/{len(upload_details)} 个文件成功"
                                    )
                                except ValueError:
                                    upload_details.append({
                                        "file": "批量上传", "info": resp.text, "error_info": None
                                    })
                                    upload_success_count = 1
                                    status_container.write("批量上传完成")
                            else:
                                err_msg = "连接失败"
                                if resp is not None:
                                    try:
                                        resp_json = resp.json()
                                        details = resp_json.get("details", [])
                                        if details:
                                            err_msg = (details[0].get("error_info")
                                                       or resp_json.get("error_info")
                                                       or resp_json.get("error")
                                                       or resp_json.get("detail")
                                                       or resp.text)
                                        else:
                                            err_msg = (resp_json.get("error_info")
                                                       or resp_json.get("error")
                                                       or resp_json.get("detail")
                                                       or resp.text)
                                    except (ValueError, AttributeError):
                                        err_msg = resp.text
                                upload_details.append({
                                    "file": "批量上传", "info": None,
                                    "error_info": (f"上传失败 (HTTP {resp.status_code if resp else 'N/A'}) "
                                                   f"[后端地址: {api_base()}]: {err_msg}"),
                                })
                                upload_fail_count = upload_total
                                status_container.write(f"✗ 批量上传失败: {err_msg[:80]}")

                        # ===== 阶段3：聚合结果 =====
                        all_details = upload_details + reprocess_results
                        success_count = sum(1 for d in all_details if d.get("error_info") is None)
                        fail_count = len(all_details) - success_count
                        reprocess_count = len(reprocess_results)

                        progress_bar.progress(
                            1.0,
                            text=(f"全部完成：{success_count}/{len(all_details)} 成功 / "
                                  f"{fail_count} 失败 / {reprocess_count} 重新构建"),
                        )
                        status_container.update(
                            label=(f"任务完成：{success_count}/{len(all_details)} 成功 / "
                                   f"{fail_count} 失败 / {reprocess_count} 重新构建"),
                            state="complete",
                        )
                        time.sleep(0.4)

                        progress_bar.empty()

                        # ===== 结果汇总展示 =====
                        if fail_count > 0:
                            st.warning(
                                f"任务完成：{success_count} 成功，{fail_count} 失败，"
                                f"{reprocess_count} 重新构建。请在下方查看详情。"
                            )
                        else:
                            st.success(
                                f"任务完成：{success_count}/{len(all_details)} 全部成功"
                                + (f"，{reprocess_count} 个重新构建" if reprocess_count else "")
                            )

                        # 展示各文件结果（含失败文字说明）
                        st.markdown(f'#### {icon("clipboard-list", 16, THEME["primary"])} 各文件结果', unsafe_allow_html=True)
                        for item in all_details:
                            fname = item.get("file", "")
                            info = item.get("info")
                            err = item.get("error_info")
                            has_archive = item.get("archive_details", False)
                            # 标记重新构建的条目
                            is_reprocessed = fname in to_reprocess_files
                            tag = "（重新构建）" if is_reprocessed else ""
                            if err is None:
                                st.success(f'`{fname}`{tag}：{info}')
                            else:
                                # 失败文件给出明确的文字说明
                                st.error(f'`{fname}`{tag}：{err}')
                            if has_archive:
                                st.caption(f'压缩包 `{fname}` 的解压结果见下方条目')
        else:
            st.warning("请在右侧选择待上传的文件或拖拽文件夹。")


# ===================== Tab 2: 知识问答 =====================
with tab_query:
    st.markdown(f'{icon_md("message-circle", 20, THEME["primary"])}**检索增强问答**', unsafe_allow_html=True)

    qcol1, qcol2 = st.columns([3, 2])
    with qcol1:
        query = st.text_input("请输入问题", placeholder="例如：公司的成立时间和地址是什么？")
    with qcol2:
        mode = st.radio(
            "检索模式",
            options=["graph_query", "normal_query", "fusion_query"],
            format_func=lambda x: {
                "graph_query": "图谱检索 (graph_query)",
                "normal_query": "普通检索 (normal_query)",
                "fusion_query": "融合检索 (fusion_query)",
            }[x],
            horizontal=False,
        )

    with st.expander('高级检索参数', expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            top_k = st.slider("top_k（召回数量）", min_value=1, max_value=20, value=5)
        with c2:
            score_threshold = st.slider(
                "score_threshold（分数阈值）", min_value=0.0, max_value=1.0, value=0.5, step=0.05
            )
        with c3:
            subgraph_depth = st.slider(
                "subgraph_depth（子图深度，仅图谱/融合）", min_value=1, max_value=6, value=3
            )

    if st.button('提问', type="primary", disabled=not query.strip()):
        kn = get_knowledge_name()
        if not kn:
            st.error("请先在左侧边栏选择知识库。")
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

                answer = data.get("answer", "")
                chunks = data.get("chunks", [])

                st.markdown(f'#### {icon("message-circle", 16, THEME["primary"])} 回答', unsafe_allow_html=True)
                if answer.strip():
                    st.markdown(answer)
                else:
                    st.warning("模型未返回有效回答。")

                st.markdown(f'#### {icon("list", 16, THEME["primary"])} 检索片段', unsafe_allow_html=True)
                if chunks:
                    st.caption(f"共 {len(chunks)} 个片段")
                    for i, item in enumerate(chunks, start=1):
                        if isinstance(item, (list, tuple)) and len(item) >= 2:
                            text, score = item[0], item[1]
                        elif isinstance(item, dict):
                            text = item.get("text") or item.get("content", "")
                            score = item.get("score", 0)
                        else:
                            text, score = str(item), 0
                        with st.expander(f'片段 {i}　(score: {score:.4f})'):
                            st.write(text)
                else:
                    st.info("未检索到相关片段。")
            else:
                try:
                    err = resp.json().get("error_info", resp.text)
                except ValueError:
                    err = resp.text
                st.error(f"查询失败 (HTTP {resp.status_code})：{err}")


# ===================== Tab 3: 文件浏览与子图谱 =====================
with tab_files:
    st.markdown(f'{icon_md("folder-open", 20, THEME["primary"])}**浏览知识库文件、切分片段与子知识图谱**', unsafe_allow_html=True)

    col_f1, col_f2 = st.columns([1, 1])
    with col_f1:
        if st.button('刷新文件列表', use_container_width=True):
            st.session_state.pop("_files_cache", None)
    with col_f2:
        st.caption("点击按钮从后端拉取当前知识库的文件清单")

    kn = get_knowledge_name()
    if not kn:
        st.warning("请先在左侧边栏选择知识库。")
    else:
        if "_files_cache" not in st.session_state:
            with st.spinner("正在获取文件列表..."):
                resp = request("POST", "/list_files", json={"knowledge_name": kn}, timeout=60)
            if resp is None:
                st.session_state["_files_cache"] = []
            elif resp.status_code < 300:
                try:
                    files = resp.json()
                    if isinstance(files, list):
                        st.session_state["_files_cache"] = files
                    else:
                        st.session_state["_files_cache"] = []
                        st.error(f"响应格式异常：{resp.text}")
                except ValueError:
                    st.session_state["_files_cache"] = []
                    st.error(f"响应解析失败：{resp.text}")
            else:
                st.session_state["_files_cache"] = []
                try:
                    err = resp.json().get("error_info", resp.text)
                except ValueError:
                    err = resp.text
                st.error(f"获取文件列表失败 (HTTP {resp.status_code})：{err}")

        files = st.session_state.get("_files_cache", [])
        if not files:
            st.info("当前知识库暂无文件，或尚未拉取列表。")
        else:
            st.caption(f"共 {len(files)} 个文件")
            selected_file = st.selectbox("选择文件查看切分片段或子图谱", options=files)

            col_v1, col_v2 = st.columns([1, 1])
            with col_v1:
                btn_view_content = st.button('查看文件内容', type="primary", use_container_width=True)
            with col_v2:
                btn_view_subgraph = st.button('查看子图谱', type="secondary", use_container_width=True)

            if btn_view_content:
                if not selected_file:
                    st.warning("请选择一个文件。")
                else:
                    with st.spinner("正在查询文件切分片段..."):
                        resp = request(
                            "POST", "/query_file_content",
                            json={"file_name": selected_file, "knowledge_name": kn},
                            timeout=QUERY_TIMEOUT,
                        )
                    if resp is None:
                        pass
                    elif resp.status_code < 300:
                        try:
                            chunks = resp.json()
                        except ValueError:
                            chunks = []
                            st.error(f"响应解析失败：{resp.text}")

                        if isinstance(chunks, list) and chunks:
                            st.markdown(f'#### {icon("list", 16, THEME["primary"])} `{selected_file}` 切分片段', unsafe_allow_html=True)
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
                        elif isinstance(chunks, str):
                            st.error(f"查询失败：{chunks}")
                        else:
                            st.info("该文件暂无切分片段。")
                    else:
                        try:
                            err = resp.json().get("error_info", resp.text)
                        except ValueError:
                            err = resp.text
                        st.error(f"查询失败 (HTTP {resp.status_code})：{err}")

            if btn_view_subgraph:
                if not selected_file:
                    st.warning("请选择一个文件。")
                else:
                    with st.spinner("正在获取子知识图谱..."):
                        resp = request(
                            "POST", "/get_file_subgraph",
                            json={"file_name": selected_file, "knowledge_name": kn},
                            timeout=QUERY_TIMEOUT,
                        )
                    if resp is None:
                        pass
                    elif resp.status_code < 300:
                        try:
                            data = resp.json()
                        except ValueError:
                            data = {}
                            st.error(f"响应解析失败：{resp.text}")

                        nodes = data.get("nodes", [])
                        links = data.get("links", [])
                        meta = data.get("meta", {})

                        if nodes:
                            st.markdown(f'#### {icon("git-fork", 16, THEME["primary"])} 子知识图谱：{meta.get("file_name", selected_file)}', unsafe_allow_html=True)
                            st.caption(f"节点数: {meta.get('node_count', len(nodes))}  |  "
                                      f"边数: {meta.get('edge_count', len(links))}")
                            _render_graph(nodes, links, key_suffix=selected_file)
                        else:
                            st.info("该文件暂无子图谱数据。")
                    else:
                        try:
                            err_json = resp.json()
                            err = err_json.get("error") or err_json.get("detail") or err_json.get("error_info") or resp.text
                        except (ValueError, AttributeError):
                            err = resp.text
                        st.warning(f"获取子图谱失败 (HTTP {resp.status_code})：{err}")


# ===================== Tab 4: 图谱合并与管理 =====================
with tab_manage:
    st.markdown(f'{icon_md("git-merge", 20, THEME["primary"])}**子图谱合并与知识库管理**', unsafe_allow_html=True)

    # ── 子图谱合并面板 ──
    st.markdown(f'### {icon("git-merge", 16, THEME["primary"])} 子图谱合并', unsafe_allow_html=True)
    st.caption("勾选多个已生成的子知识图谱，执行实体对齐、关系去重与融合，生成统一合并图谱。")

    kb_list = st.session_state.get("kb_list", [])
    kb_names = [kb["knowledge_name"] for kb in kb_list]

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
    col_load1, col_load2 = st.columns([1, 3])
    with col_load1:
        if st.button('加载子图谱列表', key="load_subgraphs", type="secondary"):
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
    with col_load2:
        st.caption("点击按钮从后端拉取当前源知识库的所有子图谱")

    # 子图谱列表（始终展示区域，列表为空时显示提示）
    sg_list = st.session_state.get("subgraph_list", [])
    selected_sgs = []

    if sg_list:
        st.markdown("#### 可选子图谱")
        st.caption(f"共 {len(sg_list)} 个子图谱，勾选需要合并的子图谱（至少 2 个）")
        for sg in sg_list:
            col_s1, col_s2 = st.columns([3, 1])
            with col_s1:
                checked = st.checkbox(
                    f"{sg['file_name']}  ({sg.get('node_count', 0)}节点/{sg.get('edge_count', 0)}边)",
                    key=f"sg_{sg['file_name']}"
                )
            with col_s2:
                sg_fname = sg['file_name']
                view_key = f"view_sg_{sg_fname}"
                is_viewing = view_key in st.session_state
                btn_label = '收起' if is_viewing else '查看'
                if st.button(btn_label, key=f"view_btn_{sg_fname}"):
                    if is_viewing:
                        # 收起：清除查看状态并刷新
                        del st.session_state[view_key]
                        st.rerun()
                    else:
                        # 查看：获取子图谱数据，存入 session_state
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

    # 对齐策略与合并按钮（始终可见）
    st.markdown(f'#### {icon("settings", 16, THEME["primary"])} 合并设置', unsafe_allow_html=True)
    strategy = st.radio("实体对齐策略", ["精确匹配", "语义近似（可选）"], key="merge_strategy")
    strategy_val = "exact" if strategy == "精确匹配" else "semantic"

    selected_count = len(selected_sgs)
    st.caption(f"已选 {selected_count} 个子图谱" +
               ("（需至少选择 2 个才能合并）" if selected_count < 2 else " — 可执行合并"))

    if st.button('合并选中子图谱', type="primary",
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

            with st.spinner("正在合并子图谱并构建向量索引，可能需要较长时间..."):
                resp = request("POST", "/merge_subgraphs", json={
                    "source_knowledge_name": source_kb,
                    "file_names": selected_sgs,
                    "target_knowledge_name": target_kb,
                    "alignment_strategy": strategy_val,
                }, timeout=UPLOAD_TIMEOUT)

            if resp is None:
                pass
            elif resp.status_code < 300:
                try:
                    data = resp.json()
                    stats = data.get("stats", {})
                    st.success(
                        f"合并完成！  "
                        f"节点数: {stats.get('merged_node_count', 0)}  |  "
                        f"边数: {stats.get('merged_edge_count', 0)}  |  "
                        f"去重实体: {stats.get('dedup_entities', 0)}  |  "
                        f"来源子图谱: {stats.get('source_subgraphs', 0)}"
                    )
                    st.caption(f"合并结果已存入知识库：{target_kb}")
                    st.info("合并图谱已存入目标知识库主图，"
                           "可在「文件浏览与子图谱」Tab 中选择目标知识库的文件查看子图谱。")
                except ValueError:
                    st.success(f"合并完成：{resp.text}")
            else:
                try:
                    err = resp.json().get("error", resp.text)
                except (ValueError, AttributeError):
                    err = resp.text
                st.error(f"合并失败 (HTTP {resp.status_code})：{err}")

    st.divider()

    # ── 知识库管理面板 ──
    st.markdown(f'### {icon("trash-2", 16, THEME["danger"])} 知识库管理', unsafe_allow_html=True)
    st.warning(
        "此操作将删除：图谱、所有向量库集合、文档片段库，以及已上传的文件目录。"
        "操作不可恢复，请谨慎执行！"
    )

    confirm = st.checkbox("我已确认风险，继续执行删除", value=False)
    if st.button('删除图谱并清空知识库', type="primary", disabled=not confirm):
        kn = get_knowledge_name()
        if not kn:
            st.error("请先在左侧边栏选择知识库。")
        else:
            with st.spinner("正在删除图谱与知识库..."):
                resp = request(
                    "DELETE", "/delete_graph",
                    params={"knowledge_name": kn}, timeout=120,
                )
            if resp is None:
                pass
            elif resp.status_code < 300:
                try:
                    data = resp.json()
                    if data.get("message") == "ok":
                        st.success("知识库已成功清空。")
                        st.session_state["kb_list"] = []
                        st.session_state.pop("_files_cache", None)
                        st.session_state.pop("subgraph_list", None)
                    else:
                        st.success(f"操作完成：{data}")
                except ValueError:
                    st.success(f"操作完成：{resp.text}")
            else:
                try:
                    err = resp.json().get("error_info", resp.text)
                except ValueError:
                    err = resp.text
                st.error(f"删除失败 (HTTP {resp.status_code})：{err}")
