import streamlit as st
import streamlit.components.v1 as components
import time

# -----------------------------------------------------------------------------
# 0. 页面基础配置与 State 初始化
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="江淮 GraphRAG 知识库系统",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "dark"


# -----------------------------------------------------------------------------
# 1. JS 注入：左上角控制台按钮 + 右上角平齐圆形主题切换按钮
# -----------------------------------------------------------------------------
def inject_top_bar_buttons():
    is_dark = st.session_state.theme_mode == "dark"
    
    bg_color = "#161b22" if is_dark else "#ffffff"
    text_color = "#f1f5f9" if is_dark else "#0f172a"
    border_color = "#262d3d" if is_dark else "#e2e8f0"
    
    # 太阳/月亮 SVG 图标
    sun_svg = """<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"></circle><line x1="12" y1="1" x2="12" y2="3"></line><line x1="12" y1="21" x2="12" y2="23"></line><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line><line x1="1" y1="12" x2="3" y2="12"></line><line x1="21" y1="12" x2="23" y2="12"></line><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line></svg>"""
    moon_svg = """<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>"""
    icon_svg = sun_svg if is_dark else moon_svg

    components.html(f"""
    <script>
        const parentDoc = window.parent.document;

        // 1. 左上角控制台按钮
        let sidebarBtn = parentDoc.getElementById('custom-sidebar-toggle-btn');
        if (!sidebarBtn) {{
            sidebarBtn = parentDoc.createElement('button');
            sidebarBtn.id = 'custom-sidebar-toggle-btn';
            sidebarBtn.innerHTML = `
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="margin-right:6px;vertical-align:middle;"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><line x1="9" y1="3" x2="9" y2="21"></line></svg>
                <span>控制台</span>
            `;
            parentDoc.body.appendChild(sidebarBtn);
        }}
        sidebarBtn.style.cssText = `
            position: fixed;
            top: 14px;
            left: 16px;
            z-index: 999999;
            background-color: {bg_color};
            color: {text_color};
            border: 1px solid {border_color};
            border-radius: 6px;
            padding: 6px 14px;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.03em;
            cursor: pointer;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12);
            transition: all 0.2s ease;
            display: flex;
            align-items: center;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        `;
        sidebarBtn.onclick = () => {{
            const selectors = [
                '[data-testid="stSidebarCollapsedControl"] button',
                '[data-testid="stSidebarCollapseButton"] button',
                'button[aria-label="Expand sidebar"]',
                'button[aria-label="Close sidebar"]',
                '[data-testid="stHeader"] button'
            ];
            for (const selector of selectors) {{
                const nativeBtn = parentDoc.querySelector(selector);
                if (nativeBtn) {{
                    nativeBtn.click();
                    break;
                }}
            }}
        }};

        // 2. 右上角圆形主题切换按钮
        let themeBtn = parentDoc.getElementById('custom-theme-toggle-btn');
        if (!themeBtn) {{
            themeBtn = parentDoc.createElement('button');
            themeBtn.id = 'custom-theme-toggle-btn';
            parentDoc.body.appendChild(themeBtn);
        }}
        themeBtn.innerHTML = `{icon_svg}`;
        themeBtn.title = "{'切换至日间模式' if is_dark else '切换至夜间模式'}";
        themeBtn.style.cssText = `
            position: fixed;
            top: 14px;
            right: 20px;
            z-index: 999999;
            width: 32px;
            height: 32px;
            border-radius: 50%;
            background-color: {bg_color};
            color: {text_color};
            border: 1px solid {border_color};
            cursor: pointer;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12);
            transition: all 0.2s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 0;
        `;
        themeBtn.onmouseover = () => {{
            themeBtn.style.borderColor = '#3b82f6';
            themeBtn.style.color = '#3b82f6';
        }};
        themeBtn.onmouseout = () => {{
            themeBtn.style.borderColor = '{border_color}';
            themeBtn.style.color = '{text_color}';
        }};

        // 隐藏触发器按钮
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

        themeBtn.onclick = () => {{
            if (hideBtn) {{
                hideBtn.click();
            }}
        }};
    </script>
    """, height=0, width=0)


# -----------------------------------------------------------------------------
# 2. 日/夜间模式 CSS —— CSS 自定义属性 + JS 动态切换变量值
#    核心思路：CSS 规则一次注入（用 var() 引用动态变量），
#    主题切换时 JS 只更新 :root 上的 CSS 变量值，无需重新注入样式。
# -----------------------------------------------------------------------------
def inject_custom_css():
    is_dark = st.session_state.theme_mode == "dark"

    # -- CSS 规则（只使用 var() 占位，永不硬编码颜色值）------------------------
    css_content = """/* 全局背景与文字 */
[data-testid="stAppViewContainer"] {
    background-color: var(--bg-main) !important;
    color: var(--text-primary) !important;
}
[data-testid="stDecoration"], [data-testid="stToolbar"], footer {
    display: none !important;
}
[data-testid="stHeader"], .stAppHeader {
    background: transparent !important;
}

/* 隐藏原生折叠按钮 */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"] {
    opacity: 0 !important;
    pointer-events: none !important;
}

/* 主画布边距 */
.main .block-container {
    padding-top: 3.6rem !important;
    padding-bottom: 3rem !important;
    max-width: 1280px;
}

/* 卡片容器 */
[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid var(--border-color) !important;
    border-radius: 8px !important;
    box-shadow: var(--card-shadow) !important;
    background-color: var(--bg-card) !important;
    padding: 1.25rem !important;
    margin-bottom: 0.85rem !important;
    transition: border-color 0.2s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: var(--accent-color) !important;
}

/* 侧边栏样式 */
[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-color) !important;
}
.sidebar-brand {
    padding-left: 80px;
    padding-bottom: 1rem;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid var(--border-color);
}
.sidebar-brand-title {
    font-size: 0.875rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.sidebar-brand-sub {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 2px;
}

/* Header Dash Card 统一样式 */
.brand-header-card {
    background: var(--header-grad);
    border: 1px solid var(--border-color);
    border-radius: 8px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.25rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.brand-title-group {
    display: flex;
    align-items: center;
    gap: 12px;
}
.brand-icon {
    width: 38px;
    height: 38px;
    background: var(--btn-hover-bg);
    border: 1px solid var(--accent-44);
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--accent-color);
}
.brand-title {
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0;
}
.brand-subtitle {
    font-size: 0.8rem;
    color: var(--text-secondary);
    margin-top: 2px;
}
.metric-badge-group {
    display: flex;
    gap: 10px;
    align-items: center;
}
.metric-badge {
    background: var(--badge-bg);
    border: 1px solid var(--border-color);
    border-radius: 6px;
    padding: 6px 14px;
    min-width: 90px;
}
.metric-badge .num {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.1;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
}
.metric-badge .label {
    font-size: 0.65rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 3px;
    display: flex;
    align-items: center;
    gap: 4px;
}
.status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background-color: #10b981;
    box-shadow: 0 0 8px #10b981;
}

/* Tab 选项卡卡片 */
[data-testid="stTab"] {
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    color: var(--text-secondary) !important;
    padding: 6px 16px !important;
    border-radius: 6px !important;
    border: 1px solid transparent !important;
    background-color: transparent !important;
    transition: all 0.15s ease;
}
[data-testid="stTab"][aria-selected="true"] {
    color: var(--accent-color) !important;
    background-color: var(--btn-hover-bg) !important;
    border-color: var(--accent-55) !important;
}

/* =====================================================================
   修复：精准定位并强制同步输入框/下拉框在日间/夜间模式下的颜色
   ===================================================================== */

/* 1. BaseWeb 输入/文本域容器 */
div[data-baseweb="input"],
div[data-baseweb="base-input"],
div[data-baseweb="textarea"] {
    background-color: var(--bg-input) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 6px !important;
}

/* 2. 强制覆盖底层 input/textarea 文字颜色 */
div[data-baseweb="base-input"] input,
div[data-baseweb="base-input"] div,
div[data-baseweb="textarea"] textarea,
[data-testid="stSelectbox"] input,
[data-testid="stMultiselect"] input {
    background-color: transparent !important;
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
}

div[data-baseweb="base-input"] input::placeholder,
div[data-baseweb="textarea"] textarea::placeholder {
    color: var(--text-muted) !important;
}

/* ---- 文本输入框 ---- */
[data-testid="stTextInput"] {
    border-color: var(--border-color) !important;
}
[data-testid="stTextInput"] div[data-baseweb="base-input"] {
    background-color: var(--bg-input) !important;
    border-color: var(--border-color) !important;
}
[data-testid="stTextInput"] label {
    color: var(--text-primary) !important;
}

/* ---- 下拉选择框（覆盖 BaseWeb Select 全嵌套层级）---- */
[data-testid="stSelectbox"] {
    border-color: var(--border-color) !important;
}
[data-testid="stSelectbox"] > div {
    background-color: var(--bg-input) !important;
    border-color: var(--border-color) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] {
    background-color: var(--bg-input) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: var(--bg-input) !important;
    border-color: var(--border-color) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] span,
[data-testid="stSelectbox"] [data-baseweb="select"] div {
    color: var(--text-primary) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] input {
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] svg {
    fill: var(--text-primary) !important;
    color: var(--text-primary) !important;
}

/* ---- 多选下拉框 ---- */
[data-testid="stMultiselect"] {
    border-color: var(--border-color) !important;
}
[data-testid="stMultiselect"] > div {
    background-color: var(--bg-input) !important;
    border-color: var(--border-color) !important;
}
[data-testid="stMultiselect"] [data-baseweb="select"] {
    background-color: var(--bg-input) !important;
}
[data-testid="stMultiselect"] [data-baseweb="select"] > div {
    background-color: var(--bg-input) !important;
    border-color: var(--border-color) !important;
}
[data-testid="stMultiselect"] [data-baseweb="select"] span,
[data-testid="stMultiselect"] [data-baseweb="select"] div {
    color: var(--text-primary) !important;
}
[data-testid="stMultiselect"] [data-baseweb="select"] input {
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
}

/* 多选标签 */
span[data-baseweb="tag"] {
    background-color: var(--btn-hover-bg) !important;
    border: 1px solid var(--accent-44) !important;
    border-radius: 4px !important;
}
span[data-baseweb="tag"] span {
    color: var(--accent-color) !important;
}

/* 下拉菜单面板（portal 层，全局匹配） */
div[data-baseweb="popover"], ul[role="listbox"], div[data-baseweb="menu"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    color: var(--text-primary) !important;
}
div[data-baseweb="popover"] div {
    color: var(--text-primary) !important;
}
li[role="option"] {
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
}
li[role="option"]:hover, li[role="option"][aria-selected="true"] {
    background-color: var(--btn-hover-bg) !important;
    color: var(--accent-color) !important;
}

/* ---- 文本输入框 (React Aria / stTextInput 1.6+ 真实结构) ---- */
[data-testid="stTextInput"] [data-testid="stTextInputRootElement"] {
    background-color: var(--bg-input) !important;
    border-color: var(--border-color) !important;
}
[data-testid="stTextInput"] [data-testid="stTextInputRootElement"]:focus-within {
    border-color: var(--accent-color) !important;
}
[data-testid="stTextInput"] input {
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
}
[data-testid="stTextInput"] input::placeholder {
    color: var(--text-muted) !important;
    -webkit-text-fill-color: var(--text-muted) !important;
}

/* ---- 下拉选择框 (React Aria / .react-aria-ComboBox 真实结构) ---- */
[data-testid="stSelectbox"] .react-aria-ComboBox > div {
    background-color: var(--bg-input) !important;
    border-color: var(--border-color) !important;
}
[data-testid="stSelectbox"] .react-aria-ComboBox > div:focus-within {
    border-color: var(--accent-color) !important;
}
[data-testid="stSelectbox"] input {
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
}

/* ---- 多选下拉框 (stMultiSelect 真实结构) ---- */
[data-testid="stMultiSelect"] > div > div > div:has(input) {
    background-color: var(--bg-input) !important;
    border-color: var(--border-color) !important;
}
[data-testid="stMultiSelect"] > div > div > div:has(input):focus-within {
    border-color: var(--accent-color) !important;
}
[data-testid="stMultiSelect"] input {
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
}
[data-testid="stMultiSelect"] input::placeholder {
    color: var(--text-muted) !important;
    -webkit-text-fill-color: var(--text-muted) !important;
}

/* ---- 下拉选项弹出面板 (portal 层 [role="listbox"] 真实结构) ---- */
[role="listbox"] {
    background-color: var(--bg-card) !important;
}
:has(> [role="listbox"]) {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15) !important;
}
[role="listbox"] [role="option"] {
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
}
[role="listbox"] [role="option"][aria-selected="true"],
[role="listbox"] [role="option"]:hover {
    background-color: var(--btn-hover-bg) !important;
    color: var(--accent-color) !important;
}

/* ---- 文件拖拽框 ---- */
[data-testid="stFileUploader"] section {
    background-color: var(--bg-input) !important;
    border: 1px dashed var(--border-color) !important;
    border-radius: 8px !important;
}
[data-testid="stFileUploader"] section * {
    color: var(--text-secondary) !important;
}
[data-testid="stFileUploader"] section button {
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
}
[data-testid="stFileUploader"] section button:hover {
    border-color: var(--accent-color) !important;
    color: var(--accent-color) !important;
}

/* ---- 单选框组件 ---- */
[data-testid="stRadio"] label {
    color: var(--text-primary) !important;
}
[data-testid="stRadio"] div[role="radiogroup"] > label {
    background-color: transparent !important;
}

/* ---- 气泡框 ---- */
div[data-testid="stPopoverBody"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15) !important;
}

/* ---- 按钮组件 ---- */
.stButton > button {
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    background-color: var(--btn-bg) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover {
    border-color: var(--accent-color) !important;
    color: var(--accent-color) !important;
    background-color: var(--btn-hover-bg) !important;
}
.stButton > button[kind="primary"] {
    background-color: var(--accent-color) !important;
    color: #ffffff !important;
    border: none !important;
}

/* ---- Markdown 文案强制颜色映射 ---- */
.stMarkdown, .stMarkdown p, label, .stLabel p {
    color: var(--text-primary) !important;
}
.stCaption, .stCaption p {
    color: var(--text-muted) !important;
}

/* ---- 滑块 (Slider) 组件 ---- */
[data-testid="stSlider"] label {
    color: var(--text-primary) !important;
}

/* ---- Expander 展开组件 ---- */
[data-testid="stExpander"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    color: var(--text-primary) !important;
}

/* =====================================================================
   二次修复：精准同步单选/内联代码/Popover按钮/虚拟下拉面板主题色
   ===================================================================== */

/* ---- 单选框选项文字（实为 <p>，emotion 硬编码夜间色） ---- */
[data-testid="stRadio"] p,
[data-testid="stRadio"] [data-testid="stRadioOption"] p,
[data-testid="stRadio"] [data-testid="stWidgetLabel"] p {
    color: var(--text-primary) !important;
}

/* ---- Markdown 内联代码（如画布标题中的 `xxx.pdf`）背景硬编码夜间色 ---- */
:not(pre) > code {
    background-color: var(--badge-bg) !important;
    color: var(--accent-color) !important;
    padding: 0.1em 0.35em !important;
    border-radius: 3px !important;
    border: 1px solid var(--border-color) !important;
}

/* ---- Popover 触发按钮（清除当前文档节点 / 重置整库数据库） ---- */
button[data-testid="stPopoverButton"],
[data-testid="stPopoverButton"] button {
    background-color: var(--btn-bg) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
}
button[data-testid="stPopoverButton"]:hover,
[data-testid="stPopoverButton"] button:hover {
    background-color: var(--btn-hover-bg) !important;
    border-color: var(--accent-color) !important;
    color: var(--accent-color) !important;
}

/* ---- 下拉框虚拟滚动弹出面板（ul[data-testid="stSelectboxVirtualDropdown"] 及其包裹层） ----
   该面板被 portal 直挂到 body 下，且每一层包裹 div 仅包含此弹层，
   故可用 :has() 安全命中全部包裹层，不影响应用主体其它容器。 */
[data-testid="stSelectboxVirtualDropdown"],
div:has([data-testid="stSelectboxVirtualDropdown"]) {
    background-color: var(--bg-card) !important;
    border-color: var(--border-color) !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"],
[data-testid="stSelectboxVirtualDropdown"] li {
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"],
[data-testid="stSelectboxVirtualDropdown"] li:hover {
    background-color: var(--btn-hover-bg) !important;
    color: var(--accent-color) !important;
}"""

    # -- 两套 CSS 变量值 ------------------------------------------------
    import json
    if is_dark:
        vars_value = {
            "bg-main":       "#0b0e14",
            "bg-card":       "#161b22",
            "bg-input":      "#0b0e14",
            "bg-sidebar":    "#11151c",
            "border-color":  "#262d3d",
            "text-primary":  "#f1f5f9",
            "text-secondary":"#94a3b8",
            "text-muted":    "#64748b",
            "accent-color":  "#3b82f6",
            "accent-44":     "#3b82f644",
            "accent-55":     "#3b82f655",
            "badge-bg":      "#0b0e14",
            "btn-hover-bg":  "rgba(59, 130, 246, 0.1)",
            "card-shadow":   "0 4px 20px rgba(0, 0, 0, 0.25)",
            "header-grad":   "linear-gradient(180deg, #161b22 0%, #11151c 100%)",
            "btn-bg":        "#1f242d",
        }
    else:
        vars_value = {
            "bg-main":       "#f8fafc",
            "bg-card":       "#ffffff",
            "bg-input":      "#ffffff",
            "bg-sidebar":    "#f1f5f9",
            "border-color":  "#e2e8f0",
            "text-primary":  "#0f172a",
            "text-secondary":"#475569",
            "text-muted":    "#94a3b8",
            "accent-color":  "#2563eb",
            "accent-44":     "#2563eb44",
            "accent-55":     "#2563eb55",
            "badge-bg":      "#f1f5f9",
            "btn-hover-bg":  "rgba(37, 99, 235, 0.08)",
            "card-shadow":   "0 2px 12px rgba(0, 0, 0, 0.04)",
            "header-grad":   "linear-gradient(180deg, #ffffff 0%, #f1f5f9 100%)",
            "btn-bg":        "#ffffff",
        }

    # -- 注入：只创建一次 <style>，每次 run 仅更新 CSS 变量值 -------------------
    escaped_css = css_content.replace("\\", "\\\\").replace("`", "\\`")
    vars_json   = json.dumps(vars_value)

    components.html(f"""<!DOCTYPE html>
<html>
<head>
<script>
(function() {{
    var parentDoc = window.parent.document;
    var root = parentDoc.documentElement;

    // 1. 仅首次创建 <style> 标签（CSS 规则不包含硬编码颜色，永远有效）
    var styleId = 'custom-theme-css-v2';
    var styleEl = parentDoc.getElementById(styleId);
    if (!styleEl) {{
        styleEl = parentDoc.createElement('style');
        styleEl.id = styleId;
        styleEl.textContent = `{escaped_css}`;
        parentDoc.head.appendChild(styleEl);
    }}

    // 2. 每次 run 都更新 :root 上的 CSS 自定义属性值（实现主题切换）
    var vars = {vars_json};
    for (var key in vars) {{
        root.style.setProperty('--' + key, vars[key]);
    }}
}})();
</script>
</head>
<body></body>
</html>
""", height=0, width=0)


# -----------------------------------------------------------------------------
# 3. 侧边栏结构
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">GraphRAG Core</div>
            <div class="sidebar-brand-sub">Engine Settings & Parameters</div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("##### 服务 Endpoint")
    api_url = st.text_input("后端 API 地址", value="http://localhost:8000/api/v1", label_visibility="collapsed")
    
    if st.button("测试后端连接", use_container_width=True):
        with st.spinner("握手中..."):
            time.sleep(0.3)
            st.toast("API 连接正常 [200 OK]")

    st.divider()

    st.markdown("##### 推理模型参数")
    st.selectbox("LLM 引擎", ["DeepSeek-R1", "GPT-4o-mini", "Qwen-2.5-72B"])
    st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)


# -----------------------------------------------------------------------------
# 4. 主区域 Header 标题与数据 Banner
# -----------------------------------------------------------------------------
st.markdown("""
    <div class="brand-header-card">
        <div class="brand-title-group">
            <div class="brand-icon">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"></polygon><polyline points="2 17 12 22 22 17"></polyline><polyline points="2 12 12 17 22 12"></polyline></svg>
            </div>
            <div>
                <div class="brand-title">江淮 GraphRAG 知识图谱系统</div>
                <div class="brand-subtitle">多模态解析 · 实体提取 · 混合路径检索</div>
            </div>
        </div>
        <div class="metric-badge-group">
            <div class="metric-badge">
                <div class="num">12</div>
                <div class="label">FILES</div>
            </div>
            <div class="metric-badge">
                <div class="num">1,482</div>
                <div class="label">NODES</div>
            </div>
            <div class="metric-badge">
                <div class="num" style="color: #10b981;">ONLINE</div>
                <div class="label"><span class="status-dot"></span>ENGINE</div>
            </div>
        </div>
    </div>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 5. 核心 Tab 功能区
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(["文件上传", "知识检索与问答", "子图谱浏览", "图谱合并管理"])

# Tab 1: 文件上传
with tab1:
    with st.container(border=True):
        st.markdown("##### 数据导入")
        st.caption("支持 PDF, DOCX, TXT, PNG, MP4 等格式，系统将自动切片并建立实体关联图谱。")
        
        uploaded_files = st.file_uploader(
            "拖拽或选择文件", 
            accept_multiple_files=True,
            type=["pdf", "docx", "txt", "png", "jpg"],
            label_visibility="collapsed"
        )
        
        col1, col2 = st.columns([1, 4])
        with col1:
            start_btn = st.button("构建子图谱", type="primary", use_container_width=True)

    if start_btn:
        if not uploaded_files:
            st.warning("请先上传至少一个文件。")
        else:
            with st.container(border=True):
                st.markdown("##### 构建状态追踪")
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for percent_complete in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(percent_complete + 1)
                    if percent_complete < 40:
                        status_text.text("[1/3] 提取多模态文本与图像元素...")
                    elif percent_complete < 80:
                        status_text.text("[2/3] 调用 LLM 提取实体与关系三元组...")
                    else:
                        status_text.text("[3/3] 写入数据节点至数据库...")
                
                st.success("构建完成：关联节点已成功写入图数据库。")

# Tab 2: 知识问答
with tab2:
    with st.container(border=True):
        st.markdown("##### 智能混合检索")
        
        c1, c2 = st.columns([3, 1])
        with c1:
            user_query = st.text_input("查询表达式", placeholder="输入查询问题，例如：江淮汽车在 2025 年的核心研发方向是什么？", label_visibility="collapsed")
        with c2:
            search_mode = st.selectbox("检索策略", ["Hybrid 融合检索", "Graph 拓扑检索", "Vector 向量检索"], label_visibility="collapsed")
        
        ask_btn = st.button("执行查询", type="primary")

    if ask_btn and user_query:
        with st.container(border=True):
            st.markdown("##### 检索推理响应")
            st.markdown("""
            根据图谱实体关系链（`江淮汽车` -> `2025战略` -> `新能源智驾平台`）以及文档切片分析：
            
            1. **新能源与智能化转化**：重点打造新一代纯电平台，强化软件定义汽车能力。
            2. **生态协同**：深化与产业链上下游企业的图谱化合作，推进高阶辅助驾驶落地。
            """)
            
            with st.expander("源数据节点溯源 (JSON)", expanded=False):
                st.json({
                    "retrieved_nodes": ["江淮汽车", "新能源战略", "智能网联"],
                    "similarity_score": 0.92,
                    "source_doc": "2025_战略规划初稿.pdf"
                })

# Tab 3: 文件浏览与子图谱
with tab3:
    col_left, col_right = st.columns([1, 2])
    
    with col_left:
        with st.container(border=True):
            st.markdown("##### 数据库索引列表")
            st.text_input("过滤文件...", label_visibility="collapsed")
            
            selected_file = st.radio(
                "选择目标文件",
                ["2025_战略规划初稿.pdf", "新能源车载系统架构图.png", "供应链供应商名录.docx"],
                label_visibility="collapsed"
            )
            
            st.divider()
            with st.popover("清除当前文档节点", use_container_width=True):
                st.markdown("**高危确认**：此操作将清理该文件对应的图谱节点。")
                if st.button("确认删除文件数据", type="primary", key="del_file_btn"):
                    st.toast("已清除目标关联节点")

    with col_right:
        with st.container(border=True):
            st.markdown(f"##### 子图谱拓扑画布：`{selected_file}`")
            bg_canvas = "#0b0e14" if st.session_state.theme_mode == "dark" else "#f8fafc"
            border_canvas = "#262d3d" if st.session_state.theme_mode == "dark" else "#e2e8f0"
            st.markdown(f"""
            <div style="background-color: {bg_canvas}; height: 320px; border-radius: 6px; display: flex; flex-direction: column; justify-content: center; align-items: center; color: #3b82f6; font-family: monospace; font-size: 0.85rem; border: 1px solid {border_canvas};">
                <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" style="margin-bottom:12px;opacity:0.7;"><circle cx="18" cy="5" r="3"></circle><circle cx="6" cy="12" r="3"></circle><circle cx="18" cy="19" r="3"></circle><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"></line><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"></line></svg>
                <div>[ GRAPH CANVAS RENDER AREA ]</div>
                <div style="font-size: 0.72rem; color: #64748b; margin-top: 6px;">Nodes: 128 | Edges: 342</div>
            </div>
            """, unsafe_allow_html=True)
            
            st.caption("交互提示：支持节点拖拽与滚轮缩放。")

# Tab 4: 图谱合并与管理
with tab4:
    with st.container(border=True):
        st.markdown("##### 图谱拓扑合并")
        st.multiselect("选择需要合并的子图谱：", ["图谱_战略规划", "图谱_技术架构", "图谱_供应链"], default=["图谱_战略规划", "图谱_技术架构"])
        st.button("执行图谱融合", type="primary")

    with st.container(border=True):
        st.markdown("##### 数据库维护")
        st.caption("全库高危擦除操作。")
        
        with st.popover("重置整库数据库", use_container_width=True):
            st.markdown("##### 高危确认")
            st.error("此操作将完全抹除 Neo4j 与向量数据库中的数据。")
            confirm_input = st.text_input("请输入 'DELETE' 确认：")
            if st.button("确认抹除整库", type="primary", disabled=(confirm_input != "DELETE")):
                st.success("数据库已归零重置。")


# -----------------------------------------------------------------------------
# 隐藏触发器按钮（放在最后，确保 DOM 中存在）
# -----------------------------------------------------------------------------
if st.button("toggle_theme_trigger_btn", key="hidden_theme_btn"):
    st.session_state.theme_mode = "light" if st.session_state.theme_mode == "dark" else "dark"
    st.rerun()

# 注入自定义按钮与样式（必须在隐藏按钮之后）
inject_top_bar_buttons()
inject_custom_css()