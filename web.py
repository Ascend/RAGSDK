import streamlit as st
import streamlit.components.v1 as components
import requests
from typing import Optional

st.set_page_config(page_title="江淮 GraphRAG 知识库", page_icon="📚", layout="wide")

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
    st.title("⚙️ 服务配置")
    st.session_state["api_base"] = st.text_input(
        "后端 API 地址", value=st.session_state.get("api_base", API_BASE_DEFAULT)
    )

    # 连接测试按钮
    if st.button("🔗 测试后端连接", use_container_width=True):
        test_url = f"{api_base()}/list_knowledge_bases"
        st.info(f"正在测试: {test_url}")
        try:
            resp = get_session().post(test_url, json={}, timeout=10)
            if resp.status_code < 300:
                st.success(f"✅ 连接成功！后端响应正常 (HTTP {resp.status_code})")
                try:
                    data = resp.json()
                    kb_count = len(data.get("knowledge_bases", []))
                    st.caption(f"后端返回 {kb_count} 个知识库")
                except ValueError:
                    st.caption(f"后端响应: {resp.text[:200]}")
            else:
                st.error(f"❌ 连接成功但返回错误 (HTTP {resp.status_code}): {resp.text[:200]}")
        except requests.exceptions.ConnectionError:
            st.error(f"❌ 无法连接到 {test_url}\n"
                     f"请确认后端已启动且地址正确。")
        except Exception as e:
            st.error(f"❌ 连接异常: {e}")

    st.divider()
    st.header("📚 知识图谱数据库")

    # 加载知识库列表
    if "kb_list" not in st.session_state:
        st.session_state["kb_list"] = []
    if st.button("🔄 刷新知识库列表", use_container_width=True) or not st.session_state["kb_list"]:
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
                st.caption(f"📄 文档数: {kb.get('document_count', 0)}  |  "
                           f"ID: {kb.get('knowledge_id', '')}")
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

    with st.expander("➕ 新建数据库"):
        with st.form("create_kb_form"):
            new_name = st.text_input("数据库名称（字母/数字/下划线）", "")
            submitted = st.form_submit_button("确认创建")
            if submitted and new_name:
                resp = request("POST", "/create_knowledge_base",
                               json={"knowledge_name": new_name}, timeout=30)
                if resp is not None:
                    if resp.status_code < 300:
                        st.session_state["kb_create_msg"] = ("success", f"✅ 数据库 '{new_name}' 创建成功！")
                        st.session_state["kb_list"] = []
                        st.rerun()
                    else:
                        try:
                            err = resp.json().get("error", resp.text)
                        except ValueError:
                            err = resp.text
                        st.session_state["kb_create_msg"] = ("error", f"❌ 创建失败：{err}")
                        st.rerun()
            elif submitted and not new_name:
                st.session_state["kb_create_msg"] = ("error", "请输入数据库名称")
                st.rerun()

    st.divider()
    st.caption("接口说明")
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
st.title("📚 江淮 GraphRAG 知识库前端")
st.caption("基于 dify_graph_jianghuai.py FastAPI 接口构建 · 支持多模态解析、子图谱可视化与图谱合并")

tab_upload, tab_query, tab_files, tab_manage = st.tabs(
    ["📤 文件上传", "💬 知识问答", "📂 文件浏览与子图谱", "🔗 图谱合并与管理"]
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


def _render_graph(nodes: list, links: list, key_suffix: str = ""):
    """使用 pyvis 渲染交互式知识图谱。"""
    try:
        from pyvis.network import Network as PyvisNetwork
    except ImportError:
        st.error("缺少 pyvis 依赖，请运行：pip install pyvis")
        return

    net = PyvisNetwork(height="500px", width="100%", directed=True,
                       bgcolor="#1a1a2e", font_color="white")

    # 按来源文件着色
    file_colors = {}
    color_palette = ["#4fc3f7", "#81c784", "#ffb74d", "#e57373",
                     "#ba68c8", "#4db6ac", "#fff176", "#90a4ae"]

    for node in nodes:
        attrs = node.get("attributes", {})
        file_id = attrs.get("file_id", "")
        # 取第一个 file_id 作为着色依据
        first_file = file_id.split(",")[0] if file_id else "default"
        if first_file not in file_colors:
            file_colors[first_file] = color_palette[len(file_colors) % len(color_palette)]
        title_text = "<br>".join(f"{k}: {v}" for k, v in attrs.items())
        net.add_node(node["name"], label=node["name"],
                     color=file_colors[first_file], title=title_text)

    for link in links:
        net.add_edge(link["source"], link["target"],
                     label=link.get("relation", ""),
                     title=link.get("relation", ""))

    try:
        html = net.generate_html(notebook=False)
        # 不使用 key 参数（部分 Streamlit 版本不支持 components.html(key=...)）
        # 通过在 HTML 中注入唯一注释确保不同图谱内容不同，触发 iframe 刷新
        import uuid
        unique_marker = f"<!-- graph_id: {key_suffix}_{uuid.uuid4().hex[:8]} -->"
        html = html.replace("</body>", f"{unique_marker}</body>", 1) if "</body>" in html else unique_marker + html
        components.html(html, height=550)
    except Exception as e:
        st.error(f"图谱渲染失败：{e}")


# ===================== Tab 1: 文件上传 =====================
with tab_upload:
    st.subheader("上传文件到知识库")
    st.caption(
        "支持类型：txt / md / docx / pdf / pptx / xlsx / jpg / jpeg / png / "
        "mp4 / avi / mov / mkv / flv / wmv / webm / **zip / tar / gz / tgz**；"
        "非视频 ≤50MB，视频 ≤2GB。压缩包自动解压。"
    )
    st.info(
        "💡 **多文件上传**：可混合上传不同类型文件；"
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
                with st.expander("文件清单", expanded=False):
                    for f in supported_files:
                        size_mb = f.size / 1024 / 1024
                        st.write(f"- `{f.name}`  ({size_mb:.2f} MB)")

                # 诊断提示：显示当前后端地址
                st.caption(f"📌 当前后端地址: `{api_base()}`  |  知识库: `{get_knowledge_name() or '(未选择)'}`")

                if st.button("🚀 开始上传并构建图谱", type="primary", use_container_width=True):
                    kn = get_knowledge_name()
                    if not kn:
                        st.error("请先在左侧边栏选择或创建知识库。")
                    else:
                        total = len(supported_files)
                        progress_bar = st.progress(0, text=f"准备上传 {total} 个文件...")
                        all_details = []
                        success_count = 0

                        for idx, f in enumerate(supported_files):
                            pct = idx / total
                            progress_bar.progress(
                                pct,
                                text=f"正在上传 [{idx + 1}/{total}]: {f.name} "
                                     f"({f.size / 1024 / 1024:.2f} MB)"
                            )
                            # 逐文件上传，支持实时进度反馈
                            files = [("files", (f.name, f.getvalue()))]
                            resp = request(
                                "POST", "/upload_file", files=files,
                                params={"knowledge_name": kn}, timeout=UPLOAD_TIMEOUT,
                            )
                            if resp is not None and resp.status_code < 300:
                                try:
                                    data = resp.json()
                                    details = data.get("details", [])
                                    all_details.extend(details)
                                    file_ok = sum(
                                        1 for d in details if d.get("error_info") is None
                                    )
                                    success_count += file_ok
                                except ValueError:
                                    all_details.append({
                                        "file": f.name, "info": resp.text, "error_info": None
                                    })
                                    success_count += 1
                            else:
                                err_msg = "连接失败"
                                if resp is not None:
                                    try:
                                        resp_json = resp.json()
                                        # 后端 /upload_file 返回 {info, details}，
                                        # 逐文件错误在 details[i].error_info 中
                                        details = resp_json.get("details", [])
                                        if details:
                                            # 取第一个 detail 的 error_info
                                            err_msg = details[0].get("error_info") or \
                                                     resp_json.get("error_info") or \
                                                     resp_json.get("error") or \
                                                     resp_json.get("detail") or \
                                                     resp.text
                                        else:
                                            err_msg = resp_json.get("error_info") or \
                                                     resp_json.get("error") or \
                                                     resp_json.get("detail") or \
                                                     resp.text
                                    except (ValueError, AttributeError):
                                        err_msg = resp.text
                                all_details.append({
                                    "file": f.name, "info": None,
                                    "error_info": f"上传失败 (HTTP {resp.status_code if resp else 'N/A'}) "
                                                  f"[后端地址: {api_base()}]: {err_msg}"
                                })

                            progress_bar.progress(
                                (idx + 1) / total,
                                text=f"已完成 [{idx + 1}/{total}]: {f.name}"
                            )

                        progress_bar.empty()
                        st.success(f"批量上传完成：{success_count}/{total} 成功")

                        # 展示各文件结果
                        st.markdown("#### 📋 各文件结果")
                        for item in all_details:
                            fname = item.get("file", "")
                            info = item.get("info")
                            err = item.get("error_info")
                            has_archive = item.get("archive_details", False)
                            if err is None:
                                st.success(f"✅ `{fname}`：{info}")
                            else:
                                st.error(f"❌ `{fname}`：{err}")
                            if has_archive:
                                st.caption(f"📦 压缩包 `{fname}` 的解压结果见下方条目")
        else:
            st.warning("请在右侧选择待上传的文件或拖拽文件夹。")


# ===================== Tab 2: 知识问答 =====================
with tab_query:
    st.subheader("检索增强问答")

    qcol1, qcol2 = st.columns([3, 2])
    with qcol1:
        query = st.text_input("请输入问题", placeholder="例如：公司的成立时间和地址是什么？")
    with qcol2:
        mode = st.radio(
            "检索模式",
            options=["graph_query", "normal_query", "fusion_query"],
            format_func=lambda x: {
                "graph_query": "🕸️ 图谱检索 (graph_query)",
                "normal_query": "📄 普通检索 (normal_query)",
                "fusion_query": "🔀 融合检索 (fusion_query)",
            }[x],
            horizontal=False,
        )

    with st.expander("高级检索参数", expanded=False):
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

    if st.button("🔍 提问", type="primary", disabled=not query.strip()):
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

                st.markdown("#### 📝 回答")
                if answer.strip():
                    st.markdown(answer)
                else:
                    st.warning("模型未返回有效回答。")

                st.markdown("#### 📑 检索片段")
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
                        with st.expander(f"片段 {i}　(score: {score:.4f})"):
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
    st.subheader("浏览知识库文件、切分片段与子知识图谱")

    col_f1, col_f2 = st.columns([1, 1])
    with col_f1:
        if st.button("🔄 刷新文件列表", use_container_width=True):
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
                btn_view_content = st.button("📄 查看文件内容", type="primary", use_container_width=True)
            with col_v2:
                btn_view_subgraph = st.button("🔗 查看子图谱", type="secondary", use_container_width=True)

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
                            st.markdown(f"#### 📑 `{selected_file}` 切分片段")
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
                            st.markdown(f"#### 🔗 子知识图谱：{meta.get('file_name', selected_file)}")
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
    st.subheader("子图谱合并与知识库管理")

    # ── 子图谱合并面板 ──
    st.markdown("### 🔗 子图谱合并")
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
        if st.button("📋 加载子图谱列表", key="load_subgraphs", type="secondary"):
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
                        st.success(f"✅ 加载成功，共 {len(loaded)} 个子图谱")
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
                btn_label = "🔒 收起" if is_viewing else "👁️ 查看"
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
                        st.markdown(f"##### 🔗 {sg_fname} 子知识图谱")
                        st.caption(f"节点数: {len(nodes)}  |  边数: {len(links)}")
                        _render_graph(nodes, links, key_suffix=f"view_{sg_fname}")
                    else:
                        st.info("该文件暂无子图谱数据。")

            if checked:
                selected_sgs.append(sg_fname)
    else:
        st.info("暂无子图谱数据。请先点击「加载子图谱列表」，或先在「文件上传」Tab 上传文件构建图谱。")

    # 对齐策略与合并按钮（始终可见）
    st.markdown("#### 合并设置")
    strategy = st.radio("实体对齐策略", ["精确匹配", "语义近似（可选）"], key="merge_strategy")
    strategy_val = "exact" if strategy == "精确匹配" else "semantic"

    selected_count = len(selected_sgs)
    st.caption(f"已选 {selected_count} 个子图谱" +
               ("（需至少选择 2 个才能合并）" if selected_count < 2 else " — 可执行合并"))

    if st.button("🔗 合并选中子图谱", type="primary",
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
                        f"✅ 合并完成！  "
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
    st.markdown("### 🗑️ 知识库管理")
    st.warning(
        "此操作将删除：图谱、所有向量库集合、文档片段库，以及已上传的文件目录。"
        "操作不可恢复，请谨慎执行！"
    )

    confirm = st.checkbox("我已确认风险，继续执行删除", value=False)
    if st.button("🗑️ 删除图谱并清空知识库", type="primary", disabled=not confirm):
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
