import streamlit as st
import requests
from typing import Optional

st.set_page_config(page_title="江淮 GraphRAG 知识库", page_icon="📚", layout="wide")

API_BASE_DEFAULT = "http://localhost:8035"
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
        st.error(f"无法连接到后端服务：{url}，请确认服务已启动。")
    except requests.exceptions.Timeout:
        st.error(f"请求超时：{url}，请稍后重试。")
    except Exception as e:
        st.error(f"请求异常：{e}")
    return None


# --------------------------- 侧边栏：服务配置 ---------------------------
with st.sidebar:
    st.title("⚙️ 服务配置")
    st.session_state["api_base"] = st.text_input(
        "后端 API 地址", value=st.session_state.get("api_base", API_BASE_DEFAULT)
    )
    st.session_state["knowledge_name"] = st.text_input(
        "知识库名称", value=st.session_state.get("knowledge_name", "test"), placeholder="例如：test"
    )

    st.divider()
    st.caption("接口说明")
    st.markdown(
        """
        - `POST /upload_file?knowledge_name=xxx` 上传文件入库
        - `POST /graph_query`（body 含 knowledge_name）图谱检索问答
        - `POST /normal_query`（body 含 knowledge_name）向量+BM25 检索问答
        - `POST /fusion_query`（body 含 knowledge_name）图谱+向量融合问答
        - `POST /list_files`（body 含 knowledge_name）列出知识库内所有文件
        - `POST /query_file_content`（body 含 file_name + knowledge_name）查询文件切分片段
        - `DELETE /delete_graph?knowledge_name=xxx` 清空指定知识库
        """
    )

    st.divider()
    st.caption("运行命令")
    st.code("streamlit run streamlit_app.py", language="bash")


def get_knowledge_name() -> str:
    """获取侧边栏配置的知识库名称，为空时给出提示。"""
    return (st.session_state.get("knowledge_name") or "").strip()


# --------------------------- 主区域 ---------------------------
st.title("📚 江淮 GraphRAG 知识库前端")
st.caption("基于 dify_graph_jianghuai.py FastAPI 接口构建")

tab_upload, tab_query, tab_files, tab_manage = st.tabs(
    ["📤 文件上传", "💬 知识问答", "📂 文件浏览", "🗑️ 知识库管理"]
)


# 支持的文件扩展名
SUPPORTED_EXTS = {
    "txt", "md", "docx", "pdf", "pptx", "xlsx",
    "jpg", "jpeg", "png",
    "mp4", "avi", "mov", "mkv", "flv", "wmv", "webm",
}


def _filter_supported_files(files):
    """过滤出受支持的文件，跳过隐藏文件和无扩展名文件。

    浏览器拖拽文件夹时可能包含 .DS_Store 等系统文件，需过滤。
    """
    supported = []
    skipped = []
    for f in files:
        name = f.name
        # 跳过隐藏文件（.DS_Store、.gitkeep 等）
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


# ===================== Tab 1: 文件上传 =====================
with tab_upload:
    st.subheader("上传文件到知识库")
    st.caption(
        "支持类型：txt / md / docx / pdf / pptx / xlsx / jpg / jpeg / png / "
        "mp4 / avi / mov / mkv / flv / wmv / webm；非视频 ≤50MB，视频 ≤2GB。"
    )
    st.info(
        "💡 **多文件上传**：点击下方区域选择多个文件；"
        "**文件夹上传**：将整个文件夹拖拽到下方区域（浏览器会将目录内文件递归上传，保留相对路径）。"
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
            # 过滤出受支持的文件
            supported_files, skipped_files = _filter_supported_files(uploaded_files)

            if skipped_files:
                st.warning(f"已跳过 {len(skipped_files)} 个不支持的文件：{', '.join(skipped_files[:5])}{'...' if len(skipped_files) > 5 else ''}")

            if not supported_files:
                st.warning("没有可上传的受支持文件，请重新选择。")
            else:
                total_size = sum(f.size for f in supported_files) / 1024 / 1024
                st.info(f"待上传 {len(supported_files)} 个文件，共 {total_size:.2f} MB")
                with st.expander("文件清单", expanded=False):
                    for f in supported_files:
                        # 文件夹上传时 f.name 可能含路径（如 subdir/file.txt），原样展示以体现目录结构
                        size_mb = f.size / 1024 / 1024
                        st.write(f"- `{f.name}`  ({size_mb:.2f} MB)")

                if st.button("🚀 开始上传并构建图谱", type="primary", use_container_width=True):
                    kn = get_knowledge_name()
                    if not kn:
                        st.error("请先在左侧边栏填写知识库名称。")
                    else:
                        files = [("files", (f.name, f.getvalue())) for f in supported_files]
                        with st.spinner(f"正在批量上传 {len(supported_files)} 个文件与构建图谱，可能需要较长时间，请耐心等待..."):
                            resp = request(
                                "POST", "/upload_file", files=files,
                                params={"knowledge_name": kn}, timeout=UPLOAD_TIMEOUT,
                            )
                        if resp is None:
                            pass
                        elif resp.status_code < 300:
                            try:
                                data = resp.json()
                                summary = data.get("info", "")
                                details = data.get("details", [])
                                if summary:
                                    st.success(summary)
                                if details:
                                    st.markdown("#### 📋 各文件结果")
                                    for item in details:
                                        fname = item.get("file", "")
                                        info = item.get("info")
                                        err = item.get("error_info")
                                        if err is None:
                                            st.success(f"✅ `{fname}`：{info}")
                                        else:
                                            st.error(f"❌ `{fname}`：{err}")
                                elif not summary:
                                    st.success(f"上传成功：{data}")
                            except ValueError:
                                st.success(f"上传成功：{resp.text}")
                        else:
                            try:
                                err = resp.json().get("error_info", resp.text)
                            except ValueError:
                                err = resp.text
                            st.error(f"上传失败 (HTTP {resp.status_code})：{err}")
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
            st.error("请先在左侧边栏填写知识库名称。")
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


# ===================== Tab 3: 文件浏览 =====================
with tab_files:
    st.subheader("浏览知识库文件与切分片段")

    col_f1, col_f2 = st.columns([1, 1])
    with col_f1:
        if st.button("🔄 刷新文件列表", use_container_width=True):
            st.session_state.pop("_files_cache", None)

    with col_f2:
        st.caption("点击按钮从后端拉取当前知识库的文件清单")

    kn = get_knowledge_name()
    if not kn:
        st.warning("请先在左侧边栏填写知识库名称。")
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
            selected_file = st.selectbox("选择文件查看切分片段", options=files)
            if st.button("📄 查看文件内容", type="primary"):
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


# ===================== Tab 4: 知识库管理 =====================
with tab_manage:
    st.subheader("清空知识库与图谱")
    st.warning(
        "此操作将删除：图谱、所有向量库集合、文档片段库，以及已上传的文件目录。"
        "操作不可恢复，请谨慎执行！"
    )

    confirm = st.checkbox("我已确认风险，继续执行删除", value=False)
    if st.button("🗑️ 删除图谱并清空知识库", type="primary", disabled=not confirm):
        kn = get_knowledge_name()
        if not kn:
            st.error("请先在左侧边栏填写知识库名称。")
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
