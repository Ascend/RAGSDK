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

    st.divider()
    st.caption("接口说明")
    st.markdown(
        """
        - `POST /upload_file` 上传文件入库
        - `POST /graph_query` 图谱检索问答
        - `POST /normal_query` 向量+BM25 检索问答
        - `POST /fusion_query` 图谱+向量融合问答
        - `DELETE /dify/delete_graph` 清空知识库
        """
    )

    st.divider()
    st.caption("运行命令")
    st.code("streamlit run streamlit_app.py", language="bash")


# --------------------------- 主区域 ---------------------------
st.title("📚 江淮 GraphRAG 知识库前端")
st.caption("基于 dify_graph_jianghuai.py FastAPI 接口构建")

tab_upload, tab_query, tab_manage = st.tabs(
    ["📤 文件上传", "💬 知识问答", "🗑️ 知识库管理"]
)


# ===================== Tab 1: 文件上传 =====================
with tab_upload:
    st.subheader("上传文件到知识库")
    st.caption(
        "支持类型：txt / md / docx / pdf / pptx / xlsx / jpg / jpeg / png / "
        "mp4 / avi / mov / mkv / flv / wmv / webm；非视频 ≤50MB，视频 ≤2GB"
    )

    col_u1, col_u2 = st.columns([3, 1])
    with col_u2:
        use_old = st.checkbox("使用旧版接口 (/uploadfile_old)", value=False)
        uploaded = st.file_uploader(
            "选择文件",
            type=["txt", "md", "docx", "pdf", "pptx", "xlsx",
                  "jpg", "jpeg", "png",
                  "mp4", "avi", "mov", "mkv", "flv", "wmv", "webm"],
            label_visibility="collapsed",
        )

    with col_u1:
        if uploaded is not None:
            st.info(f"已选择：`{uploaded.name}`  ({uploaded.size / 1024 / 1024:.2f} MB)")
            if st.button("🚀 开始上传并构建图谱", type="primary", use_container_width=True):
                files = {"file": (uploaded.name, uploaded.getvalue())}
                endpoint = "/uploadfile_old" if use_old else "/upload_file"
                with st.spinner("文件上传与图谱构建中，可能需要较长时间，请耐心等待..."):
                    resp = request("POST", endpoint, files=files, timeout=UPLOAD_TIMEOUT)
                if resp is None:
                    pass
                elif resp.status_code < 300:
                    try:
                        data = resp.json()
                        if "info" in data:
                            st.success(data["info"])
                        elif "error_info" in data:
                            st.error(data["error_info"])
                        else:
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
            st.warning("请在右侧选择待上传的文件。")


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
        payload = {
            "query": query.strip(),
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


# ===================== Tab 3: 知识库管理 =====================
with tab_manage:
    st.subheader("清空知识库与图谱")
    st.warning(
        "此操作将删除：图谱、所有向量库集合、文档片段库，以及已上传的文件目录。"
        "操作不可恢复，请谨慎执行！"
    )

    confirm = st.checkbox("我已确认风险，继续执行删除", value=False)
    if st.button("🗑️ 删除图谱并清空知识库", type="primary", disabled=not confirm):
        with st.spinner("正在删除图谱与知识库..."):
            resp = request("DELETE", "/dify/delete_graph", timeout=120)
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