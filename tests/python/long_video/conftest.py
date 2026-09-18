"""长视频帧资产测试夹具。

1. 隔离 runtime 工作目录，避免污染仓库 ./data；
2. stub ``mx_rag.graphrag``（其 __init__ 会拉起 graphrag_pipeline → 文档加载器
   → paddleocr 等重依赖，本机/CI 无对应昇腾环境时无法导入；生产容器环境
   不受影响）。本目录所有测试对 ``_config_manager`` 均 monkeypatch 为桩对象，
   不依赖真实 ConfigManager 行为。
"""

import os
import sys
import tempfile
import types

# 须在导入 jianghuai_app.*（其内部 import runtime）之前设置
os.environ.setdefault(
    "RAGSDK_WORK_DIR",
    os.path.join(tempfile.gettempdir(), "lv_frames_test_workdir"),
)


def _stub_graphrag() -> None:
    if "mx_rag.graphrag" in sys.modules:
        return
    pkg = types.ModuleType("mx_rag.graphrag")
    cm = types.ModuleType("mx_rag.graphrag.config_manager")

    class _StubConfigManager:
        def __init__(self, work_dir=None):
            pass

        def get_long_video_config(self):
            return {}

        def get_multimodal_config(self):
            return {}

        def get_app_config(self):
            return {}

        def load_prompts(self):
            return {}

    cm.ConfigManager = _StubConfigManager
    pkg.config_manager = cm
    sys.modules["mx_rag.graphrag"] = pkg
    sys.modules["mx_rag.graphrag.config_manager"] = cm


def _stub_app_heavy() -> None:
    """stub 依赖 sentence_transformers / paddleocr 的应用层模块。

    被测对象（multimodal_rag 的 _normalize_source/_asset_url、documents 的
    _prepare_texts_and_metadata、long_video、frame_assets）均不依赖这些
    模块的真实实现；生产容器环境不受影响。
    """
    if "jianghuai_app.model_clients" not in sys.modules:
        mc = types.ModuleType("jianghuai_app.model_clients")
        mc.get_reranker = lambda: None
        mc.get_embedding = lambda: None
        mc.get_embedding_dim = lambda: 768
        mc._query_llm_answer = lambda *a, **k: ""
        sys.modules["jianghuai_app.model_clients"] = mc
    if "jianghuai_app.retrieval" not in sys.modules:
        rt = types.ModuleType("jianghuai_app.retrieval")
        rt.retrieve_similarity_docs = lambda *a, **k: []
        rt._rerank_contexts = lambda *a, **k: []
        sys.modules["jianghuai_app.retrieval"] = rt
    if "mx_rag.document" not in sys.modules:
        doc_pkg = types.ModuleType("mx_rag.document")
        loader_mod = types.ModuleType("mx_rag.document.loader")
        for name in ("DocxLoader", "CsvLoader", "PowerPointLoader", "MarkdownLoader",
                     "ImageLoader", "XlsLoader", "XlsxLoader", "PdfLoader"):
            setattr(loader_mod, name, type(name, (), {}))
        splitter_mod = types.ModuleType("mx_rag.document.splitter")
        splitter_mod.MarkdownTextSplitter = type("MarkdownTextSplitter", (), {})
        splitter_mod.MarkdownTableSplitter = type("MarkdownTableSplitter", (), {})
        doc_pkg.LoaderMng = type("LoaderMng", (), {})
        doc_pkg.loader = loader_mod
        doc_pkg.splitter = splitter_mod
        sys.modules["mx_rag.document"] = doc_pkg
        sys.modules["mx_rag.document.loader"] = loader_mod
        sys.modules["mx_rag.document.splitter"] = splitter_mod


_stub_graphrag()
_stub_app_heavy()
