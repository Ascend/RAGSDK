# zlib 单副本守门：CPython zlib 扩展须先绑定系统 libz，再加载 paddle——
# 否则 paddle 的 .so 内嵌/捆绑的另一份 zlib 符号会被后续 import（requests →
# charset_normalizer → zlib 解压）抢先解析，触发 "inconsistent stream state"
# 或段错误。老入口的 zipfile 标准库导入顺序隐式承担此职责，重构后显式保留。
import zlib  # noqa: F401  仅用于控制加载时机，不直接使用
# Paddle 底层兼容导入：须早于 RAGSDK 相关模块加载。
from paddle.base import libpaddle
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
import sys

from jianghuai_app.archive_processing import ARCHIVE_EXTENSIONS
from jianghuai_app.upload_utils import _UPLOAD_ALLOWED_EXTENSIONS

sys.tracebacklimit = 1000

logger.remove(0)

logger.add(
    sink="app.log",
    enqueue=True,
    rotation="1 day",
    retention="7 day",
    encoding="utf-8",
    backtrace=True,
    diagnose=True,
    compression="zip",
)

logger.add(
    sink=sys.stdout,
    enqueue=True,
)

logger.success("start to run the server")

# 保留原启动预加载顺序：在日志配置后初始化共享配置、缓存及入库锁。
from jianghuai_app.runtime import _config_manager as _shared_config_manager
import jianghuai_app.multimodal_processing as _multimodal_processing
import jianghuai_app.resources as _resources
import jianghuai_app.pipelines as _pipelines
import jianghuai_app.ingestion_service as _ingestion_service

# 模型服务路由依赖共享配置，须在 runtime 初始化之后导入。
from jianghuai_app.routes.model_services import router as model_services_router
from jianghuai_app.routes.retrieval import router as retrieval_router
from jianghuai_app.routes.configuration import router as configuration_router
from jianghuai_app.routes.browsing import (
    file_router as file_browsing_router,
    knowledge_router as knowledge_browsing_router,
    subgraph_router as subgraph_browsing_router,
)
from jianghuai_app.routes.knowledge_management import (
    create_router as knowledge_create_router,
    delete_router as knowledge_delete_router,
)
from jianghuai_app.routes.deletion import (
    file_router as file_deletion_router,
    graph_router as graph_deletion_router,
)
from jianghuai_app.routes.ingestion import (
    action_router as action_ingestion_router,
    check_router as check_ingestion_router,
    pending_router as pending_ingestion_router,
    progress_router as progress_ingestion_router,
)
from jianghuai_app.routes.graph_management import (
    delete_router as graph_delete_router,
    merge_router as graph_merge_router,
    merged_list_router as merged_graph_list_router,
)
from jianghuai_app.routes.assets import router as assets_router
from jianghuai_app.routes.video_frames import router as video_frames_router
from jianghuai_app.routes.mineru_results import router as mineru_results_router
from jianghuai_app.routes.visual_lifecycle import router as visual_lifecycle_router
from jianghuai_app.routes.multimodal_query import router as multimodal_query_router
from jianghuai_app.routes.multimodal_query_auto import router as multimodal_query_auto_router
from jianghuai_app.retrieval_errors import install_retrieval_error_handlers

# --------------------------- API ---------------------------
app = FastAPI()
install_retrieval_error_handlers(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(progress_ingestion_router)

# 上传路由会加载上传解析服务及其并发信号量，保持在原并发状态的初始化位置导入。
from jianghuai_app.routes.upload import router as upload_router

# 诊断日志：启动时打印上传白名单，确认新代码已加载（用于排查 zip 被拒问题）
logger.info(f"[DIAG] _UPLOAD_ALLOWED_EXTENSIONS loaded {len(_UPLOAD_ALLOWED_EXTENSIONS)} extensions: "
            f"{sorted(_UPLOAD_ALLOWED_EXTENSIONS)}")
logger.info(f"[DIAG] ARCHIVE_EXTENSIONS = {sorted(ARCHIVE_EXTENSIONS)}")
logger.info(f"[DIAG] .zip in whitelist? {'.zip' in _UPLOAD_ALLOWED_EXTENSIONS}")

app.include_router(upload_router)
app.include_router(pending_ingestion_router)
app.include_router(action_ingestion_router)
app.include_router(model_services_router)
app.include_router(retrieval_router)
app.include_router(file_browsing_router)
app.include_router(check_ingestion_router)
app.include_router(graph_deletion_router)
app.include_router(knowledge_create_router)
app.include_router(knowledge_browsing_router)
app.include_router(knowledge_delete_router)
app.include_router(subgraph_browsing_router)
app.include_router(graph_merge_router)
app.include_router(configuration_router)
app.include_router(file_deletion_router)
app.include_router(graph_delete_router)
app.include_router(merged_graph_list_router)
app.include_router(assets_router)
app.include_router(video_frames_router)
app.include_router(mineru_results_router)
app.include_router(visual_lifecycle_router)
app.include_router(multimodal_query_router)
app.include_router(multimodal_query_auto_router)

if __name__ == '__main__':
    # 后端端口指定优先级：--port 命令行参数 > 环境变量 RAG_BACKEND_PORT > 默认 8039
    # （隔离测试场景：python dify_graph_jianghuai.py --port 8820）
    import argparse
    import os
    _parser = argparse.ArgumentParser(description="RAG demo backend")
    _parser.add_argument(
        "--port", type=int, default=int(os.environ.get("RAG_BACKEND_PORT", "8039")),
        help="后端服务端口（默认 8039；亦可由环境变量 RAG_BACKEND_PORT 指定）",
    )
    _args = _parser.parse_args()
    uvicorn.run(app, host="0.0.0.0", port=_args.port)
