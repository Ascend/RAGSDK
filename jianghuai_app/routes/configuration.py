"""运行时、文档切分及 Prompt 配置管理接口。"""

import json
from copy import deepcopy
from http import HTTPStatus
from typing import Any, Dict, Optional

from fastapi import APIRouter
from loguru import logger
from pydantic import BaseModel
from starlette.responses import JSONResponse

from ..pipelines import clear_pipeline_cache
from ..runtime import _config_manager


router = APIRouter()


class UpdateConfigParam(BaseModel):
    section: str
    data: Any


class ImportConfigParam(BaseModel):
    config: Dict[str, Any]


@router.post("/get_config")
async def get_config():
    """获取当前运行时服务配置（LLM/Reranker/Embedding/Multimodal/Video）。"""
    cfg = _config_manager.load_runtime_config()
    return JSONResponse(content=cfg)


@router.post("/update_config")
async def update_config(param: UpdateConfigParam):
    """更新指定 section 的运行时配置，校验后持久化并热生效。"""
    valid_sections = {"app", "llm", "reranker", "embedding", "multimodal", "video", "audio", "query_llm", "long_video"}
    if param.section not in valid_sections:
        return JSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"error": f"无效的 section: {param.section}，可选: {sorted(valid_sections)}"},
        )
    try:
        # 与当前配置合并后再保存（前端可能只发送部分字段）
        current = _config_manager.load_runtime_config()
        old_value = deepcopy(current.get(param.section))
        if isinstance(param.data, dict) and isinstance(current.get(param.section), dict):
            merged = deepcopy(current[param.section])
            _config_manager._deep_merge(merged, param.data)
        elif isinstance(param.data, list) and isinstance(current.get(param.section), list):
            merged = param.data  # 列表类型直接替换（LLM实例列表、视频服务列表）
        else:
            merged = param.data
        updated = _config_manager.save_runtime_config(param.section, merged)
        # 热更新：清缓存使下次请求使用新配置
        clear_pipeline_cache()
        logger.info(f"[配置变更] update_config section={param.section}")
        logger.info(f"[配置变更] 请求内容: {json.dumps(param.data, ensure_ascii=False)}")
        logger.info(f"[配置变更] 修改前: {json.dumps(old_value, ensure_ascii=False)}")
        logger.info(f"[配置变更] 修改后: {json.dumps(merged, ensure_ascii=False)}")
        logger.info(f"Runtime config updated: section={param.section}, pipeline cache cleared")
        return JSONResponse(content={"message": "ok", "updated_fields": [param.section]})
    except ValueError as e:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST, content={"error": str(e)})


@router.post("/reset_config")
async def reset_config(section: Optional[str] = None):
    """恢复运行时配置默认值。section=None 表示全部恢复。"""
    try:
        updated = _config_manager.reset_runtime_config(section)
        clear_pipeline_cache()
        return JSONResponse(content={
            "message": "ok",
            "reset": section or "all",
            "config": updated[section] if section else updated,
        })
    except ValueError as e:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST, content={"error": str(e)})


@router.post("/export_config")
async def export_config():
    """导出完整配置：运行时服务配置 + 文档切分配置 + 自定义 Prompt。"""
    cfg = _config_manager.load_runtime_config()
    cfg["splitters"] = _config_manager.load_chunk_config()
    cfg["prompts"] = _config_manager.load_prompts()
    return JSONResponse(content=cfg)


@router.post("/import_config")
async def import_config(param: ImportConfigParam):
    """导入完整配置文件（原子操作）。

    兼容旧版仅包含运行时服务配置的 ragsdk_config.json；新版额外支持
    splitters/chunk_config 与 prompts/prompt_config。

    原子性：先对全部待导入段做完整校验，任一失败则整份配置**一个字节都不写入**，
    避免出现「音频段被拒、但 LLM 段已生效」这类部分生效的混合态。
    """
    # 用 tuple 而非 set：保持固定顺序，导入日志与错误信息（哪一段先被校验到）可复现
    valid_runtime_sections = (
        "app", "llm", "reranker", "embedding",
        "multimodal", "video", "audio", "query_llm",
    )
    try:
        cfg = param.config

        runtime_payload = {
            section: cfg[section]
            for section in valid_runtime_sections
            if section in cfg
        }
        chunk_cfg = cfg.get("splitters", cfg.get("chunk_config"))
        prompts_cfg = cfg.get("prompts", cfg.get("prompt_config"))

        if not runtime_payload and chunk_cfg is None and prompts_cfg is None:
            return JSONResponse(
                status_code=HTTPStatus.BAD_REQUEST,
                content={"error": "未识别到可导入的配置项"},
            )

        # ① 全量预校验：任何一段不合法都在这里抛出，此时磁盘尚未被改动
        if runtime_payload:
            _config_manager.validate_runtime_config(runtime_payload)
        if chunk_cfg is not None:
            _config_manager.validate_chunk_config(chunk_cfg)
        prompt_warnings = []
        if prompts_cfg is not None:
            prompt_warnings = _config_manager.validate_prompts(prompts_cfg)

        # ② 全部通过，才开始写盘
        imported = []
        warnings = []
        if runtime_payload:
            _config_manager.import_runtime_config(runtime_payload)
            imported.extend(runtime_payload.keys())
        if chunk_cfg is not None:
            _config_manager.save_chunk_config(chunk_cfg)
            imported.append("splitters")
        if prompts_cfg is not None:
            _, prompt_warnings = _config_manager.save_prompts(prompts_cfg)
            warnings.extend(prompt_warnings)
            imported.append("prompts")

        clear_pipeline_cache()
        logger.info(f"[配置变更] import_config imported={imported}")
        return JSONResponse(content={"message": "ok", "imported": imported, "warnings": warnings})
    except ValueError as e:
        logger.warning(f"[配置变更] import_config 整体拒绝（未写入任何配置）: {e}")
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST, content={"error": str(e)})


@router.post("/get_chunk_config")
async def get_chunk_config():
    """获取当前文档切分参数配置。"""
    cfg = _config_manager.load_chunk_config()
    return JSONResponse(content={"splitters": cfg})


class UpdateChunkConfigParam(BaseModel):
    splitters: Dict[str, Any]


@router.post("/update_chunk_config")
async def update_chunk_config(param: UpdateChunkConfigParam):
    """更新文档切分参数配置。"""
    try:
        old_cfg = _config_manager.load_chunk_config()
        _config_manager.save_chunk_config(param.splitters)
        logger.info(f"[配置变更] update_chunk_config")
        logger.info(f"[配置变更] 请求内容: {json.dumps(param.splitters, ensure_ascii=False)}")
        logger.info(f"[配置变更] 修改前: {json.dumps(old_cfg, ensure_ascii=False)}")
        logger.info(f"[配置变更] 修改后: {json.dumps(_config_manager.load_chunk_config(), ensure_ascii=False)}")
        return JSONResponse(content={"message": "ok"})
    except ValueError as e:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST, content={"error": str(e)})


@router.post("/reset_chunk_config")
async def reset_chunk_config():
    """恢复文档切分参数默认值。"""
    _config_manager.reset_chunk_config()
    return JSONResponse(content={"message": "ok"})


@router.post("/get_prompts")
async def get_prompts():
    """获取当前自定义 Prompt 配置（含默认值）。"""
    prompts = _config_manager.load_prompts()
    return JSONResponse(content=prompts)


class UpdatePromptsParam(BaseModel):
    extraction: Optional[Dict[str, str]] = None
    retrieval: Optional[Dict[str, str]] = None


@router.post("/update_prompts")
async def update_prompts(param: UpdatePromptsParam):
    """更新自定义 Prompt 配置。返回 warnings 列表提示缺失必要变量的字段。"""
    data = {}
    if param.extraction:
        data["extraction"] = param.extraction
    if param.retrieval:
        data["retrieval"] = param.retrieval
    if not data:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST,
                           content={"error": "至少提供 extraction 或 retrieval 中的一个"})
    try:
        old_prompts = _config_manager.load_prompts()
        updated, warnings = _config_manager.save_prompts(data)
        logger.info(f"[配置变更] update_prompts")
        logger.info(f"[配置变更] 请求内容: {json.dumps(data, ensure_ascii=False)}")
        logger.info(f"[配置变更] 修改前: {json.dumps(old_prompts, ensure_ascii=False)}")
        logger.info(f"[配置变更] 修改后: {json.dumps(updated, ensure_ascii=False)}")
        if warnings:
            logger.info(f"[配置变更] 提示: {warnings}")
        return JSONResponse(content={"message": "ok", "warnings": warnings})
    except ValueError as e:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST, content={"error": str(e)})


@router.post("/reset_prompts")
async def reset_prompts():
    """恢复自定义 Prompt 默认值。"""
    _config_manager.reset_prompts()
    return JSONResponse(content={"message": "ok"})
