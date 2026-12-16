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
    """导入完整配置文件。

    兼容旧版仅包含运行时服务配置的 ragsdk_config.json；新版额外支持
    splitters/chunk_config 与 prompts/prompt_config。
    """
    valid_runtime_sections = {"app", "llm", "reranker", "embedding", "multimodal", "video", "audio", "query_llm"}
    imported = []
    warnings = []
    try:
        cfg = param.config
        for section in valid_runtime_sections:
            if section in cfg:
                _config_manager.save_runtime_config(section, cfg[section])
                imported.append(section)

        chunk_cfg = cfg.get("splitters", cfg.get("chunk_config"))
        if chunk_cfg is not None:
            _config_manager.save_chunk_config(chunk_cfg)
            imported.append("splitters")

        prompts_cfg = cfg.get("prompts", cfg.get("prompt_config"))
        if prompts_cfg is not None:
            _, prompt_warnings = _config_manager.save_prompts(prompts_cfg)
            warnings.extend(prompt_warnings)
            imported.append("prompts")

        if not imported:
            return JSONResponse(
                status_code=HTTPStatus.BAD_REQUEST,
                content={"error": "未识别到可导入的配置项"},
            )

        clear_pipeline_cache()
        logger.info(f"[配置变更] import_config imported={imported}")
        return JSONResponse(content={"message": "ok", "imported": imported, "warnings": warnings})
    except ValueError as e:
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
