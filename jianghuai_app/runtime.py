"""应用共享配置及配置生效日志，供各业务模块复用。"""

import json
import os
from typing import Any, Dict

from loguru import logger

from mx_rag.graphrag.config_manager import ConfigManager


# 由启动文件在日志配置完成后首次导入，沿用原配置初始化时机。
WORK_DIR = os.environ.get("RAGSDK_WORK_DIR", "./data")
_config_manager = ConfigManager(work_dir=WORK_DIR)


def _get_app_config() -> Dict[str, Any]:
    return _config_manager.get_app_config()


def _get_global_token() -> str:
    return _get_app_config().get("token", "")


def _get_opengauss_config() -> Dict[str, str]:
    return _get_app_config().get("opengauss", {})


def _get_milvus_url() -> str:
    return _get_app_config().get("milvus", {}).get("url", "./data/milvus.db")


# 配置生效日志：仅在配置值变化时打印一次，避免高频调用刷屏。
_last_logged_config: Dict[str, Any] = {}


def _log_config_if_changed(tag: str, cfg_dict: Any) -> None:
    """配置值变化时打印一次生效日志，便于测试时确认控制台修改已真正生效。"""
    if _last_logged_config.get(tag) != cfg_dict:
        _last_logged_config[tag] = cfg_dict
        logger.info(f"[{tag}] {json.dumps(cfg_dict, ensure_ascii=False)}")
