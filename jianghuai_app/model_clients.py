"""模型客户端的实例配置解析。"""

from typing import Any, Dict, List


def _resolve_tei_instances(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """按现有优先级解析并筛选 TEI 服务实例配置。"""
    # 优先使用非空实例列表，否则依次使用地址列表或单个地址。
    instances = config.get("instances") or [{
        "url": url,
        "model_name": config.get("model_name", ""),
        "token": config.get("token", ""),
    } for url in (config.get("urls") or ([config.get("url")] if config.get("url") else []))]
    # 仅筛选，不补写实例模型名；筛选为空时也不再回退到其他地址配置。
    return [
        item for item in instances
        if item.get("url") and (item.get("model_name") or config.get("model_name"))
    ]
