"""模型服务连接测试的公共调用和响应处理。"""

from typing import Optional

from starlette.responses import JSONResponse

from mx_rag.llm import LLMParameterConfig, Text2TextLLM
from mx_rag.utils import ClientParam

from .runtime import _get_global_token


def _test_response(success: bool, message: str) -> JSONResponse:
    """测试连接接口的统一响应包装：{"success": bool, "message": str}。"""
    return JSONResponse(content={"success": success, "message": message})


def _test_llm_connection(url: str, model_name: str, token: Optional[str]) -> JSONResponse:
    """使用已规范化的地址发送最小模型请求，异常交由调用接口处理。"""
    llm = Text2TextLLM(
        base_url=url,
        model_name=model_name,
        token=token or _get_global_token(),
        client_param=ClientParam(timeout=15, use_http=True),
        llm_config=LLMParameterConfig(max_tokens=16, temperature=0.1),
    )
    resp = llm.chat("ping", llm_config=llm.llm_config)
    if resp:
        return _test_response(True, f"连接成功，模型已响应（{len(resp)} 字符）")
    return _test_response(False, "服务可达但模型无响应，请检查模型名称、token 与接口路径")
