"""独立视觉向量客户端；本阶段不接入上传或查询运行链路。"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx
from loguru import logger
from PIL import Image, UnidentifiedImageError

from mx_rag.utils.common import MAX_IMAGE_PIXELS, MB


MAX_IMAGE_BYTES = 50 * MB
MAX_BATCH_IMAGES = 16
MAX_ENCODE_SIDE = 1024
VISUAL_EMBEDDING_PROTOCOLS = ("auto", "vllm", "clip")


class VisualEmbeddingConfigError(ValueError):
    """视觉服务配置缺失或不合法。"""


class VisualEmbeddingInputError(ValueError):
    """输入图片不符合视觉编码条件。"""


class VisualEmbeddingServiceError(RuntimeError):
    """视觉服务不可用或返回不合法响应。"""


@dataclass(frozen=True)
class VisualEmbeddingSettings:
    url: str
    model_id: str
    token: str = field(default="", repr=False)
    timeout: float = 60.0
    protocol: str = "auto"

    @classmethod
    def from_multimodal_config(cls, config: dict) -> "VisualEmbeddingSettings":
        url = config.get("visual_embedding_url", "")
        model_id = config.get("visual_embedding_model_id", "")
        token = config.get("visual_embedding_token", "")
        timeout = config.get("visual_embedding_timeout", 60)
        protocol = config.get("visual_embedding_protocol", "auto")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise VisualEmbeddingConfigError("请配置完整的视觉 Embedding 服务地址")
        if not isinstance(model_id, str) or not model_id.strip() or len(model_id) > 256:
            raise VisualEmbeddingConfigError("请配置视觉模型标识")
        if not isinstance(token, str) or len(token) > 128:
            raise VisualEmbeddingConfigError("视觉 Embedding token 不合法")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= 300:
            raise VisualEmbeddingConfigError("视觉 Embedding 超时须为 1～300 秒")
        if not isinstance(protocol, str) or protocol not in VISUAL_EMBEDDING_PROTOCOLS:
            raise VisualEmbeddingConfigError("视觉 Embedding 协议须为 auto、vllm 或 clip")
        return cls(
            url=url.strip(),
            model_id=model_id.strip(),
            token=token,
            timeout=float(timeout),
            protocol=protocol,
        )


def _encode_image(data: bytes) -> str:
    if not isinstance(data, bytes) or not data or len(data) > MAX_IMAGE_BYTES:
        raise VisualEmbeddingInputError("图片为空或超过 50 MiB")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise VisualEmbeddingInputError("仅支持 JPEG/PNG 图片")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise VisualEmbeddingInputError("图片像素数超出限制")
            image.load()
            normalized = image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise VisualEmbeddingInputError("无法解码图片") from exc
    normalized.thumbnail((MAX_ENCODE_SIDE, MAX_ENCODE_SIDE), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    normalized.save(output, format="JPEG", quality=85)
    return base64.b64encode(output.getvalue()).decode("ascii")


class VisualEmbeddingClient:
    """对接 CLIP `/encode` 或 vLLM `/v1/embeddings` 图片向量协议。"""

    def __init__(self, settings: VisualEmbeddingSettings, *, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self.transport = transport
        self._dimension: int | None = None

    def _resolve_protocol(self) -> str:
        if self.settings.protocol != "auto":
            return self.settings.protocol
        # 网关/推理平台常在标准端点前加部署前缀，例如
        # /v2/infer/<uuid>/v1/embeddings；自动模式按路径后缀判断，
        # 不能匹配时会话失败并提示显式配置 visual_embedding_protocol。
        path = urlsplit(self.settings.url).path.rstrip("/")
        return "vllm" if path.endswith("/v1/embeddings") else "clip"

    def _warn_auto_protocol_failure(self, protocol: str, exc: Exception) -> None:
        if self.settings.protocol == "auto":
            logger.warning(
                "视觉 Embedding 自动协议识别为 {}，但服务请求失败；请确认地址路径后缀"
                "（/v1/embeddings 对应 vllm，/encode 对应 clip），或显式配置 "
                "visual_embedding_protocol=auto|vllm|clip。原始错误: {}",
                protocol,
                exc,
            )

    def embed_images(self, images: list[bytes]) -> list[list[float]]:
        if not isinstance(images, list) or not 1 <= len(images) <= MAX_BATCH_IMAGES:
            raise VisualEmbeddingInputError(f"单次必须传入 1～{MAX_BATCH_IMAGES} 张图片")
        blobs = [_encode_image(data) for data in images]
        headers = {"Authorization": f"Bearer {self.settings.token}"} if self.settings.token else {}
        protocol = self._resolve_protocol()
        try:
            with httpx.Client(timeout=self.settings.timeout, transport=self.transport) as client:
                if protocol == "vllm":
                    bodies = []
                    for blob in blobs:
                        payload = {
                            "model": self.settings.model_id,
                            "encoding_format": "float",
                            "messages": [{"role": "user", "content": [{
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{blob}"},
                            }]}],
                        }
                        response = client.post(self.settings.url, json=payload, headers=headers)
                        response.raise_for_status()
                        bodies.append(response.json())
                    data = [body["data"][0] for body in bodies]
                else:
                    payload = {
                        "data": [{"blob": blob} for blob in blobs],
                        "parameters": {"drop_image_content": True},
                    }
                    response = client.post(self.settings.url, json=payload, headers=headers)
                    response.raise_for_status()
                    body = response.json()
                    data = body.get("data") if isinstance(body, dict) else None
        except (httpx.HTTPError, ValueError) as exc:
            self._warn_auto_protocol_failure(protocol, exc)
            raise VisualEmbeddingServiceError("视觉 Embedding 服务调用失败") from exc
        except (KeyError, IndexError, TypeError) as exc:
            self._warn_auto_protocol_failure(protocol, exc)
            raise VisualEmbeddingServiceError("视觉 Embedding 服务返回无效向量") from exc
        if not isinstance(data, list) or len(data) != len(images):
            raise VisualEmbeddingServiceError("视觉 Embedding 服务返回数量不匹配")
        vectors = []
        for item in data:
            values = item.get("embedding") if isinstance(item, dict) else None
            if not isinstance(values, list) or not values:
                raise VisualEmbeddingServiceError("视觉 Embedding 服务返回无效向量")
            try:
                vector = [float(value) for value in values]
            except (TypeError, ValueError) as exc:
                raise VisualEmbeddingServiceError("视觉 Embedding 服务返回无效向量") from exc
            if not all(math.isfinite(value) for value in vector):
                raise VisualEmbeddingServiceError("视觉 Embedding 服务返回非有限向量")
            if self._dimension is None:
                self._dimension = len(vector)
            if len(vector) != self._dimension:
                raise VisualEmbeddingServiceError("视觉 Embedding 服务返回向量维度不一致")
            vectors.append(vector)
        return vectors

    def embed_image(self, image: bytes) -> list[float]:
        return self.embed_images([image])[0]
