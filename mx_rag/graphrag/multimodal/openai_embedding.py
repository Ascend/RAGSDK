import base64
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Literal

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.create_embedding_response import CreateEmbeddingResponse
from openai._types import NOT_GIVEN, NotGiven


class OpenAIEmbedding:
    """统一的文本和图像 Embedding 接口，基于 vLLM Chat Embeddings API。"""

    SUPPORTED_IMAGE_FORMATS = frozenset({'jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp'})
    DEFAULT_INSTRUCTION = "Represent the user's input."
    MAX_CONCURRENT = 32

    def __init__(self, url: str, model_name: str):
        self.url = url
        self.model_name = model_name
        self._client: OpenAI | None = None

    # ── 客户端（懒加载） ──
    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(api_key="EMPTY", base_url=self.url)
        return self._client

    # ── 静态工具方法 ──
    @staticmethod
    def create_chat_embeddings(
        client: OpenAI,
        *,
        messages: list[ChatCompletionMessageParam],
        model: str,
        encoding_format: Literal["base64", "float"] | NotGiven = NOT_GIVEN,
        continue_final_message: bool = False,
        add_special_tokens: bool = False,
    ) -> CreateEmbeddingResponse:
        """vLLM Chat Embeddings API（OpenAI Embeddings API 的扩展）。"""
        return client.post(
            "/embeddings",
            cast_to=CreateEmbeddingResponse,
            body={
                "messages": messages,
                "model": model,
                "encoding_format": encoding_format,
                "continue_final_message": continue_final_message,
                "add_special_tokens": add_special_tokens,
            },
        )

    @staticmethod
    def encode_image_to_base64(image_path: str) -> str:
        """将本地图片文件编码为 data:image 格式的 Base64 字符串。"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片文件不存在: {image_path}")

        _, ext = os.path.splitext(image_path)
        image_format = ext.lower().lstrip('.') or 'png'

        if image_format not in OpenAIEmbedding.SUPPORTED_IMAGE_FORMATS:
            raise ValueError(f"不支持的图片格式: {image_format}")

        with open(image_path, 'rb') as f:
            base64_encoded = base64.b64encode(f.read()).decode('utf-8')

        return f"data:image/{image_format};base64,{base64_encoded}"

    # ── 构建消息 ──
    @staticmethod
    def _resolve_image_url(image: str) -> str:
        """将 image 统一转为 data:image/...;base64,... 格式的 URL。

        支持三种输入：
        - data:image/...;base64,...  → 直接返回
        - 本地文件路径                → 调用 encode_image_to_base64 编码
        - 纯 base64 字符串（无前缀）   → 自动补全 data:image/jpeg;base64, 前缀
        """
        if image.startswith("data:"):
            return image
        # 纯 base64 字符串：长度超阈值，或非真实文件路径且不以图片扩展名结尾
        if len(image) > 4096 or (
            not os.path.exists(image) and not any(
                image.lower().endswith(f".{fmt}") for fmt in OpenAIEmbedding.SUPPORTED_IMAGE_FORMATS
            )
        ):
            return f"data:image/jpeg;base64,{image}"
        return OpenAIEmbedding.encode_image_to_base64(image)

    @staticmethod
    def _build_image_messages(image: str) -> list[ChatCompletionMessageParam]:
        """image 可以是本地文件路径、data:image URI、或纯 base64 字符串。"""
        image_url = OpenAIEmbedding._resolve_image_url(image)
        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": OpenAIEmbedding.DEFAULT_INSTRUCTION}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": ""},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": ""}],
            },
        ]

    @staticmethod
    def _build_text_messages(text: str) -> list[ChatCompletionMessageParam]:
        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": OpenAIEmbedding.DEFAULT_INSTRUCTION}],
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": text}],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": ""}],
            },
        ]

    # ── 并发执行 ──
    def _embed_concurrent(self, items: list, build_messages_fn) -> list:
        """通过线程池并发请求，保持输入顺序，N 个输入返回 N 个 embedding。"""
        if not items:
            return []

        client = self._get_client()
        results = [None] * len(items)

        def _embed(item):
            messages = build_messages_fn(item)
            response = self.create_chat_embeddings(
                client,
                messages=messages,
                model=self.model_name,
                encoding_format="float",
                continue_final_message=True,
                add_special_tokens=True,
            )
            return response.data[0].embedding

        max_workers = min(len(items), self.MAX_CONCURRENT)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(_embed, item): idx
                for idx, item in enumerate(items)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()

        return [r for r in results if r is not None]

    # ── 公开接口 ──
    def run_image(self, images: List[str]) -> list:
        """每张图片独立构建 conversation，返回各图片的 embedding。"""
        return self._embed_concurrent(images, self._build_image_messages)

    def run_text(self, texts: List[str]) -> list:
        """每段文本独立构建 conversation，返回各文本的 embedding。"""
        return self._embed_concurrent(texts, self._build_text_messages)