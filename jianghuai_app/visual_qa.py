"""多模态问答编排：纯视觉召回 + 关联资料定向读取 + 单次 VLM 回答。"""

from __future__ import annotations

import base64
import io
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import httpx
from PIL import Image, UnidentifiedImageError

from mx_rag.utils.common import MAX_IMAGE_PIXELS

from .media_store import MediaAssetStore, MediaStoreError
from .resources import get_chunk_store
from .runtime import _config_manager
from .video_ingestion import _frame_jpeg
from .visual_retrieval import _query_frames, retrieve_visual


MAX_QUERY_LENGTH = 4000
MAX_LINKED_CONTEXT_CHARS = 8000
MAX_CHUNKS_PER_MATCH = 3
MAX_MATCH_VISUALS = 5
MAX_VLM_IMAGE_SIDE = 1024
_CITATION_RE = re.compile(r"\[(\d+)]")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class VisualAnswerConfigError(ValueError):
    """VLM 回答配置缺失或不合法。"""


class VisualAnswerServiceError(RuntimeError):
    """VLM 服务不可用或返回内容不合法。"""


@dataclass(frozen=True)
class VisualAnswerSettings:
    url: str
    model_name: str
    token: str = field(default="", repr=False)
    timeout: float = 300.0
    max_tokens: int = 1024
    temperature: float = 0.1

    @classmethod
    def from_multimodal_config(cls, config: dict) -> "VisualAnswerSettings":
        servers = config.get("vlm_servers") or []

        def strings(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, (list, tuple)):
                for item in value:
                    yield from strings(item)

        url = next((item.strip() for item in strings(servers) if item.strip()), "")
        model_name = config.get("vlm_model_name", "")
        token = config.get("vlm_token", "")
        timeout = config.get("vlm_timeout", config.get("timeout", 300))
        max_tokens = config.get("vlm_max_tokens", 1024)
        temperature = config.get("vlm_temperature", 0.1)
        if not url or urlsplit(url).scheme not in {"http", "https"}:
            raise VisualAnswerConfigError("请配置完整的 VLM 服务地址")
        if not isinstance(model_name, str) or not model_name.strip() or len(model_name) > 256:
            raise VisualAnswerConfigError("请配置 VLM 模型名称")
        if not isinstance(token, str) or len(token) > 128:
            raise VisualAnswerConfigError("VLM token 不合法")
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not 1 <= float(timeout) <= 7200):
            raise VisualAnswerConfigError("VLM 超时须为 1～7200 秒")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= 131072:
            raise VisualAnswerConfigError("VLM max_tokens 不合法")
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not math.isfinite(float(temperature)) or not 0 <= float(temperature) <= 2):
            raise VisualAnswerConfigError("VLM temperature 不合法")
        return cls(url, model_name.strip(), token, float(timeout), max_tokens, float(temperature))


def _normalized_jpeg(data: bytes) -> bytes:
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.width <= 0 or image.height <= 0 or image.width * image.height > MAX_IMAGE_PIXELS:
                raise VisualAnswerServiceError("VLM 输入图片像素数超出限制")
            image.load()
            normalized = image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise VisualAnswerServiceError("VLM 输入图片无法解码") from exc
    normalized.thumbnail((MAX_VLM_IMAGE_SIDE, MAX_VLM_IMAGE_SIDE), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    normalized.save(output, format="JPEG", quality=85)
    return output.getvalue()


class VisualAnswerClient:
    """OpenAI 兼容的多图片 VLM 客户端；一次请求完成最终回答。"""

    def __init__(self, settings: VisualAnswerSettings, *, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self.transport = transport

    def answer(self, prompt: str, images: list[tuple[str, bytes]]) -> str:
        if not prompt or not images:
            raise ValueError("VLM 回答必须包含问题提示和至少一个查询画面")
        content = [{"type": "text", "text": prompt}]
        for label, image in images:
            encoded = base64.b64encode(_normalized_jpeg(image)).decode("ascii")
            content.extend([
                {"type": "text", "text": label},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
            ])
        payload = {
            "model": self.settings.model_name,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": self.settings.max_tokens,
            "temperature": self.settings.temperature,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.settings.token:
            headers["Authorization"] = f"Bearer {self.settings.token}"
        try:
            with httpx.Client(timeout=self.settings.timeout, transport=self.transport) as client:
                response = client.post(self.settings.url, json=payload, headers=headers)
                response.raise_for_status()
                body = response.json()
            answer = body["choices"][0]["message"]["content"]
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise VisualAnswerServiceError("VLM 服务调用失败或返回格式不合法") from exc
        if not isinstance(answer, str) or not answer.strip():
            raise VisualAnswerServiceError("VLM 服务返回空回答")
        return answer.strip()


def _chunk_segment_index(chunk) -> int | None:
    metadata = getattr(chunk, "metadata", None) or {}
    try:
        return int(metadata["segment_index"])
    except (KeyError, TypeError, ValueError):
        return None


def load_linked_contexts(matches: list[dict], *, chunk_store=None) -> list[dict]:
    """只按媒体索引记录中的文档/片段 ID 定向读取，不做文本相似检索。"""
    if not matches:
        return []
    store = chunk_store or get_chunk_store(matches[0]["knowledge_name"])
    document_cache = {}
    contexts = []
    used_chars = 0
    seen = set()
    for citation_id, match in enumerate(matches, start=1):
        document_id = int(match["document_id"])
        chunks = document_cache.setdefault(document_id, store.search_by_document_id(document_id) or [])
        segment_index = match.get("segment_index")
        preferred = ([chunk for chunk in chunks if _chunk_segment_index(chunk) == int(segment_index)]
                     if segment_index is not None else [])
        candidates = preferred or chunks
        # 同一 segment 拆分出的 part 必须全部纳入，不能套用跨 segment 的 3 chunk 上限；
        # 总长度仍由 MAX_LINKED_CONTEXT_CHARS 控制。
        chunk_limit = None if preferred else MAX_CHUNKS_PER_MATCH
        selected = []
        for chunk in candidates:
            content = str(getattr(chunk, "page_content", "") or "").strip()
            key = (document_id, content)
            if not content or key in seen:
                continue
            remaining = MAX_LINKED_CONTEXT_CHARS - used_chars
            if remaining <= 0:
                break
            content = content[:remaining]
            selected.append(content)
            seen.add(key)
            used_chars += len(content)
            if chunk_limit is not None and len(selected) >= chunk_limit:
                break
        if selected:
            contexts.append({
                "citation_id": citation_id,
                "source_file": match["source_file"],
                "content": "\n".join(selected),
            })
        if used_chars >= MAX_LINKED_CONTEXT_CHARS:
            break
    return contexts


def _matched_visual(knowledge_name: str, match: dict, store: MediaAssetStore) -> bytes | None:
    try:
        path = store.resolve(match["asset_key"])
        if match["source_type"] == "image":
            return path.read_bytes()
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                return None
            start = float(match.get("start_time") or 0.0)
            end = float(match.get("end_time") or start)
            return _frame_jpeg(capture, start + max(0.0, end - start) / 2.0)
        finally:
            capture.release()
    except (MediaStoreError, OSError, TypeError, ValueError):
        return None


def _answer_images(knowledge_name: str, file_path: str | Path, matches: list[dict]) -> list[tuple[str, bytes]]:
    query_frames = _query_frames(file_path)
    images = [(f"用户查询画面 {index}", frame.data)
              for index, frame in enumerate(query_frames, start=1)]
    store = MediaAssetStore(knowledge_name)
    for citation_id, match in enumerate(matches[:MAX_MATCH_VISUALS], start=1):
        data = _matched_visual(knowledge_name, match, store)
        if data:
            images.append((f"知识库匹配素材 [{citation_id}]", data))
    return images


def _answer_prompt(query: str, matches: list[dict], contexts: list[dict]) -> str:
    match_lines = [
        f"[{index}] {item['source_type']} {item['source_file']}，匹配类型={item['match_type']}，"
        f"分数={item['score']:.6f}"
        + (f"，片段={item['segment_index']}，时间={item['start_time']}-{item['end_time']}秒"
           if item["source_type"] == "video" else "")
        for index, item in enumerate(matches, start=1)
    ]
    context_lines = [f"[{item['citation_id']}] 直接关联资料：\n{item['content']}" for item in contexts]
    evidence = "\n".join(match_lines + context_lines) or "无知识库匹配素材或关联资料。"
    return f"""你是视觉问答助手。请回答用户问题：{query}

规则：
1. 只依据用户查询画面、下方实际匹配素材以及直接关联资料回答，不得补充未提供的知识库事实。
2. 引用只能使用真实匹配编号 [1]、[2] 等；画面观察本身不需要引用。
3. 如果资料不足以回答维护步骤、合同金额等知识性问题，明确说明资料不足。
4. 如果没有知识库匹配，只回答画面中可见内容，并明确说明未找到匹配素材。
5. 使用简洁中文 Markdown，不输出思考过程。

视觉匹配与直接关联资料：
{evidence}"""


def _sanitize_answer(answer: str, match_count: int) -> str:
    allowed = set(range(1, match_count + 1))
    answer = _THINK_RE.sub("", answer)
    answer = _CITATION_RE.sub(
        lambda found: found.group(0) if int(found.group(1)) in allowed else "",
        answer,
    ).strip()
    if match_count == 0 and "未找到匹配素材" not in answer:
        answer = f"未在知识库中找到匹配素材。\n\n{answer}"
    return answer


def run_multimodal_query(knowledge_name: str, file_path: str | Path, *, query: str = "",
                         answer: bool = True, top_k: int = 5, score_threshold: float = 0.5,
                         media_index=None, embedding_settings=None, embedding_client=None,
                         chunk_store=None, answer_settings: VisualAnswerSettings | None = None,
                         answer_client: VisualAnswerClient | None = None) -> dict:
    """执行视觉召回；仅在明确请求回答且问题非空时调用一次 VLM。"""
    if not isinstance(query, str) or len(query) > MAX_QUERY_LENGTH:
        raise ValueError(f"query 最长 {MAX_QUERY_LENGTH} 字")
    query = query.strip()
    matches = retrieve_visual(
        knowledge_name, file_path, top_k=top_k, score_threshold=score_threshold,
        media_index=media_index, settings=embedding_settings, embedding_client=embedding_client,
    )
    for item in matches:
        item["knowledge_name"] = knowledge_name
    if not answer or not query:
        return {
            "retrieval_mode": "visual_only",
            "answer_markdown": "",
            "answer_basis": "none",
            "matches": matches,
        }

    contexts = load_linked_contexts(matches, chunk_store=chunk_store)
    settings = answer_settings or VisualAnswerSettings.from_multimodal_config(
        _config_manager.get_multimodal_config(),
    )
    client = answer_client or VisualAnswerClient(settings)
    response = client.answer(
        _answer_prompt(query, matches, contexts),
        _answer_images(knowledge_name, file_path, matches),
    )
    return {
        "retrieval_mode": "visual_only",
        "answer_markdown": _sanitize_answer(response, len(matches)),
        "answer_basis": "visual_and_linked_context" if matches else "query_media",
        "matches": matches,
    }
