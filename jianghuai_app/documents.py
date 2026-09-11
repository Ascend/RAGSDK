"""文档加载器注册及文档加载、切分与结果整理流程。"""

import os
from pathlib import Path

from loguru import logger
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

from mx_rag.document import LoaderMng
from mx_rag.document.loader import (
    DocxLoader, CsvLoader, PowerPointLoader, MarkdownLoader, ImageLoader,
    XlsLoader, XlsxLoader, PdfLoader,
)
from mx_rag.document.splitter import MarkdownTextSplitter, MarkdownTableSplitter

from .runtime import _config_manager, _log_config_if_changed


def get_loader_mng():
    """按文件类型注册加载器，并使用当前配置注册三组文档切分器。"""
    # 初始化文档加载切分管理器
    loader_mng = LoaderMng()
    # 从配置管理器加载用户自定义切分参数
    chunk_config = _config_manager.load_chunk_config()
    # 打印实际生效的文档切分参数（变化时打印一次），便于测试时确认「文档切分」面板已生效
    _log_config_if_changed("文档切分配置生效", chunk_config)

    # 按原顺序注册，集中维护文件类型与加载器的对应关系。
    loader_registrations = (
        (TextLoader, [".txt"]),
        (MarkdownLoader, [".md"]),
        (DocxLoader, [".docx"]),
        (XlsLoader, [".xls"]),
        (XlsxLoader, [".xlsx"]),
        (CsvLoader, [".csv"]),
        (PdfLoader, [".pdf"]),
        (PowerPointLoader, [".pptx"]),
        # 图片解析失败时，以原图的 base64 内容降级入库，不注册切分器。
        (ImageLoader, [".jpg", ".jpeg", ".png"]),
    )
    for loader_class, file_types in loader_registrations:
        loader_mng.register_loader(loader_class=loader_class, file_types=file_types)

    # 通用文档：保留句子分隔规则和按字符计算长度的方式。
    general_cfg = chunk_config.get("通用文档", {})
    loader_mng.register_splitter(
        splitter_class=CharacterTextSplitter,
        file_types=[".docx", ".txt", ".pdf", ".pptx"],
        splitter_params={
            "separator": general_cfg.get("separator", r"(?<=[.?!。！？])\s*"),
            "chunk_size": general_cfg.get("chunk_size", 50),
            "chunk_overlap": general_cfg.get("chunk_overlap", 0),
            "length_function": len,
            "is_separator_regex": general_cfg.get("is_separator_regex", True),
        },
    )

    # Markdown：使用独立配置，保留文档标题和结构。
    md_cfg = chunk_config.get("Markdown", {})
    loader_mng.register_splitter(
        splitter_class=MarkdownTextSplitter,
        file_types=[".md"],
        splitter_params={
            "chunk_size": md_cfg.get("chunk_size", 200),
            "chunk_overlap": md_cfg.get("chunk_overlap", 50),
        },
    )

    # 表格：CSV、XLS、XLSX 共用 CSV 配置和表格切分器。
    csv_cfg = chunk_config.get("CSV", {})
    loader_mng.register_splitter(
        splitter_class=MarkdownTableSplitter,
        file_types=[".csv", ".xls", ".xlsx"],
        splitter_params={
            "chunk_size": csv_cfg.get("chunk_size", 500),
            "chunk_overlap": csv_cfg.get("chunk_overlap", 0),
        },
    )
    return loader_mng


def _load_and_split_documents(file_obj: Path, converted_md: bool = False):
    """根据文件类型加载并切分文档，返回 Document 列表。

    Args:
        converted_md: True 表示该 .md 由多模态解析转换生成（pdf/pptx/docx/xls/xlsx/图片/音频
            经 MinerU/ASR 转写而来）。这类文件使用「通用文档」组的切分参数（与界面
            默认分组一致），避免用户配置「通用文档」chunk_size 后对 PDF 等不生效；
            直接上传的 .md 仍使用「Markdown」组参数。
    """
    loader_mng = get_loader_mng()
    loader_info = loader_mng.get_loader(file_obj.suffix)
    # 图片文件无注册 splitter（降级路径），其余文件正常获取
    try:
        splitter_info = loader_mng.get_splitter(file_obj.suffix)
    except KeyError:
        splitter_info = None
    # 打印实际生效的加载器与切分参数，便于测试时确认「文档切分」面板配置已生效
    logger.info(f"[切分参数生效] file={os.path.basename(str(file_obj))}, "
                f"loader={loader_info.loader_class.__name__}, "
                f"loader_params={loader_info.loader_params}, "
                f"converted_md={converted_md}")
    loader = loader_info.loader_class(file_path=file_obj.as_posix(), **loader_info.loader_params)
    if converted_md:
        # 多模态转换生成的 md（pdf/pptx/docx/xls/xlsx/图片/音频）：切分参数取自「通用文档」组，
        # 与界面默认分组对齐（MarkdownTextSplitter 保留标题结构，参数受通用文档组控制）
        general_cfg = _config_manager.load_chunk_config().get("通用文档", {})
        _conv_chunk_size = int(general_cfg.get("chunk_size", 200))
        _conv_chunk_overlap = int(general_cfg.get("chunk_overlap", 50))
        splitter = MarkdownTextSplitter(
            chunk_size=_conv_chunk_size,
            chunk_overlap=_conv_chunk_overlap,
        )
        # 注：MarkdownTextSplitter 无公开 chunk_size 属性（私有 _chunk_size），
        # 日志直接打印配置值，避免 AttributeError
        logger.info(f"[切分参数生效] converted_md 使用通用文档组: "
                    f"splitter=MarkdownTextSplitter, "
                    f"splitter_params={{'chunk_size': {_conv_chunk_size}, "
                    f"'chunk_overlap': {_conv_chunk_overlap}}}")
        return loader.load_and_split(splitter)
    if splitter_info:
        logger.info(f"[切分参数生效] splitter={splitter_info.splitter_class.__name__}, "
                    f"splitter_params={splitter_info.splitter_params}")
        splitter = splitter_info.splitter_class(**splitter_info.splitter_params)
        return loader.load_and_split(splitter)
    # 图片降级路径：无 splitter，直接加载（ImageLoader 返回单个 base64 Document）
    return loader.load()


def _log_split_chunks(docs: list):
    """打印切分文档片段信息（验证埋点）。"""
    logger.info(f"文档切分完成，共 {len(docs)} 个片段")
    for idx, doc in enumerate(docs[:5]):
        content_preview = doc.page_content[:200].replace("\n", " ")
        logger.info(f"片段 {idx + 1}: {content_preview}")
        logger.info(f"片段 {idx + 1} 元数据: {doc.metadata}")
    image_caption_count = sum(
        1 for doc in docs
        if "![](" in doc.page_content or "图片描述：" in doc.page_content
    )
    logger.info(f"包含图片描述的片段数量: {image_caption_count}")


def _prepare_texts_and_metadata(docs: list):
    """提取切分文本与元数据，返回 (texts, meta_data)。"""
    texts = [doc.page_content for doc in docs if doc.page_content]
    # 视频片段保留 type="video"；其余（文档/图片）维持 type="text"
    meta_data = [
        {**doc.metadata, "type": "video" if doc.metadata.get("type") == "video" else "text"}
        for doc in docs if doc.page_content
    ]
    return texts, meta_data
