"""多模态配置、图片 VLM 与 MinerU 图片及批量文档处理。"""

import asyncio
import os
import re
import shutil
import time
import uuid
from copy import deepcopy
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger
from mx_rag.graphrag.multimodal import MultimodalConfig
from mx_rag.graphrag.multimodal.multimodal_config import DEFAULT_OUTPUT_FOLDER

from .runtime import _config_manager, _log_config_if_changed
from .upload_utils import IMAGE_EXTENSIONS, MINERU_BATCH_EXTENSIONS, _is_audio_file

# 消费侧等待单文件结果的预算。不能只用 max_wait：producer 在投递首个结果
# 前还要额外完成多次 HTTP 交互和逐图 caption，详见 _consumer_timeout()。
# 这里仅作为 caption 段的基础预算，按文件数动态放大。
_CAPTION_BASE_SECONDS = 300

# stalled 分支收尾 producer_task 时最多再等这么久。
# asyncio.to_thread 包装的线程无法从外部打断（阻塞在 requests 轮询/sleep 中），
# 因此这里只做一次很短的等待：赶上它恰好结束就顺带收集异常，否则立即返回，
# 绝不重复消耗一份完整预算。
_STALLED_FINALIZE_SECONDS = 5.0

# batch_parse_* 目录的保留时长：仅用于兜底清理异常退出（进程被杀、超时放弃）
# 留下的中间产物。正常流程会在批次结束时自行删除，因此这里的阈值只需覆盖
# 「同一时刻可能并存的批次」这一窗口。
_STALE_BATCH_DIR_SECONDS = 6 * 3600


def _rmtree_checked(path: str) -> bool:
    """删除目录并返回是否真的删除成功。

    不使用 ignore_errors=True：否则删除失败（权限、占用）会被静默吞掉，
    调用方还会打印「已删除」的假日志，磁盘泄漏无从察觉。
    """
    if not path or not os.path.exists(path):
        return False
    try:
        shutil.rmtree(path)
        return True
    except OSError as e:
        logger.warning(f"remove batch dir failed: {path}, {e}")
        return False


_BATCH_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp"}


def _persist_batch_image_assets(config, task_output: str, batch_output: str) -> int:
    """把 batch 目录内的图片资产复制到持久化资产区。

    Markdown 中的图片引用仍写成相对路径 images/<name>，而 batch_parse_* 目录
    会在批次结束时删除；因此先复制到 <upload_file_dir>/_multimodal_assets/<批次名>，
    保证 _infer_image_metadata 在入库和后续检索时仍能解析到原图。
    """
    from .upload_utils import upload_file_dir

    source_root = task_output if task_output and os.path.isdir(task_output) else batch_output
    if not source_root or not os.path.isdir(source_root):
        return 0
    asset_root = os.path.join(
        upload_file_dir, "_multimodal_assets", Path(batch_output).name
    )
    copied = 0
    for asset in Path(source_root).rglob("*"):
        if not asset.is_file() or asset.suffix.lower() not in _BATCH_IMAGE_SUFFIXES:
            continue
        relative_asset = asset.relative_to(source_root)
        destination = Path(asset_root) / relative_asset
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(asset, destination)
        copied += 1
    if copied:
        logger.info(f"batch MinerU image assets persisted: root={asset_root}, count={copied}")
    return copied


def _cleanup_stale_batch_dirs(output_folder: str) -> None:
    """清理 output_folder 下过期的 batch_parse_* 中间目录。

    正常流程在批次结束时删除自己的 batch 目录，但以下情况会残留：
    - 进程被 kill / 容器重启，finally 未执行；
    - 消费侧超时后 producer 线程仍在后台运行，目录被跳过清理。

    残留目录会持续占用磁盘（含解压出的图片资产），且其中的中间产物可能让
    后续批次误判文件已解析，从而回退到普通 Loader 丢失图表内容。
    这里按修改时间清理超过阈值的目录，清理失败只告警不影响主流程。
    """
    if not output_folder or not os.path.isdir(output_folder):
        return
    deadline = time.time() - _STALE_BATCH_DIR_SECONDS
    try:
        entries = os.listdir(output_folder)
    except OSError as e:
        logger.warning(f"list multimodal output folder failed: {e}")
        return
    for name in entries:
        if not name.startswith("batch_parse_"):
            continue
        path = os.path.join(output_folder, name)
        if not os.path.isdir(path):
            continue
        try:
            if os.path.getmtime(path) > deadline:
                continue
        except OSError as e:
            logger.warning(f"stat stale batch dir failed: {path}, {e}")
            continue
        if _rmtree_checked(path):
            logger.info(f"removed stale batch dir: {path}")


def _consumer_timeout(multimodal_config, candidate_count: int) -> int:
    """推导消费侧等待单个结果的超时预算。

    producer 在 result_queue 投递首个结果之前，除 max_wait 之外还要完成：

    1. requests.post(/tasks) 提交，单次 config.timeout（默认 300s）；
    2. 轮询中每次 requests.get 的 config.timeout，deadline 在其返回后判定，
       因此单文件实际是 max_wait + config.timeout；
    3. requests.get(/tasks/{id}/result) 下载 ZIP，再次 config.timeout；
    4. _caption_and_merge_mineru_task_output 逐图 VLM caption，并发上限
       min(num_workers_per_server, 64)，图片多时耗时可达数分钟。

    只用 max_wait + 60 会在"大但正常"的文档上产生整批假失败，因此这里把
    上述各段显式相加，并给 caption 保留随批大小增长的基础预算。
    """
    request_timeout = int(getattr(multimodal_config, "timeout", 300) or 300)
    # 提交 + 轮询尾部 + ZIP 下载，共 3 次可能耗满 timeout 的 HTTP 往返
    http_budget = request_timeout * 3
    caption_budget = _CAPTION_BASE_SECONDS + 30 * max(1, int(candidate_count))
    return int(multimodal_config.max_wait) + http_budget + caption_budget


def _configured_output_root(mm_cfg: dict, override: Optional[str] = None) -> str:
    root = override or mm_cfg.get("output_folder") or DEFAULT_OUTPUT_FOLDER
    return os.path.abspath(root)


def _get_multimodal_config(run_subfolder_prefix: Optional[str] = None,
                           output_root: Optional[str] = None):
    """从 ConfigManager 读取多模态配置，创建 MultimodalConfig 实例。

    ``run_subfolder_prefix`` 非空时，在配置的输出根目录下创建本次运行专用的
    子目录，并让 MultimodalConfig 只扫描这个新目录，避免历史批次残留污染后续请求。
    """
    mm_cfg = _config_manager.get_multimodal_config()
    parser_servers = [
        server for server in (mm_cfg.get("parser_servers") or [mm_cfg.get("parser_server")])
        if server
    ]
    # 打印实际生效的多模态解析配置（变化时打印一次），便于测试时确认「多模态解析」面板已生效
    _log_config_if_changed("多模态解析配置生效", {
        "enabled": mm_cfg.get("enabled"),
        "parser_server": mm_cfg.get("parser_server"),
        "parser_servers": parser_servers,
        "output_folder": mm_cfg.get("output_folder"),
        "image_parser": mm_cfg.get("image_parser"),
        "vlm_servers": mm_cfg.get("vlm_servers"),
        "vlm_model_name": mm_cfg.get("vlm_model_name"),
        "vlm_max_tokens": mm_cfg.get("vlm_max_tokens"),
        "vlm_temperature": mm_cfg.get("vlm_temperature"),
        "vlm_timeout": mm_cfg.get("vlm_timeout"),
        "max_wait": mm_cfg.get("max_wait", 1800),
    })
    if not mm_cfg.get("enabled", False):
        raise ValueError("多模态解析未启用，请先在服务配置中启用并保存多模态解析配置")
    if not parser_servers:
        raise ValueError("MinerU 解析服务未配置，请先填写 MinerU 服务URL并保存")
    if not mm_cfg.get("vlm_servers") or not mm_cfg.get("vlm_model_name"):
        raise ValueError("VLM 服务未配置，请先填写 VLM 服务URL和模型名称并保存")
    output_folder = _configured_output_root(mm_cfg, output_root)
    if run_subfolder_prefix:
        output_folder = os.path.join(
            output_folder, f"{run_subfolder_prefix}_{uuid.uuid4().hex[:8]}"
        )
    # MultimodalConfig 构造时会执行 SecDirCheck；只扫描本次运行的新目录，
    # 不扫描共享 output_folder 下的历史批次残留。
    os.makedirs(output_folder, exist_ok=True)
    return MultimodalConfig(
        parser_server=mm_cfg.get("parser_server") or parser_servers[0],
        parser_servers=parser_servers,
        vlm_servers=mm_cfg["vlm_servers"],
        vlm_model_name=mm_cfg["vlm_model_name"],
        vlm_token=mm_cfg.get("vlm_token", ""),
        output_folder=output_folder,
        save_mineru_zip=mm_cfg.get("save_mineru_zip", True),
        mineru_zip_dir=mm_cfg.get("mineru_zip_dir", "./mineru_results"),
        merge_type=mm_cfg.get("merge_type", "replace"),
        # 以下为可选配置项，若 CONFIG 未设置则使用 MultimodalConfig 默认值
        vlm_model_path=mm_cfg.get("vlm_model_path"),
        vlm_headers=mm_cfg.get("vlm_headers", {"Content-Type": "application/json"}),
        emb_model_path=mm_cfg.get("emb_model_path"),
        emb_server_url=mm_cfg.get("emb_server_url"),
        emb_model_name=mm_cfg.get("emb_model_name"),
        filter_type=mm_cfg.get("filter_type", 4),
        truncate_dim=mm_cfg.get("truncate_dim", 512),
        num_workers_per_server=mm_cfg.get("num_workers_per_server", 8),
        batch_size=mm_cfg.get("batch_size", 64),
        prompt_path=mm_cfg.get("prompt_path"),
        vlm_result_name=mm_cfg.get("vlm_result_name", "tmp"),
        device=mm_cfg.get("device", "npu:0"),
        timeout=mm_cfg.get("vlm_timeout", mm_cfg.get("timeout", 300)),
        vlm_max_tokens=mm_cfg.get("vlm_max_tokens", 1024),
        vlm_temperature=mm_cfg.get("vlm_temperature", 0.1),
        max_wait=mm_cfg.get("max_wait", 1800),
    )


def _html_table_to_markdown(text: str) -> str:
    """将文本中的 HTML 表格（<table>...<tr>...<td>...</td>...</tr>...</table>）转换为 Markdown 表格。

    用于清洗 VLM 输出——部分 VLM 会无视 prompt 中"禁止 HTML"的要求输出 HTML 表格。
    采用字符串扫描实现，不引入 BeautifulSoup 等重度依赖。
    支持自闭合标签 <td/> 和列数补齐（空单元格用空字符串填充）。
    """
    import re
    # 匹配 <table ...>...</table>（非贪婪，允许属性）
    table_pattern = re.compile(r"<table[^>]*>(.*?)</table>", re.DOTALL | re.IGNORECASE)
    row_pattern = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
    cell_pattern = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.DOTALL | re.IGNORECASE)
    # 自闭合标签 <td/> <td /> <th/>
    self_closing_pattern = re.compile(r"<t[dh][^>]*/>", re.IGNORECASE)

    def _convert_table(match):
        inner = match.group(1)
        rows = row_pattern.findall(inner)
        if not rows:
            return match.group(0)
        md_rows = []
        max_cols = 0
        for row in rows:
            # 先把自闭合标签 <td/> 替换为 <td></td>，确保正则能匹配到空单元格
            row_normalized = self_closing_pattern.sub(
                lambda m: m.group(0).replace("/>", "></t" + m.group(0)[2] + ">"), row
            )
            cells = cell_pattern.findall(row_normalized)
            # 清理单元格内 HTML 标签和首尾空白
            cells = [re.sub(r"<[^>]+>", "", c).strip() for c in cells]
            if cells:
                md_rows.append(cells)
                max_cols = max(max_cols, len(cells))
        if not md_rows:
            return match.group(0)
        # 补齐列数：所有行对齐到最大列数，缺失的单元格用空字符串填充
        for cells in md_rows:
            while len(cells) < max_cols:
                cells.append("")
        # 转为 Markdown 表格行
        md_lines = ["| " + " | ".join(cells) + " |" for cells in md_rows]
        # 在第一行（表头）后插入分隔行 |---|---|...
        separator = "| " + " | ".join(["---"] * max_cols) + " |"
        md_lines.insert(1, separator)
        return "\n".join(md_lines)

    return table_pattern.sub(_convert_table, text)


def _strip_chain_of_thought(text: str) -> str:
    """剥离 VLM 输出中的思维链过程文字。

    部分模型会无视 prompt 输出"第一步：判断图片类型..."等过程性段落，
    这些是检索噪声，需剔除。策略：删除以"第X步："开头的行及其后续说明段落，
    保留 Markdown 表格（| 开头）和正常描述段落。
    """
    import re
    lines = text.split("\n")
    result_lines = []
    skip_mode = False
    final_marker_pattern = re.compile(r"^(最终描述|最终结果|最终结论|图片描述|识别结果|整理结果|最终|结果|结论|描述)[：:]")
    step_marker_pattern = re.compile(r"^第[一二三四五六七八九十0-9]+步[：:]")
    process_marker_pattern = re.compile(r"^(判断图片类型|按类型提取|提取与整理|校验|核查)[：:]")
    for line in lines:
        stripped = line.strip()
        # 检测"第X步："引导行（中英文数字）
        if step_marker_pattern.match(stripped):
            skip_mode = True
            continue
        # 检测其他常见过程性引导
        if process_marker_pattern.match(stripped):
            skip_mode = True
            continue
        # 遇到表格行（| 开头）或非空非引导行时，结束跳过模式
        if stripped.startswith("|") or (stripped and (not skip_mode or final_marker_pattern.match(stripped))):
            skip_mode = False
            if final_marker_pattern.match(stripped):
                result_lines.append(final_marker_pattern.sub("", stripped).strip())
            else:
                result_lines.append(line)
        elif not stripped:
            # 空行：若在跳过模式中则忽略，否则保留
            if not skip_mode:
                result_lines.append(line)
        # 在 skip_mode 中的非空非表格行继续跳过
    return "\n".join(result_lines)


async def _process_image_to_md(file_path):
    """对单张图片执行 VLM 多轮推理生成精确描述，并写入 .md 文件供后续切分入库流程使用。

    流程：
      1. 调用 VLMInferenceEngine 对图片执行多轮推理（init_prompt → fine_prompt）
      2. 清洗描述文本：剥离思维链过程、HTML表格转Markdown、截断检测
      3. 写入与图片同名的 .md 文件（md_splitter 已支持该格式作为 image_caption 受保护块）
    返回：生成的 .md 文件路径；失败时返回 None
    """
    try:
        multimodal_config = _get_multimodal_config(run_subfolder_prefix="image_vlm")
        # 延迟导入，避免服务启动时即加载多模态依赖
        from mx_rag.graphrag.multimodal.vlm_inference import VLMInferenceEngine
        from mx_rag.graphrag.prompts.multimodal_prompt import (
            IMAGE_INIT_PROMPT_CN,
            IMAGE_FINE_PROMPT_CN,
        )

        engine = VLMInferenceEngine(multimodal_config)
        loop_count = len(multimodal_config.vlm_servers)

        # 第1轮：init_prompt 生成初步描述
        batch = [[IMAGE_INIT_PROMPT_CN, file_path]]
        descriptions = await engine.run(batch, idx=0)
        text = descriptions[0] if descriptions else ""

        # 第2~N轮：基于上一轮结果用 fine_prompt 精炼
        for i in range(1, loop_count):
            fine_batch = [[text + IMAGE_FINE_PROMPT_CN, file_path]]
            fine_results = await engine.run(fine_batch, idx=i)
            if fine_results and fine_results[0]:
                text = fine_results[0]

        if not text:
            logger.warning(f"VLM produced empty description for image: {file_path}")
            return None

        # ===== 清洗阶段 =====
        # 1. 统一换行符
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 2. HTML 表格转 Markdown 表格（VLM 可能无视 prompt 要求输出 HTML）
        text = _html_table_to_markdown(text)

        # 3. 剥离思维链过程文字（"第一步："/"第二步："/"第X步："引导段落）
        #    这些过程性说明是检索噪声，需剔除只保留最终数据
        text = _strip_chain_of_thought(text)

        # 4. 常规清洗：去每行首尾空格、合并连续空行、行内合并连续空格（保留表格 | 对齐）
        lines = text.split("\n")
        cleaned_lines = [line.rstrip() for line in lines]
        deduped_lines = []
        prev_empty = False
        for line in cleaned_lines:
            if not line.strip():
                if not prev_empty:
                    deduped_lines.append("")
                prev_empty = True
            else:
                # 表格行（以 | 开头或包含多个 |）保留原始对齐，不合并空格
                # 非表格行合并连续空格
                if line.lstrip().startswith("|") or line.count("|") >= 2:
                    deduped_lines.append(line)
                else:
                    deduped_lines.append(" ".join(line.split()))
                prev_empty = False
        cleaned_text = "\n".join(deduped_lines).strip()

        if not cleaned_text:
            logger.warning(f"cleaned description is empty for image: {file_path}")
            return None

        # 5. 截断检测：若结果以 "..." / "......" / "等等" 结尾，记录 warning 便于运维定位
        stripped_tail = cleaned_text.rstrip()
        if stripped_tail.endswith(("......", "...", "等等", "等")):
            logger.warning(
                f"image description may be truncated for: {file_path}, "
                f"tail={stripped_tail[-20:]}"
            )

        # 6. 保底检查：若清洗后仍含 HTML 表格标签，强制再转换一次
        #    防止多轮推理中后续轮次把已转换的 Markdown 又变回 HTML
        if "<table" in cleaned_text.lower():
            logger.warning(
                f"HTML table residue detected after cleaning for: {file_path}, "
                f"forcing second conversion"
            )
            cleaned_text = _html_table_to_markdown(cleaned_text)

        # 写入 .md 文件：
        # - 若提取结果含 Markdown 表格语法（|）或 HTML 表格，直接写入结构化内容，保留表格便于检索
        # - 否则写为普通文本，避免前端 Markdown 渲染把 ![](描述) 当图片吞掉
        md_path = os.path.splitext(file_path)[0] + ".md"
        with open(md_path, "w", encoding="utf-8") as f:
            if "|" in cleaned_text and cleaned_text.count("|") >= 4:
                # 表格类内容：直接写入结构化 Markdown
                f.write(cleaned_text + "\n")
            else:
                # 非表格类内容：写为可直接展示、可检索的语义描述
                single_line = cleaned_text.replace("\n", " ").strip()
                while "  " in single_line:
                    single_line = single_line.replace("  ", " ")
                f.write(f"图片描述：{single_line}\n")
        logger.info(f"image description generated, markdown file: {md_path}")
        return md_path
    except Exception as e:
        logger.error(f"image to markdown conversion failed: {e}")
        return None


def _looks_like_real_image_reference(value: str) -> bool:
    """判断 Markdown 图片目标是否为真实图片引用，而不是描述文本。"""
    normalized = value.strip().split("?", 1)[0].split("#", 1)[0]
    suffix = Path(normalized).suffix.lower()
    return (
        normalized.lower().startswith(("http://", "https://", "data:image/"))
        or suffix in IMAGE_EXTENSIONS
        or "/" in normalized
        or "\\" in normalized
    )


def _remove_standalone_markdown_images(markdown: str) -> str:
    """移除真实图片占位；若 ![](文本) 中是描述，则转成普通文本保留。"""
    lines = []
    image_line_pattern = re.compile(r"^\s*!\[[^\]]*\]\(([^\)]*)\)\s*$")
    for line in markdown.splitlines():
        match = image_line_pattern.match(line)
        if match:
            image_target = match.group(1).strip()
            if image_target and not _looks_like_real_image_reference(image_target):
                if image_target.startswith("图片描述："):
                    lines.append(image_target)
                else:
                    lines.append(f"图片描述：{image_target}")
            continue
        lines.append(line)
    return "\n".join(lines)


def _remove_mineru_flowchart_noise(markdown: str) -> str:
    """移除 MinerU 偶发生成的 flowchart/mermaid 噪声块。"""
    if not markdown:
        return markdown

    markdown = re.sub(
        r"<details>\s*<summary>\s*flowchart\s*</summary>.*?</details>",
        "",
        markdown,
        flags=re.IGNORECASE | re.DOTALL,
    )
    markdown = re.sub(
        r"```mermaid\s+.*?```",
        "",
        markdown,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return markdown


IMAGE_SEMANTIC_DESCRIPTION_MAX_LEN = 160


def _trim_image_semantic_description(description: str, max_len: int = IMAGE_SEMANTIC_DESCRIPTION_MAX_LEN) -> str:
    """将整图语义描述压到单个短 chunk 内，避免水印尾巴被单独切出。"""
    if len(description) <= max_len:
        return description

    boundary = max(
        description.rfind("。", 0, max_len + 1),
        description.rfind("；", 0, max_len + 1),
        description.rfind("，", 0, max_len + 1),
    )
    if boundary >= max_len * 0.65:
        return description[:boundary + 1].strip()
    return description[:max_len].rstrip("，；、 ") + "。"


def _normalize_image_semantic_description(text: str) -> str:
    """清洗 VLM 整图描述，输出可直接展示的单段图片语义文本。"""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _html_table_to_markdown(text)
    text = _strip_chain_of_thought(text)
    text = _remove_standalone_markdown_images(text)
    text = _remove_mineru_flowchart_noise(text)

    kept_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if "水印" in stripped or stripped.startswith("@") or "知乎" in stripped:
            continue
        # 整图语义描述只保留自然语言，表格明细仍由 MinerU 表格片段承载。
        if stripped.startswith("|") or stripped.startswith(("#", "-", "*")):
            continue
        kept_lines.append(" ".join(stripped.split()))

    description = " ".join(kept_lines).strip()
    while "  " in description:
        description = description.replace("  ", " ")
    description = _trim_image_semantic_description(description)
    if description.startswith("图片描述："):
        return description
    return f"图片描述：{description}" if description else ""


def _replace_caption_preserving_image_reference(markdown: str, image_reference: str,
                                                caption: str) -> str:
    """Replace a MinerU image placeholder without losing its asset reference.

    Replacing only ``images/foo.jpg`` inside ``![](images/foo.jpg)`` produces
    ``![](caption)``. The splitter keeps that as a caption block, but the
    ingestion metadata can no longer locate or render the original image.
    Store an explicit evidence block instead so both the path and description
    survive chunking.
    """
    reference = str(image_reference or "").strip()
    description = str(caption or "").strip()
    if not reference:
        return markdown
    evidence = f"图片证据：{reference}\n图片描述：{description}\n\n"
    image_pattern = re.compile(
        r"!\[[^\]]*\]\(\s*" + re.escape(reference) + r"\s*\)"
    )
    # Captions may contain LaTeX or paths; preserve backslashes literally.
    updated, replacements = image_pattern.subn(lambda _match: evidence.rstrip("\n"), markdown)
    if replacements:
        return updated
    # Fallback for MinerU output that stores the target without Markdown
    # parentheses, while still preserving the reference in the chunk.
    return markdown.replace(reference, evidence.rstrip("\n"), 1)


async def _generate_image_semantic_description(file_path: str,
                                               multimodal_config=None) -> str:
    """为独立图片生成整图语义描述，用于补齐 MinerU 表格解析缺失的图片说明。

    传入 ``multimodal_config`` 时复用调用方已隔离的配置，避免再次对共享
    ``output_folder`` 执行递归 SecDirCheck。
    """
    try:
        if multimodal_config is None:
            multimodal_config = _get_multimodal_config(run_subfolder_prefix="image_vlm")
        from mx_rag.graphrag.multimodal.vlm_inference import VLMInferenceEngine

        prompt = (
            "请用不超过120字的一段中文描述这张图片的整体视觉语义，重点说明非表格图像区域中的主体、"
            "空间关系、标注含义和关键可见文字。若图片同时包含表格，只需概括表格存在，不要输出表格明细。"
            "不要输出水印、账号名或来源署名。直接输出最终描述，不要输出分析过程。"
        )
        engine = VLMInferenceEngine(multimodal_config)
        descriptions = await engine.run([[prompt, file_path]], idx=0)
        return _normalize_image_semantic_description(descriptions[0] if descriptions else "")
    except Exception as e:
        logger.warning(f"image semantic description generation failed for {file_path}: {e}")
        return ""


def _mask_markdown_code(markdown: str) -> str:
    """Hide Markdown code from the HTML scanner, retaining source offsets."""
    def mask(value):
        return re.sub(r"[^\n]", " ", value)

    lines = []
    fence = ""
    for line in markdown.splitlines(keepends=True):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if fence:
            lines.append(mask(line))
            if re.fullmatch(r" {0,3}" + re.escape(fence[0]) +
                            "{" + str(len(fence)) + r",}\s*", line):
                fence = ""
        elif marker:
            fence = marker.group(1)
            lines.append(mask(line))
        elif line.startswith(("    ", "\t")):
            lines.append(mask(line))
        else:
            lines.append(line)
    return re.sub(r"(`+)(.+?)\1(?!`)", lambda m: mask(m.group(0)),
                  "".join(lines), flags=re.DOTALL)


class _ImageDetailsScanner(HTMLParser):
    def __init__(self, source: str):
        super().__init__(convert_charrefs=False)
        self.source = source
        self.line_offsets = [0]
        self.line_offsets.extend(m.end() for m in re.finditer("\n", source))
        self.depth = 0
        self.code_depth = 0
        self.spans = []

    def _record_tag(self):
        line, column = self.getpos()
        start = self.line_offsets[line - 1] + column
        # HTMLParser has already recognized the tag; preserve every byte
        # outside it, including Markdown escapes and HTML table attributes.
        raw = self.get_starttag_text()
        end = start + len(raw) if raw else self.source.index(">", start) + 1
        self.spans.append((start, end))

    def handle_starttag(self, tag, attrs):
        if tag in ("pre", "code"):
            self.code_depth += 1
        if self.code_depth:
            return
        if tag == "details":
            self.depth += 1
            self._record_tag()
        elif tag == "summary" and self.depth:
            self._record_tag()

    def handle_endtag(self, tag):
        if tag in ("pre", "code"):
            self.code_depth = max(0, self.code_depth - 1)
            return
        if not self.code_depth and self.depth and tag in ("details", "summary"):
            line, column = self.getpos()
            start = self.line_offsets[line - 1] + column
            self.spans.append((start, self.source.index(">", start) + 1))
            if tag == "details":
                self.depth -= 1

    def handle_startendtag(self, tag, attrs):
        if not self.code_depth and (tag == "details" or (tag == "summary" and self.depth)):
            self._record_tag()


def _unwrap_mineru_image_details(markdown: str) -> str:
    """Expose details/summary text for partition_md; retain all other markup.

    Called only for standalone MinerU images. Summary text is retained too:
    it can contain a meaningful caption rather than just 'natural_image'.
    """
    if not re.search(r"<details\b", markdown, re.IGNORECASE):
        return markdown
    scanner = _ImageDetailsScanner(_mask_markdown_code(markdown))
    scanner.feed(scanner.source)
    scanner.close()
    for start, end in reversed(scanner.spans):
        markdown = markdown[:start] + "\n\n" + markdown[end:]
    return markdown


async def _process_image_via_mineru(file_path: str):
    """使用 MinerU 服务解析图片为 Markdown（复用 8382 端口的 DocumentParser）。

    与 _process_image_to_md 并列，由 _process_multimodal_upload 根据
    mm_cfg["image_parser"]（ConfigManager 多模态配置）分流调用。

    流程：
      1. 复用 mx_rag.graphrag.multimodal.parser.DocumentParser 提交 MinerU 任务
         （POST /tasks → 轮询 GET /tasks/{id} → 下载 ZIP → 解压）
      2. 读取 MinerU 输出的 .md，复用 _html_table_to_markdown + _strip_chain_of_thought 清洗
      3. 重命名为 {图片名}.md，与 VLM 路径产出格式一致，下游 MarkdownLoader 无感知

    Args:
        file_path: 图片文件绝对路径

    Returns:
        成功时返回生成的 .md 文件绝对路径；失败时返回 None（由调用方降级到 VLM）
    """
    try:
        mm_cfg = _config_manager.get_multimodal_config()
        configured_image_root = mm_cfg.get("image_output_folder")
        if configured_image_root:
            image_output_root = os.path.abspath(configured_image_root)
        else:
            image_output_root = os.path.join(_configured_output_root(mm_cfg), "images")
        # 图片解析专用输出目录；每次运行再分配独立子目录，避免历史输出污染
        multimodal_config = _get_multimodal_config(
            run_subfolder_prefix="image_parse",
            output_root=image_output_root,
        )

        # 复用 DocumentParser（MinerU 客户端，已封装任务提交/轮询/下载/解压）
        from mx_rag.graphrag.multimodal.parser import DocumentParser
        parser = DocumentParser(multimodal_config)
        # parse() 汇总整个输出目录；独立图片只能使用本次任务返回的 Markdown。
        results = await asyncio.to_thread(list, parser.parse_stream([file_path]))
        result = next((item for item in results if item.get("input_file") == file_path), {})
        source_md = result.get("md_file")
        if result.get("error") or not source_md:
            logger.warning("MinerU produced no markdown for {}: {}", file_path, result.get("error"))
            return None

        # MinerU 输出的 .md 文件名可能与原图片名不一致，统一重命名为 {图片名}.md
        # 以兼容下游 md_splitter 的 image_caption 保护逻辑（与 VLM 路径行为一致）
        target_md = os.path.splitext(file_path)[0] + ".md"

        # 读取 MinerU 输出，复用现有清洗逻辑（HTML→Markdown、剥离思维链）
        with open(source_md, "r", encoding="utf-8") as f:
            raw_content = f.read()

        # MinerU wraps natural-image captions in <details>, whose contents
        # partition_md can silently discard. Keep this normalization local to
        # standalone images; document, video and shared loader paths stay intact.
        raw_content = _unwrap_mineru_image_details(raw_content)

        # 清洗：HTML 表格转 Markdown（MinerU 输出表格为 HTML 格式嵌入 Markdown）
        cleaned_content = _html_table_to_markdown(raw_content)
        # 保底剥离思维链（MinerU 一般不输出，保底防御）
        cleaned_content = _strip_chain_of_thought(cleaned_content)
        # MinerU 对独立图片常保留 ![](images/xxx) 占位，前端 st.write 会渲染为空图。
        cleaned_content = _remove_standalone_markdown_images(cleaned_content)
        # MinerU 偶发把图片箭头/编号误转成 Mermaid flowchart，属于检索噪声。
        cleaned_content = _remove_mineru_flowchart_noise(cleaned_content)

        semantic_description = await _generate_image_semantic_description(
            file_path, multimodal_config=multimodal_config
        )
        if semantic_description and semantic_description not in cleaned_content:
            cleaned_content = f"{semantic_description}\n\n{cleaned_content.strip()}"

        if not cleaned_content.strip():
            logger.warning(f"MinerU output is empty after cleaning for: {file_path}")
            return None

        # 写入与图片同名的 .md 文件，下游链路零感知
        with open(target_md, "w", encoding="utf-8") as f:
            f.write(cleaned_content.strip() + "\n")

        logger.info(f"MinerU image description generated, markdown file: {target_md}")
        return target_md
    except Exception as e:
        logger.error(f"MinerU image parsing failed for {file_path}: {e}")
        return None


def _check_multimodal_needed(file_path):
    """判断文件是否需要多模态解析（支持 PDF、PPTX、DOCX、XLS、XLSX、图片、音频及视频）。

    .xls / .xlsx 与 PDF 等文档共用 MinerU → MarkdownLoader → MarkdownTextSplitter
    链路，保留表格行和表头。未启用多模态或解析失败时仍可回退本地 Excel Loader；
    .csv 继续使用 CsvLoader + MarkdownTableSplitter。

    音频文件不受 multimodal.enabled 总开关约束：是否解析由音频解析配置
    （audio.enabled）单独控制，未启用时在音频分支给出明确错误提示。
    """
    if _is_audio_file(file_path):
        return True
    mm_cfg = _config_manager.get_multimodal_config()
    if not mm_cfg.get("enabled", False):
        return False
    multimodal_exts = {
        ".pdf", ".pptx", ".docx", ".xls", ".xlsx",
        ".jpg", ".jpeg", ".png",
        ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm",
    }
    file_ext = Path(file_path).suffix.lower()
    return file_ext in multimodal_exts


def _is_mineru_batch_candidate(file_path: str) -> bool:
    """判断文件是否适合合并进入 MinerU batch。"""
    return (
        _check_multimodal_needed(file_path)
        and Path(file_path).suffix.lower() in MINERU_BATCH_EXTENSIONS
    )


def _caption_and_merge_mineru_task_output(config, task_output: str, source_md: str,
                                          on_progress=None) -> str:
    """对单个 MinerU task 输出目录执行图片 caption 合并，返回可用于切分的 md。"""
    if not task_output or not os.path.isdir(task_output):
        return source_md

    from mx_rag.graphrag.multimodal.captioner import ImageCaptioner
    from mx_rag.graphrag.multimodal.verifier import CaptionVerifier

    images = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.PNG"]:
        images.extend([str(item) for item in Path(task_output).rglob(ext)])
    if not images:
        return source_md

    logger.info(f"pipeline captioning {len(images)} image(s) for MinerU output: {task_output}")
    captioner = ImageCaptioner(config) if on_progress is None else ImageCaptioner(
        config, on_progress=on_progress)
    vlm_result_dir = os.path.join(task_output, "vlm_result")
    captioner.set_vlm_result_dir(vlm_result_dir)
    try:
        captions = asyncio.run(captioner.caption(images))
        if config.emb_model_path or config.emb_server_url:
            captions = CaptionVerifier(config).verify(captions)
        _merge_caption_for_task_output(task_output, captions, config.merge_type)
        if source_md and os.path.exists(source_md):
            logger.info(f"pipeline caption merge completed: {source_md}")
            return source_md
    except Exception as e:
        logger.error(f"pipeline caption merge failed for {task_output}, using raw md: {e}")
    return source_md


def _merge_caption_for_task_output(path: str, captions: List[dict], merge_type: str = "replace"):
    """复用原 MultimodalPrepare 的图片替换规则，但只作用于单个 task 目录。"""
    max_replace_caption_chars = 800
    md_files = list(Path(path).rglob("*.md"))
    for md_path in md_files:
        try:
            with open(md_path, "r", encoding="utf-8") as r_file:
                content = r_file.read()
        except Exception as e:
            logger.warning(f"Failed to read markdown file {md_path}: {e}")
            continue
        if merge_type == "replace":
            for c in captions:
                image_path = Path(c["id"])
                if len(image_path.parts) >= 4 and image_path.parts[-4] == md_path.parts[-3]:
                    ori_text = "images/" + image_path.parts[-1]
                    caption_text = str(c.get("text", ""))
                    if len(caption_text) > max_replace_caption_chars:
                        logger.info(
                            f"Caption truncated for {image_path}: "
                            f"{len(caption_text)} -> {max_replace_caption_chars} chars"
                        )
                        caption_text = caption_text[:max_replace_caption_chars] + "\n[图片描述过长，已截断]"
                    content = _replace_caption_preserving_image_reference(
                        content, ori_text, caption_text
                    )
        elif merge_type == "append":
            for c in captions:
                image_path = Path(c["id"])
                if len(image_path.parts) >= 4 and image_path.parts[-4] == md_path.parts[-3]:
                    content += "\n# " + c["text"].replace("\n\n", "\n") + "\n\n"
        try:
            with open(md_path, "w", encoding="utf-8") as w_file:
                w_file.write(content)
        except Exception as e:
            logger.error(f"Failed to write merged markdown file {md_path}: {e}")


async def _process_mineru_batch_to_markdown(candidates: List[dict]) -> Dict[str, str]:
    """批量调用 MinerU，并返回 {原文件路径: 生成的 markdown 路径}。"""
    result = {}
    async for item in _process_mineru_batch_to_markdown_stream(candidates):
        if item.get("md_path"):
            result[item["file_path"]] = item["md_path"]
    return result


async def _process_mineru_batch_to_markdown_stream(candidates: List[dict], on_event=None):
    """批量调用 MinerU，单文件完成后立即产出 markdown 路径。"""
    if not candidates:
        return

    try:
        multimodal_config = _get_multimodal_config(run_subfolder_prefix="batch_parse")
    except Exception as e:
        logger.error(f"batch MinerU config unavailable, fallback to normal parsing: {e}")
        for candidate in candidates:
            yield {
                "candidate": candidate,
                "file_path": candidate["file_path"],
                "md_path": "",
                "server": "",
                "error": str(e),
            }
        return

    # 上游已通过 run_subfolder_prefix="batch_parse" 为每次运行分配独立子目录，
    # 解决了「历史残留污染后续批次」的问题；但旧目录不会被回收，磁盘泄漏仍在。
    # 这里在批次开始前清理过期的 batch_parse_* 目录（按修改时间阈值）。
    # 递归删除是阻塞 IO，放到线程中执行，避免阻塞事件循环调度。
    await asyncio.to_thread(
        _cleanup_stale_batch_dirs, os.path.dirname(multimodal_config.output_folder)
    )
    batch_output = multimodal_config.output_folder
    file_paths = [item["file_path"] for item in candidates]
    logger.info(f"batch MinerU parsing {len(file_paths)} file(s), output={batch_output}")

    candidates_by_path = {item["file_path"]: item for item in candidates}
    loop = asyncio.get_running_loop()
    result_queue = asyncio.Queue()

    def _producer():
        file_config = deepcopy(multimodal_config)
        file_config.output_folder = batch_output
        try:
            from mx_rag.graphrag.multimodal.parser import DocumentParser

            def _parser_event(event):
                source = event.get("input_file", "")
                candidate = candidates_by_path.get(source) or {}
                on_event({**event, "file_path": source,
                          "filename": candidate.get("filename", "")})

            parser = (DocumentParser(file_config, on_event=_parser_event)
                      if on_event is not None else DocumentParser(file_config))
            for parse_result in parser.parse_stream(file_paths):
                source_path = parse_result.get("input_file", "")
                candidate = candidates_by_path.get(source_path)
                if not candidate:
                    logger.warning(f"batch MinerU result has unknown input: {parse_result}")
                    continue

                item = {
                    "candidate": candidate,
                    "file_path": source_path,
                    "md_path": "",
                    "server": parse_result.get("server", ""),
                    "error": parse_result.get("error", ""),
                }
                if on_event is not None:
                    on_event({
                        "type": "mineru_completed" if parse_result.get("md_file") else "mineru_failed",
                        "file_path": source_path,
                        "filename": candidate.get("filename", ""),
                        "task_id": parse_result.get("task_id", ""),
                        "error": parse_result.get("error", ""),
                    })
                source_md = parse_result.get("md_file")
                if source_md:
                    def _caption_event(event, path=source_path,
                                       name=candidate.get("filename", "")):
                        on_event({**event, "file_path": path, "filename": name})

                    merged_md = _caption_and_merge_mineru_task_output(
                        file_config,
                        parse_result.get("output_dir", ""),
                        source_md,
                        on_progress=_caption_event if on_event is not None else None,
                    )
                    target_md = os.path.splitext(source_path)[0] + ".md"
                    try:
                        shutil.copy2(merged_md, target_md)
                        # Markdown 中的图片引用仍使用 images/<name>，而 batch 目录
                        # 会在批次结束时删除；参照 upload_service 的持久化约定，
                        # 先把图片资产复制到上传目录下的 _multimodal_assets，
                        # 供 _infer_image_metadata 在入库和后续检索时恢复 asset_path。
                        _persist_batch_image_assets(
                            file_config, parse_result.get("output_dir", ""), batch_output
                        )
                        item["md_path"] = target_md
                        logger.info(
                            f"batch MinerU markdown copied: original={source_path}, "
                            f"md={target_md}, server={item['server']}"
                        )
                    except Exception as e:
                        item["error"] = f"copy markdown failed: {e}"
                        logger.error(f"copy batch MinerU markdown failed for {source_path}: {e}")
                else:
                    logger.warning(
                        f"batch MinerU produced no markdown for "
                        f"{candidate.get('filename')}: {item['error']}"
                    )
                loop.call_soon_threadsafe(result_queue.put_nowait, item)
        except Exception as e:
            logger.error(f"batch MinerU parsing failed, fallback to normal parsing: {e}")
            for candidate in candidates:
                loop.call_soon_threadsafe(result_queue.put_nowait, {
                    "candidate": candidate,
                    "file_path": candidate["file_path"],
                    "md_path": "",
                    "server": "",
                    "error": str(e),
                })
        finally:
            loop.call_soon_threadsafe(result_queue.put_nowait, None)

    producer_task = asyncio.create_task(asyncio.to_thread(_producer))

    def _record_producer_outcome(task: asyncio.Task) -> None:
        """producer 结束时立刻记录异常，不等消费侧来 await。

        asyncio.to_thread 包装的线程无法从外部取消，超时路径下如果没人消费
        异常就会得到 "Task exception was never retrieved"，且后台最终是正常
        结束还是再次抛错无从判断。
        """
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error(f"batch MinerU producer failed: {exc}")

    producer_task.add_done_callback(_record_producer_outcome)
    produced = 0
    matched = 0
    # 消费侧超时：每个单文件结果都应在 max_wait 内产出（单任务由解析器
    # 的 deadline 兜底），因此超过该窗口仍无结果时判定 producer 已卡死。
    # 没有该保护时，_producer 卡在轮询中会让本协程永久 await。
    per_item_timeout = _consumer_timeout(multimodal_config, len(candidates))
    reported_paths = set()
    stalled = False
    try:
        while True:
            try:
                item = await asyncio.wait_for(result_queue.get(), timeout=per_item_timeout)
            except asyncio.TimeoutError:
                stalled = True
                break
            if item is None:
                break
            produced += 1
            reported_paths.add(item.get("file_path"))
            if item.get("md_path"):
                matched += 1
            yield item
        if stalled:
            # producer 线程无法从外部打断（阻塞在 requests.sleep 轮询中），
            # 这里只把未返回的文件补成显式失败并返回，避免上传端永久挂起。
            missing = [
                candidate for candidate in candidates
                if candidate["file_path"] not in reported_paths
            ]
            logger.error(
                f"batch MinerU consumer timed out after {per_item_timeout}s, "
                f"marking {len(missing)} file(s) as failed"
            )
            for candidate in missing:
                produced += 1
                yield {
                    "candidate": candidate,
                    "file_path": candidate["file_path"],
                    "md_path": "",
                    "server": "",
                    "error": f"MinerU batch timed out after {per_item_timeout}s",
                }
        # 收尾 producer_task。
        # - 非 stalled：producer 已投递哨兵并即将返回，正常 await 即可（与改动前
        #   一致，异常会在这里抛出）。
        # - stalled：线程仍在后台跑且无法打断，异常已由 _record_producer_outcome
        #   记录，因此只等一个很短的窗口，不再消耗第二份完整预算（否则失败响应
        #   会被成倍延迟）。
        if stalled:
            await asyncio.wait({producer_task}, timeout=_STALLED_FINALIZE_SECONDS)
            if not producer_task.done():
                logger.warning(
                    "batch MinerU producer still running in background after consumer timeout; "
                    "its output will be ignored"
                )
        else:
            await producer_task
        logger.info(f"batch MinerU matched markdown: {matched}/{produced}")
    finally:
        # 清理本批次中间产物：markdown 已复制到源文件同目录、图片资产已持久化到
        # _multimodal_assets，batch 目录内的解压内容不再需要。不清理会持续占用
        # 磁盘，且残留目录会让后续批次误判为「已解析」而回退到普通 Loader。
        # 放在 finally 中，保证消费侧取消、生成器提前关闭或 await producer_task
        # 抛异常时仍执行清理；producer 线程可能仍在后台运行（stalled 路径），
        # 此时目录可能被写入，因此仅在 producer 已结束时清理，否则留给下次启动
        # 的过期清理兜底。
        if not producer_task.done():
            logger.warning(
                "batch MinerU producer still running; skip removing batch dir, "
                f"left for stale cleanup: {batch_output}"
            )
        elif _rmtree_checked(batch_output):
            logger.info(f"removed batch dir: {batch_output}")
