#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------
This file is part of the RAGSDK project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

RAGSDK is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

MULTIMODAL_INIT_PROMPT_CN = (
    "请提供此图像的详细视觉描述。包括关键物体、它们的空间关系、显著的视觉特征以及任何可观察到的动作或事件。"
    "如果存在表格信息，则提取表格的所有信息以及表格间可能存在的逻辑关系，如果没有则不要增加无用内容。"
    "请以清晰、结构化的中文段落进行回答。不要出现英文段落。"
)

MULTIMODAL_FINE_PROMPT_CN = (
    "请根据以上的描述信息增加关于此图像的一些细节信息，如果没有则不要增加无用内容。"
    "请以清晰、结构化的中文段落进行回答。不要出现英文段落。"
)

# ==================== 图片处理专用 Prompt（用于独立图片文件的解析入库） ====================
# 与 MULTIMODAL_INIT_PROMPT_CN / MULTIMODAL_FINE_PROMPT_CN 并列，互不影响。
# 针对独立图片文件（JPG/PNG）的解析场景，强调逐行逐字提取与表格结构化还原，
# 解决图片识别漏行、表格仅描述不还原、输出被截断、检索召回率低的问题。
#
# 设计要点：
# 1. 禁止输出"第一步/第二步"等思维链过程，直接输出最终结果，避免入库噪声
# 2. 强制使用 Markdown 表格语法（|），禁止 HTML 标签（<table>/<tr>/<td>）
# 3. 完整性硬约束：必须输出图片上所有可见行，禁止用"..."或"等等"截断
# 4. 提供表格格式示例，让模型有明确参照
IMAGE_INIT_PROMPT_CN = (
    "请提取这张图片上的所有可见信息，直接输出最终结果，不要输出任何分析过程、判断步骤或\"第一步/第二步\"等说明文字。\n"
    "根据图片内容采用以下对应格式：\n"
    "\n"
    "【若图片为表格、票据、清单、报表、明细等结构化数据】\n"
    "必须使用 Markdown 表格语法完整还原，表头和所有数据行必须齐全，不得遗漏任何一行。\n"
    "格式示例：\n"
    "| 项目编码 | 项目名称 | 数量/单位 | 单价 | 金额(元) | 备注 |\n"
    "|---|---|---|---|---|---|\n"
    "| 210127000008 | [甲]10%葡萄糖注射液 | 1.00袋 | 2.78 | 2.78 | 0.00;0.00 |\n"
    "要求：\n"
    "- 逐行逐字提取图片上的所有数据行，必须输出到图片最后一行为止，不得省略、不得用\"...\"或\"等等\"截断\n"
    "- 表格下方的小计、合计、印章文字等也必须完整列出\n"
    "- 严格保留原始的行列对应关系，不得合并单元格或概括内容\n"
    "- 数字、符号、单位必须与图片完全一致\n"
    "\n"
    "【若图片为照片、示意图、流程图等场景型内容】\n"
    "提供详细视觉描述，包括关键物体、空间关系、显著特征、可观察的动作或事件。\n"
    "同时逐字提取图片中所有可见文字（标签、招牌、标注、水印等）。\n"
    "\n"
    "硬性要求：\n"
    "- 严禁使用 <table> <tr> <td> 等 HTML 标签\n"
    "- 严禁输出\"该图片为...型\"\"第一步\"\"第二步\"等过程性说明\n"
    "- 以清晰、结构化的中文回答，不要出现英文段落\n"
    "- 不要添加图片中不存在的臆测内容"
)

IMAGE_FINE_PROMPT_CN = (
    "请对照以上提取结果与图片原始内容，执行完整性校验并直接输出校验后的完整结果（不要输出校验过程说明）：\n"
    "1. 逐行核查：图片上的每一行文字是否都已出现在提取结果中？若有遗漏的行，请补充完整。\n"
    "2. 表格核查：若图片含表格，检查每个数据行是否都已提取？行列对应关系是否正确？数字是否准确？若有缺失或错误，请纠正。\n"
    "3. 截断核查：提取结果是否以\"...\"或\"等等\"结尾？若是，说明被截断，请继续补充后续所有行直到图片最后一行。\n"
    "4. 格式核查：是否使用了 HTML 标签？若是，请转换为 Markdown 表格语法。\n"
    "\n"
    "请直接输出校验后的完整最终结果（包含所有已修正和补充的内容），保持 Markdown 表格格式。"
    "不要输出\"校验过程\"\"修正记录\"等说明文字。以清晰、结构化的中文回答。"
)

MULTIMODAL_INIT_PROMPT_EN = (
    "Please provide a detailed visual description of this image. "
    "Include key objects, their spatial relationships, notable visual features, "
    "and any observable actions or events."
    "Respond in clear, structured English paragraphs."
)

MULTIMODAL_FINE_PROMPT_EN = (
    "Please verify whether the provided text information matches the image content "
    "without any discrepancies. If there are inconsistencies, provide a description "
    "of the necessary corrections and improvements."
    "Respond in clear, structured English paragraphs."
)
