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
# 解决图片识别漏行、表格仅描述不还原、检索召回率低的问题。
IMAGE_INIT_PROMPT_CN = (
    "请仔细观察这张图片，按以下步骤进行处理：\n"
    "第一步：判断图片类型——是「文字/表格密集型」（如表格、表单、票据、文档截图、清单、报表）还是「场景/实物型」（如照片、示意图、流程图）。\n"
    "第二步：根据类型采用不同策略：\n"
    "- 若为「文字/表格密集型」：必须逐行逐字提取图片上所有可见文字，不得遗漏任何一行。"
    "若是表格，请用Markdown表格语法（| 列1 | 列2 |）完整还原每一行每一列的数据，表头和数据行必须齐全。"
    "若是表单或清单，请逐行列出每一项的字段名和对应值。保留原始的行列对应关系，不得概括或省略。\n"
    "- 若为「场景/实物型」：提供详细视觉描述，包括关键物体、空间关系、显著特征、可观察的动作或事件。"
    "同时提取图片中所有可见的文字（如标签、招牌、标注、水印等），逐字记录。\n"
    "第三步：在提取完成后，请再次检查图片，确认是否有遗漏的文字行或表格数据。若有遗漏，补充完整。\n"
    "禁止省略：严禁使用「...」「省略」「其他行类似」等省略表达，必须将图片上每一行、每一个单元格的完整内容全部逐字输出，不论内容多长。\n"
    "要求：以清晰、结构化的中文回答。不要出现英文段落。不要添加图片中不存在的臆测内容。"
)

IMAGE_FINE_PROMPT_CN = (
    "请仔细对照以上提取结果与图片原始内容，执行以下校验：\n"
    "1. 逐行核查：图片上的每一行文字是否都已在提取结果中？若有遗漏的行，请现在补充。\n"
    "2. 表格核查：若图片含表格，检查每个单元格是否都已提取？行列对应关系是否正确？若有缺失或错误，请纠正。\n"
    "3. 文字准确性：检查是否有错字、漏字、多字？若有，请修正。\n"
    "4. 完整性确认：确认提取结果已包含图片上的所有可见信息，无任何遗漏。\n"
    "5. 禁止省略：严禁使用「...」「省略」「其他行类似」等省略表达，必须将图片上每一行、每一个单元格的完整内容全部逐字输出，不论内容多长。\n"
    "请输出校验后的完整结果（包含所有已修正和补充的内容）。"
    "以清晰、结构化的中文回答。不要出现英文段落。"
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
