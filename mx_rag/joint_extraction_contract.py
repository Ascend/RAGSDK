"""Dependency-light prompt and validation contract for joint graph extraction."""

import json
import re
from typing import Optional, Tuple


def build_joint_prompt_v2(text: str, chinese: bool = True) -> str:
    """A single, non-contradictory instruction for the three graph categories."""
    if chinese:
        return (
            "从下方原文同时抽取三类信息，只返回一个 JSON 对象，包含 "
            "entity_relations、event_entity_relations、event_relations 三个数组。"
            "没有依据的类别用空数组，不要为了填满类别编造内容。\n"
            "1. entity_relations：头实体和尾实体必须逐字取自原文；关系简洁准确。"
            "条件、否定、可能性和适用范围必须保留在关系中，不能变成无条件事实。\n"
            "2. event_entity_relations：仅记录原文明确描述的动作或状态变化。"
            "事件须逐字复制原文中完整的句子或分句；实体数组只放原文中参与该事件的实体。"
            "定义、属性、标题、代码语句本身不是已发生的业务事件。\n"
            "3. event_relations：仅当原文明确断言两个不同事件的时间或因果关系时抽取，"
            "关系只能是 在之前、在之后、同时、因为、结果。"
            "两个事件均须逐字复制原文句子或分句。不要根据段落顺序、代码顺序或常识推断；"
            "不要展开传递关系或把条件流程写成已发生事实。\n"
            "不要重复关系，不要输出解释或代码块。字段结构："
            '{"entity_relations":[{"头实体":"原文实体","关系":"关系","尾实体":"原文实体"}],'
            '"event_entity_relations":[{"事件":"原文事件","实体":["原文实体"]}],'
            '"event_relations":[{"头事件":"原文事件","关系":"在之前",'
            '"尾事件":"原文事件"}]}\n原文：\n' + text
        )
    return (
        "Extract three categories from the passage into one JSON object with "
        "entity_relations, event_entity_relations, and event_relations arrays. "
        "Use empty arrays when unsupported. Entity and event strings must be exact "
        "contiguous spans from the passage. Preserve conditions, negation, and "
        "hypothetical modality. Events are explicit actions or state changes, not "
        "definitions, attributes, headings, or code statements. Extract temporal "
        "or causal event links only when explicitly asserted; do not infer from "
        "text order or add transitive links. Never invent facts or duplicate edges. "
        'Shape: {"entity_relations":[{"Head":"entity","Relation":"relation",'
        '"Tail":"entity"}],"event_entity_relations":[{"Event":"event",'
        '"Entity":["entity"]}],"event_relations":[{"Head":"event",'
        '"Relation":"before","Tail":"event"}]}\nPassage:\n' + text
    )


def joint_json_schema(chinese: bool = True) -> dict:
    """JSON Schema for servers supporting constrained chat completion output."""
    entity_fields = ("头实体", "关系", "尾实体") if chinese else ("Head", "Relation", "Tail")
    event_entity_fields = ("事件", "实体") if chinese else ("Event", "Entity")
    event_fields = ("头事件", "关系", "尾事件") if chinese else ("Head", "Relation", "Tail")

    def triple(fields: tuple[str, ...]) -> dict:
        return {"type": "object", "properties": {field: {"type": "string"} for field in fields},
                "required": list(fields), "additionalProperties": False}

    event_entity = triple(event_entity_fields)
    event_entity["properties"][event_entity_fields[1]] = {
        "type": "array", "items": {"type": "string"},
    }
    return {
        "type": "object",
        "properties": {
            "entity_relations": {"type": "array", "items": triple(entity_fields)},
            "event_entity_relations": {"type": "array", "items": event_entity},
            "event_relations": {"type": "array", "items": triple(event_fields)},
        },
        "required": ["entity_relations", "event_entity_relations", "event_relations"],
        "additionalProperties": False,
    }


def build_joint_prompt(user_prompts: dict, text: str, chinese: bool = True) -> str:
    """Keep semantic rules while removing conflicting per-category JSON templates."""
    sections = []
    titles = (("entity_relation", "实体关系"),
              ("event_entity", "事件与实体"),
              ("event_relation", "事件关系"))
    for key, title in titles:
        instruction = user_prompts[key]
        for suffix in ("## 示例", "## JSON 格式", "## 待分析文本",
                       "The output should strictly adhere", "Please strictly output",
                       "Here is the passage:"):
            instruction = instruction.split(suffix, 1)[0]
        instruction = instruction.split("\n[", 1)[0]
        instruction = "\n".join(
            line for line in instruction.splitlines()
            if not re.search(r"输出.*JSON|JSON.*格式|^\s*4\.\s*输出", line, re.I)
        )
        sections.append(f"[{title}]\n{instruction.strip()}")
    if chinese:
        instruction = (
            "请只分析末尾的待分析文本，同时完成下面三类抽取。只返回一个 JSON 对象，"
            "不要解释、代码块或独立的 JSON 数组。对象必须包含 entity_relations、"
            "event_entity_relations、event_relations 三个键，每个值都是数组；无对应事实时用空数组。"
            "实体关系元素使用头实体/关系/尾实体三个字符串字段；"
            "事件与实体元素使用事件字符串和实体字符串数组；"
            "事件关系元素使用头事件/关系/尾事件三个字符串字段。"
            "不要编造，所有事件须能在原文找到。"
            "只有原文明确说明两个不同事件之间的先后、同时或因果关系，才抽取事件关系；"
            "标题顺序、段落顺序、代码语句排列以及“最后”等行文词，不足以证明事件关系。"
            "定义和属性本身不是已发生的事件；明确的流程规则可以保留，"
            "但不能表述成已经发生的事实。"
            "对于“当/如果/若……时，才……”等条件定义或流程规则，"
            "实体关系必须保留条件；如果抽取其中明确说明的事件先后或因果，"
            "头尾事件或关系也必须保留原文条件和假设语气，不能写成无条件事实。"
            "无法忠实表达时宁可不抽取。"
            "代码片段中的 include、声明、赋值、分支、日志和返回语句本身不是业务事件；"
            "只有相邻自然语言明确解释的事实才可抽取。"
        )
    else:
        instruction = (
            "Extract the three categories from the passage below. Return only one JSON object, "
            "without Markdown or explanation. It must contain entity_relations, "
            "event_entity_relations and event_relations, each an array. "
            "Entity relations and event relations use Head/Relation/Tail strings; "
            "event-entity items use Event string and Entity string array. "
            "Use empty arrays when no facts exist. Do not invent facts. "
            "Extract an event relation only when the passage explicitly states a temporal "
            "or causal link between two distinct events. Paragraph order, code statement "
            "order, and discourse markers alone are not evidence. Definitions and "
            "attributes are not observed events. Explicit process rules may be captured "
            "only with their conditions and hypothetical modality preserved in the "
            "entities or event relation; never present them as observed facts. "
            "Code includes, declarations, assignments, branches, "
            "logs, and returns alone are not business events."
        )
    if chinese:
        shape = (
            '以下 JSON 仅示意字段结构，不是抽取结果；不要照抄占位符。'
            '每个数组可有多项，没有原文支持的事实时必须用空数组。\n'
            '{"entity_relations": [{"头实体": "<原文实体>", "关系": "<原文关系>", '
            '"尾实体": "<原文实体>"}], '
            '"event_entity_relations": [{"事件": "<原文事件完整句子>", '
            '"实体": ["<原文实体>"]}], '
            '"event_relations": [{"头事件": "<原文事件完整句子>", '
            '"关系": "<原文支持的时序或因果关系>", '
            '"尾事件": "<原文事件完整句子>"}]}\n'
            '待分析文本：\n'
        )
    else:
        shape = (
            'The JSON below shows field names only, not facts. Never copy placeholders. '
            'Each array may have multiple items; use [] when no facts are supported.\n'
            '{"entity_relations": [{"Head": "<entity>", "Relation": "<relation>", '
            '"Tail": "<entity>"}], '
            '"event_entity_relations": [{"Event": "<complete event sentence>", '
            '"Entity": ["<entity>"]}], '
            '"event_relations": [{"Head": "<complete event sentence>", '
            '"Relation": "<temporal or causal relation>", '
            '"Tail": "<complete event sentence>"}]}\n'
            'Passage:\n'
        )
    return instruction + "\n\n" + "\n\n".join(sections) + "\n\n" + shape + text


def parse_joint_response_with_reason(response: str, chinese: bool = True) -> Tuple[Optional[dict], str]:
    """Validate the exact shape consumed by GraphMerger; never expose response text in reason."""
    if not isinstance(response, str) or not response.strip():
        return None, "empty_response"
    start, end = response.find("{"), response.rfind("}")
    if start < 0 or end <= start:
        return None, "no_json_object"
    raw = response[start:end + 1]
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        try:
            from json_repair import repair_json
            data = json.loads(repair_json(raw, ensure_ascii=False))
        except (ImportError, json.JSONDecodeError, TypeError, ValueError):
            return None, "invalid_json"
    if not isinstance(data, dict):
        return None, "not_json_object"
    schema = ({
        "entity_relations": ("头实体", "关系", "尾实体"),
        "event_entity_relations": ("事件", "实体"),
        "event_relations": ("头事件", "关系", "尾事件"),
    } if chinese else {
        "entity_relations": ("Head", "Relation", "Tail"),
        "event_entity_relations": ("Event", "Entity"),
        "event_relations": ("Head", "Relation", "Tail"),
    })
    for category, fields in schema.items():
        if category not in data:
            return None, f"missing_category:{category}"
        values = data[category]
        if not isinstance(values, list):
            return None, f"category_not_list:{category}"
        for item in values:
            if not isinstance(item, dict):
                return None, f"item_not_object:{category}"
            for field in fields:
                value = item.get(field)
                if category == "event_entity_relations" and field in ("实体", "Entity"):
                    if not isinstance(value, list) or not value or not all(
                            isinstance(entity, str) and entity.strip() for entity in value):
                        return None, f"invalid_field:{category}:{field}"
                elif not isinstance(value, str) or not value.strip():
                    return None, f"invalid_field:{category}:{field}"
    if not any(data[category] for category in schema):
        return None, "all_categories_empty"
    return data, "ok"


def validate_joint_quality(data: dict, chinese: bool = True) -> str:
    """Reject graph edges that GraphMerger would silently discard as self-loops."""
    pairs = (("entity_relations", "头实体", "尾实体"),
             ("event_relations", "头事件", "尾事件")) if chinese else (
                 ("entity_relations", "Head", "Tail"),
                 ("event_relations", "Head", "Tail"))
    for category, head_key, tail_key in pairs:
        for relation in data[category]:
            if relation[head_key].strip() == relation[tail_key].strip():
                return f"self_loop:{category}"
    return "ok"


def validate_joint_grounding(data: dict, text: str, chinese: bool = True) -> str:
    """Reject nodes without a source span; this cannot prove semantic completeness."""
    if not isinstance(text, str):
        return "invalid_source_text"
    source = re.sub(r"\s+", "", text)
    # A combinatorial event graph from a short chunk is more likely to encode
    # sentence adjacency than asserted relations. Reject rather than store it.
    sentence_count = max(1, len(re.findall(r"[。.!?！？]", text)))
    if len(data["event_relations"]) > max(12, 2 * sentence_count):
        return "event_relation_explosion"
    fields = ({
        "entity_relations": ("头实体", "尾实体"),
        "event_entity_relations": ("事件", "实体"),
        "event_relations": ("头事件", "尾事件"),
    } if chinese else {
        "entity_relations": ("Head", "Tail"),
        "event_entity_relations": ("Event", "Entity"),
        "event_relations": ("Head", "Tail"),
    })
    for category, keys in fields.items():
        for item in data[category]:
            for key in keys:
                values = item[key] if isinstance(item[key], list) else [item[key]]
                for value in values:
                    if re.sub(r"\s+", "", value) not in source:
                        return f"ungrounded:{category}:{key}"
    return "ok"
