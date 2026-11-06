"""Generic one-call contract for the three existing graph relation categories.

This module deliberately contains no document-type, domain-term, or keyword
routing rules. It validates output structure only; semantic quality is measured
with audits rather than encoded as brittle application rules.
"""

import json
from typing import Optional, Tuple


CATEGORIES = ("entity_relations", "event_entity_relations", "event_relations")
EVENT_RELATIONS = ("在之前", "在之后", "同时", "因为", "结果")
EVENT_RELATIONS_EN = ("before", "after", "at the same time", "because", "as a result")

# Aliases apply to field names only. Values and the event-relation vocabulary
# still have to satisfy the selected language's existing contract.
FIELD_ALIASES = {
    "entity_relations": (("头实体", "Head", "head"),
                         ("关系", "Relation", "relation"),
                         ("尾实体", "Tail", "tail")),
    "event_entity_relations": (("事件", "Event", "event"),
                               ("实体", "Entity", "entity")),
    "event_relations": (("头事件", "Head", "head"),
                        ("关系", "Relation", "relation"),
                        ("尾事件", "Tail", "tail")),
}


def build_prompt(text: str, chinese: bool = True) -> str:
    if not chinese:
        return (
            "Extract all three knowledge-graph relation categories from the passage in one request "
            "and return only a JSON object matching the supplied JSON Schema. The object must contain "
            "entity_relations, event_entity_relations, and event_relations arrays. Extract explicit "
            "entity facts; explicit actions, processes, or state changes with their participating "
            "entities; and temporal or causal links that the passage explicitly states between events. "
            "Definitions, attributes, capabilities, classifications, and citations are entity facts, "
            "not events. Do not infer event links from paragraph order, code order, table columns, "
            "co-occurrence, or common knowledge. Event relations may only be before, after, "
            "at the same time, because, or as a result. Head and Tail events must exactly match events "
            "already declared in event_entity_relations. Preserve important subjects, conditions, "
            "negation, and uncertainty. Use empty arrays only when the passage truly has no supported "
            "items. Do not invent facts or output explanations or Markdown.\nPassage:\n" + text
        )
    return (
        "根据下方原文一次抽取三类知识图谱关系，并只返回符合 JSON Schema 的 JSON 对象。"
        "对象必须包含 entity_relations、event_entity_relations、event_relations 三个数组。"
        "请独立完成三类抽取，不要因为某项事实已经写入实体关系就省略事件类。"
        "第一，提取原文明确表达的实体事实。"
        "第二，只把原文明确发生或将要发生的动作、过程或状态变化作为事件，并列出参与实体；"
        "定义、属性、能力、分类、引用和一般性静态陈述应保留为实体事实，不要改写成事件。"
        "第三，只在原文明确信息支持时提取事件之间的时间或因果联系；"
        "不能仅凭段落排列、代码排列、表格列顺序、并列、类比或共同出现推断事件关系。"
        "事件关系只使用：在之前、在之后、同时、因为、结果。"
        "方向必须满足：A在之前B表示A先发生；A在之后B表示A后发生；A同时B表示两者同时发生；"
        "A因为B表示B导致A；A结果B表示A导致B。"
        "event_relations 中的头事件和尾事件必须使用 event_entity_relations 中已经列出的同名事件。"
        "事件可做简洁归纳，但要保留重要主体、条件、否定和不确定性。"
        "三类结果都要尽量完整，但不能为了填满数组而编造；确实没有对应内容时才使用空数组。"
        "不要输出解释、Markdown 或 JSON 之外的文字。\n原文：\n" + text
    )


def json_schema(chinese: bool = True) -> dict:
    def obj(properties: dict) -> dict:
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}

    string = {"type": "string"}
    entity_fields = (("头实体", "关系", "尾实体") if chinese
                     else ("Head", "Relation", "Tail"))
    event_entity_fields = (("事件", "实体") if chinese else ("Event", "Entity"))
    event_fields = (("头事件", "关系", "尾事件") if chinese
                    else ("Head", "Relation", "Tail"))
    event_relations = EVENT_RELATIONS if chinese else EVENT_RELATIONS_EN
    return obj({
        "entity_relations": {"type": "array", "items": obj({
            entity_fields[0]: string, entity_fields[1]: string, entity_fields[2]: string,
        })},
        "event_entity_relations": {"type": "array", "items": obj({
            event_entity_fields[0]: string,
            event_entity_fields[1]: {"type": "array", "items": string},
        })},
        "event_relations": {"type": "array", "items": obj({
            event_fields[0]: string,
            event_fields[1]: {"type": "string", "enum": list(event_relations)},
            event_fields[2]: string,
        })},
    })


def _nonempty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _normalize_item_fields(item: object, category: str, chinese: bool) -> Tuple[Optional[dict], str]:
    """Normalize known aliases without guessing missing fields or coercing values."""
    groups = FIELD_ALIASES[category]
    if not isinstance(item, dict) or set(item) - {name for group in groups for name in group}:
        return None, "invalid_item"
    normalized = {}
    for group in groups:
        present = [name for name in group if name in item]
        if not present:
            return None, "invalid_item"
        value = item[present[0]]
        if any(type(item[name]) is not type(value) or item[name] != value for name in present[1:]):
            return None, "conflicting_aliases"
        normalized[group[0 if chinese else 1]] = value
    return normalized, "ok"


def parse_response(response: str, chinese: bool = True) -> Tuple[Optional[dict], str, dict]:
    """Normalize field aliases, validate structure, and deduplicate edges.

    Explicitly empty results and semantic filtering remain valid. A nonempty
    response lost to structural errors must trigger the caller's failure path,
    rather than be recorded as a successful extraction with no relations.
    """
    dropped = {category: {} for category in CATEGORIES}
    if not isinstance(response, str) or not response.strip():
        return None, "empty_response", dropped
    try:
        data = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return None, "invalid_json", dropped
    if not isinstance(data, dict) or set(data) != set(CATEGORIES):
        return None, "invalid_categories", dropped
    if any(not isinstance(data[category], list) for category in CATEGORIES):
        return None, "category_not_list", dropped

    cleaned = {category: [] for category in CATEGORIES}
    specifications = ({
        "entity_relations": ("头实体", "关系", "尾实体"),
        "event_relations": ("头事件", "关系", "尾事件"),
    } if chinese else {
        "entity_relations": ("Head", "Relation", "Tail"),
        "event_relations": ("Head", "Relation", "Tail"),
    })
    allowed_event_relations = EVENT_RELATIONS if chinese else EVENT_RELATIONS_EN
    for category, fields in specifications.items():
        seen = set()
        for item in data[category]:
            item, item_reason = _normalize_item_fields(item, category, chinese)
            if item is None or any(not _nonempty_string(item[field]) for field in fields):
                reason = item_reason if item is None else "invalid_item"
                dropped[category][reason] = dropped[category].get(reason, 0) + 1
                continue
            if item[fields[0]].strip() == item[fields[2]].strip():
                dropped[category]["self_loop"] = dropped[category].get("self_loop", 0) + 1
                continue
            if (category == "event_relations"
                    and item[fields[1]] not in allowed_event_relations):
                dropped[category]["invalid_relation"] = dropped[category].get(
                    "invalid_relation", 0) + 1
                continue
            key = tuple(item[field].strip() for field in fields)
            if key in seen:
                dropped[category]["duplicate"] = dropped[category].get("duplicate", 0) + 1
                continue
            seen.add(key)
            cleaned[category].append({field: item[field].strip() for field in fields})

    event_key, entity_key = ("事件", "实体") if chinese else ("Event", "Entity")
    participation = {}
    for item in data["event_entity_relations"]:
        item, item_reason = _normalize_item_fields(item, "event_entity_relations", chinese)
        if (item is None
                or not _nonempty_string(item.get(event_key))
                or not isinstance(item.get(entity_key), list)
                or not item[entity_key]
                or any(not _nonempty_string(entity) for entity in item[entity_key])):
            category = "event_entity_relations"
            reason = item_reason if item is None else "invalid_item"
            dropped[category][reason] = dropped[category].get(reason, 0) + 1
            continue
        event = item[event_key].strip()
        entities = participation.setdefault(event, [])
        for entity in item[entity_key]:
            entity = entity.strip()
            if entity not in entities:
                entities.append(entity)
            else:
                category = "event_entity_relations"
                dropped[category]["duplicate_entity"] = dropped[category].get(
                    "duplicate_entity", 0) + 1
    cleaned["event_entity_relations"] = [
        {event_key: event, entity_key: entities} for event, entities in participation.items()
    ]
    declared_events = set(participation)
    linked_event_relations = []
    event_fields = specifications["event_relations"]
    for item in cleaned["event_relations"]:
        if item[event_fields[0]] not in declared_events or item[event_fields[2]] not in declared_events:
            category = "event_relations"
            dropped[category]["event_not_declared"] = dropped[category].get(
                "event_not_declared", 0) + 1
            continue
        linked_event_relations.append(item)
    cleaned["event_relations"] = linked_event_relations
    if not any(cleaned.values()) and any(
            counts.get("invalid_item", 0) or counts.get("conflicting_aliases", 0)
            for counts in dropped.values()):
        return None, "invalid_relation_items", dropped
    reason = "ok" if any(cleaned.values()) else "all_categories_empty"
    return cleaned, reason, dropped
