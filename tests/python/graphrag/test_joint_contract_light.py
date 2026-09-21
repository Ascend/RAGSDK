"""Tests for the dependency-light joint extraction contract."""

import json
import unittest

from mx_rag.joint_extraction_contract import (build_joint_prompt, build_joint_prompt_v2,
                                              joint_json_schema, parse_joint_response_with_reason,
                                              validate_joint_quality, validate_joint_grounding)


DEFAULT_PROMPTS = {
    "entity_relation": "提取实体关系。",
    "event_entity": "提取事件参与实体。",
    "event_relation": "提取事件关系。",
}


class TestJointContractLight(unittest.TestCase):
    def test_v2_prompt_is_one_consistent_three_category_instruction(self):
        prompt = build_joint_prompt_v2("如果甲启动，乙才报警。")
        self.assertIn("entity_relations", prompt)
        self.assertIn("event_entity_relations", prompt)
        self.assertIn("event_relations", prompt)
        self.assertIn("逐字复制", prompt)
        self.assertIn("不能变成无条件事实", prompt)
        self.assertNotIn("逐句进行事件抽取", prompt)
        self.assertTrue(prompt.endswith("如果甲启动，乙才报警。"))

    def test_joint_json_schema_requires_all_three_categories(self):
        schema = joint_json_schema()
        self.assertEqual(set(schema["required"]), {
            "entity_relations", "event_entity_relations", "event_relations"})
        event_entity = schema["properties"]["event_entity_relations"]["items"]
        self.assertEqual(event_entity["properties"]["实体"]["type"], "array")
        self.assertEqual(set(event_entity["required"]), {"事件", "实体"})

    def test_prompt_removes_independent_json_templates(self):
        prompts = {
            "entity_relation": "## 目标\n提取实体关系。\n## 示例\n[{\"头实体\": \"甲\"}]\n## 待分析文本",
            "event_entity": "提取事件实体。\n## JSON 格式\n[{\"事件\": \"甲\"}]\n## 待分析文本",
            "event_relation": "提取事件关系。\n## JSON 格式\n[{\"头事件\": \"甲\"}]",
        }
        prompt = build_joint_prompt(prompts, "甲加入乙。")
        self.assertNotIn("## 示例", prompt)
        self.assertNotIn("## JSON 格式", prompt)
        self.assertIn('"entity_relations": [{"头实体":', prompt)
        self.assertIn('"event_entity_relations": [{"事件":', prompt)
        self.assertIn('"event_relations": [{"头事件":', prompt)
        self.assertIn("没有原文支持的事实时必须用空数组", prompt)
        self.assertTrue(prompt.endswith("甲加入乙。"))

    def test_prompt_requires_grounded_events_and_preserved_conditions(self):
        prompt = build_joint_prompt(DEFAULT_PROMPTS, "当 A=B 时，结果为 C。")
        self.assertIn("段落顺序", prompt)
        self.assertIn("条件定义", prompt)
        self.assertIn("假设语气", prompt)
        self.assertIn("代码片段", prompt)
        self.assertIn("当 A=B 时，结果为 C。", prompt)

    def test_valid_joint_response(self):
        response = json.dumps({
            "entity_relations": [{"头实体": "甲", "关系": "加入", "尾实体": "乙"}],
            "event_entity_relations": [{"事件": "甲加入乙。", "实体": ["甲", "乙"]}],
            "event_relations": [],
        }, ensure_ascii=False)
        data, reason = parse_joint_response_with_reason(response)
        self.assertEqual(reason, "ok")
        self.assertEqual(data["entity_relations"][0]["头实体"], "甲")

    def test_reason_does_not_reveal_response_content(self):
        data, reason = parse_joint_response_with_reason(
            '{"entity_relations": [], "secret": "private document content"}'
        )
        self.assertIsNone(data)
        self.assertEqual(reason, "missing_category:event_entity_relations")
        self.assertNotIn("private", reason)

    def test_self_loop_is_rejected_before_graph_merge(self):
        data = {
            "entity_relations": [{"头实体": "甲", "关系": "连接", "尾实体": "乙"}],
            "event_entity_relations": [],
            "event_relations": [{"头事件": "同一事件", "关系": "描述", "尾事件": " 同一事件 "}],
        }
        self.assertEqual(validate_joint_quality(data), "self_loop:event_relations")
        data["event_relations"] = []
        self.assertEqual(validate_joint_quality(data), "ok")
        data["entity_relations"][0]["尾实体"] = "甲"
        self.assertEqual(validate_joint_quality(data), "self_loop:entity_relations")

    def test_grounding_checks_all_three_relation_categories(self):
        source = "当温度升高时，控制器停止输出。随后设备报警。"
        data = {
            "entity_relations": [{"头实体": "控制器", "关系": "在温度升高时停止", "尾实体": "输出"}],
            "event_entity_relations": [{"事件": "控制器停止输出。", "实体": ["控制器"]}],
            "event_relations": [{"头事件": "控制器停止输出。", "关系": "随后",
                                  "尾事件": "设备报警。"}],
        }
        self.assertEqual(validate_joint_grounding(data, source), "ok")
        data["event_relations"][0]["尾事件"] = "设备恢复供电。"
        self.assertEqual(validate_joint_grounding(data, source),
                         "ungrounded:event_relations:尾事件")
        data["event_relations"][0]["尾事件"] = "设备报警。"
        data["event_entity_relations"][0]["实体"] = ["不存在的实体"]
        self.assertEqual(validate_joint_grounding(data, source),
                         "ungrounded:event_entity_relations:实体")

    def test_event_participants_cannot_be_empty(self):
        data, reason = parse_joint_response_with_reason(json.dumps({
            "entity_relations": [],
            "event_entity_relations": [{"事件": "甲加入团队。", "实体": []}],
            "event_relations": [],
        }, ensure_ascii=False))
        self.assertIsNone(data)
        self.assertEqual(reason, "invalid_field:event_entity_relations:实体")

    def test_short_chunk_event_relation_explosion_is_rejected(self):
        data = {"entity_relations": [], "event_entity_relations": [],
                "event_relations": [
                    {"头事件": "甲启动。", "关系": "在之前", "尾事件": "乙停止。"}
                    for _ in range(13)
                ]}
        self.assertEqual(validate_joint_grounding(data, "甲启动。乙停止。"),
                         "event_relation_explosion")


if __name__ == "__main__":
    unittest.main()
