import json
import unittest

from mx_rag.joint_extraction_structured import (CATEGORIES, build_prompt,
                                                json_schema, parse_response)


class TestJointExtractionStructured(unittest.TestCase):
    def setUp(self):
        self.response = {
            "entity_relations": [{"头实体": "控制器", "关系": "关闭", "尾实体": "阀门"}],
            "event_entity_relations": [
                {"事件": "控制器关闭阀门", "实体": ["控制器", "阀门"]},
                {"事件": "系统报警", "实体": ["系统"]},
            ],
            "event_relations": [
                {"头事件": "控制器关闭阀门", "关系": "在之前", "尾事件": "系统报警"}],
        }

    def test_one_object_contains_all_three_categories(self):
        parsed, reason, dropped = parse_response(json.dumps(self.response, ensure_ascii=False))
        self.assertEqual(reason, "ok")
        self.assertEqual(set(parsed), set(CATEGORIES))
        self.assertEqual([len(parsed[key]) for key in CATEGORIES], [1, 2, 1])
        self.assertFalse(any(dropped.values()))

    def test_empty_object_is_structurally_valid_but_reported(self):
        parsed, reason, _ = parse_response(json.dumps({key: [] for key in CATEGORIES}))
        self.assertEqual(reason, "all_categories_empty")
        self.assertEqual(parsed, {key: [] for key in CATEGORIES})

    def test_invalid_items_are_dropped_independently(self):
        response = json.loads(json.dumps(self.response, ensure_ascii=False))
        response["entity_relations"].append({"头实体": "甲", "关系": "自己", "尾实体": "甲"})
        response["event_relations"].append(response["event_relations"][0])
        parsed, reason, dropped = parse_response(json.dumps(response, ensure_ascii=False))
        self.assertEqual(reason, "ok")
        self.assertEqual(len(parsed["entity_relations"]), 1)
        self.assertEqual(dropped["entity_relations"], {"self_loop": 1})
        self.assertEqual(dropped["event_relations"], {"duplicate": 1})

    def test_participants_for_same_event_are_merged(self):
        response = json.loads(json.dumps(self.response, ensure_ascii=False))
        response["event_entity_relations"].append(
            {"事件": "控制器关闭阀门", "实体": ["值班员"]})
        parsed, _, _ = parse_response(json.dumps(response, ensure_ascii=False))
        self.assertEqual(parsed["event_entity_relations"][0]["实体"],
                         ["控制器", "阀门", "值班员"])

    def test_event_relation_requires_declared_events(self):
        response = json.loads(json.dumps(self.response, ensure_ascii=False))
        response["event_relations"].append(
            {"头事件": "系统报警", "关系": "结果", "尾事件": "未声明事件"})
        parsed, reason, dropped = parse_response(json.dumps(response, ensure_ascii=False))
        self.assertEqual(reason, "ok")
        self.assertEqual(len(parsed["event_relations"]), 1)
        self.assertEqual(dropped["event_relations"], {"event_not_declared": 1})

    def test_contract_contains_no_domain_or_routing_rules(self):
        prompt = build_prompt("任意原文")
        self.assertIn("独立完成三类抽取", prompt)
        self.assertIn("不能仅凭段落排列", prompt)
        self.assertIn("A因为B表示B导致A", prompt)
        self.assertIn("已经列出的同名事件", prompt)
        for term in ("Petri", "测试编号", "Windows", "MDTM", "如果出现"):
            self.assertNotIn(term, prompt)
        schema = json_schema()
        self.assertEqual(set(schema["required"]), set(CATEGORIES))

    def test_english_uses_the_same_structured_contract(self):
        response = {
            "entity_relations": [
                {"Head": "controller", "Relation": "closes", "Tail": "valve"},
            ],
            "event_entity_relations": [
                {"Event": "The controller closes the valve", "Entity": ["controller", "valve"]},
                {"Event": "The system raises an alarm", "Entity": ["system"]},
            ],
            "event_relations": [{
                "Head": "The controller closes the valve",
                "Relation": "before",
                "Tail": "The system raises an alarm",
            }],
        }
        parsed, reason, dropped = parse_response(json.dumps(response), chinese=False)

        self.assertEqual(reason, "ok")
        self.assertEqual(parsed, response)
        self.assertFalse(any(dropped.values()))
        self.assertIn("all three knowledge-graph relation categories",
                      build_prompt("source text", chinese=False))
        schema = json_schema(chinese=False)
        entity_properties = schema["properties"]["entity_relations"]["items"]["properties"]
        self.assertEqual(set(entity_properties), {"Head", "Relation", "Tail"})


if __name__ == "__main__":
    unittest.main()
