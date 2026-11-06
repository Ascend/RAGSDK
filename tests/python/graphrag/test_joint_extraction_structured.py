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

    def test_lowercase_and_titlecase_aliases_preserve_all_categories(self):
        aliases = {"头实体": "head", "头事件": "head", "关系": "relation",
                   "尾实体": "tail", "尾事件": "tail", "事件": "event", "实体": "entity"}
        for titlecase in (False, True):
            with self.subTest(titlecase=titlecase):
                response = {
                    category: [{(aliases[k].title() if titlecase else aliases[k]): v
                                for k, v in item.items()} for item in rows]
                    for category, rows in self.response.items()
                }
                parsed, reason, dropped = parse_response(json.dumps(response))
                self.assertEqual(parsed, self.response)
                self.assertEqual(reason, "ok")
                self.assertFalse(any(dropped.values()))

    def test_video_response_with_mixed_and_equivalent_aliases(self):
        response = {key: [] for key in CATEGORIES}
        response["entity_relations"] = [
            {"head": "三位男性嘉宾", "relation": "围坐", "tail": "一张木桌"},
            {"头实体": "木桌", "Head": "木桌", "relation": "摆放", "Tail": "饮料"},
            {"head": "木桌", "Relation": "摆放", "尾实体": "蓝色底座的汽车模型"},
        ]
        parsed, reason, dropped = parse_response(json.dumps(response))
        self.assertEqual(reason, "ok")
        self.assertEqual(parsed["entity_relations"], [
            {"头实体": "三位男性嘉宾", "关系": "围坐", "尾实体": "一张木桌"},
            {"头实体": "木桌", "关系": "摆放", "尾实体": "饮料"},
            {"头实体": "木桌", "关系": "摆放", "尾实体": "蓝色底座的汽车模型"},
        ])
        self.assertFalse(any(dropped.values()))

    def test_invalid_structures_are_not_successful_empty_results(self):
        cases = [
            ("entity_relations", {"head": "甲", "Head": "乙", "relation": "连接", "tail": "丙"},
             "conflicting_aliases"),
            ("entity_relations", {"head": "甲", "relation": "连接"}, "invalid_item"),
            ("entity_relations", {"head": "甲", "relation": "连接", "tail": 1}, "invalid_item"),
            ("entity_relations", {"head": "甲", "relation": "连接", "tail": "乙", "extra": 1},
             "invalid_item"),
            ("entity_relations", None, "invalid_item"),
            ("event_entity_relations", {"event": "启动", "entity": "控制器"}, "invalid_item"),
            ("event_entity_relations", {"事件": "启动", "实体": []}, "invalid_item"),
            ("event_entity_relations", {"event": "启动", "entity": [1]}, "invalid_item"),
            ("event_relations", {"头实体": "启动", "relation": "在之前", "tail": "停止"},
             "invalid_item"),
        ]
        for category, item, cause in cases:
            with self.subTest(category=category, item=item):
                response = {key: [] for key in CATEGORIES}
                response[category] = [item]
                parsed, reason, dropped = parse_response(json.dumps(response))
                self.assertIsNone(parsed)
                self.assertEqual(reason, "invalid_relation_items")
                self.assertEqual(dropped[category], {cause: 1})

    def test_partial_invalid_items_preserve_valid_relations(self):
        self.response["entity_relations"].append(
            {"head": "甲", "Head": "乙", "relation": "连接", "tail": "丙"})
        parsed, reason, dropped = parse_response(json.dumps(self.response))
        self.assertEqual(reason, "ok")
        self.assertEqual(len(parsed["entity_relations"]), 1)
        self.assertEqual(dropped["entity_relations"], {"conflicting_aliases": 1})

    def test_semantic_filters_still_apply_after_alias_normalization(self):
        response = {key: [] for key in CATEGORIES}
        response["event_relations"] = [
            {"head": "启动", "relation": "在之前", "tail": "启动"},
            {"head": "启动", "relation": "在之前", "tail": "停止"},
            {"head": "启动", "relation": "before", "tail": "停止"},
        ]
        parsed, reason, dropped = parse_response(json.dumps(response))
        self.assertEqual(parsed, {key: [] for key in CATEGORIES})
        self.assertEqual(reason, "all_categories_empty")
        self.assertEqual(dropped["event_relations"],
                         {"self_loop": 1, "event_not_declared": 1, "invalid_relation": 1})

    def test_english_mode_normalizes_keys_without_translating_values(self):
        response = {key: [] for key in CATEGORIES}
        response["entity_relations"] = [{"head": "甲", "关系": "连接", "tail": "乙"}]
        parsed, reason, _ = parse_response(json.dumps(response), chinese=False)
        self.assertEqual(reason, "ok")
        self.assertEqual(parsed["entity_relations"],
                         [{"Head": "甲", "Relation": "连接", "Tail": "乙"}])

    def test_aliases_share_deduplication_and_participation_merging(self):
        self.response["entity_relations"].append(
            {"head": "控制器", "relation": "关闭", "tail": "阀门"})
        self.response["event_entity_relations"].append(
            {"event": "控制器关闭阀门", "entity": ["阀门", "值班员"]})
        parsed, _, dropped = parse_response(json.dumps(self.response))
        self.assertEqual(len(parsed["entity_relations"]), 1)
        self.assertEqual(parsed["event_entity_relations"][0]["实体"],
                         ["控制器", "阀门", "值班员"])
        self.assertEqual(dropped["entity_relations"], {"duplicate": 1})
        self.assertEqual(dropped["event_entity_relations"], {"duplicate_entity": 1})


if __name__ == "__main__":
    unittest.main()
