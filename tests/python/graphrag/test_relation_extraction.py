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

import json
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from mx_rag.graphrag.graph_merger import merge_relations_into_graph
from mx_rag.graphrag.relation_extraction import (
    _parse_and_repair_json,
    generate_relations_cn,
    generate_relations_en,
    LLMRelationExtractor
)
from mx_rag.llm import LLMResponseTruncatedError
from mx_rag.utils.common import Lang

def mock_return_input(x, *args):
    return x


class TestParseAndRepairJson(unittest.TestCase):

    def setUp(self):
        self.mock_llm = Mock()
        self.mock_llm.chat.return_value = '[{"entity": "test", "relation": "example"}]'

    @patch('mx_rag.graphrag.relation_extraction.extract_json_like_substring')
    @patch('mx_rag.graphrag.relation_extraction.normalize_json_string')
    def test_parse_valid_json(self, mock_normalize, mock_extract):
        mock_extract.return_value = '[{"key": "value"}]'
        mock_normalize.return_value = '[{"key": "value"}]'

        result = _parse_and_repair_json(self.mock_llm, "text", "token")

        self.assertEqual(result, [{"key": "value"}])
        self.mock_llm.chat.assert_not_called()

    @patch('mx_rag.graphrag.relation_extraction.extract_json_like_substring')
    @patch('mx_rag.graphrag.relation_extraction.normalize_json_string')
    @patch('mx_rag.graphrag.relation_extraction.repair_json')
    def test_valid_empty_array_does_not_call_llm_repair(
            self, mock_repair_json, mock_normalize, mock_extract):
        mock_extract.return_value = '[]'
        mock_normalize.return_value = '[]'
        repair_function = Mock(return_value='[]')

        result = _parse_and_repair_json(self.mock_llm, '[]', repair_function=repair_function)

        self.assertEqual(result, [])
        self.mock_llm.chat.assert_not_called()
        repair_function.assert_not_called()
        mock_repair_json.assert_not_called()

    def test_empty_category_survives_chinese_relation_pipeline(self):
        result = generate_relations_cn(self.mock_llm, "", ["[]"], mock_return_input)
        self.assertEqual(result, [[]])
        self.mock_llm.chat.assert_not_called()

    @patch('mx_rag.graphrag.relation_extraction.extract_json_like_substring')
    @patch('mx_rag.graphrag.relation_extraction.normalize_json_string')
    @patch('mx_rag.graphrag.relation_extraction.repair_json')
    def test_parse_with_repair_function(self, mock_repair_json, mock_normalize, mock_extract):
        mock_extract.return_value = '{"key": "value"'  # Invalid JSON
        mock_normalize.side_effect = mock_return_input
        mock_repair_json.return_value = '[{"key": "value"}]'

        def repair_func(text):
            return '[{"key": "value"}]'

        result = _parse_and_repair_json(self.mock_llm, "text", "token", repair_func)

        self.assertEqual(result, [{"key": "value"}])

    @patch('mx_rag.graphrag.relation_extraction.extract_json_like_substring')
    @patch('mx_rag.graphrag.relation_extraction.normalize_json_string')
    def test_parse_with_llm_repair(self, mock_normalize, mock_extract):
        mock_extract.return_value = '{"invalid": json}'
        mock_normalize.side_effect = mock_return_input
        self.mock_llm.chat.return_value = '{"invalid": "json"}'

        repair_times = []
        result = _parse_and_repair_json(
            self.mock_llm, "text", on_llm_repair=repair_times.append)

        self.assertEqual(result, {"invalid": "json"})
        self.mock_llm.chat.assert_called_once()
        self.assertEqual(len(repair_times), 1)
        self.assertGreaterEqual(repair_times[0], 0)

    @patch('mx_rag.graphrag.relation_extraction.extract_json_like_substring')
    @patch('mx_rag.graphrag.relation_extraction.normalize_json_string')
    def test_parse_all_repairs_fail(self, mock_normalize, mock_extract):
        mock_extract.return_value = 'completely invalid'
        mock_normalize.side_effect = mock_return_input
        self.mock_llm.chat.return_value = 'still invalid'

        result = _parse_and_repair_json(self.mock_llm, "text")

        self.assertEqual(result, [])


class TestGenerateRelations(unittest.TestCase):

    def setUp(self):
        self.mock_llm = Mock()

    @patch('mx_rag.graphrag.relation_extraction._parse_and_repair_json')
    def test_generate_relations_cn(self, mock_parse):
        mock_parse.return_value = [{"entity": "test"}]
        repair_func = Mock()

        result = generate_relations_cn(
            self.mock_llm, "<pad>", ["text<pad>1", "text<pad>2"], repair_func
        )

        self.assertEqual(len(result), 2)
        self.assertEqual(mock_parse.call_count, 2)
        mock_parse.assert_any_call(self.mock_llm, "text1", "", repair_func, True, True,
                                   on_llm_repair=None)
        mock_parse.assert_any_call(self.mock_llm, "text2", "", repair_func, True, True,
                                   on_llm_repair=None)

    @patch('mx_rag.graphrag.relation_extraction._parse_and_repair_json')
    @patch('mx_rag.graphrag.relation_extraction.repair_json')
    def test_generate_relations_en(self, mock_repair_json, mock_parse):
        mock_parse.return_value = [{"entity": "test"}]

        result = generate_relations_en(self.mock_llm, ["text1", "text2"])

        self.assertEqual(len(result), 2)
        self.assertEqual(mock_parse.call_count, 2)


class TestLLMRelationExtractor(unittest.TestCase):

    def setUp(self):
        self.mock_llm = Mock()
        self.mock_llm.model_name = "test_model"

    def test_truncation_skips_inner_and_outer_retries(self):
        self.mock_llm.chat.side_effect = LLMResponseTruncatedError("max_tokens reached")
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, joint_extraction=False,
        )

        result = extractor.extract_info_retry("prompt", "entity_relation")

        self.assertEqual(result, (None, []))
        self.assertEqual(self.mock_llm.chat.call_count, 1)
        self.assertEqual(extractor.metrics["primary_llm_truncated_responses"], 1)
        self.assertEqual(extractor.metrics["outer_retry_attempts"], 0)

    def test_legacy_query_truncation_marks_document_failed(self):
        self.mock_llm.chat.side_effect = LLMResponseTruncatedError("max_tokens reached")
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, joint_extraction=False,
        )
        docs = [Document(page_content="张三加入团队。", metadata={"source": "one.pdf"})]

        results, failed = extractor.query(docs)

        self.assertEqual(results, [])
        self.assertEqual(failed, docs)
        self.assertEqual(self.mock_llm.chat.call_count, 3)
        self.assertEqual(extractor.metrics["primary_llm_truncated_responses"], 3)
        self.assertEqual(extractor.metrics["outer_retry_attempts"], 0)

    def test_joint_truncation_does_not_fall_back_to_legacy(self):
        self.mock_llm.chat.side_effect = LLMResponseTruncatedError("max_tokens reached")
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, joint_extraction=True,
        )
        docs = [Document(page_content="张三加入团队。", metadata={"source": "one.pdf"})]

        results, failed = extractor.query(docs)

        self.assertEqual(results, [])
        self.assertEqual(failed, docs)
        self.assertEqual(self.mock_llm.chat.call_count, 1)
        self.assertEqual(extractor.metrics["primary_llm_truncated_responses"], 1)
        self.assertEqual(extractor.metrics["outer_retry_attempts"], 0)

    def test_joint_query_uses_one_call_and_preserves_output_schema(self):
        self.mock_llm.chat.return_value = json.dumps({
            "entity_relations": [{"头实体": "张三", "关系": "加入", "尾实体": "团队"}],
            "event_entity_relations": [{"事件": "张三加入团队。", "实体": ["张三", "团队"]}],
            "event_relations": [],
        }, ensure_ascii=False)
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, joint_extraction=True,
        )
        docs = [Document(page_content="张三加入团队。", metadata={"source": "one.pdf"})]

        results, failed = extractor.query(docs)

        self.assertEqual(failed, [])
        self.assertEqual(self.mock_llm.chat.call_count, 1)
        response_format = self.mock_llm.chat.call_args.kwargs["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertTrue(response_format["json_schema"]["strict"])
        self.assertEqual(results[0]["file_id"], "one.pdf")
        self.assertEqual(results[0]["extraction_method"], "joint_structured")
        self.assertEqual(results[0]["entity_relations"][0]["头实体"], "张三")
        self.assertEqual(results[0]["event_entity_relations"][0]["实体"], ["张三", "团队"])
        self.assertEqual(results[0]["event_relations"], [])
        self.assertEqual(extractor.metrics["joint_success_count"], 1)

    def test_english_joint_query_uses_one_call_and_english_fields(self):
        self.mock_llm.chat.return_value = json.dumps({
            "entity_relations": [
                {"Head": "Alice", "Relation": "joins", "Tail": "the team"},
            ],
            "event_entity_relations": [
                {"Event": "Alice joins the team.", "Entity": ["Alice", "the team"]},
            ],
            "event_relations": [],
        })
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.EN, max_workers=1, joint_extraction=True,
        )
        docs = [Document(
            page_content="Alice joins the team.", metadata={"source": "english.pdf"},
        )]

        results, failed = extractor.query(docs)

        self.assertEqual(failed, [])
        self.assertEqual(self.mock_llm.chat.call_count, 1)
        self.assertEqual(results[0]["entity_relations"][0]["Head"], "Alice")
        self.assertEqual(results[0]["event_entity_relations"][0]["Entity"],
                         ["Alice", "the team"])
        schema = self.mock_llm.chat.call_args.kwargs["response_format"]["json_schema"]["schema"]
        properties = schema["properties"]["entity_relations"]["items"]["properties"]
        self.assertEqual(set(properties), {"Head", "Relation", "Tail"})
        self.assertEqual(extractor.metrics["joint_success_count"], 1)

    def test_joint_invalid_result_falls_back_for_one_chunk(self):
        self.mock_llm.chat.return_value = '{"entity_relations": []}'
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, joint_extraction=True,
        )
        extractor.extract_info_retry = Mock(side_effect=[
            ("entities", [{"头实体": "甲", "关系": "连接", "尾实体": "乙"}]),
            ("participation", []),
            ("events", []),
        ])
        docs = [Document(page_content="甲连接乙。", metadata={"source": "two.pdf"})]

        results, failed = extractor.query(docs)

        self.assertEqual(failed, [])
        self.assertEqual(self.mock_llm.chat.call_count, 1)
        self.assertEqual(extractor.extract_info_retry.call_count, 3)
        self.assertEqual(results[0]["entity_relations"][0]["尾实体"], "乙")
        self.assertEqual(extractor.metrics["joint_fallback_count"], 1)

    def test_video_lowercase_fields_keep_relations_and_original_response(self):
        raw = json.dumps({
            "entity_relations": [{"head": "木桌", "relation": "摆放", "tail": "饮料"}],
            "event_entity_relations": [], "event_relations": [],
        }, ensure_ascii=False)
        self.mock_llm.chat.return_value = raw
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, joint_extraction=True)
        extractor.extract_info_retry = Mock()
        results, failed = extractor.query([
            Document(page_content="木桌上摆放着饮料。", metadata={"source": "video.mp4"})])
        self.assertEqual(failed, [])
        self.assertEqual(results[0]["entity_relations"],
                         [{"头实体": "木桌", "关系": "摆放", "尾实体": "饮料"}])
        self.assertEqual(results[0]["llm_output_entity_entity"], raw)
        self.assertEqual(self.mock_llm.chat.call_count, 1)
        extractor.extract_info_retry.assert_not_called()

        graph = Mock()
        graph.number_of_nodes.return_value = 3
        graph.number_of_edges.return_value = 3
        graph.density.return_value = 0.5
        merge_relations_into_graph(graph, results, language=Lang.CH)
        graph.add_edge.assert_any_call("木桌", "饮料", relation="摆放")

    def test_structural_loss_falls_back_and_reports_dropped_items(self):
        self.mock_llm.chat.return_value = json.dumps({
            "entity_relations": [{"head": "甲", "tail": "乙"}],
            "event_entity_relations": [], "event_relations": [],})
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, joint_extraction=True)
        extractor.extract_info_retry = Mock(side_effect=[
            ("entities", [{"头实体": "甲", "关系": "连接", "尾实体": "乙"}]),
            ("participation", []), ("events", []),])
        results, failed = extractor.query([
            Document(page_content="甲连接乙。", metadata={"source": "video.mp4"})])
        self.assertEqual(failed, [])
        self.assertEqual(len(results[0]["entity_relations"]), 1)
        self.assertEqual(self.mock_llm.chat.call_count, 1)
        self.assertEqual(extractor.extract_info_retry.call_count, 3)
        self.assertEqual(extractor.metrics["joint_rejection_reasons"],
                         {"invalid_relation_items": 1})
        self.assertEqual(extractor.metrics["joint_dropped_items"],
                         {"entity_relations": {"invalid_item": 1}})

    def test_event_without_participants_falls_back_instead_of_succeeding_empty(self):
        self.mock_llm.chat.return_value = json.dumps({
            "entity_relations": [],
            "event_entity_relations": [{"事件": "控制器启动", "实体": []}],
            "event_relations": [],
        })
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, joint_extraction=True)
        extractor.extract_info_retry = Mock(side_effect=[
            ("entities", []),
            ("participation", [{"事件": "控制器启动", "实体": ["控制器"]}]),
            ("events", []),
        ])
        results, failed = extractor.query([
            Document(page_content="控制器启动。", metadata={"source": "states.xlsx"})])
        self.assertEqual(failed, [])
        self.assertEqual(results[0]["event_entity_relations"],
                         [{"事件": "控制器启动", "实体": ["控制器"]}])
        self.assertEqual(extractor.extract_info_retry.call_count, 3)
        self.assertEqual(extractor.metrics["joint_success_count"], 0)
        self.assertEqual(extractor.metrics["joint_fallback_count"], 1)
        self.assertEqual(extractor.metrics["joint_dropped_items"],
                         {"event_entity_relations": {"invalid_item": 1}})

    def test_explicit_empty_joint_response_does_not_retry(self):
        self.mock_llm.chat.return_value = json.dumps({
            "entity_relations": [], "event_entity_relations": [], "event_relations": []})
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, joint_extraction=True)
        extractor.extract_info_retry = Mock()
        results, failed = extractor.query([
            Document(page_content="无可提取关系。", metadata={"source": "empty.pdf"})])
        self.assertEqual(failed, [])
        self.assertEqual(results[0]["entity_relations"], [])
        self.assertEqual(extractor.metrics["joint_success_count"], 1)
        extractor.extract_info_retry.assert_not_called()

    def test_joint_request_exception_falls_back_without_joint_retry(self):
        self.mock_llm.chat.side_effect = RuntimeError("temporary failure")
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, joint_extraction=True,
        )
        extractor.extract_info_retry = Mock(side_effect=[
            ("entities", [{"头实体": "甲", "关系": "连接", "尾实体": "乙"}]),
            ("participation", []),
            ("events", []),
        ])

        results, failed = extractor.query([
            Document(page_content="甲连接乙。", metadata={"source": "exception.pdf"}),
        ])

        self.assertEqual(failed, [])
        self.assertEqual(self.mock_llm.chat.call_count, 1)
        self.assertEqual(extractor.extract_info_retry.call_count, 3)
        self.assertEqual(results[0]["entity_relations"][0]["尾实体"], "乙")
        self.assertEqual(extractor.metrics["joint_fallback_count"], 1)

    def test_joint_structured_accepts_schema_valid_relations_without_keyword_rules(self):
        self.mock_llm.chat.return_value = json.dumps({
            "entity_relations": [{"头实体": "甲", "关系": "连接", "尾实体": "不存在的乙"}],
            "event_entity_relations": [], "event_relations": [],
        }, ensure_ascii=False)
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, joint_extraction=True,
        )
        extractor.extract_info_retry = Mock()

        results, failed = extractor.query([
            Document(page_content="甲连接乙。", metadata={"source": "one.pdf"}),
        ])

        self.assertEqual(failed, [])
        self.assertEqual(extractor.extract_info_retry.call_count, 0)
        self.assertEqual(extractor.metrics["joint_rejection_reasons"], {})
        self.assertEqual(results[0]["entity_relations"][0]["尾实体"], "不存在的乙")

    def test_joint_settles_successful_and_failed_documents_once(self):
        extractor = LLMRelationExtractor(self.mock_llm, "<pad>", Lang.CH, joint_extraction=True)
        extractor._extract_joint_document = Mock(side_effect=[{"raw_text": "good"}, None])
        docs = [Document(page_content=text, metadata={"source": "one.pdf"}) for text in ("good", "bad")]
        completed, settled = [], Mock()

        results, failed = extractor.query(docs, completed.append, settled)

        self.assertEqual((len(results), len(failed), len(completed), settled.call_count), (1, 1, 1, 2))

    def test_standard_settles_after_all_categories_including_failure(self):
        extractor = LLMRelationExtractor(self.mock_llm, "<pad>", Lang.CH)
        extractor.extract_info_retry = Mock(
            side_effect=lambda prompt, key: None if "bad" in prompt else (key, []),
        )
        docs = [Document(page_content=text, metadata={"source": "one.pdf"}) for text in ("good", "bad")]
        completed, settled = [], Mock()

        results, failed = extractor.query(docs, completed.append, settled)

        self.assertEqual((len(results), len(failed), len(completed), settled.call_count), (1, 1, 1, 2))

    def test_table_and_prose_share_one_settled_event_per_input(self):
        table = Document(page_content="| 名称 | 值 |\n| --- | --- |\n| 甲 | 乙 |",
                         metadata={"source": "table.xlsx"})
        prose = Document(page_content="plain prose", metadata={"source": "one.pdf"})
        extractor = LLMRelationExtractor(self.mock_llm, "<pad>", Lang.CH, table_extraction=True)
        settled = Mock()

        def extract_prose(docs, on_complete, on_settled):
            on_settled()
            return [], docs

        extractor._query_standard = Mock(side_effect=extract_prose)
        results, failed = extractor.query([table, prose], on_document_settled=settled)

        self.assertEqual((len(results), failed, settled.call_count), (1, [prose], 2))

    def test_table_and_joint_can_run_together_without_dropping_prose_categories(self):
        table = (
            "| 名称 | 值 |\n| --- | --- |\n| 甲 | 乙 |"
        )
        self.mock_llm.chat.return_value = json.dumps({
            "entity_relations": [{"头实体": "张三", "关系": "加入", "尾实体": "团队"}],
            "event_entity_relations": [{"事件": "张三加入团队。", "实体": ["张三", "团队"]}],
            "event_relations": [],
        }, ensure_ascii=False)
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1,
            table_extraction=True, joint_extraction=True,
        )
        results, failed = extractor.query([
            Document(page_content=table, metadata={"source": "one.md"}),
            Document(page_content="张三加入团队。", metadata={"source": "two.md"}),
        ])

        self.assertEqual(failed, [])
        self.assertEqual(self.mock_llm.chat.call_count, 1)
        self.assertEqual(results[0]["extraction_method"], "generic_table")
        self.assertEqual(len(results[1]["event_entity_relations"]), 1)
        self.assertIn("raw_text", results[1])

    def test_joint_self_loop_is_dropped_without_expensive_fallback(self):
        self.mock_llm.chat.return_value = json.dumps({
            "entity_relations": [],
            "event_entity_relations": [],
            "event_relations": [{"头事件": "同一事件", "关系": "在之后", "尾事件": "同一事件"}],
        }, ensure_ascii=False)
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, joint_extraction=True,
        )
        extractor.extract_info_retry = Mock(return_value=("legacy", []))
        docs = [Document(page_content="同一事件。", metadata={"source": "one.pdf"})]

        results, failed = extractor.query(docs)

        self.assertEqual(failed, [])
        self.assertEqual(results[0]["event_relations"], [])
        self.assertEqual(extractor.extract_info_retry.call_count, 0)
        self.assertEqual(extractor.metrics["joint_fallback_count"], 0)
        self.assertEqual(extractor.metrics["joint_rejection_reasons"], {})

    def test_joint_breaker_skips_extra_requests_after_repeated_rejections(self):
        self.mock_llm.chat.return_value = '{"entity_relations": []}'
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, joint_extraction=True,
        )
        extractor.extract_info_retry = Mock(return_value=("legacy", []))
        docs = [Document(page_content=f"text {i}", metadata={"source": "source.pdf"})
                for i in range(10)]

        results, failed = extractor.query(docs)

        self.assertEqual(len(results), 10)
        self.assertEqual(failed, [])
        self.assertEqual(self.mock_llm.chat.call_count, 5)
        self.assertEqual(extractor.metrics["joint_fallback_count"], 5)
        self.assertEqual(extractor.metrics["joint_skipped_count"], 5)
        self.assertEqual(extractor.metrics["extraction_task_count"], 35)
        self.assertEqual(extractor.metrics["joint_rejection_reasons"],
                         {"invalid_categories": 5})

    def test_joint_diagnostic_does_not_include_response_content(self):
        extractor = LLMRelationExtractor(self.mock_llm, "<pad>", Lang.CH)
        data, reason = extractor._parse_joint_response_with_reason(
            '{"entity_relations": [], "private": "sensitive text"}'
        )
        self.assertIsNone(data)
        self.assertEqual(reason, "invalid_categories")
        self.assertNotIn("sensitive", reason)

    def test_joint_prompt_has_one_output_contract(self):
        extractor = LLMRelationExtractor(self.mock_llm, "<pad>", Lang.CH)
        prompt = extractor._joint_prompt("张三加入团队。")
        self.assertNotIn("## JSON 格式", prompt)
        self.assertNotIn("## 示例", prompt)
        self.assertIn("独立完成三类抽取", prompt)
        self.assertIn("不能仅凭段落排列", prompt)

    def test_generic_table_skips_llm_for_complete_markdown_table(self):
        text = (
            "| 模块 | No. / No. | 测试内容 | 输入 | 理论输出 | 实际输出 | Result / PASS/FAIL |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| 状态管理模块 | 2 | 驱动到待机 | X=1 | Y=12 | Y=10 | FAIL |"
        )
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, table_extraction=True,
        )
        docs = [Document(page_content=text, metadata={"source": "test.xlsx"})]
        completed = []

        results, failed = extractor.query(docs, on_document_complete=completed.append)

        self.assertEqual(failed, [])
        self.assertEqual(results, completed)
        self.mock_llm.chat.assert_not_called()
        self.assertEqual(extractor.metrics["table_chunk_count"], 1)
        self.assertEqual(extractor.metrics["primary_llm_requests"], 0)
        self.assertIn("列5 理论输出：Y=12", {r["尾实体"] for r in results[0]["entity_relations"]})
        self.assertIn("列6 实际输出：Y=10", {r["尾实体"] for r in results[0]["entity_relations"]})

    def test_english_generic_table_skips_llm_and_uses_english_fields(self):
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.EN, max_workers=1,
            table_extraction=True, joint_extraction=True,
        )
        table = Document(
            page_content="| Name | Result |\n| --- | --- |\n| Case 1 | PASS |",
            metadata={"source": "english.xlsx"},
        )

        results, failed = extractor.query([table])

        self.assertEqual(failed, [])
        self.mock_llm.chat.assert_not_called()
        self.assertEqual(results[0]["extraction_method"], "generic_table")
        self.assertEqual(set(results[0]["entity_relations"][0]),
                         {"Head", "Relation", "Tail"})

    def test_generic_table_keeps_uncertain_chunk_on_legacy_path(self):
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, table_extraction=True,
        )
        doc = Document(page_content="甲加入乙。", metadata={"source": "one.pdf"})
        legacy_result = {"raw_text": doc.page_content, "file_id": "one.pdf"}
        extractor._query_standard = Mock(return_value=([legacy_result], []))

        results, failed = extractor.query([doc])

        self.assertEqual(results, [legacy_result])
        self.assertEqual(failed, [])
        extractor._query_standard.assert_called_once()
        self.assertEqual(extractor.metrics["table_fallback_chunk_count"], 1)

    def test_generic_table_prose_extracts_all_three_relation_categories(self):
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, table_extraction=True,
            triple_instructions={
                "entity_relation": "extract entities",
                "event_entity": "extract event entities",
                "event_relation": "extract event relations",
            },
        )
        extractor.extract_info_retry = Mock(
            side_effect=lambda prompt, key: (key, [{"category": key}]),
        )

        results, failed = extractor.query([
            Document(page_content="甲加入乙。", metadata={"source": "one.pdf"}),
        ])

        self.assertEqual(failed, [])
        self.assertEqual(extractor.extract_info_retry.call_count, 3)
        self.assertEqual(extractor.metrics["extraction_task_count"], 3)
        self.assertEqual(results[0]["entity_relations"],
                         [{"category": "entity_relation"}])
        self.assertEqual(results[0]["event_entity_relations"],
                         [{"category": "event_entity"}])
        self.assertEqual(results[0]["event_relations"],
                         [{"category": "event_relation"}])

    def test_generic_table_preserves_input_order_for_mixed_chunks(self):
        table_text = (
            "| 模块 | No. / No. | 测试内容 | 输入 | 理论输出 | 实际输出 | Result / PASS/FAIL |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| 状态管理模块 | 2 | 驱动到待机 | X=1 | Y=12 | Y=10 | FAIL |"
        )
        prose = Document(page_content="甲加入乙。", metadata={"source": "one.pdf"})
        table = Document(page_content=table_text, metadata={"source": "test.xlsx"})
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.CH, max_workers=1, table_extraction=True,
        )
        legacy_result = {"raw_text": prose.page_content, "file_id": "one.pdf"}
        extractor._query_standard = Mock(return_value=([legacy_result], []))

        results, failed = extractor.query([prose, table])

        self.assertEqual(failed, [])
        self.assertEqual(results[0], legacy_result)
        self.assertEqual(results[1]["extraction_method"], "generic_table")

    @patch('mx_rag.graphrag.relation_extraction.TRIPLE_INSTRUCTIONS_CN', {
        "entity_relation": "extract entities",
        "event_entity": "extract events",
        "event_relation": "extract event relations"
    })
    def test_init_chinese(self):
        extractor = LLMRelationExtractor(self.mock_llm, "<pad>", Lang.CH, max_workers=4)

        self.assertEqual(extractor.llm, self.mock_llm)
        self.assertEqual(extractor.pad_token, "<pad>")
        self.assertEqual(extractor.language, Lang.CH)
        self.assertEqual(extractor.max_workers, 4)
        self.assertIn("entity_relation", extractor.user_prompts)
        self.assertIn("event_entity", extractor.user_prompts)
        self.assertIn("event_relation", extractor.user_prompts)

    @patch('mx_rag.graphrag.relation_extraction.TRIPLE_INSTRUCTIONS_EN', {
        "entity_relation": "extract entities en",
        "event_entity": "extract events en",
        "event_relation": "extract event relations en"
    })
    def test_init_english_default_template(self):
        extractor = LLMRelationExtractor(
            self.mock_llm, "<pad>", Lang.EN, joint_extraction=True,
        )
        self.assertEqual(extractor.language, Lang.EN)
        self.assertTrue(extractor.joint_extraction)

    @patch('mx_rag.graphrag.relation_extraction.generate_relations_cn')
    def test_process_relations_chinese(self, mock_generate_cn):
        mock_generate_cn.return_value = [{"test": "result"}]
        extractor = LLMRelationExtractor(self.mock_llm, "<pad>", Lang.CH)
        repair_func = Mock()

        result = extractor._process_relations(["output1", "output2"], repair_func)

        mock_generate_cn.assert_called_once_with(
            self.mock_llm, "<pad>", ["output1", "output2"], repair_func,
            on_llm_repair=extractor._record_llm_repair,
        )
        self.assertEqual(result, [{"test": "result"}])

    @patch('mx_rag.graphrag.relation_extraction.generate_relations_en')
    def test_process_relations_english(self, mock_generate_en):
        mock_generate_en.return_value = [{"test": "result"}]
        extractor = LLMRelationExtractor(self.mock_llm, "<pad>", Lang.EN)
        repair_func = Mock()

        result = extractor._process_relations(["output1", "output2"], repair_func)

        mock_generate_en.assert_called_once_with(
            self.mock_llm, ["output1", "output2"],
            on_llm_repair=extractor._record_llm_repair,
        )
        self.assertEqual(result, [{"test": "result"}])

    def test_query(self):
        extractor = LLMRelationExtractor(self.mock_llm, "<pad>", max_workers=1)
        relation_names = {
            "entity_relation": "entity_relations",
            "event_entity": "event_entity_relations",
            "event_relation": "event_relations",
        }
        raw_output_names = {
            "entity_relation": "llm_output_entity_entity",
            "event_entity": "llm_output_event_entity",
            "event_relation": "llm_output_event_event",
        }

        def mock_extract(prompt, key):
            text = "text1" if prompt.endswith("text1") else "text2"
            return f"raw-{key}-{text}", [{"type": relation_names[key], "text": text}]

        extractor.extract_info_retry = Mock(side_effect=mock_extract)

        # Create test documents
        docs = [
            Document(page_content="text1", metadata={"source": "file1"}, document_name="file1"),
            Document(page_content="text2", metadata={"source": "file2"}, document_name="file2")
        ]

        results, failed = extractor.query(docs)

        self.assertEqual(failed, [])
        self.assertEqual(len(results), 2)
        for index, result in enumerate(results, start=1):
            text = f"text{index}"
            self.assertEqual(result["raw_text"], text)
            self.assertEqual(result["file_id"], f"file{index}")
            for key, output_name in relation_names.items():
                self.assertEqual(result[output_name], [{"type": output_name, "text": text}])
                self.assertEqual(result[raw_output_names[key]], f"raw-{key}-{text}")
        self.assertEqual(extractor.extract_info_retry.call_count, 6)
        self.assertEqual(extractor.metrics["extraction_task_count"], 6)


if __name__ == "__main__":
    unittest.main()
