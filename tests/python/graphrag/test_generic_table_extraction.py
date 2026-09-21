"""Tests for header-agnostic Markdown table extraction."""

import unittest

from mx_rag.generic_table_extraction import extract_generic_table


TABLE = (
    "# 章节甲\n\n"
    "| 指标 | 指标 |  | 注释 |\n"
    "| --- | --- | --- | --- |\n"
    "| 1 | 1 |  | A\\|B |\n"
)


class TestGenericTableExtraction(unittest.TestCase):
    def test_english_table_uses_english_graph_fields(self):
        result = extract_generic_table(
            "| Name | Result |\n| --- | --- |\n| Case 1 | PASS |",
            "report.xlsx",
            chinese=False,
        )

        self.assertIsNotNone(result)
        self.assertEqual(set(result["entity_relations"][0]), {"Head", "Relation", "Tail"})
        self.assertIn("Table record", result["entity_relations"][0]["Head"])

    def test_preserves_grid_and_duplicate_headers_without_domain_rules(self):
        result = extract_generic_table(TABLE, "file.xlsx", {"sheet": "Sheet1"})

        self.assertEqual(result["extraction_method"], "generic_table")
        structure = result["table_structure"]
        self.assertEqual(structure["source_location"], {"sheet": "Sheet1"})
        self.assertEqual(structure["headings"], ["章节甲"])
        self.assertEqual([h["text"] for h in structure["headers"]],
                         ["指标", "指标", "", "注释"])
        self.assertEqual([c["value"] for c in structure["rows"][0]["cells"]],
                         ["1", "1", "", "A|B"])
        self.assertIn("表格记录（章节：章节甲）", structure["rows"][0]["record_node"])
        self.assertEqual(len(result["entity_relations"]), 4)
        edges = {(r["关系"], r["尾实体"]) for r in result["entity_relations"]}
        self.assertIn(("指标", "列1 指标：1"), edges)
        self.assertIn(("指标", "列2 指标：1"), edges)
        self.assertIn(("注释", "列4 注释：A|B"), edges)
        self.assertIn(("所属章节", "章节甲"), edges)
        self.assertEqual(result, extract_generic_table(TABLE, "file.xlsx", {"sheet": "Sheet1"}))

    def test_each_record_links_to_all_structural_headings_without_domain_rules(self):
        text = (
            "# 一级章节\n\n"
            "## 二级章节\n\n"
            "| 编号 | 值 |\n"
            "| --- | --- |\n"
            "| 1 | A |\n"
            "| 2 | B |"
        )

        result = extract_generic_table(text, "file.xlsx")
        section_edges = [
            relation for relation in result["entity_relations"]
            if relation["关系"] == "所属章节"
        ]

        self.assertEqual(len(section_edges), 4)
        self.assertEqual(
            {relation["尾实体"] for relation in section_edges},
            {"一级章节", "二级章节"},
        )
        self.assertEqual(
            {relation["头实体"] for relation in section_edges},
            {row["record_node"] for row in result["table_structure"]["rows"]},
        )
        self.assertTrue(all(
            "（章节：一级章节 > 二级章节）" in row["record_node"]
            for row in result["table_structure"]["rows"]
        ))

    def test_each_cell_triple_is_retrievable_with_its_section_context(self):
        text = (
            "# MDTM模块（MDTM）\n\n"
            "| No. | 理论输出 | 实际输出 | 结果 |\n"
            "| --- | --- | --- | --- |\n"
            "| 2 | X=12 | X=10 | FAIL |"
        )

        result = extract_generic_table(text, "file.xlsx")
        cell_relations = [
            relation for relation in result["entity_relations"]
            if relation["关系"] != "所属章节"
        ]

        self.assertTrue(cell_relations)
        self.assertTrue(all(
            "MDTM模块（MDTM）" in relation["头实体"]
            for relation in cell_relations
        ))
        self.assertTrue(any(
            relation["关系"] == "结果" and relation["尾实体"] == "列4 结果：FAIL"
            for relation in cell_relations
        ))

    def test_table_without_heading_does_not_invent_section_context(self):
        text = "| 编号 | 值 |\n| --- | --- |\n| 1 | A |"

        result = extract_generic_table(text, "file.xlsx")

        self.assertNotIn("章节：", result["table_structure"]["rows"][0]["record_node"])
        self.assertFalse(any(
            relation["关系"] == "所属章节"
            for relation in result["entity_relations"]
        ))

    def test_mixed_prose_and_broken_rows_fall_back(self):
        self.assertIsNone(extract_generic_table(TABLE + "额外正文有事实。", "file.xlsx"))
        self.assertIsNone(extract_generic_table(TABLE + "| 少一个 | 单元格 |", "file.xlsx"))
        self.assertIsNone(extract_generic_table("| 甲 | 乙 |\n| --- | --- |", "file.xlsx"))

if __name__ == "__main__":
    unittest.main()
