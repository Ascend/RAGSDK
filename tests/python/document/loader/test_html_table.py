from mx_rag.document.loader.html_table import html_tables_to_markdown


def test_expands_rowspan_and_colspan_without_shifting_cells():
    html = """
    <table>
      <tr><th rowspan="2"><p>厂商</p></th><th colspan="4"><p>2026 年出货量</p></th><th rowspan="2"><p>备注</p></th></tr>
      <tr><td><p>Q1</p></td><td><p>Q2</p></td><td><p>Q3</p></td><td><p>Q4</p></td></tr>
      <tr><td><p>英伟达</p></td><td><p>12.5</p></td><td><p>15.2</p></td><td><p>17.8</p></td><td><p>22.1</p></td><td><p>包含 Orin 与 Thor</p></td></tr>
    </table>
    """

    assert html_tables_to_markdown(html).strip() == """| 厂商 | 2026 年出货量 / Q1 | 2026 年出货量 / Q2 | 2026 年出货量 / Q3 | 2026 年出货量 / Q4 | 备注 |
| --- | --- | --- | --- | --- | --- |
| 英伟达 | 12.5 | 15.2 | 17.8 | 22.1 | 包含 Orin 与 Thor |"""


def test_repeats_vertically_merged_body_cells_for_rag_context():
    html = """
    <table>
      <tr><th>厂商</th><th>芯片</th></tr>
      <tr><td rowspan="2">嗡嗡嗡</td><td>GPU + CPU</td></tr>
      <tr><td>DSP + GPU + CPU</td></tr>
    </table>
    """

    result = html_tables_to_markdown(html)
    assert "| 嗡嗡嗡 | GPU + CPU |" in result
    assert "| 嗡嗡嗡 | DSP + GPU + CPU |" in result
