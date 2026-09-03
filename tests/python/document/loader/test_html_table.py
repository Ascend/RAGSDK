from mx_rag.document.loader.html_table import SPAN_PLACEHOLDER, html_tables_to_markdown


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


def test_self_closing_cells_keep_their_original_column_positions():
    header = "<tr><th>ID</th><th>Optional</th><th>Value</th></tr>"
    for row, expected in [
        ("<td/><td>B</td><td>42</td>", f"| {SPAN_PLACEHOLDER} | B | 42 |"),
        ("<td>A</td><td/><td>42</td>", f"| A | {SPAN_PLACEHOLDER} | 42 |"),
        ("<td>A</td><td>B</td><td />", f"| A | B | {SPAN_PLACEHOLDER} |"),
        ("<td/><td/><td>42</td>", f"| {SPAN_PLACEHOLDER} | {SPAN_PLACEHOLDER} | 42 |"),
    ]:
        result = html_tables_to_markdown(f"<table>{header}<tr>{row}</tr></table>")
        assert result.splitlines()[-1] == expected


def test_self_closing_cells_preserve_spans_and_case_insensitive_tags():
    html = """
    <table>
      <tr><th>A</th><th>B</th><th>C</th><th>D</th></tr>
      <tr><td>first</td><TD rowspan="2" colspan="2"/><td>42</td></tr>
      <tr><td>second</td><td>43</td></tr>
    </table>
    """
    result = html_tables_to_markdown(html)
    assert f"| first | {SPAN_PLACEHOLDER} | {SPAN_PLACEHOLDER} | 42 |" in result
    assert f"| second | {SPAN_PLACEHOLDER} | {SPAN_PLACEHOLDER} | 43 |" in result


def test_self_closing_header_does_not_consume_next_header():
    html = """
    <table>
      <tr><th>ID</th><TH/><th>Value</th></tr>
      <tr><td>A</td><td>B</td><td>42</td></tr>
    </table>
    """
    result = html_tables_to_markdown(html).strip()
    assert result.splitlines()[0] == f"| ID | {SPAN_PLACEHOLDER} | Value |"
    assert result.splitlines()[-1] == "| A | B | 42 |"


def test_three_level_numeric_header_remains_one_table():
    html = """
    <table>
      <tr><th rowspan="3">ID</th><th colspan="4">2026</th></tr>
      <tr><td colspan="2">H1</td><td colspan="2">H2</td></tr>
      <tr><td>Q1</td><td>Q2</td><td>Q3</td><td>Q4</td></tr>
      <tr><td>A</td><td>1</td><td>2</td><td>3</td><td>4</td></tr>
    </table>
    """
    assert html_tables_to_markdown(html).strip() == """| ID | 2026 / H1 / Q1 | 2026 / H1 / Q2 | 2026 / H2 / Q3 | 2026 / H2 / Q4 |
| --- | --- | --- | --- | --- |
| A | 1 | 2 | 3 | 4 |"""


def test_repeated_numeric_headers_still_split_logical_tables():
    html = """
    <table>
      <tr><td colspan="3">Overview</td></tr>
      <tr><th rowspan="2">ID</th><th colspan="2">2026</th></tr>
      <tr><td>Q1</td><td>Q2</td></tr>
      <tr><td>A</td><td>10</td><td>20</td></tr>
      <tr><td colspan="3">Section 2</td></tr>
      <tr><th rowspan="2">ID</th><th colspan="2">2027</th></tr>
      <tr><td>Q1</td><td>Q2</td></tr>
      <tr><td>B</td><td>30</td><td>40</td></tr>
    </table>
    """
    tables = html_tables_to_markdown(html).strip().split("\n\n")
    assert len(tables) == 4
    assert tables[1] == """| ID | 2026 / Q1 | 2026 / Q2 |
| --- | --- | --- |
| A | 10 | 20 |"""
    assert tables[3] == """| ID | 2027 / Q1 | 2027 / Q2 |
| --- | --- | --- |
| B | 30 | 40 |"""


def test_numeric_body_rows_are_not_promoted_to_headers():
    html = """
    <table>
      <tr><th>ID</th><th>2026</th><th>2027</th></tr>
      <tr><td>1</td><td>20</td><td>30</td></tr>
      <tr><td>2</td><td>40</td><td>50</td></tr>
    </table>
    """
    assert html_tables_to_markdown(html).strip() == """| ID | 2026 | 2027 |
| --- | --- | --- |
| 1 | 20 | 30 |
| 2 | 40 | 50 |"""


def test_multiline_cells_and_ordinary_empty_cells_keep_column_meaning():
    html = """
    <table>
      <tr><th>ID</th><th>Note</th><th>Value</th></tr>
      <tr><td>A</td><td>line 1<br>line 2\nline 3 &lt;30 | other</td><td></td></tr>
      <tr><td></td><td></td><td></td></tr>
      <tr><td>B</td><td>final</td><td>42</td></tr>
    </table>
    """
    result = html_tables_to_markdown(html).strip()
    assert f"| A | line 1<br>line 2<br>line 3 <30 \\| other | {SPAN_PLACEHOLDER} |" in result
    assert result.splitlines()[-1] == "| B | final | 42 |"
    assert len(result.splitlines()) == 4
