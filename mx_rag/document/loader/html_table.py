"""Utilities for preserving HTML table cell spans during Markdown conversion."""

import html as html_lib
import re
from collections import Counter
from typing import List, Tuple


_TABLE_PATTERN = re.compile(r"<table[^>]*>(.*?)</table>", re.DOTALL | re.IGNORECASE)
_ROW_PATTERN = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
_CELL_PATTERN = re.compile(
    r"<(?P<tag>t[dh])(?P<attrs>[^>]*)>(?P<content>.*?)</t[dh]>",
    re.DOTALL | re.IGNORECASE,
)
_SELF_CLOSING_CELL_PATTERN = re.compile(r"<(?P<tag>t[dh])(?P<attrs>[^>]*)/>", re.IGNORECASE)
_TAG_PATTERN = re.compile(r"<[^>]+>")
_BREAK_PATTERN = re.compile(r"<br\s*/?>", re.IGNORECASE)
_SPAN_PATTERN = re.compile(r"\b(?P<name>rowspan|colspan)\s*=\s*['\"]?(?P<value>\d+)", re.IGNORECASE)
# Keep logical empty cells alive while unstructured parses the intermediate
# Markdown table. An actual empty string may be dropped and shift later cells.
SPAN_PLACEHOLDER = "\u200b"


def _span(attrs: str, name: str) -> int:
    """Return a positive HTML row/column span, defaulting to one."""
    for match in _SPAN_PATTERN.finditer(attrs):
        if match.group("name").lower() == name:
            return max(1, int(match.group("value")))
    return 1


def _cell_text(content: str) -> str:
    # A physical newline inside a Markdown table denotes a new table row.
    # Normalize both HTML breaks and literal multiline cell text to ``<br>``
    # so the content remains in the same logical table cell.
    content = _BREAK_PATTERN.sub("\n", content)
    content = _TAG_PATTERN.sub("", content)
    content = html_lib.unescape(content)
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    return "<br>".join(lines).replace("|", "\\|").strip()


def _parse_row(row_html: str) -> List[Tuple[str, str, int, int]]:
    """Return (tag, text, rowspan, colspan) cells for a single HTML row."""
    # Expand empty cells before matching paired tags. Otherwise a <td/> can
    # consume the following cell's closing tag, shifting subsequent values.
    row_html = _SELF_CLOSING_CELL_PATTERN.sub(
        lambda match: f"<{match.group('tag')}{match.group('attrs')}></{match.group('tag')}>",
        row_html,
    )
    cells = []
    for match in _CELL_PATTERN.finditer(row_html):
        attrs = match.group("attrs")
        cells.append((
            match.group("tag").lower(),
            _cell_text(match.group("content")),
            _span(attrs, "rowspan"),
            _span(attrs, "colspan"),
        ))
    return cells


def _ensure_size(grid: List[List[object]], row: int, col: int) -> None:
    while len(grid) <= row:
        grid.append([])
    while len(grid[row]) <= col:
        grid[row].append(None)


def _row_width(row: List[Tuple[str, str, int, int]]) -> int:
    return sum(colspan for _, _, _, colspan in row)


def _table_width(parsed_rows: List[List[Tuple[str, str, int, int]]]) -> int:
    """Return the dominant physical width, ignoring isolated merge outliers."""
    widths = [_row_width(row) for row in parsed_rows if _row_width(row)]
    if not widths:
        return 0
    counts = Counter(widths)
    return max(counts, key=lambda width: (counts[width], width))


def _row_structure(row: List[Tuple[str, str, int, int]]) -> tuple:
    """Return a text-independent signature for repeated spreadsheet headers."""
    return tuple(
        (rowspan, colspan, bool(text.strip()))
        for _, text, rowspan, colspan in row
    )


def _row_labels(row: List[Tuple[str, str, int, int]]) -> tuple:
    return tuple(
        re.sub(r"\d+", "#", " ".join(text.lower().split()))
        for _, text, _, _ in row
    )


def _trim_empty_edges(
    rows: List[List[Tuple[str, str, int, int]]],
) -> List[List[Tuple[str, str, int, int]]]:
    start = 0
    end = len(rows)
    while start < end and not any(cell[1].strip() for cell in rows[start]):
        start += 1
    while end > start and not any(cell[1].strip() for cell in rows[end - 1]):
        end -= 1
    return rows[start:end]


def _preceding_title_start(
    parsed_rows: List[List[Tuple[str, str, int, int]]],
    header_start: int,
) -> int:
    """Detach a merged section title immediately before a repeated header."""
    row_index = header_start - 1
    while row_index >= 0 and not any(
        cell[1].strip() for cell in parsed_rows[row_index]
    ):
        row_index -= 1
    if row_index < 0:
        return header_start

    labels = [cell for cell in parsed_rows[row_index] if cell[1].strip()]
    if (
        len(labels) <= 2
        and any(colspan > 1 for _, _, _, colspan in parsed_rows[row_index])
    ):
        return row_index
    return header_start


def _looks_like_column_header_row(
    row: List[Tuple[str, str, int, int]],
    table_width: int,
) -> bool:
    """Infer a column-header row from shape, density and label length.

    The rule deliberately avoids business words and document names. A strong
    header spans most columns, contains several short labels, and is not a
    mostly numeric data row. Two-column headers are accepted only when MinerU
    explicitly emits ``<th>`` cells.
    """
    labels = [cell for cell in row if cell[1].strip()]
    if len(labels) < 2:
        return False
    if len(labels) == 2 and not all(cell[0] == "th" for cell in labels):
        return False
    if any(len(text.strip()) > 120 for _, text, _, _ in labels):
        return False

    layout_width = _row_width(row)
    labeled_width = sum(colspan for _, text, _, colspan in row if text.strip())
    if layout_width * 4 < table_width * 3:
        return False
    if labeled_width * 2 < table_width:
        return False

    # Explicit headers may be numeric (years, quarters, levels). Treating them
    # as data can detach lower header levels from their rowspan/colspan parent.
    if all(cell[0] == "th" for cell in labels):
        return True

    numeric_labels = sum(
        1
        for _, text, _, _ in labels
        if re.fullmatch(r"[\d.%-]+", text.strip())
    )
    return numeric_labels * 2 < len(labels)


def _find_header_starts(
    parsed_rows: List[List[Tuple[str, str, int, int]]],
) -> List[int]:
    """Find the first logical header and structurally repeated subtable headers."""
    table_width = _table_width(parsed_rows)
    candidates = [
        row_index
        for row_index, row in enumerate(parsed_rows)
        if _looks_like_column_header_row(row, table_width)
    ]
    if not candidates:
        return []

    first = candidates[0]
    first_row = parsed_rows[first]
    first_structure = _row_structure(first_row)
    first_labels = _row_labels(first_row)
    starts = [first]
    for row_index in candidates[1:]:
        row = parsed_rows[row_index]
        if _row_structure(row) != first_structure:
            continue
        # Numbered logical sections commonly have identical labels apart from
        # their section numbers. Normalizing numeric runs above lets them
        # match without a business-specific ``Test No.`` rule, while keeping
        # ordinary body rows with coincidental spans from becoming split
        # points.
        if _row_labels(row) == first_labels:
            starts.append(row_index)
    return starts


def _split_logical_tables(
    parsed_rows: List[List[Tuple[str, str, int, int]]],
) -> List[List[List[Tuple[str, str, int, int]]]]:
    """Split worksheet-shaped HTML into preamble and logical data tables."""
    starts = _find_header_starts(parsed_rows)
    if not starts or (len(starts) == 1 and starts[0] == 0):
        trimmed = _trim_empty_edges(parsed_rows)
        return [trimmed] if trimmed else [parsed_rows]

    groups = []
    if starts[0] > 0:
        groups.append(parsed_rows[:starts[0]])
    current_start = starts[0]
    for next_start in starts[1:]:
        title_start = _preceding_title_start(parsed_rows, next_start)
        groups.append(parsed_rows[current_start:title_start])
        if title_start < next_start:
            groups.append(parsed_rows[title_start:next_start])
        current_start = next_start
    groups.append(parsed_rows[current_start:])

    trimmed_groups = []
    for group in groups:
        trimmed = _trim_empty_edges(group)
        if trimmed:
            trimmed_groups.append(trimmed)
    return trimmed_groups


def _get_header_depth(parsed_rows: List[List[Tuple[str, str, int, int]]]) -> int:
    """Infer the number of physical rows that make up a MinerU table header.

    MinerU does not consistently emit ``<th>`` for every header level. A
    grouped first-level header may use ``colspan`` while the following levels
    use ``<td rowspan=...>``. Seed the second level when the first row contains
    a grouped header, then follow row spans until the complete header hierarchy
    is covered.
    """
    if not parsed_rows:
        return 0

    first_row_headers = [cell for cell in parsed_rows[0] if cell[0] == "th"]
    table_width = _table_width(parsed_rows)
    is_structural_header = _looks_like_column_header_row(
        parsed_rows[0],
        table_width,
    )
    if not first_row_headers and not is_structural_header:
        return 0

    header_depth = max(
        (rowspan for _, _, rowspan, _ in first_row_headers),
        default=1,
    )
    nonempty_first_row_headers = [cell for cell in parsed_rows[0] if cell[1].strip()]
    has_grouped_header = (
        len(nonempty_first_row_headers) > 1
        and any(colspan > 1 for _, _, _, colspan in nonempty_first_row_headers)
    )
    if (
        has_grouped_header
        and header_depth == 1
        and len(parsed_rows) > 1
    ):
        header_depth = 2

    row_index = 1
    while row_index < min(header_depth, len(parsed_rows)):
        for _, _, rowspan, _ in parsed_rows[row_index]:
            header_depth = max(header_depth, row_index + rowspan)
        row_index += 1

    return min(header_depth, len(parsed_rows))


def _parsed_rows_to_markdown(
    parsed_rows: List[List[Tuple[str, str, int, int]]],
) -> str:
    """Render one logical table from already parsed MinerU rows."""
    header_depth = _get_header_depth(parsed_rows)

    # ``None`` means the coordinate is still available. Empty strings are
    # deliberate span placeholders and must continue to occupy the coordinate.
    grid: List[List[object]] = []
    header_grid: List[List[object]] = []
    has_cells = False
    for row_index, cells in enumerate(parsed_rows):
        if not cells:
            continue
        has_cells = True
        col_index = 0
        for tag, text, rowspan, colspan in cells:
            _ensure_size(grid, row_index, col_index)
            while grid[row_index][col_index] is not None:
                col_index += 1
                _ensure_size(grid, row_index, col_index)

            for row_offset in range(rowspan):
                for col_offset in range(colspan):
                    target_row = row_index + row_offset
                    target_col = col_index + col_offset
                    _ensure_size(grid, target_row, target_col)
                    if target_row < header_depth:
                        _ensure_size(header_grid, target_row, target_col)
                        header_grid[target_row][target_col] = text
                    # Repeat vertically merged data cells for RAG chunks, so a
                    # detached body row still retains its category/vendor.
                    if tag == "td" and rowspan > 1 and col_offset == 0:
                        grid[target_row][target_col] = text
                    elif row_offset == 0 and col_offset == 0:
                        grid[target_row][target_col] = text
                    else:
                        grid[target_row][target_col] = ""
            col_index += colspan

    if not has_cells:
        return ""

    width = max(len(row) for row in grid)
    normalized = []
    for row in grid:
        normalized_row = []
        for value in row:
            cell = "" if value is None else str(value)
            normalized_row.append(cell if cell else SPAN_PLACEHOLDER)
        normalized_row.extend([SPAN_PLACEHOLDER] * (width - len(row)))
        normalized.append(normalized_row)

    if header_depth:
        flattened_header = []
        for col_index in range(width):
            labels = []
            for row_index in range(header_depth):
                _ensure_size(header_grid, row_index, col_index)
                label = header_grid[row_index][col_index]
                if label and (not labels or labels[-1] != label):
                    labels.append(str(label))
            flattened_header.append(" / ".join(labels) if labels else SPAN_PLACEHOLDER)
        normalized = [flattened_header] + normalized[header_depth:]

    # Spreadsheet spacer rows contain no retrievable information and an empty
    # Markdown row terminates ProtectedBlockExtractor's table recognition.
    # Drop only rows whose every cell is the span placeholder; header-internal
    # empty physical rows have already been folded into ``flattened_header``.
    if normalized:
        normalized = [normalized[0]] + [
            row
            for row in normalized[1:]
            if any(cell != SPAN_PLACEHOLDER for cell in row)
        ]

    md_lines = ["| " + " | ".join(row) + " |" for row in normalized]
    # Markdown supports one header row, so hierarchical headers are flattened
    # above before the separator is inserted. Every split chunk can then repeat
    # the complete column meaning without special splitter logic.
    md_lines.insert(1, "| " + " | ".join(["---"] * width) + " |")
    return "\n".join(md_lines)


def _table_to_markdown(match: re.Match) -> str:
    rows = _ROW_PATTERN.findall(match.group(1))
    if not rows:
        return match.group(0)

    parsed_rows = [_parse_row(row_html) for row_html in rows]
    logical_tables = _split_logical_tables(parsed_rows)
    markdown_tables = [
        _parsed_rows_to_markdown(logical_table)
        for logical_table in logical_tables
    ]
    converted = "\n\n".join(table for table in markdown_tables if table)
    return converted or match.group(0)


def html_tables_to_markdown(html: str) -> str:
    """Convert HTML tables to fixed-column Markdown without losing spans."""
    return _TABLE_PATTERN.sub(_table_to_markdown, html)
