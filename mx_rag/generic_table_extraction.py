"""Header-agnostic graph extraction from complete Markdown table chunks.

This module does not infer business semantics. It preserves the table grid in
``table_structure`` and projects non-empty cells into the existing graph triple
shape. Anything that cannot be represented without dropping surrounding prose
returns None so the caller can use its established extraction path.
"""

import hashlib
import re
from typing import Optional


_SEPARATOR = re.compile(r":?-{3,}:?")
_LOCATION_KEYS = ("sheet", "page", "page_number", "chunk_index", "table_index")


def _cells(line: str) -> Optional[list[str]]:
    line = line.strip()
    if "|" not in line:
        return None
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [cell.replace(r"\|", "|").strip()
            for cell in re.split(r"(?<!\\)\|", line)]


def _is_separator(cells: list[str]) -> bool:
    return bool(cells) and all(_SEPARATOR.fullmatch(cell) for cell in cells)


def extract_generic_table(text: str, file_id: str,
                          source_metadata: Optional[dict] = None,
                          chinese: bool = True) -> Optional[dict]:
    """Extract an unambiguous table without interpreting any header wording."""
    if not isinstance(text, str) or not text.strip() or not isinstance(file_id, str):
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    headings = []
    table_lines = []
    table_started = False
    for line in lines:
        if line.startswith("#") and not table_started:
            headings.append(line.lstrip("#").strip())
        elif "|" in line:
            table_started = True
            table_lines.append(line)
        else:
            # Do not silently discard prose, captions, or boundary markers.
            return None
    if len(table_lines) < 3:
        return None
    header = _cells(table_lines[0])
    separator = _cells(table_lines[1])
    if (header is None or separator is None or len(header) < 2
            or len(separator) != len(header) or not _is_separator(separator)):
        return None
    rows = []
    for line in table_lines[2:]:
        cells = _cells(line)
        if cells is None or len(cells) != len(header) or _is_separator(cells):
            return None
        rows.append(cells)
    if not rows:
        return None

    table_id = hashlib.sha256(f"{file_id}\0{text}".encode("utf-8")).hexdigest()[:12]
    location = {key: source_metadata[key] for key in _LOCATION_KEYS
                if isinstance(source_metadata, dict) and key in source_metadata
                and isinstance(source_metadata[key], (str, int))}
    structure = {
        "schema_version": 1,
        "table_id": table_id,
        "source_file": file_id,
        "source_location": location,
        "headings": headings,
        "column_count": len(header),
        "row_count": len(rows),
        "headers": [{"column_index": index, "text": value}
                    for index, value in enumerate(header, start=1)],
        "rows": [],
    }
    relations = []
    head_key, relation_key, tail_key = (("头实体", "关系", "尾实体") if chinese
                                        else ("Head", "Relation", "Tail"))
    section_relation = "所属章节" if chinese else "belongs to section"
    # Keep section context as ordinary graph facts.  This is deliberately
    # based only on Markdown structure: no document names, header vocabulary,
    # or business-specific labels are interpreted here.
    section_headings = list(dict.fromkeys(heading for heading in headings if heading))
    for row_index, row in enumerate(rows, start=1):
        preview = " / ".join(value[:40] for value in row if value)[:90]
        section_context = " > ".join(section_headings)
        if chinese:
            section_prefix = f"（章节：{section_context}）" if section_context else ""
            record = f"表格记录{section_prefix}：{preview} [{table_id}:行{row_index}]"
        else:
            section_prefix = f" (section: {section_context})" if section_context else ""
            record = f"Table record{section_prefix}: {preview} [{table_id}:row{row_index}]"
        # Put structural context in the record node itself.  Every projected
        # cell triple then remains independently retrievable by both its
        # section and its row values; retrieval does not have to discover and
        # join a separate section edge before it can disambiguate equal row
        # numbers from different tables.
        cells = []
        for column_index, (column_name, value) in enumerate(zip(header, row), start=1):
            cells.append({"column_index": column_index, "header": column_name,
                          "value": value})
            if not value:
                continue
            relation = column_name or (f"列{column_index}" if chinese else f"column {column_index}")
            # The graph is a DiGraph: role- and index-qualified tails prevent
            # different columns with the same value from overwriting an edge.
            tail = ((f"列{column_index} {relation}：{value}") if chinese
                    else f"column {column_index} {relation}: {value}")
            relations.append({head_key: record, relation_key: relation, tail_key: tail})
        for heading in section_headings:
            relations.append({
                head_key: record, relation_key: section_relation, tail_key: heading,
            })
        structure["rows"].append({"row_index": row_index, "record_node": record,
                                  "cells": cells})
    return {
        "raw_text": text,
        "file_id": file_id,
        "entity_relations": relations,
        "event_entity_relations": [],
        "event_relations": [],
        "llm_output_entity_entity": "",
        "llm_output_event_entity": "",
        "llm_output_event_event": "",
        "extraction_method": "generic_table",
        "table_structure": structure,
    }
