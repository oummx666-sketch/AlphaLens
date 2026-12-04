# -*- coding: utf-8 -*-
"""通用文档解析与切块数据模型（领域无关）。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Pattern, Tuple


@dataclass
class TableRuleSet:
    """领域可注入的表格识别与跨页护栏规则，保持解析器底座通用性。"""

    table_type_rules: List[Tuple[str, Tuple[str, ...]]] = field(default_factory=list)
    new_section_patterns: List[Pattern[str]] = field(
        default_factory=lambda: [
            re.compile(r"^[一二三四五六七八九十]+[、.．]\s*\S+"),
            re.compile(r"^[（(][一二三四五六七八九十\d]+[）)]\s*\S+"),
            re.compile(r"^\d+[\.、]\s*\S{2,}"),
        ]
    )
    primary_guard_keywords: Tuple[str, ...] = ("项目", "名称", "合计", "总计")
    header_hint_keywords: Tuple[str, ...] = ("项目", "指标", "名称", "金额", "比例", "说明")
    unit_explicit_re: Pattern[str] = re.compile(r"(?:单位|單位)\s*[：:]\s*([^\n\r。；;]{1,28})")
    unit_fallback_re: Optional[Pattern[str]] = None


@dataclass
class ParsedTable:
    doc_label: str
    page_num: int
    table_index: int
    table_name: str
    unit: str
    bbox: Tuple[float, float, float, float]
    headers: List[str]
    rows: List[List[str]]
    inherited_header: bool = False
    verified_num_cells: int = 0
    cleared_num_cells: int = 0

    def header_tag(self) -> str:
        parts = [p for p in (self.doc_label, f"第{self.page_num}页", f"表名：{self.table_name}") if p]
        if self.unit and self.unit != "未标注":
            parts.append(f"单位：{self.unit}")
        return "[" + " | ".join(parts) + "]"

    def to_markdown_chunks(self, max_chars: int = 1800) -> List[str]:
        col_count = max(len(self.headers), max((len(r) for r in self.rows), default=0))
        if col_count == 0:
            return []

        def _pad(row: List[str]) -> List[str]:
            clean = [str(c).replace("\n", " ").strip() for c in row[:col_count]]
            return clean + [""] * (col_count - len(clean))

        def _fmt(row: List[str]) -> str:
            return "| " + " | ".join(row) + " |"

        headers = _pad(self.headers)
        prefix = "\n".join(
            [
                self.header_tag(),
                _fmt(headers),
                "| " + " | ".join(["---"] * col_count) + " |",
            ]
        )
        if not self.rows:
            return [prefix]

        chunks: List[str] = []
        lines = [prefix]
        current_len = len(prefix)
        for row in self.rows:
            line = _fmt(_pad(row))
            if len(lines) > 1 and current_len + len(line) + 1 > max_chars:
                chunks.append("\n".join(lines))
                lines = [prefix, line]
                current_len = len(prefix) + len(line) + 1
            else:
                lines.append(line)
                current_len += len(line) + 1
        if lines:
            chunks.append("\n".join(lines))
        return chunks


@dataclass
class ParsedPage:
    page_num: int
    raw_text: str
    clean_text: str
    tables: List[ParsedTable] = field(default_factory=list)


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    chunk_type: str  # 'parent' | 'child' | 'table'
    page_num: int
    chunk_index: int
    text: str
    parent_id: Optional[str] = None
    is_searchable: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
