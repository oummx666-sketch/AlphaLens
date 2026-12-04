# -*- coding: utf-8 -*-
"""通用切块器：Parent-Child 正文父子块 + 保真 Markdown 表格块。"""
from __future__ import annotations

from typing import Any, Dict, List

from .models import ChunkRecord, ParsedPage


def split_paragraphs(text: str, max_chars: int, overlap: int) -> List[str]:
    """按段落边界切分长文本，尽量不切断自然行，仅对超长单行兜底硬切。"""
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    if not paras:
        return []

    pieces: List[str] = []
    buf = ""
    for para in paras:
        if len(para) > max_chars:
            if buf:
                pieces.append(buf)
                buf = ""
            step = max(1, max_chars - overlap)
            for start in range(0, len(para), step):
                part = para[start : start + max_chars].strip()
                if part:
                    pieces.append(part)
            continue

        candidate = f"{buf}\n{para}" if buf else para
        if len(candidate) <= max_chars:
            buf = candidate
        else:
            if buf:
                pieces.append(buf)
                tail = buf[-overlap:] if overlap > 0 and len(buf) > overlap else ""
                buf = f"{tail}\n{para}".strip() if tail else para
            else:
                buf = para

    if buf.strip():
        pieces.append(buf.strip())
    return pieces


def build_chunks_from_pages(
    pages: List[ParsedPage],
    *,
    doc_id: str,
    base_metadata: Dict[str, Any],
    header_prefix: str = "",
    parent_size: int = 1200,
    child_size: int = 450,
    child_overlap: int = 80,
    min_text_len: int = 25,
    max_table_chars: int = 1800,
) -> List[ChunkRecord]:
    """将解析页面转换为可检索的 child/table 块以及用于上下文回溯的 parent 块。"""
    records: List[ChunkRecord] = []
    chunk_seq = 0

    for page in pages:
        # 1. 正文 Parent-Child 切块
        parent_texts = split_paragraphs(page.clean_text, max_chars=parent_size, overlap=120)
        for p_idx, p_text in enumerate(parent_texts):
            if len(p_text.strip()) < min_text_len:
                continue

            parent_id = f"{doc_id}:p{page.page_num}:par{p_idx}"
            full_parent_text = f"{header_prefix} [第{page.page_num}页]\n{p_text}".strip()
            p_meta = dict(base_metadata)
            p_meta.update({"page_num": page.page_num, "chunk_type": "parent"})

            records.append(
                ChunkRecord(
                    chunk_id=parent_id,
                    doc_id=doc_id,
                    chunk_type="parent",
                    page_num=page.page_num,
                    chunk_index=chunk_seq,
                    text=full_parent_text,
                    parent_id=None,
                    is_searchable=False,
                    metadata=p_meta,
                )
            )
            chunk_seq += 1

            child_texts = split_paragraphs(p_text, max_chars=child_size, overlap=child_overlap)
            if not child_texts:
                child_texts = [p_text]
            for c_idx, c_text in enumerate(child_texts):
                if len(c_text.strip()) < min_text_len and len(child_texts) > 1:
                    continue
                child_id = f"{doc_id}:p{page.page_num}:par{p_idx}:c{c_idx}"
                full_child_text = f"{header_prefix} [第{page.page_num}页]\n{c_text}".strip()
                c_meta = dict(base_metadata)
                c_meta.update(
                    {
                        "page_num": page.page_num,
                        "chunk_type": "child",
                        "parent_id": parent_id,
                    }
                )
                records.append(
                    ChunkRecord(
                        chunk_id=child_id,
                        doc_id=doc_id,
                        chunk_type="child",
                        page_num=page.page_num,
                        chunk_index=chunk_seq,
                        text=full_child_text,
                        parent_id=parent_id,
                        is_searchable=True,
                        metadata=c_meta,
                    )
                )
                chunk_seq += 1

        # 2. 表格块（整表/按行拆分且带表头）
        for table in page.tables:
            md_chunks = table.to_markdown_chunks(max_chars=max_table_chars)
            for s_idx, md in enumerate(md_chunks):
                table_id = f"{doc_id}:p{page.page_num}:t{table.table_index}:{s_idx}"
                t_meta = dict(base_metadata)
                t_meta.update(
                    {
                        "page_num": page.page_num,
                        "chunk_type": "table",
                        "table_name": table.table_name,
                        "unit": table.unit,
                    }
                )
                records.append(
                    ChunkRecord(
                        chunk_id=table_id,
                        doc_id=doc_id,
                        chunk_type="table",
                        page_num=page.page_num,
                        chunk_index=chunk_seq,
                        text=md,
                        parent_id=None,
                        is_searchable=True,
                        metadata=t_meta,
                    )
                )
                chunk_seq += 1

    return records
