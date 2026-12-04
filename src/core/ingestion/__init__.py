# -*- coding: utf-8 -*-
"""通用文档解析、切块与增量入库流水线。"""
from .chunker import build_chunks_from_pages, split_paragraphs
from .models import ChunkRecord, ParsedPage, ParsedTable, TableRuleSet
from .pdf_parser import extract_pdf_pages, safe_fix_number
from .pipeline import IngestionPipeline, IngestResult, compute_file_sha256

__all__ = [
    "ChunkRecord",
    "IngestionPipeline",
    "IngestResult",
    "ParsedPage",
    "ParsedTable",
    "TableRuleSet",
    "build_chunks_from_pages",
    "compute_file_sha256",
    "extract_pdf_pages",
    "safe_fix_number",
    "split_paragraphs",
]
