# -*- coding: utf-8 -*-
"""通用学术论文结构化信息抽取：academic_papers 自动建表 + 规则章节定位 + LLM 结构化抽取 + 关键指标原文回溯校验。"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from src.core.ingestion.models import ParsedPage
from src.core.llm import LLMClient
from src.core.storage import SQLiteStore

_SECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("abstract", re.compile(r"(?m)^\s*(?:Abstract|摘\s*要)\b", re.IGNORECASE)),
    ("introduction", re.compile(r"(?m)^\s*(?:1\.?\s+)?(?:Introduction|引\s*言)\b", re.IGNORECASE)),
    ("method", re.compile(r"(?m)^\s*(?:\d+\.?\s+)?(?:Method|Methodology|Approach|Framework|Model|Architecture|方法)\b", re.IGNORECASE)),
    ("experiments", re.compile(r"(?m)^\s*(?:\d+\.?\s+)?(?:Experiments?|Experimental\s+Setup|Evaluation|Main\s+Results|实验)\b", re.IGNORECASE)),
    ("ablation", re.compile(r"(?im)\b(?:Ablation\s+Stud(?:y|ies)|Ablation|消融实验)\b")),
    ("limitations", re.compile(r"(?im)^\s*(?:\d+(?:\.\d+)*\.?\s+)?(?:Limitations?|Broader\s+Impact|局限性)\b")),
    ("conclusion", re.compile(r"(?m)^\s*(?:\d+\.?\s+)?(?:Conclusion|Conclusions|Concluding\s+Remarks|结论)\b", re.IGNORECASE)),
]

_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d[\d,]*(?:\.\d+)?")


class PaperMetricItem(BaseModel):
    metric_name: str = Field(description="指标名称，如 BLEU、F1、EM、Accuracy、Latency、Speedup")
    dataset: str = Field(default="", description="对应数据集或任务名，如 WMT14 En-De、Natural Questions")
    value: str = Field(description="论文原文中的实验数值及单位，如 '28.4 BLEU' 或 '84.2%'")
    source_page: Optional[int] = Field(default=None, description="该数值出现的页码（从 1 开始）")


class StructuredPaperSummary(BaseModel):
    """LLM 结构化论文抽取 Schema（面向通用学术论文）。"""

    title: Optional[str] = Field(default=None, description="论文完整准确标题")
    authors: Optional[str] = Field(default=None, description="前 3 位作者（超过 3 位末尾加 et al.）")
    year: Optional[int] = Field(default=None, description="4 位发表或预印本年份，如 2023")
    venue: Optional[str] = Field(default=None, description="发表会议/期刊（如 NeurIPS / ICLR / ACL / arXiv）")
    research_problem: str = Field(default="", description="论文解决的核心研究问题（1~2 句简体中文概括）")
    core_method: str = Field(default="", description="论文提出的核心方法或架构创新（2~3 句简体中文概括）")
    datasets: List[str] = Field(default_factory=list, description="主要评测数据集或基准测试列表（最多 8 个）")
    key_metrics: List[PaperMetricItem] = Field(
        default_factory=list,
        description="论文中最关键的 2~6 条实验结果指标，必须逐字忠实于原文数字并给出 source_page",
    )
    limitations: str = Field(default="", description="作者声明的局限性或不足（若文中未明确提及则留空）")


def ensure_papers_schema(sqlite_store: SQLiteStore) -> None:
    """初始化并平滑迁移 academic_papers 表（完全自包含在 papers 插件中，零触碰 src/core/）。"""
    with sqlite_store.lock:
        sqlite_store.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS academic_papers (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                authors TEXT,
                year INTEGER,
                venue TEXT,
                arxiv_id TEXT,
                doi TEXT,
                research_problem TEXT,
                core_method TEXT,
                datasets_json TEXT NOT NULL DEFAULT '[]',
                key_metrics_json TEXT NOT NULL DEFAULT '[]',
                limitations TEXT,
                source_pages_json TEXT NOT NULL DEFAULT '{}',
                audit_flags_json TEXT NOT NULL DEFAULT '[]',
                extraction_source TEXT NOT NULL DEFAULT 'rule',
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_academic_papers_year ON academic_papers(year);
            CREATE INDEX IF NOT EXISTS idx_academic_papers_arxiv ON academic_papers(arxiv_id);
            """
        )
        existing_cols = {
            row["name"]
            for row in sqlite_store.conn.execute(
                "PRAGMA table_info(academic_papers)"
            ).fetchall()
        }
        migrations = (
            ("doi", "TEXT"),
            ("datasets_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("key_metrics_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("source_pages_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("audit_flags_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("extraction_source", "TEXT NOT NULL DEFAULT 'rule'"),
        )
        for col_name, col_def in migrations:
            if col_name not in existing_cols:
                sqlite_store.conn.execute(
                    f"ALTER TABLE academic_papers ADD COLUMN {col_name} {col_def}"
                )
        sqlite_store.conn.commit()


def _detect_section_pages(pages: Sequence[ParsedPage]) -> Dict[str, int]:
    """定位各主要章节首次出现的页码。"""
    found: Dict[str, int] = {}
    for p in pages:
        txt = p.raw_text or p.clean_text or ""
        for sec_name, pat in _SECTION_PATTERNS:
            if sec_name not in found and pat.search(txt):
                found[sec_name] = int(p.page_num)
    return found


def _extract_rule_abstract(pages: Sequence[ParsedPage]) -> str:
    """无 LLM 时基于规则从前 2 页提取摘要首段作为兜底。"""
    head = "\n".join((p.raw_text or "") for p in pages[:2])
    m = re.search(
        r"(?:Abstract|摘\s*要)\s*[\n:：]?\s*(.{60,1200}?)(?:\n\s*(?:1\.?\s+Introduction|Keywords?|Index Terms|引\s*言)|\Z)",
        head,
        re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return ""
    return re.sub(r"\s+", " ", m.group(1)).strip()[:600]


def _extract_numbers_from_text(text: str) -> List[float]:
    nums: List[float] = []
    for m in _NUM_TOKEN_RE.finditer(text or ""):
        raw = m.group(0).replace(",", "")
        try:
            nums.append(float(raw))
        except ValueError:
            continue
    return nums


def _page_full_text(page: ParsedPage) -> str:
    parts = [page.raw_text or "", page.clean_text or ""]
    for tbl in page.tables:
        parts.append(" ".join(tbl.headers))
        for r in tbl.rows:
            parts.append(" ".join(r))
    return "\n".join(parts)


_METRIC_UNIT_HINT_RE = re.compile(
    r"(?:%|％|×|\bx\b|times|ms|\bs\b|sec|gb|mb|tb|kb|bleu|rouge|f1|em|acc|ppl|auc|rmse|mae|ndcg|mrr|map|hit@)",
    re.IGNORECASE,
)


def _metric_matches_page_text(
    val_str: str,
    target_vals: List[float],
    page_text: str,
    page_nums: List[float],
    *,
    strict_small_int: bool = False,
) -> bool:
    if not target_vals:
        return False
    has_unit_or_decimal = ("." in val_str) or bool(_METRIC_UNIT_HINT_RE.search(val_str))
    for tv in target_vals:
        # 跨页回溯时拦截容易与页码/引用编号 [1]~[100] 撞车的孤立无单位小整数
        if strict_small_int and not has_unit_or_decimal and float(tv).is_integer() and abs(tv) <= 100:
            return False
        tol = max(0.02, abs(tv) * 0.005)
        if not any(abs(ev - tv) <= tol for ev in page_nums):
            return False
    return True


def verify_key_metrics_against_pages(
    metrics: Sequence[PaperMetricItem],
    pages: Sequence[ParsedPage],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """对 LLM 抽取的关键实验指标执行原文数值回溯校验，拦截幻觉数字与孤立小整数撞车并修正页码。"""
    page_text_map: Dict[int, str] = {
        int(p.page_num): _page_full_text(p) for p in pages
    }
    page_nums_map: Dict[int, List[float]] = {
        pnum: _extract_numbers_from_text(txt) for pnum, txt in page_text_map.items()
    }

    verified_items: List[Dict[str, Any]] = []
    audit_flags: List[str] = []

    for item in metrics:
        val_str = (item.value or "").strip()
        if not val_str:
            continue
        target_vals = _extract_numbers_from_text(val_str)
        if not target_vals:
            audit_flags.append(f"non_numeric_metric:{item.metric_name}")
            verified_items.append(
                {
                    "metric_name": item.metric_name.strip(),
                    "dataset": item.dataset.strip(),
                    "value": val_str,
                    "source_page": item.source_page,
                    "verified": False,
                }
            )
            continue

        claimed_page = item.source_page
        matched_page: Optional[int] = None
        if claimed_page and claimed_page in page_nums_map:
            if _metric_matches_page_text(
                val_str,
                target_vals,
                page_text_map[claimed_page],
                page_nums_map[claimed_page],
                strict_small_int=False,
            ):
                matched_page = claimed_page

        if matched_page is None:
            for pnum, pool in sorted(page_nums_map.items()):
                if _metric_matches_page_text(
                    val_str,
                    target_vals,
                    page_text_map[pnum],
                    pool,
                    strict_small_int=True,
                ):
                    matched_page = pnum
                    if claimed_page and claimed_page != pnum:
                        audit_flags.append(
                            f"metric_page_corrected:{item.metric_name}:{claimed_page}->{pnum}"
                        )
                    break

        if matched_page is None:
            audit_flags.append(
                f"dropped_unverified_metric:{item.metric_name}={val_str}"
            )
            continue

        verified_items.append(
            {
                "metric_name": item.metric_name.strip(),
                "dataset": item.dataset.strip(),
                "value": val_str,
                "source_page": matched_page,
                "verified": True,
            }
        )

    return verified_items, audit_flags


def _build_llm_context(
    pages: Sequence[ParsedPage], section_pages: Dict[str, int], max_chars: int = 12000
) -> str:
    """精选高信息密度页面（首页、次页、方法/实验/消融/局限/结论页与实验表格）喂给 LLM。"""
    selected_pnums: List[int] = []
    for pnum in (1, 2):
        if any(p.page_num == pnum for p in pages):
            selected_pnums.append(pnum)
    for sec in ("method", "experiments", "ablation", "limitations", "conclusion"):
        pn = section_pages.get(sec)
        if pn and pn not in selected_pnums:
            selected_pnums.append(pn)
    # 补充带实验表格的页面
    for p in pages:
        if p.tables and p.page_num not in selected_pnums and len(selected_pnums) < 8:
            selected_pnums.append(p.page_num)
    # 若页面数很少（<= 6），直接顺序补齐
    for p in pages:
        if p.page_num not in selected_pnums and len(selected_pnums) < 6:
            selected_pnums.append(p.page_num)

    page_by_num = {p.page_num: p for p in pages}
    blocks: List[str] = []
    used = 0
    for pn in sorted(set(selected_pnums)):
        p = page_by_num.get(pn)
        if p is None:
            continue
        snippet = (p.clean_text or p.raw_text or "").strip()
        table_texts = []
        for tbl in p.tables[:2]:
            chunks = tbl.to_markdown_chunks(max_chars=1200)
            if chunks:
                table_texts.append(chunks[0])
        page_block = f"=== Page {pn} ===\n{snippet[:1800]}"
        if table_texts:
            page_block += "\n" + "\n".join(table_texts)[:1200]
        if used + len(page_block) > max_chars:
            remaining = max_chars - used
            if remaining > 300:
                blocks.append(page_block[:remaining])
            break
        blocks.append(page_block)
        used += len(page_block)
    return "\n\n".join(blocks)


def _save_paper_record(
    sqlite_store: SQLiteStore,
    *,
    doc_id: str,
    title: str,
    authors: str,
    year: Optional[int],
    venue: str,
    arxiv_id: str,
    doi: str,
    research_problem: str,
    core_method: str,
    datasets: List[str],
    key_metrics: List[Dict[str, Any]],
    limitations: str,
    source_pages: Dict[str, Any],
    audit_flags: List[str],
    extraction_source: str,
) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with sqlite_store.lock:
        sqlite_store.conn.execute(
            """
            INSERT INTO academic_papers (
                doc_id, title, authors, year, venue, arxiv_id, doi,
                research_problem, core_method, datasets_json, key_metrics_json,
                limitations, source_pages_json, audit_flags_json,
                extraction_source, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                title = excluded.title,
                authors = excluded.authors,
                year = excluded.year,
                venue = excluded.venue,
                arxiv_id = excluded.arxiv_id,
                doi = excluded.doi,
                research_problem = excluded.research_problem,
                core_method = excluded.core_method,
                datasets_json = excluded.datasets_json,
                key_metrics_json = excluded.key_metrics_json,
                limitations = excluded.limitations,
                source_pages_json = excluded.source_pages_json,
                audit_flags_json = excluded.audit_flags_json,
                extraction_source = excluded.extraction_source,
                updated_at = excluded.updated_at
            """,
            (
                doc_id,
                title,
                authors,
                year,
                venue,
                arxiv_id,
                doi,
                research_problem,
                core_method,
                json.dumps(datasets, ensure_ascii=False),
                json.dumps(key_metrics, ensure_ascii=False),
                limitations,
                json.dumps(source_pages, ensure_ascii=False),
                json.dumps(audit_flags, ensure_ascii=False),
                extraction_source,
                now,
            ),
        )
        sqlite_store.conn.commit()


async def extract_and_save_paper_record(
    *,
    doc_id: str,
    pages: List[ParsedPage],
    metadata: Dict[str, Any],
    sqlite_store: SQLiteStore,
    llm_client: Optional[LLMClient] = None,
    skip_structured: bool = False,
) -> Dict[str, Any]:
    """规则优先提取元数据与章节页码 + 可选 LLM 结构化抽取 + 原文数值回溯校验并写入 academic_papers。"""
    ensure_papers_schema(sqlite_store)

    title = str(metadata.get("title") or doc_id).strip()
    authors = str(metadata.get("authors") or "").strip()
    year: Optional[int] = metadata.get("year")
    venue = str(metadata.get("venue") or "").strip()
    arxiv_id = str(metadata.get("arxiv_id") or "").strip()
    doi = str(metadata.get("doi") or "").strip()

    section_pages = _detect_section_pages(pages)
    research_problem = _extract_rule_abstract(pages)
    core_method = ""
    datasets: List[str] = []
    key_metrics: List[Dict[str, Any]] = []
    limitations = ""
    audit_flags: List[str] = []
    extraction_source = "rule"

    if llm_client is not None and not skip_structured and pages:
        ctx = _build_llm_context(pages, section_pages)
        messages = [
            {
                "role": "system",
                "content": (
                    "你是严谨的通用学术论文结构化抽取助手。请根据给定的论文原文节选提取结构化信息。"
                    "关键要求：\n"
                    "1. `key_metrics` 中的每一个实验数值必须逐字出自给定原文或表格，严禁猜测或心算，并准确标注 `source_page`。\n"
                    "2. `research_problem`、`core_method`、`limitations` 使用精炼简体中文概括（专业术语/模型名保留英文）；文中未明确提及局限性时 `limitations` 留空字符串。\n"
                    "3. `datasets` 仅列出论文实际评测过的数据集或基准名称。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"已知初步元数据：title={title} | authors={authors} | year={year} | "
                    f"venue={venue} | arxiv_id={arxiv_id}\n\n"
                    f"论文节选（带页码）：\n{ctx}"
                ),
            },
        ]
        try:
            parsed, _resp = await llm_client.structured_output(
                messages, StructuredPaperSummary, temperature=0.0, max_tokens=1600
            )
            # 单一真相源：title/authors/year/venue 已由 enrich_doc_metadata 在切块与写向量前定稿，
            # 仅在权威元数据缺失时才以 LLM 结果补空，严禁二次篡改导致 documents/Qdrant 与业务表割裂
            if (not title or title == doc_id) and parsed.title and len(parsed.title.strip()) >= 4:
                title = parsed.title.strip()
            if not authors and parsed.authors and len(parsed.authors.strip()) >= 2:
                authors = parsed.authors.strip()
            if year is None and parsed.year and 1990 <= int(parsed.year) <= 2030:
                year = int(parsed.year)
            if (not venue or venue == "Preprint") and parsed.venue and parsed.venue.strip():
                venue = parsed.venue.strip()
            if parsed.research_problem.strip():
                research_problem = parsed.research_problem.strip()
            if parsed.core_method.strip():
                core_method = parsed.core_method.strip()
            datasets = [d.strip() for d in parsed.datasets if d and d.strip()][:10]
            limitations = parsed.limitations.strip()

            verified_metrics, metric_flags = verify_key_metrics_against_pages(
                parsed.key_metrics, pages
            )
            key_metrics = verified_metrics
            audit_flags.extend(metric_flags)
            extraction_source = "rule+llm"
        except Exception as exc:
            audit_flags.append(f"llm_extraction_failed:{type(exc).__name__}")

    _save_paper_record(
        sqlite_store,
        doc_id=doc_id,
        title=title,
        authors=authors,
        year=year,
        venue=venue,
        arxiv_id=arxiv_id,
        doi=doi,
        research_problem=research_problem,
        core_method=core_method,
        datasets=datasets,
        key_metrics=key_metrics,
        limitations=limitations,
        source_pages=section_pages,
        audit_flags=audit_flags,
        extraction_source=extraction_source,
    )

    true_verified_count = sum(1 for m in key_metrics if m.get("verified") is True)
    return {
        "status": "saved",
        "doc_id": doc_id,
        "title": title,
        "authors": authors,
        "year": year,
        "venue": venue,
        "arxiv_id": arxiv_id,
        "datasets_count": len(datasets),
        "verified_metrics_count": true_verified_count,
        "total_metrics_count": len(key_metrics),
        "audit_flags": audit_flags,
        "extraction_source": extraction_source,
    }
