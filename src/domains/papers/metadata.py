# -*- coding: utf-8 -*-
"""通用学术论文元数据识别与实验表格解析规则（面向任意学科公开论文，零特定学科硬编码）。"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.core.ingestion.models import ParsedPage, TableRuleSet

PAPERS_TABLE_RULES = TableRuleSet(
    table_type_rules=[
        (
            "主实验结果表 (Main Results)",
            (
                "main results",
                "overall results",
                "overall performance",
                "experimental results",
                "benchmark results",
                "主实验",
                "主要实验结果",
            ),
        ),
        (
            "消融实验表 (Ablation Study)",
            ("ablation", "component analysis", "impact of", "消融实验", "消融研究"),
        ),
        (
            "对比实验表 (Comparison)",
            (
                "comparison",
                "compare",
                "baselines",
                "state-of-the-art",
                "sota",
                "对比实验",
                "性能对比",
            ),
        ),
        (
            "效率与复杂度表 (Efficiency & Cost)",
            (
                "latency",
                "throughput",
                "efficiency",
                "complexity",
                "runtime",
                "memory",
                "parameters",
                "flops",
                "延迟",
                "效率",
                "复杂度",
            ),
        ),
        (
            "数据集与统计表 (Dataset Statistics)",
            ("dataset statistics", "data statistics", "benchmarks", "数据集统计"),
        ),
        (
            "超参数与配置表 (Hyperparameters)",
            ("hyperparameter", "hyper-parameter", "training details", "configuration", "超参数"),
        ),
    ],
    new_section_patterns=[
        re.compile(r"^(?:\d+(?:\.\d+)*|[A-Z])\s+[A-Z][A-Za-z0-9\-\s,:]{2,}$"),
        re.compile(
            r"^(?:Abstract|Introduction|Related Work|Background|Method|Methodology|"
            r"Approach|Framework|Experiments?|Evaluation|Results?|Ablation|Discussion|"
            r"Limitations?|Conclusion|References|Appendix)\b",
            re.IGNORECASE,
        ),
        re.compile(r"^(?:Table|Tab\.|Figure|Fig\.)\s*\d+[:.\s]", re.IGNORECASE),
        re.compile(r"^[一二三四五六七八九十]+[、.．]\s*\S+"),
        re.compile(r"^\d+[\.、]\s*[\u4e00-\u9fff]{2,}"),
    ],
    primary_guard_keywords=(
        "Model",
        "Method",
        "Approach",
        "System",
        "Baseline",
        "Dataset",
        "Task",
        "Metric",
        "Setting",
        "Variant",
        "Architecture",
        "Average",
        "Avg",
        "Total",
        "模型",
        "方法",
        "数据集",
        "指标",
        "平均",
    ),
    header_hint_keywords=(
        "Model",
        "Method",
        "Approach",
        "Dataset",
        "Task",
        "Metric",
        "Score",
        "Acc",
        "Accuracy",
        "F1",
        "EM",
        "BLEU",
        "ROUGE",
        "PPL",
        "AUC",
        "RMSE",
        "MAE",
        "Latency",
        "Throughput",
        "Params",
        "Avg",
        "Top-1",
        "Hit@",
        "MRR",
        "nDCG",
        "方法",
        "模型",
        "指标",
        "准确率",
        "召回率",
    ),
    unit_explicit_re=re.compile(
        r"(?:Units?|Metric|单位|單位)\s*[：:]\s*([^\n\r。；;]{1,28})", re.IGNORECASE
    ),
    unit_fallback_re=re.compile(
        r"(?:%|ms|seconds?|sec|GFLOPs|TFLOPs|FLOPs|tokens/s|GB|MB|KB|"
        r"BLEU-?\d?|ROUGE-?[12L]|F1|EM|Acc(?:uracy)?|PPL|AUC|RMSE|MAE|"
        r"\b\d+\s*[MBK]\s*params?)",
        re.IGNORECASE,
    ),
)

_ARXIV_TEXT_RE = re.compile(
    r"arXiv\s*[:：]\s*(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE
)
_ARXIV_FILE_RE = re.compile(r"(?<!\d)(\d{4}\.\d{4,5})(?:v\d+)?(?!\d)")
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")

_VENUE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("NeurIPS", re.compile(r"\b(?:NeurIPS|NIPS|Neural Information Processing Systems)\b", re.IGNORECASE)),
    ("ICLR", re.compile(r"\b(?:ICLR|International Conference on Learning Representations)\b", re.IGNORECASE)),
    ("ICML", re.compile(r"\b(?:ICML|International Conference on Machine Learning)\b", re.IGNORECASE)),
    ("ACL", re.compile(r"\b(?:Proceedings of the .*ACL|Association for Computational Linguistics|\bACL\s*20\d{2})\b")),
    ("EMNLP", re.compile(r"\b(?:EMNLP|Empirical Methods in Natural Language Processing)\b", re.IGNORECASE)),
    ("NAACL", re.compile(r"\bNAACL\b")),
    ("CVPR", re.compile(r"\b(?:CVPR|Computer Vision and Pattern Recognition)\b", re.IGNORECASE)),
    ("ICCV", re.compile(r"\bICCV\b")),
    ("ECCV", re.compile(r"\bECCV\b")),
    ("AAAI", re.compile(r"\bAAAI\b")),
    ("IJCAI", re.compile(r"\bIJCAI\b")),
    ("SIGIR", re.compile(r"\bSIGIR\b")),
    ("KDD", re.compile(r"\b(?:SIGKDD|\bKDD\s*20\d{2})\b")),
    ("WWW", re.compile(r"\b(?:The Web Conference|WWW\s*20\d{2})\b", re.IGNORECASE)),
    ("VLDB", re.compile(r"\b(?:VLDB|PVLDB)\b")),
    ("SIGMOD", re.compile(r"\bSIGMOD\b")),
    ("OSDI", re.compile(r"\bOSDI\b")),
    ("SOSP", re.compile(r"\bSOSP\b")),
    ("TACL", re.compile(r"\bTransactions of the Association for Computational Linguistics\b|\bTACL\b")),
    ("JMLR", re.compile(r"\bJournal of Machine Learning Research\b|\bJMLR\b")),
    ("Nature", re.compile(r"\bNature\s+(?:Communications|Medicine|Machine Intelligence|Methods|Biotechnology)?\s*(?:20\d{2}|\|)", re.IGNORECASE)),
    ("Science", re.compile(r"\bScience\s+(?:Advances|Robotics)?\s*(?:20\d{2}|\|)", re.IGNORECASE)),
    ("IEEE TPAMI", re.compile(r"\bIEEE Transactions on Pattern Analysis and Machine Intelligence\b|\bTPAMI\b")),
)

_SKIP_TOP_LINE_RE = re.compile(
    r"^(?:arXiv\s*:\S+|Published\s+as\s+a\s+conference|Preprint\b|Under\s+review\b|"
    r"Proceedings\s+of\b|To\s+appear\s+in\b|Accepted\s+(?:at|to|by)\b|"
    r"Copyright\b|©|Provided\s+proper\s+attribution\b|"
    r"reproduce\s+the\s+tables\s+and\s+figures\b|scholarly\s+works\.?$|"
    r"\d{1,2}\s+[A-Z][a-z]{2,8}\s+20\d{2}\b|"
    r"\[(?:cs|stat|math|physics|q-bio|q-fin|econ)\.[A-Z]{2}\]|"
    r"https?://\S+|www\.\S+|Page\s+\d+\b)",
    re.IGNORECASE,
)

_AFFILIATION_HINT_RE = re.compile(
    r"(?:@|\bUniversity\b|\bInstitute\b|\bLaboratory\b|\bLab\b|\bGoogle\b|\bMeta\b|"
    r"\bMicrosoft\b|\bOpenAI\b|\bDeepMind\b|\bResearch\b|\bDepartment\b|\bSchool\b|"
    r"\bCollege\b|\bCorp\.?\b|\bInc\.?\b|\bFacebook\b|\bStanford\b|\bMIT\b|\bCMU\b|"
    r"\bBerkeley\b|\bTsinghua\b|\bPeking\b|大学|学院|研究院|实验室)",
    re.IGNORECASE,
)

_AUTHOR_FOOTNOTE_MARK_RE = re.compile(r"[\*∗†‡§⋆♠♥♣]|(?<=[A-Za-z])[1-9](?:[,∗\*†‡§\s]|$)")

_TITLE_CONTINUATION_TAIL_RE = re.compile(
    r"(?:[:：\-–—]|(?:\b(?:for|to|of|in|on|with|via|and|or|the|a|an|by|from|into|through|without|using|towards)))$",
    re.IGNORECASE,
)

_KEEP_HYPHEN_PREFIXES = frozenset(
    {
        "self",
        "low",
        "high",
        "zero",
        "few",
        "one",
        "multi",
        "pre",
        "post",
        "non",
        "semi",
        "cross",
        "end",
        "query",
        "knowledge",
        "retrieval",
        "open",
        "long",
        "short",
        "real",
        "fine",
        "large",
        "small",
        "in",
        "out",
        "co",
        "re",
        "auto",
        "meta",
        "bio",
        "sub",
        "super",
    }
)


def _is_all_caps_phrase(line: str) -> bool:
    letters = [ch for ch in line if ch.isalpha()]
    return len(letters) >= 4 and all(ch.isupper() for ch in letters)


def _looks_like_author_line(line: str) -> bool:
    """判断一行是否为作者列表（排除全大写标题续行）。"""
    s = line.strip()
    if not s or _is_all_caps_phrase(s):
        return False
    if ":" in s or "：" in s:
        return False
    if _AUTHOR_FOOTNOTE_MARK_RE.search(s):
        # 含作者上标符号/数字脚注，且以姓名开头
        if re.match(r"^[A-Z][a-zA-Z\.\-']+\s+[A-Z]", s):
            return True
    # 逗号分隔的多个 Title Case 人名（如 "Patrick Lewis, Ethan Perez"）
    if "," in s:
        parts = [p.strip(" ,;.*∗†‡§⋆0123456789") for p in s.split(",") if p.strip()]
        name_like = sum(
            1
            for p in parts
            if 2 <= len(p.split()) <= 4
            and all(w[0].isupper() and not w.isupper() for w in p.split() if w[0].isalpha())
        )
        if name_like >= 2:
            return True
    # 单行纯英文作者名（2~3 个 Title Case 词，且不含常见标题介词/名词后缀）
    words = s.split()
    if 2 <= len(words) <= 3 and all(
        re.fullmatch(r"[A-Z][a-z\-']+\.?", w) for w in words
    ):
        # 排除明显属于标题的常见学术名词
        non_name = {
            "Tasks", "Models", "Model", "Learning", "Attention", "Generation",
            "Retrieval", "Adaptation", "Recognition", "Summarization", "Labels",
            "Scale", "Need", "Words", "Approach", "Framework", "System", "Analysis",
        }
        if not any(w in non_name for w in words):
            return True
    return False


def _join_title_lines(lines: List[str]) -> str:
    """智能拼接多行论文标题，自动还原 PDF 跨行连字符断字（如 LAN- + GUAGE -> LANGUAGE）。"""
    if not lines:
        return ""
    out = lines[0].strip()
    for nxt_raw in lines[1:]:
        nxt = nxt_raw.strip()
        if not nxt:
            continue
        m_hyph = re.search(r"([A-Za-z]+)-$", out)
        if m_hyph and re.match(r"^[A-Za-z]", nxt):
            prefix_word = m_hyph.group(1)
            if prefix_word.lower() in _KEEP_HYPHEN_PREFIXES:
                out = out + nxt
            else:
                out = out[:-1] + nxt
        else:
            out = out + " " + nxt
    return re.sub(r"\s+", " ", out).strip(" -:|")


def _extract_arxiv_id(file_name: str, head_text: str) -> str:
    m = _ARXIV_TEXT_RE.search(head_text)
    if m:
        return m.group(1)
    m_fn = _ARXIV_FILE_RE.search(file_name)
    if m_fn:
        return m_fn.group(1)
    return ""


def _extract_doi(head_text: str) -> str:
    m = _DOI_RE.search(head_text)
    if not m:
        return ""
    return m.group(1).rstrip(".,;)")


def _extract_venue(head_text: str, arxiv_id: str) -> str:
    # 仅在前 2 页首尾/标题页扫描发表声明，避免误把正文/引用中的顶会名当成本篇发表会议
    top_slice = head_text[:2800]
    for venue_name, pat in _VENUE_PATTERNS:
        if pat.search(top_slice):
            return venue_name
    if arxiv_id:
        return "arXiv"
    return "Preprint"


def _extract_year(file_name: str, head_text: str, arxiv_id: str) -> Optional[int]:
    top_slice = head_text[:2500]
    # 1. 优先识别明确发表年份（如 ICLR 2024 / NeurIPS 2023 / © 2024）
    m_pub = re.search(
        r"(?:Published|Accepted|NeurIPS|NIPS|ICLR|ICML|ACL|EMNLP|CVPR|ICCV|AAAI|SIGIR|KDD|©|Copyright)[^\n]{0,40}\b(199\d|20[0-3]\d)\b",
        top_slice,
        re.IGNORECASE,
    )
    if m_pub:
        y = int(m_pub.group(1))
        if 1990 <= y <= 2030:
            return y

    # 2. arXiv 首页日期（如 12 Jun 2017 / 20 Dec 2023）
    m_adate = re.search(
        r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(199\d|20[0-3]\d)\b",
        top_slice,
        re.IGNORECASE,
    )
    if m_adate:
        y = int(m_adate.group(1))
        if 1990 <= y <= 2030:
            return y

    # 3. arXiv 新版 ID 前两位年份（YYMM.NNNNN）
    if arxiv_id and re.match(r"^\d{4}\.\d{4,5}$", arxiv_id):
        yy = int(arxiv_id[:2])
        mm = int(arxiv_id[2:4])
        if 1 <= mm <= 12:
            y = 2000 + yy if yy <= 35 else 1900 + yy
            if 1990 <= y <= 2030:
                return y

    # 4. 文件名或顶部文本中的 4 位年份
    for txt in (file_name, top_slice):
        m_y = re.search(r"(?<!\d)(199\d|20[0-3]\d)(?!\d)", txt)
        if m_y:
            return int(m_y.group(1))
    return None


def _clean_single_letter_vertical_lines(lines: List[str]) -> List[str]:
    """清理 arXiv 左侧竖排边注被 PyMuPDF 拆成的单字符行序列。"""
    cleaned: List[str] = []
    i = 0
    while i < len(lines):
        # 连续 ≥ 5 行长度 <= 2 的竖排碎片，整段丢弃
        j = i
        while j < len(lines) and len(lines[j].strip()) <= 2:
            j += 1
        if j - i >= 5:
            i = j
            continue
        cleaned.append(lines[i])
        i += 1
    return cleaned


def _extract_title_and_authors(
    file_name: str, first_page_text: str
) -> Tuple[str, str]:
    raw_lines = [ln.strip() for ln in (first_page_text or "").splitlines() if ln.strip()]
    lines = _clean_single_letter_vertical_lines(raw_lines)

    # 截断到 Abstract 之前
    pre_abs: List[str] = []
    for ln in lines[:45]:
        if re.match(r"^(?:Abstract|摘\s*要)\b", ln, re.IGNORECASE):
            break
        if _SKIP_TOP_LINE_RE.match(ln):
            continue
        if re.search(r"arXiv:\d{4}\.\d{4,5}", ln, re.IGNORECASE) and len(ln) < 60:
            continue
        pre_abs.append(ln)

    title_lines: List[str] = []
    author_start_idx = 0
    for idx, ln in enumerate(pre_abs):
        if idx >= 4:
            author_start_idx = idx
            break
        if _AFFILIATION_HINT_RE.search(ln):
            author_start_idx = idx
            break
        if title_lines:
            prev_continues = bool(_TITLE_CONTINUATION_TAIL_RE.search(title_lines[-1]))
            if not prev_continues and _looks_like_author_line(ln):
                author_start_idx = idx
                break
            if len(_join_title_lines(title_lines)) >= 140 and not prev_continues:
                author_start_idx = idx
                break
        title_lines.append(ln)
        author_start_idx = idx + 1

    title = _join_title_lines(title_lines)
    if len(title) < 4:
        stem = Path(file_name).stem
        title = re.sub(r"^\d{4}\.\d{4,5}(?:v\d+)?[_\-\s]*", "", stem).replace("_", " ").strip() or stem

    # 从 author_start_idx 到 Abstract 之间提取作者行
    author_candidates: List[str] = []
    for ln in pre_abs[author_start_idx : author_start_idx + 12]:
        if _AFFILIATION_HINT_RE.search(ln):
            continue
        if re.match(r"^(?:[\*†‡§∗\d]+\s*(?:Equal|Work done|Correspondence))", ln, re.IGNORECASE):
            continue
        if "@" in ln or "http" in ln.lower():
            continue
        # 清洗脚注编号与星号
        cleaned_ln = re.sub(r"[\*†‡§∗⋆♠♥♣]+", "", ln)
        cleaned_ln = re.sub(r"(?<=[A-Za-z\u4e00-\u9fff])\d+(?:,\d+)*", "", cleaned_ln)
        cleaned_ln = re.sub(r"\s+", " ", cleaned_ln).strip(" ,;.")
        if not cleaned_ln or len(cleaned_ln) > 120:
            continue
        # 拆分逗号 / and / 空格多作者
        parts = [
            p.strip(" ,;.")
            for p in re.split(r",|\band\b|、|;", cleaned_ln)
            if p.strip(" ,;.")
        ]
        for p in parts:
            words = p.split()
            if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words if w[0].isalpha()):
                author_candidates.append(p)
            elif re.match(r"^[\u4e00-\u9fff]{2,4}$", p):
                author_candidates.append(p)
        if len(author_candidates) >= 6:
            break

    dedup_authors: List[str] = []
    for a in author_candidates:
        if a not in dedup_authors:
            dedup_authors.append(a)
    if len(dedup_authors) > 3:
        authors = ", ".join(dedup_authors[:3]) + " et al."
    else:
        authors = ", ".join(dedup_authors)

    return title, authors


def format_paper_doc_label(metadata: Dict[str, Any], fallback_stem: str = "") -> str:
    title = str(metadata.get("title") or fallback_stem or "Untitled Paper").strip()
    short_title = title if len(title) <= 64 else title[:61].rstrip() + "..."
    year = metadata.get("year")
    arxiv_id = str(metadata.get("arxiv_id") or "").strip()
    venue = str(metadata.get("venue") or "").strip()

    prefix = f"[{year}] " if year else ""
    if arxiv_id:
        suffix = f" (arXiv:{arxiv_id})"
    elif venue:
        suffix = f" ({venue})"
    else:
        suffix = ""
    return f"{prefix}{short_title}{suffix}".strip()


def extract_paper_metadata(pdf_path: Path, pages: List[ParsedPage]) -> Dict[str, Any]:
    """从任意学术论文 PDF 的文件名与前两页提取通用论文元数据。"""
    head_text = "\n".join(p.raw_text for p in pages[:2])
    first_page_text = pages[0].raw_text if pages else ""

    arxiv_id = _extract_arxiv_id(pdf_path.name, head_text)
    doi = _extract_doi(head_text)
    venue = _extract_venue(head_text, arxiv_id)
    year = _extract_year(pdf_path.name, head_text, arxiv_id)
    title, authors = _extract_title_and_authors(pdf_path.name, first_page_text)

    meta: Dict[str, Any] = {
        "title": title,
        "authors": authors,
        "year": year,
        "venue": venue,
        "arxiv_id": arxiv_id,
        "doi": doi,
    }
    meta["doc_label"] = format_paper_doc_label(meta, fallback_stem=pdf_path.stem)
    return meta
