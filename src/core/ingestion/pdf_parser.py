# -*- coding: utf-8 -*-
"""通用 PDF 表格保真解析器（100% 领域无关，领域规则通过 TableRuleSet 注入）。"""
from __future__ import annotations

import multiprocessing
import queue as queue_mod
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pymupdf

from .models import ParsedPage, ParsedTable, TableRuleSet

MIN_TABLE_ROWS = 2
MIN_TABLE_COLS = 2
BBOX_OVERLAP_THRESHOLD = 0.45
CONTINUATION_TOP_RATIO = 0.28


def clean_cell_text(raw: Optional[str]) -> str:
    if raw is None:
        return ""
    text = str(raw).replace("\r", "\n")
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text.replace("|", "｜")


def _group_thousands(int_digits: str) -> str:
    clean = int_digits.lstrip("0") or "0"
    return f"{int(clean):,}"


def _fix_misaligned_number_text(raw: str) -> str:
    """将 PDF 抽表常见的空格/末尾标点错位数字整理为规范数字串。

    典型脏数据：
      - '130970743649 , , . 04' -> '130,970,743,649.04'
      - '10499899845220,,,.'    -> '104,998,998,452.20'
      - '-2394392805747),,,.'   -> '-23,943,928,057.47'
      - '245.'                  -> '2.45'
      - '001.%'                 -> '0.01'
      - '13760456,,'            -> '13,760,456'
    """
    s = raw.strip()
    if not s:
        return s

    neg = ("-" in s) or ("−" in s) or ("(" in s) or (")" in s)
    work = s.replace("-", "").replace("−", "").replace("(", "").replace(")", "").strip()

    # 1. 若有明确位于小数点后的数字（如 '130970743649 , , . 04'）
    m_trailing = re.match(r"^([\d\s,]+)[,\s]*\.\s*(\d+)$", work)
    if m_trailing:
        digits_int = re.sub(r"\D", "", m_trailing.group(1))
        dec = m_trailing.group(2).strip()
        if digits_int and dec:
            res = f"{_group_thousands(digits_int)}.{dec}"
            return f"-{res}" if neg else res

    # 2. 如果紧凑后本身就是合法数字
    compact = re.sub(r"\s+", "", work)
    if re.fullmatch(r"\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?", compact):
        return f"-{compact}" if neg else compact

    # 3. 标点被推到了末尾（含 '10499899845220,,,.' / '245.' / '001.' / '13760456,,'）
    digits = re.sub(r"\D", "", work)
    if not digits:
        return s

    if "." in work:
        if len(digits) >= 3:
            int_part, dec_part = digits[:-2], digits[-2:]
            res = f"{_group_thousands(int_part)}.{dec_part}"
        elif len(digits) == 2:
            res = f"0.{digits}"
        else:
            res = f"0.0{digits}"
        return f"-{res}" if neg else res

    res = _group_thousands(digits)
    return f"-{res}" if neg else res


def safe_fix_number(text: str) -> str:
    """安全修复错位数字；正常数字（含四位小数）原样保留。"""
    s = clean_cell_text(text)
    if not s or s in ("-", "--", "—", "——", "/", "N/A", "不适用", "不適用"):
        return s
    s = s.translate(str.maketrans("０１２３４５６７８９，．－−％（）", "0123456789,.--%()"))
    # 剥除数字结尾脚注标号，如 12345(1)
    s = re.sub(r"(?<=\d)\([1-9]\d*\)(?=\s|$)", "", s)

    if not re.search(r"\d", s) or not re.fullmatch(r"[\d\s\(\),\.¥￥\$%\+\-]+", s):
        return s

    percent = "%" in s
    neg = ("-" in s) or ("(" in s) or (")" in s)
    core = s.replace("%", "").replace("¥", "").replace("￥", "").replace("$", "").strip()
    core_no_sign = core.replace("+", "").replace("-", "").replace("(", "").replace(")", "").strip()

    normal = core_no_sign.replace(",", "")
    if re.fullmatch(r"\d+(?:\.\d+)?", core_no_sign) or (
        re.fullmatch(r"\d+(?:\.\d+)?", normal)
        and ("," not in core_no_sign or re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", core_no_sign))
    ):
        fixed = f"-{core_no_sign}" if neg else core_no_sign
    else:
        fixed = _fix_misaligned_number_text(core)

    if neg and not fixed.startswith("-"):
        fixed = "-" + fixed.lstrip("+")
    if percent and not fixed.endswith("%"):
        fixed += "%"
    return fixed


def _normalize_for_lookup(text: str) -> str:
    text = text.translate(str.maketrans("０１２３４５６７８９，．－％", "0123456789,.-%"))
    return re.sub(r"\s+", "", text)


def _alternate_decimal_candidates(raw: str) -> List[str]:
    text = clean_cell_text(raw)
    if "." not in text and "．" not in text:
        return []
    digits = "".join(re.findall(r"\d", text))
    if len(digits) < 3:
        return []
    negative = "(" in text or ")" in text or "-" in text or "－" in text
    percent = "%" in text or "％" in text
    candidates: List[str] = []
    for split_at in range(1, len(digits)):
        int_part, decimal_part = digits[:split_at], digits[split_at:]
        if not decimal_part:
            continue
        grouped_int = f"{int(int_part):,}"
        val = ("-" if negative else "") + grouped_int + "." + decimal_part
        if percent:
            val += "%"
        candidates.append(val)
    return candidates


def verify_number_cell_against_corpus(
    cell_value: str, norm_corpus: str
) -> Tuple[str, bool, bool]:
    """用页面文本核对数字格，返回 (最终值, 是否数字核对, 是否无法核实而清空)。"""
    if not cell_value or not norm_corpus:
        return cell_value, False, False
    if not re.fullmatch(r"[+-]?\d[\d,]*(?:\.\d+)?%?", cell_value):
        return cell_value, False, False
    if len(re.sub(r"[^0-9]", "", cell_value)) < 3:
        return cell_value, True, False

    unsigned = cell_value.lstrip("+-")
    candidates = {
        cell_value,
        cell_value.replace(",", ""),
        unsigned,
        unsigned.replace(",", ""),
        cell_value.rstrip("%"),
        cell_value.rstrip("%").replace(",", ""),
        unsigned.rstrip("%"),
        unsigned.rstrip("%").replace(",", ""),
    }
    corpus_no_comma = norm_corpus.replace(",", "")
    for cand in candidates:
        if cand and (cand in norm_corpus or cand in corpus_no_comma):
            return cell_value, True, False

    if "." in cell_value:
        int_part = unsigned.split(".")[0].replace(",", "")
        if len(int_part) >= 4 and int_part in corpus_no_comma:
            return cell_value, True, False
    return "", True, True


def _rect_overlap_ratio(
    block_bbox: Tuple[float, float, float, float],
    table_bbox: Tuple[float, float, float, float],
) -> float:
    bx0, by0, bx1, by1 = block_bbox
    tx0, ty0, tx1, ty1 = table_bbox
    area = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    if area <= 0:
        return 0.0
    ix0, iy0 = max(bx0, tx0 - 2), max(by0, ty0 - 2)
    ix1, iy1 = min(bx1, tx1 + 2), min(by1, ty1 + 2)
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0) / area


def _extract_text_above_bbox(
    text_blocks: Sequence[Tuple[float, float, float, float, str]],
    table_bbox: Tuple[float, float, float, float],
    max_vertical_gap: float = 120.0,
) -> str:
    ty0 = table_bbox[1]
    above = []
    for _, by0, _, by1, text in text_blocks:
        if by1 <= ty0 + 4 and ty0 - by1 <= max_vertical_gap:
            above.append((by0, text.strip()))
    above.sort(key=lambda x: x[0])
    return "\n".join(text for _, text in above if text)


def _pad_row(row: Sequence[str], target_cols: int) -> List[str]:
    values = list(row[:target_cols])
    return values + [""] * (target_cols - len(values))


def _clean_raw_table_matrix(raw_matrix: Sequence[Sequence[Optional[str]]]) -> List[List[str]]:
    rows = []
    for raw_row in raw_matrix:
        row = [clean_cell_text(cell) for cell in raw_row]
        if any(row):
            rows.append(row)
    if not rows:
        return []
    max_cols = max(len(row) for row in rows)
    rows = [_pad_row(row, max_cols) for row in rows]
    keep = [col for col in range(max_cols) if any(row[col] for row in rows)]
    return [[row[col] for col in keep] for row in rows] if keep else []


def _detect_table_name(
    above_text: str,
    headers: Sequence[str],
    first_rows: Sequence[Sequence[str]],
    rules: TableRuleSet,
) -> str:
    combined = "\n".join(
        [
            above_text,
            " ".join(headers),
            " ".join(" ".join(row) for row in first_rows[:2]),
        ]
    )
    for name, keywords in rules.table_type_rules:
        if any(kw in combined for kw in keywords):
            return name
    lines = [line.strip() for line in above_text.splitlines() if line.strip()]
    for line in reversed(lines[-4:]):
        if any(w in line for w in ("单位", "單位", "币种", "幣種")):
            continue
        if re.search(r"[\u4e00-\u9fffA-Za-z]", line) and 3 <= len(line) <= 40:
            return line
    return "未命名表格"


def _detect_unit(
    above_text: str,
    page_full_text: str,
    rules: TableRuleSet,
    last_known_unit: str = "未标注",
) -> str:
    for scope in (above_text, page_full_text):
        match = rules.unit_explicit_re.search(scope or "")
        if match:
            unit = re.split(r"\s{2,}|币种|幣種|（注|\(注", match.group(1).strip())[0]
            unit = unit.strip(" ：:()（）")
            if unit:
                return unit
    if rules.unit_fallback_re is not None:
        for scope in (above_text, page_full_text):
            match = rules.unit_fallback_re.search(scope or "")
            if match:
                return match.group(1)
    return last_known_unit


def _has_new_section_title(above_text: str, rules: TableRuleSet) -> bool:
    for line in above_text.splitlines():
        line = line.strip()
        if not line or re.fullmatch(r"-?\s*\d+\s*-?", line):
            continue
        if any(pat.search(line) for pat in rules.new_section_patterns):
            return True
    return False


def _row_looks_like_header(row: Sequence[str], rules: TableRuleSet) -> bool:
    joined = " ".join(row)
    hits = sum(1 for kw in rules.header_hint_keywords if kw in joined)
    if hits >= 2:
        return True
    non_empty = [c for c in row if c.strip()]
    num_cells = sum(1 for c in non_empty if re.search(r"\d{3,}", c))
    return hits >= 1 and len(non_empty) >= 3 and num_cells == 0


def _contains_primary_guard(rows: Sequence[Sequence[str]], rules: TableRuleSet) -> bool:
    sample = " ".join(" ".join(r) for r in rows[:3])
    return any(kw in sample for kw in rules.primary_guard_keywords)


def can_inherit_header(
    prev_table: Optional[ParsedTable],
    curr_page_num: int,
    curr_table_index_on_page: int,
    curr_bbox: Tuple[float, float, float, float],
    page_height: float,
    above_text: str,
    curr_rows: Sequence[Sequence[str]],
    rules: TableRuleSet,
) -> bool:
    if prev_table is None or not prev_table.headers or not curr_rows:
        return False
    if curr_page_num != prev_table.page_num + 1 or curr_table_index_on_page != 0:
        return False
    if page_height > 0 and curr_bbox[1] > page_height * CONTINUATION_TOP_RATIO:
        return False
    if _has_new_section_title(above_text, rules):
        return False
    current_cols = max(len(r) for r in curr_rows)
    if abs(current_cols - len(prev_table.headers)) > 1:
        return False
    if _contains_primary_guard(curr_rows, rules) or _row_looks_like_header(curr_rows[0], rules):
        return False
    return True


def _extract_text_only_pages(pdf_path: Path) -> List[ParsedPage]:
    """安全降级解析器：仅调用 get_text('text')，彻底避开 PyMuPDF find_tables 原生崩溃。"""
    results: List[ParsedPage] = []
    doc = pymupdf.open(str(pdf_path))
    try:
        for idx in range(len(doc)):
            try:
                txt = doc[idx].get_text("text") or ""
            except Exception:
                txt = ""
            results.append(
                ParsedPage(
                    page_num=idx + 1,
                    raw_text=txt,
                    clean_text=txt.strip(),
                    tables=[],
                )
            )
    finally:
        doc.close()
    return results


def _apply_optional_worker_resource_policy() -> None:
    """按需应用解析子进程调度策略（由环境变量控制，默认不干预系统 CPU 调度，跨平台兼容 Linux/Docker）。"""
    import os

    if os.environ.get("ALPHALENS_PARSE_LOW_PRIORITY", "").strip().lower() not in (
        "1",
        "true",
        "yes",
    ):
        return
    try:
        if os.name == "nt":
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetCurrentProcess()
            kernel32.SetPriorityClass(handle, 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
            raw_mask = os.environ.get("ALPHALENS_PARSE_CPU_MASK", "").strip()
            if raw_mask:
                kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t(int(raw_mask, 0)))
        elif hasattr(os, "nice"):
            os.nice(10)
    except Exception:
        pass


def _worker_extract_pdf(
    pdf_path_str: str,
    doc_label: str,
    table_rules: Optional[TableRuleSet],
    max_table_pages: int,
    result_queue: "multiprocessing.Queue[Any]",
) -> None:
    _apply_optional_worker_resource_policy()
    try:
        pages = _extract_pdf_pages_inproc(
            Path(pdf_path_str),
            doc_label=doc_label,
            table_rules=table_rules,
            max_table_pages=max_table_pages,
        )
        result_queue.put(("ok", pages))
    except Exception as exc:
        result_queue.put(("err", f"{type(exc).__name__}: {exc}"))


def extract_pdf_pages(
    pdf_path: str | Path,
    doc_label: str = "",
    table_rules: Optional[TableRuleSet] = None,
    max_table_pages: int = 45,
    isolate_crash: bool = False,
) -> List[ParsedPage]:
    """解析任意 PDF 为带正文与保真 Markdown 表格的 ParsedPage 列表。

    当 isolate_crash=True 时，在独立子进程中执行表格解析：若遇到畸形 PDF 导致
    PyMuPDF 底层 C 代码段错误（Access Violation），主进程/FastAPI 服务绝不宕机，
    自动降级为纯文本全量解析。
    """
    path = Path(pdf_path)
    if not isolate_crash:
        return _extract_pdf_pages_inproc(
            path,
            doc_label=doc_label,
            table_rules=table_rules,
            max_table_pages=max_table_pages,
        )

    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(
        target=_worker_extract_pdf,
        args=(str(path), doc_label, table_rules, max_table_pages, q),
    )
    proc.start()
    deadline = time.monotonic() + 180.0
    try:
        while time.monotonic() < deadline:
            try:
                status, payload = q.get(timeout=0.3)
                proc.join(timeout=5)
                if status == "ok":
                    return payload
                break
            except queue_mod.Empty:
                if not proc.is_alive():
                    # 子进程已异常退出（例如 C 原生层段错误），不再苦等超时，立刻降级
                    try:
                        status, payload = q.get_nowait()
                        if status == "ok":
                            return payload
                    except queue_mod.Empty:
                        pass
                    break
    finally:
        was_killed = False
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive():
                was_killed = True
                proc.kill()
                proc.join(timeout=3)
        try:
            q.close()
            if was_killed:
                q.cancel_join_thread()
            else:
                q.join_thread()
        except Exception:
            try:
                q.cancel_join_thread()
            except Exception:
                pass

    # 子进程异常退出（如 PyMuPDF 原生段错误）或超时：降级为安全纯文本全量抽取
    return _extract_text_only_pages(path)


_NUMERIC_CELL_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)"
    r"(?:\s*(?:%|％|ms|s|MB|GB|KB|M|B|K|元|万元|亿元|件|台|个|项|次|倍))?(?![A-Za-z0-9_])"
)
_DATE_OR_PAGE_NOISE_RE = re.compile(
    r"(?:20\d{2}\s*[-/年]\s*\d{1,2}(?:\s*[-/月]\s*\d{1,2}\s*日?)?|"
    r"\b(?:Page|p\.?|第)\s*\d+\s*(?:of\s*\d+|/\s*\d+|页)?\b)",
    re.IGNORECASE,
)


def _line_has_columnar_numbers(line: str) -> bool:
    """判断单行是否具有至少两列视觉分隔（双空格/制表符）且含数值列，避免自然语言日期/引用误触发。"""
    cleaned = _DATE_OR_PAGE_NOISE_RE.sub(" ", line).strip()
    if not cleaned:
        return False
    # 必须存在至少两段由双空格或制表符分隔的列，且至少两列包含数值 token
    cols = [c.strip() for c in re.split(r"(?:\t|\s{2,})", cleaned) if c.strip()]
    if len(cols) < 2:
        return False
    num_cols = sum(1 for c in cols if _NUMERIC_CELL_TOKEN_RE.search(c))
    return num_cols >= 2


def _page_has_borderless_table_signal(
    page_full_text: str,
    text_blocks: Optional[Sequence[Tuple[float, float, float, float, str]]] = None,
) -> bool:
    """判断页面是否具有无框线数据表特征（按视觉多列分隔 + 连续 >=3 行含 >=2 个数值列）。"""
    lines_to_check: List[str] = []
    if page_full_text and page_full_text.strip():
        lines_to_check.extend(page_full_text.splitlines())

    # 若提供了带坐标的 text_blocks，将单行高度 block 内按列换行的单元格展平并按相近 y 坐标聚合视觉同行
    if text_blocks:
        grouped_rows: List[Tuple[float, List[Tuple[float, str]]]] = []
        for x0, y0, _x1, y1, txt in text_blocks:
            if not txt:
                continue
            # 单行高度块（多列同行被 PyMuPDF 用 \n 拼接在同一 block 内）展平为单行
            if (y1 - y0) <= 26.0:
                row_str = re.sub(r"\s*\n\s*", "  ", txt).strip()
            else:
                row_str = txt.splitlines()[0].strip()
            if not row_str or len(row_str) > 180:
                continue
            if (y1 - y0) <= 26.0:
                lines_to_check.append(row_str)
            placed = False
            for row_y, cells in grouped_rows:
                if abs(y0 - row_y) <= 5.0:
                    cells.append((x0, row_str))
                    placed = True
                    break
            if not placed:
                grouped_rows.append((y0, [(x0, row_str)]))
        for _ry, cells in grouped_rows:
            if len(cells) >= 2:
                cells.sort(key=lambda c: c[0])
                lines_to_check.append("  ".join(c[1] for c in cells))

    numeric_rows = 0
    seen_lines: set[str] = set()
    for raw_line in lines_to_check:
        line = raw_line.strip()
        if not line or len(line) > 180 or line in seen_lines:
            continue
        seen_lines.add(line)
        if _line_has_columnar_numbers(line):
            numeric_rows += 1
            if numeric_rows >= 3:
                return True
    return False


def _extract_pdf_pages_inproc(
    pdf_path: Path,
    doc_label: str = "",
    table_rules: Optional[TableRuleSet] = None,
    max_table_pages: int = 45,
) -> List[ParsedPage]:
    pdf_path = Path(pdf_path)
    rules = table_rules or TableRuleSet()
    results: List[ParsedPage] = []

    doc = pymupdf.open(str(pdf_path))
    last_table_of_prev_page: Optional[ParsedTable] = None
    last_known_unit = "未标注"
    prev_page_text = ""

    try:
        for page_index in range(len(doc)):
            page_num = page_index + 1
            page = doc[page_index]
            try:
                page_full_text = page.get_text("text") or ""
            except Exception:
                page_full_text = ""

            # 超长文档尾部附注页：全量高速文本入库，跳过昂贵表格矢量聚类
            if max_table_pages > 0 and page_num > max_table_pages:
                results.append(
                    ParsedPage(
                        page_num=page_num,
                        raw_text=page_full_text,
                        clean_text=page_full_text.strip(),
                        tables=[],
                    )
                )
                last_table_of_prev_page = None
                prev_page_text = page_full_text
                continue

            text_blocks: List[Tuple[float, float, float, float, str]] = []
            try:
                for block in page.get_text("blocks") or []:
                    if len(block) >= 7 and block[6] == 0 and str(block[4]).strip():
                        text_blocks.append(
                            (
                                float(block[0]),
                                float(block[1]),
                                float(block[2]),
                                float(block[3]),
                                str(block[4]).strip(),
                            )
                        )
            except Exception:
                pass
            text_blocks.sort(key=lambda item: (round(item[1], 1), round(item[0], 1)))

            found_tables = []
            try:
                drawings = page.get_drawings()
                if len(drawings) >= 4:
                    finder = page.find_tables(
                        vertical_strategy="lines", horizontal_strategy="lines"
                    )
                    found_tables = list(finder.tables) if finder else []
                has_borderless_sig = _page_has_borderless_table_signal(
                    page_full_text, text_blocks
                )
                # 自适应无框线抽表：前 8 页或 max_table_pages 内检测到多列数字表信号时回退默认策略
                if not found_tables and (page_num <= 8 or has_borderless_sig):
                    finder = page.find_tables()
                    found_tables = list(finder.tables) if finder else []
            except Exception:
                found_tables = []

            found_tables.sort(key=lambda t: (float(t.bbox[1]), float(t.bbox[0])))
            norm_corpus = _normalize_for_lookup(page_full_text + "\n" + prev_page_text)
            page_tables: List[ParsedTable] = []
            valid_bboxes: List[Tuple[float, float, float, float]] = []

            for table in found_tables:
                try:
                    matrix = _clean_raw_table_matrix(table.extract())
                except Exception:
                    continue
                if len(matrix) < MIN_TABLE_ROWS or max(len(r) for r in matrix) < MIN_TABLE_COLS:
                    continue

                bbox = (
                    float(table.bbox[0]),
                    float(table.bbox[1]),
                    float(table.bbox[2]),
                    float(table.bbox[3]),
                )
                above_text = _extract_text_above_bbox(text_blocks, bbox)
                inherited = can_inherit_header(
                    last_table_of_prev_page,
                    page_num,
                    len(page_tables),
                    bbox,
                    float(page.rect.height),
                    above_text,
                    matrix,
                    rules,
                )

                if inherited and last_table_of_prev_page is not None:
                    headers = list(last_table_of_prev_page.headers)
                    data_rows = matrix
                    base_name = last_table_of_prev_page.table_name.replace("（续表）", "")
                    table_name = f"{base_name}（续表）"
                    unit = last_table_of_prev_page.unit
                else:
                    headers, data_rows = matrix[0], matrix[1:]
                    table_name = _detect_table_name(above_text, headers, data_rows, rules)
                    unit = _detect_unit(above_text, page_full_text, rules, last_known_unit)
                    if unit != "未标注":
                        last_known_unit = unit

                cleaned_rows: List[List[str]] = []
                verified = 0
                cleared = 0
                for row in data_rows:
                    new_row: List[str] = []
                    for cell in row:
                        fixed = safe_fix_number(cell)
                        val, was_num, was_cleared = verify_number_cell_against_corpus(
                            fixed, norm_corpus
                        )
                        if was_cleared:
                            for cand in _alternate_decimal_candidates(cell):
                                alt_val, _, alt_cleared = verify_number_cell_against_corpus(
                                    cand, norm_corpus
                                )
                                if not alt_cleared and alt_val:
                                    val, was_cleared = alt_val, False
                                    break
                        verified += int(was_num)
                        cleared += int(was_cleared)
                        new_row.append(val)
                    cleaned_rows.append(new_row)

                parsed_table = ParsedTable(
                    doc_label=doc_label,
                    page_num=page_num,
                    table_index=len(page_tables),
                    table_name=table_name,
                    unit=unit,
                    bbox=bbox,
                    headers=headers,
                    rows=cleaned_rows,
                    inherited_header=inherited,
                    verified_num_cells=verified,
                    cleared_num_cells=cleared,
                )
                page_tables.append(parsed_table)
                valid_bboxes.append(bbox)

            clean_lines = [
                block[4]
                for block in text_blocks
                if not any(
                    _rect_overlap_ratio(block[:4], tb) >= BBOX_OVERLAP_THRESHOLD
                    for tb in valid_bboxes
                )
            ]
            clean_text = "\n".join(clean_lines).strip()
            if not clean_text and not page_tables and page_full_text.strip():
                clean_text = page_full_text.strip()

            results.append(
                ParsedPage(
                    page_num=page_num,
                    raw_text=page_full_text,
                    clean_text=clean_text,
                    tables=page_tables,
                )
            )
            last_table_of_prev_page = page_tables[-1] if page_tables else None
            prev_page_text = page_full_text
    finally:
        doc.close()

    return results
