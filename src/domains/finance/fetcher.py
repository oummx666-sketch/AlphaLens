# -*- coding: utf-8 -*-
"""巨潮公告多期财报 PDF 下载器（支持任意股票代码列表、多年份、断点续传）。"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional, Sequence

import httpx


@dataclass
class FetchResult:
    stock_code: str
    report_type: str
    year: int
    status: str  # 'downloaded' | 'exists' | 'not_found' | 'error'
    file_path: Optional[str] = None
    message: str = ""


def _build_date_windows(year: int, report_type: str) -> List[tuple[str, str]]:
    """根据报告期类型生成公告发布检索窗口（按 <=120 天切分，避免巨潮接口超时）。"""
    if report_type == "A":
        # 年报通常在次年 1~4 月披露
        return [(f"{year + 1}0101", f"{year + 1}0430")]
    if report_type == "Q3":
        return [(f"{year}1001", f"{year}1115")]
    if report_type == "H1":
        return [(f"{year}0715", f"{year}0905")]
    if report_type == "Q1":
        return [(f"{year}0401", f"{year}0505")]
    return [(f"{year}0101", f"{year}1231")]


def _match_report_title(title: str, year: int, report_type: str) -> bool:
    t = title or ""
    # 排除摘要、更正、英文版、H股、取消等非正文版本
    if any(bad in t for bad in ("摘要", "英文", "H股", "更正", "补充", "取消", "提示性", "关于")):
        return False
    if str(year) not in t:
        return False
    if report_type == "A":
        return "年度报告" in t or "年报" in t
    if report_type == "Q3":
        return "第三季度报告" in t or "三季报" in t
    if report_type == "H1":
        return "半年度报告" in t or "中报" in t
    if report_type == "Q1":
        return "第一季度报告" in t or "一季报" in t
    return False


def fetch_cninfo_reports(
    stock_codes: Sequence[str],
    *,
    years: Sequence[int],
    report_types: Sequence[str] = ("A", "Q3"),
    output_dir: str | Path,
    sleep_seconds: float = 0.8,
) -> List[FetchResult]:
    """通过 akshare 巨潮公告接口批量下载指定公司多期定期报告 PDF，已存在自动跳过。"""
    try:
        import akshare as ak
    except ImportError as exc:
        raise RuntimeError("未安装 akshare，请执行 pip install akshare 后重试。") from exc

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: List[FetchResult] = []

    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        for code in stock_codes:
            code = str(code).strip()
            for year in years:
                for rtype in report_types:
                    suffix = "_annual" if rtype == "A" else f"_{rtype.lower()}"
                    existing = list(out_dir.glob(f"{code}_*{suffix}.pdf"))
                    if existing:
                        results.append(
                            FetchResult(
                                stock_code=code,
                                report_type=rtype,
                                year=year,
                                status="exists",
                                file_path=str(existing[0]),
                            )
                        )
                        continue

                    found_row = None
                    try:
                        for start_d, end_d in _build_date_windows(year, rtype):
                            df = ak.stock_zh_a_disclosure_report_cninfo(
                                symbol=code,
                                market="沪深京",
                                category="年报" if rtype == "A" else "三季报",
                                start_date=start_d,
                                end_date=end_d,
                            )
                            if df is None or df.empty:
                                continue
                            for _, row in df.iterrows():
                                title = str(row.get("公告标题", ""))
                                if _match_report_title(title, year, rtype):
                                    found_row = row
                                    break
                            if found_row is not None:
                                break
                    except Exception as exc:
                        results.append(
                            FetchResult(
                                stock_code=code,
                                report_type=rtype,
                                year=year,
                                status="error",
                                message=f"查询公告失败: {exc}",
                            )
                        )
                        continue

                    if found_row is None:
                        results.append(
                            FetchResult(
                                stock_code=code,
                                report_type=rtype,
                                year=year,
                                status="not_found",
                                message="窗口内未匹配到正文报告",
                            )
                        )
                        continue

                    ann_url = str(found_row.get("公告链接", "")).strip()
                    ann_date = str(found_row.get("公告时间", f"{year}-10-30"))[:10]
                    # 巨潮详情页链接换取 PDF 直链
                    m_id = re.search(r"announcementId=(\d+)", ann_url)
                    pdf_url = ""
                    if m_id:
                        pdf_url = (
                            f"http://static.cninfo.com.cn/finalpage/{ann_date}/{m_id.group(1)}.PDF"
                        )
                    elif ann_url.lower().endswith(".pdf"):
                        pdf_url = ann_url

                    if not pdf_url:
                        results.append(
                            FetchResult(
                                stock_code=code,
                                report_type=rtype,
                                year=year,
                                status="error",
                                message=f"无法解析 PDF 链接: {ann_url}",
                            )
                        )
                        continue

                    dest = out_dir / f"{code}_{ann_date}{suffix}.pdf"
                    try:
                        resp = client.get(pdf_url)
                        resp.raise_for_status()
                        if not resp.content.startswith(b"%PDF"):
                            raise ValueError("响应不是合法 PDF 文件")
                        dest.write_bytes(resp.content)
                        results.append(
                            FetchResult(
                                stock_code=code,
                                report_type=rtype,
                                year=year,
                                status="downloaded",
                                file_path=str(dest),
                            )
                        )
                    except Exception as exc:
                        results.append(
                            FetchResult(
                                stock_code=code,
                                report_type=rtype,
                                year=year,
                                status="error",
                                message=f"下载失败: {exc}",
                            )
                        )
                    time.sleep(sleep_seconds)
    return results
