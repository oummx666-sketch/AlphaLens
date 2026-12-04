# -*- coding: utf-8 -*-
"""金融财报元数据动态识别（零固定公司集合限制，支持任意 A 股及多期报告）。"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.ingestion.models import ParsedPage, TableRuleSet

# 仅作常见股票代码简称友好映射与测试对照，不在任何地方限制只允许这些公司入库
KNOWN_SHORT_NAMES: Dict[str, str] = {
    "600519": "贵州茅台",
    "000858": "五粮液",
    "000568": "泸州老窖",
    "002594": "比亚迪",
    "300750": "宁德时代",
    "601012": "隆基绿能",
    "600036": "招商银行",
    "601398": "工商银行",
    "000001": "平安银行",
    "600030": "中信证券",
    "300059": "东方财富",
    "601318": "中国平安",
    "000333": "美的集团",
    "000651": "格力电器",
    "002415": "海康威视",
    "600276": "恒瑞医药",
    "300760": "迈瑞医疗",
    "600887": "伊利股份",
    "002304": "洋河股份",
    "000002": "万科A",
}

FINANCE_TABLE_RULES = TableRuleSet(
    table_type_rules=[
        (
            "主要会计数据和财务指标",
            (
                "主要会计数据",
                "主要财务数据",
                "主要财务指标",
                "主要會計數據",
                "主要財務數據",
                "主要財務指標",
                "会计数据和财务指标",
                "會計數據和財務指標",
            ),
        ),
        ("非经常性损益项目和金额", ("非经常性损益", "非經常性損益")),
        (
            "前十名无限售条件股东持股情况",
            ("无限售条件股东", "無限售條件股東", "流通股股东", "流通股股東"),
        ),
        (
            "前十名股东持股情况",
            (
                "前十名股东",
                "前十名股東",
                "前10名股东",
                "前10名股東",
                "股东名称",
                "股東名稱",
                "持股比例",
                "普通股股东",
                "普通股股東",
            ),
        ),
        ("合并资产负债表", ("合并资产负债表", "合併資產負債表", "资产负债表", "資產負債表")),
        ("合并利润表", ("合并利润表", "合併利潤表", "利润表", "利潤表", "损益表", "損益表")),
        ("合并现金流量表", ("合并现金流量表", "合併現金流量表", "现金流量表", "現金流量表")),
    ],
    new_section_patterns=[
        re.compile(r"^[一二三四五六七八九十]+[、.．]\s*\S+"),
        re.compile(r"^[（(][一二三四五六七八九十\d]+[）)]\s*\S+"),
        re.compile(r"^\d+[\.、]\s*[\u4e00-\u9fff]{2,}"),
        re.compile(
            r"(主要会计数据|主要會計數據|非经常性损益|非經常性損益|股东信息|股東信息|"
            r"前十名股东|前十名股東|前10名股东|前10名股東|合并资产负债表|合併資產負債表|"
            r"合并利润表|合併利潤表|合并现金流量表|合併現金流量表|财务报表|財務報表|母公司)"
        ),
    ],
    primary_guard_keywords=(
        "资产", "负债", "所有者权益", "股东权益", "经营活动", "投资活动", "筹资活动",
        "项目", "营业总收入", "现金流量", "資產", "負債", "所有者權益", "股東權益",
        "經營活動", "投資活動", "籌資活動", "項目", "營業總收入", "現金流量",
    ),
    header_hint_keywords=(
        "项目", "項目", "指标", "指標", "本报告期", "本報告期", "年初至报告期末",
        "年初至報告期末", "股东名称", "股東名稱", "持股数量", "持股數量", "持股比例",
        "股份性质", "股份性質", "股东性质", "股東性質", "报告期末", "報告期末", "上年度末",
        "增减变动", "增減變動", "金额", "金額", "说明", "說明", "附注", "附註",
    ),
    unit_explicit_re=re.compile(r"(?:单位|單位)\s*[：:]\s*([^\n\r。；;]{1,28})"),
    unit_fallback_re=re.compile(
        r"(人民币百万元|人民幣百萬元|人民币万元|人民幣萬元|人民币千元|人民幣千元|"
        r"人民币亿元|人民幣億元|人民币元|人民幣元|百万元|百萬元|万元|萬元|千元|亿元|億元)"
    ),
)

_STOCK_CODE_PATTERNS = [
    re.compile(r"(?:证券代码|股票代码|股份代號|证券代号)\s*[：:]\s*(\d{6})"),
    re.compile(r"(?<!\d)([036]\d{5}|8\d{5}|4\d{5})(?!\d)"),
]

_PERIOD_PATTERNS = [
    (re.compile(r"(20\d{2})\s*年\s*(?:第三季度报告|三季报|第三季度報告)"), "Q3", "Q3"),
    (re.compile(r"(20\d{2})\s*年\s*(?:半年度报告|中报|半年報|中期報告)"), "H1", "H1"),
    (re.compile(r"(20\d{2})\s*年\s*(?:第一季度报告|一季报|第一季度報告)"), "Q1", "Q1"),
    (re.compile(r"(20\d{2})\s*年\s*(?:年度报告|年报|年度報告)"), "A", "A"),
]


def _extract_stock_code(file_name: str, head_text: str) -> str:
    # 优先从正文「证券代码：XXXXXX」提取，其次从文件名提取合法 A 股前缀代码
    for pat in _STOCK_CODE_PATTERNS:
        m = pat.search(head_text)
        if m:
            return m.group(1)
    m_fn = re.search(r"(?<!\d)([036]\d{5}|8\d{5})(?!\d)", file_name)
    return m_fn.group(1) if m_fn else ""


def _extract_company_name(file_name: str, head_text: str, stock_code: str) -> str:
    if stock_code in KNOWN_SHORT_NAMES:
        return KNOWN_SHORT_NAMES[stock_code]

    # 1. 优先从财报正文的「证券简称：XXX」提取（清理 A/H 双重简称）
    m_abbr = re.search(
        r"(?:证券简称|股票简称|公司简称|股份簡稱)\s*[：:]\s*([^\s\n，。,；;]{2,16})",
        head_text,
    )
    if m_abbr:
        cand = re.split(r"[、/／]", m_abbr.group(1).strip())[0].replace(" ", "")
        if cand and "代码" not in cand:
            return cand

    # 2. 匹配标题「XXX股份有限公司2025年年度报告 / 2026年第三季度报告」
    m_title = re.search(
        r"([\u4e00-\u9fffA-Za-z（）()]{2,28}(?:股份有限公司|有限责任公司|集团股份有限公司|银行股份有限公司))\s*20\d{2}\s*年",
        head_text,
    )
    if m_title:
        full_name = m_title.group(1).strip()
        short = re.sub(r"(?:集团)?股份有限公司$|有限责任公司$", "", full_name).strip()
        return short or full_name

    # 3. 兜底从文件名提取
    stem = Path(file_name).stem
    cleaned = re.sub(r"[_\-]?\d{4}-\d{2}-\d{2}$", "", stem)
    cleaned = re.sub(r"^(\d{6})[_\-]?", "", cleaned).strip("_- ")
    return cleaned or stock_code or stem


def _extract_period_and_type(file_name: str, head_text: str) -> tuple[str, str]:
    combined = f"{file_name}\n{head_text}"
    for pat, suffix, rtype in _PERIOD_PATTERNS:
        m = pat.search(combined)
        if m:
            year = m.group(1)
            return f"{year}{suffix}", rtype

    # 若文件名包含公布日期如 000001_2026-03-21.pdf 而未匹配标题，从正文年份尝试推断
    m_year = re.search(r"(20\d{2})\s*年度", combined)
    if m_year:
        return f"{m_year.group(1)}A", "A"

    m_date = re.search(r"(20\d{2})-(\d{2})-\d{2}", file_name)
    if m_date:
        year = int(m_date.group(1))
        month = int(m_date.group(2))
        if month in (1, 2, 3, 4):
            return f"{year - 1}A", "A"
        if month in (7, 8):
            return f"{year}H1", "H1"
        if month in (10, 11):
            return f"{year}Q3", "Q3"
    return "UNKNOWN", "UNKNOWN"


def extract_finance_metadata(pdf_path: Path, pages: List[ParsedPage]) -> Dict[str, Any]:
    """从任意财报 PDF 的文件名与前两页正文动态抽取股票代码、公司名称、报告期。"""
    head_text = "\n".join(p.raw_text for p in pages[:3])
    stock_code = _extract_stock_code(pdf_path.name, head_text)
    company_name = _extract_company_name(pdf_path.name, head_text, stock_code)
    period, report_type = _extract_period_and_type(pdf_path.name, head_text)

    # 尝试从首页提取公告日期
    m_date = re.search(r"(20\d{2}-\d{2}-\d{2})", pdf_path.name)
    ann_date = m_date.group(1) if m_date else ""

    return {
        "stock_code": stock_code,
        "company_name": company_name,
        "period": period,
        "report_type": report_type,
        "announcement_date": ann_date,
        "doc_label": f"{company_name}({stock_code}) {period}".strip(),
    }
