# -*- coding: utf-8 -*-
"""公开合法 arXiv API 论文抓取器（支持按 arXiv ID 列表或关键词检索下载公开 PDF）。"""
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import httpx

_ARXIV_API_URL = "https://export.arxiv.org/api/query"
_ARXIV_PDF_URL = "https://arxiv.org/pdf/{arxiv_id}.pdf"
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_USER_AGENT = "AlphaLens-PapersFetcher/1.0 (https://github.com/oummx666-sketch/AlphaLens; academic-research)"


@dataclass
class PaperFetchResult:
    arxiv_id: str
    title: str
    status: str  # 'downloaded' | 'exists' | 'failed'
    file_path: str = ""
    message: str = ""


def _is_valid_pdf_file(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size <= 2048:
            return False
        with open(path, "rb") as f:
            return f.read(4) == b"%PDF"
    except OSError:
        return False


def _sanitize_slug(title: str, max_len: int = 48) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "_", (title or "").strip())
    cleaned = cleaned.strip("_")
    return cleaned[:max_len].strip("_") or "paper"


def _normalize_arxiv_id(raw: str) -> str:
    s = (raw or "").strip()
    s = re.sub(r"^arXiv\s*:\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^https?://arxiv\.org/(?:abs|pdf)/", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\.pdf$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"v\d+$", "", s)
    return s.strip()


def _parse_atom_entries(xml_text: str) -> List[Dict[str, str]]:
    root = ET.fromstring(xml_text)
    items: List[Dict[str, str]] = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
        aid = _normalize_arxiv_id(raw_id)
        title = re.sub(
            r"\s+",
            " ",
            (entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").strip(),
        )
        if aid:
            items.append({"arxiv_id": aid, "title": title})
    return items


def fetch_arxiv_papers(
    *,
    arxiv_ids: Optional[Sequence[str]] = None,
    query: Optional[str] = None,
    max_results: int = 8,
    output_dir: str | Path = "data/papers",
    delay_seconds: float = 1.0,
    timeout: float = 60.0,
    http_client: Optional[httpx.Client] = None,
) -> List[PaperFetchResult]:
    """从公开 arXiv API 获取元信息并下载 PDF 到本地目录（幂等跳过已存在合法 PDF）。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    owns_client = http_client is None
    client = http_client or httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": _USER_AGENT},
    )

    results: List[PaperFetchResult] = []
    try:
        targets: List[Dict[str, str]] = []
        if arxiv_ids:
            norm_ids = [_normalize_arxiv_id(x) for x in arxiv_ids if _normalize_arxiv_id(x)]
            if norm_ids:
                meta_map: Dict[str, str] = {}
                try:
                    resp = client.get(
                        _ARXIV_API_URL,
                        params={"id_list": ",".join(norm_ids), "max_results": len(norm_ids)},
                    )
                    if resp.status_code == 200:
                        for item in _parse_atom_entries(resp.text):
                            meta_map[item["arxiv_id"]] = item["title"]
                except Exception:
                    pass
                for aid in norm_ids:
                    targets.append({"arxiv_id": aid, "title": meta_map.get(aid, "")})
        elif query:
            resp = client.get(
                _ARXIV_API_URL,
                params={
                    "search_query": f"all:{query}",
                    "start": 0,
                    "max_results": max(1, min(int(max_results), 30)),
                    "sortBy": "relevance",
                    "sortOrder": "descending",
                },
            )
            resp.raise_for_status()
            targets = _parse_atom_entries(resp.text)
        else:
            raise ValueError("必须提供 arxiv_ids 或 query 之一")

        for idx, item in enumerate(targets):
            aid = item["arxiv_id"]
            title = item.get("title") or aid
            slug = _sanitize_slug(title)
            dest = out_dir / f"{aid}_{slug}.pdf"

            # 若目录中已有同 arXiv ID 的合法 PDF（>2KB 且具备 %PDF 魔数），直接幂等跳过
            existing_matches = sorted(out_dir.glob(f"{aid}*.pdf"))
            existing_valid = next(
                (p for p in existing_matches if _is_valid_pdf_file(p)), None
            )
            if existing_valid is not None:
                results.append(
                    PaperFetchResult(
                        arxiv_id=aid,
                        title=title,
                        status="exists",
                        file_path=str(existing_valid),
                        message="本地已存在，跳过下载",
                    )
                )
                continue

            if idx > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)

            pdf_url = _ARXIV_PDF_URL.format(arxiv_id=aid)
            try:
                r_pdf = client.get(pdf_url)
                if r_pdf.status_code != 200:
                    results.append(
                        PaperFetchResult(
                            arxiv_id=aid,
                            title=title,
                            status="failed",
                            message=f"HTTP {r_pdf.status_code}",
                        )
                    )
                    continue
                content = r_pdf.content
                if not content.startswith(b"%PDF") or len(content) < 2048:
                    results.append(
                        PaperFetchResult(
                            arxiv_id=aid,
                            title=title,
                            status="failed",
                            message="返回内容非合法 PDF 文件",
                        )
                    )
                    continue
                dest.write_bytes(content)
                results.append(
                    PaperFetchResult(
                        arxiv_id=aid,
                        title=title,
                        status="downloaded",
                        file_path=str(dest),
                        message=f"{len(content) // 1024} KB",
                    )
                )
            except Exception as exc:
                results.append(
                    PaperFetchResult(
                        arxiv_id=aid,
                        title=title,
                        status="failed",
                        message=f"{type(exc).__name__}: {exc}",
                    )
                )
    finally:
        if owns_client:
            client.close()
    return results
