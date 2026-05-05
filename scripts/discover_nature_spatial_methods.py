from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scrna_studio.method_library import nature_discovery_path


SEARCH_TERMS = [
    "spatial transcriptomics",
    "spatially resolved transcriptomics",
    "spatial omics",
    "spatial proteomics",
    "multiplexed imaging spatial omics",
    "single-cell spatial transcriptomics",
    "in situ sequencing transcriptomics",
    "MERFISH spatial transcriptomics",
    "seqFISH spatial transcriptomics",
    "Slide-seq spatial transcriptomics",
    "Stereo-seq spatial transcriptomics",
    "spatial multi-omics",
]

NATURE_JOURNAL_HINTS = (
    "nature",
    "nature methods",
    "nature biotechnology",
    "nature communications",
    "nature genetics",
    "nature cell biology",
    "nature biomedical engineering",
    "nature protocols",
    "nature reviews",
)

SPATIAL_HINTS = (
    "spatial",
    "transcriptomic",
    "transcriptomics",
    "proteomic",
    "proteomics",
    "multi-omic",
    "multiomic",
    "multiplex",
    "imaging",
    "merfish",
    "seqfish",
    "slide-seq",
    "stereo-seq",
    "visium",
    "xenium",
    "cosmx",
    "in situ",
)

STOP_WORDS = {
    "and",
    "the",
    "for",
    "with",
    "from",
    "into",
    "using",
    "through",
    "spatial",
    "spatially",
    "resolved",
    "transcriptomics",
    "transcriptomic",
    "proteomics",
    "single",
    "cell",
    "cells",
    "analysis",
    "atlas",
    "mapping",
    "maps",
    "method",
    "methods",
    "data",
    "high",
    "resolution",
    "multi",
    "omics",
    "human",
    "mouse",
    "tissue",
    "unlocking",
    "revealing",
    "reconstructing",
    "combining",
    "whole",
    "update",
    "era",
    "insights",
}

GITHUB_LINK_RE = re.compile(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
NOISE_REPO_HINTS = (
    "awesome",
    "arxiv",
    "paper-list",
    "papers",
    "daily",
    "newsletter",
    "mcp-server",
    "github.io",
    "cvpr",
    "reading-list",
    "resources",
)
METHOD_HINT_BLOCKLIST = {
    "GWAS",
    "Method of the Year",
    "Method of the Year 2024",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Discover Nature-family spatial omics papers and candidate GitHub repositories."
    )
    parser.add_argument("--max-records", type=int, default=24)
    parser.add_argument("--max-github-searches", type=int, default=8)
    parser.add_argument("--rows-per-query", type=int, default=8)
    parser.add_argument("--sleep", type=float, default=0.35)
    args = parser.parse_args()

    output_path = discover_nature_spatial_methods(
        max_records=args.max_records,
        max_github_searches=args.max_github_searches,
        rows_per_query=args.rows_per_query,
        sleep_seconds=args.sleep,
    )
    print(f"Discovered Nature spatial omics records -> {output_path}")


def discover_nature_spatial_methods(
    max_records: int = 24,
    max_github_searches: int = 8,
    rows_per_query: int = 8,
    sleep_seconds: float = 0.35,
) -> Path:
    output_path = nature_discovery_path()
    papers_by_doi: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    for term in SEARCH_TERMS:
        try:
            for item in fetch_crossref_records(term, rows_per_query):
                record = normalize_crossref_record(item, term)
                if not record or not is_relevant_nature_spatial_record(record):
                    continue
                papers_by_doi[record["doi"]] = merge_record(papers_by_doi.get(record["doi"]), record)
        except Exception as exc:
            errors.append(f"Crossref query failed for {term}: {exc}")
        time.sleep(sleep_seconds)

    records = sorted(
        papers_by_doi.values(),
        key=lambda item: (item.get("year") or 0, item.get("citation_count") or 0),
        reverse=True,
    )[:max_records]

    if not records and errors and output_path.exists():
        # When Crossref is unreachable, keep the previous cache instead of wiping it.
        try:
            previous = json.loads(output_path.read_text(encoding="utf-8"))
        except Exception:
            previous = None

        if isinstance(previous, dict) and previous.get("records"):
            meta = dict(previous.get("meta") or {})
            meta.update(
                {
                    "updated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                    "source": "Crossref Works API + GitHub REST Search API",
                    "query_terms": SEARCH_TERMS,
                    "errors": errors,
                    "github_searches_used": 0,
                    "stale": True,
                }
            )
            previous["meta"] = meta
            output_path.write_text(json.dumps(previous, ensure_ascii=False, indent=2), encoding="utf-8")
            return output_path

    github_searches = 0
    for record in records:
        candidates: list[dict[str, Any]] = []
        for link in extract_github_links(record.get("abstract", "")):
            repo = github_repo_from_url(link)
            if not repo:
                continue
            details = fetch_github_repo(repo)
            if details:
                details["match_source"] = "paper_abstract_link"
                candidates.append(details)
                time.sleep(sleep_seconds)

        if record.get("method_hint") and github_searches < max_github_searches:
            query = build_github_query(record)
            matches = search_github_repositories(query)
            for match in matches:
                match["match_source"] = "github_search"
            candidates.extend(matches)
            github_searches += 1
            time.sleep(sleep_seconds)

        record["github_query"] = build_github_query(record)
        record["github_matches"] = rank_unique_github_matches(record, candidates)[:3]
        record["confidence"] = classify_confidence(record)
        record["suggested_site_action"] = suggest_site_action(record)
        record.pop("abstract", None)

    payload = {
        "meta": {
            "updated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "source": "Crossref Works API + GitHub REST Search API",
            "query_terms": SEARCH_TERMS,
            "note": "这里只保存公开论文和仓库元数据，不会自动安装、导入或运行第三方代码。",
            "errors": errors,
            "github_searches_used": github_searches,
        },
        "records": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def fetch_crossref_records(term: str, rows_per_query: int) -> list[dict[str, Any]]:
    params = {
        "query.bibliographic": f'{term} "Nature"',
        "filter": "from-pub-date:2018-01-01,type:journal-article",
        "rows": str(rows_per_query),
        "select": "DOI,title,container-title,published-print,published-online,published,URL,abstract,is-referenced-by-count",
    }
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "scrna-studio-nature-discovery/1.0 (mailto:example@example.com)",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("message", {}).get("items", [])


def normalize_crossref_record(item: dict[str, Any], query_term: str) -> dict[str, Any] | None:
    title = first_text(item.get("title"))
    journal = first_text(item.get("container-title"))
    doi = str(item.get("DOI") or "").lower().strip()
    if not title or not journal or not doi:
        return None

    published = item.get("published-print") or item.get("published-online") or item.get("published") or {}
    date_parts = published.get("date-parts") or []
    year = date_parts[0][0] if date_parts and date_parts[0] else None
    abstract = clean_abstract(item.get("abstract") or "")

    return {
        "title": title,
        "journal": journal,
        "year": year,
        "doi": doi,
        "url": item.get("URL") or f"https://doi.org/{doi}",
        "citation_count": item.get("is-referenced-by-count") or 0,
        "query_term": query_term,
        "method_hint": infer_method_hint(title),
        "abstract": abstract,
    }


def is_relevant_nature_spatial_record(record: dict[str, Any]) -> bool:
    journal = str(record.get("journal", "")).lower()
    title_and_abstract = f"{record.get('title', '')} {record.get('abstract', '')}".lower()
    is_nature_family = any(hint in journal for hint in NATURE_JOURNAL_HINTS)
    is_spatial_omics = any(hint in title_and_abstract for hint in SPATIAL_HINTS)
    return is_nature_family and is_spatial_omics


def merge_record(existing: dict[str, Any] | None, incoming: dict[str, Any]) -> dict[str, Any]:
    if existing is None:
        return incoming
    terms = {existing.get("query_term"), incoming.get("query_term")}
    existing["query_term"] = " / ".join(sorted(term for term in terms if term))
    existing["citation_count"] = max(existing.get("citation_count") or 0, incoming.get("citation_count") or 0)
    return existing


def search_github_repositories(query: str) -> list[dict[str, Any]]:
    params = {
        "q": query,
        "sort": "stars",
        "order": "desc",
        "per_page": "5",
    }
    url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode(params)
    data = fetch_github_json(url)
    if not data:
        return []
    return [normalize_github_repo(item) for item in data.get("items", [])]


def fetch_github_repo(repo: str) -> dict[str, Any] | None:
    data = fetch_github_json(f"https://api.github.com/repos/{repo}")
    return normalize_github_repo(data) if data else None


def fetch_github_json(url: str) -> dict[str, Any] | None:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "scrna-studio-nature-discovery",
    }
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError:
        return None
    except Exception:
        return None


def normalize_github_repo(item: dict[str, Any] | None) -> dict[str, Any]:
    item = item or {}
    return {
        "full_name": item.get("full_name", ""),
        "html_url": item.get("html_url", ""),
        "description": item.get("description") or "",
        "language": item.get("language") or "",
        "stargazers_count": item.get("stargazers_count") or 0,
        "forks_count": item.get("forks_count") or 0,
        "updated_at": item.get("updated_at") or "",
        "pushed_at": item.get("pushed_at") or "",
        "license": (item.get("license") or {}).get("spdx_id") if item.get("license") else "",
    }


def build_github_query(record: dict[str, Any]) -> str:
    method_hint = record.get("method_hint")
    title_terms = extract_search_terms(record.get("title", ""))
    if method_hint:
        return f'{method_hint} in:name,description,readme'
    return f'{" ".join(title_terms[:5])} spatial transcriptomics in:name,description,readme'


def extract_search_terms(title: str) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", title.lower())
    return [word for word in words if word not in STOP_WORDS]


def infer_method_hint(title: str) -> str:
    start = re.match(r"^([A-Za-z][A-Za-z0-9-]{2,})\b", title)
    if start:
        token = start.group(1)
        has_internal_cap = any(ch.isupper() for ch in token[1:])
        if token not in METHOD_HINT_BLOCKLIST and token.lower() not in STOP_WORDS and (
            has_internal_cap or token.lower().startswith("st")
        ):
            return token

    for pattern in (
        r"\bwith\s+([A-Z][A-Za-z0-9-]{2,})\b",
        r"\busing\s+([A-Z][A-Za-z0-9-]{2,})\b",
        r"\bcalled\s+([A-Z][A-Za-z0-9-]{2,})\b",
        r"\bnamed\s+([A-Z][A-Za-z0-9-]{2,})\b",
    ):
        match = re.search(pattern, title)
        if match:
            candidate = match.group(1)
            return "" if candidate in METHOD_HINT_BLOCKLIST else candidate

    if ":" in title or "：" in title:
        left = re.split(r"[:：]", title, maxsplit=1)[0].strip()
        if 2 <= len(left) <= 44 and len(left.split()) <= 5:
            if left not in METHOD_HINT_BLOCKLIST and (
                any(ch.isupper() for ch in left) or "-" in left or left.endswith(("py", "R"))
            ):
                return left

    candidates = re.findall(r"\b[A-Z][A-Za-z0-9-]{2,}\b", title)
    blocked = {"Nature", "RNA", "DNA", "Cell", "Cells", "Whole", "Unlocking", "Revealing"}
    for candidate in candidates:
        has_internal_cap = any(ch.isupper() for ch in candidate[1:])
        has_digit = any(ch.isdigit() for ch in candidate)
        if (
            candidate not in blocked
            and candidate not in METHOD_HINT_BLOCKLIST
            and candidate.lower() not in STOP_WORDS
            and (has_internal_cap or has_digit)
        ):
            return candidate
    return ""


def rank_unique_github_matches(record: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for candidate in candidates:
        name = candidate.get("full_name")
        if not name or name in seen:
            continue
        seen.add(name)
        candidate["match_score"] = score_github_match(record, candidate)
        if is_noise_repo(candidate) and candidate.get("match_source") != "paper_abstract_link":
            continue
        if candidate.get("match_source") != "paper_abstract_link" and candidate["match_score"] < 22:
            continue
        unique.append(candidate)
    return sorted(unique, key=lambda item: item.get("match_score", 0), reverse=True)


def score_github_match(record: dict[str, Any], candidate: dict[str, Any]) -> float:
    method_hint = str(record.get("method_hint") or "").lower()
    full_name = str(candidate.get("full_name", "")).lower()
    description = str(candidate.get("description", "")).lower()
    searchable = f"{full_name} {description}"
    score = 0.0
    if candidate.get("match_source") == "paper_abstract_link":
        score += 80
    if method_hint and method_hint in full_name:
        score += 70
    elif method_hint and method_hint in description:
        score += 38
    for term in extract_search_terms(record.get("title", ""))[:8]:
        if term in searchable:
            score += 5
    score += min(float(candidate.get("stargazers_count") or 0), 500.0) / 50.0
    return score


def is_noise_repo(candidate: dict[str, Any]) -> bool:
    text = f"{candidate.get('full_name', '')} {candidate.get('description', '')}".lower()
    return any(hint in text for hint in NOISE_REPO_HINTS)


def classify_confidence(record: dict[str, Any]) -> str:
    matches = record.get("github_matches") or []
    if not matches:
        return "paper_only"
    best = matches[0]
    if best.get("match_source") == "paper_abstract_link" or best.get("match_score", 0) >= 55:
        return "high"
    if best.get("match_score", 0) >= 18:
        return "medium"
    return "low"


def suggest_site_action(record: dict[str, Any]) -> str:
    confidence = record.get("confidence")
    if confidence == "high":
        return "优先人工复核：很可能是论文对应代码，适合作为下一批接入候选。"
    if confidence == "medium":
        return "先放入追踪池：仓库相关性不错，但接入前需要核对论文和许可证。"
    if confidence == "low":
        return "只作为线索：可能有帮助，但暂时不要自动接入分析流程。"
    return "论文已发现，但暂未找到可靠 GitHub 仓库；适合继续追踪补全。"


def extract_github_links(text: str) -> list[str]:
    return sorted(set(GITHUB_LINK_RE.findall(text or "")))


def github_repo_from_url(url: str) -> str:
    match = re.search(r"github\.com/([^/]+)/([^/#?]+)", url)
    if not match:
        return ""
    return f"{match.group(1)}/{match.group(2).removesuffix('.git')}"


def first_text(value: Any) -> str:
    if isinstance(value, list):
        return str(value[0]).strip() if value else ""
    return str(value or "").strip()


def clean_abstract(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", value or "")
    return re.sub(r"\s+", " ", unescape(text)).strip()


if __name__ == "__main__":
    main()
