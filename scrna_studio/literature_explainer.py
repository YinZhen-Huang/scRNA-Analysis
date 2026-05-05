from __future__ import annotations

import csv
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .jobs import JobStore


EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
MAX_QUERIES = 8
MAX_RESULTS_PER_QUERY = 5
REQUEST_TIMEOUT_SECONDS = 12


@dataclass(frozen=True)
class LiteratureHit:
    query: str
    title: str
    journal: str
    year: str
    authors: str
    doi: str
    pmid: str
    url: str
    cited_by: int
    source: str
    matched_terms: str


def attach_literature_interpretation(
    job_store: JobStore,
    job_id: str,
    summary: dict[str, Any],
    artifacts: list[dict[str, str]],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    artifacts_dir = job_store.artifacts_dir(job_id)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    evidence = collect_result_evidence(summary, artifacts_dir)
    query_plan = build_literature_queries(evidence)
    hits, status = search_literature(query_plan, evidence)
    hypotheses = build_mechanism_hypotheses(evidence, hits)

    sources_path = artifacts_dir / "literature_sources.csv"
    write_literature_sources(sources_path, hits)

    report_path = artifacts_dir / "literature_interpretation.md"
    report_path.write_text(
        render_literature_report(job_id, summary, evidence, query_plan, hits, hypotheses, status),
        encoding="utf-8",
    )

    summary["literature_interpretation"] = {
        "enabled": True,
        "status": status,
        "queries": query_plan,
        "sources_found": len(hits),
        "hypotheses": hypotheses,
        "report": "literature_interpretation.md",
        "sources_table": "literature_sources.csv",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    (artifacts_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    artifacts.extend(
        [
            {
                "label": "文献机制解释报告",
                "filename": "literature_interpretation.md",
                "kind": "download",
                "description": "根据本次 marker、细胞类型、差异蛋白或形态学结果自动检索公开文献后生成的中文解释报告。",
            },
            {
                "label": "文献来源表",
                "filename": "literature_sources.csv",
                "kind": "download",
                "description": "自动检索到的 Europe PMC / PubMed 文献元数据和链接，便于人工复核。",
            },
        ]
    )
    return summary, artifacts


def collect_result_evidence(summary: dict[str, Any], artifacts_dir: Path) -> dict[str, Any]:
    analysis_type = str(summary.get("analysis_type") or "agent")
    evidence: dict[str, Any] = {
        "analysis_type": analysis_type,
        "species": clean_term(summary.get("species_label") or summary.get("species") or ""),
        "tissue": clean_term(summary.get("tissue_context") or ""),
        "cell_types": [],
        "markers": [],
        "proteins": [],
        "image_identities": [],
        "themes": [],
    }

    cluster_annotations = read_csv_if_exists(artifacts_dir / "cluster_annotations.csv")
    if not cluster_annotations.empty:
        for column in ("final_label", "marker_consensus_label", "celltypist_label", "public_marker_label"):
            evidence["cell_types"].extend(extract_clean_values(cluster_annotations, column, limit=8))

    markers = read_csv_if_exists(artifacts_dir / "markers_top10.csv")
    if not markers.empty:
        evidence["markers"].extend(extract_clean_values(markers, "names", limit=18))

    differential = read_csv_if_exists(artifacts_dir / "differential_proteins.csv")
    if not differential.empty:
        if "q_value" in differential.columns:
            differential = differential.sort_values("q_value", ascending=True)
        evidence["proteins"].extend(extract_clean_values(differential, "protein", limit=18))

    protein_proxy = read_csv_if_exists(artifacts_dir / "protein_dynamics_proxy.csv")
    if not protein_proxy.empty:
        evidence["proteins"].extend(extract_clean_values(protein_proxy, "protein", limit=12))

    image_annotations = read_csv_if_exists(artifacts_dir / "image_cluster_annotations.csv")
    if not image_annotations.empty:
        for column in ("candidate_cell_identity", "dominant_marker_signature", "morphology_annotation"):
            evidence["image_identities"].extend(extract_clean_values(image_annotations, column, limit=8))

    evidence["cell_types"] = unique_keep_order(evidence["cell_types"])[:8]
    evidence["markers"] = unique_keep_order(evidence["markers"])[:18]
    evidence["proteins"] = unique_keep_order(evidence["proteins"])[:18]
    evidence["image_identities"] = unique_keep_order(evidence["image_identities"])[:10]
    evidence["themes"] = infer_themes(evidence)
    return evidence


def build_literature_queries(evidence: dict[str, Any]) -> list[str]:
    tissue = suffix_context(evidence.get("tissue", ""))
    species = suffix_context(evidence.get("species", ""))
    analysis_type = evidence.get("analysis_type", "")
    queries: list[str] = []

    if analysis_type == "proteomics":
        for protein in evidence.get("proteins", [])[:5]:
            queries.append(f'{protein} proteomics differential abundance{tissue}{species} sort_date:y')
        queries.append(f'protein turnover dynamics mass spectrometry{tissue}{species} sort_date:y')
    elif analysis_type == "imaging":
        for identity in evidence.get("image_identities", [])[:5]:
            queries.append(f'"{identity}" multiplex fluorescence imaging morphology{tissue}{species} sort_date:y')
        queries.append(f'cell morphology clustering multiplex immunofluorescence{tissue}{species} sort_date:y')
    else:
        for cell_type in evidence.get("cell_types", [])[:4]:
            marker_context = " ".join(evidence.get("markers", [])[:4])
            queries.append(f'"{cell_type}" single cell RNA-seq {marker_context}{tissue}{species} sort_date:y')
        if evidence.get("markers"):
            queries.append(f'{" ".join(evidence["markers"][:6])} marker single cell transcriptomics{tissue}{species} sort_date:y')
        queries.append(f'spatial transcriptomics cell annotation marker{tissue}{species} sort_date:y')
        queries.append(f'RNA dynamics pseudotime single cell{tissue}{species} sort_date:y')

    for theme in evidence.get("themes", [])[:4]:
        queries.append(f'{theme} single cell proteomics imaging mechanism{tissue}{species} sort_date:y')

    clean_queries = []
    for query in queries:
        normalized = re.sub(r"\s+", " ", query).strip()
        if normalized and normalized not in clean_queries:
            clean_queries.append(normalized)
    return clean_queries[:MAX_QUERIES]


def search_literature(queries: list[str], evidence: dict[str, Any]) -> tuple[list[LiteratureHit], str]:
    if not queries:
        return [], "没有足够的结果关键词，已跳过在线文献检索。"

    hits: list[LiteratureHit] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=min(4, len(queries))) as executor:
        future_map = {executor.submit(search_europe_pmc, query, evidence): query for query in queries}
        for future in as_completed(future_map):
            query = future_map[future]
            try:
                hits.extend(future.result())
            except Exception as exc:
                errors.append(f"{query}: {exc}")

    hits = dedupe_hits(hits)
    hits = sorted(hits, key=score_hit, reverse=True)[:20]
    if hits:
        return hits, "已完成 Europe PMC 在线检索，报告中的解释为候选机制，需要人工复核。"
    if errors:
        return [], "文献检索未成功，可能是网络/API 暂时不可用；核心分析结果不受影响。"
    return [], "没有检索到足够相关的文献；建议补充 tissue、疾病背景或更明确的研究问题后重跑。"


def search_europe_pmc(query: str, evidence: dict[str, Any]) -> list[LiteratureHit]:
    params = {
        "query": query,
        "format": "json",
        "resultType": "core",
        "pageSize": str(MAX_RESULTS_PER_QUERY),
    }
    url = f"{EUROPE_PMC_SEARCH_URL}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "omics-agent-literature-explainer/0.1"},
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        payload = json.loads(response.read().decode("utf-8"))

    results = payload.get("resultList", {}).get("result", [])
    terms = evidence_terms(evidence)
    hits: list[LiteratureHit] = []
    for item in results:
        title = clean_text(item.get("title", ""))
        if not title:
            continue
        pmid = str(item.get("pmid") or item.get("id") or "")
        doi = str(item.get("doi") or "")
        article_url = build_article_url(pmid, doi)
        matched = match_terms(title + " " + clean_text(item.get("abstractText", "")), terms)
        hits.append(
            LiteratureHit(
                query=query,
                title=title,
                journal=clean_text(item.get("journalTitle", "")),
                year=str(item.get("pubYear") or ""),
                authors=clean_text(item.get("authorString", "")),
                doi=doi,
                pmid=pmid,
                url=article_url,
                cited_by=safe_int(item.get("citedByCount")),
                source=str(item.get("source") or ""),
                matched_terms=", ".join(matched[:8]),
            )
        )
    return hits


def build_mechanism_hypotheses(evidence: dict[str, Any], hits: list[LiteratureHit]) -> list[dict[str, str]]:
    themes = infer_themes_from_hits(evidence, hits)
    hypotheses: list[dict[str, str]] = []
    templates = {
        "immune activation": "结果里出现免疫细胞/免疫 marker 时，可能提示样本中存在炎症、抗原呈递或细胞毒性反应增强。",
        "cell cycle proliferation": "如果 MKI67、TOP2A、UBE2C 等增殖相关信号靠前，可能说明某些 cluster 处在增殖或快速更新状态。",
        "stress response": "FOS、JUN、ATF3、HSP 家族或即时早期基因升高时，需要警惕组织处理、消化、缺氧或刺激反应带来的应激成分。",
        "ECM remodeling": "COL、MMP、SPARC、FN1 等基质相关信号出现时，可能指向纤维化、组织重塑、肿瘤基质或损伤修复过程。",
        "mitochondrial metabolism": "线粒体、氧化磷酸化或能量代谢相关信号突出时，可能反映代谢状态差异，也可能混有细胞质量/应激影响。",
        "spatial niche": "如果数据带有空间坐标或空间算法输出，细胞类型共定位和邻域富集更适合解释为空间微环境线索，而不是单个 marker 的孤立结论。",
        "protein turnover": "蛋白质组中高波动或时间趋势蛋白可能代表降解、翻译、应激伴侣或蛋白稳态变化，但需要时间点或脉冲实验进一步确认。",
        "morphology phenotype": "形态学 cluster 只能作为表型候选，最好和 marker 通道、RNA/蛋白结果或人工阅片一起验证。",
    }
    for theme in themes[:6]:
        hypotheses.append(
            {
                "theme": theme,
                "hypothesis": templates.get(theme, f"{theme} 相关信号可能参与本次分组差异。"),
                "support": build_theme_support(theme, evidence, hits),
                "caution": "这是自动生成的候选解释，适合写讨论初稿或实验设计，不建议不复核就作为论文最终结论。",
            }
        )
    if not hypotheses:
        hypotheses.append(
            {
                "theme": "needs context",
                "hypothesis": "目前结果关键词不足，建议补充组织、疾病、处理条件或时间点信息后重新生成解释。",
                "support": "没有足够明确的 marker、蛋白或细胞类型可用于稳定推断。",
                "caution": "自动解释需要上下文；没有上下文时宁愿保守。",
            }
        )
    return hypotheses


def render_literature_report(
    job_id: str,
    summary: dict[str, Any],
    evidence: dict[str, Any],
    queries: list[str],
    hits: list[LiteratureHit],
    hypotheses: list[dict[str, str]],
    status: str,
) -> str:
    lines = [
        f"# 文献机制解释报告：{job_id}",
        "",
        f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 分析类型：{summary.get('analysis_type', 'unknown')}",
        f"- 检索状态：{status}",
        "- 使用的数据源：Europe PMC / PubMed 元数据；报告只保存标题、期刊、年份、链接和匹配词，不把长摘要塞进结果包。",
        "",
        "## 本次结果里被拿来解释的线索",
        f"- 物种：{evidence.get('species') or '未识别'}",
        f"- 组织/背景：{evidence.get('tissue') or '未填写'}",
        f"- 细胞类型线索：{format_list(evidence.get('cell_types', []))}",
        f"- marker 线索：{format_list(evidence.get('markers', []))}",
        f"- 蛋白线索：{format_list(evidence.get('proteins', []))}",
        f"- 图像/形态线索：{format_list(evidence.get('image_identities', []))}",
        "",
        "## 自动推测的可能原因",
    ]
    for index, item in enumerate(hypotheses, start=1):
        lines.extend(
            [
                f"### {index}. {item['theme']}",
                item["hypothesis"],
                "",
                f"证据来源：{item['support']}",
                "",
                f"需要注意：{item['caution']}",
                "",
            ]
        )

    lines.extend(["## 检索式", ""])
    if queries:
        lines.extend(f"- `{query}`" for query in queries)
    else:
        lines.append("- 未生成检索式。")

    lines.extend(["", "## 推荐优先人工阅读的文献", ""])
    if hits:
        for index, hit in enumerate(hits[:12], start=1):
            citation = f"{hit.title}. {hit.journal} {hit.year}."
            ids = []
            if hit.pmid:
                ids.append(f"PMID: {hit.pmid}")
            if hit.doi:
                ids.append(f"DOI: {hit.doi}")
            lines.append(f"{index}. {citation} {'; '.join(ids)}")
            lines.append(f"   链接：{hit.url}")
            if hit.matched_terms:
                lines.append(f"   匹配词：{hit.matched_terms}")
    else:
        lines.append("没有可列出的文献。")

    lines.extend(
        [
            "",
            "## 怎么把它用于论文",
            "- 可以先把“自动推测的可能原因”当成讨论部分的草稿方向。",
            "- 真正写进论文前，请人工阅读全文，确认实验体系、物种、组织、处理条件和统计设计是否一致。",
            "- 如果要做强结论，建议补充验证实验，例如 marker 复染、独立队列、qPCR/Western blot、空间共定位或功能扰动。",
        ]
    )
    return "\n".join(lines) + "\n"


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def extract_clean_values(frame: pd.DataFrame, column: str, limit: int) -> list[str]:
    if column not in frame.columns:
        return []
    values: list[str] = []
    for raw in frame[column].dropna().astype(str).tolist():
        for item in re.split(r"[,;/|]+", raw):
            term = clean_term(item)
            if is_useful_term(term):
                values.append(term)
        if len(values) >= limit:
            break
    return values[:limit]


def infer_themes(evidence: dict[str, Any]) -> list[str]:
    text = " ".join(
        evidence.get("cell_types", [])
        + evidence.get("markers", [])
        + evidence.get("proteins", [])
        + evidence.get("image_identities", [])
    ).upper()
    themes: list[str] = []
    theme_rules = [
        ("immune activation", ["CD3", "CD4", "CD8", "LYZ", "CD14", "CD68", "NKG7", "GNLY", "MACROPHAGE", "T CELL", "B CELL", "IMMUNE"]),
        ("cell cycle proliferation", ["MKI67", "TOP2A", "UBE2C", "BIRC5", "CCNB", "MCM", "PROLIFER"]),
        ("stress response", ["FOS", "JUN", "ATF3", "DUSP1", "HSP", "STRESS"]),
        ("ECM remodeling", ["COL", "MMP", "SPARC", "FN1", "LAM", "FIBRO", "MATRIX", "ECM"]),
        ("mitochondrial metabolism", ["MT-", "NDUF", "ATP5", "COX", "MITO", "METABOL"]),
        ("protein turnover", ["PSMA", "PSMB", "UBE", "PROTEASOME", "TURNOVER"]),
        ("morphology phenotype", ["形态", "面积", "圆", "MORPHOLOGY", "FLUORESCENCE"]),
    ]
    if evidence.get("analysis_type") in {"scrna", "agent"}:
        themes.append("spatial niche")
    if evidence.get("analysis_type") == "proteomics":
        themes.append("protein turnover")
    if evidence.get("analysis_type") == "imaging":
        themes.append("morphology phenotype")
    for theme, tokens in theme_rules:
        if any(token in text for token in tokens) and theme not in themes:
            themes.append(theme)
    return themes


def infer_themes_from_hits(evidence: dict[str, Any], hits: list[LiteratureHit]) -> list[str]:
    themes = infer_themes(evidence)
    title_text = " ".join(hit.title for hit in hits).upper()
    for theme, tokens in {
        "immune activation": ["IMMUNE", "INFLAM", "CYTOKINE", "MACROPHAGE", "T CELL"],
        "cell cycle proliferation": ["PROLIFERATION", "CELL CYCLE", "CYCLING"],
        "stress response": ["STRESS", "HYPOXIA", "FOS", "JUN"],
        "ECM remodeling": ["EXTRACELLULAR", "MATRIX", "FIBROSIS", "COLLAGEN"],
        "mitochondrial metabolism": ["METABOLISM", "MITOCHONDR"],
        "spatial niche": ["SPATIAL", "NICHE", "MICROENVIRONMENT"],
        "protein turnover": ["TURNOVER", "PROTEASOME", "DEGRADATION"],
        "morphology phenotype": ["MORPHOLOGY", "IMAGING", "IMMUNOFLUORESCENCE"],
    }.items():
        if any(token in title_text for token in tokens) and theme not in themes:
            themes.append(theme)
    return themes


def build_theme_support(theme: str, evidence: dict[str, Any], hits: list[LiteratureHit]) -> str:
    source_titles = [hit.title for hit in hits if theme_token_match(theme, hit.title)][:2]
    observed = []
    if evidence.get("cell_types"):
        observed.append("细胞类型：" + ", ".join(evidence["cell_types"][:3]))
    if evidence.get("markers"):
        observed.append("marker：" + ", ".join(evidence["markers"][:5]))
    if evidence.get("proteins"):
        observed.append("蛋白：" + ", ".join(evidence["proteins"][:5]))
    if source_titles:
        observed.append("相关文献标题：" + "；".join(source_titles))
    return "；".join(observed) if observed else "暂无足够证据，仅作为待验证方向。"


def theme_token_match(theme: str, title: str) -> bool:
    title_upper = title.upper()
    token_map = {
        "immune activation": ["IMMUNE", "INFLAM", "MACROPHAGE", "T CELL"],
        "cell cycle proliferation": ["PROLIFERATION", "CELL CYCLE"],
        "stress response": ["STRESS", "HYPOXIA"],
        "ECM remodeling": ["MATRIX", "FIBROSIS", "COLLAGEN"],
        "mitochondrial metabolism": ["METABOL", "MITOCHONDR"],
        "spatial niche": ["SPATIAL", "NICHE", "MICROENVIRONMENT"],
        "protein turnover": ["TURNOVER", "PROTEASOME", "DEGRADATION"],
        "morphology phenotype": ["MORPHOLOGY", "IMAGING", "IMMUNOFLUORESCENCE"],
    }
    return any(token in title_upper for token in token_map.get(theme, []))


def evidence_terms(evidence: dict[str, Any]) -> list[str]:
    terms = []
    for key in ("cell_types", "markers", "proteins", "image_identities", "themes"):
        terms.extend(evidence.get(key, []))
    return [term for term in unique_keep_order(terms) if len(term) >= 2][:40]


def match_terms(text: str, terms: list[str]) -> list[str]:
    text_upper = text.upper()
    return [term for term in terms if term.upper() in text_upper]


def dedupe_hits(hits: list[LiteratureHit]) -> list[LiteratureHit]:
    seen: set[str] = set()
    output: list[LiteratureHit] = []
    for hit in hits:
        key = hit.pmid or hit.doi or hit.title.lower()
        if key in seen:
            continue
        seen.add(key)
        output.append(hit)
    return output


def score_hit(hit: LiteratureHit) -> float:
    year = safe_int(hit.year)
    recency = max(year - 2015, 0) / 10 if year else 0
    citations = math.log1p(hit.cited_by)
    matched = len([item for item in hit.matched_terms.split(",") if item.strip()])
    return recency + citations * 0.35 + matched * 0.8


def write_literature_sources(path: Path, hits: list[LiteratureHit]) -> None:
    fields = ["query", "title", "journal", "year", "authors", "doi", "pmid", "url", "cited_by", "source", "matched_terms"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for hit in hits:
            writer.writerow({field: getattr(hit, field) for field in fields})


def build_article_url(pmid: str, doi: str) -> str:
    if pmid:
        if pmid.upper().startswith("PMC"):
            return f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmid}/"
        return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    if doi:
        return f"https://doi.org/{doi}"
    return "https://europepmc.org/"


def format_list(values: list[str]) -> str:
    return "、".join(values[:12]) if values else "未识别"


def suffix_context(value: str) -> str:
    value = normalize_literature_context(clean_term(value))
    if not value or value in {"未填写", "auto", "unknown"}:
        return ""
    return f" {value}"


def normalize_literature_context(value: str) -> str:
    mapping = {
        "小鼠": "mouse",
        "鼠": "mouse",
        "人类": "human",
        "人": "human",
        "斑马鱼": "zebrafish",
        "大鼠": "rat",
        "肿瘤": "tumor",
        "免疫": "immune",
    }
    return mapping.get(value, value)


def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def clean_term(value: Any) -> str:
    term = clean_text(value)
    term = re.sub(r"^(候选|candidate|final|marker)\s*[:：]\s*", "", term, flags=re.I)
    return term.strip(" -_/|;，,。")


def is_useful_term(term: str) -> bool:
    if not term or len(term) < 2:
        return False
    lower = term.lower()
    blocked = {"unresolved", "unknown", "nan", "none", "low", "unassigned", "未识别", "未填写", "低信号", "需要结合 marker 面板确认"}
    return lower not in blocked and not lower.startswith("cluster")


def unique_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        output.append(value)
    return output


def safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
