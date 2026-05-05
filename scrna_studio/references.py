from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import SETTINGS

try:
    import celltypist
except Exception:  # pragma: no cover - optional runtime dependency
    celltypist = None


REFERENCE_DIR = SETTINGS.data_dir / "references"
CELLMARKER_PATH = REFERENCE_DIR / "Cell_marker_All.xlsx"
PANGLAO_PATH = REFERENCE_DIR / "PanglaoDB_markers_27_Mar_2020.tsv.gz"
REFERENCE_META_PATH = REFERENCE_DIR / "reference_sources.json"

CELLMARKER_URL = "http://bio-bigdata.hrbmu.edu.cn/CellMarker/CellMarker_download_files/file/Cell_marker_All.xlsx"
PANGLAO_URL = "https://panglaodb.se/markers/PanglaoDB_markers_27_Mar_2020.tsv.gz"

PANG_HEADERS = {"User-Agent": "Mozilla/5.0 (scRNA Studio)"}

SUPPORTED_SPECIES = {
    "human",
    "mouse",
    "rat",
    "zebrafish",
    "macaque",
    "pig",
    "dog",
    "chicken",
    "xenopus",
    "drosophila",
    "c_elegans",
    "arabidopsis",
    "other",
}

SPECIES_LABELS = {
    "human": "人",
    "mouse": "小鼠",
    "rat": "大鼠",
    "zebrafish": "斑马鱼",
    "macaque": "猕猴/食蟹猴",
    "pig": "猪",
    "dog": "犬",
    "chicken": "鸡",
    "xenopus": "非洲爪蟾",
    "drosophila": "果蝇",
    "c_elegans": "线虫",
    "arabidopsis": "拟南芥",
    "other": "其他物种",
}


@dataclass(frozen=True)
class MarkerProfile:
    source: str
    species: str
    cell_type: str
    context: str
    genes: dict[str, float]


def ensure_reference_assets(celltypist_model: str | None = None) -> dict[str, Any]:
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "sources": [
            ensure_download(
                url=CELLMARKER_URL,
                target=CELLMARKER_PATH,
                label="CellMarker 2.0",
                description="官方 CellMarker 2.0 marker 数据库。",
            ),
            ensure_download(
                url=PANGLAO_URL,
                target=PANGLAO_PATH,
                label="PanglaoDB",
                description="官方 PanglaoDB marker 数据库。",
                headers=PANG_HEADERS,
            ),
        ]
    }

    if celltypist_model and celltypist_model != "none" and celltypist is not None:
        celltypist.models.download_models(model=celltypist_model)
        metadata["celltypist_model"] = celltypist_model

    REFERENCE_META_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata


def ensure_download(
    url: str,
    target: Path,
    label: str,
    description: str,
    headers: dict[str, str] | None = None,
) -> dict[str, str]:
    if not target.exists():
        response = requests.get(url, timeout=180, headers=headers or {})
        response.raise_for_status()
        target.write_bytes(response.content)

    return {
        "label": label,
        "description": description,
        "url": url,
        "path": str(target),
    }


@lru_cache(maxsize=1)
def load_cellmarker() -> pd.DataFrame:
    ensure_reference_assets()
    df = pd.read_excel(CELLMARKER_PATH)
    df = df.rename(
        columns={
            "Symbol": "gene_symbol",
            "cell_name": "cell_label",
            "tissue_type": "tissue",
            "tissue_class": "tissue_class",
            "cancer_type": "cancer_status",
        }
    )
    df["source"] = "CellMarker 2.0"
    df["species_norm"] = df["species"].astype(str).str.lower()
    df["gene_symbol"] = df["gene_symbol"].fillna(df["marker"]).astype(str).str.upper().str.strip()
    df["cell_label"] = df["cell_label"].fillna(df["cell_type"]).astype(str).str.strip()
    df["context"] = (
        df["tissue_class"].fillna("").astype(str)
        + " | "
        + df["tissue"].fillna("").astype(str)
        + " | "
        + df["cancer_status"].fillna("").astype(str)
    )
    return df


@lru_cache(maxsize=1)
def load_panglao() -> pd.DataFrame:
    ensure_reference_assets()
    df = pd.read_csv(PANGLAO_PATH, sep="\t", compression="gzip")
    df = df.rename(
        columns={
            "official gene symbol": "gene_symbol",
            "cell type": "cell_label",
            "canonical marker": "canonical_marker",
        }
    )
    df["source"] = "PanglaoDB"
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.upper().str.strip()
    df["cell_label"] = df["cell_label"].astype(str).str.strip()
    df["species_norm"] = df["species"].fillna("").astype(str)
    df["context"] = df["organ"].fillna("").astype(str) + " | " + df["germ layer"].fillna("").astype(str)
    return df


def infer_species(gene_names: list[str]) -> str:
    subset = [gene for gene in gene_names[:4000] if isinstance(gene, str) and gene]
    if not subset:
        return "human"

    human_like = 0
    mouse_like = 0
    for gene in subset:
        token = gene.strip()
        if re.fullmatch(r"[A-Z0-9.\-]+", token):
            human_like += 1
        if re.fullmatch(r"[A-Z][a-z0-9.\-]+", token):
            mouse_like += 1
        if token.startswith("MT-"):
            human_like += 2
        if token.startswith("mt-"):
            mouse_like += 2

    return "mouse" if mouse_like > human_like else "human"


def resolve_species(option: str, gene_names: list[str]) -> str:
    if option in SUPPORTED_SPECIES:
        return option
    return infer_species(gene_names)


def species_display_name(species: str) -> str:
    return SPECIES_LABELS.get(species, species)


def build_marker_profiles(species: str, tissue_context: str = "") -> list[MarkerProfile]:
    cellmarker_df = filter_cellmarker_by_species_and_context(load_cellmarker(), species, tissue_context)
    panglao_df = filter_panglao_by_species_and_context(load_panglao(), species, tissue_context)

    profiles: list[MarkerProfile] = []
    profiles.extend(aggregate_cellmarker_profiles(cellmarker_df, species))
    profiles.extend(aggregate_panglao_profiles(panglao_df, species))
    return profiles


def filter_cellmarker_by_species_and_context(df: pd.DataFrame, species: str, tissue_context: str) -> pd.DataFrame:
    species_df = df[df["species_norm"] == species.lower()].copy()
    if species_df.empty:
        return species_df

    normal_df = species_df[species_df["cancer_status"].fillna("").str.contains("normal", case=False, na=False)]
    if not normal_df.empty:
        species_df = normal_df

    filtered = filter_by_context(species_df, tissue_context, ["context", "tissue", "tissue_class", "cell_label"])
    return filtered if not filtered.empty else species_df


def filter_panglao_by_species_and_context(df: pd.DataFrame, species: str, tissue_context: str) -> pd.DataFrame:
    if species == "human":
        species_token = "Hs"
    elif species == "mouse":
        species_token = "Mm"
    else:
        return df.iloc[0:0].copy()
    species_df = df[df["species_norm"].str.contains(species_token, na=False)].copy()
    filtered = filter_by_context(species_df, tissue_context, ["context", "organ", "cell_label"])
    return filtered if not filtered.empty else species_df


def filter_by_context(df: pd.DataFrame, tissue_context: str, columns: list[str]) -> pd.DataFrame:
    if not tissue_context.strip():
        return df

    keywords = {token.lower() for token in re.split(r"[^A-Za-z0-9]+", tissue_context) if len(token) >= 3}
    if not keywords:
        return df

    search_space = (
        df[columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .str.lower()
    )

    mask = pd.Series(False, index=df.index)
    for keyword in keywords:
        mask = mask | search_space.str.contains(re.escape(keyword), na=False)

    return df[mask].copy()


def aggregate_cellmarker_profiles(df: pd.DataFrame, species: str) -> list[MarkerProfile]:
    profiles: list[MarkerProfile] = []
    if df.empty:
        return profiles

    for (cell_label, tissue), subset in df.groupby(["cell_label", "tissue"], dropna=False):
        gene_weights: dict[str, float] = {}
        pmid_counts = subset.groupby("gene_symbol")["PMID"].nunique()
        for gene, count in pmid_counts.items():
            if not gene or gene == "NAN":
                continue
            gene_weights[gene] = 1.0 + min(float(count), 6.0) * 0.35
        if len(gene_weights) < 3:
            continue
        profiles.append(
            MarkerProfile(
                source="CellMarker 2.0",
                species=species,
                cell_type=str(cell_label),
                context=str(tissue or ""),
                genes=gene_weights,
            )
        )
    return profiles


def aggregate_panglao_profiles(df: pd.DataFrame, species: str) -> list[MarkerProfile]:
    profiles: list[MarkerProfile] = []
    if df.empty:
        return profiles

    for (cell_label, organ), subset in df.groupby(["cell_label", "organ"], dropna=False):
        gene_weights: dict[str, float] = {}
        grouped = subset.groupby("gene_symbol", dropna=False)
        for gene, rows in grouped:
            if not gene or str(gene).upper() == "NAN":
                continue
            canonical = float(rows["canonical_marker"].fillna(0).max())
            sensitivity_col = "sensitivity_human" if species == "human" else "sensitivity_mouse"
            sensitivity = float(rows[sensitivity_col].fillna(0).max())
            ubiquitousness = float(rows["ubiquitousness index"].fillna(0).mean())
            gene_weights[str(gene)] = 1.0 + canonical * 0.8 + sensitivity * 0.6 - ubiquitousness * 0.3
        if len(gene_weights) < 3:
            continue
        profiles.append(
            MarkerProfile(
                source="PanglaoDB",
                species=species,
                cell_type=str(cell_label),
                context=str(organ or ""),
                genes=gene_weights,
            )
        )
    return profiles


def rank_cluster_annotations(
    markers_df: pd.DataFrame,
    profiles: list[MarkerProfile],
    top_n: int = 120,
) -> tuple[pd.DataFrame, dict[str, str]]:
    prepared = markers_df.copy()
    prepared["names_upper"] = prepared["names"].astype(str).str.upper()
    prepared = prepared[prepared["names_upper"] != "NAN"].copy()
    if "pvals_adj" in prepared:
        prepared = prepared[prepared["pvals_adj"].fillna(1.0) <= 0.1]
    if "logfoldchanges" in prepared:
        prepared = prepared[prepared["logfoldchanges"].fillna(0) > 0]

    annotations: list[dict[str, Any]] = []
    cluster_map: dict[str, str] = {}

    for cluster, subset in prepared.groupby("group", observed=False):
        subset = subset.head(top_n).copy()
        subset["rank"] = range(1, len(subset) + 1)
        gene_priority = {
            row["names_upper"]: (1 / math.sqrt(row["rank"])) * (1 + min(max(float(row.get("logfoldchanges", 0) or 0), 0.0), 6.0))
            for _, row in subset.iterrows()
        }
        profile_hits: list[dict[str, Any]] = []
        for profile in profiles:
            overlap = [gene for gene in gene_priority if gene in profile.genes]
            if len(overlap) < 2:
                continue
            score = sum(gene_priority[gene] * profile.genes[gene] for gene in overlap) / math.sqrt(len(profile.genes))
            profile_hits.append(
                {
                    "cluster": str(cluster),
                    "candidate_cell_type": profile.cell_type,
                    "database_source": profile.source,
                    "context": profile.context,
                    "score": round(score, 4),
                    "matched_genes": ", ".join(sorted(overlap, key=lambda g: gene_priority[g], reverse=True)[:8]),
                    "matched_gene_count": len(overlap),
                }
            )

        if not profile_hits:
            unresolved = {
                "cluster": str(cluster),
                "candidate_cell_type": f"Unresolved cluster {cluster}",
                "database_source": "没有可信匹配",
                "context": "",
                "score": 0.0,
                "matched_genes": "",
                "matched_gene_count": 0,
                "rank": 1,
            }
            annotations.append(unresolved)
            cluster_map[str(cluster)] = unresolved["candidate_cell_type"]
            continue

        hits_df = pd.DataFrame(profile_hits)
        aggregated: list[dict[str, Any]] = []
        for cell_type, cell_hits in hits_df.groupby("candidate_cell_type", observed=False):
            aggregated.append(
                {
                    "cluster": str(cluster),
                    "candidate_cell_type": cell_type,
                    "database_source": " + ".join(sorted(cell_hits["database_source"].unique())),
                    "context": " | ".join(sorted({ctx for ctx in cell_hits["context"] if ctx})[:3]),
                    "score": round(float(cell_hits["score"].sum()), 4),
                    "matched_genes": ", ".join(
                        unique_preserving_order(
                            ",".join(cell_hits.sort_values("score", ascending=False)["matched_genes"]).split(", ")
                        )[:8]
                    ),
                    "matched_gene_count": int(cell_hits["matched_gene_count"].max()),
                }
            )

        aggregated_df = pd.DataFrame(aggregated).sort_values(["score", "matched_gene_count"], ascending=[False, False])
        aggregated_df["rank"] = range(1, len(aggregated_df) + 1)
        annotations.extend(aggregated_df.head(5).to_dict(orient="records"))
        cluster_map[str(cluster)] = str(aggregated_df.iloc[0]["candidate_cell_type"])

    return pd.DataFrame(annotations), cluster_map


def unique_preserving_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        token = value.strip()
        if not token or token in seen:
            continue
        seen.add(token)
        ordered.append(token)
    return ordered


def normalize_label_tokens(label: str) -> set[str]:
    tokens = re.split(r"[^A-Za-z0-9]+", label.lower())
    return {token for token in tokens if token and token not in {"cell", "cells"}}


def labels_are_compatible(left: str, right: str) -> bool:
    left_tokens = normalize_label_tokens(left)
    right_tokens = normalize_label_tokens(right)
    return bool(left_tokens & right_tokens)


def resolve_final_cluster_labels(
    marker_cluster_map: dict[str, str],
    marker_annotations: pd.DataFrame,
    celltypist_cluster_map: dict[str, tuple[str, float]] | None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cluster in sorted(marker_cluster_map, key=lambda x: str(x)):
        marker_label = marker_cluster_map[cluster]
        top_marker_hits = marker_annotations[marker_annotations["cluster"] == str(cluster)].sort_values("rank")
        marker_score = float(top_marker_hits.iloc[0]["score"]) if not top_marker_hits.empty else 0.0
        runner_score = float(top_marker_hits.iloc[1]["score"]) if len(top_marker_hits) > 1 else 0.0
        marker_confidence = round(marker_score / runner_score, 3) if runner_score > 0 else round(marker_score, 3)

        celltypist_label = ""
        celltypist_fraction = 0.0
        final_label = marker_label
        basis = "公共 marker 数据库共识"

        if celltypist_cluster_map and cluster in celltypist_cluster_map:
            celltypist_label, celltypist_fraction = celltypist_cluster_map[cluster]
            if not marker_label.lower().startswith("unresolved") and labels_are_compatible(marker_label, celltypist_label):
                final_label = marker_label if len(marker_label) >= len(celltypist_label) else celltypist_label
                basis = "CellMarker/PanglaoDB 与 CellTypist 结果一致"
            elif marker_label.lower().startswith("unresolved") and celltypist_fraction >= 0.45:
                final_label = celltypist_label
                basis = "由 CellTypist 补充注释"
            elif celltypist_fraction >= 0.7 and marker_confidence < 1.15:
                final_label = celltypist_label
                basis = "采用 CellTypist 多数投票结果"

        rows.append(
            {
                "cluster": str(cluster),
                "marker_consensus_label": marker_label,
                "marker_confidence": marker_confidence,
                "celltypist_label": celltypist_label,
                "celltypist_cluster_fraction": round(celltypist_fraction, 4),
                "final_label": final_label,
                "annotation_basis": basis,
            }
        )
    return pd.DataFrame(rows)
