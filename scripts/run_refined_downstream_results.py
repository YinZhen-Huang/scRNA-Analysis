"""Generate downstream scRNA-seq results from a refined AnnData object.

This script assumes preprocessing has already been completed. It focuses on
biological outputs: markers, cluster annotation, signature scores, UMAP figures,
dot plots, cell-cycle summaries, and a Chinese interpretation report.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from matplotlib import font_manager

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scrna_studio.references import build_marker_profiles, ensure_reference_assets, rank_cluster_annotations


SIGNATURES: dict[str, dict[str, Any]] = {
    "TAM_macrophage": {
        "label": "TAM/巨噬细胞",
        "genes": ["Lyz2", "Csf1r", "Adgre1", "Cd68", "C1qa", "C1qb", "C1qc", "Apoe", "Mrc1", "Msr1", "F13a1", "Pf4", "Lgmn", "Ctsb"],
    },
    "inflammatory_monocyte": {
        "label": "炎症单核/髓系",
        "genes": ["S100a8", "S100a9", "Ly6c2", "Ccr2", "Il1b", "Cxcl2", "Lcn2", "Lst1", "Plac8"],
    },
    "neutrophil": {
        "label": "中性粒细胞",
        "genes": ["S100a8", "S100a9", "Cxcr2", "Lcn2", "Mmp8", "Mmp9", "Camp", "Ngp", "Retnlg"],
    },
    "T_cell": {
        "label": "T 细胞",
        "genes": ["Cd3d", "Cd3e", "Trac", "Trbc1", "Trbc2", "Lck", "Il7r", "Cd2", "Cd247", "Ptprc"],
    },
    "NK_cytotoxic": {
        "label": "NK/细胞毒性淋巴细胞",
        "genes": ["Nkg7", "Klrb1c", "Gzmb", "Prf1", "Ccl5", "Klrk1", "Ifng"],
    },
    "B_plasma": {
        "label": "B/浆细胞",
        "genes": ["Ms4a1", "Cd79a", "Cd79b", "Cd74", "H2-Aa", "Jchain", "Mzb1", "Xbp1", "Sdc1"],
    },
    "epithelial_kidney_like": {
        "label": "上皮/肾小管样",
        "genes": ["Epcam", "Krt8", "Krt18", "Krt19", "Aldob", "Lrp2", "Slc34a1", "Slc4a4", "Kcnj16", "Pdzk1", "Slc27a2"],
    },
    "fibroblast_CAF": {
        "label": "成纤维/CAF",
        "genes": ["Col1a1", "Col1a2", "Col3a1", "Dcn", "Lum", "Pdgfra", "Sparc", "Fn1", "Fap", "Postn"],
    },
    "pericyte_smooth_muscle": {
        "label": "周细胞/平滑肌样",
        "genes": ["Rgs5", "Pdgfrb", "Mcam", "Acta2", "Tagln", "Myh11", "Cald1", "Notch3", "Des"],
    },
    "endothelial": {
        "label": "内皮细胞",
        "genes": ["Pecam1", "Cdh5", "Kdr", "Vwf", "Eng", "Egfl7", "Emcn", "Tek"],
    },
    "proliferation": {
        "label": "增殖/细胞周期",
        "genes": ["Mki67", "Top2a", "Pcna", "Ube2c", "Birc5", "Ccna2", "Cdk1", "Rrm2", "Cenpf"],
    },
    "hypoxia_glycolysis": {
        "label": "缺氧/糖酵解压力",
        "genes": ["Ndrg1", "Bnip3", "Ldha", "Slc2a1", "Ddit4", "Serpine1", "Pgk1", "Eno1", "Tpi1"],
    },
    "interferon_response": {
        "label": "干扰素反应",
        "genes": ["Isg15", "Ifit1", "Ifit3", "Rsad2", "Stat1", "Irf7", "Gbp2b", "Gbp3", "Apol9a"],
    },
}

CANONICAL_MARKERS = [
    "Lyz2",
    "Adgre1",
    "C1qa",
    "C1qb",
    "C1qc",
    "Mrc1",
    "Arg1",
    "Pf4",
    "S100a8",
    "S100a9",
    "Il1b",
    "Ccr2",
    "Cxcr2",
    "Cd3d",
    "Trbc1",
    "Nkg7",
    "Cd79a",
    "Cd74",
    "H2-Aa",
    "Aldob",
    "Lrp2",
    "Slc4a4",
    "Krt8",
    "Epcam",
    "Sparc",
    "Fn1",
    "Cald1",
    "Pecam1",
    "Mki67",
    "Top2a",
    "Ndrg1",
    "Serpine1",
    "Isg15",
    "Ifit1",
]


def configure_matplotlib_fonts() -> None:
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "Arial Unicode MS"]:
        if font in available_fonts:
            plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def make_output_dir(output_dir: Path | None) -> Path:
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path.home() / "Desktop" / f"Tumor_refined_downstream_results_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def score_signatures(adata: sc.AnnData) -> pd.DataFrame:
    rows = []
    for key, payload in SIGNATURES.items():
        genes = [gene for gene in payload["genes"] if gene in adata.var_names]
        score_col = f"score_{key}"
        if len(genes) >= 2:
            sc.tl.score_genes(adata, gene_list=genes, score_name=score_col, random_state=0)
        else:
            adata.obs[score_col] = 0.0
        rows.append(
            {
                "signature": key,
                "label": payload["label"],
                "matched_gene_count": len(genes),
                "matched_genes": ", ".join(genes),
            }
        )
    return pd.DataFrame(rows)


def summarize_signatures_by_cluster(adata: sc.AnnData, cluster_key: str) -> pd.DataFrame:
    score_cols = [f"score_{key}" for key in SIGNATURES]
    summary = adata.obs.groupby(cluster_key, observed=False)[score_cols].mean().reset_index()
    summary = summary.rename(columns={cluster_key: "cluster"})
    return summary


def pick_signature_label(row: pd.Series) -> tuple[str, str, float]:
    score_pairs = []
    for key, payload in SIGNATURES.items():
        score_col = f"score_{key}"
        score_pairs.append((key, payload["label"], float(row.get(score_col, 0.0))))
    score_pairs.sort(key=lambda item: item[2], reverse=True)
    top_key, top_label, top_score = score_pairs[0]
    second_score = score_pairs[1][2] if len(score_pairs) > 1 else 0.0
    margin = top_score - second_score
    basis = f"signature={top_key}; margin={margin:.3f}"
    return top_label, basis, top_score


def refine_label_with_markers(top_genes: list[str], signature_label: str) -> tuple[str, str]:
    genes = {gene.upper() for gene in top_genes}
    joined = " ".join(genes)
    if {"S100A8", "S100A9"} & genes and ("CXCR2" in genes or "IL1B" in genes):
        return "S100a8/S100a9+ 炎症髓系/中性粒细胞样", "top marker 含 S100a8/S100a9/Il1b/Cxcr2"
    if {"TRBC1", "TRBC2", "TRAC", "CD3D", "CD3E"} & genes:
        return "T 细胞", "top marker 含 Trbc/Trac/Cd3"
    if {"ALDOB", "LRP2", "SLC4A4", "PDZK1", "KCNJ16"} & genes:
        return "肾小管样上皮/肿瘤上皮候选", "top marker 含 Aldob/Lrp2/Slc4a4/Pdzk1"
    if {"C1QA", "C1QB", "C1QC", "MRC1", "APOE"} & genes:
        return "C1q/Mrc1+ TAM 巨噬细胞", "top marker 含 C1qa/C1qb/C1qc/Mrc1/Apoe"
    if {"ARG1", "PF4", "F13A1", "MSR1"} & genes:
        return "Arg1/Pf4+ TAM 巨噬细胞", "top marker 含 Arg1/Pf4/F13a1/Msr1"
    if {"CCR2", "H2-AA", "CD74"} & genes:
        return "Ccr2+ 抗原呈递单核/巨噬细胞", "top marker 含 Ccr2/H2-Aa/Cd74"
    if {"MKI67", "TOP2A", "PCNA", "UBE2C", "BIRC5", "CCNA2"} & genes:
        return "增殖/细胞周期高细胞群", "top marker 由细胞周期/增殖基因主导"
    if {"ISG15", "IFIT1", "RSAD2", "GBP2B", "GBP3"} & genes:
        return "干扰素响应细胞群", "top marker 含 Isg15/Ifit/Rsad2/Gbp"
    if {"NDRG1", "BNIP3", "SERPINE1", "LDHA"} & genes:
        return "Ndrg1/Serpine1+ 缺氧/代谢压力细胞群", "top marker 含 Ndrg1/Bnip3/Serpine1/Ldha"
    if "SPARC" in genes or "CALD1" in genes or "FN1" in genes:
        return "Gpx3/Sparc/Cald1+ 基质/代谢压力细胞群", "top marker 含 Sparc/Cald1/Fn1"
    if "LGALS3" in genes or "LCP1" in genes or "CXCL2" in genes:
        return "Lgals3/Cxcl2+ 炎症巨噬/髓系细胞", "top marker 含 Lgals3/Lcp1/Cxcl2"
    if "MKI67" in joined or "TOP2A" in joined:
        return "增殖/细胞周期高细胞群", "存在增殖 marker"
    return signature_label, "由模块签名最高分给出"


def build_annotation_table(
    adata: sc.AnnData,
    cluster_key: str,
    markers_top10: pd.DataFrame,
    marker_candidates: pd.DataFrame,
    signature_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    cluster_sizes = adata.obs[cluster_key].astype(str).value_counts().to_dict()
    candidate_lookup = {}
    if not marker_candidates.empty:
        for cluster, frame in marker_candidates.groupby("cluster", observed=False):
            top = frame.sort_values("rank").head(3)
            candidate_lookup[str(cluster)] = "; ".join(
                f"{row.candidate_cell_type} ({row.database_source}, score={row.score})"
                for row in top.itertuples()
            )
    signature_lookup = signature_summary.set_index("cluster")
    for cluster, frame in markers_top10.groupby("group", observed=False):
        cluster = str(cluster)
        top_genes = frame.head(10)["names"].astype(str).tolist()
        sig_row = signature_lookup.loc[cluster] if cluster in signature_lookup.index else pd.Series(dtype=float)
        signature_label, signature_basis, signature_score = pick_signature_label(sig_row)
        final_label, marker_basis = refine_label_with_markers(top_genes, signature_label)
        phase_summary = ""
        if "phase" in adata.obs:
            subset = adata.obs[adata.obs[cluster_key].astype(str) == cluster]
            phase_counts = subset["phase"].astype(str).value_counts(normalize=True)
            phase_summary = "; ".join(f"{idx}:{value:.1%}" for idx, value in phase_counts.items())
        rows.append(
            {
                "cluster": cluster,
                "final_label_suggestion": final_label,
                "cell_count": int(cluster_sizes.get(cluster, 0)),
                "top_markers": ", ".join(top_genes),
                "annotation_basis": marker_basis,
                "top_signature_label": signature_label,
                "top_signature_score": round(signature_score, 4),
                "signature_basis": signature_basis,
                "public_database_candidates": candidate_lookup.get(cluster, ""),
                "cell_cycle_phase_fraction": phase_summary,
                "manual_review_priority": "高" if ("增殖" in final_label or "候选" in final_label or "应激" in final_label or "缺氧" in final_label) else "中",
            }
        )
    result = pd.DataFrame(rows)
    result["cluster_numeric"] = pd.to_numeric(result["cluster"], errors="coerce")
    return result.sort_values("cluster_numeric").drop(columns="cluster_numeric")


def plot_umap_categorical(adata: sc.AnnData, color: str, output_path: Path, title: str) -> None:
    coords = np.asarray(adata.obsm["X_umap"])
    labels = adata.obs[color].astype(str)
    categories = sorted(labels.unique())
    palette = sns.color_palette("tab20", min(20, max(1, len(categories))))
    if len(categories) > 20:
        palette = sns.color_palette("husl", len(categories))
    color_map = {category: palette[idx % len(palette)] for idx, category in enumerate(categories)}
    fig, ax = plt.subplots(figsize=(9, 7.5), dpi=220)
    for category in categories:
        mask = labels.to_numpy() == category
        ax.scatter(coords[mask, 0], coords[mask, 1], s=8, linewidths=0, alpha=0.86, c=[color_map[category]], label=category)
    for category in categories:
        mask = labels.to_numpy() == category
        if not np.any(mask):
            continue
        centroid = np.median(coords[mask], axis=0)
        short_label = category if len(category) <= 16 else category[:15] + "..."
        ax.text(
            centroid[0],
            centroid[1],
            short_label,
            ha="center",
            va="center",
            fontsize=8,
            weight="bold",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.84},
        )
    ax.set_title(title, fontsize=14, weight="bold")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.12)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_signature_heatmap(signature_summary: pd.DataFrame, output_path: Path) -> None:
    heatmap = signature_summary.set_index("cluster")
    label_map = {f"score_{key}": payload["label"] for key, payload in SIGNATURES.items()}
    heatmap = heatmap.rename(columns=label_map)
    fig, ax = plt.subplots(figsize=(max(10, heatmap.shape[1] * 1.15), max(5.5, heatmap.shape[0] * 0.42)), dpi=180)
    sns.heatmap(heatmap, cmap="vlag", center=0, linewidths=0.25, ax=ax)
    ax.set_title("各 cluster 的细胞类型/状态模块分数", fontsize=14, weight="bold")
    ax.set_xlabel("模块")
    ax.set_ylabel("cluster")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_cell_cycle_bar(adata: sc.AnnData, cluster_key: str, output_path: Path) -> pd.DataFrame:
    if "phase" not in adata.obs:
        return pd.DataFrame()
    table = pd.crosstab(adata.obs[cluster_key].astype(str), adata.obs["phase"].astype(str), normalize="index")
    table.index.name = "cluster"
    table.to_csv(output_path.with_suffix(".csv"))
    fig, ax = plt.subplots(figsize=(9, 5), dpi=180)
    table.plot(kind="bar", stacked=True, ax=ax, width=0.86, colormap="Set2")
    ax.set_title("各 cluster 的细胞周期组成", fontsize=13, weight="bold")
    ax.set_xlabel("cluster")
    ax.set_ylabel("比例")
    ax.legend(title="phase", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return table.reset_index()


def plot_marker_dotplot(adata: sc.AnnData, cluster_key: str, output_path: Path) -> None:
    genes = [gene for gene in CANONICAL_MARKERS if gene in adata.var_names]
    sc.pl.dotplot(adata, genes, groupby=cluster_key, standard_scale="var", show=False)
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close("all")


def plot_marker_violin(adata: sc.AnnData, cluster_key: str, markers_top10: pd.DataFrame, output_path: Path) -> None:
    selected = []
    for gene in markers_top10["names"].astype(str):
        if gene in adata.var_names and gene not in selected:
            selected.append(gene)
        if len(selected) >= 12:
            break
    sc.pl.violin(adata, selected, groupby=cluster_key, rotation=45, stripplot=False, multi_panel=True, show=False)
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close("all")


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copy2(src, dst)


def write_report(
    output_dir: Path,
    input_h5ad: Path,
    cluster_key: str,
    annotation_table: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    lines = [
        "# Tumor3-12-1 精细前处理后的下游分析结果",
        "",
        "## 一句话结论",
        "",
        "这份数据在精细 QC 后主要呈现髓系/巨噬细胞相关结构，同时包含少量 T 细胞、中性粒细胞样群、肾小管样上皮/肿瘤上皮候选群，以及明显的增殖、缺氧/代谢压力和干扰素反应状态。",
        "",
        "## 使用的数据和分辨率",
        "",
        f"- 输入 h5ad：`{input_h5ad}`",
        f"- 主分析分辨率：`{cluster_key}`",
        f"- 最终细胞数：{summary['n_cells']}",
        f"- 最终基因数：{summary['n_genes']}",
        f"- cluster 数：{summary['n_clusters']}",
        "",
        "## 每个 cluster 的建议注释",
        "",
        "| cluster | 建议标签 | 细胞数 | 主要 marker | 依据 | 复核优先级 |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]
    for row in annotation_table.itertuples():
        markers = str(row.top_markers)
        if len(markers) > 80:
            markers = markers[:77] + "..."
        lines.append(
            f"| {row.cluster} | {row.final_label_suggestion} | {row.cell_count} | {markers} | {row.annotation_basis} | {row.manual_review_priority} |"
        )
    lines.extend(
        [
            "",
            "## 我建议你优先看什么",
            "",
            "- `umap_final_annotation.png`：先看最终建议标签在 UMAP 上是否符合空间结构。",
            "- `canonical_marker_dotplot.png`：判断注释是否真的被经典 marker 支撑。",
            "- `module_score_heatmap_by_cluster.png`：看每个 cluster 更像哪类细胞或哪种状态。",
            "- `cluster_annotation_suggestions.csv`：这是最关键的表，里面保留了 top marker、公共数据库候选、模块分数依据和人工复核优先级。",
            "- `markers_all_leiden_r1p0.csv` 和 `markers_top10_leiden_r1p0.csv`：后续写图注、挑 marker、做验证都要从这里开始。",
            "",
            "## 需要谨慎的地方",
            "",
            "自动注释不是论文最终结论。尤其是“增殖中的某类细胞”“缺氧/代谢压力细胞群”“肾小管样上皮/肿瘤上皮候选”这几类，需要结合原始样本来源、组织类型、免疫荧光或已知 marker 再确认。",
            "",
            "如果你后面要把这套结果推进到论文级别，我建议下一步做两件事：第一，针对每个建议标签人工审核 3-5 个经典 marker；第二，如果有对照组或临床分组，再做差异丰度和差异表达，而不是只看单样本聚类。",
            "",
        ]
    )
    (output_dir / "中文结果解释报告.md").write_text("\n".join(lines), encoding="utf-8")


def run(input_h5ad: Path, output_dir: Path | None, cluster_key: str, preprocessing_dir: Path | None) -> Path:
    configure_matplotlib_fonts()
    sc.settings.verbosity = 2
    output_dir = make_output_dir(output_dir)
    adata = sc.read_h5ad(input_h5ad)
    if cluster_key not in adata.obs:
        raise ValueError(f"找不到 cluster 列：{cluster_key}")
    adata.obs["cluster"] = adata.obs[cluster_key].astype(str)

    ensure_reference_assets()
    sc.tl.rank_genes_groups(adata, groupby=cluster_key, method="wilcoxon", pts=True)
    markers_all = sc.get.rank_genes_groups_df(adata, group=None)
    markers_all.to_csv(output_dir / f"markers_all_{cluster_key}.csv", index=False)
    markers_top10 = markers_all.groupby("group", group_keys=False, observed=False).head(10)
    markers_top50 = markers_all.groupby("group", group_keys=False, observed=False).head(50)
    markers_top10.to_csv(output_dir / f"markers_top10_{cluster_key}.csv", index=False)
    markers_top50.to_csv(output_dir / f"markers_top50_{cluster_key}.csv", index=False)

    marker_profiles = build_marker_profiles("mouse", "tumor")
    marker_candidates, marker_cluster_map = rank_cluster_annotations(markers_all, marker_profiles)
    marker_candidates.to_csv(output_dir / "public_marker_database_candidates.csv", index=False)
    pd.DataFrame(
        [{"cluster": cluster, "database_top_label": label} for cluster, label in marker_cluster_map.items()]
    ).to_csv(output_dir / "public_marker_top_labels.csv", index=False)

    signature_meta = score_signatures(adata)
    signature_meta.to_csv(output_dir / "signature_gene_sets_used.csv", index=False)
    signature_summary = summarize_signatures_by_cluster(adata, cluster_key)
    signature_summary.to_csv(output_dir / "module_scores_by_cluster.csv", index=False)
    plot_signature_heatmap(signature_summary, output_dir / "module_score_heatmap_by_cluster.png")

    annotation_table = build_annotation_table(adata, cluster_key, markers_top10, marker_candidates, signature_summary)
    annotation_table.to_csv(output_dir / "cluster_annotation_suggestions.csv", index=False)
    label_map = dict(zip(annotation_table["cluster"].astype(str), annotation_table["final_label_suggestion"].astype(str)))
    adata.obs["final_annotation_suggestion"] = adata.obs[cluster_key].astype(str).map(label_map).fillna("Unresolved")

    plot_umap_categorical(adata, cluster_key, output_dir / "umap_clusters_main_resolution.png", f"{cluster_key} 聚类结果")
    plot_umap_categorical(adata, "final_annotation_suggestion", output_dir / "umap_final_annotation.png", "最终建议细胞类型/状态注释")
    plot_marker_dotplot(adata, cluster_key, output_dir / "canonical_marker_dotplot.png")
    plot_marker_violin(adata, cluster_key, markers_top10, output_dir / "top_marker_violin.png")
    plot_cell_cycle_bar(adata, cluster_key, output_dir / "cell_cycle_phase_by_cluster.png")

    score_cols = ["score_TAM_macrophage", "score_inflammatory_monocyte", "score_epithelial_kidney_like", "score_proliferation", "score_hypoxia_glycolysis", "score_interferon_response"]
    score_cols = [col for col in score_cols if col in adata.obs]
    sc.pl.umap(adata, color=score_cols, frameon=False, show=False)
    plt.savefig(output_dir / "umap_key_signature_scores.png", dpi=220, bbox_inches="tight")
    plt.close("all")

    obs_export = adata.obs.copy()
    obs_export["umap_1"] = adata.obsm["X_umap"][:, 0]
    obs_export["umap_2"] = adata.obsm["X_umap"][:, 1]
    obs_export.to_csv(output_dir / "cell_metadata_with_annotation.csv")
    adata.write_h5ad(output_dir / "processed_refined_annotated.h5ad", compression="gzip")

    if preprocessing_dir:
        copy_if_exists(preprocessing_dir / "qc_before_after.png", output_dir / "qc_before_after_from_preprocessing.png")
        copy_if_exists(preprocessing_dir / "umap_multiresolution_grid_refined.png", output_dir / "umap_multiresolution_grid_refined.png")
        copy_if_exists(preprocessing_dir / "resolution_summary.csv", output_dir / "preprocessing_resolution_summary.csv")
        copy_if_exists(preprocessing_dir / "preprocessing_summary.json", output_dir / "preprocessing_summary.json")

    summary = {
        "input_h5ad": str(input_h5ad),
        "output_dir": str(output_dir),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "cluster_key": cluster_key,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_clusters": int(adata.obs[cluster_key].nunique()),
        "main_outputs": [
            "umap_final_annotation.png",
            "canonical_marker_dotplot.png",
            "module_score_heatmap_by_cluster.png",
            "cluster_annotation_suggestions.csv",
            f"markers_all_{cluster_key}.csv",
            "中文结果解释报告.md",
        ],
    }
    (output_dir / "downstream_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(output_dir, input_h5ad, cluster_key, annotation_table, summary)

    zip_path = output_dir.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(output_dir.iterdir()):
            zf.write(path, arcname=path.name)
    desktop_zip = Path.home() / "Desktop" / zip_path.name
    if zip_path.resolve() != desktop_zip.resolve():
        shutil.copy2(zip_path, desktop_zip)
        return desktop_zip
    return zip_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5ad", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--cluster-key", default="leiden_r1p0")
    parser.add_argument("--preprocessing-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    archive = run(args.input_h5ad, args.output_dir, args.cluster_key, args.preprocessing_dir)
    print(archive)
