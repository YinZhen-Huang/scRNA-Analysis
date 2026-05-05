"""Refined preprocessing workflow for a single-cell RNA-seq count matrix.

The input expected here is a CSV/TSV count matrix with genes as rows and cells
as columns. The workflow starts from raw counts, performs data-driven QC,
Scrublet doublet detection, HVG selection excluding technical genes, PCA/UMAP,
and Leiden clustering across multiple resolutions.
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
from typing import Iterable

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from matplotlib import font_manager
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scrna_studio.quality_memory import apply_scrna_parameter_policy


RESOLUTIONS = [0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
S_GENES_MOUSE = [
    "Mcm5",
    "Pcna",
    "Tyms",
    "Fen1",
    "Mcm2",
    "Mcm4",
    "Rrm1",
    "Ung",
    "Gins2",
    "Mcm6",
    "Cdca7",
    "Dtl",
    "Prim1",
    "Uhrf1",
    "Mlf1ip",
    "Hells",
    "Rfc2",
    "Rpa2",
    "Nasp",
    "Rad51ap1",
    "Gmnn",
    "Wdr76",
    "Slbp",
    "Ccne2",
    "Ubr7",
    "Pold3",
    "Msh2",
    "Atad2",
    "Rad51",
    "Rrm2",
    "Cdc45",
    "Cdc6",
    "Exo1",
    "Tipin",
    "Dscc1",
    "Blm",
    "Casp8ap2",
    "Usp1",
    "Clspn",
    "Pola1",
    "Chaf1b",
    "Brip1",
    "E2f8",
]
G2M_GENES_MOUSE = [
    "Hmgb2",
    "Cdk1",
    "Nusap1",
    "Ube2c",
    "Birc5",
    "Tpx2",
    "Top2a",
    "Ndc80",
    "Cks2",
    "Nuf2",
    "Cks1b",
    "Mki67",
    "Tmpo",
    "Cenpf",
    "Tacc3",
    "Fam64a",
    "Smc4",
    "Ccnb2",
    "Ckap2l",
    "Ckap2",
    "Aurkb",
    "Bub1",
    "Kif11",
    "Anp32e",
    "Tubb4b",
    "Gtse1",
    "Kif20b",
    "Hjurp",
    "Cdca3",
    "Hn1",
    "Cdc20",
    "Ttk",
    "Cdc25c",
    "Kif2c",
    "Rangap1",
    "Ncapd2",
    "Dlgap5",
    "Cdca2",
    "Cdca8",
    "Ect2",
    "Kif23",
    "Hmmr",
    "Aurka",
    "Psrc1",
    "Anln",
    "Lbr",
    "Ckap5",
    "Cenpe",
    "Ctcf",
    "Nek2",
    "G2e3",
    "Gas2l3",
    "Cbx5",
    "Cenpa",
]


def configure_matplotlib_fonts() -> None:
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    preferred_fonts = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    for font in preferred_fonts:
        if font in available_fonts:
            plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def resolution_key(resolution: float) -> str:
    return f"leiden_r{str(resolution).replace('.', 'p')}"


def make_output_dir(output_dir: Path | None) -> Path:
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path.home() / "Desktop" / f"Tumor_refined_preprocessing_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def learned_scrna_options(input_csv: Path, adata: ad.AnnData) -> dict[str, object]:
    base_options = {
        "min_genes": 300,
        "min_cells": 3,
        "n_top_genes": 3000,
        "n_neighbors": 20,
        "n_pcs": 40,
        "leiden_resolution": 1.0,
    }
    probe = {
        "filename": input_csv.name,
        "tabular": {
            "rows_estimate": int(adata.n_vars),
            "numeric_columns": int(adata.n_obs),
        },
    }
    tissue_context = "tumor" if "tumor" in input_csv.name.lower() else ""
    return apply_scrna_parameter_policy(base_options, probe, tissue_context=tissue_context)


def learned_resolutions(options: dict[str, object]) -> list[float]:
    if isinstance(options.get("resolution_scan"), list):
        return sorted({round(float(value), 2) for value in options["resolution_scan"] if float(value) > 0})
    primary = round(float(options.get("leiden_resolution", 1.0)), 2)
    values = [0.5, 0.8, 1.0, primary, 1.5, 1.8, 2.0, 2.4]
    return sorted({round(float(value), 2) for value in values if float(value) > 0})


def quantile(values: pd.Series | np.ndarray, q: float) -> float:
    return float(np.nanquantile(np.asarray(values, dtype=float), q))


def read_count_csv(path: Path, delimiter: str | None = None) -> ad.AnnData:
    if delimiter is None:
        delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    df = pd.read_csv(path, index_col=0, sep=delimiter)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    if df.index.has_duplicates:
        df = df.groupby(df.index).sum()
    matrix = sparse.csr_matrix(df.T.to_numpy(dtype=np.float32, copy=True))
    adata = ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(index=df.columns),
        var=pd.DataFrame(index=df.index),
    )
    adata.var_names_make_unique()
    adata.obs_names_make_unique()
    return adata


def add_qc_flags(adata: ad.AnnData) -> None:
    var_names = adata.var_names.astype(str)
    adata.var["mt"] = var_names.str.startswith(("mt-", "Mt-", "MT-", "mt."))
    adata.var["ribo"] = var_names.str.match(r"^(Rpl|Rps|RPL|RPS)")
    adata.var["hb"] = var_names.str.match(r"^(Hba|Hbb|HBA|HBB|Hbq|HBQ)")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo", "hb"], inplace=True, percent_top=None)


def choose_qc_thresholds(adata: ad.AnnData) -> dict[str, float]:
    obs = adata.obs
    max_pct_mt = min(12.0, max(6.0, quantile(obs["pct_counts_mt"], 0.995)))
    max_pct_ribo = min(30.0, max(18.0, quantile(obs["pct_counts_ribo"], 0.999)))
    return {
        "min_counts": max(500.0, math.floor(quantile(obs["total_counts"], 0.005))),
        "min_genes": max(300.0, math.floor(quantile(obs["n_genes_by_counts"], 0.005))),
        "max_counts": math.ceil(quantile(obs["total_counts"], 0.999)),
        "max_genes": math.ceil(quantile(obs["n_genes_by_counts"], 0.999)),
        "max_pct_mt": round(max_pct_mt, 3),
        "max_pct_ribo": round(max_pct_ribo, 3),
        "max_pct_hb": 5.0,
    }


def apply_basic_qc(adata: ad.AnnData, thresholds: dict[str, float]) -> pd.DataFrame:
    obs = adata.obs.copy()
    obs["pass_min_counts"] = obs["total_counts"] >= thresholds["min_counts"]
    obs["pass_min_genes"] = obs["n_genes_by_counts"] >= thresholds["min_genes"]
    obs["pass_max_counts"] = obs["total_counts"] <= thresholds["max_counts"]
    obs["pass_max_genes"] = obs["n_genes_by_counts"] <= thresholds["max_genes"]
    obs["pass_mt"] = obs["pct_counts_mt"] <= thresholds["max_pct_mt"]
    obs["pass_ribo"] = obs["pct_counts_ribo"] <= thresholds["max_pct_ribo"]
    obs["pass_hb"] = obs["pct_counts_hb"] <= thresholds["max_pct_hb"]
    flag_cols = [
        "pass_min_counts",
        "pass_min_genes",
        "pass_max_counts",
        "pass_max_genes",
        "pass_mt",
        "pass_ribo",
        "pass_hb",
    ]
    obs["pass_basic_qc"] = obs[flag_cols].all(axis=1)
    fail_reasons = []
    for _, row in obs.iterrows():
        reasons = [col.replace("pass_", "") for col in flag_cols if not bool(row[col])]
        fail_reasons.append(";".join(reasons) if reasons else "pass")
    obs["basic_qc_fail_reason"] = fail_reasons
    return obs


def run_scrublet(adata: ad.AnnData) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    try:
        import scrublet as scr

        scrub = scr.Scrublet(adata.X, expected_doublet_rate=0.06, random_state=0)
        scores, predicted = scrub.scrub_doublets(
            min_counts=2,
            min_cells=3,
            min_gene_variability_pctl=85,
            n_prin_comps=min(30, max(2, adata.n_obs - 1)),
            verbose=False,
        )
        scores = np.asarray(scores, dtype=float)
        predicted = np.asarray(predicted, dtype=bool)
        auto_rate = float(predicted.mean()) if predicted.size else 0.0
        method = "scrublet_auto"
        threshold = getattr(scrub, "threshold_", None)
        if auto_rate == 0.0 or auto_rate > 0.12:
            threshold = float(np.nanquantile(scores, 0.94))
            predicted = scores >= threshold
            method = "scrublet_score_top_6_percent_fallback"
        info = {
            "available": True,
            "method": method,
            "threshold": None if threshold is None else float(threshold),
            "auto_doublet_rate": auto_rate,
            "final_doublet_rate": float(predicted.mean()),
        }
        return scores, predicted, info
    except Exception as exc:
        obs = adata.obs
        log_counts = np.log1p(obs["total_counts"].to_numpy(dtype=float))
        log_genes = np.log1p(obs["n_genes_by_counts"].to_numpy(dtype=float))
        score = (
            (log_counts - np.nanmean(log_counts)) / (np.nanstd(log_counts) + 1e-9)
            + (log_genes - np.nanmean(log_genes)) / (np.nanstd(log_genes) + 1e-9)
        )
        score = (score - np.nanmin(score)) / (np.nanmax(score) - np.nanmin(score) + 1e-9)
        threshold = float(np.nanquantile(score, 0.94))
        predicted = score >= threshold
        return score, predicted, {
            "available": False,
            "method": "qc_high_count_gene_proxy_top_6_percent",
            "threshold": threshold,
            "error": str(exc),
            "final_doublet_rate": float(predicted.mean()),
        }


def score_cell_cycle(adata: ad.AnnData) -> dict[str, object]:
    s_genes = [gene for gene in S_GENES_MOUSE if gene in adata.var_names]
    g2m_genes = [gene for gene in G2M_GENES_MOUSE if gene in adata.var_names]
    if len(s_genes) < 5 or len(g2m_genes) < 5:
        return {
            "enabled": False,
            "reason": "匹配到的细胞周期基因太少，没有强行打分。",
            "s_genes": len(s_genes),
            "g2m_genes": len(g2m_genes),
        }
    sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes, g2m_genes=g2m_genes)
    return {
        "enabled": True,
        "s_genes": len(s_genes),
        "g2m_genes": len(g2m_genes),
        "note": "只打分和可视化，未默认回归掉；肿瘤样本中细胞周期可能是真实生物学差异。",
    }


def plot_qc_before_after(before: pd.DataFrame, after: pd.DataFrame, output_path: Path) -> None:
    metrics = [
        ("total_counts", "总 UMI/counts"),
        ("n_genes_by_counts", "检测基因数"),
        ("pct_counts_mt", "线粒体比例 (%)"),
        ("pct_counts_ribo", "核糖体比例 (%)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=180)
    for ax, (column, title) in zip(axes.ravel(), metrics):
        ax.hist(before[column], bins=45, alpha=0.45, label="过滤前", color="#94a3b8")
        ax.hist(after[column], bins=45, alpha=0.65, label="过滤后", color="#2563eb")
        ax.set_title(title, fontsize=12, weight="bold")
        ax.set_xlabel(column)
        ax.set_ylabel("细胞数")
        ax.legend(frameon=False)
    fig.suptitle("精细前处理 QC：过滤前后对比", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_scrublet(scores: Iterable[float], predicted: Iterable[bool], output_path: Path) -> None:
    scores = np.asarray(list(scores), dtype=float)
    predicted = np.asarray(list(predicted), dtype=bool)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
    ax.hist(scores[~predicted], bins=45, color="#2563eb", alpha=0.75, label="保留细胞")
    ax.hist(scores[predicted], bins=45, color="#ef4444", alpha=0.75, label="疑似 doublet")
    ax.set_title("Scrublet doublet 分数", fontsize=13, weight="bold")
    ax.set_xlabel("doublet score")
    ax.set_ylabel("细胞数")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_umap_clusters(adata: ad.AnnData, key: str, output_path: Path) -> None:
    coords = np.asarray(adata.obsm["X_umap"])
    labels = adata.obs[key].astype(str)
    categories = sorted(labels.unique(), key=lambda value: int(value) if value.isdigit() else value)
    palette = sns.color_palette("tab20", min(20, max(1, len(categories))))
    if len(categories) > 20:
        palette = sns.color_palette("husl", len(categories))
    color_map = {category: palette[idx % len(palette)] for idx, category in enumerate(categories)}

    fig, ax = plt.subplots(figsize=(8, 7), dpi=220)
    for category in categories:
        mask = labels.to_numpy() == category
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=8,
            linewidths=0,
            alpha=0.86,
            c=[color_map[category]],
            label=category,
        )
    for category in categories:
        mask = labels.to_numpy() == category
        centroid = np.median(coords[mask], axis=0)
        ax.text(
            centroid[0],
            centroid[1],
            category,
            ha="center",
            va="center",
            fontsize=9,
            weight="bold",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "white",
                "edgecolor": "#cbd5e1",
                "alpha": 0.84,
            },
        )
    ax.set_title(key.replace("_", " "), fontsize=13, weight="bold")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.12)
    if len(categories) <= 18:
        ax.legend(title="cluster", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_grid(image_paths: list[Path], output_path: Path) -> None:
    n_images = len(image_paths)
    n_cols = min(3, n_images)
    n_rows = math.ceil(n_images / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5.2 * n_rows), dpi=180)
    axes = np.array(axes).reshape(-1)
    for ax, image_path in zip(axes, image_paths):
        ax.imshow(plt.imread(image_path))
        ax.set_title(image_path.stem.replace("umap_", "").replace("_", " "), fontsize=11)
        ax.axis("off")
    for ax in axes[n_images:]:
        ax.axis("off")
    fig.suptitle("精细前处理后：多分辨率 Leiden 聚类 UMAP", fontsize=16, weight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_scanpy_umap(adata: ad.AnnData, color: str | list[str], output_path: Path) -> None:
    sc.pl.umap(adata, color=color, frameon=False, show=False)
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close("all")


def export_markers(adata: ad.AnnData, groupby: str, output_dir: Path) -> None:
    sc.tl.rank_genes_groups(adata, groupby=groupby, method="wilcoxon", pts=True)
    groups = list(adata.uns["rank_genes_groups"]["names"].dtype.names)
    rows = []
    for group in groups:
        names = adata.uns["rank_genes_groups"]["names"][group]
        scores = adata.uns["rank_genes_groups"]["scores"][group]
        logfc = adata.uns["rank_genes_groups"]["logfoldchanges"][group]
        pvals_adj = adata.uns["rank_genes_groups"]["pvals_adj"][group]
        for rank, (name, score, fold_change, p_adj) in enumerate(zip(names[:50], scores[:50], logfc[:50], pvals_adj[:50]), 1):
            rows.append(
                {
                    "cluster": group,
                    "rank": rank,
                    "gene": name,
                    "score": float(score),
                    "logfoldchange": float(fold_change),
                    "pvals_adj": float(p_adj),
                }
            )
    marker_df = pd.DataFrame(rows)
    marker_df.to_csv(output_dir / f"markers_top50_{groupby}.csv", index=False)
    marker_df.query("rank <= 10").to_csv(output_dir / f"markers_top10_{groupby}.csv", index=False)


def write_readme(output_dir: Path, summary: dict[str, object]) -> None:
    lines = [
        "# Tumor3-12-1 精细前处理结果",
        "",
        "这次不是复用旧 h5ad，而是从原始 CSV 的 raw counts 重新开始。",
        "",
        "## 这版做了什么",
        "",
        "- 重新读取 raw counts，并保留到 `processed_refined.h5ad` 的 `counts` layer。",
        "- 计算每个细胞的 counts、检测基因数、线粒体比例、核糖体比例、血红蛋白比例。",
        "- 用数据分布自动给出 QC 阈值，而不是硬套一个固定模板。",
        "- 使用 Scrublet 识别疑似 doublet；如果自动阈值异常，会保守改用 doublet score top 6%。",
        "- 过滤后重新 normalize、log1p、选择 HVG，并排除线粒体/核糖体/血红蛋白基因参与 PCA。",
        "- 重新计算 PCA、邻居图、UMAP，并输出多分辨率 Leiden 聚类。",
        "- 细胞周期只做打分和可视化，不默认回归掉，因为肿瘤细胞周期可能是真实生物学信号。",
        "",
        "## 核心数字",
        "",
        f"- 原始细胞数：{summary['n_cells_raw']}",
        f"- 基础 QC 后细胞数：{summary['n_cells_after_basic_qc']}",
        f"- 疑似 doublet 数：{summary['n_doublets']}",
        f"- 最终保留细胞数：{summary['n_cells_final']}",
        f"- 最终保留基因数：{summary['n_genes_final']}",
        f"- HVG 数：{summary['n_hvg_refined']}",
        "",
        "## 怎么选分辨率",
        "",
        "- `leiden_r0p3/r0p5`：适合看大类细胞群。",
        "- `leiden_r0p8/r1p0/r1p2`：通常适合继续做 marker 和细胞类型注释。",
        "- `leiden_r1p5/r2p0`：适合找亚群，但要小心过度切分。",
        "",
        "## 重要提醒",
        "",
        "这版比上一版严格很多，但它仍然不是 1:1 文献复刻。因为目前只有表达矩阵，没有 CellRanger 原始输出、empty droplets、样本批次信息和人工 marker 审核，所以 ambient RNA 去污染和批次校正只能做提示，不能硬做。",
        "",
    ]
    (output_dir / "结果说明.md").write_text("\n".join(lines), encoding="utf-8")


def run(input_csv: Path, output_dir: Path | None) -> Path:
    configure_matplotlib_fonts()
    sc.settings.verbosity = 2
    output_dir = make_output_dir(output_dir)

    adata = read_count_csv(input_csv)
    learned_options = learned_scrna_options(input_csv, adata)
    resolutions = learned_resolutions(learned_options)
    add_qc_flags(adata)
    raw_obs = adata.obs.copy()
    raw_obs.to_csv(output_dir / "qc_metrics_raw_cells.csv")

    thresholds = choose_qc_thresholds(adata)
    thresholds["min_genes"] = max(float(thresholds["min_genes"]), float(learned_options.get("min_genes", 300)))
    if "max_pct_mt" in learned_options:
        thresholds["max_pct_mt"] = float(learned_options["max_pct_mt"])
    decisions = apply_basic_qc(adata, thresholds)
    basic_mask = decisions["pass_basic_qc"].to_numpy(dtype=bool)
    adata_basic = adata[basic_mask].copy()

    scores, predicted_doublets, scrublet_info = run_scrublet(adata_basic)
    adata_basic.obs["doublet_score"] = scores
    adata_basic.obs["predicted_doublet"] = predicted_doublets
    decisions["doublet_score"] = np.nan
    decisions["predicted_doublet"] = False
    decisions.loc[adata_basic.obs_names, "doublet_score"] = scores
    decisions.loc[adata_basic.obs_names, "predicted_doublet"] = predicted_doublets
    remove_doublets = bool(learned_options.get("remove_doublets", True))
    decisions["pass_refined_qc"] = decisions["pass_basic_qc"] & (~decisions["predicted_doublet"] if remove_doublets else True)
    decisions.to_csv(output_dir / "qc_decisions_by_cell.csv")

    plot_scrublet(scores, predicted_doublets, output_dir / "scrublet_doublet_scores.png")

    scrublet_info["removed_from_embedding"] = remove_doublets
    adata_refined = adata_basic[~predicted_doublets].copy() if remove_doublets else adata_basic.copy()
    sc.pp.filter_genes(adata_refined, min_cells=int(learned_options.get("min_cells", 3)))
    add_qc_flags(adata_refined)
    adata_refined.layers["counts"] = adata_refined.X.copy()

    sc.pp.normalize_total(adata_refined, target_sum=1e4)
    sc.pp.log1p(adata_refined)
    adata_refined.raw = adata_refined
    plot_qc_before_after(raw_obs, adata_refined.obs, output_dir / "qc_before_after.png")

    learned_n_hvg = int(learned_options.get("n_top_genes", 3000))
    sc.pp.highly_variable_genes(adata_refined, n_top_genes=min(learned_n_hvg, adata_refined.n_vars - 1), flavor="seurat", subset=False)
    technical_gene_mask = adata_refined.var["mt"] | adata_refined.var["ribo"] | adata_refined.var["hb"]
    adata_refined.var["highly_variable_refined"] = adata_refined.var["highly_variable"] & ~technical_gene_mask
    if int(adata_refined.var["highly_variable_refined"].sum()) < 1500:
        adata_refined.var["highly_variable_refined"] = adata_refined.var["highly_variable"]

    cycle_summary = score_cell_cycle(adata_refined)

    embedding_adata = adata_refined[:, adata_refined.var["highly_variable_refined"]].copy()
    sc.pp.scale(embedding_adata, max_value=10)
    requested_pcs = int(learned_options.get("n_pcs", 40))
    requested_neighbors = int(learned_options.get("n_neighbors", 20))
    n_comps = min(max(50, requested_pcs), embedding_adata.n_obs - 1, embedding_adata.n_vars - 1)
    sc.tl.pca(embedding_adata, n_comps=n_comps, svd_solver="arpack", random_state=0)
    n_pcs = min(requested_pcs, n_comps)
    sc.pp.neighbors(embedding_adata, n_neighbors=min(requested_neighbors, embedding_adata.n_obs - 1), n_pcs=n_pcs)
    sc.tl.umap(
        embedding_adata,
        min_dist=float(learned_options.get("umap_min_dist", 0.35)),
        spread=float(learned_options.get("umap_spread", 1.0)),
        random_state=0,
    )

    adata_refined.obsm["X_pca"] = embedding_adata.obsm["X_pca"].copy()
    adata_refined.obsm["X_umap"] = embedding_adata.obsm["X_umap"].copy()
    adata_refined.uns["pca"] = embedding_adata.uns["pca"].copy()
    adata_refined.uns["neighbors"] = embedding_adata.uns["neighbors"].copy()
    if "connectivities" in embedding_adata.obsp:
        adata_refined.obsp["connectivities"] = embedding_adata.obsp["connectivities"].copy()
    if "distances" in embedding_adata.obsp:
        adata_refined.obsp["distances"] = embedding_adata.obsp["distances"].copy()

    label_table = pd.DataFrame(index=adata_refined.obs_names)
    count_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    image_paths: list[Path] = []
    for resolution in resolutions:
        key = resolution_key(resolution)
        sc.tl.leiden(
            embedding_adata,
            resolution=resolution,
            key_added=key,
            flavor="igraph",
            n_iterations=2,
            directed=False,
            random_state=0,
        )
        adata_refined.obs[key] = embedding_adata.obs[key].astype(str).values
        label_table[key] = adata_refined.obs[key].astype(str)
        counts = adata_refined.obs[key].value_counts().sort_index(key=lambda index: index.astype(int))
        for cluster, count in counts.items():
            count_rows.append(
                {
                    "resolution": resolution,
                    "cluster": cluster,
                    "cell_count": int(count),
                    "fraction": float(count / adata_refined.n_obs),
                }
            )
        summary_rows.append(
            {
                "resolution": resolution,
                "n_clusters": int(counts.shape[0]),
                "min_cluster_size": int(counts.min()),
                "median_cluster_size": float(counts.median()),
                "max_cluster_size": int(counts.max()),
                "clusters_below_30_cells": int((counts < 30).sum()),
            }
        )
        image_path = output_dir / f"umap_{key}.png"
        plot_umap_clusters(adata_refined, key, image_path)
        image_paths.append(image_path)

    stability_rows: list[dict[str, object]] = []
    for left, right in zip(resolutions, resolutions[1:]):
        left_key = resolution_key(left)
        right_key = resolution_key(right)
        stability_rows.append(
            {
                "resolution_left": left,
                "resolution_right": right,
                "NMI": float(normalized_mutual_info_score(label_table[left_key], label_table[right_key])),
                "ARI": float(adjusted_rand_score(label_table[left_key], label_table[right_key])),
            }
        )

    label_table.index.name = "cell_id"
    label_table.to_csv(output_dir / "cluster_labels_by_cell.csv")
    pd.DataFrame(count_rows).to_csv(output_dir / "cluster_counts_long.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(output_dir / "resolution_summary.csv", index=False)
    pd.DataFrame(stability_rows).to_csv(output_dir / "adjacent_resolution_stability.csv", index=False)
    plot_grid(image_paths, output_dir / "umap_multiresolution_grid_refined.png")
    plot_scanpy_umap(
        adata_refined,
        ["total_counts", "n_genes_by_counts", "pct_counts_mt", "doublet_score"],
        output_dir / "umap_qc_refined.png",
    )
    if cycle_summary.get("enabled"):
        plot_scanpy_umap(adata_refined, ["S_score", "G2M_score", "phase"], output_dir / "umap_cell_cycle_scores.png")

    learned_resolution_key = resolution_key(float(learned_options.get("leiden_resolution", 1.0)))
    chosen_key = learned_resolution_key if learned_resolution_key in adata_refined.obs else resolution_key(resolutions[-1])
    export_markers(adata_refined, chosen_key, output_dir)
    adata_refined.obs.to_csv(output_dir / "cell_metadata_refined.csv")
    adata_refined.write_h5ad(output_dir / "processed_refined.h5ad", compression="gzip")

    summary = {
        "input_csv": str(input_csv),
        "output_dir": str(output_dir),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_cells_raw": int(adata.n_obs),
        "n_genes_raw": int(adata.n_vars),
        "n_cells_after_basic_qc": int(adata_basic.n_obs),
        "n_doublets": int(np.asarray(predicted_doublets).sum()),
        "n_cells_final": int(adata_refined.n_obs),
        "n_genes_final": int(adata_refined.n_vars),
        "n_hvg_initial": int(adata_refined.var["highly_variable"].sum()),
        "n_hvg_refined": int(adata_refined.var["highly_variable_refined"].sum()),
        "thresholds": thresholds,
        "scrublet": scrublet_info,
        "cell_cycle": cycle_summary,
        "learned_agent_policy": learned_options,
        "resolutions": resolutions,
        "chosen_marker_resolution": chosen_key,
        "note": "没有 CellRanger empty droplets 和样本批次信息，因此没有强行做 ambient RNA 去污染或 batch correction。",
    }
    (output_dir / "preprocessing_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "qc_thresholds.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=2), encoding="utf-8")
    write_readme(output_dir, summary)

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
    parser.add_argument("--input", required=True, type=Path, help="Raw count CSV/TSV file.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output folder. Defaults to Desktop.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    archive = run(args.input, args.output_dir)
    print(archive)
