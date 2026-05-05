from __future__ import annotations

from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def run_literature_spatial_algorithms(
    adata: ad.AnnData,
    artifacts_dir: Path,
    spatial_key: str | None = None,
    top_gene_limit: int = 260,
) -> dict[str, Any]:
    coords, coords_source = resolve_spatial_coordinates(adata, spatial_key)
    artifacts: list[dict[str, str]] = []
    algorithm_rows = build_algorithm_rows(enabled=coords is not None)
    pd.DataFrame(algorithm_rows).to_csv(artifacts_dir / "literature_algorithm_matrix.csv", index=False)
    artifacts.append(
        artifact(
            "文献算法矩阵",
            "literature_algorithm_matrix.csv",
            "download",
            "把 8 篇空间组学文献中的核心生信思路整理成网站可运行/可追溯模块。",
        )
    )

    if coords is None or coords.shape[0] != adata.n_obs or coords.shape[1] < 2:
        return {
            "summary": {
                "enabled": False,
                "status": "未检测到空间坐标；文献算法库已接入网站，但本次数据只运行普通单细胞流程。",
                "coords_source": "未找到",
                "algorithms": algorithm_rows,
            },
            "artifacts": artifacts,
        }

    coords = np.asarray(coords[:, : min(coords.shape[1], 3)], dtype=float)
    valid = np.isfinite(coords).all(axis=1)
    if valid.sum() < max(30, int(adata.n_obs * 0.2)):
        return {
            "summary": {
                "enabled": False,
                "status": "检测到空间坐标，但有效坐标太少，暂不运行空间算法层。",
                "coords_source": coords_source,
                "algorithms": algorithm_rows,
            },
            "artifacts": artifacts,
        }

    coords_df = pd.DataFrame(coords, columns=["spatial_x", "spatial_y", "spatial_z"][: coords.shape[1]], index=adata.obs_names)
    coords_df.insert(0, "cell_id", adata.obs_names)
    coords_df["cluster"] = adata.obs["cluster"].astype(str).values if "cluster" in adata.obs else "NA"
    if "final_cell_type" in adata.obs:
        coords_df["final_cell_type"] = adata.obs["final_cell_type"].astype(str).values
    coords_df.to_csv(artifacts_dir / "literature_spatial_coordinates.csv", index=False)
    artifacts.append(artifact("空间坐标表", "literature_spatial_coordinates.csv", "download", "统一导出的空间坐标、cluster 和注释标签。"))

    grid = spatial_qc_grid(adata, coords)
    grid.to_csv(artifacts_dir / "literature_spatial_qc_grid.csv", index=False)
    plot_spatial_qc_grid(grid, artifacts_dir / "literature_spatial_qc_grid.png")
    artifacts.append(artifact("空间 QC 网格", "literature_spatial_qc_grid.png", "image", "借鉴 DBiT/Stereo-seq 的切片质控思路，按空间位置查看细胞/spot 密度和 counts。"))
    artifacts.append(artifact("空间 QC 网格表", "literature_spatial_qc_grid.csv", "download", "每个空间网格的 spot 数、counts 中位数和检测基因数。"))

    domain_df = spatial_domain_clustering(adata, coords)
    if not domain_df.empty:
        domain_df.to_csv(artifacts_dir / "literature_spatial_domains.csv", index=False)
        adata.obs["literature_spatial_domain"] = domain_df.set_index("cell_id").loc[adata.obs_names, "spatial_domain"].astype(str).values
        plot_spatial_domains(coords, adata.obs["literature_spatial_domain"].astype(str), artifacts_dir / "literature_spatial_domains.png")
        artifacts.append(artifact("空间域聚类", "literature_spatial_domains.png", "image", "用表达 PCA + 空间坐标做轻量空间域识别，吸收 Stereo-seq/DBiT/GraphST 类空间域分析思想。"))
        artifacts.append(artifact("空间域聚类表", "literature_spatial_domains.csv", "download", "每个细胞/spot 的文献算法层空间域标签。"))

    moran_df = spatial_autocorrelation_proxy(adata, coords, top_gene_limit=top_gene_limit)
    if not moran_df.empty:
        moran_df.to_csv(artifacts_dir / "literature_spatial_autocorrelation_genes.csv", index=False)
        plot_ranked_bar(moran_df.head(25), "gene", "spatial_autocorr_proxy", "空间自相关基因 proxy", artifacts_dir / "literature_spatial_autocorrelation_genes.png")
        artifacts.append(artifact("空间自相关基因", "literature_spatial_autocorrelation_genes.png", "image", "近似实现 SpatialDE/SPARK/Stereo-seq 常用空间变异基因筛选思想。"))
        artifacts.append(artifact("空间自相关基因表", "literature_spatial_autocorrelation_genes.csv", "download", "基因表达与空间近邻表达一致性的 proxy 排名。"))

    gradient_df = spatial_gradient_genes(adata, coords, candidate_genes=moran_df["gene"].head(80).tolist() if not moran_df.empty else None)
    if not gradient_df.empty:
        gradient_df.to_csv(artifacts_dir / "literature_spatial_gradient_genes.csv", index=False)
        plot_ranked_bar(gradient_df.head(25), "gene", "max_abs_gradient_corr", "空间梯度基因", artifacts_dir / "literature_spatial_gradient_genes.png")
        artifacts.append(artifact("空间梯度基因", "literature_spatial_gradient_genes.png", "image", "检测沿 X/Y/半径方向变化的基因，适合发育图谱、组织切片边界和病理梯度。"))
        artifacts.append(artifact("空间梯度基因表", "literature_spatial_gradient_genes.csv", "download", "基因表达与空间 X/Y/半径的相关性。"))

    label_column = "final_cell_type" if "final_cell_type" in adata.obs else "cluster" if "cluster" in adata.obs else None
    if label_column:
        neighbor_df = spatial_neighbor_enrichment(adata, coords, label_column)
        if not neighbor_df.empty:
            neighbor_df.to_csv(artifacts_dir / "literature_spatial_neighbor_enrichment.csv", index=False)
            plot_neighbor_heatmap(neighbor_df, artifacts_dir / "literature_spatial_neighbor_enrichment.png")
            artifacts.append(artifact("空间邻域富集", "literature_spatial_neighbor_enrichment.png", "image", "统计细胞类型/cluster 在空间近邻中的富集和回避，适合微环境解释。"))
            artifacts.append(artifact("空间邻域富集表", "literature_spatial_neighbor_enrichment.csv", "download", "每个标签周围近邻标签的观察占比、背景占比和 log2 富集。"))

    biotype_df = biotype_capture_summary(adata)
    if not biotype_df.empty:
        biotype_df.to_csv(artifacts_dir / "literature_biotype_capture_summary.csv", index=False)
        artifacts.append(artifact("基因类型捕获表", "literature_biotype_capture_summary.csv", "download", "为 snRandom-seq/Decoder-seq/SPTEdU-seq 的随机引物、非编码 RNA 和未剪接 RNA 分析保留接口。"))

    edu_df = edu_or_time_summary(adata)
    if not edu_df.empty:
        edu_df.to_csv(artifacts_dir / "literature_edu_time_summary.csv", index=False)
        artifacts.append(artifact("EdU/时间标签摘要", "literature_edu_time_summary.csv", "download", "为 SPTEdU-seq 的新生细胞追踪和时间标签分析保留接口。"))

    return {
        "summary": {
            "enabled": True,
            "status": "已运行文献空间组学算法层：空间 QC、空间域、空间自相关、空间梯度和邻域富集。",
            "coords_source": coords_source,
            "algorithms": algorithm_rows,
            "outputs": [item["filename"] for item in artifacts],
        },
        "artifacts": artifacts,
    }


def build_algorithm_rows(enabled: bool) -> list[dict[str, str]]:
    status = "本次数据已运行" if enabled else "网站已接入，等待空间坐标数据"
    return [
        {
            "paper_family": "Spatial Transcriptomics 2016 / DBiT-seq / Stereo-seq",
            "algorithm": "spatial coordinate QC and expression heatmap",
            "site_module": "literature_spatial_qc_grid",
            "status": status,
            "core_idea": "把 barcode/spot 坐标变成组织平面，按空间位置检查 counts、基因数和密度。",
        },
        {
            "paper_family": "Stereo-seq / DBiT / graph spatial workflows",
            "algorithm": "spatial domain clustering",
            "site_module": "literature_spatial_domains",
            "status": status,
            "core_idea": "组合表达 PCA 与空间坐标，得到组织域或空间亚区。",
        },
        {
            "paper_family": "SpatialDE / SPARK / Stereo-seq atlas",
            "algorithm": "spatially variable gene ranking",
            "site_module": "literature_spatial_autocorrelation_genes",
            "status": status,
            "core_idea": "检测表达在空间近邻中是否保持一致，用于寻找空间模式基因。",
        },
        {
            "paper_family": "mouse organogenesis atlas / Stereo-seq",
            "algorithm": "spatial gradient gene ranking",
            "site_module": "literature_spatial_gradient_genes",
            "status": status,
            "core_idea": "检测基因表达是否沿 X/Y/半径形成发育或病理梯度。",
        },
        {
            "paper_family": "Patho-DBiT / tissue microenvironment analysis",
            "algorithm": "neighborhood enrichment",
            "site_module": "literature_spatial_neighbor_enrichment",
            "status": status,
            "core_idea": "统计细胞状态或空间域在近邻中的富集，用于微环境解释。",
        },
        {
            "paper_family": "snRandom-seq / Decoder-seq / SPTEdU-seq",
            "algorithm": "biotype and nascent-RNA ready interface",
            "site_module": "literature_biotype_capture_summary",
            "status": "接口已接入；需要 gene_biotype、unspliced 或 EdU/time 元数据",
            "core_idea": "为非编码 RNA、内含子/未剪接 RNA、新生 RNA 和 EdU 标记分析预留标准表。",
        },
    ]


def resolve_spatial_coordinates(adata: ad.AnnData, spatial_key: str | None) -> tuple[np.ndarray | None, str]:
    if spatial_key:
        coords = coordinates_from_key(adata, spatial_key)
        if coords is not None:
            return coords, spatial_key
    for key in ("spatial", "spatial_xyz", "X_spatial"):
        if key in adata.obsm:
            return np.asarray(adata.obsm[key]), f"obsm:{key}"
    obs_candidates = [
        ("x", "y", "z"),
        ("X", "Y", "Z"),
        ("x", "y"),
        ("X", "Y"),
        ("array_col", "array_row"),
        ("imagecol", "imagerow"),
        ("pxl_col_in_fullres", "pxl_row_in_fullres"),
    ]
    for columns in obs_candidates:
        if all(column in adata.obs for column in columns):
            return adata.obs[list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(), "obs:" + ",".join(columns)
    return None, "未找到"


def coordinates_from_key(adata: ad.AnnData, key: str) -> np.ndarray | None:
    if key.startswith("obsm:"):
        obsm_key = key.split(":", 1)[1]
        if obsm_key in adata.obsm:
            return np.asarray(adata.obsm[obsm_key])
    if key.startswith("obs:"):
        columns = key.split(":", 1)[1].split(",")
        if all(column in adata.obs for column in columns):
            return adata.obs[columns].apply(pd.to_numeric, errors="coerce").to_numpy()
    return None


def spatial_qc_grid(adata: ad.AnnData, coords: np.ndarray, bins: int = 36) -> pd.DataFrame:
    frame = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1]})
    frame["total_counts"] = pd.to_numeric(adata.obs.get("total_counts", pd.Series(np.nan, index=adata.obs_names)), errors="coerce").to_numpy()
    frame["n_genes_by_counts"] = pd.to_numeric(adata.obs.get("n_genes_by_counts", pd.Series(np.nan, index=adata.obs_names)), errors="coerce").to_numpy()
    frame["x_bin"] = pd.cut(frame["x"], bins=min(bins, max(4, int(np.sqrt(len(frame)) // 2))), labels=False, duplicates="drop")
    frame["y_bin"] = pd.cut(frame["y"], bins=min(bins, max(4, int(np.sqrt(len(frame)) // 2))), labels=False, duplicates="drop")
    grouped = (
        frame.dropna(subset=["x_bin", "y_bin"])
        .groupby(["x_bin", "y_bin"], observed=False)
        .agg(
            x=("x", "median"),
            y=("y", "median"),
            spots=("x", "size"),
            median_total_counts=("total_counts", "median"),
            median_n_genes=("n_genes_by_counts", "median"),
        )
        .reset_index()
    )
    return grouped


def plot_spatial_qc_grid(grid: pd.DataFrame, output_path: Path) -> None:
    if grid.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, column, title in zip(axes, ["spots", "median_total_counts", "median_n_genes"], ["spot 密度", "counts 中位数", "基因数中位数"]):
        scatter = ax.scatter(grid["x"], grid["y"], c=grid[column], s=np.clip(grid["spots"] * 3, 20, 180), cmap="viridis", alpha=0.82)
        ax.set_title(title)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        fig.colorbar(scatter, ax=ax, shrink=0.78)
    fig.tight_layout()
    fig.savefig(output_path, dpi=230, bbox_inches="tight")
    plt.close(fig)


def spatial_domain_clustering(adata: ad.AnnData, coords: np.ndarray) -> pd.DataFrame:
    if adata.n_obs < 40:
        return pd.DataFrame()
    pca = np.asarray(adata.obsm["X_pca"][:, : min(12, adata.obsm["X_pca"].shape[1])]) if "X_pca" in adata.obsm else None
    coord_scaled = StandardScaler().fit_transform(coords[:, :2])
    if pca is not None:
        features = np.hstack([StandardScaler().fit_transform(pca), coord_scaled * 1.4])
    else:
        features = coord_scaled
    cluster_count = int(np.clip(np.sqrt(adata.n_obs / 450) + 3, 3, 10))
    labels = KMeans(n_clusters=cluster_count, random_state=7, n_init=10).fit_predict(features)
    return pd.DataFrame({"cell_id": adata.obs_names, "spatial_domain": [f"D{label}" for label in labels]})


def plot_spatial_domains(coords: np.ndarray, labels: pd.Series, output_path: Path) -> None:
    categories = pd.Categorical(labels.astype(str))
    fig, ax = plt.subplots(figsize=(8, 7))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=categories.codes, cmap="tab20", s=8, alpha=0.78, linewidths=0)
    ax.set_title("文献算法层：空间域聚类")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=label, markerfacecolor=plt.get_cmap("tab20")(idx % 20), markersize=8)
        for idx, label in enumerate(categories.categories)
    ]
    ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left", title="Spatial domain")
    fig.tight_layout()
    fig.savefig(output_path, dpi=230, bbox_inches="tight")
    plt.close(fig)


def spatial_autocorrelation_proxy(adata: ad.AnnData, coords: np.ndarray, top_gene_limit: int) -> pd.DataFrame:
    n_obs = adata.n_obs
    if n_obs < 40 or adata.n_vars < 20:
        return pd.DataFrame()
    sample_idx = sample_indices(n_obs, max_n=5200)
    X = expression_matrix(adata, sample_idx)
    variances = np.asarray(X.var(axis=0)).ravel()
    gene_idx = np.argsort(variances)[::-1][: min(top_gene_limit, X.shape[1])]
    X = X[:, gene_idx]
    genes = np.asarray(adata.var_names)[gene_idx]
    coords_sample = coords[sample_idx, :2]
    neighbors = NearestNeighbors(n_neighbors=min(9, len(sample_idx))).fit(coords_sample).kneighbors(return_distance=False)[:, 1:]
    rows: list[dict[str, Any]] = []
    for index, gene in enumerate(genes):
        values = np.asarray(X[:, index]).ravel()
        score = neighbor_correlation(values, neighbors)
        if np.isfinite(score):
            rows.append({"gene": str(gene), "spatial_autocorr_proxy": round(float(score), 5), "variance": round(float(variances[gene_idx[index]]), 5)})
    return pd.DataFrame(rows).sort_values("spatial_autocorr_proxy", ascending=False)


def spatial_gradient_genes(adata: ad.AnnData, coords: np.ndarray, candidate_genes: list[str] | None) -> pd.DataFrame:
    if not candidate_genes:
        candidate_genes = list(map(str, adata.var_names[: min(120, adata.n_vars)]))
    lookup = {str(gene): idx for idx, gene in enumerate(adata.var_names)}
    selected = [gene for gene in candidate_genes if gene in lookup][:120]
    if not selected:
        return pd.DataFrame()
    sample_idx = sample_indices(adata.n_obs, max_n=6500)
    X = expression_matrix(adata[:, selected], sample_idx)
    c = coords[sample_idx, :2]
    x = StandardScaler().fit_transform(c[:, [0]]).ravel()
    y = StandardScaler().fit_transform(c[:, [1]]).ravel()
    radius = np.sqrt(x**2 + y**2)
    rows = []
    for idx, gene in enumerate(selected):
        values = np.asarray(X[:, idx]).ravel()
        corr_x = safe_corr(values, x)
        corr_y = safe_corr(values, y)
        corr_r = safe_corr(values, radius)
        rows.append(
            {
                "gene": gene,
                "corr_x": round(corr_x, 5),
                "corr_y": round(corr_y, 5),
                "corr_radius": round(corr_r, 5),
                "max_abs_gradient_corr": round(max(abs(corr_x), abs(corr_y), abs(corr_r)), 5),
            }
        )
    return pd.DataFrame(rows).sort_values("max_abs_gradient_corr", ascending=False)


def spatial_neighbor_enrichment(adata: ad.AnnData, coords: np.ndarray, label_column: str) -> pd.DataFrame:
    labels = adata.obs[label_column].astype(str).reset_index(drop=True)
    if labels.nunique() < 2 or adata.n_obs < 30:
        return pd.DataFrame()
    sample_idx = sample_indices(adata.n_obs, max_n=9000)
    labels_sample = labels.iloc[sample_idx].reset_index(drop=True)
    coords_sample = coords[sample_idx, :2]
    n_neighbors = min(9, len(sample_idx))
    neighbor_idx = NearestNeighbors(n_neighbors=n_neighbors).fit(coords_sample).kneighbors(return_distance=False)[:, 1:]
    background = labels_sample.value_counts(normalize=True)
    rows = []
    for source in sorted(labels_sample.unique()):
        source_mask = labels_sample == source
        if source_mask.sum() == 0:
            continue
        observed = labels_sample.iloc[neighbor_idx[source_mask.to_numpy()].ravel()].value_counts(normalize=True)
        for target, obs_fraction in observed.items():
            bg = float(background.get(target, 0))
            rows.append(
                {
                    "source_label": source,
                    "neighbor_label": target,
                    "observed_fraction": round(float(obs_fraction), 5),
                    "background_fraction": round(bg, 5),
                    "log2_enrichment": round(float(np.log2((float(obs_fraction) + 1e-6) / (bg + 1e-6))), 5),
                    "source_cells": int(source_mask.sum()),
                }
            )
    return pd.DataFrame(rows)


def biotype_capture_summary(adata: ad.AnnData) -> pd.DataFrame:
    candidate_columns = [column for column in ("gene_biotype", "biotype", "feature_types", "gene_type") if column in adata.var]
    if not candidate_columns:
        return pd.DataFrame()
    column = candidate_columns[0]
    totals = np.asarray(matrix_sum(adata.X, axis=0)).ravel()
    frame = pd.DataFrame({"biotype": adata.var[column].astype(str).values, "counts": totals})
    return frame.groupby("biotype", observed=False).agg(genes=("biotype", "size"), total_signal=("counts", "sum")).reset_index().sort_values("total_signal", ascending=False)


def edu_or_time_summary(adata: ad.AnnData) -> pd.DataFrame:
    columns = [column for column in adata.obs.columns if any(token in str(column).lower() for token in ("edu", "birth", "newborn", "time", "day", "hour"))]
    if not columns:
        return pd.DataFrame()
    rows = []
    for column in columns[:8]:
        counts = adata.obs[column].astype(str).value_counts(dropna=False).head(20)
        for value, count in counts.items():
            rows.append({"metadata_column": column, "value": value, "cells": int(count)})
    return pd.DataFrame(rows)


def expression_matrix(adata: ad.AnnData, row_indices: np.ndarray) -> np.ndarray:
    X = adata.X[row_indices]
    if sparse.issparse(X):
        X = X.toarray()
    return np.asarray(X, dtype=float)


def matrix_sum(X: Any, axis: int) -> np.ndarray:
    summed = X.sum(axis=axis)
    return summed.A1 if sparse.issparse(summed) else np.asarray(summed).ravel()


def sample_indices(n_obs: int, max_n: int) -> np.ndarray:
    if n_obs <= max_n:
        return np.arange(n_obs)
    rng = np.random.default_rng(11)
    return np.sort(rng.choice(n_obs, size=max_n, replace=False))


def neighbor_correlation(values: np.ndarray, neighbors: np.ndarray) -> float:
    if np.nanstd(values) == 0:
        return float("nan")
    z = (values - np.nanmean(values)) / (np.nanstd(values) + 1e-8)
    lag = z[neighbors].mean(axis=1)
    return safe_corr(z, lag)


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 20 or np.nanstd(a[mask]) == 0 or np.nanstd(b[mask]) == 0:
        return 0.0
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def plot_ranked_bar(frame: pd.DataFrame, x_col: str, y_col: str, title: str, output_path: Path) -> None:
    if frame.empty:
        return
    plot_df = frame.sort_values(y_col, ascending=True).tail(25)
    fig, ax = plt.subplots(figsize=(8.8, max(5.5, len(plot_df) * 0.28)))
    ax.barh(plot_df[x_col].astype(str), plot_df[y_col], color="#22d3ee")
    ax.set_title(title)
    ax.set_xlabel(y_col)
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(output_path, dpi=230, bbox_inches="tight")
    plt.close(fig)


def plot_neighbor_heatmap(frame: pd.DataFrame, output_path: Path) -> None:
    if frame.empty:
        return
    table = frame.pivot_table(index="source_label", columns="neighbor_label", values="log2_enrichment", aggfunc="mean", fill_value=0)
    fig, ax = plt.subplots(figsize=(max(7, table.shape[1] * 0.55), max(5, table.shape[0] * 0.42)))
    sns.heatmap(table, cmap="vlag", center=0, ax=ax)
    ax.set_title("空间邻域 log2 富集")
    ax.set_xlabel("Neighbor label")
    ax.set_ylabel("Source label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=230, bbox_inches="tight")
    plt.close(fig)


def artifact(label: str, filename: str, kind: str, description: str) -> dict[str, str]:
    return {"label": label, "filename": filename, "kind": kind, "description": description}
