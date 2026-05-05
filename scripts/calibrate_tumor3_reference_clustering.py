"""Calibrate Tumor3 scRNA clustering against a human reference UMAP image.

This script fixes a specific training failure mode: treating "stricter" as
monotonically larger HVG/PC/neighborhood/resolution values. A reference UMAP is
supervision for topology and cluster granularity, so it should produce a
reference-calibrated policy that can override the generic strictness ratchet.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib import font_manager
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scrna_studio.quality_memory import load_parameter_policy, save_parameter_policy


REFERENCE_TARGET_CLUSTERS = 9
RESOLUTIONS = [0.4, 0.5, 0.6, 0.8, 1.0, 1.2]


@dataclass(frozen=True)
class EmbeddingConfig:
    name: str
    min_genes: int
    max_pct_mt: float
    n_top_genes: int
    n_pcs: int
    n_neighbors: int
    umap_min_dist: float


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
        output_dir = Path.home() / "Desktop" / f"Tumor_reference_calibration_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "candidate_umaps").mkdir(exist_ok=True)
    return output_dir


def read_count_csv(path: Path) -> ad.AnnData:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    df = pd.read_csv(path, index_col=0, sep=delimiter)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    if df.index.has_duplicates:
        df = df.groupby(df.index).sum()
    adata = ad.AnnData(
        X=sparse.csr_matrix(df.T.to_numpy(dtype=np.float32, copy=True)),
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


def candidate_configs() -> list[EmbeddingConfig]:
    return [
        EmbeddingConfig("seurat_dim10_mg200_hvg2000_p10_nn10_md03", 200, 12.0, 2000, 10, 10, 0.30),
        EmbeddingConfig("seurat_dim10_mg200_hvg2000_p10_nn15_md03", 200, 12.0, 2000, 10, 15, 0.30),
        EmbeddingConfig("seurat_dim10_mg200_hvg2000_p10_nn20_md03", 200, 12.0, 2000, 10, 20, 0.30),
        EmbeddingConfig("seurat_dim15_mg200_hvg2000_p15_nn15_md03", 200, 12.0, 2000, 15, 15, 0.30),
        EmbeddingConfig("balanced_dim10_mg300_hvg2000_p10_nn10_md03", 300, 10.0, 2000, 10, 10, 0.30),
        EmbeddingConfig("balanced_dim15_mg300_hvg2000_p15_nn15_md03", 300, 10.0, 2000, 15, 15, 0.30),
        EmbeddingConfig("seurat_mg200_hvg2000_p20_nn10_md03", 200, 12.0, 2000, 20, 10, 0.30),
        EmbeddingConfig("seurat_mg200_hvg2000_p20_nn15_md03", 200, 12.0, 2000, 20, 15, 0.30),
        EmbeddingConfig("seurat_mg200_hvg3000_p30_nn15_md03", 200, 12.0, 3000, 30, 15, 0.30),
        EmbeddingConfig("balanced_mg300_hvg2000_p20_nn10_md03", 300, 10.0, 2000, 20, 10, 0.30),
        EmbeddingConfig("balanced_mg300_hvg2000_p20_nn15_md03", 300, 10.0, 2000, 20, 15, 0.30),
        EmbeddingConfig("balanced_mg300_hvg3000_p30_nn15_md03", 300, 10.0, 3000, 30, 15, 0.30),
        EmbeddingConfig("balanced_mg300_hvg3000_p30_nn20_md035", 300, 10.0, 3000, 30, 20, 0.35),
        EmbeddingConfig("strict_mg500_hvg3000_p30_nn15_md03", 500, 6.0, 3000, 30, 15, 0.30),
        EmbeddingConfig("strict_mg500_hvg4000_p50_nn28_md035", 500, 6.0, 4000, 50, 28, 0.35),
    ]


def prepare_embedding(raw: ad.AnnData, config: EmbeddingConfig) -> ad.AnnData:
    adata = raw.copy()
    max_genes = float(np.nanquantile(adata.obs["n_genes_by_counts"], 0.999))
    max_counts = float(np.nanquantile(adata.obs["total_counts"], 0.999))
    mask = (
        (adata.obs["n_genes_by_counts"] >= config.min_genes)
        & (adata.obs["pct_counts_mt"] <= config.max_pct_mt)
        & (adata.obs["n_genes_by_counts"] <= max_genes)
        & (adata.obs["total_counts"] <= max_counts)
    )
    adata = adata[mask.to_numpy(dtype=bool)].copy()
    sc.pp.filter_genes(adata, min_cells=3)
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata

    sc.pp.highly_variable_genes(adata, n_top_genes=min(config.n_top_genes, adata.n_vars - 1), flavor="seurat", subset=False)
    technical = adata.var["mt"] | adata.var["ribo"] | adata.var["hb"]
    adata.var["highly_variable_reference"] = adata.var["highly_variable"] & ~technical
    if int(adata.var["highly_variable_reference"].sum()) < 1500:
        adata.var["highly_variable_reference"] = adata.var["highly_variable"]

    embedding = adata[:, adata.var["highly_variable_reference"]].copy()
    sc.pp.scale(embedding, max_value=10)
    n_comps = min(max(config.n_pcs, 30), embedding.n_obs - 1, embedding.n_vars - 1)
    sc.tl.pca(embedding, n_comps=n_comps, svd_solver="arpack", random_state=0)
    sc.pp.neighbors(embedding, n_neighbors=min(config.n_neighbors, embedding.n_obs - 1), n_pcs=min(config.n_pcs, n_comps))
    sc.tl.umap(embedding, min_dist=config.umap_min_dist, spread=1.0, random_state=0)

    adata.obsm["X_pca"] = embedding.obsm["X_pca"].copy()
    adata.obsm["X_umap"] = embedding.obsm["X_umap"].copy()
    adata.uns["pca"] = embedding.uns["pca"].copy()
    adata.uns["neighbors"] = embedding.uns["neighbors"].copy()
    if "connectivities" in embedding.obsp:
        adata.obsp["connectivities"] = embedding.obsp["connectivities"].copy()
    if "distances" in embedding.obsp:
        adata.obsp["distances"] = embedding.obsp["distances"].copy()
    return adata


def score_labels(adata: ad.AnnData, labels: pd.Series, raw_cells: int) -> dict[str, float]:
    counts = labels.value_counts()
    n_clusters = int(counts.shape[0])
    cluster_count_score = max(0.0, 1.0 - abs(n_clusters - REFERENCE_TARGET_CLUSTERS) / 6.0)
    preserve_score = min(1.0, adata.n_obs / max(raw_cells, 1))
    tiny_clusters = int((counts < 20).sum())
    tiny_score = max(0.0, 1.0 - max(0, tiny_clusters - 3) / 4.0)

    coords = np.asarray(adata.obsm["X_umap"])
    sample_size = min(1800, coords.shape[0])
    rng = np.random.default_rng(0)
    sample_idx = rng.choice(coords.shape[0], size=sample_size, replace=False) if coords.shape[0] > sample_size else np.arange(coords.shape[0])
    sampled_labels = labels.to_numpy()[sample_idx]
    if len(np.unique(sampled_labels)) > 1:
        sil = float(silhouette_score(coords[sample_idx], sampled_labels))
    else:
        sil = -1.0
    silhouette_component = max(0.0, min(1.0, (sil + 0.1) / 0.6))

    try:
        island_labels = KMeans(n_clusters=2, random_state=0, n_init=10).fit_predict(coords[sample_idx])
        island_sil = float(silhouette_score(coords[sample_idx], island_labels))
    except Exception:
        island_sil = 0.0
    two_island_score = max(0.0, min(1.0, island_sil / 0.7))

    score = (
        0.34 * cluster_count_score
        + 0.22 * silhouette_component
        + 0.18 * two_island_score
        + 0.16 * preserve_score
        + 0.10 * tiny_score
    )
    if n_clusters > 12:
        score -= min(0.25, (n_clusters - 12) * 0.04)

    return {
        "score": round(float(score), 6),
        "n_clusters": float(n_clusters),
        "n_cells": float(adata.n_obs),
        "silhouette": round(float(sil), 6),
        "two_island_silhouette": round(float(island_sil), 6),
        "cluster_count_score": round(float(cluster_count_score), 6),
        "preserve_score": round(float(preserve_score), 6),
        "tiny_clusters_below_20": float(tiny_clusters),
        "min_cluster_size": float(counts.min()),
        "median_cluster_size": round(float(counts.median()), 3),
        "max_cluster_size": float(counts.max()),
    }


def plot_umap(adata: ad.AnnData, label_key: str, output_path: Path, title: str) -> None:
    coords = np.asarray(adata.obsm["X_umap"])
    labels = adata.obs[label_key].astype(str)
    categories = sorted(labels.unique(), key=lambda value: int(value) if value.isdigit() else value)
    palette = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=180)
    for index, category in enumerate(categories):
        mask = labels == category
        ax.scatter(coords[mask, 0], coords[mask, 1], s=5, alpha=0.88, color=palette(index % 10), linewidths=0, label=category)
    ax.set_title(title, fontsize=12, weight="bold")
    ax.set_xlabel("umap_1")
    ax.set_ylabel("umap_2")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(markerscale=2, fontsize=7, frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_top_grid(paths: list[Path], output_path: Path) -> None:
    import matplotlib.image as mpimg

    n = len(paths)
    n_cols = min(3, n)
    n_rows = math.ceil(n / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows), dpi=160)
    axes = np.asarray(axes).reshape(-1)
    for ax, path in zip(axes, paths):
        ax.imshow(mpimg.imread(path))
        ax.set_title(path.stem, fontsize=9)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Reference-calibrated candidate UMAPs", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def update_reference_policy(best: dict[str, Any], reference_image: Path, output_dir: Path) -> None:
    policy = load_parameter_policy()
    profile = {
        "reference_calibrated": True,
        "reference_name": "Tumor-0312-1 human standard UMAP",
        "reference_image": str(reference_image),
        "calibration_output_dir": str(output_dir),
        "calibration_score": best["score"],
        "target_cluster_count": REFERENCE_TARGET_CLUSTERS,
        "min_genes": int(best["min_genes"]),
        "min_cells": 3,
        "max_pct_mt": float(best["max_pct_mt"]),
        "remove_doublets": False,
        "n_top_genes": int(best["n_top_genes"]),
        "n_neighbors": int(best["n_neighbors"]),
        "n_pcs": int(best["n_pcs"]),
        "leiden_resolution": float(best["resolution"]),
        "umap_min_dist": float(best["umap_min_dist"]),
        "umap_spread": 1.0,
        "resolution_scan": RESOLUTIONS,
        "reason": "human-reference-calibrated Tumor3 policy; topology and cluster granularity override blind strictness ratchet",
    }
    policy.setdefault("scrna", {})["tumor3_reference_calibrated"] = profile
    policy.setdefault("quality_rules", {}).update(
        {
            "prefer_reference_calibrated_clustering_when_available": True,
            "strictness_is_not_monotonic_resolution": True,
            "optimize_cluster_topology_against_reference_when_available": True,
        }
    )
    rejected = policy.setdefault("rejected_parameter_sets", [])
    if not any(isinstance(item, dict) and item.get("name") == "blind_strictness_as_clustering_accuracy" for item in rejected):
        rejected.append(
            {
                "name": "blind_strictness_as_clustering_accuracy",
                "params": {"n_top_genes": 4000, "n_neighbors": 28, "n_pcs": 50, "leiden_resolution": 1.25},
                "reason": "Human reference UMAP showed that blindly increasing HVG/PC/neighborhood/resolution can move clustering away from the accepted Tumor3 topology.",
                "rejected_at": datetime.now().date().isoformat(),
            }
        )
    save_parameter_policy(policy)


def run(input_csv: Path, reference_image: Path, output_dir: Path | None, update_policy: bool) -> Path:
    configure_matplotlib_fonts()
    sc.settings.verbosity = 1
    output_dir = make_output_dir(output_dir)
    if reference_image.exists():
        shutil.copy2(reference_image, output_dir / "reference_standard_umap.png")

    raw = read_count_csv(input_csv)
    add_qc_flags(raw)
    raw_cells = raw.n_obs
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_adata: ad.AnnData | None = None

    for config in candidate_configs():
        adata = prepare_embedding(raw, config)
        for resolution in RESOLUTIONS:
            key = f"leiden_r{str(resolution).replace('.', 'p')}"
            sc.tl.leiden(adata, resolution=resolution, key_added=key, flavor="igraph", n_iterations=2, directed=False, random_state=0)
            metrics = score_labels(adata, adata.obs[key].astype(str), raw_cells)
            row = {**asdict(config), "resolution": resolution, "cluster_key": key, **metrics}
            rows.append(row)
            plot_path = output_dir / "candidate_umaps" / f"{config.name}_r{str(resolution).replace('.', 'p')}.png"
            plot_umap(adata, key, plot_path, f"{config.name} | r={resolution} | score={metrics['score']}")
            row["plot_path"] = str(plot_path)
            if best is None or float(row["score"]) > float(best["score"]):
                best = row
                best_adata = adata.copy()
                best_adata.obs["reference_cluster"] = best_adata.obs[key].astype(str).values

    if best is None or best_adata is None:
        raise RuntimeError("No calibration candidate completed.")

    scores = pd.DataFrame(rows).sort_values("score", ascending=False)
    scores.to_csv(output_dir / "candidate_scores.csv", index=False)
    top_paths = [Path(path) for path in scores["plot_path"].head(9).tolist()]
    plot_top_grid(top_paths, output_dir / "top_candidate_umap_grid.png")
    shutil.copy2(Path(str(best["plot_path"])), output_dir / "best_reference_calibrated_umap.png")

    best_adata.write_h5ad(output_dir / "processed_reference_calibrated.h5ad", compression="gzip")
    best_adata.obs[["reference_cluster"]].to_csv(output_dir / "reference_cluster_labels_by_cell.csv")

    summary = {
        "input_csv": str(input_csv),
        "reference_image": str(reference_image),
        "output_dir": str(output_dir),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "raw_cells": int(raw_cells),
        "target_cluster_count": REFERENCE_TARGET_CLUSTERS,
        "best": best,
        "note": "This is reference-supervised topology calibration from a standard UMAP image, not a claim of exact coordinate reproduction.",
    }
    (output_dir / "calibration_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if update_policy:
        update_reference_policy(best, reference_image, output_dir)

    readme = [
        "# Tumor3 参考图监督聚类校准",
        "",
        "这次训练目标不再是盲目提高参数，而是让聚类粒度和 UMAP 拓扑向人工标准图靠拢。",
        "",
        f"- 最佳候选：`{best['name']}`",
        f"- 最佳分辨率：`{best['resolution']}`",
        f"- 聚类数：`{int(best['n_clusters'])}`",
        f"- 细胞数：`{int(best['n_cells'])}`",
        f"- 校准分数：`{best['score']}`",
        "",
        "关键文件：",
        "",
        "- `best_reference_calibrated_umap.png`：当前最佳校准 UMAP。",
        "- `top_candidate_umap_grid.png`：前 9 个候选结果，方便人工复核。",
        "- `candidate_scores.csv`：全部候选参数和评分。",
        "- `processed_reference_calibrated.h5ad`：可继续做 marker 和注释的 AnnData。",
        "- `calibration_summary.json`：校准摘要。",
    ]
    (output_dir / "README_校准说明.md").write_text("\n".join(readme), encoding="utf-8")

    zip_path = output_dir.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=path.relative_to(output_dir))
    return zip_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate Tumor3 clustering against a reference UMAP image.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--reference-image", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--update-policy", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(run(args.input, args.reference_image, args.output_dir, args.update_policy))
