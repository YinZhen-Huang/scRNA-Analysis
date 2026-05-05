"""Run Leiden clustering across multiple resolutions on an existing AnnData file.

This script is intentionally lightweight: it reuses precomputed PCA/UMAP when
available, recalculates the neighbor graph, and exports comparison-ready figures
and cluster tables.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from matplotlib import font_manager
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def _resolution_key(resolution: float) -> str:
    return f"leiden_r{str(resolution).replace('.', 'p')}"


def _configure_matplotlib_fonts() -> None:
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


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_无数据_"
    rows = [[str(value) for value in df.columns]]
    rows.extend([[str(value) for value in row] for row in df.to_numpy()])
    widths = [max(len(row[idx]) for row in rows) for idx in range(len(rows[0]))]

    def format_row(row: list[str]) -> str:
        return "| " + " | ".join(value.ljust(widths[idx]) for idx, value in enumerate(row)) + " |"

    header = format_row(rows[0])
    divider = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [format_row(row) for row in rows[1:]]
    return "\n".join([header, divider, *body])


def _ensure_output_dir(output_dir: Path | None, label: str) -> Path:
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path.home() / "Desktop" / f"{label}_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _plot_umap(
    coords: np.ndarray,
    labels: pd.Series,
    title: str,
    outfile: Path,
    point_size: float = 8.0,
) -> None:
    labels = labels.astype(str)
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
            s=point_size,
            c=[color_map[category]],
            linewidths=0,
            alpha=0.86,
            label=category,
        )

    for category in categories:
        mask = labels.to_numpy() == category
        if not np.any(mask):
            continue
        centroid = np.median(coords[mask], axis=0)
        ax.text(
            centroid[0],
            centroid[1],
            category,
            ha="center",
            va="center",
            fontsize=9,
            weight="bold",
            color="#0f172a",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "white",
                "edgecolor": "#cbd5e1",
                "alpha": 0.82,
            },
        )

    ax.set_title(title, fontsize=14, weight="bold", pad=14)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.12)
    if len(categories) <= 18:
        ax.legend(
            title="cluster",
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            frameon=False,
            markerscale=2,
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(outfile, bbox_inches="tight")
    plt.close(fig)


def _plot_grid(image_paths: list[Path], outfile: Path) -> None:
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

    fig.suptitle("Tumor scRNA-seq 多分辨率 Leiden 聚类 UMAP 对比", fontsize=16, weight="bold")
    fig.tight_layout()
    fig.savefig(outfile, bbox_inches="tight")
    plt.close(fig)


def _write_readme(
    output_dir: Path,
    source_h5ad: Path,
    resolutions: list[float],
    summary: pd.DataFrame,
    metrics: pd.DataFrame,
) -> None:
    lines = [
        "# Tumor scRNA-seq 多分辨率聚类结果",
        "",
        f"- 输入文件：`{source_h5ad}`",
        f"- 分辨率：{', '.join(str(res) for res in resolutions)}",
        "- 方法：复用现有 PCA/UMAP，重新计算邻居图，然后在同一套 UMAP 坐标上运行 Leiden 聚类。",
        "",
        "## 怎么看这些图",
        "",
        "- 分辨率越低，细胞群越粗；分辨率越高，细胞群越细。",
        "- 如果某个群在高分辨率下稳定拆成多个清晰小群，通常值得继续看 marker 基因。",
        "- 如果高分辨率只切出很小、很散的群，先不要急着当成新细胞类型，可能只是技术差异或连续状态。",
        "",
        "## 聚类数量速览",
        "",
        _df_to_markdown(summary),
        "",
    ]
    if not metrics.empty:
        lines.extend(
            [
                "## 相邻分辨率一致性",
                "",
                _df_to_markdown(metrics),
                "",
                "NMI/ARI 越高，说明相邻分辨率的整体结构越接近；突然下降时，通常代表细胞群被明显重新切分。",
                "",
            ]
        )
    lines.extend(
        [
            "## 文件说明",
            "",
            "- `umap_leiden_r*.png`：每个分辨率的 UMAP 聚类图。",
            "- `umap_multiresolution_grid.png`：所有分辨率拼图，最适合快速比较。",
            "- `cluster_labels_by_cell.csv`：每个细胞在不同分辨率下的聚类编号。",
            "- `cluster_counts_long.csv`：每个分辨率下每个 cluster 的细胞数。",
            "- `resolution_summary.csv`：每个分辨率的 cluster 数量和大小统计。",
            "- `adjacent_resolution_stability.csv`：相邻分辨率之间的 NMI/ARI。",
            "",
        ]
    )
    (output_dir / "结果说明.md").write_text("\n".join(lines), encoding="utf-8")


def run(source_h5ad: Path, output_dir: Path | None, resolutions: list[float]) -> Path:
    output_dir = _ensure_output_dir(output_dir, "Tumor_multiresolution_clustering")
    _configure_matplotlib_fonts()
    sc.settings.verbosity = 2

    adata = sc.read_h5ad(source_h5ad)
    if "X_pca" not in adata.obsm:
        sc.pp.highly_variable_genes(adata, n_top_genes=2400, flavor="seurat_v3", subset=False)
        sc.pp.pca(adata, n_comps=40, use_highly_variable=True, svd_solver="arpack")
    if "X_umap" not in adata.obsm:
        sc.pp.neighbors(adata, n_neighbors=15, n_pcs=min(40, adata.obsm["X_pca"].shape[1]), use_rep="X_pca")
        sc.tl.umap(adata, random_state=0)
    else:
        sc.pp.neighbors(adata, n_neighbors=15, n_pcs=min(40, adata.obsm["X_pca"].shape[1]), use_rep="X_pca")

    coords = np.asarray(adata.obsm["X_umap"])
    label_table = pd.DataFrame(index=adata.obs_names)
    count_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    image_paths: list[Path] = []

    for resolution in resolutions:
        key = _resolution_key(resolution)
        sc.tl.leiden(
            adata,
            resolution=resolution,
            key_added=key,
            random_state=0,
            flavor="igraph",
            n_iterations=2,
            directed=False,
        )
        labels = adata.obs[key].astype(str)
        label_table[key] = labels
        counts = labels.value_counts().sort_index(key=lambda index: index.astype(int))
        for cluster, count in counts.items():
            count_rows.append(
                {
                    "resolution": resolution,
                    "cluster": cluster,
                    "cell_count": int(count),
                    "fraction": float(count / adata.n_obs),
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
        _plot_umap(coords, labels, f"Leiden resolution = {resolution}", image_path)
        image_paths.append(image_path)

    stability_rows: list[dict[str, object]] = []
    for left, right in zip(resolutions, resolutions[1:]):
        left_key = _resolution_key(left)
        right_key = _resolution_key(right)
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
    counts_df = pd.DataFrame(count_rows)
    summary_df = pd.DataFrame(summary_rows)
    stability_df = pd.DataFrame(stability_rows)
    counts_df.to_csv(output_dir / "cluster_counts_long.csv", index=False)
    summary_df.to_csv(output_dir / "resolution_summary.csv", index=False)
    stability_df.to_csv(output_dir / "adjacent_resolution_stability.csv", index=False)

    _plot_grid(image_paths, output_dir / "umap_multiresolution_grid.png")
    _write_readme(output_dir, source_h5ad, resolutions, summary_df, stability_df)

    manifest = {
        "source_h5ad": str(source_h5ad),
        "output_dir": str(output_dir),
        "resolutions": resolutions,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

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
    parser.add_argument("--h5ad", required=True, type=Path, help="Processed AnnData file.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory. Defaults to Desktop.")
    parser.add_argument(
        "--resolutions",
        nargs="+",
        type=float,
        default=[0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0],
        help="Leiden resolutions to scan.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    archive = run(args.h5ad, args.output_dir, args.resolutions)
    print(archive)
