from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid")


STATE_ORDER = [
    "early pulse / early wash state",
    "mid chase transition state",
    "late chase / RNA turnover-enriched state",
    "20h steady-state reference / 高 RNA 丰度状态",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Package TEMPO-map kinetic state subcluster outputs.")
    parser.add_argument("--job-id", default="027048dec09d")
    parser.add_argument("--project", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--desktop", default=str(Path.home() / "Desktop"))
    args = parser.parse_args()

    package = build_package(Path(args.project), args.job_id, Path(args.desktop))
    print(json.dumps(package, ensure_ascii=False, indent=2))


def build_package(project: Path, job_id: str, desktop: Path) -> dict[str, Any]:
    artifacts = project / "scrna_studio_data" / "runs" / job_id / "artifacts"
    if not artifacts.exists():
        raise FileNotFoundError(f"Artifacts folder not found: {artifacts}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = desktop / f"TEMPO_map_kinetic_state_subclusters_{job_id}_{timestamp}"
    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    original_dir = output_dir / "original_site_images"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    original_dir.mkdir(parents=True, exist_ok=True)

    annotations = pd.read_csv(artifacts / "cluster_annotations.csv")
    state_summary = pd.read_csv(artifacts / "tempo_cluster_state_summary.csv")
    cells = pd.read_csv(artifacts / "cell_metadata.csv")

    annotations["cluster"] = annotations["cluster"].astype(str)
    state_summary["cluster"] = state_summary["cluster"].astype(str)
    cells["cluster"] = cells["cluster"].astype(str)

    annotation_table = build_kinetic_annotation_table(annotations, state_summary)
    annotation_table.to_csv(tables_dir / "TEMPO_kinetic_subcluster_annotations.csv", index=False, encoding="utf-8-sig")

    label_map = dict(zip(annotation_table["cluster"], annotation_table["kinetic_subcluster_label"]))
    state_map = dict(zip(annotation_table["cluster"], annotation_table["kinetic_state_group"]))
    cells["kinetic_subcluster_label"] = cells["cluster"].map(label_map)
    cells["kinetic_state_group"] = cells["cluster"].map(state_map)
    export_columns = [
        column
        for column in [
            "Unnamed: 0",
            "cluster",
            "kinetic_subcluster_label",
            "kinetic_state_group",
            "condition",
            "cell_cycle",
            "KD_label",
            "rna_pseudotime",
            "umap_1",
            "umap_2",
            "X",
            "Y",
            "Z",
            "volume",
            "total_counts",
            "n_genes_by_counts",
            "tempo_program_m6A_RNA_binding",
            "tempo_program_lncRNA_nuclear_retention",
            "tempo_program_RNA_processing_splicing",
            "tempo_program_cell_cycle_proliferation",
            "tempo_program_early_response_matrix",
        ]
        if column in cells.columns
    ]
    cells[export_columns].to_csv(tables_dir / "TEMPO_kinetic_subcluster_cell_metadata.csv", index=False, encoding="utf-8-sig")

    copy_if_exists(artifacts / "tempo_kinetic_parameters.csv", tables_dir / "TEMPO_kinetic_parameters.csv")
    copy_if_exists(artifacts / "tempo_pseudokinetic_gene_slopes.csv", tables_dir / "TEMPO_pseudokinetic_gene_slopes.csv")
    copy_if_exists(artifacts / "tempo_spatial_neighbor_enrichment.csv", tables_dir / "TEMPO_spatial_neighbor_enrichment.csv")
    copy_if_exists(artifacts / "rna_cluster_flow.csv", tables_dir / "RNA_pseudotime_cluster_flow.csv")

    create_umap(cells, "kinetic_subcluster_label", figures_dir / "01_UMAP_TEMPO_kinetic_subclusters.png", annotate=True)
    create_umap(cells, "kinetic_state_group", figures_dir / "02_UMAP_TEMPO_broad_kinetic_states.png", annotate=False)
    create_condition_heatmap(artifacts, figures_dir / "03_condition_fraction_by_kinetic_subcluster.png", label_map)
    create_condition_heatmap(
        artifacts,
        figures_dir / "04_cell_cycle_fraction_by_kinetic_subcluster.png",
        label_map,
        source_file="tempo_cluster_by_cell_cycle_percent.csv",
        title="Cell-cycle fraction by TEMPO kinetic subcluster",
    )
    create_program_heatmap(annotation_table, figures_dir / "05_RNA_program_scores_by_kinetic_subcluster.png")
    create_spatial_plot(cells, figures_dir / "06_spatial_TEMPO_kinetic_subclusters.png")
    create_pseudotime_plot(cells, figures_dir / "07_RNA_pseudotime_by_kinetic_subcluster.png")

    for png in sorted(artifacts.glob("*.png")):
        shutil.copy2(png, original_dir / png.name)

    (output_dir / "README_请先读我.txt").write_text(
        build_readme(job_id, annotation_table),
        encoding="utf-8",
    )
    (output_dir / "figure_legend_draft.md").write_text(
        build_figure_legend(job_id),
        encoding="utf-8",
    )

    zip_path = desktop / f"TEMPO_map_kinetic_state_subclusters_{job_id}_{timestamp}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in output_dir.rglob("*"):
            archive.write(path, path.relative_to(output_dir.parent))

    return {
        "output_dir": str(output_dir),
        "zip_path": str(zip_path),
        "clusters": int(annotation_table.shape[0]),
        "figures_created": len(list(figures_dir.glob("*.png"))),
        "original_images_copied": len(list(original_dir.glob("*.png"))),
        "zip_size_mb": round(zip_path.stat().st_size / 1024 / 1024, 2),
    }


def build_kinetic_annotation_table(annotations: pd.DataFrame, state_summary: pd.DataFrame) -> pd.DataFrame:
    merged = state_summary.merge(
        annotations[
            [
                "cluster",
                "tempo_state_label",
                "top_condition",
                "top_condition_fraction",
                "top_cell_cycle",
                "top_cell_cycle_fraction",
                "top_perturbation",
                "top_perturbation_fraction",
                "public_marker_label",
            ]
        ],
        on="cluster",
        how="left",
        suffixes=("", "_annotation"),
    )
    rows: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        cluster = str(row["cluster"])
        state = str(row.get("tempo_state_label") or row.get("tempo_state_label_annotation") or "")
        short_state = simplify_state(state)
        cycle = str(row.get("top_cell_cycle", "NA"))
        condition = str(row.get("top_condition", "NA"))
        label = f"K{cluster} | {short_state} | {condition} | {cycle}"
        interpretation = build_cluster_interpretation(row, short_state)
        rows.append(
            {
                "cluster": cluster,
                "kinetic_subcluster_label": label,
                "kinetic_state_group": short_state,
                "cells": int(row.get("cells", 0)),
                "top_condition": condition,
                "top_condition_fraction": round(float(row.get("top_condition_fraction", 0)), 4),
                "top_cell_cycle": cycle,
                "top_cell_cycle_fraction": round(float(row.get("top_cell_cycle_fraction", 0)), 4),
                "top_perturbation": str(row.get("top_perturbation", "")),
                "top_perturbation_fraction": round(float(row.get("top_perturbation_fraction", 0)), 4),
                "top_markers": str(row.get("top_markers", "")),
                "m6A_RNA_binding_score": row.get("tempo_program_m6A_RNA_binding"),
                "lncRNA_nuclear_retention_score": row.get("tempo_program_lncRNA_nuclear_retention"),
                "RNA_processing_splicing_score": row.get("tempo_program_RNA_processing_splicing"),
                "cell_cycle_proliferation_score": row.get("tempo_program_cell_cycle_proliferation"),
                "early_response_matrix_score": row.get("tempo_program_early_response_matrix"),
                "kinetic_interpretation": interpretation,
                "not_used_as_cell_type_label": str(row.get("public_marker_label", "")),
            }
        )
    table = pd.DataFrame(rows)
    table["_cluster_sort"] = pd.to_numeric(table["cluster"], errors="coerce")
    return table.sort_values("_cluster_sort").drop(columns="_cluster_sort")


def simplify_state(state: str) -> str:
    if "20h" in state:
        return "steady-state"
    if "late" in state:
        return "late-chase"
    if "mid" in state:
        return "mid-chase"
    if "early" in state:
        return "early-pulse"
    return "kinetic-state"


def build_cluster_interpretation(row: pd.Series, short_state: str) -> str:
    markers = str(row.get("top_markers", "")).split(", ")[:4]
    parts = [
        f"{short_state} subcluster",
        f"dominant condition: {row.get('top_condition')} ({float(row.get('top_condition_fraction', 0)):.1%})",
        f"dominant cell cycle: {row.get('top_cell_cycle')} ({float(row.get('top_cell_cycle_fraction', 0)):.1%})",
    ]
    if markers:
        parts.append("representative markers/program genes: " + ", ".join(markers))
    return "; ".join(parts) + "."


def create_umap(cells: pd.DataFrame, color_column: str, output_path: Path, annotate: bool) -> None:
    plot_df = cells.dropna(subset=["umap_1", "umap_2", color_column]).copy()
    categories = sorted(plot_df[color_column].astype(str).unique(), key=natural_key)
    palette = dict(zip(categories, sns.color_palette("tab20", n_colors=max(20, len(categories)))[: len(categories)]))
    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    for category in categories:
        subset = plot_df[plot_df[color_column].astype(str) == category]
        ax.scatter(subset["umap_1"], subset["umap_2"], s=4, alpha=0.62, label=category, color=palette[category], linewidths=0)
        if annotate:
            ax.text(
                subset["umap_1"].median(),
                subset["umap_2"].median(),
                str(category).split("|")[0].strip(),
                ha="center",
                va="center",
                fontsize=10,
                weight="bold",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#334155", "alpha": 0.78},
            )
    ax.set_title("TEMPO kinetic state subclusters" if annotate else "Broad TEMPO kinetic states")
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_condition_heatmap(
    artifacts: Path,
    output_path: Path,
    label_map: dict[str, str],
    source_file: str = "tempo_cluster_by_condition_percent.csv",
    title: str = "Condition fraction by TEMPO kinetic subcluster",
) -> None:
    path = artifacts / source_file
    if not path.exists():
        return
    table = pd.read_csv(path, index_col=0)
    table.index = [label_map.get(str(index_value), str(index_value)) for index_value in table.index]
    fig, ax = plt.subplots(figsize=(max(8.5, table.shape[1] * 1.25), max(6.2, table.shape[0] * 0.43)))
    sns.heatmap(table, cmap="viridis", annot=True, fmt=".2f", ax=ax, cbar_kws={"label": "Fraction"})
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_program_heatmap(annotation_table: pd.DataFrame, output_path: Path) -> None:
    columns = [
        "m6A_RNA_binding_score",
        "lncRNA_nuclear_retention_score",
        "RNA_processing_splicing_score",
        "cell_cycle_proliferation_score",
        "early_response_matrix_score",
    ]
    table = annotation_table.set_index("kinetic_subcluster_label")[columns].astype(float)
    fig, ax = plt.subplots(figsize=(10.5, max(6.2, table.shape[0] * 0.48)))
    sns.heatmap(table, cmap="mako", annot=True, fmt=".2f", ax=ax, cbar_kws={"label": "Mean score"})
    ax.set_title("RNA kinetic program scores by TEMPO subcluster")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_spatial_plot(cells: pd.DataFrame, output_path: Path) -> None:
    if not {"X", "Y", "kinetic_subcluster_label"}.issubset(cells.columns):
        return
    plot_df = cells.dropna(subset=["X", "Y", "kinetic_subcluster_label"]).copy()
    categories = sorted(plot_df["kinetic_subcluster_label"].astype(str).unique(), key=natural_key)
    palette = dict(zip(categories, sns.color_palette("tab20", n_colors=max(20, len(categories)))[: len(categories)]))
    fig, ax = plt.subplots(figsize=(10.5, 9))
    for category in categories:
        subset = plot_df[plot_df["kinetic_subcluster_label"].astype(str) == category]
        ax.scatter(subset["X"], subset["Y"], s=3, alpha=0.45, label=category, color=palette[category], linewidths=0)
    ax.set_title("Spatial distribution of TEMPO kinetic subclusters")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.invert_yaxis()
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, markerscale=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_pseudotime_plot(cells: pd.DataFrame, output_path: Path) -> None:
    if "rna_pseudotime" not in cells.columns:
        return
    plot_df = cells.dropna(subset=["kinetic_subcluster_label", "rna_pseudotime"]).copy()
    order = sorted(plot_df["kinetic_subcluster_label"].astype(str).unique(), key=natural_key)
    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    sns.boxplot(data=plot_df, x="kinetic_subcluster_label", y="rna_pseudotime", order=order, color="#7dd3fc", fliersize=0, ax=ax)
    sns.stripplot(data=plot_df.sample(min(len(plot_df), 2500), random_state=1), x="kinetic_subcluster_label", y="rna_pseudotime", order=order, color="#0f172a", alpha=0.22, size=1.4, ax=ax)
    ax.set_title("RNA pseudotime distribution by TEMPO kinetic subcluster")
    ax.set_xlabel("")
    ax.set_ylabel("RNA pseudotime")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def natural_key(value: Any) -> tuple[int, str]:
    text = str(value)
    token = text.split("|")[0].strip().lstrip("K")
    try:
        return int(token), text
    except ValueError:
        return 9999, text


def copy_if_exists(source: Path, target: Path) -> None:
    if source.exists():
        shutil.copy2(source, target)


def build_readme(job_id: str, table: pd.DataFrame) -> str:
    lines = [
        "TEMPO-map kinetic state subclusters 结果包",
        f"任务号：{job_id}",
        "",
        "这不是文献 SI 的直接复刻，也不应该直接写成“细胞类型注释”。",
        "这套结果已经按 TEMPO-map 的逻辑重新整理为 kinetic state subclusters：",
        "重点看 pulse/wash 条件、RNA 动力学状态、细胞周期、m6A/RNA-binding 程序、RNA processing/splicing 程序、拟时间和空间邻域。",
        "",
        "建议用于文章时的命名方式：",
        "TEMPO kinetic state subclusters, not canonical tissue cell types.",
        "",
        "推荐优先查看：",
        "1. figures/01_UMAP_TEMPO_kinetic_subclusters.png",
        "2. figures/02_UMAP_TEMPO_broad_kinetic_states.png",
        "3. figures/03_condition_fraction_by_kinetic_subcluster.png",
        "4. figures/05_RNA_program_scores_by_kinetic_subcluster.png",
        "5. figures/06_spatial_TEMPO_kinetic_subclusters.png",
        "6. tables/TEMPO_kinetic_subcluster_annotations.csv",
        "",
        "当前亚群数量：%d" % table.shape[0],
        "",
        "亚群简表：",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"- {row['kinetic_subcluster_label']}: cells={row['cells']}; "
            f"{row['kinetic_interpretation']}"
        )
    lines.extend(
        [
            "",
            "如果要投文章，下一步建议：",
            "1. 和 TEMPO-map 文献 SI 的具体 figure panel 做一对一复刻，不要只比较视觉相似。",
            "2. 用原文参数或官方代码复核核心 kinetic constants。",
            "3. 对每个亚群用 marker/program/condition/cell-cycle/spatial enrichment 多证据命名。",
            "4. 不要把 public_marker_label 当作最终细胞类型；它在这个数据里只是弱参考。",
        ]
    )
    return "\n".join(lines)


def build_figure_legend(job_id: str) -> str:
    return f"""# Figure legend draft

Job `{job_id}` was analyzed as TEMPO-map / pulse-chase spatial transcriptomics data. Cells were reclustered at higher resolution and interpreted as TEMPO kinetic state subclusters rather than canonical tissue cell types.

**Panel A.** UMAP embedding colored by TEMPO kinetic state subclusters.

**Panel B.** UMAP embedding colored by broad kinetic states: early pulse / early wash, mid chase, late chase / RNA-turnover enriched, and 20 h steady-state reference.

**Panel C.** Fraction of pulse/wash conditions across kinetic subclusters.

**Panel D.** RNA kinetic program scores across subclusters, including m6A/RNA-binding, lncRNA nuclear retention, RNA processing/splicing, cell-cycle proliferation, and early-response matrix programs.

**Panel E.** Spatial distribution of TEMPO kinetic subclusters.

**Interpretation note.** These panels are analysis-ready exploratory figures. They are not a direct reproduction of the literature SI and should be validated against the original TEMPO-map analysis settings before being used as final publication figures.
"""


if __name__ == "__main__":
    main()
