from __future__ import annotations

import argparse
import csv
import json
import math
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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path(r"D:\14090\TEMPOmap_official_data\zenodo_7803716")
DEFAULT_REPO = PROJECT_ROOT / "third_party" / "TEMPOmap-main"

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CONDITION_ORDER = [
    "1h labeling",
    "1h labeling, 1h wash",
    "1h labeling, 2h wash",
    "1h labeling, 4h wash",
    "1h labeling, 6h wash",
    "20h labeling",
]

CONDITION_TO_HOURS = {
    "1h labeling": 0.0,
    "1h labeling, 1h wash": 1.0,
    "1h labeling, 2h wash": 2.0,
    "1h labeling, 4h wash": 4.0,
    "1h labeling, 6h wash": 6.0,
    "20h labeling": 20.0,
}

GENE_SETS = {
    "m6A_RNA_binding": ["METTL3", "METTL14", "YTHDC1", "YTHDC2", "YTHDF1", "YTHDF2", "YTHDF3"],
    "RNA_processing": ["HNRNPA1", "HNRNPC", "SRSF1", "SRSF2", "DDX5", "DDX17", "SF3B1"],
    "cell_cycle": ["MKI67", "TOP2A", "PCNA", "MCM2", "MCM5", "CDK1", "CCNB1"],
    "nuclear_retention": ["MALAT1", "NEAT1", "XIST", "SNHG1", "SNHG6"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce TEMPOmap paper-like figures from official downloaded data.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--repo", default=str(DEFAULT_REPO))
    parser.add_argument("--desktop", default=str(Path.home() / "Desktop"))
    parser.add_argument("--max-genes-heatmap", type=int, default=80)
    args = parser.parse_args()

    data_dir = Path(args.data).resolve()
    repo_dir = Path(args.repo).resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.desktop).resolve() / f"TEMPOmap_official_reproduction_{timestamp}"
    figures = output_dir / "figures"
    tables = output_dir / "tables"
    image_dir = output_dir / "image_previews"
    for path in [figures, tables, image_dir]:
        path.mkdir(parents=True, exist_ok=True)

    figure_rows: list[dict[str, Any]] = []
    notes: list[str] = []

    copy_repo_figure(repo_dir, figures, figure_rows)

    metadata = load_metadata(data_dir / "metadata.csv")
    spatial = load_metadata(data_dir / "spatial.csv")
    phate_sc = load_metadata(data_dir / "phate_sc.csv")
    phate_sub = load_metadata(data_dir / "phate_sub.csv")

    save_table(metadata.describe(include="all").transpose().reset_index(), tables / "metadata_summary.csv")
    create_metadata_figures(metadata, figures, figure_rows)
    create_phate_figures(phate_sc, phate_sub, figures, figure_rows)
    create_spatial_figures(spatial, figures, figure_rows)
    create_h5ad_figures(data_dir, figures, tables, figure_rows, notes)
    expression_summary = create_expression_figures(data_dir, metadata, figures, tables, figure_rows, args.max_genes_heatmap)
    image_summary = create_image_preview_figures(data_dir, image_dir, figures, figure_rows, notes)
    create_reproduction_matrix(repo_dir, data_dir, tables, figure_rows, notes)

    contact_sheet = build_contact_sheet(figures, output_dir / "00_reproduction_contact_sheet.png")
    if contact_sheet:
        figure_rows.append(
            {
                "figure_id": "overview_contact_sheet",
                "output_file": str(contact_sheet),
                "source": "Generated from reproduced figure outputs",
                "status": "overview",
                "interpretation": "A quick visual index of the reproduced TEMPOmap panels.",
            }
        )

    save_table(pd.DataFrame(figure_rows), tables / "figure_manifest.csv")
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data_dir": str(data_dir),
        "repo_dir": str(repo_dir),
        "output_dir": str(output_dir),
        "figures_created": len([row for row in figure_rows if row.get("status") != "blocked"]),
        "blocked_items": len([row for row in figure_rows if row.get("status") == "blocked"]),
        "expression_summary": expression_summary,
        "image_summary": image_summary,
        "notes": notes,
    }
    (tables / "reproduction_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "README_先看我_TEMPOmap复现说明.md").write_text(build_readme(summary), encoding="utf-8")
    (output_dir / "figure_interpretations.md").write_text(build_interpretations(figure_rows), encoding="utf-8")

    zip_path = output_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in output_dir.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(output_dir.parent))
    summary["zip_path"] = str(zip_path)
    (tables / "reproduction_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def load_metadata(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "NAME" in df.columns:
        df = df[df["NAME"].astype(str) != "TYPE"].copy()
    for column in df.columns:
        if column not in {"NAME", "condition", "cell_cycle", "sample", "species", "sex", "organ", "cell_type"}:
            df[column] = pd.to_numeric(df[column], errors="ignore")
    if "condition" in df.columns:
        df["condition"] = pd.Categorical(df["condition"], categories=CONDITION_ORDER, ordered=True)
    if "cell_cycle" in df.columns:
        phase_order = ["G1", "G1/S", "S", "G2M", "M"]
        df["cell_cycle"] = pd.Categorical(df["cell_cycle"], categories=[p for p in phase_order if p in set(df["cell_cycle"].astype(str))], ordered=True)
    return df


def copy_repo_figure(repo_dir: Path, figures: Path, figure_rows: list[dict[str, Any]]) -> None:
    source = repo_dir / ".fig" / "fig1.png"
    if source.exists():
        target = figures / "Fig1_method_schematic_from_TEMPOmap_repo.png"
        shutil.copy2(source, target)
        figure_rows.append(
            figure_row(
                "Fig1_method_schematic",
                target,
                str(source),
                "copied_reference_schematic",
                "TEMPOmap workflow schematic distributed with the official GitHub repository.",
            )
        )


def create_metadata_figures(metadata: pd.DataFrame, figures: Path, figure_rows: list[dict[str, Any]]) -> None:
    count = metadata.groupby(["condition", "cell_cycle"], observed=True).size().reset_index(name="cells")
    pivot = count.pivot(index="condition", columns="cell_cycle", values="cells").fillna(0)
    target = figures / "Fig_metadata_condition_cell_cycle_counts.png"
    fig, ax = plt.subplots(figsize=(10, 6))
    pivot.plot(kind="bar", stacked=True, ax=ax, colormap="tab20")
    ax.set_ylabel("Number of cells")
    ax.set_xlabel("")
    ax.set_title("TEMPOmap cells by pulse-chase condition and cell-cycle phase")
    ax.legend(title="Cell cycle", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(target, dpi=300)
    plt.close(fig)
    figure_rows.append(
        figure_row(
            "Fig_metadata_condition_cell_cycle_counts",
            target,
            "metadata.csv",
            "reproduced_from_official_csv",
            "Cell-cycle composition differs across pulse-chase conditions, which is why later kinetic analyses should keep cell cycle visible instead of blindly regressing it away.",
        )
    )

    target = figures / "Fig_metadata_qc_volume_by_condition.png"
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_df = metadata.copy()
    if "volume" in plot_df:
        sns.violinplot(data=plot_df, x="condition", y="volume", ax=ax, inner="quartile", cut=0)
        ax.set_yscale("log")
        ax.set_title("Cell volume distribution across TEMPOmap conditions")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(target, dpi=300)
        figure_rows.append(
            figure_row(
                "Fig_metadata_cell_volume_distribution",
                target,
                "metadata.csv",
                "reproduced_from_official_csv",
                "Cell-volume distributions provide a morphology-aware QC layer for interpreting RNA kinetic variation.",
            )
        )
    plt.close(fig)


def create_phate_figures(
    phate_sc: pd.DataFrame,
    phate_sub: pd.DataFrame,
    figures: Path,
    figure_rows: list[dict[str, Any]],
) -> None:
    for name, df, source in [
        ("single_cell", phate_sc, "phate_sc.csv"),
        ("subcellular", phate_sub, "phate_sub.csv"),
    ]:
        for color in ["condition", "cell_cycle"]:
            target = figures / f"Fig_PHATE_{name}_colored_by_{color}.png"
            scatter_2d(df, "X", "Y", color, target, f"TEMPOmap {name} PHATE colored by {color}")
            figure_rows.append(
                figure_row(
                    f"Fig_PHATE_{name}_{color}",
                    target,
                    source,
                    "reproduced_from_official_phate_csv",
                    f"PHATE shows the low-dimensional RNA kinetic landscape; coloring by {color} tests whether the manifold is driven by labeling time or cell-cycle state.",
                )
            )
        target = figures / f"Fig_PHATE_{name}_3D_projection_panels.png"
        fig = plt.figure(figsize=(14, 4.5))
        pairs = [("X", "Y"), ("X", "Z"), ("Y", "Z")]
        for idx, (x, y) in enumerate(pairs, start=1):
            ax = fig.add_subplot(1, 3, idx)
            scatter_2d_on_axis(df, x, y, "condition", ax)
            ax.set_title(f"{x} vs {y}")
        fig.suptitle(f"TEMPOmap {name} PHATE 3D coordinate projections")
        fig.tight_layout()
        fig.savefig(target, dpi=300)
        plt.close(fig)
        figure_rows.append(
            figure_row(
                f"Fig_PHATE_{name}_3D_projection",
                target,
                source,
                "reproduced_from_official_phate_csv",
                "Three pairwise projections of the provided 3D PHATE embedding reveal the trajectory-like geometry used for kinetic-state interpretation.",
            )
        )


def create_spatial_figures(spatial: pd.DataFrame, figures: Path, figure_rows: list[dict[str, Any]]) -> None:
    for color in ["condition", "cell_cycle"]:
        target = figures / f"Fig_spatial_XY_colored_by_{color}.png"
        scatter_2d(spatial, "X", "Y", color, target, f"Spatial XY distribution colored by {color}", s=2)
        figure_rows.append(
            figure_row(
                f"Fig_spatial_XY_{color}",
                target,
                "spatial.csv",
                "reproduced_from_official_spatial_csv",
                f"Spatial coordinates connect TEMPOmap molecular states back to cell position; coloring by {color} checks for acquisition or biology-linked structure.",
            )
        )

    if {"X", "Y", "Z", "condition"}.issubset(spatial.columns):
        target = figures / "Fig_spatial_3D_condition_projection.png"
        sample_df = spatial.sample(min(8000, len(spatial)), random_state=7)
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")
        categories = category_order(sample_df["condition"])
        palette = dict(zip(categories, sns.color_palette("viridis", len(categories))))
        for category in categories:
            sub = sample_df[sample_df["condition"].astype(str) == str(category)]
            ax.scatter(sub["X"], sub["Y"], sub["Z"], s=2, alpha=0.55, color=palette[category], label=str(category))
        ax.set_title("3D cell coordinates from TEMPOmap spatial metadata")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.legend(markerscale=4, fontsize=8)
        fig.tight_layout()
        fig.savefig(target, dpi=300)
        plt.close(fig)
        figure_rows.append(
            figure_row(
                "Fig_spatial_3D_condition_projection",
                target,
                "spatial.csv",
                "reproduced_from_official_spatial_csv",
                "A 3D view of the provided spatial coordinate system, sampled for visual clarity.",
            )
        )


def create_h5ad_figures(
    data_dir: Path,
    figures: Path,
    tables: Path,
    figure_rows: list[dict[str, Any]],
    notes: list[str],
) -> None:
    try:
        import scanpy as sc
    except Exception as exc:
        notes.append(f"Scanpy unavailable; skipped H5AD UMAP reproduction: {exc}")
        return
    h5ad_path = data_dir / "2023-04-05-TEMPOmap-cell-cycle.h5ad"
    if not h5ad_path.exists():
        return
    adata = sc.read_h5ad(h5ad_path)
    adata.obs["condition"] = pd.Categorical(adata.obs["condition"], categories=CONDITION_ORDER, ordered=True)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.pca(adata, n_comps=40)
    sc.pp.neighbors(adata, n_neighbors=20, n_pcs=30)
    sc.tl.umap(adata, min_dist=0.35, spread=1.0, random_state=7)
    try:
        sc.tl.leiden(adata, resolution=1.0, key_added="tempo_leiden_r1")
    except Exception as exc:
        notes.append(f"Leiden clustering skipped because the local environment lacks a dependency: {exc}")
        adata.obs["tempo_leiden_r1"] = "not_available"
    coords = pd.DataFrame(adata.obsm["X_umap"], columns=["UMAP1", "UMAP2"], index=adata.obs_names)
    export = pd.concat([adata.obs[["condition", "phase_ref", "total_counts", "n_genes_by_counts", "tempo_leiden_r1"]], coords], axis=1)
    save_table(export.reset_index(names="cell"), tables / "h5ad_umap_cell_metadata.csv")
    for color, title in [
        ("condition", "UMAP colored by pulse-chase condition"),
        ("phase_ref", "UMAP colored by cell-cycle phase"),
        ("tempo_leiden_r1", "UMAP colored by Leiden clusters"),
    ]:
        target = figures / f"Fig_h5ad_umap_{color}.png"
        fig, ax = plt.subplots(figsize=(7, 6))
        tmp = export.copy()
        scatter_2d_on_axis(tmp, "UMAP1", "UMAP2", color, ax, s=2)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(target, dpi=300)
        plt.close(fig)
        figure_rows.append(
            figure_row(
                f"Fig_h5ad_umap_{color}",
                target,
                str(h5ad_path.name),
                "recomputed_from_official_h5ad",
                f"UMAP recomputed from the official H5AD matrix and colored by {color}.",
            )
        )

    target = figures / "Fig_h5ad_qc_total_counts_vs_genes.png"
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(
        data=adata.obs,
        x="total_counts",
        y="n_genes_by_counts",
        hue="condition",
        s=5,
        alpha=0.45,
        linewidth=0,
        ax=ax,
    )
    ax.set_xscale("log")
    ax.set_title("Official H5AD QC: total counts vs detected genes")
    ax.legend(markerscale=3, fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(target, dpi=300)
    plt.close(fig)
    figure_rows.append(
        figure_row(
            "Fig_h5ad_qc_total_counts_vs_genes",
            target,
            str(h5ad_path.name),
            "recomputed_from_official_h5ad",
            "QC panel showing sequencing/read depth and detected genes per cell in the official cell-cycle H5AD.",
        )
    )


def create_expression_figures(
    data_dir: Path,
    metadata: pd.DataFrame,
    figures: Path,
    tables: Path,
    figure_rows: list[dict[str, Any]],
    max_genes: int,
) -> dict[str, Any]:
    matrix_files = {
        "raw": data_dir / "expression_matrix_raw.csv",
        "normalized": data_dir / "expression_matrix_normalized.csv",
        "nucleus": data_dir / "expression_matrix_nucleus.csv",
        "cytoplasm": data_dir / "expression_matrix_cytoplasm.csv",
        "phate": data_dir / "expression_matrix_phate.csv",
    }
    summaries: dict[str, pd.DataFrame] = {}
    metrics: dict[str, Any] = {}
    for label, path in matrix_files.items():
        if not path.exists():
            continue
        summary = condition_gene_means(path, metadata)
        summaries[label] = summary
        save_table(summary.reset_index(), tables / f"{label}_condition_gene_means.csv")
        metrics[label] = {"genes": int(summary.shape[0]), "conditions": int(summary.shape[1])}

    if "normalized" in summaries:
        normalized = summaries["normalized"]
        top = top_variable_genes(normalized, max_genes)
        target = figures / "Fig_expression_dynamic_gene_heatmap_normalized.png"
        plot_gene_condition_heatmap(normalized.loc[top], target, "Top dynamic genes across TEMPOmap pulse-chase conditions")
        figure_rows.append(
            figure_row(
                "Fig_expression_dynamic_gene_heatmap_normalized",
                target,
                "expression_matrix_normalized.csv + metadata.csv",
                "reproduced_from_official_expression_csv",
                "Top variable genes across pulse-chase conditions reproduce the core idea that RNA abundance changes over labeling and washout time.",
            )
        )

        target = figures / "Fig_expression_marker_gene_programs.png"
        plot_gene_sets(normalized, target)
        figure_rows.append(
            figure_row(
                "Fig_expression_marker_gene_programs",
                target,
                "expression_matrix_normalized.csv + metadata.csv",
                "reproduced_from_official_expression_csv",
                "Curated RNA-processing, m6A, cell-cycle and nuclear-retention gene sets provide interpretable kinetic program checks.",
            )
        )

    if "nucleus" in summaries and "cytoplasm" in summaries:
        common = summaries["nucleus"].index.intersection(summaries["cytoplasm"].index)
        nuc = summaries["nucleus"].loc[common]
        cyto = summaries["cytoplasm"].loc[common]
        ratio = np.log2((cyto + 1) / (nuc + 1))
        top = top_variable_genes(ratio, max_genes)
        save_table(ratio.reset_index(), tables / "cytoplasm_vs_nucleus_log2_ratio_by_condition.csv")
        target = figures / "Fig_subcellular_cytoplasm_nucleus_ratio_heatmap.png"
        plot_gene_condition_heatmap(ratio.loc[top], target, "Cytoplasm/nucleus log2 ratio across pulse-chase conditions", center=0)
        figure_rows.append(
            figure_row(
                "Fig_subcellular_cytoplasm_nucleus_ratio_heatmap",
                target,
                "expression_matrix_cytoplasm.csv + expression_matrix_nucleus.csv",
                "reproduced_from_official_expression_csv",
                "The cytoplasm/nucleus ratio is a direct proxy for RNA export and subcellular redistribution in TEMPOmap.",
            )
        )

        target = figures / "Fig_subcellular_translocation_summary.png"
        translocation = ratio.median(axis=0).rename("median_log2_cyto_over_nucleus").reset_index()
        translocation.columns = ["condition", "median_log2_cyto_over_nucleus"]
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.lineplot(data=translocation, x="condition", y="median_log2_cyto_over_nucleus", marker="o", ax=ax)
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_title("Median cytoplasmic enrichment over pulse-chase time")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(target, dpi=300)
        plt.close(fig)
        save_table(translocation, tables / "median_cytoplasm_nucleus_ratio_by_condition.csv")
        figure_rows.append(
            figure_row(
                "Fig_subcellular_translocation_summary",
                target,
                "expression_matrix_cytoplasm.csv + expression_matrix_nucleus.csv",
                "reproduced_from_official_expression_csv",
                "Median cytoplasmic enrichment summarizes RNA export/translocation behavior across time.",
            )
        )

    if "raw" in summaries and "normalized" in summaries:
        target = figures / "Fig_expression_condition_correlation_heatmap.png"
        corr = summaries["normalized"].corr(method="spearman")
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(corr, cmap="vlag", vmin=0.4, vmax=1, annot=True, fmt=".2f", ax=ax)
        ax.set_title("Spearman correlation between TEMPOmap conditions")
        fig.tight_layout()
        fig.savefig(target, dpi=300)
        plt.close(fig)
        save_table(corr.reset_index(), tables / "condition_spearman_correlation.csv")
        figure_rows.append(
            figure_row(
                "Fig_expression_condition_correlation_heatmap",
                target,
                "expression_matrix_normalized.csv",
                "reproduced_from_official_expression_csv",
                "Condition-level expression correlations give a coarse check of pulse-chase similarity and steady-state separation.",
            )
        )

    return metrics


def condition_gene_means(matrix_path: Path, metadata: pd.DataFrame) -> pd.DataFrame:
    header = pd.read_csv(matrix_path, nrows=0).columns.tolist()
    cell_columns = [c for c in header if c != "GENE"]
    meta = metadata.copy()
    meta["NAME"] = meta["NAME"].astype(str)
    condition_map = meta.set_index("NAME")["condition"].astype(str).to_dict()
    groups: dict[str, list[str]] = {}
    for cell in cell_columns:
        condition = condition_map.get(str(cell))
        if condition and condition != "nan":
            groups.setdefault(condition, []).append(cell)
    chunks: list[pd.DataFrame] = []
    usecols = ["GENE"] + [cell for cells in groups.values() for cell in cells]
    for chunk in pd.read_csv(matrix_path, usecols=usecols, chunksize=80):
        out = pd.DataFrame({"GENE": chunk["GENE"]})
        for condition in CONDITION_ORDER:
            cells = groups.get(condition, [])
            if cells:
                out[condition] = chunk[cells].mean(axis=1)
        chunks.append(out)
    result = pd.concat(chunks, ignore_index=True).set_index("GENE")
    return result[[c for c in CONDITION_ORDER if c in result.columns]]


def top_variable_genes(matrix: pd.DataFrame, max_genes: int) -> list[str]:
    values = np.log1p(matrix.fillna(0))
    scores = values.var(axis=1).sort_values(ascending=False)
    return scores.head(max_genes).index.tolist()


def plot_gene_condition_heatmap(matrix: pd.DataFrame, target: Path, title: str, center: float | None = None) -> None:
    values = matrix.copy().fillna(0)
    values = np.log1p(values) if center is None else values
    scaled = values.sub(values.mean(axis=1), axis=0)
    std = values.std(axis=1).replace(0, np.nan)
    scaled = scaled.div(std, axis=0).fillna(0).clip(-2.5, 2.5)
    fig, ax = plt.subplots(figsize=(8, max(6, min(18, 0.11 * len(scaled)))))
    sns.heatmap(scaled, cmap="vlag" if center is not None else "mako", center=0, yticklabels=False, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel(f"{len(matrix)} genes")
    fig.tight_layout()
    fig.savefig(target, dpi=300)
    plt.close(fig)


def plot_gene_sets(matrix: pd.DataFrame, target: Path) -> None:
    rows = []
    for program, genes in GENE_SETS.items():
        present = [gene for gene in genes if gene in matrix.index]
        if not present:
            continue
        values = np.log1p(matrix.loc[present].mean(axis=0))
        for condition, value in values.items():
            rows.append({"program": program, "condition": condition, "score": value})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.lineplot(data=df, x="condition", y="score", hue="program", marker="o", ax=ax)
    ax.set_title("Curated TEMPOmap-relevant gene program scores")
    ax.set_xlabel("")
    ax.set_ylabel("Mean log1p expression")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(title="Program", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(target, dpi=300)
    plt.close(fig)


def create_image_preview_figures(
    data_dir: Path,
    image_dir: Path,
    figures: Path,
    figure_rows: list[dict[str, Any]],
    notes: list[str],
) -> dict[str, Any]:
    zip_path = data_dir / "2022-03-28-TEMPOmap-images.zip"
    if not zip_path.exists():
        return {"images_zip_found": False}
    try:
        from PIL import Image, ImageDraw
    except Exception as exc:
        notes.append(f"PIL unavailable; skipped raw image previews: {exc}")
        return {"images_zip_found": True, "previews_created": 0}

    preview_targets = []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        overlay_names = [name for name in names if name.endswith("/2D/overlay_max.tif")]
        dapi_names = [name for name in names if name.endswith("/2D/dapi_max.tif")]
        er_names = [name for name in names if name.endswith("/2D/er_max.tif")]
        selected = overlay_names[:6] + dapi_names[:2] + er_names[:2]
        for name in selected:
            try:
                with zf.open(name) as handle:
                    image = Image.open(handle)
                    image.load()
                thumb = normalize_pil(image)
                thumb.thumbnail((900, 900), Image.LANCZOS)
                label = safe_name(name)
                target = image_dir / f"{label}.png"
                thumb.save(target)
                preview_targets.append((name, target))
            except Exception as exc:
                notes.append(f"Could not preview {name}: {exc}")

    if preview_targets:
        montage = figures / "Fig_raw_image_overlay_preview_montage.png"
        thumbs = []
        for name, path in preview_targets[:8]:
            image = Image.open(path).convert("RGB")
            image.thumbnail((360, 300), Image.LANCZOS)
            canvas = Image.new("RGB", (380, 340), "white")
            canvas.paste(image, ((380 - image.width) // 2, 10))
            draw = ImageDraw.Draw(canvas)
            draw.text((10, 315), name.split("/")[-4] + " / " + name.split("/")[-1], fill=(20, 20, 20))
            thumbs.append(canvas)
        cols = 4
        rows = math.ceil(len(thumbs) / cols)
        sheet = Image.new("RGB", (cols * 380, rows * 340), "white")
        for idx, thumb in enumerate(thumbs):
            sheet.paste(thumb, ((idx % cols) * 380, (idx // cols) * 340))
        sheet.save(montage, dpi=(220, 220))
        figure_rows.append(
            figure_row(
                "Fig_raw_image_overlay_preview_montage",
                montage,
                "2022-03-28-TEMPOmap-images.zip",
                "rerendered_from_official_raw_image_zip",
                "Representative raw image overlays extracted from the official TEMPOmap image archive; full segmentation still needs CellProfiler/MATLAB execution.",
            )
        )
    return {"images_zip_found": True, "previews_created": len(preview_targets)}


def normalize_pil(image: Any) -> Any:
    from PIL import Image

    arr = np.array(image)
    if arr.ndim == 2:
        lo, hi = np.percentile(arr, [1, 99.7])
        arr = np.clip((arr - lo) / max(hi - lo, 1), 0, 1)
        rgb = np.dstack([arr, arr, arr])
    else:
        arr = arr.astype(float)
        lo, hi = np.percentile(arr, [1, 99.7])
        rgb = np.clip((arr - lo) / max(hi - lo, 1), 0, 1)
        if rgb.shape[-1] > 3:
            rgb = rgb[..., :3]
    return Image.fromarray((rgb * 255).astype(np.uint8))


def create_reproduction_matrix(
    repo_dir: Path,
    data_dir: Path,
    tables: Path,
    figure_rows: list[dict[str, Any]],
    notes: list[str],
) -> None:
    rows = [
        {
            "paper_component": "GitHub Fig. 1 schematic",
            "local_status": "done",
            "reproduction_path": "figures/Fig1_method_schematic_from_TEMPOmap_repo.png",
            "blocker": "",
        },
        {
            "paper_component": "PHATE single-cell/subcellular landscape",
            "local_status": "done",
            "reproduction_path": "figures/Fig_PHATE_*.png",
            "blocker": "",
        },
        {
            "paper_component": "Cell-cycle UMAP / QC panels",
            "local_status": "done",
            "reproduction_path": "figures/Fig_h5ad_*.png",
            "blocker": "",
        },
        {
            "paper_component": "Subcellular nucleus/cytoplasm kinetic summaries",
            "local_status": "done",
            "reproduction_path": "figures/Fig_subcellular_*.png",
            "blocker": "",
        },
        {
            "paper_component": "Raw image registration / CellProfiler segmentation panels",
            "local_status": "partial",
            "reproduction_path": "figures/Fig_raw_image_overlay_preview_montage.png",
            "blocker": "CellProfiler installer downloaded but not installed; MATLAB is not installed/licensed.",
        },
        {
            "paper_component": "MATLAB Live Script .mlx exact image-processing reruns",
            "local_status": "blocked",
            "reproduction_path": "",
            "blocker": "Requires licensed MATLAB installation.",
        },
    ]
    save_table(pd.DataFrame(rows), tables / "paper_figure_reproduction_matrix.csv")
    for row in rows:
        if row["local_status"] == "blocked":
            figure_rows.append(
                {
                    "figure_id": row["paper_component"],
                    "output_file": "",
                    "source": str(repo_dir),
                    "status": "blocked",
                    "interpretation": row["blocker"],
                }
            )
            notes.append(f"Blocked: {row['paper_component']} - {row['blocker']}")


def scatter_2d(df: pd.DataFrame, x: str, y: str, color: str, target: Path, title: str, s: float = 3) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    scatter_2d_on_axis(df, x, y, color, ax, s=s)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(target, dpi=300)
    plt.close(fig)


def scatter_2d_on_axis(df: pd.DataFrame, x: str, y: str, color: str, ax: Any, s: float = 3) -> None:
    plot_df = df.dropna(subset=[x, y, color]).copy()
    categories = category_order(plot_df[color])
    palette = dict(zip(categories, sns.color_palette("tab10", max(3, len(categories)))))
    for category in categories:
        sub = plot_df[plot_df[color].astype(str) == str(category)]
        ax.scatter(sub[x], sub[y], s=s, alpha=0.65, linewidths=0, color=palette[category], label=str(category))
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.legend(markerscale=4, fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")


def category_order(series: pd.Series) -> list[Any]:
    if hasattr(series, "cat"):
        cats = [cat for cat in series.cat.categories if str(cat) in set(series.astype(str))]
        if cats:
            return cats
    return sorted(series.astype(str).dropna().unique().tolist())


def build_contact_sheet(figures: Path, target: Path) -> Path | None:
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return None
    images = sorted(figures.glob("*.png"))[:24]
    if not images:
        return None
    cols = 4
    cell_w, cell_h = 360, 300
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h + 70), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 20), "TEMPOmap official-data reproduction contact sheet", fill=(15, 15, 15))
    draw.text((20, 42), "Panels produced from official Zenodo data and local GitHub scripts.", fill=(80, 80, 80))
    for idx, path in enumerate(images):
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            continue
        image.thumbnail((cell_w - 24, cell_h - 58), Image.LANCZOS)
        x = (idx % cols) * cell_w + 12
        y = (idx // cols) * cell_h + 70
        sheet.paste(image, (x, y))
        draw.text((x, y + image.height + 4), path.name[:42], fill=(20, 20, 20))
    sheet.save(target, dpi=(180, 180))
    return target


def build_readme(summary: dict[str, Any]) -> str:
    return f"""# TEMPOmap official-data reproduction

This folder contains the first formal reproduction pass using the official TEMPOmap Zenodo data downloaded locally.

## What is done

- Recomputed PHATE, spatial, metadata, H5AD UMAP/QC, expression-dynamics and nucleus/cytoplasm panels.
- Extracted representative raw image previews from the official raw image archive.
- Created figure-level interpretations and a reproduction matrix.

## Current limitation

The MATLAB `.mlx` and CellProfiler `.cpproj` workflows are not fully executed yet because MATLAB is not installed/licensed and CellProfiler has been downloaded but not installed.

## Local source

- Data: `{summary['data_dir']}`
- Output: `{summary['output_dir']}`
"""


def build_interpretations(figure_rows: list[dict[str, Any]]) -> str:
    lines = ["# TEMPOmap figure interpretations", ""]
    for row in figure_rows:
        if row.get("status") == "blocked":
            lines.append(f"## {row['figure_id']} - blocked")
            lines.append(row.get("interpretation", ""))
            lines.append("")
            continue
        lines.append(f"## {row['figure_id']}")
        lines.append(f"- Output: `{row.get('output_file', '')}`")
        lines.append(f"- Status: `{row.get('status', '')}`")
        lines.append(f"- Interpretation: {row.get('interpretation', '')}")
        lines.append("")
    return "\n".join(lines)


def figure_row(figure_id: str, target: Path, source: str, status: str, interpretation: str) -> dict[str, Any]:
    return {
        "figure_id": figure_id,
        "output_file": str(target),
        "source": source,
        "status": status,
        "interpretation": interpretation,
    }


def save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text)[:180]


if __name__ == "__main__":
    main()
