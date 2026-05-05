from __future__ import annotations

import json
import re
import traceback
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import seaborn as sns

from .jobs import JobStore, utc_now
from .desktop_export import attach_desktop_bundle
from .literature_explainer import attach_literature_interpretation
from .references import (
    build_marker_profiles,
    celltypist,
    ensure_reference_assets,
    rank_cluster_annotations,
    resolve_final_cluster_labels,
    resolve_species,
    species_display_name,
)
from .cell2location_module import run_cell2location_priority
from .spatial_literature import run_literature_spatial_algorithms


sc.settings.autoshow = False
sns.set_theme(style="whitegrid")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


IMMUNE_CONTEXT_KEYWORDS = {
    "blood",
    "pbmc",
    "immune",
    "marrow",
    "spleen",
    "lymph",
    "leukocyte",
    "tumor",
    "tme",
}


@dataclass(frozen=True)
class AnalysisOptions:
    analysis_mode: str = "auto"
    csv_orientation: str = "cells_by_rows"
    species: str = "auto"
    tissue_context: str = ""
    celltypist_model: str = "auto"
    tempo_condition_column: str = "auto"
    tempo_cell_cycle_column: str = "auto"
    tempo_perturbation_column: str = "auto"
    tempo_spatial_key: str = "auto"
    min_genes: int = 200
    min_cells: int = 3
    max_pct_mt: float = 20.0
    n_top_genes: int = 2000
    n_neighbors: int = 15
    n_pcs: int = 30
    leiden_resolution: float = 0.6
    umap_min_dist: float = 0.5
    umap_spread: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_analysis_job(
    job_store: JobStore,
    job_id: str,
    input_path: Path,
    options: AnalysisOptions,
) -> None:
    try:
        job_store.update_job(
            job_id,
            status="running",
            progress=5,
            message="正在读取单细胞数据。",
        )
        summary, artifacts = _run_analysis(job_store, job_id, input_path, options)
        summary, artifacts = attach_literature_interpretation(job_store, job_id, summary, artifacts)
        summary, artifacts = attach_desktop_bundle(job_store, job_id, summary, artifacts)
        job_store.update_job(
            job_id,
            status="completed",
            progress=100,
            message="单细胞分析已完成。",
            summary=summary,
            artifacts=artifacts,
            completed_at=utc_now(),
            error=None,
        )
    except Exception as exc:
        job_store.update_job(
            job_id,
            status="failed",
            progress=100,
            message="单细胞分析失败。",
            completed_at=utc_now(),
            error={"message": str(exc), "traceback": traceback.format_exc()},
        )


def _run_analysis(
    job_store: JobStore,
    job_id: str,
    input_path: Path,
    options: AnalysisOptions,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    run_dir = job_store.run_dir(job_id)
    artifacts_dir = job_store.artifacts_dir(job_id)

    adata, detected_format = load_dataset(
        input_path=input_path,
        workspace=run_dir,
        csv_orientation=options.csv_orientation,
    )
    adata.obs_names_make_unique()
    adata.var_names_make_unique()

    original_cells = int(adata.n_obs)
    original_genes = int(adata.n_vars)
    preserve_input_cluster_column(adata)
    tempo_context = detect_tempo_context(adata, options, input_path)

    if original_cells < 50:
        raise ValueError("上传数据读取后少于 50 个细胞。")
    if original_genes < 100:
        raise ValueError("上传数据读取后少于 100 个基因。")

    resolved_species = resolve_species(options.species, list(map(str, adata.var_names)))
    resolved_celltypist_model = choose_celltypist_model(
        requested_model=options.celltypist_model,
        species=resolved_species,
        tissue_context=options.tissue_context,
    )

    ensure_reference_assets(celltypist_model=resolved_celltypist_model if resolved_celltypist_model else None)

    adata.var["mt"] = build_mito_mask(adata.var_names, resolved_species)
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True, percent_top=None)

    job_store.update_job(
        job_id,
        progress=18,
        message="正在过滤细胞和基因。",
    )

    sc.pp.filter_cells(adata, min_genes=options.min_genes)
    if options.max_pct_mt > 0 and "pct_counts_mt" in adata.obs:
        adata = adata[adata.obs["pct_counts_mt"] <= options.max_pct_mt].copy()
    sc.pp.filter_genes(adata, min_cells=options.min_cells)

    filtered_cells = int(adata.n_obs)
    filtered_genes = int(adata.n_vars)

    if filtered_cells < 30:
        raise ValueError("过滤后剩余细胞太少，请降低过滤阈值后重试。")
    if filtered_genes < 100:
        raise ValueError("过滤后剩余基因太少，请降低过滤阈值后重试。")

    create_qc_overview(adata, artifacts_dir / "qc_overview.png")

    job_store.update_job(
        job_id,
        progress=34,
        message="正在归一化表达矩阵并计算降维结果。",
    )

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    normalized_full = adata.copy()

    sc.pp.highly_variable_genes(normalized_full, n_top_genes=min(options.n_top_genes, max(200, filtered_genes - 1)), flavor="seurat")
    highly_variable_count = int(normalized_full.var["highly_variable"].sum())

    embedding_adata = normalized_full[:, normalized_full.var["highly_variable"]].copy()
    sc.pp.scale(embedding_adata, max_value=10)
    sc.tl.pca(embedding_adata, svd_solver="arpack")
    create_pca_variance_plot(embedding_adata, artifacts_dir / "pca_variance.png")

    neighbors = min(options.n_neighbors, max(5, embedding_adata.n_obs - 1))
    n_pcs = min(options.n_pcs, embedding_adata.n_vars - 1, embedding_adata.n_obs - 1)
    if n_pcs < 2:
        raise ValueError("过滤后数据太小，无法进行 PCA/UMAP。")

    sc.pp.neighbors(embedding_adata, n_neighbors=neighbors, n_pcs=n_pcs)
    sc.tl.umap(embedding_adata, min_dist=options.umap_min_dist, spread=options.umap_spread)
    sc.tl.leiden(
        embedding_adata,
        resolution=options.leiden_resolution,
        key_added="cluster",
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )

    normalized_full.obs["cluster"] = embedding_adata.obs["cluster"].astype(str).values
    normalized_full.obsm["X_umap"] = embedding_adata.obsm["X_umap"].copy()
    normalized_full.obsm["X_pca"] = embedding_adata.obsm["X_pca"].copy()
    normalized_full.uns["neighbors"] = embedding_adata.uns["neighbors"].copy()
    normalized_full.uns["pca"] = embedding_adata.uns["pca"].copy()

    job_store.update_job(
        job_id,
        progress=55,
        message="正在计算 marker 基因并匹配公共注释数据库。",
    )

    sc.tl.rank_genes_groups(normalized_full, "cluster", method="wilcoxon")
    markers_df = sc.get.rank_genes_groups_df(normalized_full, group=None)
    markers_df.to_csv(artifacts_dir / "markers_all.csv", index=False)
    markers_top10 = markers_df.groupby("group", group_keys=False, observed=False).head(10)
    markers_top10.to_csv(artifacts_dir / "markers_top10.csv", index=False)

    marker_profiles = build_marker_profiles(resolved_species, options.tissue_context)
    cluster_annotation_candidates, marker_cluster_map = rank_cluster_annotations(markers_df, marker_profiles)
    cluster_annotation_candidates.to_csv(artifacts_dir / "cluster_annotation_candidates.csv", index=False)

    cluster_labels = normalized_full.obs["cluster"].astype(str)
    normalized_full.obs["marker_consensus_label"] = cluster_labels.map(marker_cluster_map).fillna("Unresolved")

    celltypist_note = describe_celltypist_choice(
        requested_model=options.celltypist_model,
        species=resolved_species,
        resolved_model=resolved_celltypist_model,
    )
    celltypist_cluster_map: dict[str, tuple[str, float]] | None = None
    celltypist_predictions: pd.DataFrame | None = None
    if resolved_celltypist_model:
        celltypist_predictions, celltypist_cluster_map, celltypist_note = run_celltypist_annotation(
            normalized_full,
            resolved_celltypist_model,
        )
        if celltypist_predictions is not None:
            celltypist_predictions.to_csv(artifacts_dir / "celltypist_predictions.csv", index=False)
            normalized_full.obs = normalized_full.obs.join(
                celltypist_predictions.set_index("cell_id")[
                    ["celltypist_label", "celltypist_confidence"]
                ],
                how="left",
            )
            if "celltypist_label" in normalized_full.obs:
                create_umap_plot(
                    normalized_full,
                    artifacts_dir / "umap_celltypist.png",
                    color="celltypist_label",
                )

    cluster_summary = resolve_final_cluster_labels(
        marker_cluster_map=marker_cluster_map,
        marker_annotations=cluster_annotation_candidates,
        celltypist_cluster_map=celltypist_cluster_map,
    )
    job_store.update_job(
        job_id,
        progress=66,
        message="正在建立 RNA 动力学线索：TEMPO、拟时间、程序分数和 cluster 流向。",
    )
    tempo_result = run_tempo_map_analysis(
        normalized_full,
        markers_top10=markers_top10,
        tempo_context=tempo_context,
        artifacts_dir=artifacts_dir,
    )
    if tempo_result["enabled"] and not tempo_result["state_summary"].empty:
        cluster_summary = apply_tempo_state_labels(cluster_summary, tempo_result["state_summary"])

    cluster_summary.to_csv(artifacts_dir / "cluster_annotations.csv", index=False)
    final_cluster_map = dict(zip(cluster_summary["cluster"].astype(str), cluster_summary["final_label"]))
    normalized_full.obs["final_cell_type"] = cluster_labels.map(final_cluster_map).fillna("Unresolved")

    create_umap_plot(normalized_full, artifacts_dir / "umap_clusters.png", color="cluster")
    create_umap_plot(
        normalized_full,
        artifacts_dir / "umap_qc.png",
        color=["total_counts", "n_genes_by_counts", "pct_counts_mt"],
    )
    create_umap_plot(normalized_full, artifacts_dir / "umap_marker_annotation.png", color="marker_consensus_label")
    create_umap_plot(normalized_full, artifacts_dir / "umap_final_annotation.png", color="final_cell_type")
    create_marker_ranking_plot(normalized_full, artifacts_dir / "marker_rankings.png")
    create_qc_violin_plot(normalized_full, artifacts_dir / "violin_qc_by_cluster.png")

    selected_marker_genes = select_plot_marker_genes(markers_top10)
    if selected_marker_genes:
        create_gene_violin_plot(normalized_full, selected_marker_genes, artifacts_dir / "violin_marker_genes.png")
        create_dotplot(normalized_full, selected_marker_genes, artifacts_dir / "dotplot_marker_genes.png")

    rna_dynamics_result = run_rna_dynamics_analysis(
        normalized_full,
        marker_genes=selected_marker_genes,
        artifacts_dir=artifacts_dir,
    )
    cell2location_result = run_cell2location_priority(
        normalized_full,
        artifacts_dir=artifacts_dir,
        spatial_key=tempo_context.get("spatial_key"),
    )
    literature_spatial_result = run_literature_spatial_algorithms(
        normalized_full,
        artifacts_dir=artifacts_dir,
        spatial_key=tempo_context.get("spatial_key"),
    )

    job_store.update_job(
        job_id,
        progress=84,
        message="正在写入图表和可下载结果。",
    )

    obs_export = normalized_full.obs.copy()
    if "X_umap" in normalized_full.obsm:
        obs_export["umap_1"] = normalized_full.obsm["X_umap"][:, 0]
        obs_export["umap_2"] = normalized_full.obsm["X_umap"][:, 1]
    obs_export.to_csv(artifacts_dir / "cell_metadata.csv")

    normalized_full.write_h5ad(artifacts_dir / "processed_data.h5ad")

    cluster_sizes = (
        normalized_full.obs["cluster"]
        .value_counts()
        .sort_index()
        .astype(int)
        .to_dict()
    )

    annotation_sources = load_annotation_sources()
    return_outputs = [
        "质控总览图",
        "PCA 方差解释图",
        "按 cluster 着色的 UMAP",
        "按注释着色的 UMAP",
        "质控小提琴图",
        "marker 基因小提琴图",
        "marker 基因 dot plot",
        "marker 基因表",
        "cluster 注释表",
        "RNA 动力学拟时间、cluster 流向和程序分数",
        "文献空间组学算法层：空间 QC、空间域、空间自相关、空间梯度和邻域富集",
        "处理后的 h5ad",
    ]
    if tempo_result["enabled"]:
        return_outputs.extend(
            [
                "TEMPO-map 条件/细胞周期/扰动交叉表",
                "TEMPO-map 动力学状态表",
                "TEMPO-map 条件组成图",
                "TEMPO-map 空间坐标图",
                "RNA 程序热图",
                "伪动力学斜率表和趋势图",
            ]
        )
    summary = {
        "analysis_type": "scrna",
        "analysis_mode": "tempo_map" if tempo_result["enabled"] else "standard_scrna",
        "input_format": detected_format,
        "input_requirements": {
            "accepted_formats": [".h5ad", "10x .h5", ".loom", ".csv", ".tsv", ".txt", ".zip with 10x or single-file dataset"],
            "expected_content": "带有基因符号的单细胞表达矩阵，可以是细胞 x 基因或基因 x 细胞。",
        },
        "return_outputs": return_outputs,
        "species": resolved_species,
        "species_label": species_display_name(resolved_species),
        "tissue_context": options.tissue_context or "未填写",
        "celltypist_model": resolved_celltypist_model or "未使用",
        "celltypist_note": celltypist_note,
        "annotation_sources": annotation_sources,
        "original_cells": original_cells,
        "original_genes": original_genes,
        "filtered_cells": filtered_cells,
        "filtered_genes": filtered_genes,
        "highly_variable_genes": highly_variable_count,
        "clusters_detected": int(normalized_full.obs["cluster"].nunique()),
        "cluster_sizes": cluster_sizes,
        "median_genes_per_cell": round(float(normalized_full.obs["n_genes_by_counts"].median()), 2),
        "median_counts_per_cell": round(float(normalized_full.obs["total_counts"].median()), 2),
        "median_mt_percent": round(float(normalized_full.obs["pct_counts_mt"].median()), 2),
        "tempo_map": tempo_result["summary"],
        "rna_dynamics": rna_dynamics_result["summary"],
        "cell2location": cell2location_result["summary"],
        "literature_spatial": literature_spatial_result["summary"],
    }
    (artifacts_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    artifacts = [
        artifact("质控总览", "qc_overview.png", "image", "展示每个细胞的基因数、counts 数和线粒体比例分布。"),
        artifact("PCA 方差解释", "pca_variance.png", "image", "展示前若干主成分解释的方差比例。"),
        artifact("UMAP 聚类图", "umap_clusters.png", "image", "按 Leiden cluster 着色的 UMAP 图。"),
        artifact("UMAP 质控图", "umap_qc.png", "image", "按 counts、检测基因数和线粒体比例着色的 UMAP 图。"),
        artifact("UMAP marker 注释图", "umap_marker_annotation.png", "image", "按公共 marker 数据库共识标签着色的 UMAP 图。"),
        artifact("UMAP 最终注释图", "umap_final_annotation.png", "image", "按最终整合细胞类型标签着色的 UMAP 图。"),
        artifact("质控小提琴图", "violin_qc_by_cluster.png", "image", "按 cluster 分组展示关键质控指标。"),
        artifact("marker 排名图", "marker_rankings.png", "image", "展示每个 cluster 的 top marker 基因。"),
        artifact("marker 基因小提琴图", "violin_marker_genes.png", "image", "展示代表性 marker 基因在各 cluster 中的表达。"),
        artifact("marker 基因 dot plot", "dotplot_marker_genes.png", "image", "展示代表性 marker 基因在各 cluster 中的表达比例和强度。"),
        artifact("分析摘要 JSON", "summary.json", "download", "机器可读的分析摘要。"),
        artifact("细胞元数据", "cell_metadata.csv", "download", "每个细胞的质控指标、cluster、UMAP 坐标和注释标签。"),
        artifact("Top marker 表", "markers_top10.csv", "download", "每个 cluster 的前 10 个 marker 基因。"),
        artifact("完整 marker 表", "markers_all.csv", "download", "所有 cluster 的差异表达结果。"),
        artifact("Cluster 注释表", "cluster_annotations.csv", "download", "cluster 水平的最终细胞类型注释表。"),
        artifact("注释候选表", "cluster_annotation_candidates.csv", "download", "来自公共 marker 数据库的候选细胞类型和匹配证据。"),
        artifact("处理后的 h5ad", "processed_data.h5ad", "download", "可用于后续分析的 AnnData 对象。"),
    ]
    artifacts.extend(rna_dynamics_result["artifacts"])
    artifacts.extend(cell2location_result["artifacts"])
    artifacts.extend(literature_spatial_result["artifacts"])
    if tempo_result["enabled"]:
        artifacts.extend(tempo_result["artifacts"])
    if celltypist_predictions is not None:
        artifacts.extend(
            [
                artifact("CellTypist UMAP", "umap_celltypist.png", "image", "按 CellTypist 标签着色的 UMAP 图。"),
                artifact("CellTypist 预测表", "celltypist_predictions.csv", "download", "每个细胞的 CellTypist 预测标签和置信度。"),
            ]
        )
    return summary, artifacts


def artifact(label: str, filename: str, kind: str, description: str) -> dict[str, str]:
    return {
        "label": label,
        "filename": filename,
        "kind": kind,
        "description": description,
    }


TEMPO_SENTINEL_GENES = {
    "METTL3",
    "METTL14",
    "YTHDC1",
    "YTHDC2",
    "YTHDF1",
    "YTHDF2",
    "YTHDF3",
    "MALAT1",
    "NEAT1",
}

TEMPO_GENE_PROGRAMS = {
    "m6A_RNA_binding": ["METTL3", "METTL14", "YTHDC1", "YTHDC2", "YTHDF1", "YTHDF2", "YTHDF3", "HNRNPC", "IGF2BP1", "IGF2BP2", "IGF2BP3"],
    "lncRNA_nuclear_retention": ["MALAT1", "NEAT1", "HOTAIRM1", "SNHG17"],
    "RNA_processing_splicing": ["PRPF31", "SRRM2", "HNRNPA2B1", "DDX3X", "CNOT1", "EIF3B", "ETF1", "NUP160"],
    "cell_cycle_proliferation": ["TYMS", "MKI67", "TOP2A", "CENPF", "UBE2C", "BIRC5", "CCNB1", "CCNB2", "CDK1", "MCM2", "NCAPG"],
    "early_response_matrix": ["CTGF", "ATF3", "DUSP1", "JUN", "FOS", "SPARC", "LAMC1"],
}

RNA_DYNAMIC_PROGRAMS = {
    "splicing_processing": ["SRSF1", "SRSF2", "SRSF3", "SF3B1", "PRPF8", "PRPF31", "HNRNPA1", "HNRNPA2B1"],
    "rna_decay_exosome": ["EXOSC1", "EXOSC2", "EXOSC3", "EXOSC4", "EXOSC5", "XRN1", "CNOT1", "CNOT7", "DCP1A", "DCP2"],
    "translation_ribosome": ["RPLP0", "RPL3", "RPL7", "RPL13A", "RPS3", "RPS6", "RPS18", "EIF3A", "EIF4E", "EEF1A1"],
    "cell_cycle_progression": ["MKI67", "TOP2A", "UBE2C", "BIRC5", "CCNB1", "CCNB2", "CDK1", "MCM2", "MCM5", "PCNA"],
    "stress_immediate_response": ["FOS", "JUN", "ATF3", "DUSP1", "EGR1", "HSPA1A", "HSP90AA1", "DNAJB1"],
    "mitochondrial_activity": ["MT-CO1", "MT-CO2", "MT-ND1", "MT-ND2", "MT-ATP6", "NDUFA1", "ATP5F1A", "COX4I1"],
}


def preserve_input_cluster_column(adata: ad.AnnData) -> None:
    if "cluster" in adata.obs and "input_cluster" not in adata.obs:
        adata.obs["input_cluster"] = adata.obs["cluster"].astype(str)


def detect_tempo_context(adata: ad.AnnData, options: AnalysisOptions, input_path: Path) -> dict[str, Any]:
    condition_column = resolve_optional_obs_column(
        adata,
        options.tempo_condition_column,
        ["condition", "timepoint", "time_point", "labeling", "chase", "wash", "sample_condition"],
    )
    cell_cycle_column = resolve_optional_obs_column(
        adata,
        options.tempo_cell_cycle_column,
        ["cell_cycle", "cellcycle", "phase", "cell_cycle_phase"],
    )
    perturbation_column = resolve_optional_obs_column(
        adata,
        options.tempo_perturbation_column,
        ["KD_label", "perturbation", "treatment", "knockdown", "siRNA", "input_cluster"],
    )
    spatial_key = resolve_spatial_key(adata, options.tempo_spatial_key)
    has_condition_signature = bool(condition_column and obs_values_look_tempo_like(adata.obs[condition_column]))
    gene_overlap = len(TEMPO_SENTINEL_GENES & {str(gene).upper() for gene in adata.var_names})
    filename_hint = "tempo" in input_path.name.lower()

    requested_mode = (options.analysis_mode or "auto").strip().lower()
    forced = requested_mode in {"tempo_map", "tempo", "tempomap"}
    disabled = requested_mode in {"standard_scrna", "scrna", "off", "none"}
    auto_detected = has_condition_signature and (spatial_key is not None or gene_overlap >= 4 or filename_hint)
    enabled = forced or (not disabled and auto_detected)

    status = "已启用 TEMPO-map 专用解释层。" if enabled else "按普通单细胞 RNA-seq 流程运行。"
    if forced and not condition_column:
        status = "已强制启用 TEMPO-map 模式，但没有找到条件列；我会先输出空间、marker 和聚类层面的状态线索。"
    elif enabled and auto_detected:
        status = "自动识别到 TEMPO-map / pulse-chase 数据特征，已启用 TEMPO-map 专用解释层。"

    return {
        "enabled": enabled,
        "requested_mode": requested_mode,
        "status": status,
        "condition_column": condition_column,
        "cell_cycle_column": cell_cycle_column,
        "perturbation_column": perturbation_column,
        "spatial_key": spatial_key,
        "gene_overlap": gene_overlap,
        "has_condition_signature": has_condition_signature,
        "filename_hint": filename_hint,
    }


def resolve_optional_obs_column(adata: ad.AnnData, requested: str, candidates: list[str]) -> str | None:
    requested = (requested or "auto").strip()
    if requested.lower() in {"none", "off", "不使用"}:
        return None
    if requested and requested.lower() != "auto":
        return requested if requested in adata.obs else None

    lower_to_original = {str(column).lower(): str(column) for column in adata.obs.columns}
    for candidate in candidates:
        match = lower_to_original.get(candidate.lower())
        if match is not None:
            return match
    return None


def resolve_spatial_key(adata: ad.AnnData, requested: str) -> str | None:
    requested = (requested or "auto").strip()
    if requested.lower() in {"none", "off", "不使用"}:
        return None
    if requested and requested.lower() != "auto":
        if requested in adata.obsm:
            return f"obsm:{requested}"
        if all(column in adata.obs for column in requested.split(",")):
            return f"obs:{requested}"
        return None
    for key in ("spatial_xyz", "spatial", "X_spatial"):
        if key in adata.obsm:
            return f"obsm:{key}"
    if all(column in adata.obs for column in ("X", "Y", "Z")):
        return "obs:X,Y,Z"
    if all(column in adata.obs for column in ("x", "y", "z")):
        return "obs:x,y,z"
    if all(column in adata.obs for column in ("X", "Y")):
        return "obs:X,Y"
    return None


def obs_values_look_tempo_like(series: pd.Series) -> bool:
    values = " ".join(series.dropna().astype(str).head(200).str.lower().tolist())
    return any(keyword in values for keyword in ("labeling", "wash", "pulse", "chase", "20h", "1h", "tempo"))


def run_tempo_map_analysis(
    adata: ad.AnnData,
    markers_top10: pd.DataFrame,
    tempo_context: dict[str, Any],
    artifacts_dir: Path,
) -> dict[str, Any]:
    if not tempo_context["enabled"]:
        return {
            "enabled": False,
            "state_summary": pd.DataFrame(),
            "artifacts": [],
            "summary": {
                "enabled": False,
                "status": tempo_context["status"],
            },
        }

    artifacts: list[dict[str, str]] = []
    condition_column = tempo_context.get("condition_column")
    cell_cycle_column = tempo_context.get("cell_cycle_column")
    perturbation_column = tempo_context.get("perturbation_column")
    spatial_key = tempo_context.get("spatial_key")

    program_columns, program_details = add_tempo_gene_program_scores(adata)
    state_summary = build_tempo_state_summary(
        adata=adata,
        markers_top10=markers_top10,
        condition_column=condition_column,
        cell_cycle_column=cell_cycle_column,
        perturbation_column=perturbation_column,
        program_columns=program_columns,
    )
    state_summary.to_csv(artifacts_dir / "tempo_cluster_state_summary.csv", index=False)
    state_map = dict(zip(state_summary["cluster"].astype(str), state_summary["tempo_state_label"].astype(str)))
    adata.obs["tempo_state"] = adata.obs["cluster"].astype(str).map(state_map).fillna("TEMPO-map 状态未解析")

    if condition_column:
        write_cluster_crosstab(adata, condition_column, artifacts_dir, "tempo_cluster_by_condition")
        create_umap_plot(adata, artifacts_dir / "tempo_umap_condition.png", color=condition_column)
        artifacts.append(artifact("TEMPO 条件 UMAP", "tempo_umap_condition.png", "image", "按 pulse/wash/steady-state 条件给 UMAP 着色，检查聚类是否真的跟时间结构有关。"))
        create_tempo_condition_trajectory_plot(adata, condition_column, program_columns, artifacts_dir / "tempo_condition_trajectory.png")
        artifacts.append(artifact("TEMPO 条件趋势图", "tempo_condition_trajectory.png", "image", "沿 labeling/wash 时间查看 counts、检测基因数和 RNA 程序分数的变化。"))
        slopes = estimate_tempo_gene_slopes(adata, condition_column)
        if not slopes.empty:
            slopes.to_csv(artifacts_dir / "tempo_pseudokinetic_gene_slopes.csv", index=False)
            create_tempo_gene_slope_plot(slopes, artifacts_dir / "tempo_pseudokinetic_gene_slopes.png")
            artifacts.append(artifact("TEMPO 伪动力学斜率图", "tempo_pseudokinetic_gene_slopes.png", "image", "用 chase 时间下的平均表达变化估计每个基因的趋势斜率；这是近似指标，不等同于论文里的完整动力学常数。"))
            artifacts.append(artifact("TEMPO 伪动力学斜率表", "tempo_pseudokinetic_gene_slopes.csv", "download", "每个基因随 wash/chase 时间变化的近似表达斜率和 decay proxy。"))
        kinetic_parameters = estimate_tempo_kinetic_parameters(adata, condition_column)
        if not kinetic_parameters.empty:
            kinetic_parameters.to_csv(artifacts_dir / "tempo_kinetic_parameters.csv", index=False)
            create_tempo_kinetic_parameter_plot(kinetic_parameters, artifacts_dir / "tempo_kinetic_parameters.png")
            artifacts.append(artifact("TEMPO α/β/λ/γ 参数图", "tempo_kinetic_parameters.png", "image", "抽取 TEMPOmap 官方动力学思想：估计 total RNA beta 降解趋势、alpha 合成 proxy；若有核/胞质层则补充 export/localization proxy。"))
            artifacts.append(artifact("TEMPO α/β/λ/γ 参数表", "tempo_kinetic_parameters.csv", "download", "按基因输出 beta_decay、alpha_synthesis_proxy、nuclear_decay_ked、export_lambda_proxy 和 localization_gamma_proxy。"))

    if cell_cycle_column:
        write_cluster_crosstab(adata, cell_cycle_column, artifacts_dir, "tempo_cluster_by_cell_cycle")
        create_umap_plot(adata, artifacts_dir / "tempo_umap_cell_cycle.png", color=cell_cycle_column)
        artifacts.append(artifact("TEMPO 细胞周期 UMAP", "tempo_umap_cell_cycle.png", "image", "按细胞周期给 UMAP 着色，判断动力学状态是否被 G1/S/G2M 驱动。"))

    if perturbation_column:
        write_cluster_crosstab(adata, perturbation_column, artifacts_dir, "tempo_cluster_by_perturbation")
        create_umap_plot(adata, artifacts_dir / "tempo_umap_perturbation.png", color=perturbation_column)
        artifacts.append(artifact("TEMPO 扰动标签 UMAP", "tempo_umap_perturbation.png", "image", "按敲低、处理或原始分组给 UMAP 着色，检查 siControl/siYTHDC1 等处理是否影响聚类。"))

    composition_columns = [column for column in (condition_column, cell_cycle_column, perturbation_column) if column]
    if composition_columns:
        create_tempo_composition_plot(adata, composition_columns, artifacts_dir / "tempo_cluster_composition.png")
        artifacts.append(artifact("TEMPO cluster 组成图", "tempo_cluster_composition.png", "image", "每个 cluster 内不同实验条件、细胞周期或扰动标签的占比。"))

    if program_columns:
        program_summary = summarize_tempo_programs(adata, program_columns)
        program_summary.to_csv(artifacts_dir / "tempo_gene_program_scores.csv", index=False)
        create_tempo_program_heatmap(program_summary, artifacts_dir / "tempo_gene_program_heatmap.png")
        artifacts.append(artifact("TEMPO RNA 程序热图", "tempo_gene_program_heatmap.png", "image", "展示 m6A/RNA 结合、lncRNA 核滞留、剪接处理、细胞周期等程序在各 cluster 的强弱。"))
        artifacts.append(artifact("TEMPO RNA 程序分数表", "tempo_gene_program_scores.csv", "download", "cluster 水平的 RNA 程序平均分数。"))

    if spatial_key:
        create_tempo_spatial_plot(adata, spatial_key, artifacts_dir / "tempo_spatial_clusters.png", color_column="tempo_state")
        artifacts.append(artifact("TEMPO 空间状态图", "tempo_spatial_clusters.png", "image", "利用 X/Y/Z 或 obsm 空间坐标展示 TEMPO-map 动力学状态在空间中的分布。"))
        spatial_neighbors = estimate_spatial_neighbor_enrichment(adata, spatial_key)
        if not spatial_neighbors.empty:
            spatial_neighbors.to_csv(artifacts_dir / "tempo_spatial_neighbor_enrichment.csv", index=False)
            create_spatial_neighbor_heatmap(spatial_neighbors, artifacts_dir / "tempo_spatial_neighbor_enrichment.png")
            artifacts.append(artifact("TEMPO 空间邻域富集图", "tempo_spatial_neighbor_enrichment.png", "image", "借鉴 TEMPOmap 空间邻近分析思想，统计不同动力学状态在空间近邻中的富集或回避。"))
            artifacts.append(artifact("TEMPO 空间邻域富集表", "tempo_spatial_neighbor_enrichment.csv", "download", "每个 cluster 周围近邻状态的观察占比、背景占比和 log2 富集倍数。"))

    artifacts.append(artifact("TEMPO 动力学状态表", "tempo_cluster_state_summary.csv", "download", "每个 cluster 的条件组成、细胞周期组成、扰动组成、QC、top marker 和 TEMPO-map 状态标签。"))
    for name, label in (
        ("tempo_cluster_by_condition_counts.csv", "TEMPO 条件交叉表"),
        ("tempo_cluster_by_condition_percent.csv", "TEMPO 条件占比表"),
        ("tempo_cluster_by_cell_cycle_counts.csv", "TEMPO 细胞周期交叉表"),
        ("tempo_cluster_by_cell_cycle_percent.csv", "TEMPO 细胞周期占比表"),
        ("tempo_cluster_by_perturbation_counts.csv", "TEMPO 扰动交叉表"),
        ("tempo_cluster_by_perturbation_percent.csv", "TEMPO 扰动占比表"),
    ):
        if (artifacts_dir / name).exists():
            artifacts.append(artifact(label, name, "download", "用于判断聚类是否由实验条件、细胞周期或处理标签驱动。"))

    kinetic_status = (
        "已输出基于 chase/wash 时间的伪动力学趋势。若要复现文章级 α、β、λ、γ，需要进一步接入分子级新生 RNA、核/胞质定位和模型拟合。"
        if condition_column
        else "未找到可解析的 pulse/wash 条件列，所以本次只输出聚类、空间和 marker 层面的 TEMPO 状态线索。"
    )
    summary = {
        "enabled": True,
        "status": tempo_context["status"],
        "condition_column": condition_column or "未找到",
        "cell_cycle_column": cell_cycle_column or "未找到",
        "perturbation_column": perturbation_column or "未找到",
        "spatial_key": spatial_key or "未找到",
        "sentinel_gene_overlap": tempo_context.get("gene_overlap", 0),
        "programs_detected": program_details,
        "interpretation_warning": "TEMPO-map 模式下，最终标签优先解释为 RNA 动力学/实验状态；公共细胞类型数据库只作为候选参考，不建议直接写成细胞身份结论。",
        "kinetic_status": kinetic_status,
    }
    return {
        "enabled": True,
        "state_summary": state_summary,
        "artifacts": artifacts,
        "summary": summary,
    }


def add_tempo_gene_program_scores(adata: ad.AnnData) -> tuple[list[str], list[dict[str, Any]]]:
    lookup = {str(gene).upper(): str(gene) for gene in adata.var_names}
    program_columns: list[str] = []
    details: list[dict[str, Any]] = []
    for program, genes in TEMPO_GENE_PROGRAMS.items():
        available = [lookup[gene] for gene in genes if gene in lookup]
        if not available:
            continue
        column = f"tempo_program_{program}"
        adata.obs[column] = matrix_mean(adata[:, available].X, axis=1)
        program_columns.append(column)
        details.append({"program": program, "matched_genes": ", ".join(available), "matched_gene_count": len(available)})
    return program_columns, details


def build_tempo_state_summary(
    adata: ad.AnnData,
    markers_top10: pd.DataFrame,
    condition_column: str | None,
    cell_cycle_column: str | None,
    perturbation_column: str | None,
    program_columns: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    marker_map = {
        str(cluster): ", ".join(frame.head(6)["names"].astype(str).tolist())
        for cluster, frame in markers_top10.groupby("group")
    }
    for cluster, subset in adata.obs.groupby("cluster", observed=False):
        cluster_key = str(cluster)
        row: dict[str, Any] = {
            "cluster": cluster_key,
            "cells": int(len(subset)),
            "top_markers": marker_map.get(cluster_key, ""),
            "median_total_counts": round(float(subset["total_counts"].median()), 3) if "total_counts" in subset else None,
            "median_n_genes": round(float(subset["n_genes_by_counts"].median()), 3) if "n_genes_by_counts" in subset else None,
        }
        if "volume" in subset:
            row["median_volume"] = round(float(pd.to_numeric(subset["volume"], errors="coerce").median()), 3)
        condition_label, condition_fraction = top_category(subset, condition_column)
        cycle_label, cycle_fraction = top_category(subset, cell_cycle_column)
        perturb_label, perturb_fraction = top_category(subset, perturbation_column)
        row.update(
            {
                "top_condition": condition_label,
                "top_condition_fraction": condition_fraction,
                "top_cell_cycle": cycle_label,
                "top_cell_cycle_fraction": cycle_fraction,
                "top_perturbation": perturb_label,
                "top_perturbation_fraction": perturb_fraction,
            }
        )
        for program_column in program_columns:
            row[program_column] = round(float(subset[program_column].mean()), 4)
        label, basis = infer_tempo_state_label(row)
        row["tempo_state_label"] = label
        row["tempo_state_basis"] = basis
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cluster")


def apply_tempo_state_labels(cluster_summary: pd.DataFrame, state_summary: pd.DataFrame) -> pd.DataFrame:
    merged = cluster_summary.copy()
    merged["cluster"] = merged["cluster"].astype(str)
    state = state_summary[["cluster", "tempo_state_label", "tempo_state_basis", "top_condition", "top_condition_fraction", "top_cell_cycle", "top_cell_cycle_fraction", "top_perturbation", "top_perturbation_fraction"]].copy()
    state["cluster"] = state["cluster"].astype(str)
    merged = merged.merge(state, on="cluster", how="left")
    merged["public_marker_label"] = merged["marker_consensus_label"]
    mask = merged["tempo_state_label"].notna()
    merged.loc[mask, "final_label"] = merged.loc[mask, "tempo_state_label"]
    merged.loc[mask, "annotation_basis"] = "TEMPO-map 动力学状态"
    return merged


def top_category(frame: pd.DataFrame, column: str | None) -> tuple[str, float]:
    if not column or column not in frame:
        return "未找到", 0.0
    counts = frame[column].astype(str).replace({"nan": "缺失"}).value_counts(dropna=False)
    if counts.empty:
        return "未找到", 0.0
    return str(counts.index[0]), round(float(counts.iloc[0] / counts.sum()), 4)


def infer_tempo_state_label(row: dict[str, Any]) -> tuple[str, str]:
    condition = str(row.get("top_condition", "")).lower()
    markers = str(row.get("top_markers", "")).upper()
    cycle = str(row.get("top_cell_cycle", ""))
    condition_fraction = float(row.get("top_condition_fraction") or 0)
    details: list[str] = []

    if "20h" in condition:
        label = "20h steady-state reference / 高 RNA 丰度状态"
        details.append(f"主要来自 {row.get('top_condition')} ({condition_fraction:.1%})")
    elif "6h" in condition or "4h" in condition:
        label = "late chase / RNA turnover-enriched state"
        details.append(f"主要来自较晚 wash/chase 条件：{row.get('top_condition')} ({condition_fraction:.1%})")
    elif "2h" in condition:
        label = "mid chase transition state"
        details.append(f"主要来自中期 wash/chase 条件：{row.get('top_condition')} ({condition_fraction:.1%})")
    elif "wash" in condition or "1h labeling" in condition or "pulse" in condition:
        label = "early pulse / early wash state"
        details.append(f"主要来自早期 pulse/wash 条件：{row.get('top_condition')} ({condition_fraction:.1%})")
    else:
        label = "TEMPO-map expression state"
        details.append("没有明确时间条件，按表达和 marker 先给出状态标签")

    if any(gene in markers for gene in ("YTHDF", "YTHDC", "METTL")):
        details.append("top marker 含 m6A/RNA-binding 相关基因")
    if any(gene in markers for gene in ("TYMS", "MKI67", "TOP2A", "CENPF", "UBE2C", "NCAPG")):
        details.append("top marker 含细胞周期/增殖相关基因")
    if cycle not in {"", "未找到"}:
        details.append(f"主要细胞周期为 {cycle} ({float(row.get('top_cell_cycle_fraction') or 0):.1%})")
    return label, "；".join(details)


def write_cluster_crosstab(adata: ad.AnnData, column: str, artifacts_dir: Path, prefix: str) -> None:
    table = pd.crosstab(adata.obs["cluster"].astype(str), adata.obs[column].astype(str), dropna=False)
    percent = table.div(table.sum(axis=1), axis=0).fillna(0) * 100
    table.to_csv(artifacts_dir / f"{prefix}_counts.csv")
    percent.round(3).to_csv(artifacts_dir / f"{prefix}_percent.csv")


def summarize_tempo_programs(adata: ad.AnnData, program_columns: list[str]) -> pd.DataFrame:
    frame = adata.obs[["cluster", *program_columns]].copy()
    return frame.groupby("cluster", observed=False)[program_columns].mean().reset_index()


def create_tempo_composition_plot(adata: ad.AnnData, columns: list[str], output_path: Path) -> None:
    fig, axes = plt.subplots(1, len(columns), figsize=(7 * len(columns), 5), squeeze=False)
    for ax, column in zip(axes.ravel(), columns):
        table = pd.crosstab(adata.obs["cluster"].astype(str), adata.obs[column].astype(str), normalize="index") * 100
        table = table.loc[:, table.sum(axis=0).sort_values(ascending=False).index[:10]]
        table.plot(kind="bar", stacked=True, ax=ax, colormap="tab20", width=0.85)
        ax.set_title(f"Cluster 内 {column} 占比")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("占比 (%)")
        ax.legend(title=column, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def create_tempo_program_heatmap(program_summary: pd.DataFrame, output_path: Path) -> None:
    if program_summary.empty:
        return
    heatmap = program_summary.set_index("cluster")
    fig, ax = plt.subplots(figsize=(max(8, heatmap.shape[1] * 2.2), max(4, heatmap.shape[0] * 0.8)))
    sns.heatmap(heatmap, cmap="mako", annot=True, fmt=".2f", ax=ax)
    ax.set_title("TEMPO-map RNA 程序分数")
    ax.set_xlabel("RNA 程序")
    ax.set_ylabel("Cluster")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def create_tempo_spatial_plot(adata: ad.AnnData, spatial_key: str, output_path: Path, color_column: str) -> None:
    coords = get_spatial_coordinates(adata, spatial_key)
    if coords is None or coords.shape[1] < 2:
        return
    n_obs = coords.shape[0]
    max_points = 9000
    if n_obs > max_points:
        rng = np.random.default_rng(42)
        indices = np.sort(rng.choice(n_obs, size=max_points, replace=False))
        coords = coords[indices]
        labels = adata.obs.iloc[indices][color_column].astype(str)
    else:
        labels = adata.obs[color_column].astype(str)
    categories = pd.Categorical(labels)
    colors = categories.codes
    palette = plt.get_cmap("tab20")

    if coords.shape[1] >= 3:
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")
        scatter = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], c=colors, cmap=palette, s=6, alpha=0.65)
        ax.set_zlabel("Z")
    else:
        fig, ax = plt.subplots(figsize=(8, 7))
        scatter = ax.scatter(coords[:, 0], coords[:, 1], c=colors, cmap=palette, s=8, alpha=0.7)
    ax.set_title("TEMPO-map 空间坐标中的动力学状态")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    handles = []
    for code, label in enumerate(categories.categories[:12]):
        handles.append(plt.Line2D([0], [0], marker="o", color="w", label=label, markerfacecolor=palette(code % 20), markersize=8))
    if handles:
        ax.legend(handles=handles, title=color_column, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def get_spatial_coordinates(adata: ad.AnnData, spatial_key: str) -> np.ndarray | None:
    if spatial_key.startswith("obsm:"):
        key = spatial_key.split(":", 1)[1]
        if key not in adata.obsm:
            return None
        return np.asarray(adata.obsm[key])
    if spatial_key.startswith("obs:"):
        columns = spatial_key.split(":", 1)[1].split(",")
        if not all(column in adata.obs for column in columns):
            return None
        return adata.obs[columns].apply(pd.to_numeric, errors="coerce").to_numpy()
    return None


def create_tempo_condition_trajectory_plot(
    adata: ad.AnnData,
    condition_column: str,
    program_columns: list[str],
    output_path: Path,
) -> None:
    frame = adata.obs[[condition_column, "total_counts", "n_genes_by_counts", *program_columns]].copy()
    frame["chase_hour"] = frame[condition_column].map(parse_chase_hour)
    frame = frame.dropna(subset=["chase_hour"])
    if frame["chase_hour"].nunique() < 2:
        return
    grouped = frame.groupby("chase_hour").median(numeric_only=True).sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(grouped.index, grouped["total_counts"], marker="o", label="total_counts")
    axes[0].plot(grouped.index, grouped["n_genes_by_counts"], marker="o", label="n_genes_by_counts")
    axes[0].set_title("随 wash/chase 时间变化的总体信号")
    axes[0].set_xlabel("chase/wash 小时")
    axes[0].legend()
    plotted = False
    for column in program_columns[:5]:
        axes[1].plot(grouped.index, grouped[column], marker="o", label=column.replace("tempo_program_", ""))
        plotted = True
    axes[1].set_title("RNA 程序随时间变化")
    axes[1].set_xlabel("chase/wash 小时")
    if plotted:
        axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def estimate_tempo_gene_slopes(adata: ad.AnnData, condition_column: str) -> pd.DataFrame:
    chase_hours = adata.obs[condition_column].map(parse_chase_hour)
    valid = chase_hours.notna()
    hours = sorted(chase_hours[valid].unique())
    if len(hours) < 3:
        return pd.DataFrame()
    means = []
    used_hours = []
    for hour in hours:
        mask = (chase_hours == hour).to_numpy()
        if mask.sum() < 10:
            continue
        means.append(matrix_mean(adata.X[mask], axis=0))
        used_hours.append(float(hour))
    if len(used_hours) < 3:
        return pd.DataFrame()
    y = np.vstack(means)
    x = np.asarray(used_hours, dtype=float)
    centered = x - x.mean()
    denominator = float(np.sum(centered ** 2))
    slopes = centered @ (y - y.mean(axis=0)) / denominator
    result = pd.DataFrame(
        {
            "gene": adata.var_names.astype(str),
            "slope_log_expression_per_hour": slopes,
            "decay_proxy_negative_slope": -slopes,
            "expression_first_timepoint": y[0],
            "expression_last_timepoint": y[-1],
            "first_chase_hour": used_hours[0],
            "last_chase_hour": used_hours[-1],
            "n_timepoints": len(used_hours),
        }
    )
    return result.sort_values("decay_proxy_negative_slope", ascending=False)


def create_tempo_gene_slope_plot(slopes: pd.DataFrame, output_path: Path) -> None:
    if slopes.empty:
        return
    top_decay = slopes.nlargest(10, "decay_proxy_negative_slope")
    top_accumulation = slopes.nsmallest(10, "decay_proxy_negative_slope")
    plot_df = pd.concat([top_decay, top_accumulation], ignore_index=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = np.where(plot_df["decay_proxy_negative_slope"] >= 0, "#2563eb", "#f97316")
    ax.bar(plot_df["gene"], plot_df["decay_proxy_negative_slope"], color=colors)
    ax.axhline(0, color="#111827", linewidth=1)
    ax.set_title("TEMPO-map 伪动力学：表达随 chase/wash 时间的下降或累积趋势")
    ax.set_ylabel("decay proxy = -slope")
    ax.set_xlabel("基因")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def estimate_tempo_kinetic_parameters(adata: ad.AnnData, condition_column: str) -> pd.DataFrame:
    chase_hours = adata.obs[condition_column].map(parse_chase_hour)
    valid_hours = sorted(hour for hour in chase_hours.dropna().unique() if hour >= 0)
    if 0.0 not in valid_hours or len(valid_hours) < 3:
        return pd.DataFrame()

    total_means = mean_expression_by_time(adata.X, chase_hours, valid_hours, log1p_input=True)
    beta, beta_r2 = fit_decay_against_baseline(total_means, valid_hours, baseline_hour=0.0)
    baseline = total_means[0.0]
    label_time = infer_labeling_duration(adata.obs[condition_column])
    alpha = np.full_like(beta, np.nan, dtype=float)
    positive = beta > 0
    alpha[positive] = beta[positive] * baseline[positive] / (1 - np.exp(-beta[positive] * label_time))

    nucleus_layer = find_layer(adata, ["nucleus", "nuclear", "Nucleus"])
    cytoplasm_layer = find_layer(adata, ["cytoplasm", "cytosol", "Cytoplasm"])
    ked = np.full_like(beta, np.nan, dtype=float)
    ked_r2 = np.full_like(beta, np.nan, dtype=float)
    export_lambda = np.full_like(beta, np.nan, dtype=float)
    localization_gamma = np.full_like(beta, np.nan, dtype=float)
    compartment_note = "没有检测到 nucleus/cytoplasm layer，λ/γ 只保留为空值。"

    if nucleus_layer and cytoplasm_layer:
        nucleus_means = mean_expression_by_time(adata.layers[nucleus_layer], chase_hours, valid_hours, log1p_input=False)
        cytoplasm_means = mean_expression_by_time(adata.layers[cytoplasm_layer], chase_hours, valid_hours, log1p_input=False)
        ked, ked_r2 = fit_decay_against_baseline(nucleus_means, valid_hours, baseline_hour=0.0)
        ratio_by_time = {
            hour: np.log((cytoplasm_means[hour] + 1e-8) / (nucleus_means[hour] + 1e-8))
            for hour in valid_hours
        }
        export_lambda, _ = fit_slope_by_time(ratio_by_time, valid_hours)
        last_hour = max(valid_hours)
        localization_gamma = cytoplasm_means[last_hour] / (cytoplasm_means[last_hour] + nucleus_means[last_hour] + 1e-8)
        compartment_note = f"使用 layer {nucleus_layer}/{cytoplasm_layer} 估计核内 decay、export 和 localization proxy。"

    result = pd.DataFrame(
        {
            "gene": adata.var_names.astype(str),
            "beta_decay_total_proxy": beta,
            "beta_r_squared": beta_r2,
            "alpha_synthesis_proxy": alpha,
            "nuclear_decay_ked_proxy": ked,
            "nuclear_decay_r_squared": ked_r2,
            "export_lambda_proxy": export_lambda,
            "localization_gamma_proxy": localization_gamma,
            "label_time_hour": label_time,
            "timepoints_used": ",".join(map(str, valid_hours)),
            "compartment_note": compartment_note,
        }
    )
    return result.sort_values("beta_decay_total_proxy", ascending=False)


def create_tempo_kinetic_parameter_plot(parameters: pd.DataFrame, output_path: Path) -> None:
    if parameters.empty:
        return
    top_beta = parameters.nlargest(12, "beta_decay_total_proxy")
    top_alpha = parameters.nlargest(12, "alpha_synthesis_proxy")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].bar(top_beta["gene"], top_beta["beta_decay_total_proxy"], color="#22d3ee")
    axes[0].set_title("TEMPO beta proxy：total RNA 下降趋势")
    axes[0].set_ylabel("beta decay proxy")
    axes[0].tick_params(axis="x", rotation=60)
    axes[1].bar(top_alpha["gene"], top_alpha["alpha_synthesis_proxy"], color="#a3e635")
    axes[1].set_title("TEMPO alpha proxy：合成强度近似")
    axes[1].set_ylabel("alpha synthesis proxy")
    axes[1].tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def mean_expression_by_time(
    matrix: Any,
    chase_hours: pd.Series,
    hours: list[float],
    log1p_input: bool,
) -> dict[float, np.ndarray]:
    means: dict[float, np.ndarray] = {}
    for hour in hours:
        mask = (chase_hours == hour).to_numpy()
        if mask.sum() == 0:
            continue
        means[float(hour)] = matrix_linear_mean(matrix[mask], axis=0, log1p_input=log1p_input)
    return means


def fit_decay_against_baseline(
    means: dict[float, np.ndarray],
    hours: list[float],
    baseline_hour: float,
) -> tuple[np.ndarray, np.ndarray]:
    baseline = means[baseline_hour]
    values_by_time = {
        hour: np.log(baseline + 1e-8) - np.log(means[hour] + 1e-8)
        for hour in hours
        if hour in means
    }
    return fit_slope_by_time(values_by_time, sorted(values_by_time))


def fit_slope_by_time(values_by_time: dict[float, np.ndarray], hours: list[float]) -> tuple[np.ndarray, np.ndarray]:
    if len(hours) < 2:
        size = len(next(iter(values_by_time.values())))
        return np.full(size, np.nan), np.full(size, np.nan)
    x = np.asarray(hours, dtype=float)
    y = np.vstack([values_by_time[hour] for hour in hours])
    centered_x = x - x.mean()
    centered_y = y - y.mean(axis=0)
    denominator = float(np.sum(centered_x ** 2))
    slopes = centered_x @ centered_y / denominator
    predicted = x[:, None] * slopes[None, :] + (y.mean(axis=0) - x.mean() * slopes)[None, :]
    ss_res = np.sum((y - predicted) ** 2, axis=0)
    ss_tot = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    r2 = np.where(ss_tot > 0, 1 - ss_res / ss_tot, np.nan)
    return slopes, r2


def infer_labeling_duration(series: pd.Series) -> float:
    joined = " ".join(series.dropna().astype(str).head(100).str.lower().tolist())
    match = re.search(r"(\d+(?:\.\d+)?)\s*h\s*label", joined)
    return float(match.group(1)) if match else 1.0


def find_layer(adata: ad.AnnData, names: list[str]) -> str | None:
    lower_map = {str(key).lower(): str(key) for key in adata.layers.keys()}
    for name in names:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return None


def matrix_linear_mean(matrix: Any, axis: int, log1p_input: bool) -> np.ndarray:
    try:
        from scipy import sparse
    except Exception:
        sparse = None
    if sparse is not None and sparse.issparse(matrix):
        working = matrix.copy()
        if log1p_input:
            working.data = np.expm1(working.data)
        return np.asarray(working.mean(axis=axis)).ravel()
    values = np.asarray(matrix)
    if log1p_input:
        values = np.expm1(values)
    return np.asarray(values.mean(axis=axis)).ravel()


def estimate_spatial_neighbor_enrichment(adata: ad.AnnData, spatial_key: str) -> pd.DataFrame:
    coords = get_spatial_coordinates(adata, spatial_key)
    if coords is None or coords.shape[0] < 20:
        return pd.DataFrame()
    labels = adata.obs["tempo_state"].astype(str).to_numpy() if "tempo_state" in adata.obs else adata.obs["cluster"].astype(str).to_numpy()
    max_points = 7000
    if coords.shape[0] > max_points:
        rng = np.random.default_rng(42)
        indices = np.sort(rng.choice(coords.shape[0], size=max_points, replace=False))
        coords = coords[indices]
        labels = labels[indices]
    try:
        from sklearn.neighbors import NearestNeighbors
    except Exception:
        return pd.DataFrame()
    n_neighbors = min(9, coords.shape[0])
    knn = NearestNeighbors(n_neighbors=n_neighbors)
    knn.fit(coords)
    neighbor_indices = knn.kneighbors(return_distance=False)[:, 1:]
    categories = sorted(pd.unique(labels))
    background = pd.Series(labels).value_counts(normalize=True).to_dict()
    rows: list[dict[str, Any]] = []
    for source in categories:
        source_mask = labels == source
        if source_mask.sum() == 0:
            continue
        neighbor_labels = labels[neighbor_indices[source_mask].ravel()]
        observed = pd.Series(neighbor_labels).value_counts(normalize=True).to_dict()
        for target in categories:
            observed_fraction = float(observed.get(target, 0.0))
            background_fraction = float(background.get(target, 0.0))
            enrichment = np.log2((observed_fraction + 1e-6) / (background_fraction + 1e-6))
            rows.append(
                {
                    "source_state": source,
                    "neighbor_state": target,
                    "observed_neighbor_fraction": observed_fraction,
                    "background_fraction": background_fraction,
                    "log2_enrichment": enrichment,
                    "source_cells_sampled": int(source_mask.sum()),
                }
            )
    return pd.DataFrame(rows)


def create_spatial_neighbor_heatmap(enrichment: pd.DataFrame, output_path: Path) -> None:
    if enrichment.empty:
        return
    heatmap = enrichment.pivot(index="source_state", columns="neighbor_state", values="log2_enrichment").fillna(0)
    fig, ax = plt.subplots(figsize=(max(8, heatmap.shape[1] * 2.3), max(5, heatmap.shape[0] * 0.9)))
    sns.heatmap(heatmap, cmap="coolwarm", center=0, annot=True, fmt=".2f", ax=ax)
    ax.set_title("TEMPO-map 空间近邻状态富集")
    ax.set_xlabel("近邻状态")
    ax.set_ylabel("中心状态")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_chase_hour(value: Any) -> float | None:
    text = str(value).lower()
    if "20h" in text and "label" in text:
        return None
    if "wash" in text or "chase" in text:
        match = re.search(r"(\d+(?:\.\d+)?)\s*h\s*(?:wash|chase)", text)
        if match:
            return float(match.group(1))
    if "label" in text or "pulse" in text:
        return 0.0
    return None


def matrix_mean(matrix: Any, axis: int) -> np.ndarray:
    values = matrix.mean(axis=axis)
    return np.asarray(values).ravel()


def matrix_row_sum(matrix: Any) -> np.ndarray:
    values = matrix.sum(axis=1)
    return np.asarray(values).ravel()


def matrix_to_vector(matrix: Any) -> np.ndarray:
    try:
        from scipy import sparse
    except Exception:
        sparse = None
    if sparse is not None and sparse.issparse(matrix):
        return np.asarray(matrix.toarray()).ravel()
    return np.asarray(matrix).ravel()


def choose_celltypist_model(requested_model: str, species: str, tissue_context: str) -> str | None:
    if requested_model == "none":
        return None
    if species not in {"human", "mouse", "pig", "macaque"}:
        return None
    if requested_model not in {"", "auto"}:
        return requested_model if infer_celltypist_model_species(requested_model) == species else None

    context = tissue_context.lower()
    if species == "human" and any(keyword in context for keyword in IMMUNE_CONTEXT_KEYWORDS):
        return "Immune_All_Low.pkl"
    if species == "human":
        if any(keyword in context for keyword in {"lung", "airway", "肺", "气道"}):
            return "Human_Lung_Atlas.pkl"
        if any(keyword in context for keyword in {"brain", "cortex", "hippocampus", "脑", "皮层", "海马"}):
            return "Developing_Human_Brain.pkl"
        if any(keyword in context for keyword in {"skin", "皮肤"}):
            return "Adult_Human_Skin.pkl"
        if any(keyword in context for keyword in {"liver", "肝"}):
            return "Healthy_Human_Liver.pkl"
        if any(keyword in context for keyword in {"heart", "心脏"}):
            return "Healthy_Adult_Heart.pkl"
        if any(keyword in context for keyword in {"colon", "colorectal", "肠癌", "结直肠"}):
            return "Human_Colorectal_Cancer.pkl"
    if species == "mouse":
        if any(keyword in context for keyword in {"brain", "cortex", "hippocampus", "脑", "皮层", "海马"}):
            return "Mouse_Whole_Brain.pkl"
        if any(keyword in context for keyword in {"gut", "intestine", "colon", "肠"}):
            return "Adult_Mouse_Gut.pkl"
        if any(keyword in context for keyword in {"liver", "肝"}):
            return "Healthy_Mouse_Liver.pkl"
    if species == "pig" and any(keyword in context for keyword in {"brain", "hippocampus", "脑", "海马"}):
        return "Adult_Pig_Hippocampus.pkl"
    if species == "macaque" and any(keyword in context for keyword in {"brain", "hippocampus", "脑", "海马"}):
        return "Adult_RhesusMacaque_Hippocampus.pkl"
    return None


def infer_celltypist_model_species(model_name: str) -> str:
    token = model_name.lower()
    if "mouse" in token:
        return "mouse"
    if "pig" in token:
        return "pig"
    if "macaque" in token or "rhesus" in token or "cynomolgus" in token:
        return "macaque"
    return "human"


def describe_celltypist_choice(requested_model: str, species: str, resolved_model: str | None) -> str:
    species_label = species_display_name(species)
    if resolved_model:
        return f"准备使用 CellTypist 模型：{resolved_model}。"
    if requested_model == "none":
        return "你选择了不运行 CellTypist，我会主要输出聚类、marker 和公共数据库候选注释。"
    if requested_model not in {"", "auto"}:
        return f"已跳过 CellTypist 模型 {requested_model}：它和当前物种（{species_label}）不匹配。"
    if species in {"human", "mouse", "pig", "macaque"}:
        return f"自动模式没有找到特别适合当前物种/组织背景的 CellTypist 模型；我会先输出聚类和 marker 候选。"
    return f"当前物种为{species_label}，暂未内置对应 CellTypist 预训练模型；我会先完成聚类、差异 marker 和候选注释表。"


def run_celltypist_annotation(
    adata: ad.AnnData,
    model_name: str,
) -> tuple[pd.DataFrame | None, dict[str, tuple[str, float]] | None, str]:
    if celltypist is None:
        return None, None, "当前环境中没有安装 CellTypist。"

    model = celltypist.models.Model.load(model_name)
    model_features = {str(feature).upper() for feature in model.classifier.features}
    input_features = {str(gene).upper() for gene in adata.var_names}
    overlap = model_features & input_features
    if len(overlap) < 10:
        return None, None, f"CellTypist 已跳过：输入数据只有 {len(overlap)} 个基因能匹配所选模型。"

    result = celltypist.annotate(
        adata,
        model=model_name,
        majority_voting=adata.n_obs >= 100,
    )
    predictions = result.predicted_labels.copy()
    label_column = "majority_voting" if "majority_voting" in predictions.columns else predictions.columns[0]
    confidence = (
        result.probability_matrix.max(axis=1)
        if hasattr(result, "probability_matrix")
        else pd.Series([None] * len(predictions), index=predictions.index)
    )

    per_cell = pd.DataFrame(
        {
            "cell_id": predictions.index.astype(str),
            "celltypist_label": predictions[label_column].astype(str).values,
            "celltypist_confidence": confidence.values,
        }
    )

    cluster_map: dict[str, tuple[str, float]] = {}
    merged = adata.obs[["cluster"]].join(per_cell.set_index("cell_id"), how="left")
    for cluster, subset in merged.groupby("cluster", observed=False):
        counts = subset["celltypist_label"].value_counts(dropna=True)
        if counts.empty:
            continue
        label = str(counts.index[0])
        fraction = float(counts.iloc[0] / counts.sum())
        cluster_map[str(cluster)] = (label, fraction)

    note = f"CellTypist 使用 {model_name} 运行；匹配到 {len(overlap)} 个模型基因。"
    return per_cell, cluster_map, note


def load_annotation_sources() -> list[dict[str, str]]:
    path = Path("scrna_studio_data") / "references" / "reference_sources.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("sources", [])


def build_mito_mask(var_names: pd.Index, species: str) -> pd.Series:
    names = var_names.astype(str)
    if species == "human":
        return names.str.startswith(("MT-", "MT."))
    return names.str.startswith(("mt-", "Mt-", "MT-", "mt."))


def load_dataset(input_path: Path, workspace: Path, csv_orientation: str) -> tuple[ad.AnnData, str]:
    suffix = input_path.suffix.lower()

    if suffix == ".h5ad":
        return sc.read_h5ad(input_path), "h5ad"
    if suffix == ".h5":
        return sc.read_10x_h5(input_path), "10x_h5"
    if suffix == ".loom":
        return sc.read_loom(input_path), "loom"
    if suffix in {".csv", ".tsv", ".txt"}:
        sep = "," if suffix == ".csv" else "\t"
        return read_tabular_matrix(input_path, sep, csv_orientation), "tabular_matrix"
    if suffix == ".zip":
        return read_zip_payload(input_path, workspace, csv_orientation)

    raise ValueError(f"暂不支持该文件格式：{input_path.suffix}")


def read_tabular_matrix(input_path: Path, sep: str, csv_orientation: str) -> ad.AnnData:
    frame = pd.read_csv(input_path, sep=sep, index_col=0)
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("上传矩阵包含非数值内容。")
    if csv_orientation == "genes_by_rows":
        numeric = numeric.transpose()
    adata = ad.AnnData(numeric)
    adata.obs_names = numeric.index.astype(str)
    adata.var_names = numeric.columns.astype(str)
    return adata


def read_zip_payload(input_path: Path, workspace: Path, csv_orientation: str) -> tuple[ad.AnnData, str]:
    extract_dir = workspace / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(input_path, "r") as archive:
        archive.extractall(extract_dir)

    supported_single_files = list(extract_dir.rglob("*.h5ad"))
    if supported_single_files:
        return sc.read_h5ad(supported_single_files[0]), "zipped_h5ad"

    h5_files = list(extract_dir.rglob("*.h5"))
    if h5_files:
        return sc.read_10x_h5(h5_files[0]), "zipped_10x_h5"

    loom_files = list(extract_dir.rglob("*.loom"))
    if loom_files:
        return sc.read_loom(loom_files[0]), "zipped_loom"

    csv_files = list(extract_dir.rglob("*.csv")) + list(extract_dir.rglob("*.tsv")) + list(extract_dir.rglob("*.txt"))
    if len(csv_files) == 1:
        sep = "," if csv_files[0].suffix.lower() == ".csv" else "\t"
        return read_tabular_matrix(csv_files[0], sep, csv_orientation), "zipped_tabular_matrix"

    matrix_dirs = find_10x_directories(extract_dir)
    if matrix_dirs:
        return sc.read_10x_mtx(matrix_dirs[0], var_names="gene_symbols", cache=False), "zipped_10x_mtx"

    raise ValueError("压缩包中没有识别到可分析的单细胞数据。")


def find_10x_directories(root: Path) -> list[Path]:
    candidates: list[Path] = []
    for matrix_file in root.rglob("*"):
        if matrix_file.name not in {"matrix.mtx", "matrix.mtx.gz"}:
            continue
        parent = matrix_file.parent
        has_barcodes = any((parent / name).exists() for name in ("barcodes.tsv", "barcodes.tsv.gz"))
        has_features = any((parent / name).exists() for name in ("features.tsv", "features.tsv.gz", "genes.tsv", "genes.tsv.gz"))
        if has_barcodes and has_features:
            candidates.append(parent)
    return candidates


def select_plot_marker_genes(markers_top10: pd.DataFrame, max_genes: int = 10) -> list[str]:
    selected: list[str] = []
    for _, row in markers_top10.iterrows():
        gene = str(row["names"]).strip()
        if not gene or gene in selected:
            continue
        selected.append(gene)
        if len(selected) >= max_genes:
            break
    return selected


def run_rna_dynamics_analysis(
    adata: ad.AnnData,
    marker_genes: list[str],
    artifacts_dir: Path,
) -> dict[str, Any]:
    artifacts: list[dict[str, str]] = []
    summary: dict[str, Any] = {
        "enabled": True,
        "status": "已输出 RNA 动力学线索。它们是探索性指标，不等同于真正的脉冲标记或 scVelo 模型结论。",
        "pseudotime_status": "未运行",
        "velocity_status": "正在检查",
        "programs_detected": [],
        "outputs": [],
    }

    velocity_readiness = assess_rna_velocity_readiness(adata)
    velocity_readiness.to_csv(artifacts_dir / "rna_velocity_readiness.csv", index=False)
    artifacts.append(artifact("RNA velocity 准备度表", "rna_velocity_readiness.csv", "download", "检查数据里是否存在 spliced/unspliced 层；如果没有，就明确告诉你本次不能做真正 RNA velocity。"))
    summary["velocity_status"] = summarize_velocity_readiness(velocity_readiness)

    if "rna_unspliced_fraction" in adata.obs:
        create_umap_plot(adata, artifacts_dir / "rna_unspliced_fraction_umap.png", color="rna_unspliced_fraction")
        unspliced_summary = summarize_obs_columns_by_cluster(adata, ["rna_unspliced_fraction"])
        unspliced_summary.to_csv(artifacts_dir / "rna_unspliced_fraction_by_cluster.csv", index=False)
        artifacts.append(artifact("未剪接 RNA 比例 UMAP", "rna_unspliced_fraction_umap.png", "image", "如果数据含 spliced/unspliced 层，这张图显示每个细胞的 unspliced fraction，作为 RNA velocity 前置线索。"))
        artifacts.append(artifact("未剪接 RNA 比例表", "rna_unspliced_fraction_by_cluster.csv", "download", "按 cluster 汇总 unspliced fraction。"))

    program_columns, program_details = add_named_gene_program_scores(
        adata,
        programs=RNA_DYNAMIC_PROGRAMS,
        prefix="rna_dynamic_program_",
    )
    summary["programs_detected"] = program_details
    if program_columns:
        program_summary = summarize_obs_columns_by_cluster(adata, program_columns)
        program_summary.to_csv(artifacts_dir / "rna_dynamic_program_scores.csv", index=False)
        create_dynamic_program_heatmap(program_summary, program_columns, artifacts_dir / "rna_dynamic_program_heatmap.png")
        create_umap_plot(adata, artifacts_dir / "rna_dynamic_program_umaps.png", color=program_columns[:4])
        artifacts.extend(
            [
                artifact("RNA 动态程序热图", "rna_dynamic_program_heatmap.png", "image", "展示剪接、RNA 降解、翻译、细胞周期、应激和线粒体程序在各 cluster 的强弱。"),
                artifact("RNA 动态程序 UMAP", "rna_dynamic_program_umaps.png", "image", "把主要 RNA 动态程序分数映射到 UMAP，观察哪些细胞群更像活跃转录/翻译/应激状态。"),
                artifact("RNA 动态程序分数表", "rna_dynamic_program_scores.csv", "download", "cluster 水平的 RNA 动态程序平均分数。"),
            ]
        )
        summary["outputs"].append("RNA 动态程序分数")

    pseudotime_status = add_rna_pseudotime(adata)
    summary["pseudotime_status"] = pseudotime_status
    if "rna_pseudotime" in adata.obs:
        create_umap_plot(adata, artifacts_dir / "rna_pseudotime_umap.png", color="rna_pseudotime")
        pseudotime_summary = summarize_pseudotime_by_cluster(adata)
        pseudotime_summary.to_csv(artifacts_dir / "rna_pseudotime_cluster_summary.csv", index=False)
        artifacts.extend(
            [
                artifact("RNA 拟时间 UMAP", "rna_pseudotime_umap.png", "image", "用扩散图近似排列细胞状态，展示从早到晚的连续变化线索。"),
                artifact("RNA 拟时间 cluster 表", "rna_pseudotime_cluster_summary.csv", "download", "每个 cluster 的拟时间中位数、范围和细胞数。"),
            ]
        )
        summary["outputs"].append("RNA 拟时间")

        flow = estimate_rna_cluster_flow(adata)
        if not flow.empty:
            flow.to_csv(artifacts_dir / "rna_cluster_flow.csv", index=False)
            create_cluster_flow_heatmap(flow, artifacts_dir / "rna_cluster_flow_heatmap.png")
            artifacts.extend(
                [
                    artifact("RNA cluster 流向热图", "rna_cluster_flow_heatmap.png", "image", "根据邻近细胞和拟时间方向估计 cluster 之间可能的状态流向。"),
                    artifact("RNA cluster 流向表", "rna_cluster_flow.csv", "download", "source cluster 到 target cluster 的近邻流向次数和比例。"),
                ]
            )
            summary["outputs"].append("cluster 流向")

        trend_genes = [gene for gene in marker_genes if gene in adata.var_names][:12]
        trends = build_pseudotime_gene_trends(adata, trend_genes)
        if not trends.empty:
            trends.to_csv(artifacts_dir / "rna_pseudotime_gene_trends.csv", index=False)
            create_pseudotime_gene_trend_plot(trends, artifacts_dir / "rna_pseudotime_gene_trends.png")
            artifacts.extend(
                [
                    artifact("RNA 拟时间基因趋势图", "rna_pseudotime_gene_trends.png", "image", "沿拟时间把代表性 marker 的表达趋势画出来，帮助判断状态变化方向。"),
                    artifact("RNA 拟时间基因趋势表", "rna_pseudotime_gene_trends.csv", "download", "每个拟时间分箱内 marker 基因的平均表达。"),
                ]
            )
            summary["outputs"].append("拟时间基因趋势")

    return {"summary": summary, "artifacts": artifacts}


def assess_rna_velocity_readiness(adata: ad.AnnData) -> pd.DataFrame:
    spliced_layer = find_layer(adata, ["spliced", "spliced_counts"])
    unspliced_layer = find_layer(adata, ["unspliced", "unspliced_counts"])
    ambiguous_layer = find_layer(adata, ["ambiguous", "ambiguous_counts"])
    rows = [
        {
            "module": "spliced_layer",
            "status": "present" if spliced_layer else "missing",
            "matched_layer": spliced_layer or "",
            "interpretation": "有 spliced 层，可以作为 RNA velocity 的一部分。" if spliced_layer else "没有 spliced 层，无法直接做标准 RNA velocity。",
        },
        {
            "module": "unspliced_layer",
            "status": "present" if unspliced_layer else "missing",
            "matched_layer": unspliced_layer or "",
            "interpretation": "有 unspliced 层，可以估计未剪接比例。" if unspliced_layer else "没有 unspliced 层，本次只能输出拟时间和程序分数等 proxy。",
        },
        {
            "module": "ambiguous_layer",
            "status": "present" if ambiguous_layer else "missing",
            "matched_layer": ambiguous_layer or "",
            "interpretation": "ambiguous 层存在，后续做严格 velocity 时可作为质控参考。" if ambiguous_layer else "没有 ambiguous 层，不影响普通 scRNA 分析。",
        },
    ]
    if spliced_layer and unspliced_layer:
        spliced = matrix_row_sum(adata.layers[spliced_layer])
        unspliced = matrix_row_sum(adata.layers[unspliced_layer])
        fraction = unspliced / np.maximum(spliced + unspliced, 1e-8)
        adata.obs["rna_unspliced_fraction"] = fraction
        rows.append(
            {
                "module": "unspliced_fraction",
                "status": "computed",
                "matched_layer": f"{spliced_layer}+{unspliced_layer}",
                "interpretation": f"已计算 unspliced fraction，中位数 {float(np.nanmedian(fraction)):.4f}。",
            }
        )
    return pd.DataFrame(rows)


def summarize_velocity_readiness(readiness: pd.DataFrame) -> str:
    present = set(readiness.loc[readiness["status"] == "present", "module"])
    if {"spliced_layer", "unspliced_layer"} <= present:
        return "检测到 spliced/unspliced 层，已输出 RNA velocity 前置质控；后续可接入 scVelo/velocyto 做完整速度模型。"
    return "没有同时检测到 spliced 和 unspliced 层，本次输出拟时间、RNA 程序和 cluster 流向作为动力学 proxy。"


def add_named_gene_program_scores(
    adata: ad.AnnData,
    programs: dict[str, list[str]],
    prefix: str,
) -> tuple[list[str], list[dict[str, Any]]]:
    lookup = {str(gene).upper(): str(gene) for gene in adata.var_names}
    program_columns: list[str] = []
    details: list[dict[str, Any]] = []
    for program, genes in programs.items():
        available = [lookup[gene.upper()] for gene in genes if gene.upper() in lookup]
        if len(available) < 2:
            continue
        column = f"{prefix}{program}"
        adata.obs[column] = matrix_mean(adata[:, available].X, axis=1)
        program_columns.append(column)
        details.append({"program": program, "matched_genes": ", ".join(available), "matched_gene_count": len(available)})
    return program_columns, details


def summarize_obs_columns_by_cluster(adata: ad.AnnData, columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cluster, subset in adata.obs.groupby("cluster", observed=False):
        row: dict[str, Any] = {"cluster": str(cluster), "cells": int(len(subset))}
        for column in columns:
            row[column] = round(float(pd.to_numeric(subset[column], errors="coerce").mean()), 5)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cluster")


def create_dynamic_program_heatmap(program_summary: pd.DataFrame, program_columns: list[str], output_path: Path) -> None:
    if program_summary.empty:
        return
    heatmap = program_summary.set_index("cluster")[program_columns].copy()
    heatmap.columns = [column.replace("rna_dynamic_program_", "") for column in heatmap.columns]
    fig, ax = plt.subplots(figsize=(max(9, heatmap.shape[1] * 1.6), max(5, heatmap.shape[0] * 0.8)))
    sns.heatmap(heatmap, cmap="mako", annot=True, fmt=".2f", ax=ax)
    ax.set_title("RNA 动态程序分数")
    ax.set_xlabel("RNA 动态程序")
    ax.set_ylabel("Cluster")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def add_rna_pseudotime(adata: ad.AnnData) -> str:
    if adata.n_obs < 30:
        return "细胞数太少，跳过拟时间。"
    try:
        working = adata.copy()
        n_neighbors = min(15, max(5, working.n_obs - 1))
        if "X_pca" in working.obsm:
            sc.pp.neighbors(working, n_neighbors=n_neighbors, use_rep="X_pca")
        else:
            sc.pp.neighbors(working, n_neighbors=n_neighbors)
        sc.tl.diffmap(working)
        diffmap = working.obsm.get("X_diffmap")
        if diffmap is None or diffmap.shape[0] == 0:
            return "扩散图没有成功生成，跳过拟时间。"
        root_component = 1 if diffmap.shape[1] > 1 else 0
        working.uns["iroot"] = int(np.nanargmin(diffmap[:, root_component]))
        sc.tl.dpt(working, n_dcs=min(10, diffmap.shape[1]))
        pseudotime = pd.to_numeric(working.obs["dpt_pseudotime"], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(pseudotime)
        if finite.sum() < 10 or np.nanmax(pseudotime[finite]) <= np.nanmin(pseudotime[finite]):
            return "拟时间变化范围太小，暂不输出趋势。"
        pseudotime = (pseudotime - np.nanmin(pseudotime[finite])) / (np.nanmax(pseudotime[finite]) - np.nanmin(pseudotime[finite]))
        adata.obs["rna_pseudotime"] = pseudotime
        return "已基于邻居图和扩散图生成 RNA 拟时间。"
    except Exception as exc:
        return f"拟时间计算未完成：{exc}"


def summarize_pseudotime_by_cluster(adata: ad.AnnData) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cluster, subset in adata.obs.groupby("cluster", observed=False):
        values = pd.to_numeric(subset["rna_pseudotime"], errors="coerce")
        rows.append(
            {
                "cluster": str(cluster),
                "cells": int(values.notna().sum()),
                "pseudotime_median": round(float(values.median()), 5),
                "pseudotime_mean": round(float(values.mean()), 5),
                "pseudotime_min": round(float(values.min()), 5),
                "pseudotime_max": round(float(values.max()), 5),
            }
        )
    return pd.DataFrame(rows).sort_values("pseudotime_median")


def estimate_rna_cluster_flow(adata: ad.AnnData) -> pd.DataFrame:
    if "rna_pseudotime" not in adata.obs:
        return pd.DataFrame()
    coords = adata.obsm["X_pca"][:, : min(10, adata.obsm["X_pca"].shape[1])] if "X_pca" in adata.obsm else adata.obsm.get("X_umap")
    if coords is None or adata.n_obs < 20:
        return pd.DataFrame()
    try:
        from sklearn.neighbors import NearestNeighbors
    except Exception:
        return pd.DataFrame()
    pseudotime = pd.to_numeric(adata.obs["rna_pseudotime"], errors="coerce").to_numpy(dtype=float)
    labels = adata.obs["cluster"].astype(str).to_numpy()
    n_neighbors = min(8, adata.n_obs)
    knn = NearestNeighbors(n_neighbors=n_neighbors)
    knn.fit(coords)
    neighbor_indices = knn.kneighbors(return_distance=False)[:, 1:]
    counts: dict[tuple[str, str], int] = {}
    totals: dict[str, int] = {}
    for source_index, neighbors in enumerate(neighbor_indices):
        source_label = labels[source_index]
        for target_index in neighbors:
            if not np.isfinite(pseudotime[source_index]) or not np.isfinite(pseudotime[target_index]):
                continue
            if pseudotime[target_index] <= pseudotime[source_index] + 0.015:
                continue
            target_label = labels[target_index]
            counts[(source_label, target_label)] = counts.get((source_label, target_label), 0) + 1
            totals[source_label] = totals.get(source_label, 0) + 1
    rows = [
        {
            "source_cluster": source,
            "target_cluster": target,
            "directed_neighbor_edges": count,
            "source_fraction": count / max(totals.get(source, 1), 1),
        }
        for (source, target), count in counts.items()
    ]
    return pd.DataFrame(rows).sort_values(["source_cluster", "source_fraction"], ascending=[True, False]) if rows else pd.DataFrame()


def create_cluster_flow_heatmap(flow: pd.DataFrame, output_path: Path) -> None:
    if flow.empty:
        return
    heatmap = flow.pivot(index="source_cluster", columns="target_cluster", values="source_fraction").fillna(0)
    fig, ax = plt.subplots(figsize=(max(7, heatmap.shape[1] * 1.2), max(5, heatmap.shape[0] * 0.8)))
    sns.heatmap(heatmap, cmap="crest", annot=True, fmt=".2f", ax=ax)
    ax.set_title("RNA 拟时间方向的 cluster 流向 proxy")
    ax.set_xlabel("可能流向的 cluster")
    ax.set_ylabel("来源 cluster")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_pseudotime_gene_trends(adata: ad.AnnData, genes: list[str], bins: int = 8) -> pd.DataFrame:
    if "rna_pseudotime" not in adata.obs or not genes:
        return pd.DataFrame()
    pseudotime = pd.to_numeric(adata.obs["rna_pseudotime"], errors="coerce")
    try:
        bin_ids = pd.qcut(pseudotime, q=min(bins, max(2, pseudotime.nunique())), labels=False, duplicates="drop")
    except ValueError:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for gene in genes:
        values = matrix_to_vector(adata[:, [gene]].X)
        frame = pd.DataFrame({"pseudotime": pseudotime, "bin": bin_ids, "expression": values}).dropna()
        for bin_id, subset in frame.groupby("bin", observed=False):
            rows.append(
                {
                    "gene": gene,
                    "pseudotime_bin": int(bin_id),
                    "pseudotime_mean": round(float(subset["pseudotime"].mean()), 5),
                    "mean_expression": round(float(subset["expression"].mean()), 5),
                    "cells": int(len(subset)),
                }
            )
    return pd.DataFrame(rows)


def create_pseudotime_gene_trend_plot(trends: pd.DataFrame, output_path: Path) -> None:
    if trends.empty:
        return
    top_genes = trends["gene"].drop_duplicates().head(10).tolist()
    plot_df = trends[trends["gene"].isin(top_genes)]
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.lineplot(data=plot_df, x="pseudotime_mean", y="mean_expression", hue="gene", marker="o", ax=ax)
    ax.set_title("代表性 marker 沿 RNA 拟时间的表达趋势")
    ax.set_xlabel("RNA 拟时间")
    ax.set_ylabel("平均表达")
    ax.legend(title="Gene", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def create_qc_overview(adata: ad.AnnData, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    obs = adata.obs
    color = "#0f766e"
    accent = "#f97316"

    axes[0, 0].hist(obs["n_genes_by_counts"], bins=40, color=color, alpha=0.9)
    axes[0, 0].set_title("每个细胞检测到的基因数")
    axes[0, 0].set_xlabel("基因数")

    axes[0, 1].hist(obs["total_counts"], bins=40, color=accent, alpha=0.9)
    axes[0, 1].set_title("每个细胞的总 counts")
    axes[0, 1].set_xlabel("总 counts")

    axes[1, 0].hist(obs["pct_counts_mt"], bins=40, color="#ef4444", alpha=0.9)
    axes[1, 0].set_title("线粒体比例")
    axes[1, 0].set_xlabel("线粒体比例")

    scatter = axes[1, 1].scatter(
        obs["total_counts"],
        obs["n_genes_by_counts"],
        c=obs["pct_counts_mt"],
        cmap="viridis",
        alpha=0.7,
        s=14,
    )
    axes[1, 1].set_title("总 counts 与基因数")
    axes[1, 1].set_xlabel("总 counts")
    axes[1, 1].set_ylabel("基因数")
    fig.colorbar(scatter, ax=axes[1, 1], label="线粒体比例")

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def create_pca_variance_plot(adata: ad.AnnData, output_path: Path) -> None:
    variance_ratio = adata.uns["pca"]["variance_ratio"]
    n_components = min(20, len(variance_ratio))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(1, n_components + 1), variance_ratio[:n_components], marker="o", color="#2563eb")
    ax.set_title("PCA 方差解释比例")
    ax.set_xlabel("主成分")
    ax.set_ylabel("方差比例")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def create_umap_plot(adata: ad.AnnData, output_path: Path, color: str | list[str]) -> None:
    sc.pl.umap(adata, color=color, frameon=False, show=False)
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close("all")


def create_marker_ranking_plot(adata: ad.AnnData, output_path: Path) -> None:
    sc.pl.rank_genes_groups(adata, n_genes=5, sharey=False, show=False)
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close("all")


def create_qc_violin_plot(adata: ad.AnnData, output_path: Path) -> None:
    sc.pl.violin(
        adata,
        ["n_genes_by_counts", "total_counts", "pct_counts_mt"],
        groupby="cluster",
        rotation=45,
        stripplot=False,
        show=False,
    )
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close("all")


def create_gene_violin_plot(adata: ad.AnnData, genes: list[str], output_path: Path) -> None:
    sc.pl.violin(
        adata,
        genes,
        groupby="cluster",
        rotation=45,
        stripplot=False,
        show=False,
        multi_panel=True,
    )
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close("all")


def create_dotplot(adata: ad.AnnData, genes: list[str], output_path: Path) -> None:
    sc.pl.dotplot(adata, genes, groupby="cluster", show=False)
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close("all")
