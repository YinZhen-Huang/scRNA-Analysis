from __future__ import annotations

import json
import math
import re
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .desktop_export import attach_desktop_bundle
from .jobs import JobStore, utc_now
from .literature_explainer import attach_literature_interpretation


sns.set_theme(style="whitegrid")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


PROTEIN_DYNAMIC_MODULES = {
    "proteasome_degradation": ["PSMA", "PSMB", "PSMC", "PSMD", "PSME", "UBE", "UBB", "UBC", "VCP"],
    "translation_ribosome": ["RPL", "RPS", "EIF", "EEF", "MRPL", "MRPS"],
    "mitochondrial_energy": ["NDUF", "ATP5", "COX", "UQCR", "SDH", "MT-", "MPC"],
    "chaperone_stress": ["HSP", "HSPA", "HSPB", "HSPD", "HSP90", "DNAJ"],
    "cytoskeleton_motility": ["ACT", "TUB", "VIM", "KRT", "MYH", "MYL", "FLNA"],
    "secreted_matrix": ["COL", "LAM", "FN1", "MMP", "SPARC", "TNC", "ECM"],
}


@dataclass(frozen=True)
class ProteomicsOptions:
    matrix_orientation: str = "proteins_by_rows"
    log_transform: str = "auto"
    min_valid_fraction: float = 0.5
    top_variable_proteins: int = 50
    group_column: str = "group"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_proteomics_job(
    job_store: JobStore,
    job_id: str,
    matrix_path: Path,
    metadata_path: Path | None,
    options: ProteomicsOptions,
) -> None:
    try:
        job_store.update_job(
            job_id,
            status="running",
            progress=8,
            message="正在读取蛋白质组矩阵。",
        )
        summary, artifacts = _run_proteomics(job_store, job_id, matrix_path, metadata_path, options)
        summary, artifacts = attach_literature_interpretation(job_store, job_id, summary, artifacts)
        summary, artifacts = attach_desktop_bundle(job_store, job_id, summary, artifacts)
        job_store.update_job(
            job_id,
            status="completed",
            progress=100,
            message="蛋白质组分析已完成。",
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
            message="蛋白质组分析失败。",
            completed_at=utc_now(),
            error={"message": str(exc), "traceback": traceback.format_exc()},
        )


def _run_proteomics(
    job_store: JobStore,
    job_id: str,
    matrix_path: Path,
    metadata_path: Path | None,
    options: ProteomicsOptions,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    artifacts_dir = job_store.artifacts_dir(job_id)

    raw_matrix, detected_format = read_proteomics_matrix(matrix_path, options.matrix_orientation)
    raw_matrix.index = raw_matrix.index.astype(str)
    raw_matrix.columns = raw_matrix.columns.astype(str)

    if raw_matrix.shape[0] < 10:
        raise ValueError("蛋白质组矩阵读取后少于 10 个蛋白。")
    if raw_matrix.shape[1] < 2:
        raise ValueError("蛋白质组矩阵至少需要 2 个样本。")

    metadata = read_sample_metadata(metadata_path, raw_matrix.columns, options.group_column)

    original_proteins = int(raw_matrix.shape[0])
    samples = int(raw_matrix.shape[1])

    job_store.update_job(
        job_id,
        progress=24,
        message="正在过滤缺失蛋白并处理强度矩阵。",
    )

    matrix = raw_matrix.replace([np.inf, -np.inf], np.nan)
    valid_fraction = matrix.notna().mean(axis=1)
    matrix = matrix.loc[valid_fraction >= options.min_valid_fraction].copy()
    matrix = matrix.loc[matrix.notna().any(axis=1)]
    if matrix.shape[0] < 5:
        raise ValueError("缺失值过滤后剩余蛋白太少。")

    matrix = apply_log_transform(matrix, options.log_transform)
    processed = impute_by_protein_median(matrix)

    retained_proteins = int(processed.shape[0])
    missing_values = int(raw_matrix.isna().sum().sum())
    missing_fraction = round(float(raw_matrix.isna().mean().mean()), 4)

    create_proteomics_qc_plot(raw_matrix, matrix, artifacts_dir / "proteomics_qc_overview.png")

    job_store.update_job(
        job_id,
        progress=46,
        message="正在计算 PCA、样本相关性和可变蛋白。",
    )

    pca_df = compute_pca(processed, metadata)
    pca_df.to_csv(artifacts_dir / "proteomics_pca_coordinates.csv", index=False)
    create_pca_plot(pca_df, artifacts_dir / "proteomics_pca.png")

    create_sample_correlation_heatmap(processed, artifacts_dir / "sample_correlation_heatmap.png")

    top_variable = compute_top_variable_proteins(processed, options.top_variable_proteins)
    top_variable.to_csv(artifacts_dir / "top_variable_proteins.csv", index=False)
    create_top_variable_heatmap(processed, top_variable["protein"].tolist(), artifacts_dir / "top_variable_proteins_heatmap.png")

    job_store.update_job(
        job_id,
        progress=58,
        message="正在建立蛋白质动力学线索：时间趋势、turnover proxy 和功能模块强弱。",
    )
    protein_dynamics_result = run_protein_dynamics_analysis(processed, metadata, artifacts_dir)

    job_store.update_job(
        job_id,
        progress=68,
        message="正在根据分组信息计算差异蛋白。",
    )

    differential_status = "未提供分组信息，已跳过差异蛋白分析。"
    differential_table = pd.DataFrame()
    if metadata is not None and "group" in metadata.columns:
        differential_table, differential_status = differential_abundance(processed, metadata)
        if not differential_table.empty:
            differential_table.to_csv(artifacts_dir / "differential_proteins.csv", index=False)
            create_volcano_plot(differential_table, artifacts_dir / "proteomics_volcano.png")

    processed.to_csv(artifacts_dir / "processed_protein_matrix.csv")
    if metadata is not None:
        metadata.to_csv(artifacts_dir / "sample_metadata.csv", index=False)

    group_counts = metadata["group"].value_counts().to_dict() if metadata is not None and "group" in metadata else {}
    significant_count = 0
    if not differential_table.empty and "q_value" in differential_table:
        significant_count = int(((differential_table["q_value"] <= 0.05) & (differential_table["log2_fc"].abs() >= 1)).sum())

    summary = {
        "analysis_type": "proteomics",
        "input_format": detected_format,
        "input_requirements": {
            "accepted_formats": [".csv", ".tsv", ".txt", ".xlsx"],
            "expected_content": "蛋白强度矩阵，第一列为蛋白 ID，默认列为样本；也支持转置布局。",
            "optional_metadata": "样本信息表，包含样本 ID 和分组列时可进行差异蛋白分析。",
        },
        "return_outputs": [
            "蛋白质组质控总览",
            "PCA 图",
            "样本相关性热图",
            "Top 可变蛋白热图",
            "蛋白质动力学时间趋势或 turnover proxy",
            "蛋白质功能模块强弱图",
            "有两个分组时输出差异蛋白表和火山图",
            "处理后的蛋白强度矩阵",
        ],
        "original_proteins": original_proteins,
        "retained_proteins": retained_proteins,
        "samples": samples,
        "missing_values": missing_values,
        "missing_fraction": missing_fraction,
        "groups_detected": len(group_counts),
        "group_counts": group_counts,
        "differential_status": differential_status,
        "significant_proteins_q05_log2fc1": significant_count,
        "protein_dynamics": protein_dynamics_result["summary"],
    }
    (artifacts_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    artifacts = [
        artifact("蛋白质组质控", "proteomics_qc_overview.png", "image", "展示缺失值、强度分布和保留蛋白情况。"),
        artifact("蛋白质组 PCA", "proteomics_pca.png", "image", "基于处理后蛋白强度的样本 PCA 图。"),
        artifact("样本相关性热图", "sample_correlation_heatmap.png", "image", "样本之间的 Pearson 相关性热图。"),
        artifact("可变蛋白热图", "top_variable_proteins_heatmap.png", "image", "展示跨样本变化最大的蛋白。"),
        artifact("分析摘要 JSON", "summary.json", "download", "机器可读的蛋白质组分析摘要。"),
        artifact("处理后的蛋白矩阵", "processed_protein_matrix.csv", "download", "过滤、转换和缺失值填补后的蛋白强度矩阵。"),
        artifact("PCA 坐标", "proteomics_pca_coordinates.csv", "download", "每个样本在 PC1 和 PC2 上的坐标。"),
        artifact("Top 可变蛋白表", "top_variable_proteins.csv", "download", "按方差排序的可变蛋白表。"),
    ]
    artifacts.extend(protein_dynamics_result["artifacts"])
    if metadata is not None:
        artifacts.append(artifact("样本信息表", "sample_metadata.csv", "download", "用于分组和绘图的样本信息。"))
    if not differential_table.empty:
        artifacts.extend(
            [
                artifact("蛋白质组火山图", "proteomics_volcano.png", "image", "差异蛋白丰度分析火山图。"),
                artifact("差异蛋白表", "differential_proteins.csv", "download", "两组比较的差异蛋白丰度表。"),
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


def read_proteomics_matrix(path: Path, orientation: str) -> tuple[pd.DataFrame, str]:
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        frame = pd.read_excel(path, index_col=0)
        detected = "xlsx"
    elif suffix == ".csv":
        frame = pd.read_csv(path, index_col=0)
        detected = "csv"
    elif suffix in {".tsv", ".txt"}:
        frame = pd.read_csv(path, sep="\t", index_col=0)
        detected = "tabular_text"
    else:
        raise ValueError(f"暂不支持该蛋白质组文件格式：{path.suffix}")

    frame = frame.apply(pd.to_numeric, errors="coerce")
    if orientation == "samples_by_rows":
        frame = frame.transpose()
    frame = frame.loc[:, frame.notna().any(axis=0)]
    frame = frame.loc[frame.notna().any(axis=1)]
    return frame, detected


def read_sample_metadata(path: Path | None, sample_names: pd.Index, group_column: str) -> pd.DataFrame | None:
    if path is None:
        return None

    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        frame = pd.read_excel(path)
    elif suffix == ".csv":
        frame = pd.read_csv(path)
    elif suffix in {".tsv", ".txt"}:
        frame = pd.read_csv(path, sep="\t")
    else:
        raise ValueError(f"暂不支持该样本信息表格式：{path.suffix}")

    if frame.empty:
        return None

    sample_column = "sample" if "sample" in frame.columns else frame.columns[0]
    if group_column not in frame.columns:
        possible = [col for col in frame.columns if col.lower() in {"group", "condition", "class", "phenotype"}]
        group_column = possible[0] if possible else frame.columns[1] if len(frame.columns) > 1 else ""
    if not group_column:
        return None

    metadata = frame.copy()
    metadata = metadata.rename(columns={sample_column: "sample"})
    if group_column and group_column in metadata.columns and group_column != "group":
        metadata = metadata.rename(columns={group_column: "group"})
    if "group" not in metadata.columns:
        metadata["group"] = "unassigned"
    metadata["sample"] = metadata["sample"].astype(str)
    metadata["group"] = metadata["group"].astype(str)
    metadata = metadata[metadata["sample"].isin(sample_names.astype(str))]
    if metadata.empty:
        return None

    missing_samples = sorted(set(sample_names.astype(str)) - set(metadata["sample"]))
    if missing_samples:
        filler = pd.DataFrame({"sample": missing_samples, "group": "unassigned"})
        metadata = pd.concat([metadata, filler], ignore_index=True)

    return metadata


def apply_log_transform(matrix: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "none":
        return matrix.copy()
    positive_values = matrix.to_numpy(dtype=float)
    positive_values = positive_values[np.isfinite(positive_values) & (positive_values > 0)]
    should_log = mode == "log2" or (mode == "auto" and positive_values.size > 0 and np.nanpercentile(positive_values, 95) > 50)
    if not should_log:
        return matrix.copy()
    shifted = matrix.clip(lower=0)
    return np.log2(shifted + 1)


def impute_by_protein_median(matrix: pd.DataFrame) -> pd.DataFrame:
    row_medians = matrix.median(axis=1, skipna=True)
    imputed = matrix.transpose().fillna(row_medians).transpose()
    return imputed.fillna(0.0)


def compute_pca(matrix: pd.DataFrame, metadata: pd.DataFrame | None) -> pd.DataFrame:
    sample_by_protein = matrix.transpose()
    scaled = StandardScaler().fit_transform(sample_by_protein)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(scaled)
    pca_df = pd.DataFrame(
        {
            "sample": sample_by_protein.index.astype(str),
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "PC1_variance": pca.explained_variance_ratio_[0],
            "PC2_variance": pca.explained_variance_ratio_[1],
        }
    )
    if metadata is not None:
        pca_df = pca_df.merge(metadata, on="sample", how="left")
    return pca_df


def compute_top_variable_proteins(matrix: pd.DataFrame, limit: int) -> pd.DataFrame:
    variances = matrix.var(axis=1).sort_values(ascending=False)
    return pd.DataFrame(
        {
            "protein": variances.head(limit).index.astype(str),
            "variance": variances.head(limit).values,
        }
    )


def run_protein_dynamics_analysis(
    matrix: pd.DataFrame,
    metadata: pd.DataFrame | None,
    artifacts_dir: Path,
) -> dict[str, Any]:
    artifacts: list[dict[str, str]] = []
    summary: dict[str, Any] = {
        "enabled": True,
        "status": "已输出蛋白质动力学线索。若数据没有真实时间点，结果会标记为 turnover/波动 proxy。",
        "time_status": "未找到时间点",
        "timepoints_detected": 0,
        "outputs": [],
    }

    time_table = detect_protein_timepoints(metadata, matrix.columns)
    if not time_table.empty and time_table["time_value"].nunique() >= 2:
        time_table.to_csv(artifacts_dir / "protein_timepoint_metadata.csv", index=False)
        time_summary = summarize_protein_timepoints(matrix, time_table)
        time_summary.to_csv(artifacts_dir / "protein_timepoint_summary.csv", index=False)
        trends = compute_temporal_protein_trends(matrix, time_table)
        if not trends.empty:
            trends.to_csv(artifacts_dir / "protein_temporal_trends.csv", index=False)
            create_temporal_slope_plot(trends, artifacts_dir / "protein_temporal_trend_slopes.png")
            create_temporal_heatmap(matrix, trends, time_table, artifacts_dir / "protein_timecourse_heatmap.png")
            artifacts.extend(
                [
                    artifact("蛋白时间趋势斜率图", "protein_temporal_trend_slopes.png", "image", "自动识别时间点后，展示随时间上升和下降最明显的蛋白。"),
                    artifact("蛋白时间序列热图", "protein_timecourse_heatmap.png", "image", "按时间点排序样本，展示动态蛋白的强度变化。"),
                    artifact("蛋白时间趋势表", "protein_temporal_trends.csv", "download", "每个蛋白的时间斜率、R²、P 值和趋势方向。"),
                    artifact("蛋白时间点汇总", "protein_timepoint_summary.csv", "download", "每个时间点的样本数、整体强度中位数和检测蛋白数。"),
                    artifact("蛋白时间点识别表", "protein_timepoint_metadata.csv", "download", "网站从样本信息表或样本名中识别出的时间点。"),
                ]
            )
            summary["time_status"] = "已识别时间点，并输出蛋白随时间变化趋势。"
            summary["timepoints_detected"] = int(time_table["time_value"].nunique())
            summary["outputs"].append("时间趋势斜率")
    else:
        summary["time_status"] = "没有发现至少两个可靠时间点，已改用跨样本波动性作为 turnover proxy。"

    proxy = compute_protein_dynamics_proxy(matrix)
    proxy.to_csv(artifacts_dir / "protein_dynamics_proxy.csv", index=False)
    create_protein_proxy_plot(proxy, artifacts_dir / "protein_dynamics_proxy.png")
    artifacts.extend(
        [
            artifact("蛋白 turnover proxy 图", "protein_dynamics_proxy.png", "image", "在没有真实 pulse-chase 时间点时，用跨样本波动性、稳健范围和强度变化给出候选动态蛋白。"),
            artifact("蛋白 turnover proxy 表", "protein_dynamics_proxy.csv", "download", "按 dynamics_proxy_score 排序的候选动态蛋白。"),
        ]
    )
    summary["outputs"].append("turnover proxy")

    module_scores = compute_protein_module_scores(matrix)
    if not module_scores.empty:
        module_scores.to_csv(artifacts_dir / "protein_dynamic_module_scores.csv", index=False)
        create_protein_module_heatmap(module_scores, artifacts_dir / "protein_dynamic_module_heatmap.png")
        artifacts.extend(
            [
                artifact("蛋白动态模块热图", "protein_dynamic_module_heatmap.png", "image", "展示蛋白酶体降解、翻译、线粒体、伴侣蛋白、骨架和基质模块在各样本中的强弱。"),
                artifact("蛋白动态模块分数表", "protein_dynamic_module_scores.csv", "download", "每个样本的蛋白动态模块平均强度和匹配蛋白数。"),
            ]
        )
        summary["outputs"].append("蛋白动态模块")

    return {"summary": summary, "artifacts": artifacts}


def detect_protein_timepoints(metadata: pd.DataFrame | None, sample_names: pd.Index) -> pd.DataFrame:
    sample_strings = pd.Index(sample_names.astype(str))
    rows: list[dict[str, Any]] = []
    if metadata is not None and not metadata.empty:
        lower_columns = {str(column).lower(): column for column in metadata.columns}
        candidates = [
            lower_columns[key]
            for key in lower_columns
            if key in {"time", "timepoint", "time_point", "hour", "hours", "day", "days", "chase", "pulse", "labeling_time"}
            or "time" in key
        ]
        for _, row in metadata.iterrows():
            sample = str(row.get("sample", ""))
            value = None
            source = ""
            for column in candidates:
                parsed = parse_time_value(row.get(column))
                if parsed is not None:
                    value = parsed
                    source = str(column)
                    break
            if value is None:
                value = parse_time_value(sample)
                source = "sample_name" if value is not None else ""
            if value is not None and sample in sample_strings:
                rows.append({"sample": sample, "time_value": float(value), "time_label": format_time_label(float(value)), "source": source})
    else:
        for sample in sample_strings:
            value = parse_time_value(sample)
            if value is not None:
                rows.append({"sample": str(sample), "time_value": float(value), "time_label": format_time_label(float(value)), "source": "sample_name"})
    return pd.DataFrame(rows).drop_duplicates("sample") if rows else pd.DataFrame()


def parse_time_value(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (int, float)) and np.isfinite(value):
        return float(value)
    text = str(value).strip().lower()
    if not text:
        return None
    patterns = [
        r"(?:^|[_\-\s])(?:t|time|tp|hour|hr|h)(\d+(?:\.\d+)?)\s*(h|hr|hour|hours)?(?:$|[_\-\s])",
        r"(\d+(?:\.\d+)?)\s*(h|hr|hour|hours)\b",
        r"(\d+(?:\.\d+)?)\s*(d|day|days)\b",
        r"(\d+(?:\.\d+)?)\s*(min|minute|minutes)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        number = float(match.group(1))
        unit = match.group(2) if len(match.groups()) >= 2 and match.group(2) else "h"
        if unit in {"d", "day", "days"}:
            return number * 24
        if unit in {"min", "minute", "minutes"}:
            return number / 60
        return number
    return None


def format_time_label(hours: float) -> str:
    if hours % 24 == 0 and hours >= 24:
        return f"{hours / 24:.0f}d"
    return f"{hours:g}h"


def summarize_protein_timepoints(matrix: pd.DataFrame, time_table: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for time_value, subset in time_table.groupby("time_value"):
        samples = [sample for sample in subset["sample"].astype(str) if sample in matrix.columns]
        if not samples:
            continue
        values = matrix[samples]
        rows.append(
            {
                "time_value": float(time_value),
                "time_label": format_time_label(float(time_value)),
                "samples": len(samples),
                "median_intensity": round(float(values.median(axis=0).median()), 5),
                "mean_intensity": round(float(values.mean(axis=0).mean()), 5),
                "proteins_detected": int(values.notna().any(axis=1).sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("time_value")


def compute_temporal_protein_trends(matrix: pd.DataFrame, time_table: pd.DataFrame) -> pd.DataFrame:
    aligned = time_table[time_table["sample"].isin(matrix.columns)].copy()
    if aligned["time_value"].nunique() < 2:
        return pd.DataFrame()
    samples = aligned.sort_values("time_value")["sample"].astype(str).tolist()
    time_values = aligned.sort_values("time_value")["time_value"].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for protein, values in matrix[samples].iterrows():
        y = values.to_numpy(dtype=float)
        finite = np.isfinite(y) & np.isfinite(time_values)
        if finite.sum() < 2:
            continue
        if finite.sum() >= 3:
            fit = stats.linregress(time_values[finite], y[finite])
            slope = float(fit.slope)
            p_value = float(fit.pvalue) if np.isfinite(fit.pvalue) else 1.0
            r_value = float(fit.rvalue) if np.isfinite(fit.rvalue) else 0.0
            r_squared = r_value**2
        else:
            x = time_values[finite]
            slope = float((y[finite][1] - y[finite][0]) / max(x[1] - x[0], 1e-8))
            p_value = 1.0
            r_squared = 1.0
        rows.append(
            {
                "protein": protein,
                "slope_per_hour": slope,
                "r_squared": r_squared,
                "p_value": p_value,
                "direction": "increasing" if slope > 0 else "decreasing" if slope < 0 else "flat",
                "mean_intensity": float(np.nanmean(y[finite])),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["q_value"] = benjamini_hochberg(result["p_value"].to_numpy())
    result["abs_slope"] = result["slope_per_hour"].abs()
    return result.sort_values("abs_slope", ascending=False)


def create_temporal_slope_plot(trends: pd.DataFrame, output_path: Path) -> None:
    if trends.empty:
        return
    decreasing = trends.sort_values("slope_per_hour").head(10)
    increasing = trends.sort_values("slope_per_hour", ascending=False).head(10)
    plot_df = pd.concat([decreasing, increasing]).drop_duplicates("protein")
    fig, ax = plt.subplots(figsize=(11, 7))
    colors = ["#22d3ee" if value > 0 else "#f97316" for value in plot_df["slope_per_hour"]]
    ax.barh(plot_df["protein"], plot_df["slope_per_hour"], color=colors)
    ax.axvline(0, color="#94a3b8", linewidth=1)
    ax.set_title("蛋白质时间趋势斜率")
    ax.set_xlabel("slope per hour")
    ax.set_ylabel("Protein")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def create_temporal_heatmap(matrix: pd.DataFrame, trends: pd.DataFrame, time_table: pd.DataFrame, output_path: Path) -> None:
    if trends.empty:
        return
    samples = time_table[time_table["sample"].isin(matrix.columns)].sort_values("time_value")["sample"].astype(str).tolist()
    proteins = trends.sort_values("abs_slope", ascending=False)["protein"].head(35).tolist()
    subset = matrix.loc[proteins, samples].copy()
    subset = subset.sub(subset.mean(axis=1), axis=0).div(subset.std(axis=1).replace(0, 1), axis=0)
    cluster_grid = sns.clustermap(
        subset,
        col_cluster=False,
        cmap="vlag",
        center=0,
        figsize=(max(9, len(samples) * 0.7), max(8, len(proteins) * 0.24)),
        xticklabels=True,
        yticklabels=True,
    )
    cluster_grid.fig.suptitle("按时间排序的动态蛋白热图", y=1.02)
    cluster_grid.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(cluster_grid.fig)


def compute_protein_dynamics_proxy(matrix: pd.DataFrame) -> pd.DataFrame:
    mean_intensity = matrix.mean(axis=1)
    std_intensity = matrix.std(axis=1)
    robust_range = matrix.quantile(0.9, axis=1) - matrix.quantile(0.1, axis=1)
    proxy = pd.DataFrame(
        {
            "protein": matrix.index.astype(str),
            "mean_intensity": mean_intensity.values,
            "std_intensity": std_intensity.values,
            "robust_range": robust_range.values,
        }
    )
    proxy["dynamics_proxy_score"] = zscore(proxy["std_intensity"]) + zscore(proxy["robust_range"])
    proxy["interpretation"] = np.where(
        proxy["dynamics_proxy_score"] >= proxy["dynamics_proxy_score"].quantile(0.9),
        "high_variability_candidate",
        "background_variability",
    )
    return proxy.sort_values("dynamics_proxy_score", ascending=False)


def zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    std = values.std()
    if not np.isfinite(std) or std == 0:
        return pd.Series(np.zeros(len(values)), index=series.index)
    return (values - values.mean()) / std


def create_protein_proxy_plot(proxy: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=proxy,
        x="mean_intensity",
        y="std_intensity",
        hue="interpretation",
        palette={"high_variability_candidate": "#dc2626", "background_variability": "#64748b"},
        s=28,
        linewidth=0,
        ax=ax,
    )
    for _, row in proxy.head(10).iterrows():
        ax.text(row["mean_intensity"], row["std_intensity"], str(row["protein"]), fontsize=8)
    ax.set_title("蛋白质 turnover / 动态候选 proxy")
    ax.set_xlabel("平均强度")
    ax.set_ylabel("跨样本标准差")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def compute_protein_module_scores(matrix: pd.DataFrame) -> pd.DataFrame:
    protein_names = pd.Series(matrix.index.astype(str), index=matrix.index)
    upper_names = protein_names.str.upper()
    rows: list[dict[str, Any]] = []
    for module, prefixes in PROTEIN_DYNAMIC_MODULES.items():
        mask = pd.Series(False, index=matrix.index)
        for prefix in prefixes:
            token = prefix.upper()
            mask = mask | upper_names.str.startswith(token) | upper_names.str.contains(token, regex=False)
        matched = matrix.loc[mask]
        if matched.shape[0] < 2:
            continue
        scores = matched.mean(axis=0)
        for sample, score in scores.items():
            rows.append(
                {
                    "sample": str(sample),
                    "module": module,
                    "score": float(score),
                    "matched_proteins": int(matched.shape[0]),
                }
            )
    return pd.DataFrame(rows)


def create_protein_module_heatmap(module_scores: pd.DataFrame, output_path: Path) -> None:
    if module_scores.empty:
        return
    heatmap = module_scores.pivot(index="module", columns="sample", values="score")
    heatmap = heatmap.sub(heatmap.mean(axis=1), axis=0).div(heatmap.std(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(max(9, heatmap.shape[1] * 0.75), max(5, heatmap.shape[0] * 0.75)))
    sns.heatmap(heatmap, cmap="mako", center=0, annot=True, fmt=".2f", ax=ax)
    ax.set_title("蛋白质动态功能模块分数")
    ax.set_xlabel("样本")
    ax.set_ylabel("模块")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def differential_abundance(matrix: pd.DataFrame, metadata: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    usable = metadata[metadata["group"] != "unassigned"].copy()
    groups = sorted(usable["group"].dropna().unique())
    if len(groups) != 2:
        return pd.DataFrame(), f"差异蛋白分析需要正好两个分组；当前识别到 {len(groups)} 个分组。"

    group_a, group_b = groups
    samples_a = usable.loc[usable["group"] == group_a, "sample"].tolist()
    samples_b = usable.loc[usable["group"] == group_b, "sample"].tolist()
    if len(samples_a) < 2 or len(samples_b) < 2:
        return pd.DataFrame(), "差异蛋白分析要求每组至少 2 个样本。"

    rows: list[dict[str, Any]] = []
    for protein, values in matrix.iterrows():
        a = values[samples_a].astype(float)
        b = values[samples_b].astype(float)
        t_stat, p_value = stats.ttest_ind(b, a, equal_var=False, nan_policy="omit")
        rows.append(
            {
                "protein": protein,
                "group_a": group_a,
                "group_b": group_b,
                "mean_a": float(a.mean()),
                "mean_b": float(b.mean()),
                "log2_fc": float(b.mean() - a.mean()),
                "p_value": float(p_value) if np.isfinite(p_value) else 1.0,
            }
        )

    result = pd.DataFrame(rows)
    result["q_value"] = benjamini_hochberg(result["p_value"].to_numpy())
    result = result.sort_values(["q_value", "p_value", "log2_fc"], ascending=[True, True, False])
    return result, f"已完成差异蛋白分析：{group_b} vs {group_a}。"


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = ranked * n / (np.arange(n) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    output = np.empty(n)
    output[order] = adjusted
    return output


def create_proteomics_qc_plot(raw: pd.DataFrame, processed_input: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    missing_by_sample = raw.isna().mean(axis=0)
    missing_by_protein = raw.isna().mean(axis=1)

    axes[0, 0].bar(range(len(missing_by_sample)), missing_by_sample.values, color="#2563eb")
    axes[0, 0].set_title("每个样本的缺失比例")
    axes[0, 0].set_xlabel("样本")
    axes[0, 0].set_ylabel("缺失比例")

    axes[0, 1].hist(missing_by_protein.values, bins=30, color="#0f766e")
    axes[0, 1].set_title("每个蛋白的缺失比例")
    axes[0, 1].set_xlabel("缺失比例")

    sample_medians = processed_input.median(axis=0)
    axes[1, 0].bar(range(len(sample_medians)), sample_medians.values, color="#f97316")
    axes[1, 0].set_title("每个样本的强度中位数")
    axes[1, 0].set_xlabel("样本")

    flat_values = processed_input.to_numpy(dtype=float)
    flat_values = flat_values[np.isfinite(flat_values)]
    axes[1, 1].hist(flat_values, bins=50, color="#7c3aed", alpha=0.85)
    axes[1, 1].set_title("强度分布")
    axes[1, 1].set_xlabel("强度")

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def create_pca_plot(pca_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    if "group" in pca_df.columns and pca_df["group"].notna().any():
        sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="group", s=95, ax=ax)
        ax.legend(title="分组", bbox_to_anchor=(1.02, 1), loc="upper left")
    else:
        sns.scatterplot(data=pca_df, x="PC1", y="PC2", s=95, color="#0f766e", ax=ax)
    for _, row in pca_df.iterrows():
        ax.text(row["PC1"], row["PC2"], str(row["sample"]), fontsize=8, alpha=0.75)
    pc1 = pca_df["PC1_variance"].iloc[0] * 100
    pc2 = pca_df["PC2_variance"].iloc[0] * 100
    ax.set_xlabel(f"PC1 ({pc1:.1f}%)")
    ax.set_ylabel(f"PC2 ({pc2:.1f}%)")
    ax.set_title("蛋白质组 PCA")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def create_sample_correlation_heatmap(matrix: pd.DataFrame, output_path: Path) -> None:
    corr = matrix.corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(corr, cmap="vlag", center=0, square=True, ax=ax)
    ax.set_title("样本相关性")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def create_top_variable_heatmap(matrix: pd.DataFrame, proteins: list[str], output_path: Path) -> None:
    subset = matrix.loc[proteins].copy()
    subset = subset.sub(subset.mean(axis=1), axis=0).div(subset.std(axis=1).replace(0, 1), axis=0)
    height = min(18, max(7, len(proteins) * 0.22))
    cluster_grid = sns.clustermap(
        subset,
        cmap="vlag",
        center=0,
        figsize=(10, height),
        xticklabels=True,
        yticklabels=True,
    )
    cluster_grid.fig.suptitle("Top 可变蛋白", y=1.02)
    cluster_grid.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(cluster_grid.fig)


def create_volcano_plot(table: pd.DataFrame, output_path: Path) -> None:
    plot_df = table.copy()
    plot_df["neg_log10_q"] = -np.log10(plot_df["q_value"].clip(lower=1e-300))
    plot_df["significant"] = (plot_df["q_value"] <= 0.05) & (plot_df["log2_fc"].abs() >= 1)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=plot_df,
        x="log2_fc",
        y="neg_log10_q",
        hue="significant",
        palette={False: "#64748b", True: "#dc2626"},
        s=28,
        linewidth=0,
        ax=ax,
    )
    ax.axvline(-1, color="#94a3b8", linestyle="--", linewidth=1)
    ax.axvline(1, color="#94a3b8", linestyle="--", linewidth=1)
    ax.axhline(-math.log10(0.05), color="#94a3b8", linestyle="--", linewidth=1)
    ax.set_title("差异蛋白丰度")
    ax.set_xlabel("log2 fold change")
    ax.set_ylabel("-log10 q 值")
    ax.legend(title="q<=0.05 且 |log2FC|>=1")

    for _, row in plot_df.sort_values("q_value").head(8).iterrows():
        ax.text(row["log2_fc"], row["neg_log10_q"], str(row["protein"]), fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
