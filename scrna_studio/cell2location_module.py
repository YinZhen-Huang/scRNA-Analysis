from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from scipy.optimize import nnls
from sklearn.preprocessing import MinMaxScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .spatial_literature import resolve_spatial_coordinates


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def run_cell2location_priority(
    adata: ad.AnnData,
    artifacts_dir: Path,
    spatial_key: str | None = None,
    max_cell_types: int = 18,
) -> dict[str, Any]:
    artifacts: list[dict[str, str]] = []
    package_status = detect_cell2location_package()
    label_column = choose_reference_label_column(adata)
    coords, coords_source = resolve_spatial_coordinates(adata, spatial_key)

    readiness = build_readiness_table(
        package_status=package_status,
        label_column=label_column,
        coords=coords,
        coords_source=coords_source,
        adata=adata,
    )
    readiness.to_csv(artifacts_dir / "cell2location_readiness.csv", index=False)
    artifacts.append(
        artifact(
            "Cell2location 准备度",
            "cell2location_readiness.csv",
            "download",
            "检查是否具备运行 Cell2location 反卷积所需的软件、参考细胞类型标签和空间坐标。",
        )
    )

    if label_column is None:
        return {
            "summary": {
                "enabled": False,
                "priority": "highest_for_spatial_deconvolution",
                "package": package_status,
                "status": "没有可用的细胞类型/cluster 标签，暂时不能建立 Cell2location 参考签名。",
                "coords_source": coords_source,
                "label_column": None,
                "mode": "not_run",
                "outputs": ["cell2location_readiness.csv"],
            },
            "artifacts": artifacts,
        }

    signature = build_reference_signatures(adata, label_column, max_cell_types=max_cell_types)
    if signature.empty:
        return {
            "summary": {
                "enabled": False,
                "priority": "highest_for_spatial_deconvolution",
                "package": package_status,
                "status": "细胞类型标签太少或表达矩阵不足，未能生成 Cell2location 参考签名。",
                "coords_source": coords_source,
                "label_column": label_column,
                "mode": "not_run",
                "outputs": ["cell2location_readiness.csv"],
            },
            "artifacts": artifacts,
        }

    signature.to_csv(artifacts_dir / "cell2location_reference_signatures.csv")
    artifacts.append(
        artifact(
            "Cell2location 参考签名",
            "cell2location_reference_signatures.csv",
            "download",
            "按最终细胞类型/cluster 汇总的参考表达签名，可作为 Cell2location 反卷积的参考矩阵。",
        )
    )

    if coords is None or coords.shape[0] != adata.n_obs:
        return {
            "summary": {
                "enabled": True,
                "priority": "highest_for_spatial_deconvolution",
                "package": package_status,
                "status": "Cell2location 已设为优先模块，并已生成参考签名；但本次没有空间坐标/spot 数据，所以不做严格空间反卷积。",
                "coords_source": "未找到",
                "label_column": label_column,
                "mode": "reference_signature_only",
                "outputs": ["cell2location_readiness.csv", "cell2location_reference_signatures.csv"],
            },
            "artifacts": artifacts,
        }

    scores = run_fast_deconvolution_proxy(adata, signature)
    scores.insert(0, "spot_id", adata.obs_names)
    scores.to_csv(artifacts_dir / "cell2location_abundance_proxy.csv", index=False)
    artifacts.append(
        artifact(
            "Cell2location abundance proxy",
            "cell2location_abundance_proxy.csv",
            "download",
            "当完整 Cell2location 训练不可用或不适合快速运行时，用非负最小二乘近似估计每个 spot/cell 的细胞类型 abundance。",
        )
    )

    dominant = summarize_dominant_abundance(scores)
    dominant.to_csv(artifacts_dir / "cell2location_dominant_celltypes.csv", index=False)
    artifacts.append(
        artifact(
            "Cell2location dominant cell types",
            "cell2location_dominant_celltypes.csv",
            "download",
            "每个 spot/cell 的最高 abundance 候选细胞类型和分数。",
        )
    )

    plot_abundance_heatmap(scores, artifacts_dir / "cell2location_abundance_heatmap.png")
    artifacts.append(
        artifact(
            "Cell2location abundance 热图",
            "cell2location_abundance_heatmap.png",
            "image",
            "展示 Cell2location/abundance proxy 估计的细胞类型组成模式。",
        )
    )

    if coords is not None:
        plot_spatial_abundance(coords, dominant, artifacts_dir / "cell2location_spatial_abundance.png")
        artifacts.append(
            artifact(
                "Cell2location 空间 abundance 图",
                "cell2location_spatial_abundance.png",
                "image",
                "把最高 abundance 候选细胞类型叠加到空间坐标上，用于观察空间微环境组成。",
            )
        )

    mode = "cell2location_ready_proxy"
    status = "已优先运行 Cell2location 反卷积层；当前输出为快速 abundance proxy。若安装完整 cell2location 且提供独立空间 spot 数据与 scRNA 参考，可进一步升级为官方 Bayesian 模型。"
    if package_status["available"]:
        mode = "cell2location_package_available_proxy"
        status = "已检测到 cell2location 软件包，并优先运行反卷积层；本网站先输出快速 abundance proxy，避免默认长时间训练拖垮交互分析。"

    return {
        "summary": {
            "enabled": True,
            "priority": "highest_for_spatial_deconvolution",
            "package": package_status,
            "status": status,
            "coords_source": coords_source,
            "label_column": label_column,
            "mode": mode,
            "cell_types": list(signature.columns),
            "outputs": [item["filename"] for item in artifacts],
        },
        "artifacts": artifacts,
    }


def detect_cell2location_package() -> dict[str, Any]:
    available = importlib.util.find_spec("cell2location") is not None
    status: dict[str, Any] = {
        "available": available,
        "package": "cell2location",
        "recommended_install": "pip install cell2location",
    }
    if not available:
        status["message"] = "当前 Python 环境还没有安装 cell2location；网站会先输出准备度和轻量 abundance proxy。"
        return status
    try:
        import cell2location

        status["version"] = getattr(cell2location, "__version__", "unknown")
        status["message"] = "已检测到 cell2location。"
    except Exception as exc:
        status["available"] = False
        status["message"] = f"cell2location 导入失败：{exc}"
    return status


def build_readiness_table(
    package_status: dict[str, Any],
    label_column: str | None,
    coords: np.ndarray | None,
    coords_source: str,
    adata: ad.AnnData,
) -> pd.DataFrame:
    rows = [
        {
            "check": "cell2location_package",
            "status": "available" if package_status.get("available") else "missing",
            "detail": package_status.get("message", ""),
        },
        {
            "check": "reference_labels",
            "status": "available" if label_column else "missing",
            "detail": label_column or "需要 final_cell_type、celltypist_label、marker_consensus_label 或 cluster。",
        },
        {
            "check": "spatial_coordinates",
            "status": "available" if coords is not None and coords.shape[0] == adata.n_obs else "missing",
            "detail": coords_source,
        },
        {
            "check": "expression_matrix",
            "status": "available" if adata.n_obs > 0 and adata.n_vars > 0 else "missing",
            "detail": f"{adata.n_obs} observations x {adata.n_vars} genes",
        },
        {
            "check": "agent_priority",
            "status": "enabled",
            "detail": "以后 scRNA/空间 RNA 分析会优先生成 Cell2location 反卷积准备度、参考签名和 abundance 结果。",
        },
    ]
    return pd.DataFrame(rows)


def choose_reference_label_column(adata: ad.AnnData) -> str | None:
    for column in ("final_cell_type", "celltypist_label", "marker_consensus_label", "cluster"):
        if column in adata.obs and adata.obs[column].astype(str).nunique() >= 2:
            return column
    return None


def build_reference_signatures(adata: ad.AnnData, label_column: str, max_cell_types: int) -> pd.DataFrame:
    labels = adata.obs[label_column].astype(str)
    counts = labels.value_counts()
    selected_labels = counts[counts >= 5].head(max_cell_types).index.tolist()
    if len(selected_labels) < 2:
        return pd.DataFrame()

    gene_names = select_signature_genes(adata)
    working = adata[:, gene_names].copy() if gene_names else adata
    matrix = to_dense(working.X)
    gene_means: dict[str, np.ndarray] = {}
    for label in selected_labels:
        mask = labels.to_numpy() == label
        if mask.sum() < 2:
            continue
        gene_means[label] = np.asarray(matrix[mask].mean(axis=0)).ravel()
    if len(gene_means) < 2:
        return pd.DataFrame()

    signature = pd.DataFrame(gene_means, index=working.var_names.astype(str))
    variable = signature.var(axis=1).sort_values(ascending=False)
    signature = signature.loc[variable.head(min(900, len(variable))).index]
    signature = signature.loc[(signature.sum(axis=1) > 0)]
    return signature


def select_signature_genes(adata: ad.AnnData) -> list[str]:
    if "highly_variable" in adata.var:
        genes = adata.var_names[adata.var["highly_variable"].astype(bool)].astype(str).tolist()
        if len(genes) >= 100:
            return genes[:2500]
    return adata.var_names.astype(str).tolist()[: min(2500, adata.n_vars)]


def run_fast_deconvolution_proxy(adata: ad.AnnData, signature: pd.DataFrame) -> pd.DataFrame:
    common_genes = [gene for gene in signature.index if gene in set(map(str, adata.var_names))]
    if len(common_genes) < 20:
        return pd.DataFrame(index=adata.obs_names)

    adata_gene_index = pd.Index(adata.var_names.astype(str)).get_indexer(common_genes)
    X = to_dense(adata.X[:, adata_gene_index])
    S = signature.loc[common_genes].to_numpy(dtype=float)
    S = np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    S = MinMaxScaler().fit_transform(S)
    X = MinMaxScaler().fit_transform(X.T).T
    scores = []
    for row in X:
        coef, _ = nnls(S, row)
        if coef.sum() > 0:
            coef = coef / coef.sum()
        scores.append(coef)
    return pd.DataFrame(scores, columns=[f"abundance_{label}" for label in signature.columns], index=adata.obs_names)


def summarize_dominant_abundance(scores: pd.DataFrame) -> pd.DataFrame:
    abundance_columns = [column for column in scores.columns if column.startswith("abundance_")]
    if not abundance_columns:
        return pd.DataFrame()
    values = scores[abundance_columns]
    idx = values.to_numpy().argmax(axis=1)
    dominant = [abundance_columns[i].replace("abundance_", "") for i in idx]
    max_score = values.to_numpy().max(axis=1)
    return pd.DataFrame(
        {
            "spot_id": scores["spot_id"].astype(str).values,
            "dominant_cell_type": dominant,
            "dominant_abundance_score": max_score,
        }
    )


def plot_abundance_heatmap(scores: pd.DataFrame, output_path: Path) -> None:
    abundance_columns = [column for column in scores.columns if column.startswith("abundance_")]
    if not abundance_columns:
        return
    sample = scores[abundance_columns].copy()
    if sample.shape[0] > 800:
        sample = sample.sample(800, random_state=13)
    sample.columns = [column.replace("abundance_", "") for column in sample.columns]
    cluster_grid = sns.clustermap(
        sample,
        cmap="mako",
        vmin=0,
        vmax=max(float(sample.max().max()), 1e-6),
        figsize=(max(8, sample.shape[1] * 0.7), 8),
        xticklabels=True,
        yticklabels=False,
    )
    cluster_grid.fig.suptitle("Cell2location abundance proxy", y=1.02)
    cluster_grid.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(cluster_grid.fig)


def plot_spatial_abundance(coords: np.ndarray, dominant: pd.DataFrame, output_path: Path) -> None:
    if dominant.empty or coords is None:
        return
    labels = pd.Categorical(dominant["dominant_cell_type"].astype(str))
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(coords[:, 0], coords[:, 1], c=labels.codes, cmap="tab20", s=9, alpha=0.82, linewidths=0)
    ax.set_title("Cell2location dominant abundance")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=label, markerfacecolor=plt.get_cmap("tab20")(idx % 20), markersize=8)
        for idx, label in enumerate(labels.categories)
    ]
    ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left", title="Dominant type")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def to_dense(matrix: Any) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix)


def artifact(label: str, filename: str, kind: str, description: str) -> dict[str, str]:
    return {"label": label, "filename": filename, "kind": kind, "description": description}
