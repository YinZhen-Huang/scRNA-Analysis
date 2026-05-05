from __future__ import annotations

import json
import math
import re
import traceback
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import imageio.v3 as iio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import ndimage as ndi
from skimage import feature, filters, measure, morphology, segmentation
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tifffile import imread as tifffile_imread

from .desktop_export import attach_desktop_bundle
from .jobs import JobStore, utc_now
from .literature_explainer import attach_literature_interpretation


sns.set_theme(style="whitegrid")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SUPPORTED_IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
NUCLEAR_MARKER_NAMES = {"dapi", "hoechst", "nucleus", "nuclei", "dna", "核", "细胞核"}
COMMON_MARKER_HINTS = {
    "CD3": "T 细胞",
    "CD4": "CD4 T 细胞",
    "CD8": "CD8 T 细胞",
    "FOXP3": "调节性 T 细胞",
    "MS4A1": "B 细胞",
    "CD20": "B 细胞",
    "CD79A": "B 细胞",
    "NKG7": "NK/细胞毒性淋巴细胞",
    "GNLY": "NK/细胞毒性淋巴细胞",
    "LYZ": "髓系细胞",
    "CD14": "单核/巨噬细胞",
    "CD68": "巨噬/髓系细胞",
    "ITGAM": "髓系细胞",
    "EPCAM": "上皮细胞",
    "KRT": "上皮细胞",
    "PECAM1": "内皮细胞",
    "CD31": "内皮细胞",
    "VWF": "内皮细胞",
    "COL1A1": "成纤维细胞",
    "DCN": "成纤维细胞",
    "ACTA2": "肌成纤维/平滑肌样细胞",
    "MKI67": "增殖细胞",
    "KI67": "增殖细胞",
}


@dataclass(frozen=True)
class ImagingOptions:
    channel_names: str = "DAPI,CD3,CD68,EPCAM"
    segmentation_channel: int = 0
    marker_threshold_percentile: float = 75.0
    min_object_area: int = 80
    n_clusters: int = 4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_imaging_job(
    job_store: JobStore,
    job_id: str,
    input_path: Path,
    options: ImagingOptions,
) -> None:
    try:
        job_store.update_job(
            job_id,
            status="running",
            progress=5,
            message="正在读取荧光图像并准备分割。",
        )
        summary, artifacts = _run_imaging(job_store, job_id, input_path, options)
        summary, artifacts = attach_literature_interpretation(job_store, job_id, summary, artifacts)
        summary, artifacts = attach_desktop_bundle(job_store, job_id, summary, artifacts)
        job_store.update_job(
            job_id,
            status="completed",
            progress=100,
            message="荧光图像形态学分析已完成。",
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
            message="荧光图像形态学分析失败。",
            completed_at=utc_now(),
            error={"message": str(exc), "traceback": traceback.format_exc()},
        )


def _run_imaging(
    job_store: JobStore,
    job_id: str,
    input_path: Path,
    options: ImagingOptions,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    run_dir = job_store.run_dir(job_id)
    artifacts_dir = job_store.artifacts_dir(job_id)
    image_paths, detected_format = collect_image_paths(input_path, run_dir)

    all_objects: list[pd.DataFrame] = []
    first_channels: np.ndarray | None = None
    first_labels: np.ndarray | None = None
    first_image_name = ""
    channel_names: list[str] = []

    for index, image_path in enumerate(image_paths):
        channels = read_image_channels(image_path)
        if index == 0:
            channel_names = parse_channel_names(options.channel_names, channels.shape[0])
        names = parse_channel_names(options.channel_names, channels.shape[0])
        segment_index = clamp_int(options.segmentation_channel, 0, channels.shape[0] - 1)
        labels = segment_objects(channels, segment_index, options.min_object_area)
        frame = extract_object_features(channels, labels, image_path.name, names)
        if not frame.empty:
            all_objects.append(frame)
        if first_channels is None:
            first_channels = channels
            first_labels = labels
            first_image_name = image_path.name

        job_store.update_job(
            job_id,
            progress=min(45, 15 + int(25 * (index + 1) / max(len(image_paths), 1))),
            message=f"已完成 {index + 1}/{len(image_paths)} 张图像的细胞分割和特征提取。",
        )

    if not all_objects:
        raise ValueError("没有检测到可用于分析的细胞/目标。请检查分割通道、图像对比度或最小面积阈值。")

    objects = pd.concat(all_objects, ignore_index=True)
    objects = add_marker_annotations(
        objects=objects,
        channel_names=channel_names,
        segmentation_channel=clamp_int(options.segmentation_channel, 0, max(len(channel_names) - 1, 0)),
        threshold_percentile=options.marker_threshold_percentile,
    )

    job_store.update_job(
        job_id,
        progress=58,
        message="正在根据形态和 marker 强度进行聚类。",
    )
    objects, feature_columns = cluster_objects(objects, options.n_clusters)
    cluster_summary = summarize_clusters(objects, feature_columns, channel_names)

    job_store.update_job(
        job_id,
        progress=78,
        message="正在生成形态聚类图、热图和注释表。",
    )
    objects.to_csv(artifacts_dir / "image_objects.csv", index=False)
    objects[["object_id", "image", "cluster", "pca_1", "pca_2", "marker_signature"]].to_csv(
        artifacts_dir / "image_pca_coordinates.csv",
        index=False,
    )
    cluster_summary.to_csv(artifacts_dir / "image_cluster_annotations.csv", index=False)

    if first_channels is not None and first_labels is not None:
        create_segmentation_overlay(
            first_channels,
            first_labels,
            artifacts_dir / "image_segmentation_overlay.png",
            first_image_name,
            clamp_int(options.segmentation_channel, 0, first_channels.shape[0] - 1),
        )
    create_pca_plot(objects, artifacts_dir / "image_morphology_pca.png")
    create_cluster_feature_heatmap(cluster_summary, artifacts_dir / "image_cluster_feature_heatmap.png")
    create_marker_signature_heatmap(cluster_summary, artifacts_dir / "image_marker_signature_heatmap.png")

    marker_status = build_marker_status(channel_names, options.segmentation_channel)
    summary = {
        "analysis_type": "imaging",
        "input_format": detected_format,
        "input_requirements": {
            "accepted_formats": [".tif", ".tiff", ".png", ".jpg", ".jpeg", ".zip"],
            "expected_content": "荧光显微图像；推荐第一通道为 DAPI/细胞核，后续通道为 marker 蛋白或功能染色。",
            "optional_metadata": "可在上传表单填写通道名，例如 DAPI,CD3,CD68,EPCAM，用于 marker 阳性组合注释。",
        },
        "return_outputs": [
            "细胞/目标分割叠加图",
            "形态特征 PCA 聚类图",
            "cluster 形态特征热图",
            "marker 阳性组合热图",
            "单细胞/目标级形态和强度特征表",
            "cluster 级注释候选表",
        ],
        "images_processed": len(image_paths),
        "objects_detected": int(objects.shape[0]),
        "clusters_detected": int(objects["cluster"].nunique()),
        "channels_detected": len(channel_names),
        "channel_names": channel_names,
        "segmentation_channel": channel_names[clamp_int(options.segmentation_channel, 0, max(len(channel_names) - 1, 0))]
        if channel_names
        else "通道 1",
        "min_object_area": int(options.min_object_area),
        "marker_threshold_percentile": float(options.marker_threshold_percentile),
        "marker_annotation_status": marker_status,
        "annotation_sources": [
            {
                "label": "Cellpose",
                "url": "https://github.com/MouseLand/cellpose",
                "description": "推荐用于后续深度学习分割升级。",
            },
            {
                "label": "CellProfiler / pycytominer",
                "url": "https://github.com/CellProfiler/CellProfiler",
                "description": "推荐用于高内涵形态特征扩展和表型画像。",
            },
            {
                "label": "Image Data Resource",
                "url": "https://idr.openmicroscopy.org/",
                "description": "推荐用于公共显微图像参考数据和算法验证。",
            },
        ],
    }
    (artifacts_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    artifacts = [
        artifact("分割叠加图", "image_segmentation_overlay.png", "image", "显示第一张图像的细胞/目标边界，用于检查分割是否合理。"),
        artifact("形态 PCA 聚类图", "image_morphology_pca.png", "image", "基于面积、形状和通道强度特征的目标级 PCA 聚类图。"),
        artifact("形态特征热图", "image_cluster_feature_heatmap.png", "image", "展示各 cluster 的代表性形态和强度特征。"),
        artifact("marker 组合热图", "image_marker_signature_heatmap.png", "image", "展示各 cluster 的 marker 阳性比例。"),
        artifact("图像分析摘要 JSON", "summary.json", "download", "机器可读的荧光图像分析摘要。"),
        artifact("目标级特征表", "image_objects.csv", "download", "每个细胞/目标的形态、强度、marker 阳性组合和聚类结果。"),
        artifact("PCA 坐标表", "image_pca_coordinates.csv", "download", "每个细胞/目标在 PCA 空间中的坐标和聚类。"),
        artifact("图像 cluster 注释表", "image_cluster_annotations.csv", "download", "cluster 级形态描述、marker 组合和候选细胞类型。"),
    ]
    return summary, artifacts


def artifact(label: str, filename: str, kind: str, description: str) -> dict[str, str]:
    return {
        "label": label,
        "filename": filename,
        "kind": kind,
        "description": description,
    }


def collect_image_paths(input_path: Path, run_dir: Path) -> tuple[list[Path], str]:
    suffix = input_path.suffix.lower()
    if suffix == ".zip":
        extract_dir = run_dir / "extracted_images"
        extract_dir.mkdir(parents=True, exist_ok=True)
        image_paths: list[Path] = []
        with zipfile.ZipFile(input_path) as archive:
            for index, info in enumerate(archive.infolist()):
                if info.is_dir():
                    continue
                member_name = Path(info.filename).name
                member_suffix = Path(member_name).suffix.lower()
                if member_suffix not in SUPPORTED_IMAGE_SUFFIXES:
                    continue
                target = extract_dir / f"{index:03d}_{sanitize_filename(member_name)}"
                with archive.open(info) as source, target.open("wb") as handle:
                    handle.write(source.read())
                image_paths.append(target)
        if not image_paths:
            raise ValueError("ZIP 文件中没有找到支持的图像格式。")
        return image_paths, "zip_image_collection"
    if suffix not in SUPPORTED_IMAGE_SUFFIXES:
        raise ValueError(f"暂不支持该图像格式：{input_path.suffix}")
    return [input_path], suffix.lstrip(".")


def read_image_channels(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    array = tifffile_imread(path) if suffix in {".tif", ".tiff"} else iio.imread(path)
    array = np.asarray(array)
    array = np.squeeze(array)
    if array.ndim < 2:
        raise ValueError(f"图像维度过低，无法分析：{path.name}")

    if array.ndim == 2:
        channels = array[np.newaxis, :, :]
    elif array.ndim == 3:
        channels = normalize_three_dimensional_image(array)
    elif array.ndim == 4:
        channels = normalize_four_dimensional_image(array)
    else:
        projected = np.nanmax(array.reshape((-1, array.shape[-2], array.shape[-1])), axis=0)
        channels = projected[np.newaxis, :, :]

    channels = channels.astype(np.float32, copy=False)
    channels = np.nan_to_num(channels, nan=0.0, posinf=0.0, neginf=0.0)
    if channels.shape[1] < 16 or channels.shape[2] < 16:
        raise ValueError(f"图像尺寸过小，无法稳定分割：{path.name}")
    return channels


def normalize_three_dimensional_image(array: np.ndarray) -> np.ndarray:
    if array.shape[-1] in {3, 4}:
        rgb = np.moveaxis(array[..., :3], -1, 0)
        return rgb
    if array.shape[0] <= 12:
        return array
    if array.shape[-1] <= 12:
        return np.moveaxis(array, -1, 0)
    return np.nanmax(array, axis=0)[np.newaxis, :, :]


def normalize_four_dimensional_image(array: np.ndarray) -> np.ndarray:
    if array.shape[-1] <= 12:
        channels_first = np.moveaxis(array, -1, 0)
        return np.nanmax(channels_first, axis=1)
    if array.shape[1] <= 12:
        return np.nanmax(array, axis=0)
    if array.shape[0] <= 12:
        return np.nanmax(array, axis=1)
    projected = np.nanmax(array.reshape((-1, array.shape[-2], array.shape[-1])), axis=0)
    return projected[np.newaxis, :, :]


def parse_channel_names(raw: str, n_channels: int) -> list[str]:
    tokens = [item.strip() for item in re.split(r"[,;，、\n\t]+", raw or "") if item.strip()]
    names = tokens[:n_channels]
    while len(names) < n_channels:
        names.append(f"通道 {len(names) + 1}")
    return names


def normalize_channel(channel: np.ndarray) -> np.ndarray:
    values = channel.astype(np.float32, copy=False)
    low, high = np.nanpercentile(values, [1, 99])
    if not np.isfinite(high - low) or high <= low:
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
    if high <= low:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0, 1)


def segment_objects(channels: np.ndarray, segmentation_channel: int, min_object_area: int) -> np.ndarray:
    min_area = max(int(min_object_area), 10)
    signal = normalize_channel(channels[segmentation_channel])
    smoothed = filters.gaussian(signal, sigma=1.2, preserve_range=True)
    try:
        threshold = filters.threshold_otsu(smoothed)
    except ValueError:
        threshold = float(np.nanpercentile(smoothed, 75))
    mask = smoothed > threshold
    mask = morphology.remove_small_objects(mask, min_size=min_area)
    mask = morphology.remove_small_holes(mask, area_threshold=max(min_area * 2, 64))

    if mask.sum() < min_area:
        fallback_threshold = float(np.nanpercentile(smoothed, 85))
        mask = morphology.remove_small_objects(smoothed > fallback_threshold, min_size=min_area)
    if mask.sum() < min_area:
        return np.zeros(signal.shape, dtype=np.int32)

    distance = ndi.distance_transform_edt(mask)
    min_distance = max(4, int(math.sqrt(min_area) / 2))
    coordinates = feature.peak_local_max(distance, labels=mask, min_distance=min_distance, exclude_border=False)
    markers = np.zeros(signal.shape, dtype=np.int32)
    if coordinates.size:
        markers[tuple(coordinates.T)] = np.arange(1, coordinates.shape[0] + 1)
        labels = segmentation.watershed(-distance, markers, mask=mask)
    else:
        labels = measure.label(mask)
    return remove_small_labels(labels.astype(np.int32), min_area)


def remove_small_labels(labels: np.ndarray, min_area: int) -> np.ndarray:
    relabeled = np.zeros(labels.shape, dtype=np.int32)
    next_label = 1
    for label in np.unique(labels):
        if label == 0:
            continue
        mask = labels == label
        if int(mask.sum()) < min_area:
            continue
        relabeled[mask] = next_label
        next_label += 1
    return relabeled


def extract_object_features(
    channels: np.ndarray,
    labels: np.ndarray,
    image_name: str,
    channel_names: list[str],
) -> pd.DataFrame:
    if labels.max() == 0:
        return pd.DataFrame()

    base = pd.DataFrame(
        measure.regionprops_table(
            labels,
            properties=(
                "label",
                "area",
                "eccentricity",
                "solidity",
                "perimeter",
                "major_axis_length",
                "minor_axis_length",
                "centroid",
            ),
        )
    )
    base = base.rename(columns={"centroid-0": "centroid_y", "centroid-1": "centroid_x"})
    base.insert(0, "image", image_name)
    base.insert(0, "object_id", [f"{Path(image_name).stem}_{int(label)}" for label in base["label"]])
    base["circularity"] = (
        4 * math.pi * base["area"] / np.maximum(base["perimeter"].astype(float) ** 2, 1e-9)
    ).clip(0, 1.5)

    for channel_index, channel_name in enumerate(channel_names):
        normalized = normalize_channel(channels[channel_index])
        intensity = pd.DataFrame(
            measure.regionprops_table(
                labels,
                intensity_image=normalized,
                properties=("label", "mean_intensity", "max_intensity"),
            )
        )
        suffix = channel_column_suffix(channel_index, channel_name)
        intensity = intensity.rename(
            columns={
                "mean_intensity": f"mean_intensity_{suffix}",
                "max_intensity": f"max_intensity_{suffix}",
            }
        )
        base = base.merge(intensity, on="label", how="left")
    return base


def add_marker_annotations(
    objects: pd.DataFrame,
    channel_names: list[str],
    segmentation_channel: int,
    threshold_percentile: float,
) -> pd.DataFrame:
    annotated = objects.copy()
    threshold = min(max(float(threshold_percentile), 50.0), 95.0)
    marker_columns: list[tuple[str, str]] = []
    for channel_index, channel_name in enumerate(channel_names):
        suffix = channel_column_suffix(channel_index, channel_name)
        column = f"mean_intensity_{suffix}"
        if column not in annotated.columns or channel_index == segmentation_channel:
            continue
        if channel_name.strip().lower() in NUCLEAR_MARKER_NAMES:
            continue
        cutoff = float(np.nanpercentile(annotated[column].astype(float), threshold))
        positive_column = f"positive_{suffix}"
        annotated[positive_column] = annotated[column].astype(float) >= cutoff
        marker_columns.append((channel_name, positive_column))

    if marker_columns:
        annotated["marker_signature"] = annotated.apply(
            lambda row: build_marker_signature(row, marker_columns),
            axis=1,
        )
    else:
        annotated["marker_signature"] = "未提供 marker 通道"
    annotated["marker_based_hint"] = annotated["marker_signature"].map(infer_marker_identity)
    return annotated


def build_marker_signature(row: pd.Series, marker_columns: list[tuple[str, str]]) -> str:
    positive = [name for name, column in marker_columns if bool(row.get(column, False))]
    return "+".join(positive) if positive else "低信号/未定义"


def infer_marker_identity(signature: str) -> str:
    if not signature or signature in {"低信号/未定义", "未提供 marker 通道"}:
        return "需结合 marker 面板确认"
    hints: list[str] = []
    signature_upper = signature.upper()
    for marker, label in COMMON_MARKER_HINTS.items():
        if marker in signature_upper and label not in hints:
            hints.append(label)
    if hints:
        return " / ".join(hints)
    return f"{signature} 阳性表型"


def cluster_objects(objects: pd.DataFrame, requested_clusters: int) -> tuple[pd.DataFrame, list[str]]:
    clustered = objects.copy()
    feature_columns = [
        column
        for column in clustered.columns
        if column.startswith("mean_intensity_")
        or column
        in {
            "area",
            "eccentricity",
            "solidity",
            "perimeter",
            "major_axis_length",
            "minor_axis_length",
            "circularity",
        }
    ]
    feature_frame = clustered[feature_columns].apply(pd.to_numeric, errors="coerce")
    feature_frame = feature_frame.fillna(feature_frame.median(numeric_only=True)).fillna(0)

    if clustered.shape[0] == 1:
        clustered["cluster"] = "C0"
        clustered["pca_1"] = 0.0
        clustered["pca_2"] = 0.0
        return clustered, feature_columns

    scaled = StandardScaler().fit_transform(feature_frame)
    pca_components = min(2, scaled.shape[0], scaled.shape[1])
    pca_result = PCA(n_components=pca_components, random_state=42).fit_transform(scaled)
    clustered["pca_1"] = pca_result[:, 0]
    clustered["pca_2"] = pca_result[:, 1] if pca_components > 1 else 0.0

    n_clusters = min(max(int(requested_clusters), 1), clustered.shape[0])
    if n_clusters == 1:
        labels = np.zeros(clustered.shape[0], dtype=int)
    else:
        labels = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto").fit_predict(scaled)
    clustered["cluster"] = [f"C{label}" for label in labels]
    return clustered, feature_columns


def summarize_clusters(
    objects: pd.DataFrame,
    feature_columns: list[str],
    channel_names: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    area_q25 = float(objects["area"].quantile(0.25))
    area_q75 = float(objects["area"].quantile(0.75))
    positive_columns = [column for column in objects.columns if column.startswith("positive_")]

    for cluster, group in objects.groupby("cluster", sort=True):
        row: dict[str, Any] = {
            "cluster": cluster,
            "object_count": int(group.shape[0]),
            "dominant_marker_signature": group["marker_signature"].mode(dropna=True).iloc[0],
            "candidate_cell_identity": group["marker_based_hint"].mode(dropna=True).iloc[0],
            "morphology_annotation": describe_morphology(group, area_q25, area_q75),
            "annotation_basis": "形态特征聚类 + marker 通道阳性组合；正式发表前建议用人工判读和独立 marker 复核。",
        }
        for column in feature_columns:
            if column in group.columns:
                row[f"median_{column}"] = float(pd.to_numeric(group[column], errors="coerce").median())
        for column in positive_columns:
            row[f"positive_rate_{column.removeprefix('positive_')}"] = float(group[column].mean())
        rows.append(row)

    summary = pd.DataFrame(rows)
    if positive_columns:
        return summary
    for channel_index, channel_name in enumerate(channel_names):
        if channel_index == 0:
            continue
        summary[f"positive_rate_{channel_column_suffix(channel_index, channel_name)}"] = 0.0
    return summary


def describe_morphology(group: pd.DataFrame, area_q25: float, area_q75: float) -> str:
    median_area = float(group["area"].median())
    median_eccentricity = float(group["eccentricity"].median())
    median_circularity = float(group["circularity"].median())
    size = "大面积" if median_area >= area_q75 else "小面积" if median_area <= area_q25 else "中等面积"
    shape = "拉长形" if median_eccentricity >= 0.75 else "圆形/紧凑" if median_circularity >= 0.65 else "不规则形"
    return f"{size}、{shape}"


def create_segmentation_overlay(
    channels: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    image_name: str,
    segmentation_channel: int,
) -> None:
    signal = normalize_channel(channels[segmentation_channel])
    rgb = np.dstack([signal, signal, signal])
    overlay = segmentation.mark_boundaries(rgb, labels, color=(1, 0.05, 0.02), mode="thick")
    plt.figure(figsize=(7, 7))
    plt.imshow(overlay)
    plt.title(f"分割叠加图：{image_name}")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def create_pca_plot(objects: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(7, 5.5))
    sns.scatterplot(
        data=objects,
        x="pca_1",
        y="pca_2",
        hue="cluster",
        style="marker_signature" if objects["marker_signature"].nunique() <= 8 else None,
        s=42,
        linewidth=0,
        alpha=0.86,
    )
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title("形态与通道强度特征聚类")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def create_cluster_feature_heatmap(cluster_summary: pd.DataFrame, output_path: Path) -> None:
    numeric_columns = [
        column
        for column in cluster_summary.columns
        if column.startswith("median_area")
        or column.startswith("median_eccentricity")
        or column.startswith("median_solidity")
        or column.startswith("median_circularity")
        or column.startswith("median_mean_intensity_")
    ]
    if not numeric_columns:
        make_placeholder_plot(output_path, "没有足够的数值特征可绘制热图")
        return
    heatmap = cluster_summary.set_index("cluster")[numeric_columns].apply(pd.to_numeric, errors="coerce")
    heatmap = heatmap.fillna(heatmap.median(numeric_only=True)).fillna(0)
    heatmap = (heatmap - heatmap.mean()) / heatmap.std(ddof=0).replace(0, 1)
    plt.figure(figsize=(max(8, len(numeric_columns) * 0.45), 4.8))
    sns.heatmap(heatmap, cmap="vlag", center=0, linewidths=0.4)
    plt.title("Cluster 形态/强度特征热图")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def create_marker_signature_heatmap(cluster_summary: pd.DataFrame, output_path: Path) -> None:
    positive_columns = [column for column in cluster_summary.columns if column.startswith("positive_rate_")]
    if not positive_columns:
        make_placeholder_plot(output_path, "未提供 marker 通道，无法绘制 marker 阳性热图")
        return
    heatmap = cluster_summary.set_index("cluster")[positive_columns].apply(pd.to_numeric, errors="coerce").fillna(0)
    labels = [column.removeprefix("positive_rate_") for column in heatmap.columns]
    heatmap.columns = labels
    plt.figure(figsize=(max(6, len(labels) * 1.1), 4.6))
    sns.heatmap(heatmap, cmap="YlGnBu", vmin=0, vmax=1, annot=True, fmt=".2f", linewidths=0.4)
    plt.title("Cluster marker 阳性比例")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def make_placeholder_plot(output_path: Path, message: str) -> None:
    plt.figure(figsize=(7, 4))
    plt.text(0.5, 0.5, message, ha="center", va="center", fontsize=13)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def build_marker_status(channel_names: list[str], segmentation_channel: int) -> str:
    if len(channel_names) <= 1:
        return "当前仅检测到一个通道，网站会输出形态聚类，但不能做 marker 辅助细胞注释。"
    marker_names = [
        name
        for index, name in enumerate(channel_names)
        if index != segmentation_channel and name.strip().lower() not in NUCLEAR_MARKER_NAMES
    ]
    if not marker_names:
        return "通道名看起来都是核/分割通道，当前只能输出形态聚类。"
    return f"已基于 {', '.join(marker_names)} 的强度分位数生成 marker 阳性组合注释。"


def channel_column_suffix(index: int, name: str) -> str:
    clean = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_")
    return f"ch{index + 1}_{clean}" if clean else f"ch{index + 1}"


def sanitize_filename(name: str) -> str:
    clean = re.sub(r"[^0-9A-Za-z_.-]+", "_", name).strip("._")
    return clean or "image.tif"


def clamp_int(value: int, lower: int, upper: int) -> int:
    return max(lower, min(int(value), upper))
