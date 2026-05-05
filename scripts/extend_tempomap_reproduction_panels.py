from __future__ import annotations

import argparse
import json
import math
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="paper")

DEFAULT_DATA = Path(r"D:\14090\TEMPOmap_official_data\zenodo_7803716")


def main() -> None:
    parser = argparse.ArgumentParser(description="Add H5Seurat and segmentation panels to TEMPOmap reproduction output.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    data_dir = Path(args.data).resolve()
    output_dir = Path(args.output_dir).resolve()
    figures = output_dir / "figures"
    tables = output_dir / "tables"
    image_previews = output_dir / "image_previews"
    for path in [figures, tables, image_previews]:
        path.mkdir(parents=True, exist_ok=True)

    new_rows: list[dict[str, Any]] = []
    for dataset, filename in [
        ("cardiac64gene", "Dec07_cardiac_dataset_nc_umap.h5seurat"),
        ("skin254gene", "Dec07_skin_dataset_nc_umap.h5seurat"),
    ]:
        h5_path = data_dir / filename
        if h5_path.exists():
            add_h5seurat_panels(dataset, h5_path, figures, tables, new_rows)

    add_segmentation_label_panels(data_dir, figures, image_previews, new_rows)
    append_manifest(tables / "figure_manifest.csv", new_rows)
    update_summary(tables / "reproduction_summary.json", len(new_rows))
    rebuild_contact_sheet(figures, output_dir / "00_reproduction_contact_sheet.png")
    rebuild_zip(output_dir)
    print(json.dumps({"added_panels": len(new_rows), "output_dir": str(output_dir)}, indent=2, ensure_ascii=False))


def add_h5seurat_panels(
    dataset: str,
    h5_path: Path,
    figures: Path,
    tables: Path,
    rows: list[dict[str, Any]],
) -> None:
    with h5py.File(h5_path, "r") as h5:
        umap = np.array(h5["reductions/umap/cell.embeddings"]).T
        meta = read_metadata_group(h5["meta.data"])
        features = decode_array(h5["assays/RNA/features"])
        counts = np.array(h5["assays/RNA/counts"])
        nucleus = np.array(h5["assays/nucleus/data"])
        cytoplasm = np.array(h5["assays/cytoplasm/data"])

    if counts.shape[0] != len(meta):
        counts = counts.T
    if nucleus.shape[0] != len(meta):
        nucleus = nucleus.T
    if cytoplasm.shape[0] != len(meta):
        cytoplasm = cytoplasm.T

    meta["UMAP1"] = umap[:, 0]
    meta["UMAP2"] = umap[:, 1]
    save(meta, tables / f"{dataset}_h5seurat_umap_metadata.csv")

    for color in ["sample", "seurat_clusters"]:
        target = figures / f"Fig_{dataset}_official_h5seurat_umap_by_{color}.png"
        fig, ax = plt.subplots(figsize=(7, 6))
        scatter(meta, "UMAP1", "UMAP2", color, ax)
        ax.set_title(f"{dataset}: official H5Seurat UMAP by {color}")
        fig.tight_layout()
        fig.savefig(target, dpi=300)
        plt.close(fig)
        rows.append(row(f"Fig_{dataset}_official_h5seurat_umap_by_{color}", target, h5_path.name, "reproduced_from_official_h5seurat"))

    sample_means = mean_by_sample(counts, features, meta["sample"])
    save(sample_means.reset_index(), tables / f"{dataset}_rna_sample_mean_expression.csv")
    top = top_variable(sample_means, min(50, sample_means.shape[0]))
    target = figures / f"Fig_{dataset}_sample_marker_heatmap.png"
    heatmap(sample_means.loc[top], target, f"{dataset}: sample-level RNA expression heatmap")
    rows.append(row(f"Fig_{dataset}_sample_marker_heatmap", target, h5_path.name, "reproduced_from_official_h5seurat"))

    ratio = np.log2((mean_by_sample(cytoplasm, features, meta["sample"]) + 1) / (mean_by_sample(nucleus, features, meta["sample"]) + 1))
    save(ratio.reset_index(), tables / f"{dataset}_cytoplasm_nucleus_log2_ratio.csv")
    top_ratio = top_variable(ratio, min(50, ratio.shape[0]))
    target = figures / f"Fig_{dataset}_cytoplasm_nucleus_ratio_heatmap.png"
    heatmap(ratio.loc[top_ratio], target, f"{dataset}: cytoplasm/nucleus log2 ratio", cmap="vlag")
    rows.append(row(f"Fig_{dataset}_cytoplasm_nucleus_ratio_heatmap", target, h5_path.name, "reproduced_from_official_h5seurat"))


def read_metadata_group(group: h5py.Group) -> pd.DataFrame:
    columns: dict[str, Any] = {}
    for key, item in group.items():
        if isinstance(item, h5py.Dataset):
            columns[key] = decode_array(item)
        elif isinstance(item, h5py.Group) and {"levels", "values"}.issubset(item.keys()):
            levels = decode_array(item["levels"])
            values = np.array(item["values"])
            columns[key] = [levels[int(v) - 1] if int(v) > 0 and int(v) <= len(levels) else "" for v in values]
    return pd.DataFrame(columns)


def decode_array(dataset: h5py.Dataset) -> list[Any]:
    arr = np.array(dataset)
    if arr.dtype.kind in {"S", "O"}:
        return [x.decode("utf-8", errors="ignore") if isinstance(x, bytes) else str(x) for x in arr]
    return arr.tolist()


def mean_by_sample(matrix: np.ndarray, features: list[str], samples: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame(matrix, columns=features)
    df["sample"] = samples.astype(str).values
    means = df.groupby("sample", observed=True).mean(numeric_only=True).T
    return means


def top_variable(matrix: pd.DataFrame, n: int) -> list[str]:
    scores = np.log1p(matrix.clip(lower=0)).var(axis=1).sort_values(ascending=False)
    return scores.head(n).index.tolist()


def heatmap(matrix: pd.DataFrame, target: Path, title: str, cmap: str = "mako") -> None:
    values = matrix.copy().fillna(0)
    if cmap != "vlag":
        values = np.log1p(values.clip(lower=0))
    scaled = values.sub(values.mean(axis=1), axis=0)
    scaled = scaled.div(values.std(axis=1).replace(0, np.nan), axis=0).fillna(0).clip(-2.5, 2.5)
    fig, ax = plt.subplots(figsize=(7, max(5, min(12, 0.13 * len(scaled)))))
    sns.heatmap(scaled, cmap=cmap, center=0, yticklabels=False, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel(f"{len(scaled)} genes")
    fig.tight_layout()
    fig.savefig(target, dpi=300)
    plt.close(fig)


def add_segmentation_label_panels(
    data_dir: Path,
    figures: Path,
    image_previews: Path,
    rows: list[dict[str, Any]],
) -> None:
    try:
        from PIL import Image, ImageDraw
        Image.MAX_IMAGE_PIXELS = None
    except Exception:
        return
    zip_path = data_dir / "2022-03-28-TEMPOmap-images.zip"
    if not zip_path.exists():
        return
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        for panel, suffix in [
            ("cell_boundary_labels", "/2D/cell_bnd.tif"),
            ("dapi_segmentation_labels", "/2D/dapi_label.tiff"),
            ("overlay_segmentation_labels", "/2D/overlay_label.tiff"),
        ]:
            selected = [name for name in names if name.endswith(suffix)][:6]
            thumbs = []
            for name in selected:
                try:
                    with zf.open(name) as handle:
                        image = Image.open(handle)
                        image.load()
                    preview = normalize_label_image(image)
                    preview.thumbnail((360, 300), Image.LANCZOS)
                    canvas = Image.new("RGB", (390, 350), "white")
                    canvas.paste(preview, ((390 - preview.width) // 2, 8))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((10, 318), condition_from_zip_name(name), fill=(20, 20, 20))
                    thumbs.append(canvas)
                    preview.save(image_previews / f"{panel}_{condition_from_zip_name(name)}.png")
                except Exception:
                    continue
            if thumbs:
                target = figures / f"Fig_raw_image_{panel}_montage.png"
                cols = 3
                sheet = Image.new("RGB", (cols * 390, math.ceil(len(thumbs) / cols) * 350), "white")
                for index, thumb in enumerate(thumbs):
                    sheet.paste(thumb, ((index % cols) * 390, (index // cols) * 350))
                sheet.save(target, dpi=(220, 220))
                rows.append(row(f"Fig_raw_image_{panel}_montage", target, zip_path.name, "rerendered_from_official_raw_image_zip"))


def normalize_label_image(image: Any) -> Any:
    from PIL import Image

    arr = np.array(image)
    if arr.ndim == 3:
        arr = arr[..., :3].astype(float)
        lo, hi = np.percentile(arr, [1, 99.7])
        out = np.clip((arr - lo) / max(hi - lo, 1), 0, 1)
        return Image.fromarray((out * 255).astype(np.uint8))
    arr = arr.astype(float)
    if np.nanmax(arr) > 255:
        hue = (arr % 255) / 255.0
        sat = (arr > 0).astype(float) * 0.85
        val = (arr > 0).astype(float) * 0.95
        rgb = hsv_to_rgb(np.dstack([hue, sat, val]))
        return Image.fromarray((rgb * 255).astype(np.uint8))
    lo, hi = np.percentile(arr, [1, 99.7])
    out = np.clip((arr - lo) / max(hi - lo, 1), 0, 1)
    return Image.fromarray((np.dstack([out, out, out]) * 255).astype(np.uint8))


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    i = np.floor(h * 6).astype(int)
    f = h * 6 - i
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)
    i = i % 6
    conditions = [
        np.stack([v, t, p], axis=-1),
        np.stack([q, v, p], axis=-1),
        np.stack([p, v, t], axis=-1),
        np.stack([p, q, v], axis=-1),
        np.stack([t, p, v], axis=-1),
        np.stack([v, p, q], axis=-1),
    ]
    out = np.zeros(hsv.shape)
    for idx, value in enumerate(conditions):
        out[i == idx] = value[i == idx]
    return out


def condition_from_zip_name(name: str) -> str:
    parts = name.split("/")
    return parts[1] if len(parts) > 2 else "condition"


def scatter(df: pd.DataFrame, x: str, y: str, color: str, ax: Any) -> None:
    categories = sorted(df[color].astype(str).unique())
    palette = dict(zip(categories, sns.color_palette("tab10", max(3, len(categories)))))
    for category in categories:
        sub = df[df[color].astype(str) == category]
        ax.scatter(sub[x], sub[y], s=4, alpha=0.68, linewidths=0, label=category, color=palette[category])
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.legend(markerscale=4, fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")


def append_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False, encoding="utf-8-sig")


def update_summary(path: Path, added: int) -> None:
    if not path.exists():
        return
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["extended_at"] = datetime.now().isoformat(timespec="seconds")
    summary["additional_panels_added"] = int(summary.get("additional_panels_added", 0)) + added
    summary["figures_created"] = int(summary.get("figures_created", 0)) + added
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def rebuild_contact_sheet(figures: Path, target: Path) -> None:
    from PIL import Image, ImageDraw

    images = sorted(figures.glob("*.png"))[:32]
    cols = 4
    cell_w, cell_h = 360, 300
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h + 70), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 20), "TEMPOmap official-data reproduction contact sheet", fill=(15, 15, 15))
    draw.text((20, 42), "Extended with official H5Seurat UMAPs and raw segmentation label panels.", fill=(80, 80, 80))
    for idx, path in enumerate(images):
        image = Image.open(path).convert("RGB")
        image.thumbnail((cell_w - 24, cell_h - 58), Image.LANCZOS)
        x = (idx % cols) * cell_w + 12
        y = (idx // cols) * cell_h + 70
        sheet.paste(image, (x, y))
        draw.text((x, y + image.height + 4), path.name[:42], fill=(20, 20, 20))
    sheet.save(target, dpi=(180, 180))


def rebuild_zip(output_dir: Path) -> None:
    zip_path = output_dir.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in output_dir.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(output_dir.parent))


def row(figure_id: str, target: Path, source: str, status: str) -> dict[str, Any]:
    return {
        "figure_id": figure_id,
        "output_file": str(target),
        "source": source,
        "status": status,
        "interpretation": "Additional TEMPOmap reproduction panel generated from official downloaded data.",
    }


def save(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
