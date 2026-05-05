"""Re-score calibration UMAP candidates by visual similarity to a reference image.

The first calibration pass optimizes numeric proxies. This pass directly
extracts colored point clouds from the human reference UMAP and candidate UMAP
PNGs, then ranks candidates by shape similarity. UMAP axes can be flipped or
swapped without changing biology, so the comparison allows those transforms.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scrna_studio.quality_memory import load_parameter_policy, save_parameter_policy


def extract_point_cloud(image_path: Path, *, reference: bool) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    hsv = mcolors.rgb_to_hsv(arr)
    mask = (hsv[..., 1] > 0.35) & (hsv[..., 2] > 0.25)
    yy, xx = np.mgrid[:h, :w]
    if reference:
        mask &= yy > int(h * 0.16)
        mask &= xx < int(w * 0.98)
    else:
        mask &= yy > int(h * 0.16)
        mask &= xx < int(w * 0.80)
        mask &= xx > int(w * 0.04)
    coords = np.column_stack([xx[mask].astype(float), -yy[mask].astype(float)])
    if coords.shape[0] < 100:
        raise ValueError(f"Too few colored points extracted from {image_path}")
    return normalize_cloud(coords)


def normalize_cloud(coords: np.ndarray) -> np.ndarray:
    lo = np.nanquantile(coords, 0.01, axis=0)
    hi = np.nanquantile(coords, 0.99, axis=0)
    center = (lo + hi) / 2
    scale = np.max(hi - lo)
    if not np.isfinite(scale) or scale <= 0:
        scale = np.std(coords) or 1.0
    return (coords - center) / scale


def downsample(coords: np.ndarray, n: int, seed: int) -> np.ndarray:
    if coords.shape[0] <= n:
        return coords
    rng = np.random.default_rng(seed)
    idx = rng.choice(coords.shape[0], size=n, replace=False)
    return coords[idx]


def transforms(coords: np.ndarray) -> list[np.ndarray]:
    x = coords[:, 0]
    y = coords[:, 1]
    variants = [
        np.column_stack([x, y]),
        np.column_stack([-x, y]),
        np.column_stack([x, -y]),
        np.column_stack([-x, -y]),
        np.column_stack([y, x]),
        np.column_stack([-y, x]),
        np.column_stack([y, -x]),
        np.column_stack([-y, -x]),
    ]
    return [normalize_cloud(item) for item in variants]


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    tree_b = cKDTree(b)
    tree_a = cKDTree(a)
    dist_ab = tree_b.query(a, k=1)[0]
    dist_ba = tree_a.query(b, k=1)[0]
    return float(np.mean(dist_ab) + np.mean(dist_ba))


def best_visual_distance(reference_cloud: np.ndarray, candidate_cloud: np.ndarray) -> tuple[float, int]:
    best = (float("inf"), -1)
    for index, variant in enumerate(transforms(candidate_cloud)):
        dist = chamfer(variant, reference_cloud)
        if dist < best[0]:
            best = (dist, index)
    return best


def update_policy_from_row(row: pd.Series, calibration_dir: Path, reference_image: Path) -> None:
    policy = load_parameter_policy()
    profile = {
        "reference_calibrated": True,
        "reference_name": "Tumor-0312-1 human standard UMAP visual-rescored",
        "reference_image": str(reference_image),
        "calibration_output_dir": str(calibration_dir),
        "visual_rescore": True,
        "visual_distance": float(row["visual_distance"]),
        "visual_score": float(row["visual_score"]),
        "combined_reference_score": float(row["combined_reference_score"]),
        "target_cluster_count": 9,
        "min_genes": int(float(row["min_genes"])),
        "min_cells": 3,
        "max_pct_mt": float(row["max_pct_mt"]),
        "remove_doublets": False,
        "n_top_genes": int(float(row["n_top_genes"])),
        "n_neighbors": int(float(row["n_neighbors"])),
        "n_pcs": int(float(row["n_pcs"])),
        "leiden_resolution": float(row["resolution"]),
        "umap_min_dist": float(row["umap_min_dist"]),
        "umap_spread": 1.0,
        "resolution_scan": [0.4, 0.5, 0.6, 0.8, 1.0, 1.2],
        "reason": "visual reference UMAP point-cloud similarity overrides blind strictness and proxy-only scoring",
    }
    policy.setdefault("scrna", {})["tumor3_reference_calibrated"] = profile
    policy.setdefault("quality_rules", {}).update(
        {
            "prefer_reference_calibrated_clustering_when_available": True,
            "strictness_is_not_monotonic_resolution": True,
            "optimize_cluster_topology_against_reference_when_available": True,
            "use_visual_reference_rescoring_for_tumor3": True,
        }
    )
    save_parameter_policy(policy)


def run(calibration_dir: Path, reference_image: Path, update_policy: bool) -> Path:
    scores_path = calibration_dir / "candidate_scores.csv"
    scores = pd.read_csv(scores_path)
    reference_cloud = downsample(extract_point_cloud(reference_image, reference=True), 2500, 0)

    rows: list[dict[str, Any]] = []
    for _, row in scores.iterrows():
        plot_path = Path(str(row["plot_path"]))
        cloud = downsample(extract_point_cloud(plot_path, reference=False), 2500, 1)
        visual_distance, transform_index = best_visual_distance(reference_cloud, cloud)
        visual_score = 1.0 / (1.0 + visual_distance)
        cluster_score = float(row.get("cluster_count_score", 0.0))
        preserve_score = float(row.get("preserve_score", 0.0))
        combined = 0.62 * visual_score + 0.26 * cluster_score + 0.12 * preserve_score
        payload = row.to_dict()
        payload.update(
            {
                "visual_distance": round(float(visual_distance), 6),
                "visual_score": round(float(visual_score), 6),
                "best_transform_index": transform_index,
                "combined_reference_score": round(float(combined), 6),
            }
        )
        rows.append(payload)

    visual_scores = pd.DataFrame(rows).sort_values("combined_reference_score", ascending=False)
    output_path = calibration_dir / "visual_candidate_scores.csv"
    visual_scores.to_csv(output_path, index=False)
    best = visual_scores.iloc[0]
    best_plot = Path(str(best["plot_path"]))
    shutil.copy2(best_plot, calibration_dir / "best_visual_reference_umap.png")
    if update_policy:
        update_policy_from_row(best, calibration_dir, reference_image)

    summary = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "reference_image": str(reference_image),
        "best_visual_candidate": best.to_dict(),
        "note": "Visual scoring extracts colored point clouds from plots and allows UMAP axis flips/swaps.",
    }
    (calibration_dir / "visual_rescore_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    top = visual_scores.head(9)
    fig, axes = plt.subplots(3, 3, figsize=(15, 15), dpi=150)
    axes = axes.reshape(-1)
    for ax, (_, candidate) in zip(axes, top.iterrows()):
        img = Image.open(str(candidate["plot_path"]))
        ax.imshow(img)
        ax.set_title(f"visual={candidate['visual_score']:.3f}, combined={candidate['combined_reference_score']:.3f}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Visual reference re-scored candidates", fontsize=16, weight="bold")
    fig.tight_layout()
    fig.savefig(calibration_dir / "visual_top_candidate_grid.png", bbox_inches="tight")
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-score Tumor3 calibration candidates by reference image similarity.")
    parser.add_argument("--calibration-dir", required=True, type=Path)
    parser.add_argument("--reference-image", required=True, type=Path)
    parser.add_argument("--update-policy", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(run(args.calibration_dir, args.reference_image, args.update_policy))
