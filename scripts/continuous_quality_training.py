from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from scrna_studio.config import SETTINGS
from scrna_studio.quality_memory import (
    PARAMETER_POLICY_PATH,
    QUALITY_MEMORY_PATH,
    append_quality_history,
    load_parameter_policy,
    read_json,
    save_parameter_policy,
    write_quality_status,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuously learn analysis-quality policies from completed Agent outputs.")
    parser.add_argument("--hours", type=float, default=8760.0)
    parser.add_argument("--sleep-seconds", type=float, default=60.0)
    args = parser.parse_args()

    start = datetime.now()
    end = start + timedelta(hours=args.hours)
    cycle = 0
    write_status(start, end, cycle, "quality training started", {})
    while datetime.now() < end:
        cycle += 1
        memory = build_quality_memory()
        policy = update_parameter_policy(memory)
        QUALITY_MEMORY_PATH.write_text(json.dumps(memory, ensure_ascii=False, indent=2), encoding="utf-8")
        save_parameter_policy(policy)
        append_quality_history(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "cycle": cycle,
                "completed_runs": len(memory.get("completed_runs", [])),
                "refined_runs": len(memory.get("refined_runs", [])),
                "policy_path": str(PARAMETER_POLICY_PATH),
                "best_scrna_resolution": memory.get("best_scrna_resolution", ""),
                "message": "learned QC, clustering, marker and annotation policy from real outputs",
            }
        )
        write_status(start, end, cycle, "quality training running", memory)
        time.sleep(max(10.0, args.sleep_seconds))

    final = {
        "running": False,
        "message": "quality training reached target end; watchdog should restart it",
        "started_at": start.isoformat(timespec="seconds"),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "cycle": cycle,
        "policy_path": str(PARAMETER_POLICY_PATH),
    }
    write_quality_status(final)


def write_status(start: datetime, end: datetime, cycle: int, message: str, memory: dict[str, Any]) -> None:
    write_quality_status(
        {
            "running": True,
            "message": message,
            "started_at": start.isoformat(timespec="seconds"),
            "target_end_at": end.isoformat(timespec="seconds"),
            "cycle": cycle,
            "completed_runs": len(memory.get("completed_runs", [])),
            "refined_runs": len(memory.get("refined_runs", [])),
            "best_scrna_resolution": memory.get("best_scrna_resolution"),
            "policy_path": str(PARAMETER_POLICY_PATH),
            "memory_path": str(QUALITY_MEMORY_PATH),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
    )


def build_quality_memory() -> dict[str, Any]:
    run_artifacts = list((SETTINGS.data_dir / "runs").glob("*/artifacts"))
    completed_runs = [summarize_run_artifacts(path) for path in run_artifacts if (path / "summary.json").exists()]
    completed_runs = [run for run in completed_runs if run]

    desktop_roots = [Path.home() / "Desktop", Path("C:/Users/14090/Desktop")]
    desktop_refined = sorted({path for root in desktop_roots for path in root.glob("Tumor_refined_preprocessing_*")})
    refined_runs = [summarize_refined_preprocessing(path) for path in desktop_refined if path.is_dir()]
    refined_runs = [run for run in refined_runs if run]

    desktop_downstream = sorted({path for root in desktop_roots for path in root.glob("Tumor_refined_downstream_results_*")})
    downstream_runs = [summarize_downstream(path) for path in desktop_downstream if path.is_dir()]
    downstream_runs = [run for run in downstream_runs if run]

    desktop_reference_calibrations = sorted({path for root in desktop_roots for path in root.glob("Tumor_reference_calibration_*")})
    reference_calibrations = [summarize_reference_calibration(path) for path in desktop_reference_calibrations if path.is_dir()]
    reference_calibrations = [run for run in reference_calibrations if run]

    best_resolution = infer_best_resolution(refined_runs, downstream_runs)
    return {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "completed_runs": completed_runs[-80:],
        "refined_runs": refined_runs[-20:],
        "downstream_runs": downstream_runs[-20:],
        "reference_calibrations": reference_calibrations[-20:],
        "best_scrna_resolution": best_resolution,
        "learned_rules": [
            "legacy loose scRNA defaults are rejected and must not be reused",
            "strictness is not the same as monotonically increasing HVGs, PCs, neighbors or Leiden resolution",
            "without a reference answer, tumor scRNA should use strict QC, multiresolution scans and marker review",
            "with a human reference UMAP or barcode-level labels, reference-calibrated topology and cluster granularity override the generic strictness ratchet",
            "Scrublet doublet detection should be preferred whenever available",
            "cell-cycle should be scored but not automatically regressed out in tumor samples",
            "automatic annotations must keep top markers, public database candidates and manual-review priority",
        ],
    }


def summarize_run_artifacts(artifacts_dir: Path) -> dict[str, Any]:
    summary = read_json(artifacts_dir / "summary.json")
    if not summary:
        return {}
    return {
        "run_id": artifacts_dir.parent.name,
        "analysis_type": summary.get("analysis_type"),
        "input_format": summary.get("input_format"),
        "filtered_cells": summary.get("filtered_cells"),
        "filtered_genes": summary.get("filtered_genes"),
        "highly_variable_genes": summary.get("highly_variable_genes"),
        "clusters_detected": summary.get("clusters_detected"),
        "median_mt_percent": summary.get("median_mt_percent"),
        "cell2location_mode": (summary.get("cell2location") or {}).get("mode"),
        "has_literature_interpretation": bool((artifacts_dir / "literature_interpretation.md").exists()),
    }


def summarize_refined_preprocessing(path: Path) -> dict[str, Any]:
    summary = read_json(path / "preprocessing_summary.json")
    if not summary:
        return {}
    learned_policy = summary.get("learned_agent_policy") or {}
    if learned_policy.get("reference_calibrated"):
        best_resolution = str(summary.get("chosen_marker_resolution", "")).replace("leiden_r", "").replace("p", ".")
    else:
        best_resolution = ""
    resolution_summary = read_csv_safely(path / "resolution_summary.csv")
    if not best_resolution and not resolution_summary.empty:
        filtered = resolution_summary[
            (resolution_summary["n_clusters"].astype(float) >= 10)
            & (resolution_summary["n_clusters"].astype(float) <= 18)
            & (resolution_summary["clusters_below_30_cells"].astype(float) == 0)
        ]
        if not filtered.empty:
            best_resolution = str(filtered.iloc[(filtered["n_clusters"].astype(float) - 15).abs().argmin()]["resolution"])
    return {
        "path": str(path),
        "n_cells_raw": summary.get("n_cells_raw"),
        "n_cells_final": summary.get("n_cells_final"),
        "n_doublets": summary.get("n_doublets"),
        "n_hvg_refined": summary.get("n_hvg_refined"),
        "thresholds": summary.get("thresholds", {}),
        "scrublet": summary.get("scrublet", {}),
        "best_resolution": best_resolution or summary.get("chosen_marker_resolution", ""),
    }


def summarize_downstream(path: Path) -> dict[str, Any]:
    summary = read_json(path / "downstream_summary.json")
    table = read_csv_safely(path / "cluster_annotation_suggestions.csv")
    labels = []
    if not table.empty and "final_label_suggestion" in table:
        labels = table["final_label_suggestion"].dropna().astype(str).tolist()
    return {
        "path": str(path),
        "cluster_key": summary.get("cluster_key"),
        "n_clusters": summary.get("n_clusters"),
        "labels": labels,
        "manual_review_high": int((table.get("manual_review_priority", pd.Series(dtype=str)) == "高").sum()) if not table.empty else 0,
    }


def summarize_reference_calibration(path: Path) -> dict[str, Any]:
    summary = read_json(path / "calibration_summary.json")
    visual = read_json(path / "visual_rescore_summary.json")
    best = visual.get("best_visual_candidate") or summary.get("best") or {}
    if not best:
        return {}
    return {
        "path": str(path),
        "target_cluster_count": summary.get("target_cluster_count"),
        "name": best.get("name"),
        "resolution": best.get("resolution"),
        "n_clusters": best.get("n_clusters"),
        "n_cells": best.get("n_cells"),
        "visual_score": best.get("visual_score"),
        "combined_reference_score": best.get("combined_reference_score") or best.get("score"),
    }


def read_csv_safely(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def infer_best_resolution(refined_runs: list[dict[str, Any]], downstream_runs: list[dict[str, Any]]) -> str:
    for run in reversed(downstream_runs):
        if run.get("cluster_key"):
            return str(run["cluster_key"]).replace("leiden_r", "").replace("p", ".")
    for run in reversed(refined_runs):
        if run.get("best_resolution"):
            return str(run["best_resolution"])
    return "1.0"


def update_parameter_policy(memory: dict[str, Any]) -> dict[str, Any]:
    policy = load_parameter_policy()
    strictness = policy.setdefault("strictness", {})
    max_level = int(strictness.get("max_level") or 6)
    current_level = int(strictness.get("current_level") or 1)
    # The user rejected the old loose settings; immediately ratchet to at least
    # level 3, then never decrease. Higher levels remain available for later
    # quality-training cycles or manual rejection events.
    strictness["current_level"] = min(max_level, max(3, current_level))
    strictness["ratchet_only"] = True
    refined = memory.get("refined_runs") or []
    latest_refined = refined[-1] if refined else {}
    thresholds = latest_refined.get("thresholds") or {}
    best_resolution = memory.get("best_scrna_resolution") or "1.0"
    try:
        resolution = float(best_resolution)
    except (TypeError, ValueError):
        resolution = 1.0

    learned_min_genes = int(thresholds.get("min_genes") or 300)
    learned_hvg = int(latest_refined.get("n_hvg_refined") or 3000)
    floor = strictness_floor(strictness)
    learned = {
        "min_genes": max(int(floor.get("min_genes", 300)), learned_min_genes),
        "min_cells": 3,
        "n_top_genes": max(int(floor.get("n_top_genes", 3000)), min(5500, max(3000, learned_hvg))),
        "n_neighbors": max(int(floor.get("n_neighbors", 20)), 24),
        "n_pcs": max(int(floor.get("n_pcs", 40)), 45),
        "leiden_resolution": max(float(floor.get("leiden_resolution", 1.0)), min(1.6, max(1.0, resolution))),
        "reason": "strict ratchet policy: rejected loose params, continuously learned from refined QC, doublet removal, multiresolution clustering and marker review",
    }
    policy.setdefault("scrna", {})
    policy["scrna"]["default"] = {
        **learned,
        "reason": "strict default; legacy loose scRNA defaults are rejected",
    }
    policy["scrna"]["large_gene_by_cell_matrix"] = learned
    policy["scrna"]["tumor_context"] = {
        **learned,
        "reason": "tumor-context policy learned from Tumor3 refined preprocessing and downstream annotation",
    }
    policy.setdefault("quality_rules", {})
    policy["quality_rules"].update(
        {
            "prefer_scrublet_if_available": True,
            "prefer_multiresolution_scan": True,
            "prefer_marker_database_plus_signature_review": True,
            "prefer_manual_review_priority_table": True,
            "abandon_rejected_parameters": True,
            "never_decrease_strictness": True,
            "prefer_reference_calibrated_clustering_when_available": True,
            "strictness_is_not_monotonic_resolution": True,
        }
    )
    rejected = policy.setdefault("rejected_parameter_sets", [])
    if not any(item.get("name") == "legacy_loose_scrna_default" for item in rejected if isinstance(item, dict)):
        rejected.append(
            {
                "name": "legacy_loose_scrna_default",
                "params": {"min_genes": 200, "n_top_genes": 2400, "n_neighbors": 15, "n_pcs": 30, "leiden_resolution": 0.8},
                "reason": "用户明确认为旧结果不合格；禁止作为默认策略。",
                "rejected_at": datetime.now().date().isoformat(),
            }
        )
    return policy


def strictness_floor(strictness: dict[str, Any]) -> dict[str, Any]:
    current_level = int(strictness.get("current_level") or 1)
    ladder = strictness.get("strictness_ladder") or []
    minimum = strictness.get("minimum_accepted") or {}
    floor = dict(minimum)
    for row in ladder:
        if int(row.get("level", -1)) == current_level:
            floor.update({key: value for key, value in row.items() if key != "level"})
            break
    return floor


if __name__ == "__main__":
    main()
