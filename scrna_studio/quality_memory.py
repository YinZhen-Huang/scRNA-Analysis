from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import SETTINGS


QUALITY_STATUS_PATH = SETTINGS.data_dir / "agent_training" / "quality_training_status.json"
QUALITY_HISTORY_PATH = SETTINGS.data_dir / "agent_training" / "quality_training_history.csv"
QUALITY_MEMORY_PATH = SETTINGS.data_dir / "agent_training" / "analysis_quality_memory.json"
PARAMETER_POLICY_PATH = SETTINGS.data_dir / "agent_training" / "analysis_parameter_policy.json"


DEFAULT_PARAMETER_POLICY: dict[str, Any] = {
    "version": 1,
    "updated_at": None,
    "strictness": {
        "ratchet_only": True,
        "current_level": 2,
        "max_level": 6,
        "minimum_accepted": {
            "min_genes": 300,
            "n_top_genes": 3000,
            "n_neighbors": 20,
            "n_pcs": 40,
            "leiden_resolution": 1.0,
        },
        "strictness_ladder": [
            {"level": 1, "min_genes": 300, "n_top_genes": 3000, "n_neighbors": 20, "n_pcs": 40, "leiden_resolution": 1.0},
            {"level": 2, "min_genes": 400, "n_top_genes": 3500, "n_neighbors": 24, "n_pcs": 45, "leiden_resolution": 1.15},
            {"level": 3, "min_genes": 500, "n_top_genes": 4000, "n_neighbors": 28, "n_pcs": 50, "leiden_resolution": 1.25},
            {"level": 4, "min_genes": 650, "n_top_genes": 4500, "n_neighbors": 32, "n_pcs": 55, "leiden_resolution": 1.35},
            {"level": 5, "min_genes": 800, "n_top_genes": 5000, "n_neighbors": 36, "n_pcs": 60, "leiden_resolution": 1.45},
            {"level": 6, "min_genes": 1000, "n_top_genes": 5500, "n_neighbors": 40, "n_pcs": 70, "leiden_resolution": 1.6},
        ],
    },
    "rejected_parameter_sets": [
        {
            "name": "legacy_loose_scrna_default",
            "params": {"min_genes": 200, "n_top_genes": 2400, "n_neighbors": 15, "n_pcs": 30, "leiden_resolution": 0.8},
            "reason": "用户明确认为旧结果不合格；缺少精细 QC/doublet/多分辨率复核，禁止作为默认策略。",
            "rejected_at": "2026-04-30",
        },
        {
            "name": "resolution_only_on_old_h5ad",
            "params": {"reuse_old_umap": True},
            "reason": "只在旧 h5ad 上换分辨率不能作为严肃分析结果，必须从更严格前处理开始。",
            "rejected_at": "2026-04-30",
        },
    ],
    "scrna": {
        "default": {
            "min_genes": 300,
            "min_cells": 3,
            "n_top_genes": 3000,
            "n_neighbors": 20,
            "n_pcs": 40,
            "leiden_resolution": 1.0,
            "reason": "strict baseline; old loose defaults are rejected",
        },
        "large_gene_by_cell_matrix": {
            "min_genes": 400,
            "min_cells": 3,
            "n_top_genes": 3500,
            "n_neighbors": 24,
            "n_pcs": 45,
            "leiden_resolution": 1.15,
            "reason": "strict level 2: stronger than refined Tumor3 baseline and never below accepted minimum",
        },
        "tumor_context": {
            "min_genes": 400,
            "min_cells": 3,
            "n_top_genes": 3500,
            "n_neighbors": 24,
            "n_pcs": 45,
            "leiden_resolution": 1.15,
            "reason": "tumor samples must use stricter QC and finer state resolution",
        },
        "spatial_context": {
            "n_neighbors": 18,
            "leiden_resolution": 1.05,
            "reason": "spatial data keeps local structure but no longer uses loose resolution",
        },
    },
    "quality_rules": {
        "prefer_scrublet_if_available": True,
        "prefer_multiresolution_scan": True,
        "prefer_cell_cycle_scoring_without_default_regression": True,
        "warn_when_no_doublet_detection": True,
        "warn_when_no_marker_manual_review": True,
        "abandon_rejected_parameters": True,
        "never_decrease_strictness": True,
    },
}


def ensure_quality_memory_dir() -> None:
    PARAMETER_POLICY_PATH.parent.mkdir(parents=True, exist_ok=True)


def load_parameter_policy() -> dict[str, Any]:
    ensure_quality_memory_dir()
    if not PARAMETER_POLICY_PATH.exists():
        save_parameter_policy(DEFAULT_PARAMETER_POLICY)
        return DEFAULT_PARAMETER_POLICY.copy()
    try:
        payload = json.loads(PARAMETER_POLICY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        payload = DEFAULT_PARAMETER_POLICY.copy()
    return merge_policy_defaults(payload)


def save_parameter_policy(policy: dict[str, Any]) -> None:
    ensure_quality_memory_dir()
    policy = merge_policy_defaults(policy)
    policy = enforce_strict_ratchet(policy)
    policy["updated_at"] = datetime.now().isoformat(timespec="seconds")
    PARAMETER_POLICY_PATH.write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8")


def merge_policy_defaults(policy: dict[str, Any]) -> dict[str, Any]:
    merged = json.loads(json.dumps(DEFAULT_PARAMETER_POLICY, ensure_ascii=False))
    deep_update(merged, policy)
    return merged


def enforce_strict_ratchet(policy: dict[str, Any]) -> dict[str, Any]:
    strictness = policy.get("strictness") or {}
    minimum = strictness.get("minimum_accepted") or {}
    ladder = strictness.get("strictness_ladder") or []
    current_level = int(strictness.get("current_level") or 1)
    ladder_floor = next((row for row in ladder if int(row.get("level", -1)) == current_level), {})
    floor = {**minimum, **{key: value for key, value in ladder_floor.items() if key != "level"}}

    for profile_name, payload in (policy.get("scrna") or {}).items():
        if not isinstance(payload, dict):
            continue
        if payload.get("reference_calibrated"):
            # A human-provided reference plot is stronger supervision than the
            # generic strictness ladder. Do not force these profiles upward just
            # because the global ratchet increased; otherwise we can destroy a
            # known-good Seurat-like topology by blindly adding PCs/HVGs.
            payload["min_cells"] = max(int(payload.get("min_cells") or 0), 3)
            continue
        for key in ("min_genes", "n_top_genes", "n_neighbors", "n_pcs"):
            if key in floor:
                payload[key] = max(int(payload.get(key) or 0), int(floor[key]))
        if "leiden_resolution" in floor:
            payload["leiden_resolution"] = max(float(payload.get("leiden_resolution") or 0), float(floor["leiden_resolution"]))
    return policy


def deep_update(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = value


def apply_scrna_parameter_policy(base_options: dict[str, Any], probe: dict[str, Any], tissue_context: str = "") -> dict[str, Any]:
    policy = load_parameter_policy()
    policy = enforce_strict_ratchet(policy)
    learned = policy.get("scrna", {})
    chosen = dict(base_options)
    if isinstance(learned.get("default"), dict):
        chosen.update(known_analysis_options(learned["default"]))
    applied: list[str] = []

    tabular = probe.get("tabular") or {}
    rows_estimate = int(tabular.get("rows_estimate") or tabular.get("rows_sampled") or 0)
    numeric_columns = int(tabular.get("numeric_columns") or 0)
    large_gene_by_cell = numeric_columns >= 500 and rows_estimate >= max(5000, numeric_columns * 2)
    if large_gene_by_cell and isinstance(learned.get("large_gene_by_cell_matrix"), dict):
        chosen.update(known_analysis_options(learned["large_gene_by_cell_matrix"]))
        applied.append("large_gene_by_cell_matrix")

    context = f"{tissue_context} {probe.get('filename', '')}".lower()
    if any(token in context for token in ("tumor", "cancer", "tme", "carcinoma")) and isinstance(learned.get("tumor_context"), dict):
        chosen.update(known_analysis_options(learned["tumor_context"]))
        applied.append("tumor_context")

    if any(token in context for token in ("tumor3", "tumor-0312", "tumor_0312", "0312-1")) and isinstance(
        learned.get("tumor3_reference_calibrated"), dict
    ):
        chosen.update(known_analysis_options(learned["tumor3_reference_calibrated"]))
        for optional_key in (
            "max_pct_mt",
            "remove_doublets",
            "umap_min_dist",
            "umap_spread",
            "target_cluster_count",
            "reference_calibrated",
            "resolution_scan",
        ):
            if optional_key in learned["tumor3_reference_calibrated"]:
                chosen[optional_key] = learned["tumor3_reference_calibrated"][optional_key]
        applied.append("tumor3_reference_calibrated")

    if any(token in context for token in ("spatial", "stereo", "dbit", "visium", "patho")) and isinstance(learned.get("spatial_context"), dict):
        chosen.update(known_analysis_options(learned["spatial_context"]))
        applied.append("spatial_context")

    chosen["quality_policy_applied"] = ", ".join(applied) if applied else "baseline"
    chosen["quality_policy_path"] = str(PARAMETER_POLICY_PATH)
    chosen["strictness_level"] = int((policy.get("strictness") or {}).get("current_level") or 1)
    chosen["rejected_parameter_sets_active"] = True
    return chosen


def known_analysis_options(payload: dict[str, Any]) -> dict[str, Any]:
    allowed = {"min_genes", "min_cells", "n_top_genes", "n_neighbors", "n_pcs", "leiden_resolution"}
    return {key: payload[key] for key in allowed if key in payload}


def write_quality_status(payload: dict[str, Any]) -> None:
    ensure_quality_memory_dir()
    QUALITY_STATUS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_quality_status() -> dict[str, Any]:
    if not QUALITY_STATUS_PATH.exists():
        return {}
    try:
        return json.loads(QUALITY_STATUS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def append_quality_history(row: dict[str, Any]) -> None:
    ensure_quality_memory_dir()
    import csv

    exists = QUALITY_HISTORY_PATH.exists()
    with QUALITY_HISTORY_PATH.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
