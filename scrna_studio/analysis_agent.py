from __future__ import annotations

import json
import re
import traceback
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .agent_learning import MODEL_PATH, feature_names, vectorize_probe
from .analysis import AnalysisOptions, _run_analysis
from .desktop_export import attach_desktop_bundle
from .imaging import ImagingOptions, _run_imaging
from .jobs import JobStore, utc_now
from .literature_explainer import attach_literature_interpretation
from .nature_skills_bridge import attach_nature_figure_guidance
from .proteomics import ProteomicsOptions, _run_proteomics
from .quality_memory import apply_scrna_parameter_policy


SCRNA_SUFFIXES = {".h5ad", ".h5", ".loom"}
TABULAR_SUFFIXES = {".csv", ".tsv", ".txt"}
PROTEOMICS_SUFFIXES = {".xlsx"}
IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
ZIP_SUFFIXES = {".zip"}

PUBLICATION_FIGURE_MODULES = {
    "scrna": "nature-skills/nature-figure 论文级绘图规则：UMAP、marker 图、热图、空间图像拼版优先导出可编辑 SVG 和 300 dpi PNG。",
    "proteomics": "nature-skills/nature-figure 论文级绘图规则：PCA、热图、火山图、趋势图与图注结构检查。",
    "imaging": "nature-skills/nature-figure 论文级绘图规则：图像 montage、比例尺、panel letter 和期刊级导出规范。",
}


@dataclass(frozen=True)
class AgentOptions:
    user_goal: str = ""
    species: str = "auto"
    tissue_context: str = ""
    channel_names: str = "DAPI,CD3,CD68,EPCAM"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_agent_job(
    job_store: JobStore,
    job_id: str,
    primary_path: Path,
    support_path: Path | None,
    options: AgentOptions,
) -> None:
    try:
        job_store.update_job(
            job_id,
            status="running",
            progress=5,
            message="Agent 正在侦察文件类型、数据结构和可用元数据。",
        )
        summary, artifacts = _run_agent(job_store, job_id, primary_path, support_path, options)
        job_store.update_job(
            job_id,
            status="completed",
            progress=100,
            message="Agent 分析已完成。",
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
            message="Agent 分析失败。",
            completed_at=utc_now(),
            error={"message": str(exc), "traceback": traceback.format_exc()},
        )


def _run_agent(
    job_store: JobStore,
    job_id: str,
    primary_path: Path,
    support_path: Path | None,
    options: AgentOptions,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    artifacts_dir = job_store.artifacts_dir(job_id)
    decision = decide_analysis_strategy(primary_path, support_path, options)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "agent_decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    (artifacts_dir / "agent_plan.md").write_text(render_agent_plan(decision), encoding="utf-8")

    job_store.update_job(
        job_id,
        progress=12,
        message=f"Agent 判断本次应运行：{decision['analysis_label']}。理由：{decision['reason']}",
    )

    if decision["analysis_type"] == "imaging":
        image_options = ImagingOptions(
            channel_names=decision["options"].get("channel_names", options.channel_names or "DAPI,CD3,CD68,EPCAM"),
            segmentation_channel=int(decision["options"].get("segmentation_channel", 0)),
            marker_threshold_percentile=float(decision["options"].get("marker_threshold_percentile", 75.0)),
            min_object_area=int(decision["options"].get("min_object_area", 80)),
            n_clusters=int(decision["options"].get("n_clusters", 4)),
        )
        summary, artifacts = _run_imaging(job_store, job_id, primary_path, image_options)
    elif decision["analysis_type"] == "proteomics":
        protein_options = ProteomicsOptions(
            matrix_orientation=decision["options"].get("matrix_orientation", "proteins_by_rows"),
            log_transform=decision["options"].get("log_transform", "auto"),
            min_valid_fraction=float(decision["options"].get("min_valid_fraction", 0.5)),
            top_variable_proteins=int(decision["options"].get("top_variable_proteins", 50)),
            group_column=decision["options"].get("group_column", "group"),
        )
        summary, artifacts = _run_proteomics(job_store, job_id, primary_path, support_path, protein_options)
    else:
        rna_options = AnalysisOptions(
            analysis_mode=decision["options"].get("analysis_mode", "auto"),
            csv_orientation=decision["options"].get("csv_orientation", "cells_by_rows"),
            species=options.species or "auto",
            tissue_context=options.tissue_context or decision["options"].get("tissue_context", ""),
            celltypist_model=decision["options"].get("celltypist_model", "auto"),
            tempo_condition_column=decision["options"].get("tempo_condition_column", "auto"),
            tempo_cell_cycle_column=decision["options"].get("tempo_cell_cycle_column", "auto"),
            tempo_perturbation_column=decision["options"].get("tempo_perturbation_column", "auto"),
            tempo_spatial_key=decision["options"].get("tempo_spatial_key", "auto"),
            min_genes=int(decision["options"].get("min_genes", 200)),
            min_cells=int(decision["options"].get("min_cells", 3)),
            max_pct_mt=float(decision["options"].get("max_pct_mt", 20.0)),
            n_top_genes=int(decision["options"].get("n_top_genes", 2000)),
            n_neighbors=int(decision["options"].get("n_neighbors", 15)),
            n_pcs=int(decision["options"].get("n_pcs", 30)),
            leiden_resolution=float(decision["options"].get("leiden_resolution", 0.6)),
            umap_min_dist=float(decision["options"].get("umap_min_dist", 0.5)),
            umap_spread=float(decision["options"].get("umap_spread", 1.0)),
        )
        summary, artifacts = _run_analysis(job_store, job_id, primary_path, rna_options)

    summary["agent"] = decision
    summary["agent_mode"] = True
    artifacts = [
        artifact("Agent 判断记录", "agent_decision.json", "download", "Agent 对文件类型、分析路线、参数策略和调用模块的判断。"),
        artifact("Agent 分析计划", "agent_plan.md", "download", "本次自动分析的路线说明，可用于复核或写方法学草稿。"),
        *artifacts,
    ]
    (artifacts_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary, artifacts = attach_literature_interpretation(job_store, job_id, summary, artifacts)
    summary, artifacts = attach_nature_figure_guidance(job_store, job_id, summary, artifacts)
    summary, artifacts = attach_desktop_bundle(job_store, job_id, summary, artifacts)
    return summary, artifacts


def decide_analysis_strategy(primary_path: Path, support_path: Path | None, options: AgentOptions) -> dict[str, Any]:
    suffix = primary_path.suffix.lower()
    probe = probe_file(primary_path)
    user_goal = (options.user_goal or "").lower()
    goal_hint = infer_goal_hint(user_goal)
    learned_prediction = predict_with_trained_router(probe, options, support_path is not None)

    if suffix in IMAGE_SUFFIXES or probe.get("zip_kind") == "images" or goal_hint == "imaging":
        return maybe_apply_learned_prediction(build_decision(
            analysis_type="imaging",
            confidence="high" if suffix in IMAGE_SUFFIXES else "medium",
            reason="文件是显微图像/图像 ZIP，Agent 选择形态学和荧光 marker 分析。",
            probe=probe,
            options={
                "channel_names": options.channel_names or "DAPI,CD3,CD68,EPCAM",
                "segmentation_channel": 0,
                "marker_threshold_percentile": 75.0,
                "min_object_area": 80,
                "n_clusters": 4,
            },
        ), learned_prediction)

    if suffix in SCRNA_SUFFIXES or probe.get("zip_kind") == "scrna" or goal_hint == "scrna":
        return maybe_apply_learned_prediction(build_scrna_decision(primary_path, probe, options, confidence="high"), learned_prediction)

    if suffix in PROTEOMICS_SUFFIXES or goal_hint == "proteomics":
        return maybe_apply_learned_prediction(build_proteomics_decision(primary_path, probe, support_path, confidence="high"), learned_prediction)

    if suffix in TABULAR_SUFFIXES:
        tabular = probe.get("tabular", {})
        if looks_like_proteomics(tabular):
            return maybe_apply_learned_prediction(build_proteomics_decision(primary_path, probe, support_path, confidence="medium"), learned_prediction)
        return maybe_apply_learned_prediction(build_scrna_decision(primary_path, probe, options, confidence="medium"), learned_prediction)

    if suffix in ZIP_SUFFIXES:
        if probe.get("zip_kind") == "tabular":
            return build_scrna_decision(primary_path, probe, options, confidence="low")
        return maybe_apply_learned_prediction(build_decision(
            analysis_type="scrna",
            confidence="low",
            reason="ZIP 中没有明确图像或 10x 标志，Agent 先按单细胞/空间表达矩阵尝试读取。",
            probe=probe,
            options=default_scrna_options(primary_path, probe, options),
        ), learned_prediction)

    return maybe_apply_learned_prediction(build_decision(
        analysis_type="scrna",
        confidence="low",
        reason="文件类型不典型，Agent 默认按表达矩阵路线尝试；若失败，可用手动模式指定。",
        probe=probe,
        options=default_scrna_options(primary_path, probe, options),
    ), learned_prediction)


def build_scrna_decision(primary_path: Path, probe: dict[str, Any], options: AgentOptions, confidence: str) -> dict[str, Any]:
    chosen = default_scrna_options(primary_path, probe, options)
    is_tempo_like = any(token in primary_path.name.lower() for token in ("tempo", "pulse", "chase", "wash"))
    is_spatial_like = any(token in primary_path.name.lower() for token in ("spatial", "stereo", "dbit", "patho", "slide", "visium"))
    if is_tempo_like:
        chosen.update(
            {
                "analysis_mode": "tempo_map",
                "min_genes": 80,
                "min_cells": 10,
                "n_top_genes": 1200,
                "n_neighbors": 10,
                "leiden_resolution": 1.25,
            }
        )
    if is_spatial_like:
        chosen["tempo_spatial_key"] = "auto"
        chosen["n_neighbors"] = min(int(chosen.get("n_neighbors", 15)), 12)
        chosen["leiden_resolution"] = max(float(chosen.get("leiden_resolution", 0.6)), 0.9)
    return build_decision(
        analysis_type="scrna",
        confidence=confidence,
        reason="Agent 判断这是表达矩阵/单细胞或空间转录组数据，将运行 RNA 主流程，并在检测到空间坐标时自动叠加文献空间算法层。",
        probe=probe,
        options=chosen,
    )


def build_proteomics_decision(primary_path: Path, probe: dict[str, Any], support_path: Path | None, confidence: str) -> dict[str, Any]:
    tabular = probe.get("tabular", {})
    orientation = "proteins_by_rows"
    if tabular.get("numeric_rows", 0) > 0 and tabular.get("numeric_columns", 0) > max(80, tabular.get("rows_sampled", 0) * 2):
        orientation = "samples_by_rows"
    return build_decision(
        analysis_type="proteomics",
        confidence=confidence,
        reason="Agent 判断这是蛋白强度表：样本列较少、数值矩阵更像蛋白 x 样本，将运行蛋白质组流程。",
        probe=probe,
        options={
            "matrix_orientation": orientation,
            "log_transform": "auto",
            "min_valid_fraction": 0.5,
            "top_variable_proteins": 80 if support_path else 50,
            "group_column": "group",
            "support_file_used_as_metadata": bool(support_path),
        },
    )


def default_scrna_options(primary_path: Path, probe: dict[str, Any], options: AgentOptions) -> dict[str, Any]:
    tabular = probe.get("tabular", {})
    csv_orientation = "cells_by_rows"
    if tabular.get("numeric_columns", 0) > 50 and tabular.get("rows_estimate", tabular.get("rows_sampled", 0)) > tabular.get("numeric_columns", 0) * 1.5:
        csv_orientation = "genes_by_rows"
    chosen = {
        "analysis_mode": "auto",
        "csv_orientation": csv_orientation,
        "tissue_context": options.tissue_context or "",
        "celltypist_model": "auto",
        "tempo_condition_column": "auto",
        "tempo_cell_cycle_column": "auto",
        "tempo_perturbation_column": "auto",
        "tempo_spatial_key": "auto",
        "min_genes": 200,
        "min_cells": 3,
        "n_top_genes": 2400,
        "n_neighbors": 15,
        "n_pcs": 30,
        "leiden_resolution": 0.8,
    }
    return apply_scrna_parameter_policy(chosen, probe, options.tissue_context or primary_path.name)


def build_decision(analysis_type: str, confidence: str, reason: str, probe: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    labels = {
        "scrna": "单细胞/空间 RNA-seq Agent 流程",
        "proteomics": "蛋白质组 Agent 流程",
        "imaging": "形态学/荧光图像 Agent 流程",
    }
    modules = {
        "scrna": [
            "Scanpy QC/HVG/PCA/UMAP/Leiden",
            "Cell2location 优先反卷积/abundance 准备度",
            "CellMarker/PanglaoDB/CellTypist 注释",
            "RNA dynamics/TEMPO-map proxy",
            "文献空间组学算法层：DBiT/Stereo/Patho-DBiT/snRandom/SPTEdU 通用思想",
        ],
        "proteomics": [
            "蛋白缺失和强度质控",
            "PCA/相关性/可变蛋白热图",
            "差异蛋白与火山图",
            "蛋白动力学 proxy 和功能模块打分",
        ],
        "imaging": [
            "Otsu/Watershed 分割",
            "形态学特征提取",
            "marker 阳性组合",
            "形态 PCA 和 KMeans 表型聚类",
        ],
    }
    modules[analysis_type].append(PUBLICATION_FIGURE_MODULES[analysis_type])
    return {
        "analysis_type": analysis_type,
        "analysis_label": labels[analysis_type],
        "confidence": confidence,
        "reason": reason,
        "probe": probe,
        "options": options,
        "modules": modules[analysis_type],
        "agent_policy": "不机械套用单篇文献；优先整合可复用算法思想，并使用本网站更稳健的通用实现。",
    }


def predict_with_trained_router(probe: dict[str, Any], options: AgentOptions, has_support_file: bool) -> dict[str, Any] | None:
    if not MODEL_PATH.exists():
        return None
    try:
        import joblib

        bundle = joblib.load(MODEL_PATH)
        model = bundle["model"]
        labels = bundle["labels"]
        vector = vectorize_probe(probe, options.user_goal, has_support_file).reshape(1, -1)
        probabilities = model.predict_proba(vector)[0]
        best_index = int(probabilities.argmax())
        return {
            "analysis_type": labels[best_index],
            "probability": round(float(probabilities[best_index]), 4),
            "model_path": str(MODEL_PATH),
            "features": feature_names(),
        }
    except Exception as exc:
        return {"error": str(exc), "model_path": str(MODEL_PATH)}


def maybe_apply_learned_prediction(decision: dict[str, Any], learned_prediction: dict[str, Any] | None) -> dict[str, Any]:
    if not learned_prediction:
        decision["learned_router"] = {"status": "未加载训练模型，使用规则型 Agent。"}
        return decision
    decision["learned_router"] = learned_prediction
    predicted = learned_prediction.get("analysis_type")
    probability = float(learned_prediction.get("probability") or 0)
    if predicted and predicted != decision["analysis_type"] and probability >= 0.88 and decision["confidence"] in {"low", "medium"}:
        decision["reason"] += f" 训练路由模型强烈建议改走 {predicted}（概率 {probability:.2f}），Agent 已采用训练模型建议。"
        decision["analysis_type"] = str(predicted)
        decision["confidence"] = "model-high"
        labels = {
            "scrna": "单细胞/空间 RNA-seq Agent 流程",
            "proteomics": "蛋白质组 Agent 流程",
            "imaging": "形态学/荧光图像 Agent 流程",
        }
        decision["analysis_label"] = labels.get(str(predicted), str(predicted))
    return decision


def probe_file(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    probe: dict[str, Any] = {
        "filename": path.name,
        "suffix": suffix,
        "size_mb": round(path.stat().st_size / 1024 / 1024, 3) if path.exists() else 0,
    }
    if suffix in ZIP_SUFFIXES:
        probe.update(probe_zip(path))
    if suffix in TABULAR_SUFFIXES:
        probe["tabular"] = probe_tabular(path)
    if suffix in PROTEOMICS_SUFFIXES:
        probe["tabular"] = probe_excel(path)
    return probe


def probe_zip(path: Path) -> dict[str, Any]:
    try:
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if not name.endswith("/")]
    except zipfile.BadZipFile:
        return {"zip_kind": "bad_zip", "zip_files": []}
    lower = [name.lower() for name in names]
    if any(Path(name).suffix.lower() in IMAGE_SUFFIXES for name in lower):
        kind = "images"
    elif any(name.endswith((".h5ad", ".loom", ".h5")) for name in lower) or any("matrix.mtx" in name for name in lower):
        kind = "scrna"
    elif any(name.endswith((".csv", ".tsv", ".txt")) for name in lower):
        kind = "tabular"
    else:
        kind = "unknown_zip"
    return {"zip_kind": kind, "zip_file_count": len(names), "zip_examples": names[:8]}


def probe_tabular(path: Path) -> dict[str, Any]:
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    try:
        frame = pd.read_csv(path, sep=sep, nrows=120)
    except Exception:
        try:
            frame = pd.read_csv(path, sep=None, engine="python", nrows=120)
        except Exception as exc:
            return {"read_error": str(exc)}
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    numeric_columns = int((numeric.notna().mean(axis=0) > 0.65).sum())
    first_col = frame.iloc[:, 0].astype(str).head(40).tolist() if frame.shape[1] else []
    return {
        "rows_sampled": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "numeric_columns": numeric_columns,
        "numeric_rows": int((numeric.notna().mean(axis=1) > 0.65).sum()),
        "rows_estimate": estimate_text_rows(path),
        "column_examples": [str(col) for col in frame.columns[:10]],
        "first_column_examples": first_col[:10],
        "protein_name_score": protein_name_score(first_col + [str(col) for col in frame.columns[:10]]),
    }


def probe_excel(path: Path) -> dict[str, Any]:
    try:
        frame = pd.read_excel(path, nrows=120)
    except Exception as exc:
        return {"read_error": str(exc)}
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    first_col = frame.iloc[:, 0].astype(str).head(40).tolist() if frame.shape[1] else []
    return {
        "rows_sampled": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "numeric_columns": int((numeric.notna().mean(axis=0) > 0.65).sum()),
        "numeric_rows": int((numeric.notna().mean(axis=1) > 0.65).sum()),
        "column_examples": [str(col) for col in frame.columns[:10]],
        "first_column_examples": first_col[:10],
        "protein_name_score": protein_name_score(first_col + [str(col) for col in frame.columns[:10]]),
    }


def looks_like_proteomics(tabular: dict[str, Any]) -> bool:
    if not tabular or tabular.get("read_error"):
        return False
    columns = int(tabular.get("columns") or 0)
    numeric_columns = int(tabular.get("numeric_columns") or 0)
    protein_score = float(tabular.get("protein_name_score") or 0)
    column_text = " ".join(tabular.get("column_examples") or []).lower()
    sample_words = any(token in column_text for token in ("sample", "lfq", "intensity", "tmt", "ibaq", "control", "treat", "rep"))
    if protein_score >= 0.28 and numeric_columns <= 120:
        return True
    if sample_words and 2 <= numeric_columns <= 120:
        return True
    if 2 <= numeric_columns <= 60 and columns <= 80:
        return True
    return False


def protein_name_score(values: list[str]) -> float:
    if not values:
        return 0.0
    hits = 0
    for value in values:
        token = str(value).upper()
        if re.search(r"\b(P[0-9][A-Z0-9]{3,}|Q[0-9][A-Z0-9]{3,}|IPI|UNIPROT|SP\||TR\|)\b", token):
            hits += 1
        elif re.fullmatch(r"[A-Z0-9]{2,12}(_HUMAN|_MOUSE)?", token) and any(ch.isdigit() for ch in token):
            hits += 0.5
    return float(hits) / max(len(values), 1)


def estimate_text_rows(path: Path) -> int:
    try:
        with path.open("rb") as handle:
            return sum(1 for _ in handle)
    except OSError:
        return 0


def infer_goal_hint(user_goal: str) -> str | None:
    if any(token in user_goal for token in ("image", "imaging", "morph", "荧光", "图像", "形态", "分割")):
        return "imaging"
    if any(token in user_goal for token in ("protein", "proteomics", "蛋白", "质谱")):
        return "proteomics"
    if any(token in user_goal for token in ("rna", "scrna", "single-cell", "单细胞", "空间", "spatial")):
        return "scrna"
    return None


def render_agent_plan(decision: dict[str, Any]) -> str:
    lines = [
        "# Agent 分析计划",
        "",
        f"- 判断路线：{decision['analysis_label']}",
        f"- 置信度：{decision['confidence']}",
        f"- 判断理由：{decision['reason']}",
        f"- 策略：{decision['agent_policy']}",
        "",
        "## 将调用/整合的模块",
    ]
    lines.extend(f"- {module}" for module in decision.get("modules", []))
    lines.append("")
    lines.append("## 自动选择的参数")
    lines.extend(f"- `{key}` = `{value}`" for key, value in decision.get("options", {}).items())
    return "\n".join(lines) + "\n"


def artifact(label: str, filename: str, kind: str, description: str) -> dict[str, str]:
    return {"label": label, "filename": filename, "kind": kind, "description": description}
