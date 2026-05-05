from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import SETTINGS


TRAINING_DIR = SETTINGS.data_dir / "agent_training"
MODEL_PATH = TRAINING_DIR / "agent_router_model.joblib"
STATUS_PATH = TRAINING_DIR / "training_status.json"
HISTORY_PATH = TRAINING_DIR / "training_history.csv"
INNOVATION_PATH = TRAINING_DIR / "innovation_ideas.json"
PUBLIC_DATASET_DIR = TRAINING_DIR / "public_datasets"
PRIVATE_DATASET_DIR = TRAINING_DIR / "private_datasets"

ROUTE_LABELS = ["scrna", "proteomics", "imaging"]


def ensure_training_dir() -> None:
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    for root in (PUBLIC_DATASET_DIR, PRIVATE_DATASET_DIR):
        root.mkdir(parents=True, exist_ok=True)
        for route in ROUTE_LABELS:
            (root / route).mkdir(parents=True, exist_ok=True)


def feature_names() -> list[str]:
    return [
        "suffix_h5ad",
        "suffix_h5",
        "suffix_loom",
        "suffix_csv",
        "suffix_tsv_txt",
        "suffix_xlsx",
        "suffix_zip",
        "suffix_image",
        "size_mb_log",
        "zip_is_images",
        "zip_is_scrna",
        "zip_is_tabular",
        "table_columns_log",
        "table_rows_log",
        "numeric_columns_log",
        "numeric_rows_log",
        "protein_name_score",
        "filename_rna_score",
        "filename_protein_score",
        "filename_image_score",
        "goal_rna_score",
        "goal_protein_score",
        "goal_image_score",
        "has_support_file",
    ]


def vectorize_probe(probe: dict[str, Any], user_goal: str = "", has_support_file: bool = False) -> np.ndarray:
    suffix = str(probe.get("suffix") or "").lower()
    tabular = probe.get("tabular") or {}
    filename = str(probe.get("filename") or "").lower()
    goal = str(user_goal or "").lower()
    values = {
        "suffix_h5ad": suffix == ".h5ad",
        "suffix_h5": suffix == ".h5",
        "suffix_loom": suffix == ".loom",
        "suffix_csv": suffix == ".csv",
        "suffix_tsv_txt": suffix in {".tsv", ".txt"},
        "suffix_xlsx": suffix == ".xlsx",
        "suffix_zip": suffix == ".zip",
        "suffix_image": suffix in {".tif", ".tiff", ".png", ".jpg", ".jpeg"},
        "size_mb_log": np.log1p(float(probe.get("size_mb") or 0)),
        "zip_is_images": probe.get("zip_kind") == "images",
        "zip_is_scrna": probe.get("zip_kind") == "scrna",
        "zip_is_tabular": probe.get("zip_kind") == "tabular",
        "table_columns_log": np.log1p(float(tabular.get("columns") or 0)),
        "table_rows_log": np.log1p(float(tabular.get("rows_estimate") or tabular.get("rows_sampled") or 0)),
        "numeric_columns_log": np.log1p(float(tabular.get("numeric_columns") or 0)),
        "numeric_rows_log": np.log1p(float(tabular.get("numeric_rows") or 0)),
        "protein_name_score": float(tabular.get("protein_name_score") or 0),
        "filename_rna_score": keyword_score(filename, ["rna", "scrna", "single", "spatial", "visium", "stereo", "dbit", "h5ad", "matrix"]),
        "filename_protein_score": keyword_score(filename, ["protein", "proteomics", "lfq", "tmt", "intensity", "mass", "ms"]),
        "filename_image_score": keyword_score(filename, ["image", "imaging", "dapi", "tif", "seg", "morph", "fluorescence"]),
        "goal_rna_score": keyword_score(goal, ["rna", "scrna", "single", "空间", "单细胞", "转录组", "细胞类型"]),
        "goal_protein_score": keyword_score(goal, ["protein", "proteomics", "蛋白", "质谱", "差异蛋白"]),
        "goal_image_score": keyword_score(goal, ["image", "imaging", "图像", "形态", "荧光", "分割"]),
        "has_support_file": bool(has_support_file),
    }
    return np.asarray([float(values[name]) for name in feature_names()], dtype=float)


def keyword_score(text: str, keywords: list[str]) -> float:
    if not text:
        return 0.0
    hits = sum(1 for keyword in keywords if keyword.lower() in text.lower())
    return hits / max(len(keywords), 1)


def load_training_status() -> dict[str, Any]:
    if not STATUS_PATH.exists():
        return {
            "running": False,
            "message": "还没有启动过 24 小时训练。",
            "model_path": str(MODEL_PATH),
            "history_path": str(HISTORY_PATH),
        }
    return json.loads(STATUS_PATH.read_text(encoding="utf-8"))


def load_innovation_ideas() -> list[dict[str, Any]]:
    if not INNOVATION_PATH.exists():
        return []
    payload = json.loads(INNOVATION_PATH.read_text(encoding="utf-8"))
    return payload if isinstance(payload, list) else []


def write_training_status(payload: dict[str, Any]) -> None:
    ensure_training_dir()
    STATUS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def training_dataset_dirs() -> list[dict[str, str]]:
    ensure_training_dir()
    return [
        {
            "label": "公开数据缓存",
            "path": str(PUBLIC_DATASET_DIR),
            "hint": "把可公开使用的数据按 scrna / proteomics / imaging 放进对应子文件夹，下一轮训练会自动读取。",
        },
        {
            "label": "专有数据缓存",
            "path": str(PRIVATE_DATASET_DIR),
            "hint": "以后有课题组内部数据时，也按同样的三个子文件夹放入；Agent 只学习路由和参数判断，不会自动上传到外部。",
        },
    ]


def public_training_sources() -> list[dict[str, str]]:
    return [
        {
            "type": "scrna",
            "name": "10x Genomics PBMC example datasets",
            "url": "https://www.10xgenomics.com/datasets",
            "use": "训练 Agent 识别 10x/h5/h5ad/稀疏表达矩阵路线。",
        },
        {
            "type": "scrna",
            "name": "Scanpy PBMC3k tutorial data",
            "url": "https://scanpy.readthedocs.io/",
            "use": "小型 scRNA-seq 基准数据，用于快速 smoke training。",
        },
        {
            "type": "spatial",
            "name": "Scanpy/Visium public spatial examples",
            "url": "https://scanpy.readthedocs.io/en/stable/tutorials/spatial/index.html",
            "use": "训练空间坐标识别、空间算法层触发和 Visium/ST 类文件名模式。",
        },
        {
            "type": "spatial",
            "name": "Hugging Face spatial-omics h5ad collection",
            "url": "https://huggingface.co/datasets/anway/Spatial-omics-dataset-h5ad",
            "use": "作为后续扩展的空间 h5ad 数据源目录。",
        },
        {
            "type": "imaging",
            "name": "Broad Bioimage Benchmark Collection",
            "url": "https://bbbc.broadinstitute.org/",
            "use": "训练图像/分割数据识别与形态学入口选择。",
        },
        {
            "type": "proteomics",
            "name": "PRIDE / ProteomeXchange public proteomics datasets",
            "url": "https://www.ebi.ac.uk/pride/",
            "use": "训练蛋白强度表、LFQ/TMT/iBAQ 表格和 metadata 识别。",
        },
    ]
