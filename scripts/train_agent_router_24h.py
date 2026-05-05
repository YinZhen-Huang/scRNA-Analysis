from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from scrna_studio.agent_learning import (
    HISTORY_PATH,
    INNOVATION_PATH,
    MODEL_PATH,
    PRIVATE_DATASET_DIR,
    PUBLIC_DATASET_DIR,
    ROUTE_LABELS,
    STATUS_PATH,
    ensure_training_dir,
    feature_names,
    public_training_sources,
    vectorize_probe,
)
from scrna_studio.analysis_agent import AgentOptions, probe_file

TRAINING_SUFFIXES = {".h5ad", ".h5", ".loom", ".csv", ".tsv", ".txt", ".xlsx", ".zip", ".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the omics Agent router for up to 24 hours.")
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--sleep-seconds", type=float, default=45.0)
    parser.add_argument("--samples-per-cycle", type=int, default=180)
    parser.add_argument("--n-jobs", type=int, default=-1, help="CPU workers for model training. -1 uses all available cores.")
    args = parser.parse_args()

    ensure_training_dir()
    source_catalog = public_training_sources()
    (MODEL_PATH.parent / "public_training_sources.json").write_text(
        json.dumps(source_catalog, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    start = datetime.now()
    end = start + timedelta(hours=args.hours)
    write_status(
        running=True,
        message="24 小时 Agent Router 训练已启动。",
        start=start,
        end=end,
        cycle=0,
        accuracy=None,
        samples=0,
    )

    rows: list[dict[str, object]] = []
    cycle = 0
    while datetime.now() < end:
        cycle += 1
        with TemporaryDirectory() as tmp:
            batch = build_training_batch(Path(tmp), args.samples_per_cycle)
            rows.extend(batch)

        X = np.vstack([row["features"] for row in rows])
        y = np.asarray([row["label"] for row in rows])
        accuracy, report = train_and_save(X, y, rows, cycle, args.n_jobs)
        update_innovation_ideas(cycle, accuracy, rows)

        append_history(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "cycle": cycle,
                "samples": len(rows),
                "accuracy": round(float(accuracy), 4),
                "model_path": str(MODEL_PATH),
            }
        )
        write_status(
            running=True,
            message="训练中：Agent 正在持续学习文件识别、流程选择和参数路由。",
            start=start,
            end=end,
            cycle=cycle,
            accuracy=accuracy,
            samples=len(rows),
            report=report,
        )
        time.sleep(max(args.sleep_seconds, 1.0))

    final_status = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    final_status["running"] = False
    final_status["message"] = "24 小时 Agent Router 训练已完成。"
    final_status["finished_at"] = datetime.now().isoformat(timespec="seconds")
    STATUS_PATH.write_text(json.dumps(final_status, indent=2, ensure_ascii=False), encoding="utf-8")


def build_training_batch(workdir: Path, n: int) -> list[dict[str, object]]:
    examples = build_local_dataset_examples(limit=max(12, n // 4))
    for index in range(max(n - len(examples), 0)):
        label = random.choice(ROUTE_LABELS)
        if label == "scrna":
            path, goal = create_scrna_example(workdir, index)
            support = False
        elif label == "proteomics":
            path, goal = create_proteomics_example(workdir, index)
            support = random.random() < 0.65
        else:
            path, goal = create_imaging_example(workdir, index)
            support = False
        probe = probe_file(path)
        examples.append(
            {
                "features": vectorize_probe(probe, goal, support),
                "label": label,
                "filename": path.name,
                "goal": goal,
                "probe": probe,
            }
        )
    return examples


def build_local_dataset_examples(limit: int) -> list[dict[str, object]]:
    candidates: list[tuple[Path, str]] = []
    for root in (PUBLIC_DATASET_DIR, PRIVATE_DATASET_DIR):
        for label in ROUTE_LABELS:
            folder = root / label
            if not folder.exists():
                continue
            for path in folder.rglob("*"):
                if path.is_file() and path.suffix.lower() in TRAINING_SUFFIXES:
                    candidates.append((path, label))

    if not candidates:
        return []

    random.shuffle(candidates)
    examples: list[dict[str, object]] = []
    for path, label in candidates[:limit]:
        try:
            probe = probe_file(path)
        except Exception:
            continue
        examples.append(
            {
                "features": vectorize_probe(probe, f"local {label} training dataset", has_support_file=False),
                "label": label,
                "filename": path.name,
                "goal": f"local {label} training dataset",
                "probe": probe,
            }
        )
    return examples


def create_scrna_example(workdir: Path, index: int) -> tuple[Path, str]:
    rows = random.randint(60, 260)
    cols = random.randint(120, 900)
    spatial = random.random() < 0.35
    tempo = random.random() < 0.12
    suffix = random.choice([".csv", ".tsv", ".txt"])
    name = random.choice(["pbmc", "mouse_brain", "spatial_stereo", "dbit_tissue", "scrna_matrix"])
    if spatial:
        name = "spatial_" + name
    if tempo:
        name = "tempo_" + name
    path = workdir / f"{name}_{index}{suffix}"
    genes = [f"GENE{j}" for j in range(cols)]
    frame = pd.DataFrame(np.random.poisson(1.1, size=(rows, cols)), columns=genes)
    if spatial:
        frame.insert(0, "Y", np.random.normal(size=rows))
        frame.insert(0, "X", np.random.normal(size=rows))
    sep = "\t" if suffix in {".tsv", ".txt"} else ","
    frame.to_csv(path, index=False, sep=sep)
    return path, random.choice(["分析细胞类型", "空间结构和 marker", "single-cell RNA clustering", ""])


def create_proteomics_example(workdir: Path, index: int) -> tuple[Path, str]:
    proteins = random.randint(35, 260)
    samples = random.randint(4, 18)
    suffix = random.choice([".csv", ".tsv", ".xlsx"])
    path = workdir / f"protein_LFQ_intensity_{index}{suffix}"
    protein_ids = [random.choice(["P", "Q"]) + f"{random.randint(10000, 99999)}" for _ in range(proteins)]
    frame = pd.DataFrame(np.random.lognormal(20, 0.5, size=(proteins, samples)), columns=[f"Sample_{j}" for j in range(samples)])
    frame.insert(0, "protein", protein_ids)
    if suffix == ".xlsx":
        frame.to_excel(path, index=False)
    else:
        frame.to_csv(path, index=False, sep="\t" if suffix == ".tsv" else ",")
    return path, random.choice(["找差异蛋白", "proteomics PCA volcano", "蛋白质组质谱分析", ""])


def create_imaging_example(workdir: Path, index: int) -> tuple[Path, str]:
    from imageio.v3 import imwrite

    suffix = random.choice([".png", ".jpg", ".tif"])
    path = workdir / f"DAPI_fluorescence_morphology_{index}{suffix}"
    image = np.zeros((96, 96), dtype=np.uint8)
    for _ in range(random.randint(8, 22)):
        x = random.randint(5, 90)
        y = random.randint(5, 90)
        rr = random.randint(2, 7)
        image[max(0, y - rr) : min(96, y + rr), max(0, x - rr) : min(96, x + rr)] = random.randint(120, 255)
    imwrite(path, image)
    return path, random.choice(["荧光图像分割", "morphology clustering", "图像形态学分析", ""])


def train_and_save(X: np.ndarray, y: np.ndarray, rows: list[dict[str, object]], cycle: int, n_jobs: int) -> tuple[float, str]:
    if len(set(y)) < 3 or len(y) < 30:
        return 0.0, "not enough samples"
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=cycle, stratify=y)
    model = RandomForestClassifier(
        n_estimators=420,
        random_state=cycle,
        class_weight="balanced",
        max_depth=14,
        n_jobs=n_jobs,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    report = classification_report(y_test, pred, zero_division=0)
    joblib.dump(
        {
            "model": model,
            "labels": list(model.classes_),
            "feature_names": feature_names(),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "samples": len(rows),
            "accuracy": float(accuracy),
        },
        MODEL_PATH,
    )
    return accuracy, report


def update_innovation_ideas(cycle: int, accuracy: float, rows: list[dict[str, object]]) -> None:
    ideas = load_existing_ideas()
    observed_names = " ".join(str(row.get("filename", "")).lower() for row in rows[-240:])
    candidates = [
        {
            "trigger": "spatial_keywords",
            "condition": any(token in observed_names for token in ("spatial", "stereo", "dbit", "visium")),
            "title": "空间坐标置信度评分器",
            "idea": "为 h5ad/CSV 中的 obs/obsm 坐标列建立置信度模型，自动判断是否应该触发空间 QC、空间域和邻域富集。",
        },
        {
            "trigger": "protein_tables",
            "condition": any(token in observed_names for token in ("lfq", "protein", "intensity", "tmt")),
            "title": "蛋白质组 metadata 自动配对",
            "idea": "根据样本名相似度自动把强度矩阵列和 metadata 行配对，减少用户手动整理分组表的压力。",
        },
        {
            "trigger": "image_keywords",
            "condition": any(token in observed_names for token in ("dapi", "fluorescence", "morphology")),
            "title": "自适应分割参数搜索",
            "idea": "对小图像先试多组阈值、最小面积和 watershed 参数，用目标数量、面积分布和边界质量自动选最佳分割。",
        },
        {
            "trigger": "high_accuracy",
            "condition": accuracy >= 0.95 and len(rows) >= 500,
            "title": "从路由模型升级到参数推荐模型",
            "idea": "在识别数据类型后，进一步预测 Leiden 分辨率、邻居数、蛋白缺失阈值、图像分割阈值等参数。",
        },
        {
            "trigger": "multiomics",
            "condition": any(token in observed_names for token in ("multi", "patho", "dbit", "spte")),
            "title": "跨组学证据融合评分",
            "idea": "把 RNA marker、蛋白差异、空间邻域和图像形态特征统一成一个 evidence score，帮助排序最可信的生物学发现。",
        },
    ]
    existing_titles = {item["title"] for item in ideas}
    for candidate in candidates:
        if candidate["condition"] and candidate["title"] not in existing_titles:
            ideas.append(
                {
                    "title": candidate["title"],
                    "idea": candidate["idea"],
                    "trigger": candidate["trigger"],
                    "cycle": cycle,
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "status": "candidate",
                    "next_step": "进入人工/自动评估池，先做 smoke test，再决定是否接入主流程。",
                }
            )
    INNOVATION_PATH.write_text(json.dumps(ideas[-40:], indent=2, ensure_ascii=False), encoding="utf-8")


def load_existing_ideas() -> list[dict[str, object]]:
    if not INNOVATION_PATH.exists():
        return []
    try:
        payload = json.loads(INNOVATION_PATH.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else []
    except json.JSONDecodeError:
        return []


def append_history(row: dict[str, object]) -> None:
    exists = HISTORY_PATH.exists()
    with HISTORY_PATH.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_status(
    running: bool,
    message: str,
    start: datetime,
    end: datetime,
    cycle: int,
    accuracy: float | None,
    samples: int,
    report: str | None = None,
) -> None:
    payload = {
        "running": running,
        "message": message,
        "started_at": start.isoformat(timespec="seconds"),
        "target_end_at": end.isoformat(timespec="seconds"),
        "cycle": cycle,
        "samples": samples,
        "accuracy": None if accuracy is None else round(float(accuracy), 4),
        "model_path": str(MODEL_PATH),
        "history_path": str(HISTORY_PATH),
        "source_catalog_path": str(MODEL_PATH.parent / "public_training_sources.json"),
        "report": report or "",
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    STATUS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
