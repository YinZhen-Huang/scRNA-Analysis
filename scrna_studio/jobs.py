from __future__ import annotations

import json
import threading
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


FLOW_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "agent": [
        {"id": "queued", "start": 0, "label": "接收文件", "description": "把主数据和可选辅助文件放进任务空间。"},
        {"id": "inspect", "start": 5, "label": "Agent 侦察", "description": "读取后缀、ZIP 内容、表格结构或图像特征，判断数据类型。"},
        {"id": "decide", "start": 12, "label": "自主选择流程", "description": "决定运行 scRNA-seq、蛋白质组还是形态学分析，并选择参数策略。"},
        {"id": "orchestrate", "start": 22, "label": "调度分析模块", "description": "调用网站已有流程，并按需叠加文献空间组学算法层、动力学 proxy 或形态聚类。"},
        {"id": "analyze", "start": 55, "label": "生成图表和证据", "description": "自动生成质控、聚类、注释、差异、空间或形态学图表。"},
        {"id": "explain", "start": 84, "label": "整理解释与导出", "description": "写出 Agent 判断记录、分析计划、结果表和下载文件。"},
        {"id": "completed", "start": 100, "label": "结果完成", "description": "所有可下载结果已经生成。"},
    ],
    "protocol": [
        {"id": "queued", "start": 0, "label": "接收文献", "description": "保存正文、SI 和你的复现目标。"},
        {"id": "read_sources", "start": 8, "label": "读取正文/SI", "description": "从 PDF、DOCX、Markdown 或表格中提取可用文本。"},
        {"id": "methods", "start": 28, "label": "定位方法段", "description": "优先寻找 Methods、Supplementary Methods、Experimental procedures 和关键参数。"},
        {"id": "materials", "start": 45, "label": "整理材料参数", "description": "抽取试剂、仪器、温度、时间、离心力、体积、样本量等复现要素。"},
        {"id": "steps", "start": 62, "label": "生成 protocol", "description": "把原文描述改写为按实验台顺序执行的步骤。"},
        {"id": "qc", "start": 80, "label": "补充质控与缺口", "description": "标出 QC、风险点和需要人工回原文确认的空白。"},
        {"id": "completed", "start": 100, "label": "Protocol 完成", "description": "复现草案、检查清单和结构化 JSON 已生成。"},
    ],
    "scrna": [
        {"id": "queued", "start": 0, "label": "接收数据", "description": "确认文件已经进入任务队列，准备读取矩阵。"},
        {"id": "read_matrix", "start": 5, "label": "读取表达矩阵", "description": "识别 h5ad、10x、loom 或表格格式，并整理细胞和基因名称。"},
        {"id": "qc_filter", "start": 18, "label": "质控与过滤", "description": "计算 counts、基因数、线粒体比例，去掉过低质量的细胞和基因。"},
        {"id": "embedding", "start": 34, "label": "归一化与降维", "description": "归一化、log 转换、筛选高变基因，生成 PCA、邻居图和 UMAP。"},
        {"id": "annotation", "start": 55, "label": "marker 与注释", "description": "寻找 cluster marker，并用公共 marker 库和参考模型给出候选细胞身份。"},
        {"id": "rna_dynamics", "start": 66, "label": "RNA 动力学线索", "description": "评估拟时间、cluster 流向、RNA 程序分数；若有 TEMPO-map 信息则进一步分析 pulse/wash 动力学。"},
        {"id": "export", "start": 84, "label": "图表与导出", "description": "写出图片、CSV、h5ad 和结果摘要，准备展示给你。"},
        {"id": "completed", "start": 100, "label": "结果完成", "description": "所有可下载结果已经生成。"},
    ],
    "proteomics": [
        {"id": "queued", "start": 0, "label": "接收蛋白矩阵", "description": "确认蛋白强度表和可选样本信息表已经进入任务队列。"},
        {"id": "read_matrix", "start": 8, "label": "读取强度矩阵", "description": "识别 csv、tsv、txt 或 xlsx，并判断蛋白和样本方向。"},
        {"id": "qc_filter", "start": 24, "label": "缺失值与强度处理", "description": "过滤缺失过多的蛋白，执行 log 转换和中位数填补。"},
        {"id": "structure", "start": 46, "label": "样本结构", "description": "计算 PCA、样本相关性和跨样本变化最大的蛋白。"},
        {"id": "protein_dynamics", "start": 58, "label": "蛋白质动力学线索", "description": "寻找时间点、估计蛋白趋势斜率，或用波动性给出 turnover proxy。"},
        {"id": "differential", "start": 68, "label": "差异蛋白", "description": "如果有两组样本，计算 log2FC、P 值、q 值和火山图。"},
        {"id": "export", "start": 84, "label": "图表与导出", "description": "写出图片、CSV 和结果摘要，准备展示给你。"},
        {"id": "completed", "start": 100, "label": "结果完成", "description": "所有可下载结果已经生成。"},
    ],
    "imaging": [
        {"id": "queued", "start": 0, "label": "接收图像", "description": "确认图像或 ZIP 已经进入任务队列。"},
        {"id": "read_image", "start": 10, "label": "读取通道", "description": "读取荧光图像并整理通道信息。"},
        {"id": "segmentation", "start": 30, "label": "目标分割", "description": "根据分割通道识别细胞或细胞核轮廓。"},
        {"id": "features", "start": 55, "label": "形态与 marker 特征", "description": "提取面积、圆度、偏心率和各通道 marker 强度。"},
        {"id": "clustering", "start": 72, "label": "形态聚类", "description": "把相似目标聚在一起，并给出候选形态学注释。"},
        {"id": "export", "start": 88, "label": "图表与导出", "description": "写出叠加图、特征表和摘要。"},
        {"id": "completed", "start": 100, "label": "结果完成", "description": "所有可下载结果已经生成。"},
    ],
}


def build_flow_steps(analysis_type: str | None) -> list[dict[str, Any]]:
    template = FLOW_TEMPLATES.get(str(analysis_type or "scrna"), FLOW_TEMPLATES["scrna"])
    steps = deepcopy(template)
    for step in steps:
        step["status"] = "pending"
        step["note"] = ""
    return steps


def sync_flow_steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    analysis_type = (job.get("params") or {}).get("analysis_type", "scrna")
    steps = job.get("flow_steps") or build_flow_steps(analysis_type)
    progress = float(job.get("progress") or 0)
    status = job.get("status")
    current_index = 0
    for index, step in enumerate(steps):
        if progress >= float(step.get("start", 0)):
            current_index = index

    for index, step in enumerate(steps):
        step["note"] = step.get("note", "")
        if status == "completed":
            step["status"] = "completed"
        elif status == "failed" and index == current_index:
            step["status"] = "failed"
            step["note"] = job.get("message") or step.get("note", "")
        elif index < current_index:
            step["status"] = "completed"
        elif index == current_index:
            step["status"] = "running" if status in {"queued", "running"} else step.get("status", "pending")
            step["note"] = job.get("message") or step.get("note", "")
        else:
            step["status"] = "pending"
    return steps


class JobStore:
    def __init__(self, runs_root: Path) -> None:
        self.runs_root = runs_root
        self._lock = threading.Lock()

    def create_job(self, filename: str, params: dict[str, Any]) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        run_dir = self.runs_root / job_id
        artifacts_dir = run_dir / "artifacts"
        run_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        job = {
            "job_id": job_id,
            "filename": filename,
            "params": params,
            "status": "queued",
            "progress": 0,
            "message": "Job created and waiting to start.",
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "completed_at": None,
            "summary": None,
            "artifacts": [],
            "error": None,
            "flow_steps": build_flow_steps(params.get("analysis_type", "scrna")),
        }
        job["flow_steps"] = sync_flow_steps(job)
        self._write_job(job)
        return job

    def get_job(self, job_id: str) -> dict[str, Any]:
        path = self._job_path(job_id)
        if not path.exists():
            raise FileNotFoundError(f"Unknown job: {job_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    def list_jobs(self, limit: int = 40) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        if not self.runs_root.exists():
            return jobs

        for path in self.runs_root.glob("*/job.json"):
            try:
                jobs.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue

        jobs.sort(key=lambda item: item.get("updated_at") or item.get("created_at") or "", reverse=True)
        return jobs[:limit]

    def update_job(self, job_id: str, **updates: Any) -> dict[str, Any]:
        with self._lock:
            job = self.get_job(job_id)
            job.update(updates)
            if any(key in updates for key in ("progress", "status", "message")):
                job["flow_steps"] = sync_flow_steps(job)
            job["updated_at"] = utc_now()
            self._write_job(job)
            return job

    def run_dir(self, job_id: str) -> Path:
        return self.runs_root / job_id

    def artifacts_dir(self, job_id: str) -> Path:
        return self.run_dir(job_id) / "artifacts"

    def _job_path(self, job_id: str) -> Path:
        return self.runs_root / job_id / "job.json"

    def _write_job(self, job: dict[str, Any]) -> None:
        path = self._job_path(job["job_id"])
        path.write_text(json.dumps(job, indent=2, ensure_ascii=False), encoding="utf-8")
