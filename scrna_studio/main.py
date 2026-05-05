from __future__ import annotations

import shutil
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .analysis_agent import AgentOptions, run_agent_job
from .analysis import AnalysisOptions, run_analysis_job
from .config import SETTINGS
from .imaging import ImagingOptions, run_imaging_job
from .jobs import JobStore
from .method_library import (
    literature_papers,
    literature_summary,
    method_groups,
    method_summary,
    nature_discovery_records,
    nature_discovery_summary,
)
from .proteomics import ProteomicsOptions, run_proteomics_job
from .product_guide import (
    analysis_tracks,
    optimization_rounds,
    platform_patterns,
    result_playbook,
    smart_presets,
)
from .protocol_agent import PROTOCOL_SUFFIXES, ProtocolOptions, run_protocol_job
from .resource_catalog import resource_summary, resources_by_category
from .agent_learning import load_innovation_ideas, load_training_status, public_training_sources, training_dataset_dirs
from .agent_package_registry import package_groups, package_summary


APP_TITLE = "组学分析工作台"
ALLOWED_SUFFIXES = {".h5ad", ".h5", ".loom", ".csv", ".tsv", ".txt", ".zip"}
PROTEOMICS_SUFFIXES = {".csv", ".tsv", ".txt", ".xlsx"}
IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".zip"}
AGENT_SUFFIXES = ALLOWED_SUFFIXES | PROTEOMICS_SUFFIXES | IMAGE_SUFFIXES | {".xlsx"}

app = FastAPI(title=APP_TITLE)
app.mount("/static", StaticFiles(directory=SETTINGS.static_dir), name="static")

templates = Jinja2Templates(directory=str(SETTINGS.templates_dir))
templates.env.filters["pretty_col"] = lambda value: pretty_column(str(value))
job_store = JobStore(SETTINGS.runs_dir)
executor = ThreadPoolExecutor(max_workers=2)


@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="intro.html",
        context={
            "page_title": APP_TITLE,
            "resource_summary": resource_summary(),
            "platform_patterns": platform_patterns(),
            "optimization_rounds": optimization_rounds(),
            "analysis_tracks": analysis_tracks(),
        },
    )


@app.get("/analysis", name="analysis_page")
async def analysis_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "page_title": "开始分析",
            "default_params": AnalysisOptions(),
            "proteomics_defaults": ProteomicsOptions(),
            "imaging_defaults": ImagingOptions(),
            "resource_summary": resource_summary(),
            "analysis_tracks": analysis_tracks(),
            "smart_presets": smart_presets(),
            "optimization_rounds": optimization_rounds(),
        },
    )


@app.get("/history", name="history_page")
async def history_page(request: Request):
    jobs = [summarize_job_for_history(job) for job in job_store.list_jobs(limit=60)]
    return templates.TemplateResponse(
        request=request,
        name="history.html",
        context={
            "page_title": "任务历史",
            "jobs": jobs,
        },
    )


@app.get("/training", name="training_page")
async def training_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="training.html",
        context={
            "page_title": "Agent 训练状态",
            "training_status": load_training_status(),
            "training_sources": public_training_sources(),
            "innovation_ideas": load_innovation_ideas(),
            "training_dataset_dirs": training_dataset_dirs(),
            "package_groups": package_groups(),
            "package_summary": package_summary(),
        },
    )


@app.get("/resources", name="resources_page")
async def resources_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="resources.html",
        context={
            "page_title": "公共注释资源库",
            "resource_groups": resources_by_category(),
            "resource_summary": resource_summary(),
        },
    )


@app.get("/methods", name="methods_page")
async def methods_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="methods.html",
        context={
            "page_title": "空间组学与单细胞方法库",
            "method_groups": method_groups(),
            "method_summary": method_summary(),
            "literature_papers": literature_papers(),
            "literature_summary": literature_summary(),
            "discovered_papers": nature_discovery_records(),
            "discovery_summary": nature_discovery_summary(),
        },
    )


@app.get("/protocol", name="protocol_page")
async def protocol_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="protocol.html",
        context={
            "page_title": "Protocol Agent",
            "supported_suffixes": sorted(PROTOCOL_SUFFIXES),
        },
    )


@app.post("/protocol/generate", name="generate_protocol")
async def generate_protocol(
    request: Request,
    paper_file: UploadFile = File(...),
    si_file: UploadFile | None = File(None),
    project_goal: str = Form(""),
    organism: str = Form(""),
    sample_type: str = Form(""),
    scale: str = Form(""),
    notes: str = Form(""),
):
    filename = Path(paper_file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="没有选择文献正文文件。")
    if Path(filename).suffix.lower() not in PROTOCOL_SUFFIXES:
        raise HTTPException(status_code=400, detail="Protocol Agent 暂不支持这种正文文件格式。")

    options = ProtocolOptions(
        project_goal=project_goal,
        organism=organism,
        sample_type=sample_type,
        scale=scale,
        notes=notes,
    )
    job = job_store.create_job(filename=filename, params={"analysis_type": "protocol", **options.to_dict()})
    upload_dir = SETTINGS.uploads_dir / job["job_id"]
    upload_dir.mkdir(parents=True, exist_ok=True)
    paper_path = upload_dir / filename
    with paper_path.open("wb") as buffer:
        shutil.copyfileobj(paper_file.file, buffer)

    support_path = None
    if si_file is not None and si_file.filename:
        support_name = Path(si_file.filename).name
        if Path(support_name).suffix.lower() not in PROTOCOL_SUFFIXES:
            raise HTTPException(status_code=400, detail="Protocol Agent 暂不支持这种 SI 文件格式。")
        support_path = upload_dir / support_name
        with support_path.open("wb") as buffer:
            shutil.copyfileobj(si_file.file, buffer)

    job_store.update_job(job["job_id"], message="文献已上传，Protocol Agent 正在准备读取正文和 SI。")
    executor.submit(run_protocol_job, job_store, job["job_id"], paper_path, support_path, options)
    return RedirectResponse(url=request.url_for("job_status_page", job_id=job["job_id"]), status_code=303)


@app.post("/analyze")
async def analyze(
    request: Request,
    dataset: UploadFile = File(...),
    analysis_mode: str = Form("auto"),
    csv_orientation: str = Form("cells_by_rows"),
    species: str = Form("auto"),
    tissue_context: str = Form(""),
    celltypist_model: str = Form("auto"),
    tempo_condition_column: str = Form("auto"),
    tempo_cell_cycle_column: str = Form("auto"),
    tempo_perturbation_column: str = Form("auto"),
    tempo_spatial_key: str = Form("auto"),
    min_genes: int = Form(200),
    min_cells: int = Form(3),
    n_top_genes: int = Form(2000),
    n_neighbors: int = Form(15),
    n_pcs: int = Form(30),
    leiden_resolution: float = Form(0.6),
):
    filename = Path(dataset.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="没有选择数据文件。")

    if Path(filename).suffix.lower() not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail="暂不支持这种单细胞数据格式。")

    options = AnalysisOptions(
        analysis_mode=analysis_mode,
        csv_orientation=csv_orientation,
        species=species,
        tissue_context=tissue_context,
        celltypist_model=celltypist_model,
        tempo_condition_column=tempo_condition_column,
        tempo_cell_cycle_column=tempo_cell_cycle_column,
        tempo_perturbation_column=tempo_perturbation_column,
        tempo_spatial_key=tempo_spatial_key,
        min_genes=min_genes,
        min_cells=min_cells,
        n_top_genes=n_top_genes,
        n_neighbors=n_neighbors,
        n_pcs=n_pcs,
        leiden_resolution=leiden_resolution,
    )
    job = job_store.create_job(filename=filename, params={"analysis_type": "scrna", **options.to_dict()})

    upload_dir = SETTINGS.uploads_dir / job["job_id"]
    upload_dir.mkdir(parents=True, exist_ok=True)
    upload_path = upload_dir / filename

    with upload_path.open("wb") as buffer:
        shutil.copyfileobj(dataset.file, buffer)

    job_store.update_job(
        job["job_id"],
        message="文件已上传，分析即将开始。",
    )

    executor.submit(run_analysis_job, job_store, job["job_id"], upload_path, options)
    return RedirectResponse(url=request.url_for("job_status_page", job_id=job["job_id"]), status_code=303)


@app.post("/analyze/agent", name="analyze_agent")
async def analyze_agent(
    request: Request,
    primary_file: UploadFile = File(...),
    support_file: UploadFile | None = File(None),
    user_goal: str = Form(""),
    species: str = Form("auto"),
    tissue_context: str = Form(""),
    channel_names: str = Form("DAPI,CD3,CD68,EPCAM"),
):
    filename = Path(primary_file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="没有选择主数据文件。")
    if Path(filename).suffix.lower() not in AGENT_SUFFIXES:
        raise HTTPException(status_code=400, detail="Agent 暂不支持这种文件格式。")

    options = AgentOptions(
        user_goal=user_goal,
        species=species,
        tissue_context=tissue_context,
        channel_names=channel_names,
    )
    job = job_store.create_job(filename=filename, params={"analysis_type": "agent", **options.to_dict()})
    upload_dir = SETTINGS.uploads_dir / job["job_id"]
    upload_dir.mkdir(parents=True, exist_ok=True)
    primary_path = upload_dir / filename
    with primary_path.open("wb") as buffer:
        shutil.copyfileobj(primary_file.file, buffer)

    support_path = None
    if support_file is not None and support_file.filename:
        support_name = Path(support_file.filename).name
        support_path = upload_dir / support_name
        with support_path.open("wb") as buffer:
            shutil.copyfileobj(support_file.file, buffer)

    job_store.update_job(
        job["job_id"],
        message="文件已上传，Agent 准备自动判断分析路线。",
    )
    executor.submit(run_agent_job, job_store, job["job_id"], primary_path, support_path, options)
    return RedirectResponse(url=request.url_for("job_status_page", job_id=job["job_id"]), status_code=303)


@app.post("/analyze/proteomics")
async def analyze_proteomics(
    request: Request,
    matrix: UploadFile = File(...),
    metadata: UploadFile | None = File(None),
    matrix_orientation: str = Form("proteins_by_rows"),
    log_transform: str = Form("auto"),
    min_valid_fraction: float = Form(0.5),
    top_variable_proteins: int = Form(50),
    group_column: str = Form("group"),
):
    filename = Path(matrix.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="没有选择蛋白质组矩阵。")
    if Path(filename).suffix.lower() not in PROTEOMICS_SUFFIXES:
        raise HTTPException(status_code=400, detail="暂不支持这种蛋白质组矩阵格式。")

    options = ProteomicsOptions(
        matrix_orientation=matrix_orientation,
        log_transform=log_transform,
        min_valid_fraction=min_valid_fraction,
        top_variable_proteins=top_variable_proteins,
        group_column=group_column,
    )
    params = {"analysis_type": "proteomics", **options.to_dict()}
    job = job_store.create_job(filename=filename, params=params)

    upload_dir = SETTINGS.uploads_dir / job["job_id"]
    upload_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = upload_dir / filename
    with matrix_path.open("wb") as buffer:
        shutil.copyfileobj(matrix.file, buffer)

    metadata_path = None
    if metadata is not None and metadata.filename:
        metadata_filename = Path(metadata.filename).name
        if Path(metadata_filename).suffix.lower() not in PROTEOMICS_SUFFIXES:
            raise HTTPException(status_code=400, detail="暂不支持这种样本信息表格式。")
        metadata_path = upload_dir / metadata_filename
        with metadata_path.open("wb") as buffer:
            shutil.copyfileobj(metadata.file, buffer)

    job_store.update_job(
        job["job_id"],
        message="蛋白质组文件已上传，分析即将开始。",
    )

    executor.submit(run_proteomics_job, job_store, job["job_id"], matrix_path, metadata_path, options)
    return RedirectResponse(url=request.url_for("job_status_page", job_id=job["job_id"]), status_code=303)


@app.post("/analyze/imaging")
async def analyze_imaging(
    request: Request,
    image_data: UploadFile = File(...),
    channel_names: str = Form("DAPI,CD3,CD68,EPCAM"),
    segmentation_channel: int = Form(0),
    marker_threshold_percentile: float = Form(75.0),
    min_object_area: int = Form(80),
    n_clusters: int = Form(4),
):
    filename = Path(image_data.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="没有选择荧光图像文件。")
    if Path(filename).suffix.lower() not in IMAGE_SUFFIXES:
        raise HTTPException(status_code=400, detail="暂不支持这种图像格式。")

    options = ImagingOptions(
        channel_names=channel_names,
        segmentation_channel=segmentation_channel,
        marker_threshold_percentile=marker_threshold_percentile,
        min_object_area=min_object_area,
        n_clusters=n_clusters,
    )
    params = {"analysis_type": "imaging", **options.to_dict()}
    job = job_store.create_job(filename=filename, params=params)

    upload_dir = SETTINGS.uploads_dir / job["job_id"]
    upload_dir.mkdir(parents=True, exist_ok=True)
    image_path = upload_dir / filename
    with image_path.open("wb") as buffer:
        shutil.copyfileobj(image_data.file, buffer)

    job_store.update_job(
        job["job_id"],
        message="荧光图像已上传，形态学分析即将开始。",
    )

    executor.submit(run_imaging_job, job_store, job["job_id"], image_path, options)
    return RedirectResponse(url=request.url_for("job_status_page", job_id=job["job_id"]), status_code=303)


@app.get("/jobs/{job_id}", name="job_status_page")
async def job_status_page(request: Request, job_id: str):
    try:
        job = job_store.get_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return templates.TemplateResponse(
        request=request,
        name="job.html",
        context={
            "page_title": f"任务 {job_id}",
            "job": job,
            "run_passport": build_run_passport(job),
        },
    )


@app.get("/api/jobs/{job_id}")
async def job_status_api(job_id: str):
    try:
        return job_store.get_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/results/{job_id}")
async def results_page(request: Request, job_id: str):
    try:
        job = job_store.get_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if job["status"] != "completed":
        return RedirectResponse(url=request.url_for("job_status_page", job_id=job_id), status_code=303)

    artifacts = []
    for item in job.get("artifacts", []):
        artifacts.append(
            {
                **item,
                "url": request.url_for("output_file", job_id=job_id, artifact_name=item["filename"]),
            }
        )

    analysis_type = (job.get("summary") or {}).get("analysis_type", "scrna")
    if analysis_type == "protocol":
        protocol_path = job_store.artifacts_dir(job_id) / "protocol.json"
        protocol = json.loads(protocol_path.read_text(encoding="utf-8")) if protocol_path.exists() else {}
        return templates.TemplateResponse(
            request=request,
            name="protocol_results.html",
            context={
                "page_title": f"Protocol {job_id}",
                "job": job,
                "summary": job.get("summary", {}),
                "protocol": protocol,
                "artifacts": artifacts,
                "run_passport": build_run_passport(job),
            },
        )
    if analysis_type == "proteomics":
        primary_preview = read_csv_preview(job_store.artifacts_dir(job_id) / "top_variable_proteins.csv", 15)
        secondary_preview = read_csv_preview(job_store.artifacts_dir(job_id) / "differential_proteins.csv", 15)
        cluster_preview = []
    elif analysis_type == "imaging":
        primary_preview = read_csv_preview(job_store.artifacts_dir(job_id) / "image_cluster_annotations.csv", 15)
        secondary_preview = read_csv_preview(job_store.artifacts_dir(job_id) / "image_objects.csv", 12)
        cluster_preview = []
    else:
        primary_preview = read_csv_preview(job_store.artifacts_dir(job_id) / "markers_top10.csv", 15)
        secondary_preview = read_csv_preview(job_store.artifacts_dir(job_id) / "cell_metadata.csv", 12)
        cluster_preview = read_csv_preview(job_store.artifacts_dir(job_id) / "cluster_annotations.csv", 12)
    tempo_preview = read_csv_preview(job_store.artifacts_dir(job_id) / "tempo_cluster_state_summary.csv", 12)

    return templates.TemplateResponse(
        request=request,
        name="results.html",
        context={
            "page_title": f"结果 {job_id}",
            "job": job,
            "summary": job.get("summary", {}),
            "artifacts": artifacts,
            "analysis_type": analysis_type,
            "primary_preview": primary_preview,
            "secondary_preview": secondary_preview,
            "cluster_preview": cluster_preview,
            "tempo_preview": tempo_preview,
            "result_playbook": result_playbook(analysis_type),
            "run_passport": build_run_passport(job),
        },
    )


@app.get("/outputs/{job_id}/{artifact_name:path}", name="output_file")
async def output_file(job_id: str, artifact_name: str):
    artifacts_root = job_store.artifacts_dir(job_id).resolve()
    candidate = (artifacts_root / artifact_name).resolve()

    if not candidate.exists() or artifacts_root not in candidate.parents and candidate != artifacts_root:
        raise HTTPException(status_code=404, detail="没有找到该结果文件。")
    return FileResponse(candidate)


def read_csv_preview(path: Path, limit: int) -> list[dict[str, str]]:
    if not path.exists():
        return []
    frame = pd.read_csv(path).head(limit).fillna("")
    return frame.astype(str).to_dict(orient="records")


def summarize_job_for_history(job: dict) -> dict[str, str]:
    params = job.get("params") or {}
    summary = job.get("summary") or {}
    analysis_type = summary.get("analysis_type") or params.get("analysis_type", "scrna")
    labels = {
        "agent": "Agent 自动分析",
        "protocol": "Protocol Agent",
        "scrna": "单细胞 RNA-seq",
        "proteomics": "蛋白质组",
        "imaging": "荧光图像",
    }
    return {
        "job_id": job.get("job_id", ""),
        "filename": job.get("filename", ""),
        "status": job.get("status", ""),
        "progress": str(job.get("progress", 0)),
        "analysis_type": str(analysis_type),
        "analysis_label": labels.get(str(analysis_type), str(analysis_type)),
        "updated_at": str(job.get("updated_at") or job.get("created_at") or ""),
        "summary_hint": build_history_hint(job),
    }


def build_history_hint(job: dict) -> str:
    summary = job.get("summary") or {}
    if summary.get("analysis_type") == "protocol":
        return f"{summary.get('step_count', '?')} 个步骤，{summary.get('risk_count', '?')} 个待核对点"
    if summary.get("analysis_type") == "proteomics":
        return f"{summary.get('samples', '?')} 个样本，{summary.get('retained_proteins', '?')} 个蛋白"
    if summary.get("analysis_type") == "imaging":
        return f"{summary.get('images_processed', '?')} 张图，{summary.get('objects_detected', '?')} 个目标"
    if summary:
        return f"{summary.get('filtered_cells', '?')} 个细胞，{summary.get('clusters_detected', '?')} 个 cluster"
    return "等待结果生成"


def build_run_passport(job: dict) -> list[dict[str, str]]:
    params = job.get("params") or {}
    summary = job.get("summary") or {}
    analysis_type = summary.get("analysis_type") or params.get("analysis_type", "scrna")
    passport = [
        {"label": "任务号", "value": str(job.get("job_id", ""))},
        {"label": "数据文件", "value": str(job.get("filename", ""))},
        {"label": "分析类型", "value": str(analysis_type)},
        {"label": "状态", "value": str(job.get("status", ""))},
    ]
    interesting_keys = [
        "analysis_mode",
        "species",
        "tissue_context",
        "celltypist_model",
        "leiden_resolution",
        "n_neighbors",
        "n_pcs",
        "n_top_genes",
        "matrix_orientation",
        "log_transform",
        "min_valid_fraction",
        "top_variable_proteins",
        "channel_names",
        "segmentation_channel",
        "marker_threshold_percentile",
        "n_clusters",
        "project_goal",
        "organism",
        "sample_type",
        "scale",
    ]
    for key in interesting_keys:
        value = params.get(key)
        if value not in (None, ""):
            passport.append({"label": pretty_column(key), "value": str(value)})
    return passport


def pretty_column(column: str) -> str:
    mapping = {
        "group": "分组/Cluster",
        "object_id": "目标 ID",
        "image": "图像",
        "label": "分割编号",
        "area": "面积",
        "eccentricity": "偏心率",
        "solidity": "实心度",
        "perimeter": "周长",
        "major_axis_length": "长轴",
        "minor_axis_length": "短轴",
        "centroid_x": "中心 X",
        "centroid_y": "中心 Y",
        "circularity": "圆度",
        "pca_1": "PCA1",
        "pca_2": "PCA2",
        "marker_signature": "Marker 阳性组合",
        "marker_based_hint": "Marker 推断",
        "dominant_marker_signature": "主要 marker 组合",
        "candidate_cell_identity": "候选细胞身份",
        "morphology_annotation": "形态描述",
        "object_count": "目标数量",
        "names": "基因",
        "scores": "统计分数",
        "logfoldchanges": "logFC",
        "pvals": "P 值",
        "pvals_adj": "校正 P 值",
        "cluster": "Cluster",
        "marker_consensus_label": "Marker 数据库标签",
        "marker_confidence": "Marker 置信度",
        "celltypist_label": "CellTypist 标签",
        "celltypist_cluster_fraction": "CellTypist 占比",
        "final_label": "最终细胞类型",
        "annotation_basis": "注释依据",
        "analysis_mode": "分析模式",
        "tempo_state": "TEMPO 状态",
        "tempo_state_label": "TEMPO 状态标签",
        "tempo_state_basis": "TEMPO 判断依据",
        "public_marker_label": "公共 marker 候选",
        "top_condition": "主要条件",
        "top_condition_fraction": "主要条件占比",
        "top_cell_cycle": "主要细胞周期",
        "top_cell_cycle_fraction": "细胞周期占比",
        "top_perturbation": "主要扰动",
        "top_perturbation_fraction": "扰动占比",
        "top_markers": "Top marker",
        "median_total_counts": "counts 中位数",
        "median_n_genes": "基因数中位数",
        "median_volume": "体积中位数",
        "tempo_program_m6A_RNA_binding": "m6A/RNA 结合程序",
        "tempo_program_lncRNA_nuclear_retention": "lncRNA 核滞留程序",
        "tempo_program_RNA_processing_splicing": "RNA 加工/剪接程序",
        "tempo_program_cell_cycle_proliferation": "细胞周期程序",
        "tempo_program_early_response_matrix": "早期响应/基质程序",
        "protein": "蛋白",
        "variance": "方差",
        "group_a": "对照组",
        "group_b": "实验组",
        "mean_a": "对照均值",
        "mean_b": "实验均值",
        "log2_fc": "log2FC",
        "p_value": "P 值",
        "q_value": "q 值",
        "cell_id": "细胞 ID",
        "n_genes_by_counts": "检测基因数",
        "total_counts": "总 counts",
        "pct_counts_mt": "线粒体比例",
        "umap_1": "UMAP1",
        "umap_2": "UMAP2",
        "final_cell_type": "最终细胞类型",
        "analysis_type": "分析类型",
        "project_goal": "复现目标",
        "organism": "物种/体系",
        "sample_type": "样本类型",
        "scale": "计划规模",
        "user_goal": "分析目标",
        "channel_names": "通道名称",
        "species": "物种",
        "tissue_context": "组织背景",
        "celltypist_model": "参考模型",
        "leiden_resolution": "Leiden 分辨率",
        "n_neighbors": "邻居数",
        "n_pcs": "PCA 主成分",
        "n_top_genes": "高变基因数",
        "matrix_orientation": "矩阵方向",
        "log_transform": "对数转换",
        "min_valid_fraction": "最低有效比例",
        "top_variable_proteins": "可变蛋白数",
        "channel_names": "通道名称",
        "segmentation_channel": "分割通道",
        "marker_threshold_percentile": "Marker 阳性阈值",
        "n_clusters": "Cluster 数",
    }
    return mapping.get(column, column)
