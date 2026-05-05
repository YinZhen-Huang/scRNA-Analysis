from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import SETTINGS


METHOD_LIBRARY: list[dict[str, Any]] = [
    {
        "category": "论文级绘图与结果表达",
        "name": "nature-skills",
        "repo": "Yuan1z0825/nature-skills",
        "url": "https://github.com/Yuan1z0825/nature-skills",
        "paper": "GitHub community skill collection for Nature-standard academic figures, prose, data availability and paper-to-PPT workflows",
        "site_role": "已克隆到 D 盘并接入 Agent 包登记表；后续用于辅助 UMAP、热图、火山图、空间图像拼版、图注和可编辑 SVG/300 dpi PNG 导出规范。",
        "status": "integrated",
    },
    {
        "category": "TEMPO-map 与 RNA 动力学",
        "name": "TEMPOmap",
        "repo": "wanglab-broad/TEMPOmap",
        "url": "https://github.com/wanglab-broad/TEMPOmap",
        "paper": "Nature Methods 2023: Spatiotemporally resolved transcriptomics reveals the subcellular RNA kinetic landscape",
        "site_role": "已接入网站：pulse/wash 状态识别、RNA 程序、空间坐标、伪动力学趋势；官方 R/Python/MATLAB 工作流保留为可追溯来源。",
        "status": "integrated",
    },
    {
        "category": "单细胞 RNA-seq 常用库",
        "name": "Scanpy",
        "repo": "scverse/scanpy",
        "url": "https://github.com/scverse/scanpy",
        "paper": "Genome Biology 2018; scverse ecosystem",
        "site_role": "网站单细胞主流程使用思想：QC、HVG、PCA、邻居图、UMAP、Leiden、marker。",
        "status": "core",
    },
    {
        "category": "单细胞 RNA-seq 常用库",
        "name": "Seurat",
        "repo": "satijalab/seurat",
        "url": "https://github.com/satijalab/seurat",
        "paper": "Nature Biotechnology / Cell 系列单细胞分析生态",
        "site_role": "作为 R 生态参考：整合、锚点映射、Azimuth reference mapping。",
        "status": "reference",
    },
    {
        "category": "单细胞 RNA-seq 常用库",
        "name": "scvi-tools",
        "repo": "scverse/scvi-tools",
        "url": "https://github.com/scverse/scvi-tools",
        "paper": "Nature Methods / Nature Biotechnology 相关深度生成模型生态",
        "site_role": "下一步可接入批次校正、参考映射、总变分模型、空间去卷积模型。",
        "status": "planned",
    },
    {
        "category": "单细胞 RNA-seq 常用库",
        "name": "CellTypist",
        "repo": "Teichlab/celltypist",
        "url": "https://github.com/Teichlab/celltypist",
        "paper": "Science / Nature 系列 atlas 常用自动注释工具",
        "site_role": "已接入：可选预训练模型做细胞类型辅助注释。",
        "status": "integrated",
    },
    {
        "category": "空间转录组基础分析",
        "name": "Squidpy",
        "repo": "scverse/squidpy",
        "url": "https://github.com/scverse/squidpy",
        "paper": "Nature Methods 2022: Squidpy",
        "site_role": "下一步接入空间邻域、空间自相关、ligand-receptor 空间模式。",
        "status": "planned",
    },
    {
        "category": "空间转录组基础分析",
        "name": "Giotto",
        "repo": "drieslab/Giotto",
        "url": "https://github.com/drieslab/Giotto",
        "paper": "Nature Methods 2021: Giotto",
        "site_role": "作为空间表达、空间网络、可视化和交互式分析参考。",
        "status": "reference",
    },
    {
        "category": "空间转录组基础分析",
        "name": "stLearn",
        "repo": "BiomedicalMachineLearning/stLearn",
        "url": "https://github.com/BiomedicalMachineLearning/stLearn",
        "paper": "Nature Communications 2020: stLearn",
        "site_role": "作为空间形态图像特征和表达联合分析参考。",
        "status": "planned",
    },
    {
        "category": "空间转录组基础分析",
        "name": "SpatialData",
        "repo": "scverse/spatialdata",
        "url": "https://github.com/scverse/spatialdata",
        "paper": "Nature Methods / scverse spatial ecosystem",
        "site_role": "下一步用于统一 OME-NGFF、图像、分割、点和表达矩阵对象。",
        "status": "planned",
    },
    {
        "category": "空间聚类与空间变异基因",
        "name": "SpaGCN",
        "repo": "jianhuupenn/SpaGCN",
        "url": "https://github.com/jianhuupenn/SpaGCN",
        "paper": "Nature Methods 2021: SpaGCN",
        "site_role": "可用于组织切片空间域识别和组织学图像辅助聚类。",
        "status": "planned",
    },
    {
        "category": "空间聚类与空间变异基因",
        "name": "SpatialDE",
        "repo": "Teichlab/SpatialDE",
        "url": "https://github.com/Teichlab/SpatialDE",
        "paper": "Nature Methods 2018: SpatialDE",
        "site_role": "空间变异基因检测参考，可扩展成网站的 SVG/空间 marker 模块。",
        "status": "reference",
    },
    {
        "category": "空间聚类与空间变异基因",
        "name": "SPARK",
        "repo": "xzhoulab/SPARK",
        "url": "https://github.com/xzhoulab/SPARK",
        "paper": "Nature Methods 2020: SPARK",
        "site_role": "空间表达模式统计检验参考。",
        "status": "reference",
    },
    {
        "category": "空间聚类与空间变异基因",
        "name": "GraphST",
        "repo": "JinmiaoChenLab/GraphST",
        "url": "https://github.com/JinmiaoChenLab/GraphST",
        "paper": "Nature Communications 2023: GraphST",
        "site_role": "图神经网络空间聚类和多切片整合参考。",
        "status": "planned",
    },
    {
        "category": "空间反卷积与细胞定位",
        "name": "cell2location",
        "repo": "BayraktarLab/cell2location",
        "url": "https://github.com/BayraktarLab/cell2location",
        "paper": "Nature Biotechnology 2022: cell2location",
        "site_role": "下一步可用于空间转录组 spot 的细胞类型丰度推断。",
        "status": "planned",
    },
    {
        "category": "空间反卷积与细胞定位",
        "name": "Tangram",
        "repo": "broadinstitute/Tangram",
        "url": "https://github.com/broadinstitute/Tangram",
        "paper": "Nature Methods 2021: Tangram",
        "site_role": "可把单细胞表达映射到空间位置，用于 scRNA + spatial 联合分析。",
        "status": "planned",
    },
    {
        "category": "空间反卷积与细胞定位",
        "name": "spacexr / RCTD",
        "repo": "dmcable/spacexr",
        "url": "https://github.com/dmcable/spacexr",
        "paper": "Nature Biotechnology 2022: RCTD / spacexr",
        "site_role": "空间 spot 细胞类型去卷积参考。",
        "status": "reference",
    },
    {
        "category": "空间反卷积与细胞定位",
        "name": "STdeconvolve",
        "repo": "JEFworks-Lab/STdeconvolve",
        "url": "https://github.com/JEFworks-Lab/STdeconvolve",
        "paper": "Nature Communications / Bioconductor spatial deconvolution ecosystem",
        "site_role": "无参考去卷积方法参考。",
        "status": "reference",
    },
    {
        "category": "空间对齐与多切片整合",
        "name": "PASTE",
        "repo": "raphael-group/paste",
        "url": "https://github.com/raphael-group/paste",
        "paper": "Nature Methods 2022: PASTE",
        "site_role": "多张空间切片对齐与整合参考。",
        "status": "planned",
    },
    {
        "category": "空间对齐与多切片整合",
        "name": "novoSpaRc",
        "repo": "rajewsky-lab/novosparc",
        "url": "https://github.com/rajewsky-lab/novosparc",
        "paper": "Nature Protocols / Nature Methods spatial reconstruction ecosystem",
        "site_role": "从单细胞表达重建空间组织结构的参考方法。",
        "status": "reference",
    },
    {
        "category": "空间互作与微环境",
        "name": "COMMOT",
        "repo": "zcang/COMMOT",
        "url": "https://github.com/zcang/COMMOT",
        "paper": "Nature Methods 2023: COMMOT",
        "site_role": "空间细胞通讯和信号方向推断参考。",
        "status": "planned",
    },
    {
        "category": "空间互作与微环境",
        "name": "MISTy",
        "repo": "saezlab/mistyR",
        "url": "https://github.com/saezlab/mistyR",
        "paper": "Nature Biotechnology / spatial multi-view modeling ecosystem",
        "site_role": "空间多视角微环境建模参考。",
        "status": "reference",
    },
    {
        "category": "空间互作与微环境",
        "name": "CellChat",
        "repo": "sqjin/CellChat",
        "url": "https://github.com/sqjin/CellChat",
        "paper": "Nature Communications 2021: CellChat",
        "site_role": "配体-受体通讯分析，可与空间邻域结合。",
        "status": "planned",
    },
    {
        "category": "图像组学与形态学",
        "name": "Cellpose",
        "repo": "MouseLand/cellpose",
        "url": "https://github.com/MouseLand/cellpose",
        "paper": "Nature Methods 2021: Cellpose",
        "site_role": "下一步替换/增强当前 Otsu+Watershed 图像分割。",
        "status": "planned",
    },
    {
        "category": "图像组学与形态学",
        "name": "StarDist",
        "repo": "stardist/stardist",
        "url": "https://github.com/stardist/stardist",
        "paper": "Medical Image Analysis / Nature Methods 生态常用核分割",
        "site_role": "细胞核分割增强参考。",
        "status": "reference",
    },
    {
        "category": "图像组学与形态学",
        "name": "CellProfiler",
        "repo": "CellProfiler/CellProfiler",
        "url": "https://github.com/CellProfiler/CellProfiler",
        "paper": "Nature Methods 2006; high-content imaging ecosystem",
        "site_role": "形态学特征工程参考，可扩展当前图像分析特征。",
        "status": "reference",
    },
    {
        "category": "图像组学与形态学",
        "name": "pycytominer",
        "repo": "cytomining/pycytominer",
        "url": "https://github.com/cytomining/pycytominer",
        "paper": "Cell Painting / morphology profiling ecosystem",
        "site_role": "批次校正、特征标准化和形态表型聚类参考。",
        "status": "planned",
    },
    {
        "category": "原位测序与高复用成像",
        "name": "MERlin",
        "repo": "ZhuangLab/MERlin",
        "url": "https://github.com/ZhuangLab/MERlin",
        "paper": "MERFISH / Nature Methods ecosystem",
        "site_role": "高复用原位成像转录组处理参考。",
        "status": "reference",
    },
    {
        "category": "原位测序与高复用成像",
        "name": "Stereopy",
        "repo": "STOmics/Stereopy",
        "url": "https://github.com/STOmics/Stereopy",
        "paper": "Stereo-seq / Nature Biotechnology ecosystem",
        "site_role": "大视野空间转录组分析参考。",
        "status": "planned",
    },
]


LITERATURE_PAPERS: list[dict[str, Any]] = [
    {
        "method": "Patho-DBiT",
        "paper": "Patho-DBiT spatial multi-omics, Cell 2024",
        "local_pdf": r"C:\Users\14090\Desktop\2024-cell-樊-Patho-DBIT.pdf",
        "si_url": "https://www.cell.com/",
        "github": "https://github.com/Zhiliang-Bai/Patho-DBiT",
        "local_repo": "third_party/literature_methods/Patho-DBiT",
        "core_algorithms": [
            "spatial RNA dynamics",
            "spatial alternative splicing",
            "spatial A-to-I RNA editing",
            "spatial variant analysis",
            "non-coding RNA mapping",
            "pixel/coordinate visualization",
        ],
        "website_integration": "已抽象为文献空间算法层：空间 QC、邻域富集、空间梯度、biotype 接口；原始仓库已浅克隆。",
        "status": "integrated-core",
    },
    {
        "method": "snRandom-seq / smRandom-seq",
        "paper": "Nature Communications 2023 snRandom/smRandom-seq related random-primer workflow",
        "local_pdf": r"C:\Users\14090\Desktop\2023-NC-snRandom-seq-王永成.pdf",
        "si_url": "https://www.nature.com/",
        "github": "https://github.com/wanglab2023/smRandom-seq",
        "local_repo": "third_party/literature_methods/smRandom-seq",
        "core_algorithms": [
            "technical reproducibility",
            "gene-expression correlation",
            "GO enrichment",
            "random-primer total-RNA style capture assessment",
        ],
        "website_integration": "已接入 biotype/随机引物捕获摘要接口；若输入含 gene_biotype、intronic/unspliced 元数据会自动导出。",
        "status": "integrated-interface",
    },
    {
        "method": "Mouse organogenesis Stereo-seq atlas",
        "paper": "Spatiotemporal transcriptomic atlas of mouse organogenesis using DNA nanoball-patterned arrays, Cell 2022",
        "local_pdf": r"C:\Users\14090\Desktop\赵美娟2022-cell-Spatiotemporal transcriptomic atlas of mouse organogenesis using DNA nanoball-patterned arrays.pdf",
        "si_url": "https://www.cell.com/",
        "github": "https://github.com/STOmics/Stereopy",
        "local_repo": "third_party/literature_methods/Stereopy",
        "core_algorithms": [
            "large-field spatial QC",
            "spatial domain discovery",
            "spatiotemporal gradient genes",
            "cell-type annotation across developmental stages",
        ],
        "website_integration": "已抽象为空间 QC 网格、空间域聚类、空间梯度基因和空间自相关基因模块。",
        "status": "integrated-core",
    },
    {
        "method": "SPTEdU-seq",
        "paper": "SPTEdU-seq, Cell Stem Cell 2026",
        "local_pdf": r"C:\Users\14090\Desktop\SPTEdU-seq-2026-CELL stem cell.pdf",
        "si_url": "https://www.cell.com/cell-stem-cell/",
        "github": "https://github.com/AritaZ-hang/SPTEdU-seq",
        "local_repo": "third_party/literature_methods/SPTEdU-seq",
        "core_algorithms": [
            "GMM filtering",
            "barcode-level clustering",
            "RCTD deconvolution",
            "co-embedding with scRNA references",
            "Velocyto/scVelo RNA velocity",
            "EdU/time label summarization",
        ],
        "website_integration": "已接入 EdU/time 元数据摘要、RNA 动力学接口、空间域和邻域分析；官方脚本已浅克隆。",
        "status": "integrated-interface",
    },
    {
        "method": "Spatial Transcriptomics",
        "paper": "Visualization and analysis of gene expression in tissue sections by spatial transcriptomics, Science 2016",
        "local_pdf": r"C:\Users\14090\Desktop\梁点一2016-science-Visualization and analysis of gene expression in tissue sections by spatial transccriptomics.pdf",
        "si_url": "https://www.science.org/doi/10.1126/science.aaf2403",
        "github": "https://github.com/SpatialTranscriptomicsResearch/st_pipeline",
        "local_repo": "third_party/literature_methods/ST_pipeline",
        "core_algorithms": [
            "barcode demultiplexing",
            "spot coordinate matrix generation",
            "tissue-section expression visualization",
            "spatial gene expression heatmaps",
        ],
        "website_integration": "已抽象为空间坐标统一导出、空间 QC 网格和空间表达模式筛选。",
        "status": "integrated-core",
    },
    {
        "method": "Stereo-seq",
        "paper": "Stereo-seq, Cell 2022",
        "local_pdf": r"C:\Users\14090\Desktop\2022-Cell-Stereoseq.pdf",
        "si_url": "https://www.cell.com/",
        "github": "https://github.com/STOmics/SAW",
        "local_repo": "third_party/literature_methods/SAW",
        "core_algorithms": [
            "DNA nanoball coordinate registration",
            "large-scale spatial expression matrix generation",
            "image/tissue registration",
            "spatial clustering and visualization",
        ],
        "website_integration": "已接入 Stereopy/SAW 生态链接，本网站实现轻量空间域、空间 QC 和空间变异基因 proxy。",
        "status": "integrated-core",
    },
    {
        "method": "Decoder-seq",
        "paper": "Decoder-seq, Nature Methods 2024",
        "local_pdf": r"C:\Users\14090\Desktop\2024-NatureMethods-Decoderseq.pdf",
        "si_url": "https://www.nature.com/nmeth/",
        "github": "not-found-official; SPTEdU benchmark contains Decoder realignment scripts",
        "local_repo": "third_party/literature_methods/SPTEdU-seq/Benchmark/Realign_Techs/Decoder",
        "core_algorithms": [
            "random-primer / expanded RNA capture benchmarking",
            "biotype composition",
            "technical realignment",
            "cross-technology comparison",
        ],
        "website_integration": "未发现稳定官方 GitHub；已把可复用思想接成 biotype 捕获摘要和 cross-tech benchmark 接口。",
        "status": "reference-interface",
    },
    {
        "method": "DBiT-seq",
        "paper": "High-Spatial-Resolution Multi-Omics Sequencing via deterministic barcoding in tissue, Cell 2020",
        "local_pdf": r"C:\Users\14090\Desktop\2020-cell-High-Spatial-Resolution Multi-Omics Sequencing via deterministic barcoding in tissue.pdf",
        "si_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC8024093/",
        "github": "https://github.com/MingyuYang-Yale/DBiT-seq",
        "local_repo": "third_party/literature_methods/DBiT-seq",
        "core_algorithms": [
            "deterministic barcode extraction",
            "spatial matrix preprocessing",
            "image alignment",
            "spatial differential expression",
            "pattern detection",
            "clustering and t-SNE visualization",
        ],
        "website_integration": "已抽象为空间 QC、空间域聚类、空间差异/自相关 proxy 和空间模式基因筛选。",
        "status": "integrated-core",
    },
]


def method_library() -> list[dict[str, Any]]:
    cached = load_method_cache()
    if not cached:
        return METHOD_LIBRARY

    by_repo = {item.get("repo"): item for item in cached if item.get("repo")}
    merged: list[dict[str, Any]] = []
    for item in METHOD_LIBRARY:
        cache_item = by_repo.get(item.get("repo"), {})
        merged.append({**item, **{k: v for k, v in cache_item.items() if v not in (None, "")}})
    return merged


def method_groups() -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in method_library():
        grouped[item["category"]].append(item)
    return dict(grouped)


def method_summary() -> dict[str, Any]:
    methods = method_library()
    grouped = method_groups()
    integrated = sum(1 for item in methods if item.get("status") == "integrated")
    planned = sum(1 for item in methods if item.get("status") == "planned")
    return {
        "total": len(methods),
        "integrated": integrated,
        "planned": planned,
        "categories": [{"name": name, "count": len(items)} for name, items in grouped.items()],
        "last_updated": load_method_cache_meta().get("updated_at", "尚未运行自动更新"),
    }


def nature_discovery_records(limit: int = 18) -> list[dict[str, Any]]:
    payload = load_nature_discovery()
    records = payload.get("records", [])
    return records[:limit]


def nature_discovery_summary() -> dict[str, Any]:
    payload = load_nature_discovery()
    meta = payload.get("meta", {})
    records = payload.get("records", [])
    with_code = [item for item in records if item.get("github_matches")]
    high_confidence = [item for item in records if item.get("confidence") == "high"]
    return {
        "total": len(records),
        "with_code": len(with_code),
        "high_confidence": len(high_confidence),
        "last_updated": meta.get("updated_at", "尚未运行自动发现"),
        "source": meta.get("source", "Crossref + GitHub REST API"),
        "query_terms": meta.get("query_terms", []),
        "cache_path": str(nature_discovery_path()),
    }


def literature_papers() -> list[dict[str, Any]]:
    return LITERATURE_PAPERS


def literature_summary() -> dict[str, Any]:
    repos = [item for item in LITERATURE_PAPERS if item.get("github") and not str(item.get("github")).startswith("not-found")]
    integrated = [item for item in LITERATURE_PAPERS if "integrated" in item.get("status", "")]
    return {
        "total": len(LITERATURE_PAPERS),
        "github_repos": len(repos),
        "integrated": len(integrated),
        "local_repos": len([item for item in LITERATURE_PAPERS if item.get("local_repo")]),
    }


def load_nature_discovery() -> dict[str, Any]:
    path = nature_discovery_path()
    if not path.exists():
        return {"meta": {}, "records": []}
    return json.loads(path.read_text(encoding="utf-8"))


def load_method_cache() -> list[dict[str, Any]]:
    path = method_cache_path()
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("methods", [])


def load_method_cache_meta() -> dict[str, Any]:
    path = method_cache_path()
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("meta", {})


def method_cache_path() -> Path:
    return SETTINGS.data_dir / "method_library_cache.json"


def nature_discovery_path() -> Path:
    return SETTINGS.data_dir / "nature_spatial_discovery_cache.json"
