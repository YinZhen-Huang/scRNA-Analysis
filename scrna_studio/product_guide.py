from __future__ import annotations

from typing import Any


def platform_patterns() -> list[dict[str, str]]:
    return [
        {
            "name": "Galaxy",
            "lesson": "把每次运行都留下历史和参数痕迹，方便复现。",
            "site_action": "新增任务历史页和运行护照，让用户知道自己跑过什么、参数是什么。",
            "url": "https://galaxyproject.org/",
        },
        {
            "name": "ASAP",
            "lesson": "单细胞分析要边跑边看，不能只给一个黑盒结果。",
            "site_action": "强化实时流程面板，把每一步正在做什么直接展示出来。",
            "url": "https://asap.epfl.ch/",
        },
        {
            "name": "CELLxGENE",
            "lesson": "探索体验要轻，用户应该快速知道数据里有哪些群体和线索。",
            "site_action": "增加结果解释、图表筛选和下一步建议，而不是只堆图片。",
            "url": "https://cellxgene.cziscience.com/",
        },
        {
            "name": "Broad Single Cell Portal",
            "lesson": "注释、差异分析和交互式查看要围绕生物问题组织。",
            "site_action": "用证据分级和问题模板帮助用户把结果转成可讨论的科研问题。",
            "url": "https://singlecell.broadinstitute.org/single_cell",
        },
        {
            "name": "GranatumX / iSEE",
            "lesson": "模块化和可调整参数很重要，既要默认能跑，也要允许高手细调。",
            "site_action": "新增智能预设按钮，保留手动参数，让新手和进阶用户都能用。",
            "url": "https://www.bioconductor.org/packages/release/bioc/html/iSEE.html",
        },
        {
            "name": "Omics Playground",
            "lesson": "多组学平台要把图、表、解释和报告组织成一个故事。",
            "site_action": "结果页增加论文化检查清单、下载导向和机制解释提醒。",
            "url": "https://bigomics.ch/omics-playground/",
        },
    ]


def optimization_rounds() -> list[dict[str, str]]:
    return [
        {
            "round": "01",
            "title": "智能入口",
            "body": "先问数据是什么，再推荐该走 RNA、蛋白质组、TEMPO-map 还是图像形态学路线。",
        },
        {
            "round": "02",
            "title": "智能预设",
            "body": "把常见场景做成一键参数组合：保守注释、高分辨率亚群、TEMPO 动力学、蛋白差异、图像聚类。",
        },
        {
            "round": "03",
            "title": "参数翻译",
            "body": "每个关键参数都用实验同学能理解的话解释：它在控制什么，什么时候该调大或调小。",
        },
        {
            "round": "04",
            "title": "可复现运行护照",
            "body": "每个任务展示文件名、类型、参数、状态和时间，之后复刻或改参数不会迷路。",
        },
        {
            "round": "05",
            "title": "任务历史",
            "body": "新增历史页面，能快速回到之前跑过的结果，不用翻文件夹找 job id。",
        },
        {
            "round": "06",
            "title": "流程可视化",
            "body": "保留并强化实时流程，让用户看见网站正在读矩阵、质控、聚类、注释和导出。",
        },
        {
            "round": "07",
            "title": "结果解释层",
            "body": "结果页不只展示图，还提示哪些结论比较稳、哪些只是候选线索。",
        },
        {
            "round": "08",
            "title": "图表筛选",
            "body": "结果图片支持按关键词筛选，UMAP、热图、火山图、动力学图不用混在一起找。",
        },
        {
            "round": "09",
            "title": "论文化清单",
            "body": "给出投稿前检查项：质控、批次、marker、统计阈值、文献复核和图注准备。",
        },
        {
            "round": "10",
            "title": "公共资源雷达",
            "body": "把参考库、方法库、Nature 空间组学代码追踪放到同一套导航里，后续更容易扩展。",
        },
    ]


def analysis_tracks() -> list[dict[str, str]]:
    return [
        {
            "key": "scrna",
            "title": "我有单细胞 RNA-seq",
            "best_for": "h5ad、10x、loom、表达矩阵",
            "promise": "输出 QC、UMAP、Leiden cluster、marker、小提琴图、dot plot、注释候选和 h5ad。",
            "hint": "如果你最关心细胞类型，就从这里开始。",
        },
        {
            "key": "tempo",
            "title": "我有 TEMPO-map / pulse-chase",
            "best_for": "带 condition、wash、cell cycle、空间坐标的 RNA 数据",
            "promise": "输出动力学状态、条件组成、RNA 程序、伪时间、空间邻域和亚群解释。",
            "hint": "如果你要复刻 TEMPO-map，官方参数到手后走这条路线。",
        },
        {
            "key": "proteomics",
            "title": "我有蛋白质组表格",
            "best_for": "蛋白强度矩阵，可选样本分组表",
            "promise": "输出 PCA、缺失率、相关性热图、可变蛋白热图、差异蛋白和火山图。",
            "hint": "如果你想找差异蛋白或时间趋势，用这个入口。",
        },
        {
            "key": "imaging",
            "title": "我有荧光图像",
            "best_for": "tif、png、jpg、多通道图或 ZIP",
            "promise": "输出分割叠加图、形态特征、marker 阳性组合、PCA 和形态 cluster。",
            "hint": "如果你想从图像里看表型差异，用这个入口。",
        },
    ]


def smart_presets() -> dict[str, list[dict[str, Any]]]:
    return {
        "scrna": [
            {
                "name": "稳健第一版",
                "description": "先少冒险，适合第一次看数据质量和大类群。",
                "values": {
                    "analysis_mode": "standard_scrna",
                    "min_genes": 200,
                    "min_cells": 3,
                    "n_top_genes": 2000,
                    "n_neighbors": 15,
                    "n_pcs": 30,
                    "leiden_resolution": 0.6,
                },
            },
            {
                "name": "细分亚群",
                "description": "更愿意拆出小群体，适合免疫亚群、肿瘤异质性或发育轨迹探索。",
                "values": {
                    "analysis_mode": "standard_scrna",
                    "min_genes": 150,
                    "min_cells": 5,
                    "n_top_genes": 3000,
                    "n_neighbors": 12,
                    "n_pcs": 40,
                    "leiden_resolution": 1.2,
                },
            },
            {
                "name": "TEMPO 动力学",
                "description": "优先保留 pulse/wash、细胞周期和空间信息，适合 TEMPO-map 复刻前的探索。",
                "values": {
                    "analysis_mode": "tempo_map",
                    "celltypist_model": "none",
                    "min_genes": 80,
                    "min_cells": 10,
                    "n_top_genes": 1200,
                    "n_neighbors": 10,
                    "n_pcs": 30,
                    "leiden_resolution": 1.35,
                    "tempo_condition_column": "condition",
                    "tempo_cell_cycle_column": "cell_cycle",
                    "tempo_perturbation_column": "KD_label",
                    "tempo_spatial_key": "spatial_xyz",
                },
            },
        ],
        "proteomics": [
            {
                "name": "蛋白质组第一版",
                "description": "先做 PCA、缺失率、相关性和可变蛋白热图。",
                "values": {
                    "matrix_orientation": "proteins_by_rows",
                    "log_transform": "auto",
                    "min_valid_fraction": 0.5,
                    "top_variable_proteins": 50,
                    "group_column": "group",
                },
            },
            {
                "name": "严格差异蛋白",
                "description": "提高保留门槛，适合样本质量较好、希望结果更稳的时候。",
                "values": {
                    "matrix_orientation": "proteins_by_rows",
                    "log_transform": "auto",
                    "min_valid_fraction": 0.7,
                    "top_variable_proteins": 80,
                    "group_column": "group",
                },
            },
        ],
        "imaging": [
            {
                "name": "荧光图像第一版",
                "description": "适合 DAPI 清楚、想先看分割是否靠谱。",
                "values": {
                    "channel_names": "DAPI,CD3,CD68,EPCAM",
                    "segmentation_channel": 0,
                    "marker_threshold_percentile": 75,
                    "min_object_area": 80,
                    "n_clusters": 4,
                },
            },
            {
                "name": "更细形态聚类",
                "description": "适合目标数量多、形态差异明显，想拆出更多表型。",
                "values": {
                    "channel_names": "DAPI,CD3,CD68,EPCAM",
                    "segmentation_channel": 0,
                    "marker_threshold_percentile": 80,
                    "min_object_area": 60,
                    "n_clusters": 7,
                },
            },
        ],
    }


def result_playbook(analysis_type: str | None) -> dict[str, list[str]]:
    if analysis_type == "proteomics":
        return {
            "first_read": [
                "先看 PCA：组间是否分开，是否有离群样本。",
                "再看缺失率和相关性：样本质量不稳时，不要急着解释火山图。",
                "最后看差异蛋白：优先关注高效应量、低 q 值、且有通路背景的蛋白。",
            ],
            "publication_checklist": [
                "确认样本分组、批次和重复数写清楚。",
                "确认 log 转换和缺失值处理方式可以在方法学里复述。",
                "差异蛋白最好接 GO、Reactome、UniProt 或文献解释。",
            ],
        }
    if analysis_type == "imaging":
        return {
            "first_read": [
                "先看分割叠加图：如果切错了，后面的聚类都要暂缓解释。",
                "再看形态 PCA：是否有明显形态群体或处理组偏移。",
                "最后看 marker 阳性组合：形态注释最好和通道 marker 一起判断。",
            ],
            "publication_checklist": [
                "保留原图、分割叠加图和参数，方便复核。",
                "形态 cluster 不等于细胞类型，最好用 marker 或人工标注支撑。",
                "如果要写机制，建议补充代表性视野和定量统计。",
            ],
        }
    return {
        "first_read": [
            "先看 QC：低质量细胞、线粒体比例和 counts 分布是否合理。",
            "再看 UMAP 和 cluster：群体是否稳定，是否被批次或样本来源主导。",
            "最后看 marker 和注释：公共数据库结果是候选，不是最终判决。",
        ],
        "publication_checklist": [
            "确认过滤阈值、归一化、高变基因、PCA、邻居数和聚类分辨率可复述。",
            "每个关键 cluster 至少用 marker、数据库、文献和实验背景交叉确认。",
            "如果是 TEMPO-map，优先写动力学状态亚群，不要硬写组织细胞类型。",
        ],
    }
