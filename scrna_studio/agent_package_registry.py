from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any


AGENT_PACKAGE_ROOT = Path("D:/14090/agent_packages")
OFFICIAL_DATA_ROOT = Path("D:/14090/TEMPOmap_official_data")


AGENT_PACKAGES: list[dict[str, Any]] = [
    {
        "category": "publication_plotting",
        "name": "nature-skills",
        "source": "https://github.com/Yuan1z0825/nature-skills",
        "local_path": str(AGENT_PACKAGE_ROOT / "nature-skills"),
        "status": "installed_in_agent",
        "agent_role": "为 Agent 的论文级绘图、图注组织、数据可用性说明和文献汇报提供规则库。优先使用 nature-figure 辅助生成可编辑 SVG 和 300 dpi PNG。",
        "call_policy": "作为绘图与写作规则库调用，不直接替代统计分析；正式发文章前仍要人工核对图注、统计检验和期刊格式。",
    },
    {
        "category": "tempo_reproduction",
        "name": "TEMPOmap official repository",
        "source": "https://github.com/wanglab-broad/TEMPOmap",
        "local_path": str(Path("C:/Users/14090/Documents/New project/third_party/TEMPOmap")),
        "status": "mirrored_reference",
        "agent_role": "为 TEMPOmap 复现、RNA 动力学、pulse-chase 分组、PHATE/UMAP 与核/胞质定位分析提供官方代码参考。",
        "call_policy": "网站默认运行抽取后的安全 Python/R 思想层；完整 MATLAB .mlx 需要授权 MATLAB 环境。",
    },
    {
        "category": "imaging",
        "name": "CellProfiler",
        "source": "https://github.com/CellProfiler/CellProfiler",
        "local_path": str(Path("D:/14090/CellProfiler-4.2.8")),
        "installer_path": str(OFFICIAL_DATA_ROOT / "tools" / "CellProfiler-Windows-4.2.8.exe"),
        "status": "installer_downloaded_gui_install_needed",
        "agent_role": "用于后续把荧光图像形态学分析升级到高内涵特征提取、批量图像质控和 Cell Painting 风格特征矩阵。",
        "call_policy": "安装器已下载到 D 盘；当前静默安装返回 ExitCode=2，需图形界面/管理员授权确认后才能完整运行。",
    },
    {
        "category": "matlab",
        "name": "MATLAB",
        "source": "https://www.mathworks.com/help/install/install-products.html",
        "local_path": str(Path("D:/14090/MATLAB")),
        "status": "license_login_required",
        "agent_role": "用于 1:1 运行 TEMPOmap 官方 .mlx 图像处理流程和可能依赖 MATLAB 的论文复现代码。",
        "call_policy": "完整 MATLAB 需要 MathWorks Account 和学校/个人许可证；Agent 只能准备安装位置和复现脚本，不能绕过授权登录。",
    },
    {
        "category": "scrna_spatial",
        "name": "cell2location",
        "source": "https://github.com/BayraktarLab/cell2location",
        "local_path": "Python environment package",
        "status": "priority_module_configured",
        "agent_role": "单细胞/空间 RNA-seq 分析优先做细胞类型 abundance / deconvolution 准备度，并在有空间 spot 与参考 scRNA 时升级为正式模型。",
        "call_policy": "快速交互时先输出 abundance proxy；正式论文分析建议使用完整 Bayesian 模型并保留训练日志。",
    },
    {
        "category": "spatial_methods",
        "name": "Literature method mirrors",
        "source": "DBiT-seq / Stereo-seq / Patho-DBiT / snRandom-seq / SPTEdU-seq / ST pipeline",
        "local_path": str(Path("C:/Users/14090/Documents/New project/third_party/literature_methods")),
        "status": "curated_reference_pool",
        "agent_role": "为空间坐标检测、空间聚类、空间差异模式、邻域特征、组织区域和多组学整合提供方法思想库。",
        "call_policy": "不机械套用单篇论文；Agent 会挑选可复用思想组合成更稳的通用流程。",
    },
]


def agent_packages() -> list[dict[str, Any]]:
    return AGENT_PACKAGES


def package_groups() -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in AGENT_PACKAGES:
        grouped[item["category"]].append(item)
    return dict(grouped)


def package_summary() -> dict[str, Any]:
    return {
        "total": len(AGENT_PACKAGES),
        "ready": sum(
            1
            for item in AGENT_PACKAGES
            if item["status"] in {"installed_in_agent", "cloned_to_d_drive", "mirrored_reference", "priority_module_configured", "curated_reference_pool"}
        ),
        "needs_auth": sum(1 for item in AGENT_PACKAGES if "required" in item["status"] or "needed" in item["status"]),
        "d_drive_root": str(AGENT_PACKAGE_ROOT),
    }
