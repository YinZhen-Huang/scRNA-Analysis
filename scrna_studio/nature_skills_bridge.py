from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .agent_package_registry import AGENT_PACKAGE_ROOT
from .jobs import JobStore


NATURE_SKILLS_DIR = AGENT_PACKAGE_ROOT / "nature-skills"


def nature_skills_status() -> dict[str, Any]:
    skill_files = {
        "nature-figure": NATURE_SKILLS_DIR / "nature-figure" / "SKILL.md",
        "nature-polishing": NATURE_SKILLS_DIR / "nature-polishing" / "SKILL.md",
        "nature-data": NATURE_SKILLS_DIR / "nature-data" / "SKILL.md",
        "nature-paper2ppt": NATURE_SKILLS_DIR / "nature-paper2ppt" / "SKILL.md",
    }
    return {
        "package": "nature-skills",
        "source": "https://github.com/Yuan1z0825/nature-skills",
        "local_path": str(NATURE_SKILLS_DIR),
        "available": NATURE_SKILLS_DIR.exists(),
        "skills": {name: {"path": str(path), "available": path.exists()} for name, path in skill_files.items()},
    }


def attach_nature_figure_guidance(
    job_store: JobStore,
    job_id: str,
    summary: dict[str, Any],
    artifacts: list[dict[str, str]],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    artifacts_dir = job_store.artifacts_dir(job_id)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    status = nature_skills_status()
    analysis_type = str(summary.get("analysis_type") or summary.get("agent", {}).get("analysis_type") or "agent")
    figure_files = [
        item.get("filename", "")
        for item in artifacts
        if str(item.get("filename", "")).lower().endswith((".png", ".jpg", ".jpeg", ".svg", ".pdf"))
    ]

    guidance_path = artifacts_dir / "nature_figure_guidance.md"
    guidance_path.write_text(
        render_guidance(job_id=job_id, analysis_type=analysis_type, status=status, figure_files=figure_files),
        encoding="utf-8",
    )
    status["guidance_file"] = "nature_figure_guidance.md"
    status["figure_artifact_count"] = len(figure_files)
    summary["nature_skills"] = status
    (artifacts_dir / "nature_skills_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    artifacts.append(
        {
            "label": "nature-skills 绘图建议",
            "filename": "nature_figure_guidance.md",
            "kind": "download",
            "description": "根据 nature-skills/nature-figure 规则生成的论文级绘图整理建议，用于判断哪些图适合主图、补图和进一步润色。",
        }
    )
    artifacts.append(
        {
            "label": "nature-skills 状态",
            "filename": "nature_skills_status.json",
            "kind": "download",
            "description": "记录 nature-skills 的本地安装路径、可用 skill 文件和本次图表数量。",
        }
    )
    return summary, artifacts


def render_guidance(job_id: str, analysis_type: str, status: dict[str, Any], figure_files: list[str]) -> str:
    available = "已安装" if status.get("available") else "未检测到"
    lines = [
        f"# nature-skills 论文级绘图建议：{job_id}",
        "",
        f"- 分析类型：{analysis_type}",
        f"- nature-skills 状态：{available}",
        f"- 本地路径：`{status.get('local_path')}`",
        f"- 本次检测到图像类结果：{len(figure_files)} 个",
        "",
        "## Agent 会按这些规则处理结果图",
        "- 优先把 UMAP、PHATE、热图、火山图、空间散点图和图像 montage 归为论文候选图，而不是只当作过程截图。",
        "- 正式发文章前，每张候选图都必须回答一个明确科学问题：细胞群结构、动力学趋势、空间定位、差异蛋白或形态学表型。",
        "- 主图优先选择信息密度高、结论直接、能支撑核心故事线的图；QC 图、参数扫描图和中间检查图优先放补图。",
        "- 后续升级绘图时优先导出可编辑 SVG，同时保留 300 dpi PNG 预览，方便论文排版和组会汇报。",
        "- 多面板图不要堆重复信息；每个 panel 应该承担不同任务：概览、分组差异、机制解释或验证。",
        "",
        "## 本次结果图初筛",
    ]
    if figure_files:
        for filename in figure_files[:80]:
            lines.append(f"- `{filename}`")
        if len(figure_files) > 80:
            lines.append(f"- 还有 {len(figure_files) - 80} 个图像结果未在此处展开。")
    else:
        lines.append("- 这次没有检测到图像类 artifact。")

    lines.extend(
        [
            "",
            "## 下一步建议",
            "- 如果这是 scRNA/空间 RNA：优先检查 UMAP/PHATE、marker dotplot、关键基因热图和空间坐标图。",
            "- 如果这是蛋白质组：优先检查 PCA、样本相关性热图、火山图和 top variable proteins 热图。",
            "- 如果这是形态学图像：优先检查 segmentation overlay、形态学 PCA、cluster montage 和 marker-positive heatmap。",
            "- 任何准备给论文用的图，都需要回到原始参数、样本量、统计检验和生物学注释重新复核。",
        ]
    )
    return "\n".join(lines) + "\n"
