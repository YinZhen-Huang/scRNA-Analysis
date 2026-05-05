from __future__ import annotations

import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from .jobs import JobStore


def attach_desktop_bundle(
    job_store: JobStore,
    job_id: str,
    summary: dict[str, Any],
    artifacts: list[dict[str, str]],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    artifacts_dir = job_store.artifacts_dir(job_id)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    readme_path = artifacts_dir / "结果说明.md"
    readme_path.write_text(render_result_readme(job_id, summary, artifacts), encoding="utf-8")

    if not any(item.get("filename") == "结果说明.md" for item in artifacts):
        artifacts.append(
            {
                "label": "结果说明",
                "filename": "结果说明.md",
                "kind": "download",
                "description": "自动生成的中文结果说明，包含本次分析得到的图、表和阅读建议。",
            }
        )

    bundle_name = f"omics_agent_results_{job_id}.zip"
    bundle_path = artifacts_dir / bundle_name
    desktop_path = desktop_bundle_path(job_id)
    summary["desktop_export"] = {
        "enabled": True,
        "desktop_zip": str(desktop_path),
        "artifact_zip": str(bundle_path),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    summary_path = artifacts_dir / "summary.json"
    if summary_path.exists():
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    create_zip_bundle(artifacts_dir, bundle_path)
    copy_bundle_to_desktop(bundle_path, desktop_path)

    artifacts.append(
        {
            "label": "桌面结果包 ZIP",
            "filename": bundle_name,
            "kind": "download",
            "description": f"完整结果包已经同步复制到桌面：{desktop_path}",
        }
    )
    return summary, artifacts


def render_result_readme(job_id: str, summary: dict[str, Any], artifacts: list[dict[str, str]]) -> str:
    analysis_type = str(summary.get("analysis_type") or "agent")
    lines = [
        f"# 组学分析结果说明：{job_id}",
        "",
        f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 分析类型：{analysis_type}",
        f"- 桌面结果包：任务完成后自动生成 ZIP，方便直接发给同学或导师预览。",
        "",
        "## 这次拿到了什么",
    ]
    for item in artifacts:
        label = item.get("label", item.get("filename", "结果文件"))
        filename = item.get("filename", "")
        description = item.get("description", "")
        lines.append(f"- {label}（{filename}）：{description}")

    lines.extend(
        [
            "",
            "## 怎么看结果",
            "- 图片可以作为论文图的初稿或讨论稿，但正式投稿前建议复核参数、注释依据和统计假设。",
            "- 表格用于追溯每个 cluster、蛋白、目标或 marker 的计算结果，适合继续做人工筛选。",
            "- `summary.json` 是机器可读摘要，后续可以继续接入自动解释、报告生成和版本追踪。",
            "",
            "## 自动结果的边界",
            "- 细胞注释、形态学注释和差异分析是候选结论，不应该在没有人工复核和文献验证的情况下直接写成最终结论。",
            "- 如果上传的是公开示例数据，结果适合测试网站；如果是课题数据，建议保留原始文件、参数和本结果包一起归档。",
        ]
    )
    return "\n".join(lines) + "\n"


def create_zip_bundle(artifacts_dir: Path, bundle_path: Path) -> None:
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(artifacts_dir.iterdir()):
            if path == bundle_path or path.name.endswith(".zip"):
                continue
            if path.is_file():
                archive.write(path, arcname=path.name)


def desktop_bundle_path(job_id: str) -> Path:
    desktop = Path.home() / "Desktop"
    if not desktop.exists():
        desktop = Path.home() / "桌面"
    if not desktop.exists():
        desktop = Path.cwd()
    return desktop / f"组学分析结果_{job_id}.zip"


def copy_bundle_to_desktop(bundle_path: Path, target: Path) -> Path:
    shutil.copy2(bundle_path, target)
    return target
