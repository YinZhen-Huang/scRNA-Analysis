from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROTOCOL_SUFFIXES = {".pdf", ".docx", ".txt", ".md", ".csv", ".tsv"}


@dataclass
class ProtocolOptions:
    project_goal: str = ""
    organism: str = ""
    sample_type: str = ""
    scale: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "project_goal": self.project_goal,
            "organism": self.organism,
            "sample_type": self.sample_type,
            "scale": self.scale,
            "notes": self.notes,
        }


def run_protocol_job(
    job_store: Any,
    job_id: str,
    paper_path: Path,
    si_path: Path | None,
    options: ProtocolOptions,
) -> None:
    artifacts_dir = job_store.artifacts_dir(job_id)
    try:
        job_store.update_job(job_id, status="running", progress=8, message="正在读取正文和 SI 文件。")
        paper_text = extract_text(paper_path)
        si_text = extract_text(si_path) if si_path else ""

        if not paper_text.strip() and not si_text.strip():
            raise ValueError("没有从上传文件里读到可用文本。建议上传带可复制文字的 PDF、SI 文档、txt 或 docx。")

        job_store.update_job(job_id, progress=28, message="正在定位 Methods、Supplementary Methods 和关键参数。")
        protocol = build_protocol(
            paper_name=paper_path.name,
            si_name=si_path.name if si_path else "",
            paper_text=paper_text,
            si_text=si_text,
            options=options,
        )

        job_store.update_job(job_id, progress=62, message="正在把文献步骤改写成可执行复现 protocol。")
        json_path = artifacts_dir / "protocol.json"
        md_path = artifacts_dir / "reproducible_protocol.md"
        csv_path = artifacts_dir / "bench_checklist.csv"
        json_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(render_protocol_markdown(protocol), encoding="utf-8")
        write_checklist_csv(csv_path, protocol)

        job_store.update_job(job_id, progress=88, message="正在生成可下载文件和网页展示。")
        summary = {
            "analysis_type": "protocol",
            "input_format": paper_path.suffix.lower().lstrip("."),
            "paper_file": paper_path.name,
            "si_file": si_path.name if si_path else "",
            "protocol_title": protocol["title"],
            "step_count": len(protocol["steps"]),
            "materials_count": len(protocol["materials"]),
            "equipment_count": len(protocol["equipment"]),
            "risk_count": len(protocol["ambiguities"]),
            "confidence": protocol["confidence"],
            "project_goal": options.project_goal,
        }
        artifacts = [
            {
                "filename": "reproducible_protocol.md",
                "label": "复现 protocol",
                "description": "按实验台执行顺序整理的 Markdown protocol。",
                "kind": "document",
            },
            {
                "filename": "bench_checklist.csv",
                "label": "实验检查清单",
                "description": "可打印或导入表格的步骤清单。",
                "kind": "table",
            },
            {
                "filename": "protocol.json",
                "label": "结构化 protocol",
                "description": "供后续二次编辑或接入 LLM 的结构化结果。",
                "kind": "data",
            },
        ]
        job_store.update_job(
            job_id,
            status="completed",
            progress=100,
            message="Protocol Agent 已生成复现草案，请在结果页逐条核对。",
            summary=summary,
            artifacts=artifacts,
            completed_at=job_store.get_job(job_id).get("updated_at"),
        )
    except Exception as exc:  # noqa: BLE001
        job_store.update_job(
            job_id,
            status="failed",
            progress=100,
            message="Protocol Agent 生成失败。",
            error={"message": str(exc)},
        )


def extract_text(path: Path | None) -> str:
    if path is None:
        return ""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
            return "\n".join(" | ".join(row) for row in csv.reader(handle, delimiter=delimiter))
    if suffix == ".pdf":
        return extract_pdf_text(path)
    if suffix == ".docx":
        return extract_docx_text(path)
    return path.read_text(encoding="utf-8", errors="ignore")


def extract_pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        try:
            from PyPDF2 import PdfReader  # type: ignore
        except ImportError as exc:
            raise RuntimeError("读取 PDF 需要安装 pypdf：python -m pip install pypdf") from exc

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def extract_docx_text(path: Path) -> str:
    try:
        from docx import Document  # type: ignore
    except ImportError as exc:
        raise RuntimeError("读取 DOCX 需要安装 python-docx：python -m pip install python-docx") from exc

    document = Document(str(path))
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def build_protocol(
    paper_name: str,
    si_name: str,
    paper_text: str,
    si_text: str,
    options: ProtocolOptions,
) -> dict[str, Any]:
    combined = clean_text("\n".join([paper_text, si_text, options.notes]))
    method_text = select_method_relevant_text(combined)
    materials = extract_materials(method_text)
    equipment = extract_equipment(method_text)
    parameters = extract_parameters(method_text)
    steps = extract_steps(method_text)
    if not steps:
        steps = fallback_steps(method_text)

    title_seed = options.project_goal or infer_title(combined) or "Literature-derived reproducible protocol"
    ambiguities = find_ambiguities(method_text, materials, parameters, si_name)
    confidence = score_confidence(steps, materials, parameters, si_name)

    return {
        "title": title_seed.strip(),
        "source": {"paper": paper_name, "si": si_name or "未提供"},
        "context": {
            "goal": options.project_goal.strip() or "从文献和 SI 中复现实验流程",
            "organism": options.organism.strip() or "待确认",
            "sample_type": options.sample_type.strip() or "待确认",
            "scale": options.scale.strip() or "按原文比例或先做 pilot",
        },
        "materials": materials,
        "equipment": equipment,
        "parameters": parameters,
        "steps": steps,
        "qc": build_qc_items(method_text),
        "timeline": build_timeline(steps),
        "ambiguities": ambiguities,
        "confidence": confidence,
    }


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def select_method_relevant_text(text: str) -> str:
    lower = text.lower()
    anchors = [
        "materials and methods",
        "methods",
        "supplementary methods",
        "experimental procedures",
        "method details",
        "star methods",
        "实验方法",
        "材料与方法",
        "补充方法",
    ]
    starts = [lower.find(anchor) for anchor in anchors if lower.find(anchor) >= 0]
    if not starts:
        return text[:50000]
    start = min(starts)
    return text[start : start + 70000]


def extract_materials(text: str) -> list[str]:
    keywords = [
        "reagent",
        "antibody",
        "buffer",
        "medium",
        "kit",
        "enzyme",
        "primer",
        "probe",
        "抗体",
        "试剂",
        "缓冲液",
        "培养基",
        "试剂盒",
    ]
    return unique_hits(text, keywords, limit=18)


def extract_equipment(text: str) -> list[str]:
    keywords = [
        "microscope",
        "sequencer",
        "centrifuge",
        "incubator",
        "thermocycler",
        "flow cytometer",
        "scanner",
        "仪",
        "显微镜",
        "离心机",
        "培养箱",
        "测序",
    ]
    return unique_hits(text, keywords, limit=12)


def unique_hits(text: str, keywords: list[str], limit: int) -> list[str]:
    hits: list[str] = []
    for sentence in split_sentences(text):
        low = sentence.lower()
        if any(keyword.lower() in low for keyword in keywords):
            compact = trim_sentence(sentence)
            if compact and compact not in hits:
                hits.append(compact)
        if len(hits) >= limit:
            break
    return hits


def extract_parameters(text: str) -> list[dict[str, str]]:
    patterns = [
        r"\b\d+(?:\.\d+)?\s?(?:°C|C|min|mins|minutes|h|hr|hours|rpm|g|x g|µl|μl|ml|mL|mg|µg|μg|ng|nM|mM|%|cells?|reads?)\b",
        r"\b\d+(?:\.\d+)?\s?(?:次|分钟|小时|天|度|毫升|微升|毫克|微克|细胞|倍)\b",
    ]
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for sentence in split_sentences(text):
        for pattern in patterns:
            for value in re.findall(pattern, sentence, flags=re.IGNORECASE):
                key = str(value).strip()
                if key.lower() in seen:
                    continue
                seen.add(key.lower())
                found.append({"value": key, "context": trim_sentence(sentence, 180)})
                if len(found) >= 28:
                    return found
    return found


def extract_steps(text: str) -> list[dict[str, Any]]:
    candidates: list[str] = []
    numbered = re.findall(r"(?:^|\n)\s*(?:\d+[\).]|Step\s+\d+[:.]?)\s+(.{20,500}?)(?=\n\s*(?:\d+[\).]|Step\s+\d+[:.]?)|\n\n|$)", text, flags=re.IGNORECASE | re.DOTALL)
    candidates.extend(numbered)
    verbs = [
        "add",
        "wash",
        "incubate",
        "centrifuge",
        "resuspend",
        "collect",
        "filter",
        "stain",
        "fix",
        "image",
        "sequence",
        "align",
        "normalize",
        "加入",
        "洗",
        "孵育",
        "离心",
        "重悬",
        "收集",
        "过滤",
        "染色",
        "固定",
        "成像",
        "测序",
    ]
    for sentence in split_sentences(text):
        low = sentence.lower()
        if any(verb in low for verb in verbs):
            candidates.append(sentence)

    steps: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in candidates:
        action = trim_sentence(candidate, 260)
        key = re.sub(r"\W+", "", action.lower())[:90]
        if len(action) < 18 or key in seen:
            continue
        seen.add(key)
        steps.append(
            {
                "index": len(steps) + 1,
                "phase": infer_phase(action),
                "action": action,
                "parameters": [item["value"] for item in extract_parameters(action)[:4]],
                "checkpoint": infer_checkpoint(action),
            }
        )
        if len(steps) >= 24:
            break
    return steps


def fallback_steps(text: str) -> list[dict[str, Any]]:
    chunks = [trim_sentence(item, 240) for item in split_sentences(text)[:10]]
    return [
        {
            "index": index + 1,
            "phase": "文献信息整理",
            "action": chunk,
            "parameters": [item["value"] for item in extract_parameters(chunk)[:4]],
            "checkpoint": "人工核对该句是否为可执行步骤。",
        }
        for index, chunk in enumerate(chunks)
        if chunk
    ]


def split_sentences(text: str) -> list[str]:
    raw = re.split(r"(?<=[。！？.!?])\s+|\n+", text)
    return [item.strip(" -•\t") for item in raw if item.strip()]


def trim_sentence(sentence: str, limit: int = 220) -> str:
    sentence = re.sub(r"\s+", " ", sentence).strip(" ;")
    if len(sentence) <= limit:
        return sentence
    return sentence[: limit - 1].rstrip() + "…"


def infer_phase(action: str) -> str:
    low = action.lower()
    if any(word in low for word in ["sample", "tissue", "cell", "collect", "prepare", "样本", "组织", "细胞", "收集"]):
        return "样本准备"
    if any(word in low for word in ["wash", "stain", "fix", "incubate", "antibody", "洗", "染色", "固定", "孵育", "抗体"]):
        return "湿实验处理"
    if any(word in low for word in ["image", "microscope", "scanner", "成像", "显微镜", "扫描"]):
        return "成像/读出"
    if any(word in low for word in ["sequence", "library", "pcr", "测序", "文库"]):
        return "建库/测序"
    if any(word in low for word in ["align", "normalize", "cluster", "analysis", "比对", "归一化", "聚类", "分析"]):
        return "计算分析"
    return "核心流程"


def infer_checkpoint(action: str) -> str:
    low = action.lower()
    if any(word in low for word in ["centrifuge", "wash", "离心", "洗"]):
        return "确认沉淀/上清状态，避免样本损失。"
    if any(word in low for word in ["incubate", "孵育"]):
        return "核对温度、时间和避光条件。"
    if any(word in low for word in ["sequence", "library", "pcr", "测序", "文库"]):
        return "检查文库浓度、片段分布和阴性对照。"
    if any(word in low for word in ["image", "scanner", "成像", "扫描"]):
        return "记录曝光、分辨率、通道顺序和批次。"
    return "记录实际参数，并与 SI 原文逐项核对。"


def build_qc_items(text: str) -> list[str]:
    hits = unique_hits(text, ["quality", "qc", "control", "threshold", "replicate", "质控", "阈值", "重复"], 10)
    if hits:
        return hits
    return [
        "设置阴性/空白/阳性对照，并记录批次号。",
        "每个关键步骤保留原始图片、仪器导出文件或日志。",
        "先用小样本 pilot 复现，再放大到正式样本量。",
    ]


def build_timeline(steps: list[dict[str, Any]]) -> list[dict[str, str]]:
    phases: list[str] = []
    for step in steps:
        phase = str(step["phase"])
        if phase not in phases:
            phases.append(phase)
    return [{"phase": phase, "estimate": "按 SI 原文参数执行；未给出时先按 pilot 记录实测耗时"} for phase in phases]


def find_ambiguities(text: str, materials: list[str], parameters: list[dict[str, str]], si_name: str) -> list[str]:
    issues: list[str] = []
    if not si_name:
        issues.append("未上传 SI/补充方法，复现 protocol 可能缺少关键配方、仪器参数或软件版本。")
    if len(materials) < 3:
        issues.append("试剂/材料识别较少，需要人工补齐品牌、货号、浓度和储存条件。")
    if len(parameters) < 5:
        issues.append("参数识别较少，需要人工核对温度、时间、离心力、体积和样本量。")
    if "catalog" not in text.lower() and "货号" not in text:
        issues.append("未明显检测到货号信息，采购前需要回到原文/SI 核对。")
    return issues or ["未发现明显缺口；仍建议逐条对照原文和 SI。"]


def score_confidence(steps: list[dict[str, Any]], materials: list[str], parameters: list[dict[str, str]], si_name: str) -> str:
    score = 0
    score += min(len(steps), 12) * 3
    score += min(len(materials), 8) * 2
    score += min(len(parameters), 12)
    score += 12 if si_name else 0
    if score >= 70:
        return "高：已抽到较完整步骤、材料和参数，但仍需人工核对原文。"
    if score >= 40:
        return "中：可作为复现实验草案，关键配方和仪器参数需要补齐。"
    return "低：文本信息不足，建议补充 SI、Methods 全文或手动粘贴关键段落。"


def infer_title(text: str) -> str:
    for line in text.splitlines()[:30]:
        line = line.strip()
        if 20 <= len(line) <= 160 and not line.lower().startswith(("abstract", "introduction", "methods")):
            return line
    return ""


def render_protocol_markdown(protocol: dict[str, Any]) -> str:
    lines = [
        f"# {protocol['title']}",
        "",
        f"- Paper: {protocol['source']['paper']}",
        f"- SI: {protocol['source']['si']}",
        f"- Goal: {protocol['context']['goal']}",
        f"- Organism: {protocol['context']['organism']}",
        f"- Sample type: {protocol['context']['sample_type']}",
        f"- Scale: {protocol['context']['scale']}",
        f"- Confidence: {protocol['confidence']}",
        "",
        "## Materials",
        *[f"- {item}" for item in protocol["materials"]],
        "",
        "## Equipment",
        *[f"- {item}" for item in protocol["equipment"]],
        "",
        "## Steps",
    ]
    for step in protocol["steps"]:
        params = ", ".join(step["parameters"]) if step["parameters"] else "见原文/SI"
        lines.extend(
            [
                f"{step['index']}. **{step['phase']}**: {step['action']}",
                f"   - Parameters: {params}",
                f"   - Checkpoint: {step['checkpoint']}",
            ]
        )
    lines.extend(["", "## QC", *[f"- {item}" for item in protocol["qc"]]])
    lines.extend(["", "## Ambiguities", *[f"- {item}" for item in protocol["ambiguities"]]])
    return "\n".join(lines) + "\n"


def write_checklist_csv(path: Path, protocol: dict[str, Any]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["done", "step", "phase", "action", "parameters", "checkpoint"])
        for step in protocol["steps"]:
            writer.writerow(["", step["index"], step["phase"], step["action"], "; ".join(step["parameters"]), step["checkpoint"]])
