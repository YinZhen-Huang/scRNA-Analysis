from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import re
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = PROJECT_ROOT / "third_party" / "TEMPOmap-main"
TRAINING_DIR = PROJECT_ROOT / "scrna_studio_data" / "agent_training"

IMAGE_MIME_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/svg+xml": ".svg",
}

SOURCE_EXTENSIONS = {".ipynb", ".rmd", ".Rmd", ".R", ".py", ".m", ".mlx", ".cpproj", ".sh"}
STATIC_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".svg"}
DATA_EXTENSIONS = {
    ".h5ad",
    ".h5seurat",
    ".rds",
    ".csv",
    ".tsv",
    ".xlsx",
    ".xls",
    ".txt",
    ".tif",
    ".tiff",
    ".mat",
    ".h5",
    ".hdf5",
}

PLOT_TERMS = [
    "DimPlot",
    "FeaturePlot",
    "VlnPlot",
    "DoHeatmap",
    "DotPlot",
    "ggplot",
    "Heatmap",
    "plot_ly",
    "phate",
    "sc.pl",
    "plt.",
    "imshow",
    "scatter",
    "violin",
    "makeRiver",
    "pdf(",
    "ggsave",
]

DATA_TERMS = [
    "LoadH5Seurat",
    "read_h5ad",
    "read.csv",
    "read_csv",
    "readRDS",
    "Read10X",
    "imread",
    "readtable",
    "load(",
    "h5read",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the TEMPOmap outputs that are reproducible from the local archive.")
    parser.add_argument("--repo", default=str(DEFAULT_REPO))
    parser.add_argument("--paper", default="")
    parser.add_argument("--si", default="")
    parser.add_argument("--desktop", default=str(Path.home() / "Desktop"))
    parser.add_argument("--update-agent-memory", action="store_true")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    if not repo.exists():
        raise FileNotFoundError(f"TEMPOmap repo not found: {repo}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.desktop).resolve() / f"TEMPOmap_reproducible_from_archive_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    dirs = make_dirs(output_dir)
    manifest_rows: list[dict[str, Any]] = []
    figure_rows: list[dict[str, Any]] = []

    copied_static = copy_static_images(repo, dirs["static_figures"], manifest_rows, figure_rows)
    notebook_summary = extract_notebook_images(repo, dirs["notebook_figures"], manifest_rows, figure_rows)
    mlx_summary = extract_mlx_media(repo, dirs["mlx_media"], manifest_rows, figure_rows)
    demo_summary = build_demo_reanalysis(repo, dirs["demo_reanalysis"], manifest_rows, figure_rows)
    workflow_rows = build_workflow_inventory(repo)
    missing_rows = build_missing_input_inventory(repo, workflow_rows)
    contact_sheet = build_contact_sheet(output_dir)

    write_csv(dirs["tables"] / "tempo_reproducible_figures.csv", figure_rows)
    write_csv(dirs["tables"] / "tempo_reproduction_manifest.csv", manifest_rows)
    write_csv(dirs["tables"] / "tempo_workflow_inventory.csv", workflow_rows)
    write_csv(dirs["tables"] / "tempo_missing_inputs.csv", missing_rows)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "repo": str(repo),
        "paper": args.paper,
        "si": args.si,
        "output_dir": str(output_dir),
        "static_images_copied": copied_static,
        "notebooks_scanned": notebook_summary["notebooks_scanned"],
        "notebook_images_extracted": notebook_summary["images_extracted"],
        "mlx_files_scanned": mlx_summary["mlx_files_scanned"],
        "mlx_media_extracted": mlx_summary["media_extracted"],
        "demo_figures_created": demo_summary["figures_created"],
        "contact_sheet": str(contact_sheet) if contact_sheet else "",
        "workflow_files_indexed": len(workflow_rows),
        "missing_or_external_inputs_detected": len(missing_rows),
    }
    (dirs["tables"] / "tempo_reproduction_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "README_TEMPOmap_archive_reproduction.md").write_text(
        build_readme(summary),
        encoding="utf-8",
    )
    (output_dir / "figure_legend_draft.md").write_text(
        build_figure_legend(figure_rows),
        encoding="utf-8",
    )

    zip_path = output_dir.with_suffix(".zip")
    make_zip(output_dir, zip_path)

    summary["zip_path"] = str(zip_path)
    summary["zip_size_mb"] = round(zip_path.stat().st_size / 1024 / 1024, 2)

    if args.update_agent_memory:
        policy_path = update_agent_memory(summary, manifest_rows, workflow_rows, missing_rows)
        summary["agent_memory_path"] = str(policy_path)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


def make_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "static_figures": output_dir / "01_static_figures_from_archive",
        "notebook_figures": output_dir / "02_notebook_embedded_outputs",
        "mlx_media": output_dir / "03_matlab_live_script_media",
        "demo_reanalysis": output_dir / "04_demo_reanalysis_from_included_test_data",
        "tables": output_dir / "tables",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def copy_static_images(
    repo: Path,
    output_dir: Path,
    manifest_rows: list[dict[str, Any]],
    figure_rows: list[dict[str, Any]],
) -> int:
    count = 0
    for path in sorted(repo.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in STATIC_IMAGE_EXTENSIONS:
            continue
        rel = path.relative_to(repo)
        target = output_dir / safe_name(str(rel), keep_ext=path.suffix)
        shutil.copy2(path, target)
        count += 1
        row = {
            "workflow_id": make_workflow_id(rel),
            "source_file": str(rel),
            "output_file": str(target),
            "figure_family": classify_path(rel),
            "reproduction_status": "copied_from_archive_static_image",
            "requires_external_data": "no",
            "notes": "Static image file included in the TEMPOmap archive.",
        }
        figure_rows.append(row)
        manifest_rows.append(row)
    return count


def extract_notebook_images(
    repo: Path,
    output_dir: Path,
    manifest_rows: list[dict[str, Any]],
    figure_rows: list[dict[str, Any]],
) -> dict[str, int]:
    notebooks = sorted(repo.rglob("*.ipynb"))
    images_extracted = 0
    seen_hashes: set[str] = set()
    for notebook in notebooks:
        rel = notebook.relative_to(repo)
        try:
            payload = json.loads(notebook.read_text(encoding="utf-8"))
        except Exception as exc:
            manifest_rows.append(error_row(rel, "notebook_parse_failed", exc))
            continue

        code_source = "\n".join(
            "".join(cell.get("source", [])) for cell in payload.get("cells", []) if cell.get("cell_type") == "code"
        )
        missing_inputs = detect_missing_inputs(code_source, notebook.parent, repo)
        manifest_rows.append(
            {
                "workflow_id": make_workflow_id(rel),
                "source_file": str(rel),
                "output_file": "",
                "figure_family": classify_path(rel),
                "reproduction_status": "notebook_scanned",
                "requires_external_data": "yes" if missing_inputs else "unknown",
                "notes": summarize_code(code_source, missing_inputs),
            }
        )

        for cell_index, cell in enumerate(payload.get("cells", [])):
            for output_index, output in enumerate(cell.get("outputs", [])):
                data = output.get("data", {})
                for mime, ext in IMAGE_MIME_EXT.items():
                    if mime not in data:
                        continue
                    raw = decode_notebook_payload(data[mime], mime)
                    digest = hashlib.sha256(raw).hexdigest()[:16]
                    if digest in seen_hashes:
                        continue
                    seen_hashes.add(digest)
                    target = output_dir / (
                        f"{safe_name(str(rel.with_suffix('')))}__cell{cell_index:03d}_out{output_index:02d}_{digest}{ext}"
                    )
                    target.write_bytes(raw)
                    images_extracted += 1
                    row = {
                        "workflow_id": make_workflow_id(rel),
                        "source_file": str(rel),
                        "output_file": str(target),
                        "figure_family": classify_path(rel),
                        "reproduction_status": "extracted_preexecuted_notebook_output",
                        "requires_external_data": "no_for_embedded_output_yes_for_rerun",
                        "notes": "Image was embedded in an already executed notebook in the archive.",
                    }
                    figure_rows.append(row)
                    manifest_rows.append(row)
    return {"notebooks_scanned": len(notebooks), "images_extracted": images_extracted}


def extract_mlx_media(
    repo: Path,
    output_dir: Path,
    manifest_rows: list[dict[str, Any]],
    figure_rows: list[dict[str, Any]],
) -> dict[str, int]:
    mlx_files = sorted(repo.rglob("*.mlx"))
    media_count = 0
    seen_hashes: set[str] = set()
    for mlx in mlx_files:
        rel = mlx.relative_to(repo)
        manifest_rows.append(
            {
                "workflow_id": make_workflow_id(rel),
                "source_file": str(rel),
                "output_file": "",
                "figure_family": classify_path(rel),
                "reproduction_status": "matlab_live_script_scanned",
                "requires_external_data": "likely",
                "notes": "MATLAB Live Script detected; full rerun needs MATLAB plus the referenced image data.",
            }
        )
        if not zipfile.is_zipfile(mlx):
            continue
        try:
            with zipfile.ZipFile(mlx) as archive:
                for name in archive.namelist():
                    suffix = Path(name).suffix.lower()
                    if suffix not in STATIC_IMAGE_EXTENSIONS:
                        continue
                    raw = archive.read(name)
                    digest = hashlib.sha256(raw).hexdigest()[:16]
                    if digest in seen_hashes:
                        continue
                    seen_hashes.add(digest)
                    target = output_dir / f"{safe_name(str(rel.with_suffix('')))}__{safe_name(name, keep_ext=suffix)}"
                    target.write_bytes(raw)
                    media_count += 1
                    row = {
                        "workflow_id": make_workflow_id(rel),
                        "source_file": str(rel),
                        "output_file": str(target),
                        "figure_family": classify_path(rel),
                        "reproduction_status": "extracted_matlab_live_script_media",
                        "requires_external_data": "no_for_embedded_media_yes_for_rerun",
                        "notes": "Media file was embedded in the MATLAB Live Script archive.",
                    }
                    figure_rows.append(row)
                    manifest_rows.append(row)
        except Exception as exc:
            manifest_rows.append(error_row(rel, "mlx_media_extract_failed", exc))
    return {"mlx_files_scanned": len(mlx_files), "media_extracted": media_count}


def build_demo_reanalysis(
    repo: Path,
    output_dir: Path,
    manifest_rows: list[dict[str, Any]],
    figure_rows: list[dict[str, Any]],
) -> dict[str, int]:
    dapi = repo / "Other cell lines" / "Cardiac64Gene" / "segmentation" / "test" / "dapi_Position112.tif"
    flamingo = repo / "Other cell lines" / "Cardiac64Gene" / "segmentation" / "test" / "flamingoSUM_Position112_eh.tif"
    if not dapi.exists() or not flamingo.exists():
        return {"figures_created": 0}

    try:
        from PIL import Image
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        manifest_rows.append(error_row(dapi.relative_to(repo), "demo_overlay_skipped_missing_python_imaging_dependency", exc))
        return {"figures_created": 0}

    dapi_arr = normalize_image(np.array(Image.open(dapi), dtype=float))
    flamingo_arr = normalize_image(np.array(Image.open(flamingo), dtype=float))
    rgb = np.zeros((*dapi_arr.shape, 3), dtype=float)
    rgb[..., 2] = dapi_arr
    rgb[..., 0] = flamingo_arr
    rgb[..., 1] = 0.25 * flamingo_arr

    outputs = [
        ("cardiac64_test_dapi_preview.png", dapi_arr, "gray", "Included DAPI test image"),
        ("cardiac64_test_flamingo_preview.png", flamingo_arr, "magma", "Included Flamingo/sarcomere test image"),
    ]
    for filename, data, cmap, title in outputs:
        target = output_dir / filename
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.imshow(data, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(target, dpi=220)
        plt.close(fig)
        add_demo_row(target, repo, dapi, figure_rows, manifest_rows)

    overlay_target = output_dir / "cardiac64_test_dapi_flamingo_overlay.png"
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(rgb)
    ax.set_title("Included Cardiac64Gene test data: DAPI + Flamingo overlay")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(overlay_target, dpi=220)
    plt.close(fig)
    add_demo_row(overlay_target, repo, dapi, figure_rows, manifest_rows)

    return {"figures_created": 3}


def build_contact_sheet(output_dir: Path) -> Path | None:
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return None

    image_paths: list[Path] = []
    for folder in [
        "01_static_figures_from_archive",
        "02_notebook_embedded_outputs",
        "04_demo_reanalysis_from_included_test_data",
    ]:
        folder_path = output_dir / folder
        image_paths.extend(sorted(folder_path.glob("*.png")))
        image_paths.extend(sorted(folder_path.glob("*.jpg")))
        image_paths.extend(sorted(folder_path.glob("*.jpeg")))
    image_paths = image_paths[:20]
    if not image_paths:
        return None

    thumb_w, thumb_h = 260, 220
    cols = 4
    rows = (len(image_paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * thumb_h + 70), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 20), "TEMPOmap archive reproduction preview", fill=(20, 20, 20))
    draw.text((20, 40), "Static images, embedded notebook outputs and included-test-data demo figures.", fill=(70, 70, 70))
    for index, path in enumerate(image_paths):
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            continue
        image.thumbnail((thumb_w - 24, thumb_h - 54), Image.LANCZOS)
        x = (index % cols) * thumb_w + 12
        y = (index // cols) * thumb_h + 62
        sheet.paste(image, (x, y))
        draw.text((x, y + image.height + 4), path.name[:34], fill=(30, 30, 30))
    target = output_dir / "00_TEMPOmap_reproduction_contact_sheet.png"
    sheet.save(target, dpi=(180, 180))
    return target


def add_demo_row(
    target: Path,
    repo: Path,
    source_path: Path,
    figure_rows: list[dict[str, Any]],
    manifest_rows: list[dict[str, Any]],
) -> None:
    row = {
        "workflow_id": "cardiac64gene_segmentation_test_demo",
        "source_file": str(source_path.relative_to(repo)),
        "output_file": str(target),
        "figure_family": "included_test_image_demo",
        "reproduction_status": "rerendered_from_included_test_tiff",
        "requires_external_data": "no",
        "notes": "Preview/overlay generated from TIFF files included in the archive; this is a local demo, not a full CellProfiler segmentation rerun.",
    }
    figure_rows.append(row)
    manifest_rows.append(row)


def build_workflow_inventory(repo: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(repo.rglob("*")):
        if not path.is_file() or path.suffix not in SOURCE_EXTENSIONS:
            continue
        rel = path.relative_to(repo)
        text = read_text_best_effort(path)
        rows.append(
            {
                "workflow_id": make_workflow_id(rel),
                "source_file": str(rel),
                "file_type": path.suffix,
                "figure_family": classify_path(rel),
                "detected_plot_terms": "; ".join(sorted({term for term in PLOT_TERMS if term in text})),
                "detected_data_terms": "; ".join(sorted({term for term in DATA_TERMS if term in text})),
                "detected_dependencies": "; ".join(detect_dependencies(text, path.suffix)),
                "hardcoded_inputs": "; ".join(detect_input_strings(text)),
                "runnable_from_archive": "embedded_outputs_or_static_only" if path.suffix == ".ipynb" else "requires_environment_and_data_review",
            }
        )
    return rows


def build_missing_input_inventory(repo: Path, workflow_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in workflow_rows:
        source = repo / row["source_file"]
        base_dir = source.parent
        for candidate in split_semicolon(row.get("hardcoded_inputs", "")):
            if not looks_like_data_path(candidate):
                continue
            exists = candidate_exists(candidate, base_dir, repo)
            if not exists:
                rows.append(
                    {
                        "workflow_id": row["workflow_id"],
                        "source_file": row["source_file"],
                        "missing_or_external_input": candidate,
                        "reason": "Referenced by source code but not present at that path in the local archive.",
                    }
                )
    return rows


def update_agent_memory(
    summary: dict[str, Any],
    manifest_rows: list[dict[str, Any]],
    workflow_rows: list[dict[str, Any]],
    missing_rows: list[dict[str, Any]],
) -> Path:
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    policy = {
        "version": 1,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "source": "TEMPOmap local archive reproduction pass",
        "summary": summary,
        "learned_execution_policy": [
            "Prefer direct archive outputs for quick visual verification.",
            "Do not claim paper-level 1:1 reruns when h5Seurat/h5ad/raw image inputs are missing.",
            "For TEMPOmap-like inputs, prioritize image registration, spot calling, barcode filtering, subcellular partitioning, then RNA kinetic modeling.",
            "Separate embedded notebook/media extraction from true computational reruns.",
            "When official Zenodo or Single Cell Portal data are provided, rerun kinetic Rmd workflows before manuscript-grade claims.",
        ],
        "reproducible_item_count": len([r for r in manifest_rows if "extracted" in r.get("reproduction_status", "") or "copied" in r.get("reproduction_status", "") or "rerendered" in r.get("reproduction_status", "")]),
        "workflow_file_count": len(workflow_rows),
        "missing_input_count": len(missing_rows),
    }
    path = TRAINING_DIR / "tempomap_reproduction_training_policy.json"
    path.write_text(json.dumps(policy, indent=2, ensure_ascii=False), encoding="utf-8")

    parameter_policy_path = TRAINING_DIR / "analysis_parameter_policy.json"
    if parameter_policy_path.exists():
        try:
            parameter_policy = json.loads(parameter_policy_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            parameter_policy = {}
        parameter_policy["tempomap_reproduction"] = {
            "updated_at": policy["updated_at"],
            "manifest_dir": summary["output_dir"],
            "zip_path": summary.get("zip_path", ""),
            "direct_archive_figures": summary["static_images_copied"]
            + summary["notebook_images_extracted"]
            + summary["mlx_media_extracted"]
            + summary["demo_figures_created"],
            "workflow_files_indexed": len(workflow_rows),
            "missing_or_external_inputs_detected": len(missing_rows),
            "rule": "Use embedded/static archive outputs for verification; require official data for full paper reruns.",
        }
        parameter_policy["updated_at"] = policy["updated_at"]
        parameter_policy_path.write_text(json.dumps(parameter_policy, indent=2, ensure_ascii=False), encoding="utf-8")

    return path


def decode_notebook_payload(value: Any, mime: str) -> bytes:
    if isinstance(value, list):
        value = "".join(value)
    if mime == "image/svg+xml":
        return str(value).encode("utf-8")
    return base64.b64decode(str(value))


def normalize_image(values: Any) -> Any:
    import numpy as np

    arr = np.asarray(values, dtype=float)
    if arr.ndim > 2:
        arr = arr[..., 0]
    lo, hi = np.percentile(arr, [1, 99.5])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0, 1)


def build_readme(summary: dict[str, Any]) -> str:
    return f"""# TEMPOmap archive reproduction package

This package contains the TEMPOmap materials that can be reproduced or exported from the local archive without downloading the official external datasets.

## What was reproduced directly

- Static image files already included in the archive: {summary['static_images_copied']}
- Embedded images extracted from pre-executed Jupyter notebooks: {summary['notebook_images_extracted']}
- Embedded media extracted from MATLAB Live Scripts: {summary['mlx_media_extracted']}
- Demo preview/overlay figures generated from included TIFF test data: {summary['demo_figures_created']}

## What was not claimed as a full paper-level rerun

The repository references external h5Seurat/h5ad/raw image inputs and author-local paths. Those workflows are indexed in `tables/tempo_workflow_inventory.csv` and the currently missing inputs are listed in `tables/tempo_missing_inputs.csv`.

This distinction matters: embedded outputs prove that the archive contains figure-level evidence, but manuscript-grade 1:1 reproduction requires the official datasets and the matching MATLAB/R/Python/CellProfiler environment.

## Recommended next step

Provide or download the official TEMPOmap Zenodo / Single Cell Portal datasets, then rerun the indexed kinetic and image-processing workflows in the order listed in the workflow inventory.
"""


def build_figure_legend(figure_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Figure legend draft",
        "",
        "The figures in this folder are grouped by how they were reproduced from the local TEMPOmap archive.",
        "",
    ]
    by_status: dict[str, int] = {}
    for row in figure_rows:
        by_status[row["reproduction_status"]] = by_status.get(row["reproduction_status"], 0) + 1
    for status, count in sorted(by_status.items()):
        lines.append(f"- `{status}`: {count} files")
    lines.extend(
        [
            "",
            "Important: these figures are suitable for checking whether the TEMPOmap archive has been integrated into the Agent. They should not be described as fresh 1:1 computational reruns of every paper figure until the missing official datasets are supplied and the workflows are rerun.",
        ]
    )
    return "\n".join(lines) + "\n"


def make_zip(source_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in source_dir.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(source_dir.parent))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_text_best_effort(path: Path) -> str:
    if path.suffix.lower() in {".mlx", ".cpproj"}:
        if zipfile.is_zipfile(path):
            chunks: list[str] = []
            try:
                with zipfile.ZipFile(path) as archive:
                    for name in archive.namelist():
                        if Path(name).suffix.lower() in {".xml", ".txt", ".m"}:
                            try:
                                chunks.append(archive.read(name).decode("utf-8", errors="ignore"))
                            except Exception:
                                pass
                return "\n".join(chunks)
            except Exception:
                return ""
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def detect_dependencies(text: str, suffix: str) -> list[str]:
    deps: set[str] = set()
    if suffix == ".ipynb" or suffix == ".py":
        for match in re.finditer(r"^\s*(?:import|from)\s+([A-Za-z0-9_\.]+)", text, re.MULTILINE):
            deps.add(match.group(1).split(".")[0])
    if suffix in {".R", ".Rmd", ".rmd"}:
        for match in re.finditer(r"(?:library|require)\(([^)]+)\)", text):
            deps.add(match.group(1).strip("\"' "))
    if suffix in {".m", ".mlx"}:
        for term in ["bfopen", "imread", "strel", "regionprops", "fit", "readtable", "matfile"]:
            if term in text:
                deps.add(f"MATLAB:{term}")
    if suffix == ".cpproj":
        deps.add("CellProfiler")
    return sorted(deps)


def detect_missing_inputs(text: str, base_dir: Path, repo: Path) -> list[str]:
    return [candidate for candidate in detect_input_strings(text) if looks_like_data_path(candidate) and not candidate_exists(candidate, base_dir, repo)]


def detect_input_strings(text: str) -> list[str]:
    values: set[str] = set()
    for match in re.finditer(r"['\"]([^'\"]{2,260})['\"]", text):
        value = match.group(1).strip()
        if is_trivial_escape_path(value) or is_markup_fragment(value):
            continue
        if any(value.lower().endswith(ext) for ext in DATA_EXTENSIONS) or "/" in value or "\\" in value:
            values.add(value)
    for match in re.finditer(r"([A-Za-z]:\\[^\s,'\")]+)", text):
        value = match.group(1).strip()
        if not is_trivial_escape_path(value) and not is_markup_fragment(value):
            values.add(value)
    for match in re.finditer(r"(/(?:Users|stanley|home|data|Volumes)/[^\s,'\")]+)", text):
        values.add(match.group(1).strip())
    return sorted(values)


def looks_like_data_path(value: str) -> bool:
    if is_trivial_escape_path(value) or is_markup_fragment(value):
        return False
    lowered = value.lower()
    return any(lowered.endswith(ext) for ext in DATA_EXTENSIONS) or lowered.startswith("/") or re.match(r"^[A-Za-z]:\\", value) is not None


def is_trivial_escape_path(value: str) -> bool:
    value = value.strip()
    return re.fullmatch(r"[A-Za-z]:\\(?:n|r|t)?", value) is not None


def is_markup_fragment(value: str) -> bool:
    stripped = value.strip()
    lowered = stripped.lower()
    if len(stripped) < 8 and not any(lowered.endswith(ext) for ext in DATA_EXTENSIONS):
        return True
    if any(token in lowered for token in ["<svg", "%3csvg", "%3e%3c", "</", "/>", "class=", "style=", "polygon points="]):
        return True
    if lowered.startswith(("/*", "/%", "/g,", "/a_", "/fonts/", "/jquery", "/html", "/css")):
        return True
    if stripped.startswith("/") and not lowered.startswith(("/users/", "/home/", "/data/", "/volumes/", "/mnt/", "/stanley/", "/scratch/", "/project/")):
        return not any(lowered.endswith(ext) for ext in DATA_EXTENSIONS)
    return False


def candidate_exists(value: str, base_dir: Path, repo: Path) -> bool:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate.exists()
    return (base_dir / value).exists() or (repo / value).exists()


def summarize_code(text: str, missing_inputs: list[str]) -> str:
    plot_terms = sorted({term for term in PLOT_TERMS if term in text})
    data_terms = sorted({term for term in DATA_TERMS if term in text})
    notes = []
    if plot_terms:
        notes.append("plot terms: " + ", ".join(plot_terms[:8]))
    if data_terms:
        notes.append("data terms: " + ", ".join(data_terms[:8]))
    if missing_inputs:
        notes.append(f"missing/external inputs detected: {len(missing_inputs)}")
    return " | ".join(notes) if notes else "No obvious plot/data calls detected."


def classify_path(rel: Path) -> str:
    text = str(rel).replace("\\", "/").lower()
    if "kinetic" in text:
        return "rna_kinetic_modeling"
    if "subcell" in text or "cytoplasmic" in text or "partition" in text:
        return "subcellular_partition_translocation"
    if "spot" in text or "amplicon" in text:
        return "spot_calling_amplicon_identification"
    if "segmentation" in text or "contour" in text:
        return "cell_segmentation_morphology"
    if "registration" in text or "stitch" in text or "rotate" in text:
        return "image_registration_stitching"
    if "cardiac" in text:
        return "hipsc_cardiomyocyte_workflow"
    if "foreskin" in text:
        return "primary_skin_cell_workflow"
    if "hcr" in text or "streptavidin" in text:
        return "validation_imaging_workflow"
    return "general_tempomap_workflow"


def error_row(rel: Path, status: str, exc: Exception) -> dict[str, Any]:
    return {
        "workflow_id": make_workflow_id(rel),
        "source_file": str(rel),
        "output_file": "",
        "figure_family": classify_path(rel),
        "reproduction_status": status,
        "requires_external_data": "unknown",
        "notes": f"{type(exc).__name__}: {exc}",
    }


def safe_name(text: str, keep_ext: str = "") -> str:
    text = text.replace("\\", "__").replace("/", "__")
    stem = Path(text).stem if keep_ext else text
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    cleaned = cleaned[:160] or "file"
    return cleaned + keep_ext


def make_workflow_id(rel: Path) -> str:
    digest = hashlib.sha1(str(rel).encode("utf-8")).hexdigest()[:8]
    return f"{safe_name(str(rel.with_suffix('')))[:80]}_{digest}"


def split_semicolon(value: str) -> list[str]:
    return [item.strip() for item in value.split(";") if item.strip()]


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
