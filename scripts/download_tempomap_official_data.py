from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = Path(r"D:\14090\TEMPOmap_official_data")
TRAINING_DIR = PROJECT_ROOT / "scrna_studio_data" / "agent_training"
STATUS_PATH = TRAINING_DIR / "tempomap_download_status.json"

CONCEPT_DOI = "10.5281/zenodo.7623399"
ZENODO_SEARCH_URL = (
    "https://zenodo.org/api/records?"
    "q=conceptdoi:%2210.5281/zenodo.7623399%22&all_versions=1&size=10&sort=version"
)
SINGLE_CELL_PORTAL_URL = (
    "https://singlecell.broadinstitute.org/single_cell/study/"
    "SCP1792/spatiotemporally-resolved-transcriptomics-reveals-subcellular-rna-kinetic-landscape"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official TEMPOmap datasets from Zenodo.")
    parser.add_argument("--dest", default=str(DEFAULT_DEST))
    parser.add_argument("--record-id", default="latest", help="Zenodo record id, or 'latest' for the newest concept DOI version.")
    parser.add_argument("--skip-large-images", action="store_true", help="Skip the ~25 GB raw image zip.")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=8)
    parser.add_argument("--chunk-mb", type=int, default=8)
    args = parser.parse_args()

    dest_root = Path(args.dest).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)

    record = get_record(args.record_id, args.timeout)
    files = normalize_files(record)
    if args.skip_large_images:
        files = [item for item in files if "images.zip" not in item["key"].lower()]

    record_dir = dest_root / f"zenodo_{record['id']}"
    record_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = record_dir / "zenodo_manifest.json"
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "record_id": record["id"],
        "doi": record.get("doi"),
        "conceptdoi": record.get("conceptdoi"),
        "title": record.get("metadata", {}).get("title"),
        "zenodo_url": record.get("links", {}).get("html") or f"https://zenodo.org/records/{record['id']}",
        "single_cell_portal_url": SINGLE_CELL_PORTAL_URL,
        "files": files,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    total_bytes = sum(item["size"] for item in files)
    write_status(
        {
            "running": True,
            "stage": "starting",
            "record_id": record["id"],
            "destination": str(record_dir),
            "files_total": len(files),
            "bytes_total": total_bytes,
            "downloaded_bytes_total": existing_downloaded_bytes(files, record_dir),
            "updated_at": now(),
        }
    )

    for index, item in enumerate(files, start=1):
        download_one(item, record_dir, index, len(files), total_bytes, args)

    write_status(
        {
            "running": False,
            "stage": "complete",
            "record_id": record["id"],
            "destination": str(record_dir),
            "files_total": len(files),
            "bytes_total": total_bytes,
            "downloaded_bytes_total": existing_downloaded_bytes(files, record_dir),
            "manifest_path": str(manifest_path),
            "updated_at": now(),
        }
    )
    print(json.dumps(load_status(), indent=2, ensure_ascii=False))


def get_record(record_id: str, timeout: float) -> dict[str, Any]:
    if record_id == "latest":
        search = fetch_json(ZENODO_SEARCH_URL, timeout)
        hits = search.get("hits", {}).get("hits", [])
        if not hits:
            raise RuntimeError(f"No Zenodo versions found for concept DOI {CONCEPT_DOI}")
        return hits[0]
    return fetch_json(f"https://zenodo.org/api/records/{record_id}", timeout)


def fetch_json(url: str, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 TEMPOmap academic reproduction downloader",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def normalize_files(record: dict[str, Any]) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for item in record.get("files", []):
        checksum = item.get("checksum") or ""
        files.append(
            {
                "key": item["key"],
                "size": int(item.get("size") or 0),
                "checksum": checksum,
                "md5": checksum.replace("md5:", "") if checksum.startswith("md5:") else "",
                "url": item.get("links", {}).get("self"),
            }
        )
    return sorted(files, key=lambda f: (f["key"].lower().endswith("images.zip"), f["key"].lower()))


def download_one(
    item: dict[str, Any],
    record_dir: Path,
    index: int,
    total_files: int,
    total_bytes: int,
    args: argparse.Namespace,
) -> None:
    target = record_dir / item["key"]
    part = target.with_suffix(target.suffix + ".part")
    if target.exists() and target.stat().st_size == item["size"] and verify_md5(target, item.get("md5", "")):
        update_file_status(item, record_dir, index, total_files, total_bytes, "verified_existing")
        return
    if target.exists() and target.stat().st_size != item["size"]:
        backup = target.with_suffix(target.suffix + f".size_mismatch_{int(time.time())}.bak")
        target.rename(backup)

    for attempt in range(1, args.retries + 1):
        try:
            resume_from = part.stat().st_size if part.exists() else 0
            headers = {
                "User-Agent": "Mozilla/5.0 TEMPOmap academic reproduction downloader",
                "Accept": "*/*",
            }
            if resume_from:
                headers["Range"] = f"bytes={resume_from}-"
            request = urllib.request.Request(item["url"], headers=headers)
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                mode = "ab" if resume_from and response.status == 206 else "wb"
                if resume_from and response.status != 206:
                    resume_from = 0
                with part.open(mode) as handle:
                    while True:
                        chunk = response.read(args.chunk_mb * 1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        handle.flush()
                        os.fsync(handle.fileno())
                        update_file_status(item, record_dir, index, total_files, total_bytes, "downloading")
            if part.stat().st_size != item["size"]:
                raise RuntimeError(f"incomplete download: {part.stat().st_size} / {item['size']}")
            if not verify_md5(part, item.get("md5", "")):
                raise RuntimeError("md5 checksum mismatch")
            shutil.move(str(part), str(target))
            update_file_status(item, record_dir, index, total_files, total_bytes, "downloaded_and_verified")
            return
        except Exception as exc:
            update_file_status(item, record_dir, index, total_files, total_bytes, f"retry_{attempt}_after_{type(exc).__name__}")
            if attempt == args.retries:
                raise
            time.sleep(min(60, 2**attempt))


def update_file_status(
    item: dict[str, Any],
    record_dir: Path,
    index: int,
    total_files: int,
    total_bytes: int,
    stage: str,
) -> None:
    write_status(
        {
            "running": True,
            "stage": stage,
            "record_id": record_dir.name.replace("zenodo_", ""),
            "destination": str(record_dir),
            "current_file": item["key"],
            "current_file_index": index,
            "files_total": total_files,
            "current_file_size": item["size"],
            "current_file_downloaded": current_size(record_dir / item["key"]),
            "bytes_total": total_bytes,
            "downloaded_bytes_total": existing_downloaded_bytes_for_dir(record_dir),
            "updated_at": now(),
        }
    )


def current_size(target: Path) -> int:
    part = target.with_suffix(target.suffix + ".part")
    if target.exists():
        return target.stat().st_size
    if part.exists():
        return part.stat().st_size
    return 0


def existing_downloaded_bytes(files: list[dict[str, Any]], record_dir: Path) -> int:
    return sum(current_size(record_dir / item["key"]) for item in files)


def existing_downloaded_bytes_for_dir(record_dir: Path) -> int:
    return sum(path.stat().st_size for path in record_dir.glob("*") if path.is_file() and path.name != "zenodo_manifest.json")


def verify_md5(path: Path, expected: str) -> bool:
    if not expected:
        return True
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower() == expected.lower()


def write_status(status: dict[str, Any]) -> None:
    STATUS_PATH.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")


def load_status() -> dict[str, Any]:
    if not STATUS_PATH.exists():
        return {}
    return json.loads(STATUS_PATH.read_text(encoding="utf-8"))


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as exc:
        print(f"HTTP error while downloading TEMPOmap data: {exc}", file=sys.stderr)
        raise
