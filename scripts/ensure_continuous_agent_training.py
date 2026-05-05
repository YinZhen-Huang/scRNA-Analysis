from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scrna_studio.agent_learning import STATUS_PATH, TRAINING_DIR, ensure_training_dir
from scrna_studio.quality_memory import QUALITY_STATUS_PATH, ensure_quality_memory_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Ensure both router training and analysis-quality training keep running.")
    parser.add_argument("--hours", type=float, default=8760.0)
    parser.add_argument("--router-sleep-seconds", type=float, default=3.0)
    parser.add_argument("--quality-sleep-seconds", type=float, default=60.0)
    parser.add_argument("--samples-per-cycle", type=int, default=1800)
    parser.add_argument("--stale-minutes", type=float, default=10.0)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensure_training_dir()
    ensure_quality_memory_dir()

    router_status = load_status(STATUS_PATH)
    router_reason = "forced restart" if args.force else restart_reason(router_status, args.stale_minutes, "train_agent_router_24h")
    if router_reason:
        start_process(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "train_agent_router_24h.py"),
                "--hours",
                str(args.hours),
                "--sleep-seconds",
                str(args.router_sleep_seconds),
                "--samples-per-cycle",
                str(args.samples_per_cycle),
                "--n-jobs",
                str(args.n_jobs),
            ],
            TRAINING_DIR / "training_router_continuous.log",
            TRAINING_DIR / "training_router_continuous.err.log",
        )
        print(f"Started router training: {router_reason}")
    else:
        print("Router training status is healthy.")

    quality_status = load_status(QUALITY_STATUS_PATH)
    quality_reason = "forced restart" if args.force else restart_reason(quality_status, args.stale_minutes, "continuous_quality_training")
    if quality_reason:
        start_process(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "continuous_quality_training.py"),
                "--hours",
                str(args.hours),
                "--sleep-seconds",
                str(args.quality_sleep_seconds),
            ],
            TRAINING_DIR / "training_quality_continuous.log",
            TRAINING_DIR / "training_quality_continuous.err.log",
        )
        print(f"Started quality training: {quality_reason}")
    else:
        print("Quality training status is healthy.")


def start_process(command: list[str], log_path: Path, err_path: Path) -> None:
    with log_path.open("ab") as stdout, err_path.open("ab") as stderr:
        subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            stdout=stdout,
            stderr=stderr,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0,
        )


def load_status(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def restart_reason(status: dict, stale_minutes: float, process_token: str) -> str | None:
    if not process_is_running(process_token):
        return f"process containing {process_token!r} is not running"
    if not status:
        return "no status found"
    if not status.get("running"):
        return "last process is not marked running"
    updated = parse_time(status.get("updated_at"))
    if updated is None:
        return "status has no valid updated_at"
    if datetime.now() - updated > timedelta(minutes=stale_minutes):
        return f"status is stale for more than {stale_minutes} minutes"
    target_end = parse_time(status.get("target_end_at"))
    if target_end and datetime.now() > target_end:
        return "target end time has passed"
    return None


def process_is_running(token: str) -> bool:
    if sys.platform.startswith("win"):
        escaped = re.sub(r"'", "''", token)
        command = [
            "powershell.exe",
            "-NoProfile",
            "-Command",
            (
                "$count = (Get-CimInstance Win32_Process | "
                f"Where-Object {{ $_.Name -like 'python*' -and $_.CommandLine -match '{escaped}' }} | "
                "Measure-Object).Count; Write-Output $count"
            ),
        ]
        try:
            output = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
            return int(output or "0") > 0
        except Exception:
            return False
    try:
        output = subprocess.check_output(["pgrep", "-af", token], text=True, stderr=subprocess.DEVNULL)
        return bool(output.strip())
    except Exception:
        return False


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


if __name__ == "__main__":
    main()
