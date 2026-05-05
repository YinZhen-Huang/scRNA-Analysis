from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scrna_studio.agent_learning import STATUS_PATH, TRAINING_DIR, ensure_training_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Ensure the Agent router training is continuously running.")
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--sleep-seconds", type=float, default=45.0)
    parser.add_argument("--samples-per-cycle", type=int, default=180)
    parser.add_argument("--stale-minutes", type=float, default=12.0)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--force", action="store_true", help="Start a fresh training process even when status looks healthy.")
    args = parser.parse_args()

    ensure_training_dir()
    status = load_status()
    reason = "forced high-performance restart" if args.force else restart_reason(status, args.stale_minutes)
    if reason is None:
        print("Agent training is already healthy.")
        print(json.dumps(status, ensure_ascii=False, indent=2))
        return

    log_path = TRAINING_DIR / "training_24h.log"
    err_path = TRAINING_DIR / "training_24h.err.log"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "train_agent_router_24h.py"),
        "--hours",
        str(args.hours),
        "--sleep-seconds",
        str(args.sleep_seconds),
        "--samples-per-cycle",
        str(args.samples_per_cycle),
        "--n-jobs",
        str(args.n_jobs),
    ]
    with log_path.open("ab") as stdout, err_path.open("ab") as stderr:
        subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            stdout=stdout,
            stderr=stderr,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0,
        )
    print(f"Started Agent training because: {reason}")
    print(f"Log: {log_path}")


def load_status() -> dict:
    if not STATUS_PATH.exists():
        return {}
    try:
        return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def restart_reason(status: dict, stale_minutes: float) -> str | None:
    if not status:
        return "no training status found"
    if not status.get("running"):
        return "last training is not running"
    updated = parse_time(status.get("updated_at"))
    if updated is None:
        return "status has no valid updated_at timestamp"
    if datetime.now() - updated > timedelta(minutes=stale_minutes):
        return f"status is stale for more than {stale_minutes} minutes"
    target_end = parse_time(status.get("target_end_at"))
    if target_end and datetime.now() > target_end:
        return "training target end time has passed"
    return None


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


if __name__ == "__main__":
    main()
