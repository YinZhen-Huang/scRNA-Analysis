from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Local watchdog for uninterrupted Agent training.")
    parser.add_argument("--hours", type=float, default=8760.0)
    parser.add_argument("--interval-seconds", type=float, default=300.0)
    parser.add_argument("--samples-per-cycle", type=int, default=2400)
    args = parser.parse_args()

    end = datetime.now() + timedelta(hours=args.hours)
    while datetime.now() < end:
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "ensure_continuous_agent_training.py"),
            "--hours",
            str(args.hours),
            "--router-sleep-seconds",
            "2",
            "--quality-sleep-seconds",
            "45",
            "--samples-per-cycle",
            str(args.samples_per_cycle),
            "--stale-minutes",
            "8",
            "--n-jobs",
            "-1",
        ]
        try:
            subprocess.run(command, cwd=str(PROJECT_ROOT), timeout=180, check=False)
        except Exception as exc:
            log(f"watchdog check failed: {exc}")
        time.sleep(max(30.0, args.interval_seconds))


def log(message: str) -> None:
    log_path = PROJECT_ROOT / "scrna_studio_data" / "agent_training" / "local_watchdog.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{datetime.now().isoformat(timespec='seconds')} {message}\n")


if __name__ == "__main__":
    main()
