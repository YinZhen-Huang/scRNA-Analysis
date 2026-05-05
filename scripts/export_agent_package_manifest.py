from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scrna_studio.agent_package_registry import agent_packages, package_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the Agent package registry for GitHub backup or D-drive restore.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("scrna_studio_data/agent_packages_manifest-hyz-260505.json"),
    )
    args = parser.parse_args()

    payload = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "summary": package_summary(),
        "packages": agent_packages(),
        "note": "Large public datasets and licensed installers are recorded by source/local path instead of vendored into GitHub.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
