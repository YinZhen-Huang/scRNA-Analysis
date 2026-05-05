from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.discover_nature_spatial_methods import discover_nature_spatial_methods
from scrna_studio.method_library import METHOD_LIBRARY, method_cache_path


def main() -> None:
    cache_path = method_cache_path()
    previous_by_repo: dict[str, dict[str, object]] = {}
    if cache_path.exists():
        try:
            previous = json.loads(cache_path.read_text(encoding="utf-8"))
            for item in previous.get("methods", []):
                if isinstance(item, dict) and item.get("repo"):
                    previous_by_repo[str(item["repo"])] = item
        except Exception:
            previous_by_repo = {}

    methods = []
    for item in METHOD_LIBRARY:
        enriched = dict(item)
        repo = item.get("repo")
        if repo:
            github_meta = fetch_github_repo(repo)
            enriched.update(github_meta)
            if github_meta.get("github_status") != "ok" and repo in previous_by_repo:
                previous_item = dict(previous_by_repo[repo])
                previous_item.update(enriched)
                enriched = previous_item
            time.sleep(0.25)
        methods.append(enriched)

    payload = {
        "meta": {
            "updated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "source": "GitHub REST API + curated Nature/spatial omics seed list",
            "note": "这个文件只缓存公开元数据，不会自动安装或运行第三方代码。",
        },
        "methods": methods,
    }
    output_path = cache_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated {len(methods)} method records -> {output_path}")

    discovery_path = discover_nature_spatial_methods(
        max_records=24,
        max_github_searches=8,
        rows_per_query=8,
        sleep_seconds=0.35,
    )
    print(f"Updated Nature spatial discovery cache -> {discovery_path}")


def fetch_github_repo(repo: str) -> dict[str, object]:
    url = f"https://api.github.com/repos/{repo}"
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "scrna-studio-method-library",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {"github_status": f"HTTP {exc.code}"}
    except Exception as exc:
        return {"github_status": f"更新失败：{exc}"}

    return {
        "github_status": "ok",
        "description": data.get("description") or "",
        "language": data.get("language") or "",
        "stargazers_count": data.get("stargazers_count"),
        "forks_count": data.get("forks_count"),
        "open_issues_count": data.get("open_issues_count"),
        "updated_at": data.get("updated_at") or "",
        "pushed_at": data.get("pushed_at") or "",
        "license": (data.get("license") or {}).get("spdx_id") if data.get("license") else "",
    }


if __name__ == "__main__":
    main()
