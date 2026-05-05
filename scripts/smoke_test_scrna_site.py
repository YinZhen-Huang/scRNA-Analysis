import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from scrna_studio.main import app
from scripts.generate_demo_scrna import write_demo_dataset


def main() -> None:
    demo_path = write_demo_dataset(Path("scrna_studio_data") / "demo" / "demo_scrna.h5ad")

    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200, home.text

        with demo_path.open("rb") as handle:
            response = client.post(
                "/analyze",
                data={
                    "csv_orientation": "cells_by_rows",
                    "species": "human",
                    "tissue_context": "PBMC blood immune",
                    "celltypist_model": "none",
                    "min_genes": 50,
                    "min_cells": 3,
                    "n_top_genes": 500,
                    "n_neighbors": 12,
                    "n_pcs": 20,
                    "leiden_resolution": 0.5,
                },
                files={"dataset": (demo_path.name, handle, "application/octet-stream")},
                follow_redirects=False,
            )

        assert response.status_code == 303, response.text
        job_location = response.headers["location"]
        job_id = job_location.rstrip("/").split("/")[-1]

        status = None
        for _ in range(90):
            status = client.get(f"/api/jobs/{job_id}")
            assert status.status_code == 200, status.text
            payload = status.json()
            if payload["status"] in {"completed", "failed"}:
                break
            time.sleep(1)

        assert status is not None
        payload = status.json()
        assert payload["status"] == "completed", payload

        result_page = client.get(f"/results/{job_id}")
        assert result_page.status_code == 200, result_page.text
        cluster_table = client.get(f"/outputs/{job_id}/cluster_annotations.csv")
        assert cluster_table.status_code == 200, cluster_table.text

    print(f"Smoke test passed for job {job_id}")


if __name__ == "__main__":
    main()
