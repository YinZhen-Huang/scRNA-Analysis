import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from scrna_studio.main import app
from scripts.generate_demo_proteomics import write_demo_proteomics


def main() -> None:
    matrix_path, metadata_path = write_demo_proteomics(Path("scrna_studio_data") / "demo")

    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200, home.text

        with matrix_path.open("rb") as matrix_handle, metadata_path.open("rb") as metadata_handle:
            response = client.post(
                "/analyze/proteomics",
                data={
                    "matrix_orientation": "proteins_by_rows",
                    "log_transform": "none",
                    "min_valid_fraction": 0.5,
                    "top_variable_proteins": 50,
                    "group_column": "group",
                },
                files={
                    "matrix": (matrix_path.name, matrix_handle, "text/csv"),
                    "metadata": (metadata_path.name, metadata_handle, "text/csv"),
                },
                follow_redirects=False,
            )

        assert response.status_code == 303, response.text
        job_id = response.headers["location"].rstrip("/").split("/")[-1]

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
        differential = client.get(f"/outputs/{job_id}/differential_proteins.csv")
        assert differential.status_code == 200, differential.text

    print(f"Proteomics smoke test passed for job {job_id}")


if __name__ == "__main__":
    main()
