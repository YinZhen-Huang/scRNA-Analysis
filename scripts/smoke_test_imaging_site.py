import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from scrna_studio.main import app
from scripts.generate_demo_imaging import write_demo_imaging


def main() -> None:
    image_path = write_demo_imaging(Path("scrna_studio_data") / "demo")

    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200, home.text
        assert "荧光图像形态学" in home.text

        resources = client.get("/resources")
        assert resources.status_code == 200, resources.text
        assert "Cellpose" in resources.text

        with image_path.open("rb") as image_handle:
            response = client.post(
                "/analyze/imaging",
                data={
                    "channel_names": "DAPI,CD3,CD68,EPCAM",
                    "segmentation_channel": 0,
                    "marker_threshold_percentile": 75,
                    "min_object_area": 45,
                    "n_clusters": 4,
                },
                files={
                    "image_data": (image_path.name, image_handle, "image/tiff"),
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
        assert payload["summary"]["analysis_type"] == "imaging"
        assert payload["summary"]["objects_detected"] > 0

        result_page = client.get(f"/results/{job_id}")
        assert result_page.status_code == 200, result_page.text
        objects = client.get(f"/outputs/{job_id}/image_objects.csv")
        assert objects.status_code == 200, objects.text
        clusters = client.get(f"/outputs/{job_id}/image_cluster_annotations.csv")
        assert clusters.status_code == 200, clusters.text

    print(f"Imaging smoke test passed for job {job_id}")


if __name__ == "__main__":
    main()
