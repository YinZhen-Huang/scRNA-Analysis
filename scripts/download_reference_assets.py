from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scrna_studio.references import ensure_reference_assets


if __name__ == "__main__":
    payload = ensure_reference_assets(celltypist_model="Immune_All_Low.pkl")
    print("Downloaded reference assets:")
    for source in payload.get("sources", []):
        print(f"- {source['label']}: {source['path']}")
    if "celltypist_model" in payload:
        print(f"- CellTypist model: {payload['celltypist_model']}")
