from pathlib import Path

import numpy as np
import pandas as pd


def write_demo_proteomics(output_dir: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(123)
    output_dir.mkdir(parents=True, exist_ok=True)

    proteins = [f"PROT_{idx:04d}" for idx in range(240)]
    samples_a = [f"control_{idx}" for idx in range(1, 5)]
    samples_b = [f"treated_{idx}" for idx in range(1, 5)]
    samples = samples_a + samples_b

    matrix = rng.normal(loc=24.0, scale=1.2, size=(len(proteins), len(samples)))
    matrix[:18, len(samples_a):] += 2.0
    matrix[18:30, len(samples_a):] -= 1.7

    missing_mask = rng.random(matrix.shape) < 0.06
    matrix[missing_mask] = np.nan

    protein_df = pd.DataFrame(matrix, index=proteins, columns=samples)
    metadata_df = pd.DataFrame(
        {
            "sample": samples,
            "group": ["control"] * len(samples_a) + ["treated"] * len(samples_b),
        }
    )

    matrix_path = output_dir / "demo_proteomics.csv"
    metadata_path = output_dir / "demo_proteomics_metadata.csv"
    protein_df.to_csv(matrix_path)
    metadata_df.to_csv(metadata_path, index=False)
    return matrix_path, metadata_path


if __name__ == "__main__":
    matrix_path, metadata_path = write_demo_proteomics(Path("scrna_studio_data") / "demo")
    print(matrix_path.resolve())
    print(metadata_path.resolve())

