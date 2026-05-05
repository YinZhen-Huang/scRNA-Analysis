from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


def write_demo_dataset(output_path: Path) -> Path:
    rng = np.random.default_rng(42)
    n_cells = 360
    n_clusters = 3

    cluster_labels = np.repeat(np.arange(n_clusters), n_cells // n_clusters)
    cluster_labels = np.pad(cluster_labels, (0, n_cells - cluster_labels.size), mode="edge")
    rng.shuffle(cluster_labels)

    base_genes = [
        "CD3D", "CD3E", "IL7R", "LTB", "MALAT1", "TRAC", "LTB", "MKI67",
        "MS4A1", "CD79A", "CD74", "HLA-DRA", "BANK1", "CD79B",
        "LST1", "FCN1", "TYMP", "LYZ", "S100A8", "S100A9", "CTSS", "FCER1G",
        "NKG7", "GNLY", "PRF1", "GZMB", "KLRD1", "TRBC1",
    ]
    mito_genes = [f"MT-{idx:02d}" for idx in range(20)]
    filler_genes = [f"GENE{idx:04d}" for idx in range(600)]
    gene_names = mito_genes + base_genes + filler_genes
    n_genes = len(gene_names)
    base = rng.poisson(lam=1.0, size=(n_cells, n_genes)).astype(np.float32)

    cluster_marker_map = {
        0: ["CD3D", "CD3E", "IL7R", "LTB", "TRAC", "TRBC1"],
        1: ["MS4A1", "CD79A", "CD74", "HLA-DRA", "BANK1", "CD79B"],
        2: ["LST1", "FCN1", "TYMP", "LYZ", "S100A8", "S100A9", "FCER1G", "CTSS"],
    }
    gene_index = {gene: idx for idx, gene in enumerate(gene_names)}
    for cluster, marker_genes in cluster_marker_map.items():
        mask = cluster_labels == cluster
        indices = [gene_index[gene] for gene in marker_genes]
        base[np.ix_(mask, indices)] += rng.poisson(lam=5.2, size=(mask.sum(), len(indices)))

    cell_names = [f"cell_{idx:04d}" for idx in range(n_cells)]

    adata = ad.AnnData(
        X=base,
        obs=pd.DataFrame({"seed_cluster": cluster_labels.astype(str)}, index=cell_names),
        var=pd.DataFrame(index=gene_names),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_path)
    return output_path


if __name__ == "__main__":
    target = Path("scrna_studio_data") / "demo" / "demo_scrna.h5ad"
    final_path = write_demo_dataset(target)
    print(final_path.resolve())
