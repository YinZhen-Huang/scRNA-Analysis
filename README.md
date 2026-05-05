# scRNA Studio

`scRNA Studio` is a local web app for uploading single-cell RNA-seq, proteomics, or fluorescence microscopy data and generating analysis reports.

Current MVP features:
- Use an Agent upload endpoint that inspects the primary file and optional metadata, then automatically chooses scRNA-seq/spatial RNA, proteomics, or fluorescence morphology analysis
- Upload `h5ad`, `10x h5`, `loom`, `csv/tsv/txt`, or a zipped 10x matrix folder
- Run a baseline Scanpy workflow
- Review QC plots, PCA variance, UMAP clustering, violin plots, and marker genes in the browser
- Score clusters against `CellMarker 2.0` and `PanglaoDB`
- Optionally run `CellTypist` for human immune reference annotation
- Choose smart presets for robust first-pass analysis, higher-resolution subclustering, or TEMPO-map kinetic-state exploration
- Review run history and a reproducibility passport for each analysis job
- Filter result figures in the browser and read analysis-specific next-step guidance
- Browse a paper-specific spatial-omics algorithm library covering Patho-DBiT, DBiT-seq, Stereo-seq, SPTEdU-seq, Decoder-seq, snRandom/smRandom-seq, and the 2016 Spatial Transcriptomics workflow
- Automatically run a lightweight literature-inspired spatial layer when coordinates are present: spatial QC grid, spatial domains, spatial autocorrelation genes, spatial gradient genes, and neighborhood enrichment
- Keep the Agent router training alive with a daily watchdog, and save candidate innovation ideas to `scrna_studio_data/agent_training/innovation_ideas.json`
- Let future public or proprietary training files be dropped into `scrna_studio_data/agent_training/public_datasets/` or `scrna_studio_data/agent_training/private_datasets/`, separated by `scrna`, `proteomics`, and `imaging` folders
- Generate a literature-backed Chinese interpretation report with Europe PMC / PubMed links, candidate mechanisms, and cautions for paper writing
- Prioritize Cell2location-style deconvolution for scRNA/spatial RNA workflows, with readiness checks, reference signatures, and abundance outputs when spatial coordinates are available
- Download the processed `h5ad`, cell metadata, marker tables, and cluster annotation outputs
- Upload proteomics intensity matrices as `.csv`, `.tsv`, `.txt`, or `.xlsx`
- Generate proteomics QC, PCA, sample-correlation heatmap, variable-protein heatmap, and two-group differential protein results
- Upload fluorescence images as `.tif/.tiff`, `.png`, `.jpg/.jpeg`, or `.zip`
- Segment image objects, extract morphology/channel-intensity features, cluster objects, and produce marker-assisted image annotations
- Browse a public annotation resource catalog for scRNA-seq, proteomics, and imaging workflows

## Quick Start

```powershell
python -m pip install -r requirements.txt
uvicorn scrna_studio.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

Agent training watchdog:

```powershell
python .\scripts\ensure_agent_training.py --hours 24 --sleep-seconds 45 --samples-per-cycle 180 --stale-minutes 12
```

High-performance local training:

```powershell
python .\scripts\ensure_agent_training.py --hours 24 --sleep-seconds 3 --samples-per-cycle 1200 --stale-minutes 12 --n-jobs -1
```

Every completed analysis also writes a full ZIP bundle to the Desktop, for example `组学分析结果_<job_id>.zip`.
The ZIP includes `literature_interpretation.md` and `literature_sources.csv` when the online literature lookup succeeds.

Optional Cell2location install:

```powershell
python -m pip install cell2location
```

If Cell2location is not installed, the Agent still writes `cell2location_readiness.csv` and `cell2location_reference_signatures.csv`, then falls back safely instead of failing the whole analysis.

## Supported Inputs

Single-cell RNA-seq:
- `.h5ad`
- 10x `.h5`
- `.loom`
- count matrix `.csv`, `.tsv`, `.txt`
- `.zip` containing a 10x matrix directory or one supported single-file dataset

For plain text matrices:
- choose `cells as rows` if each row is a cell and each column is a gene
- choose `genes as rows` if each row is a gene and each column is a cell

Proteomics:
- protein intensity matrix `.csv`, `.tsv`, `.txt`, or `.xlsx`
- first column should contain protein IDs
- default layout is proteins as rows and samples as columns
- optional sample metadata should include `sample` and `group` columns for differential analysis

Fluorescence imaging:
- `.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`, or `.zip` containing supported image files
- recommended layout is multi-channel image data with DAPI/nuclear channel first
- optional channel names such as `DAPI,CD3,CD68,EPCAM` help generate marker-positive signatures

## Output Files

Analysis runs are stored under `scrna_studio_data/runs/<job_id>/artifacts/`.

Main single-cell outputs:
- `processed_data.h5ad`
- `cell_metadata.csv`
- `markers_top10.csv`
- `markers_all.csv`
- `cluster_annotations.csv`
- `cluster_annotation_candidates.csv`
- `summary.json`
- QC, UMAP, violin, and dot plot figures

Main proteomics outputs:
- `processed_protein_matrix.csv`
- `proteomics_pca_coordinates.csv`
- `top_variable_proteins.csv`
- `differential_proteins.csv` when exactly two groups are supplied
- `summary.json`
- QC, PCA, heatmap, and volcano figures

Main imaging outputs:
- `image_objects.csv`
- `image_pca_coordinates.csv`
- `image_cluster_annotations.csv`
- `summary.json`
- segmentation overlay, morphology PCA, feature heatmap, and marker-signature heatmap figures

## Demo

Generate a demo dataset:

```powershell
python .\scripts\generate_demo_scrna.py
python .\scripts\generate_demo_proteomics.py
python .\scripts\generate_demo_imaging.py
```

Run an automated smoke test:

```powershell
python .\scripts\smoke_test_scrna_site.py
python .\scripts\smoke_test_proteomics_site.py
python .\scripts\smoke_test_imaging_site.py
```

Download public annotation references:

```powershell
python .\scripts\download_reference_assets.py
```
