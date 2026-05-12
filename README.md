# ImmuneFM: Foundation Model for Variable-Panel Cytometry

This repository contains the implementation of **ImmuneFM**, a Transformer-based foundation model for single-cell cytometry data. The project supports:

- Self-supervised pretraining on large-scale CyTOF datasets
- Fine-tuning for sample-level classification
- Cell-type classification
- Reference mapping using learned cell embeddings

The repository also provides utilities for downloading, preprocessing, and standardizing CyTOF datasets from ImmPort.

---

# Quickstart

Clone the repository and rebuild/reopen it inside the provided devcontainer environment. Select `immfm` as python environments for each notebook. 

After the container is built, open and follow the notebooks for different downstream tasks:

- `Tutorial_Sample_Classification.ipynb`
- `Tutorial_Cell_Classification.ipynb`
- `Tutorial_Reference_Mapping.ipynb`

These tutorials demonstrate how to use pretrained ImmuneFM checkpoints for different downstream tasks.

---

# Repository Structure

```text
.
├── .devcontainer/                         # Reproducible Docker/devcontainer environment
│
├── data_download/
│   ├── data/                              # Full Dataset manifests with meta infor and paths
│   ├── data_paths/                        # Dataset path extracted from manifests for ImmPort downloads
│   ├── Readme.md                          # Instructions for downloading CyTOF datasets
│   ├── cytof_anndata.py                   # Script for downloading CyTOF datasets
│   └── standardize_markers.ipynb          # Standardizes marker names across datasets
│
├── readfcs/                               # Modified readfcs package used for FCS parsing
│
├── src/
│   ├── immune/                            # Main ImmuneFM implementation
│       │
│       ├── pretrain.py                        # Self-supervised pretraining pipeline
│       ├── run_pretrain.sh                    # Example pretraining shell script
│       ├── main.py                            # Fine-tuning and benchmarking script
│       ├── run_main.sh                        # Shell script for main.py with different configurations
│       ├── Tutorial_Sample_Classification     # Tutorial for sample classification
│       ├── Tutorial_Reference_Mapping         # Notebook tutorial for reference mapping
│       └── Tutorial_Cell_Classification       # Tutorial for cell classification
└── README.md
```

---

# Pretraining from Scratch

The complete workflow for pretraining ImmuneFM is outlined below.

Activate the environment `immfm` (already created during container building)

## 1. Download CyTOF datasets

See the [data_download](data_download) folder for downloading and standardizing CyTOF datasets. Follow the instructions in [data_download/Readme.md](data_download/Readme.md).


---

## 3. Pretrain ImmuneFM

Run:

```bash
./run_pretrain.sh
```

This performs self-supervised pretraining on the downloaded CyTOF datasets.

Important:

- Use the provided vocabulary file:

```text
pretrain_cytof/vocab.json
```

```text
pretrain_flow/vocab.json
```

- The preprocessing statistics (bin edges) and checkpoints will be saved automatically.

---

## 4. Fine-tuning and benchmarking

Run:

```bash
./run_main.sh
```

This script performs:

- Fine-tuning on downstream datasets
- Benchmarking against baseline models
- Cross-validation experiments
- Metric generation and result saving

The script supports different:

- pooling strategies (mean, max, attention)
- dataset splits  (grouped, ungrouped)
- binning schemes (unifrom, quantile)
- model configurations (immunefm, immunefm_scratch, cytoset, logistic, logistic_immunefm, tabpfn_immunefm, tabpfn)

---