<!-- These are examples of badges you might want to add to your README:
     please update the URLs accordingly

[![Built Status](https://api.cirrus-ci.com/github/<USER>/thesis.svg?branch=main)](https://cirrus-ci.com/github/<USER>/thesis)
[![ReadTheDocs](https://readthedocs.org/projects/thesis/badge/?version=latest)](https://thesis.readthedocs.io/en/stable/)
[![Coveralls](https://img.shields.io/coveralls/github/<USER>/thesis/main.svg)](https://coveralls.io/r/<USER>/thesis)
[![PyPI-Server](https://img.shields.io/pypi/v/thesis.svg)](https://pypi.org/project/thesis/)
[![Conda-Forge](https://img.shields.io/conda/vn/conda-forge/thesis.svg)](https://anaconda.org/conda-forge/thesis)
[![Monthly Downloads](https://pepy.tech/badge/thesis/month)](https://pepy.tech/project/thesis)
[![Twitter](https://img.shields.io/twitter/url/http/shields.io.svg?style=social&label=Twitter)](https://twitter.com/thesis)
-->

[![Project generated with PyScaffold](https://img.shields.io/badge/-PyScaffold-005CA0?logo=pyscaffold)](https://pyscaffold.org/)

# Master's Thesis - Foundation Model for Flow Cytometry

This repository contains the source code, experiments, and reproducible development environment for my Master's thesis. The project is a fork and extension of the original scGPT model.

## Quick Start: Launching the Environment

This project uses a VS Code Dev Container to ensure a completely reproducible environment with all system dependencies, Python packages, and GPU support included.

**Prerequisites:**
1.  Visual Studio Code
2.  The "Dev Containers" extension for VS Code

**To Launch:**
1.  Clone this repository:
    ```bash
    git clone https://git.informatik.uni-rostock.de/bckrlab/theses/master/2025_syed_qadri.git
    ```
2.  Open the cloned folder in VS Code.
3.  A pop-up will appear. Click **"Reopen in Container"**. (If missed, use `Ctrl+Shift+P` > "Rebuild and Reopen in Container").
4.  Run cd /workspaces/2025_syed_qadri/src/scGPT/examples
5.  For Pretraining run: `python pretrain.py \`
  `--data-source /mnt/scratch/gn2301/datasets/cellxgene/scbank/all_parquets \`
  `--vocab-path /workspaces/2025_syed_qadri/src/scGPT/scgpt/tokenizer/default_census_vocab.json \`
  `--save-dir ./save/whole_human \`
  `--max-seq-len 1600 \`
  `--batch-size 32 \`
  `--eval-batch-size 64 \`
  `--epochs 6 \`
  `--nlayers 12 \`
  `--nheads 8 \`
  `--embsize 512 \`
  `--d-hid 512 \`
  `--lr 0.0001 \`
  `--warmup-ratio-or-step 10000 \`
  `--fast-transformer True \`
  `--trunc-by-sample \`
  `--no-cls \`
  `--no-cce \`
  `--fp16`

The first launch will take several minutes to build the container. Subsequent launches will be very fast. You will then be inside a fully configured environment, ready for development.

## Project Structure

The repository is structured to separate the core library code from thesis-specific work.

```text
.
├── .devcontainer/              # Defines the reproducible Docker environment.
├── data/                       # For FCM datasets.
├── src/                        # The location of all modified source code.
│   └── scGPT/                  # The scGPT repository that will be modified.
│       ├── data                # For RNA-seq datasets.
│       ├── cellxgene           # Scripts for building pretraining data
│       ├── experiments     
│       ├── scgpt               # The core scgpt library code
│       ├── save                # saved model checkpoints
│       ├── tutorials       
└── scGPT_original_reference/   # (Git-ignored) A pristine copy of the original scGPT repo for reference.

```

## Key Changes & Rationale

This project's structure and environment differ significantly from the original scGPT repository to facilitate direct modification and ensure reproducibility.

*   **Unified Source Code:** The core `scgpt` library has been moved into `src/thesis/scGPT/scgpt/` to be directly modified and version-controlled as part of this single thesis repository.

*   **Containerized Environment:** The original dependency management (`Poetry`, `pyproject.toml`) has been entirely replaced by the `.devcontainer` configuration for a more robust setup.
    *   The `Dockerfile` starts from an official Microsoft Container Registry (MCR) base image, and then create two environments from `environment.scgpt.yml (Python 3.9)` and `environment.thesis.yml (Python 3.12)`.
    *   `cuda-toolkit 12.1`, `flash-attn 1.4.0` and `faiss-gpu` are installed inside `scgpt` environment, which is the main environment used for running all scripts and notebooks.

*   **Original Code for Reference:** A complete, untouched copy of the original `scGPT` repository is included in `scGPT_original_reference/`. This folder is ignored by Git but is available to compare against any modifications made in `src/thesis/scGPT/scgpt/`.


<!-- pyscaffold-notes -->

## Note

This project has been set up using PyScaffold 4.6. For details and usage
information on PyScaffold see https://pyscaffold.org/.
