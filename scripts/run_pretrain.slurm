#!/bin/bash
#SBATCH --job-name=immfm_pretrain
#SBATCH --output=/home/qadri/thesis/2025_syed_qadri/logs/pretrain_%j.out
#SBATCH --error=/home/qadri/thesis/2025_syed_qadri/logs/pretrain_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --export=ALL

set -e

# ==============================
# REPO + IMAGE
# ==============================
REPO_DIR="/home/qadri/thesis/2025_syed_qadri"
IMAGE="${REPO_DIR}/immfm.sif"

cd "${REPO_DIR}/src/immune"

mkdir -p "${REPO_DIR}/logs"

# ==============================
# Directory for running pretraining
# ==============================

RUN_DIR="${REPO_DIR}/src/immune/save/pretrain_cytof_1"
VOCAB_FILE="${REPO_DIR}/src/immune/save/pretrain_cytof/vocab.json"

# This should point to the folder containing SDY1479, SDY1535, SDY1708, ...
DATA_DIR="/scratch_shared/qadri/cytof_datasets/anndata"

mkdir -p "${RUN_DIR}"

# ==============================
# CONFIG
# ==============================

BATCH_SIZE=1024
EPOCHS=55
MASK_RATIO=0.25

CELL_SAMPLING_RATIO=1.0

# Data building params
MARKER_COL="marker_name"
COFACTOR=5.0
MIN_MARKERS=5
SAMPLE_RATIO=1.0

# Binning params
N_BINS=10
LOW_PERCENTILE=1
HIGH_PERCENTILE=99
BINNING_STYLE="uniform"

# ==============================
# CHECK PATHS
# ==============================

if [ ! -f "${IMAGE}" ]; then
    echo "ERROR: Apptainer image not found: ${IMAGE}"
    exit 1
fi

if [ ! -d "${DATA_DIR}" ]; then
    echo "ERROR: DATA_DIR not found: ${DATA_DIR}"
    exit 1
fi

if [ ! -f "${VOCAB_FILE}" ]; then
    echo "ERROR: VOCAB_FILE not found: ${VOCAB_FILE}"
    exit 1
fi

# ==============================
# RUN
# ==============================

echo "Starting full pipeline: build → binning → pretrain"
echo "REPO_DIR: ${REPO_DIR}"
echo "DATA_DIR: ${DATA_DIR}"
echo "RUN_DIR: ${RUN_DIR}"
echo "VOCAB_FILE: ${VOCAB_FILE}"

apptainer exec --nv \
    --bind /scratch_shared/qadri:/scratch_shared/qadri \
    --bind "${REPO_DIR}:${REPO_DIR}" \
    "${IMAGE}" \
    python pretrain.py \
        --run_dir "${RUN_DIR}" \
        --data_dir "${DATA_DIR}" \
        --vocab_file "${VOCAB_FILE}" \
        --marker_col "${MARKER_COL}" \
        --cofactor "${COFACTOR}" \
        --min_markers "${MIN_MARKERS}" \
        --sample_ratio "${SAMPLE_RATIO}" \
        --n_bins "${N_BINS}" \
        --low_percentile "${LOW_PERCENTILE}" \
        --high_percentile "${HIGH_PERCENTILE}" \
        --binning_style "${BINNING_STYLE}" \
        --batch_size "${BATCH_SIZE}" \
        --epochs "${EPOCHS}" \
        --mask_ratio "${MASK_RATIO}" \
        --cell_sampling_ratio "${CELL_SAMPLING_RATIO}"

echo "Pipeline finished!"