#!/bin/bash
#SBATCH --job-name=immport_download
#SBATCH --output=logs/immport_download_%j.out
#SBATCH --error=logs/immport_download_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -e

# ==============================
# REPO + IMAGE
# ==============================
USER="qadri"
REPO_DIR="/home/${USER}/thesis/2025_syed_qadri"
IMAGE="${REPO_DIR}/immfm.sif"

# ==============================
# PATHS
# ==============================
BASE_MANIFEST_DIR="${REPO_DIR}/data_download/data_paths"

OUTPUT_BASE_DIR="/scratch_shared/${USER}/cytof_datasets"
TEMP_FCS_DIR="/scratch_shared/${USER}/cytof_datasets/temp_fcs"

# Change this to the actual location of your ImmPort download tool
IMMPORT_DOWNLOAD_TOOL_DIR="${REPO_DIR}/data_download/immport-data-download-tool"

mkdir -p "${OUTPUT_BASE_DIR}"
mkdir -p "${TEMP_FCS_DIR}"
mkdir -p "${REPO_DIR}/logs"

# ==============================
# CHECK CREDENTIALS
# ==============================
if [ -z "${IMMPORT_USERNAME}" ]; then
    echo "ERROR: IMMPORT_USERNAME is not set."
    exit 1
fi

if [ -z "${IMMPORT_PASSWORD}" ]; then
    echo "ERROR: IMMPORT_PASSWORD is not set."
    exit 1
fi

# ==============================
# RUN DOWNLOAD SCRIPT
# ==============================
apptainer exec \
    --bind /scratch_shared/${USER}:/scratch_shared/${USER} \
    --bind "${REPO_DIR}:${REPO_DIR}" \
    "${IMAGE}" \
    python "${REPO_DIR}/data_download/cytof_anndata.py" \
        --base_manifest_dir "${BASE_MANIFEST_DIR}" \
        --output_base_dir "${OUTPUT_BASE_DIR}" \
        --temp_fcs_dir "${TEMP_FCS_DIR}" \
        --subsample_ratio 0.1 \
        --delete_fcs_after \
        --immport_username "${IMMPORT_USERNAME}" \
        --immport_password "${IMMPORT_PASSWORD}" \
        --immport_download_tool_dir "${IMMPORT_DOWNLOAD_TOOL_DIR}"
