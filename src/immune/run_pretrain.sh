#!/bin/bash

# ==============================
# Directory for running pretraining
# ==============================

# RUN_DIR is the directory to save pretraining outputs (e.g., checkpoints, logs, parquet files, visualizations and scaler values for binning).
# Change it as needed. Make sure it exists before running the script and have the same vocab.json already inside it.    
# MinMax scaler values are saved in the same directory under different sub-directories: (e.g., scaler_robust__uniform, scaler_robust__quantile)
# Provide the same directory path to run_finetune.sh for the --pretrain_run_dir argument, so that run_finetune.sh can load the pretrained checkpoint and scaler values from this directory.

RUN_DIR="/workspaces/2025_syed_qadri/src/immune/save/pretrain_cytof_1"                # change folders as needed for different configurations, datasets...etc. 
VOCAB_FILE="/workspaces/2025_syed_qadri/src/immune/save/pretrain_cytof/vocab.json"    # Keep this same 
DATA_DIR="/mnt/scratch/username/cytof_datasets/"    # The same directly in which CyTOF datasets in .h5ad format are saved. Make sure the datasets are standardized using standardize_markers.ipynb

# ==============================
# CONFIG
# ==============================

BATCH_SIZE=1024
EPOCHS=55
MASK_RATIO=0.25

CELL_SAMPLING_RATIO=1.0     # Cells to sample from each .parquet file during pretraining. Set to 1.0 if already downsampled during downloading

# Data building params
MARKER_COL="marker_name"
COFACTOR=5.0
MIN_MARKERS=5               # Minimum number of markers in a cell, Cells with fewer than this number of markers will be filtered out during data building
SAMPLE_RATIO=1.0            # Cells to sample from each .h5ad file during data building. Set to 1.0 if already downsampled during downloading

# Binning params
N_BINS=10
LOW_PERCENTILE=1
HIGH_PERCENTILE=99
BINNING_STYLE="uniform"  # "uniform" or "quantile"

# ==============================
# RUN
# ==============================

echo "🚀 Starting full pipeline (build → binning → pretrain)..."

python pretrain.py \
  --run_dir $RUN_DIR \
  --data_dir $DATA_DIR \
  --vocab_file $VOCAB_FILE \
  --marker_col $MARKER_COL \
  --cofactor $COFACTOR \
  --min_markers $MIN_MARKERS \
  --sample_ratio $SAMPLE_RATIO \
  --n_bins $N_BINS \
  --low_percentile $LOW_PERCENTILE \
  --high_percentile $HIGH_PERCENTILE \
  --binning_style $BINNING_STYLE \
  --batch_size $BATCH_SIZE \
  --epochs $EPOCHS \
  --mask_ratio $MASK_RATIO \
  --cell_sampling_ratio $CELL_SAMPLING_RATIO \

echo "✅ Pipeline finished!"