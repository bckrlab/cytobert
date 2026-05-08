# ==============================
# CONFIG
# ==============================
datasets=(SDY788)                # Loop over datasets (SDY2015 SDY1733 SDY997 SDY1708 SDY788 SDY1535 SDY2011). 
poolings=(mean max attention)     # Loop over pooling methods (e.g., mean, max, attention). 
sample_sizes=(512)                # Number of cells from each sample file 
split=(grouped)                   # (grouped ungrouped) Loop over data splits (grouped means samples from the same patient are in the same split, ungrouped means samples from the same patient can be in different splits)
binning_method=(uniform)          # (uniform quantile) Binning method used during pretraining, keep it consistent with the one used during pretraining to avoid model weight mismatch error during loading pretrained checkpoint in main.py
subsamples=2                      # Number of subsamples from each sample file (i.e., 2 distinctsubsamples of 512 cells each)
epochs=30
bins=10                           # Keep it consistent with the number of bins used during pretraining, otherwise model weight mismatch error will occur
models=(immunefm,immunefm_scratch,logistic,cytoset,tabpfn,tabpfn_immunefm)     # for training immunefm for scratch, simply comment out the checkpoint argument in main.py and set models=(immunefm)
k_folds=3
data_dir="/mnt/scratch/username/finetune_datasets"   # Base directory for input data (anndata files) for all datasets. Make sure to have the same directory path in main.py for the --data_dir argument.

# ==============================
# LOOP
# ==============================
for dataset in "${datasets[@]}"; do
  for pooling in "${poolings[@]}"; do
    for sample_size in "${sample_sizes[@]}"; do
      for split in "${split[@]}"; do
        for binning in "${binning_method[@]}"; do
          echo "Running: $dataset | $pooling | $sample_size | $split | $binning"

          # Handle SDY997 special path
          data_dir="/mnt/scratch/gn2301/FlowRepo/anndata5/$dataset"

          label_csv="/workspaces/2025_syed_qadri/src/immune/labels/${split}/${dataset}.csv"
          output_dir="/workspaces/2025_syed_qadri/src/immune/Results/${pooling}/${sample_size}/${binning}/${split}/${dataset}"

          source ~/.bashrc
          conda activate scgpt

          python run_finetune.py \
            --label_csv $label_csv \
            --checkpoint /workspaces/2025_syed_qadri/src/immune/pretrain_data/checkpoints_robust__${binning}/immunefm_epoch_55.pt \
            --data_dir $data_dir \
            --vocab_json /workspaces/2025_syed_qadri/src/immune/pretrain_data/vocab.json \
            --pretrain_run_dir /workspaces/2025_syed_qadri/src/immune/pretrain_data \
            --scaler_name scaler_robust__${binning} \
            --output_dir $output_dir \
            --epochs $epochs \
            --cells_per_sample $sample_size \
            --n_subsamples $subsamples \
            --pooling $pooling \
            --dropout 0.1 \
            --k_folds $k_folds \
            --device cuda \
            --models ${models[@]} \
            --oversample_minority \
            --n_bins $bins
        done
      done
    done
  done
done