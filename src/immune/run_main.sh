# ==============================
# CONFIG
# ==============================
datasets=(SDY1708 SDY1733 SDY2015)            # Loop over datasets (SDY2015 SDY1733 SDY997 SDY1708 SDY788 SDY1535 SDY2011). OR (AML, HEUvsUE, HVTN)
poolings=(mean)                              # Loop over pooling methods (e.g., mean, max, attention). 
sample_sizes=(512)                           # Number of cells per subsample 
split=(grouped)                              # (grouped ungrouped) Loop over data splits (gropued: patient-wise split, ungrouped: random file-wise split)
binning_method=(uniform)                     # (uniform quantile) Binning method same as used during pretraining.
subsamples=2                                 # Number of subsamples from each sample file (2 distinct subsamples of 512 cells each)
epochs=30
bins=10                                      # Same as used during pretraining, otherwise model weight mismatch error will occur
models=(immunefm,immunefm_scratch,logistic,cytoset,tabpfn,tabpfn_immunefm,logistic_immunefm)  # Benchark agains model of your choice.
k_folds=3
data_base_dir="/mnt/scratch/username/datasets"              # Base directory for input data (anndata files) for all datasets.
outuput_base_dir="/workspaces/2025_syed_qadri/src/immune/Results"         # Base directory for all outputs (e.g., trained model checkpoints, logs, metrics) for all datasets. 
label_base_csv="/workspaces/2025_syed_qadri/src/immune/labels"            # The same label csv file in which sample IDs and their corresponding labels are saved. Make sure to have the same directory path in main.py for the --label_csv argument.
pretrain_run_dir="/workspaces/2025_syed_qadri/src/immune/save/pretrain_cytof"  # OR (immune/pretrai_flow) The same directory path used in run_pretrain.sh for the --pretrain_run_dir argument, so that main.py can load the pretrained checkpoint and scaler values from this directory.
vocab_json="${pretrain_run_dir}/vocab.json"                               # The same vocab.json file used during pretraining.

# ==============================
# LOOP
# ==============================
for dataset in "${datasets[@]}"; do
  for pooling in "${poolings[@]}"; do
    for sample_size in "${sample_sizes[@]}"; do
      for split in "${split[@]}"; do
        for binning in "${binning_method[@]}"; do
          echo "Running: $dataset | $pooling | $sample_size | $split | $binning"

          data_dir="${data_base_dir}/${dataset}"
          label_csv="${label_base_csv}/${split}/${dataset}.csv"
          output_dir="${outuput_base_dir}/${pooling}/${sample_size}/${binning}/${split}/${dataset}"
          checkpoint="${pretrain_run_dir}/checkpoints_robust__${binning}/immunefm_epoch_55.pt" 

          source ~/.bashrc
          conda activate immfm

          python main.py \
            --label_csv $label_csv \
            --checkpoint $checkpoint \
            --data_dir $data_dir \
            --vocab_json $vocab_json \
            --pretrain_run_dir $pretrain_run_dir \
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