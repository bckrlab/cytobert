# ImmuneFM Training Pipeline

The pipeline consists of two stages:

1. Pretraining  
2. Downstream fine-tuning  

---

# Step 1: Run pretraining

Run:

```bash
bash run_pretrain.sh
```

The script automatically:
- builds parquet files from `.h5ad` datasets
- computes scaler/binning statistics
- runs Transformer pretraining

Important configuration variables inside `run_pretrain.sh`:

```bash
RUN_DIR
VOCAB_FILE
DATA_DIR
BINNING_STYLE
N_BINS
```

Notes:
- `vocab.json` must already exist inside `RUN_DIR`
- scaler values and checkpoints are saved inside `RUN_DIR`
- `BINNING_STYLE` and `N_BINS` must remain consistent during downstream fine-tuning

---

# Step 2: Run downstream fine-tuning

Run:

```bash
bash run_finetune.sh
```

The script automatically loops over:
- datasets
- pooling methods
- split strategies
- sample sizes
- binning methods

Supported models:

```text
immunefm
immunefm_scratch
logistic
cytoset
tabpfn
tabpfn_immunefm
```

Important configuration variables inside `run_finetune.sh`:

```bash
datasets
poolings
sample_sizes
split
binning_method
models
```

Notes:
- `grouped` split keeps samples from the same patient in the same fold
- `ungrouped` split allows samples from the same patient in different folds
- `BINNING_STYLE` and `N_BINS` must match pretraining settings

Outputs are saved inside:

```text
Results/<pooling>/<sample_size>/<binning>/<split>/<dataset>
```