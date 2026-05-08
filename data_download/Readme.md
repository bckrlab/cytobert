# CyTOF Dataset Download and Preprocessing Guide

This guide describes the complete pipeline for downloading and preprocessing CyTOF datasets used in this project.

---

# Step 1: Install the modified `readfcs` package

The pipeline uses a modified version of the `readfcs` package.

Install it using:

```bash
pip install -e /workspaces/2025_syed_qadri/readfcs
```
The package should already be installed after building the container.

---

# Step 2: Create an ImmPort account

Create an account on the ImmPort Shared Data Portal:

https://www.immport.org

---

# Step 3: Install ImmPort download tool

Install the ImmPort data download tool from:

https://docs.immport.org/filedownload/tool/ 

The script expects the directory structure of the original tool to remain unchanged because it automatically locates the Aspera binaries and authentication keys.

---

# Step 4: Prepare manifest files

Create a directory containing dataset-specific manifest files with the following structure:

```text
data_paths/
├── SDY1479/
│   └── *.txt
├── SDY1535/
│   └── *.txt
├── SDY1708/
│   └── *.txt
...
```

Each `.txt` file should contain ImmPort file paths for one dataset.

---

# Step 5: Run `cytof_download.py`

The script downloads:
- preprocessed fine-tuning datasets from Google Drive
- remaining datasets directly from ImmPort
- username and password same for loggin in immport shared data portal

All datasets are saved in `.h5ad` AnnData format.

---

## Example command

```bash
python cytof_download.py \
  --base_manifest_dir /workspaces/2025_syed_qadri/data_download/data_paths \
  --output_base_dir /mnt/scratch/username/datasets/anndata \
  --temp_fcs_dir /mnt/scratch/username/tmp_fcs \
  --zip_path /mnt/scratch/username/finetune_datasets.zip \
  --extract_dir /mnt/scratch/username/finetune_datasets \
  --immport_download_tool_dir /path/to/immport-data-download-tool \
  --immport_username YOUR_USERNAME \
  --immport_password 'YOUR_PASSWORD' \
  --delete_fcs_after
```

---

# Output structure

All datasets are saved in:

```text
/mnt/scratch/username/datasets/anndata/
```

Each dataset is stored in its own subdirectory:

```text
anndata/
├── SDY1479/
├── SDY1535/
├── SDY1708/
├── SDY1733/
├── SDY788/
├── SDY997/
...
```

---

# Fine-tuning datasets

The following fine-tuning datasets are already available as a preprocessed Google Drive archive and are automatically downloaded by the script.

These datasets are copied directly into the output directory and are not reprocessed.

---

# Cell subsampling

For datasets downloaded from ImmPort, the script randomly samples a fixed percentage of cells from each `.fcs` file without replacement.

The sampling ratio can be controlled using:

```bash
--subsample_ratio
```

Example:

```bash
--subsample_ratio 0.1
```

This keeps 10% of cells from every ImmPort dataset file.

---

# Temporary FCS files

Raw `.fcs` files are downloaded into:

```text
--temp_fcs_dir
```

If `--delete_fcs_after` is specified, temporary `.fcs` files are automatically removed after successful conversion to `.h5ad`.

---

# Step 6: Standardize marker names

After downloading all datasets, run:

```text
standardize_markers.ipynb
```

Run all notebook cells sequentially.
