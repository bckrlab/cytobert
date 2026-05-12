# CyTOF Dataset Download and Preprocessing Guide

This guide describes the complete pipeline for downloading and standardizing CyTOF datasets used in this project.

---

# Step 1: Install the modified `readfcs` package

Activate the environment `immfm` (already created during container building).

The pipeline uses a modified version of the `readfcs` package. The package should already be installed after building the container. To ensure you can install again using:

```bash
pip install -e /workspaces/2025_syed_qadri/readfcs
```

---

# Step 2: Create an ImmPort account

Create an account on the ImmPort Shared Data Portal:

https://www.immport.org

---

# Step 3: Install immPort-data-download-tool

The immport-data-download-tool is already downloaded in the `/data_download/immport-data-download-tool/`.  You can also download the tool from ImmPort:

https://docs.immport.org/filedownload/tool/ 

The script expects the directory structure of the original tool to remain unchanged because it automatically locates the Aspera binaries and authentication keys.

---

# Step 4: Manifest files with data paths

Directory containing dataset-specific manifest files is already provided with the following structure:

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

# Step 5: Run `cytof_anndata.py`

The script downloads:
- datasets directly from ImmPort in `.h5ad` AnnData format.
- username and password same for loggin in immport shared data portal

---

## Example command

```bash
python cytof_anndata.py \
  --base_manifest_dir /workspaces/2025_syed_qadri/data_download/data_paths \
  --output_base_dir /mnt/scratch/username/cytof_datasets/ \
  --temp_fcs_dir /mnt/scratch/username/cytof_datasets/tmp_fcs \
  --immport_download_tool_dir /workspaces/2025_syed_qadri/data_download/immport-data-download-tool \
  --immport_username YOUR_USERNAME \
  --immport_password 'YOUR_PASSWORD' \
  --delete_fcs_after
```

---

# Step 6: Standardize marker names

After downloading all datasets, run all cells in notebook:

```text
standardize_markers.ipynb
```

# Output structure

All datasets are saved in:

```text
output_bas_dir: /mnt/scratch/username/cytof_datasets/
```

Each dataset is stored in its own subdirectory:

```text
cytof_datasets/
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

The fine-tuning datasets SDY1733, SDY2015, SDY997, SDY998, SDY1535, SDY1708 and SDY788 are also available with standardized markers. However, due to large size of files, only 10% cells are sampled from each file. Google Drive: https://drive.google.com/file/d/15cY30-tb0Z6VmFGWC3ufpNJewyirAuqv/view?usp=sharing 

Recommended: download full datasets from the cytof_anndata.py script and standardize via standardize_markers.ipynb

---

# Cell subsampling

For datasets downloaded from ImmPort, the script randomly samples a fixed percentage of cells (default 10%) from each `.fcs` file without replacement.

The sampling ratio can be controlled using:

Example:

```bash
--subsample_ratio 0.2
```

This keeps 20% of cells from every ImmPort dataset file.

---

# Temporary FCS files

Raw `.fcs` files are downloaded into:

```text
--temp_fcs_dir
```

If `--delete_fcs_after` is specified, temporary `.fcs` files are automatically removed after successful conversion to `.h5ad`.

