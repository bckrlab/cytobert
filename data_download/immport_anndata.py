import os
import subprocess
import requests
import json
import numpy as np
import zipfile
import shutil
import gdown
from pathlib import Path
from readfcs import read

# ----------------------------
# CONFIG
# ----------------------------
BASE_MANIFEST_DIR = Path("/workspaces/2025_syed_qadri/data_download/data_paths")
OUTPUT_BASE_DIR = Path("/mnt/scratch/username/datasets/anndata/")  # All datasets will be should be downloaded in this folder (one subfolder per dataset)

TEMP_FCS_DIR = Path("/mnt/scratch/username/tmp_fcs")
TEMP_FCS_DIR.mkdir(parents=True, exist_ok=True)

SUBSAMPLE_RATIO = 0.1
DELETE_FCS_AFTER = True
np.random.seed(42)

# 🔥 Google Drive config
DRIVE_FILE_ID = "15cY30-tb0Z6VmFGWC3ufpNJewyirAuqv"
ZIP_PATH = Path("/mnt/scratch/username/finetune_datasets.zip") # where the zip will be downloaded
EXTRACT_DIR = Path("/mnt/scratch/username/finetune_datasets")  # where the zip will be extracted

# Datasets for fine-tuning  are only available as a zip on Google Drive.
DRIVE_DATASETS = {
    "SDY997",
    "SDY788",
    "SDY2015",
    "SDY1733",
    "SDY1708",
    "SDY2011",
    "SDY1535",
}

# ----------------------------
# ImmPort CONFIG
# ----------------------------
USERNAME = " "
PASSWORD = " "

IMMPORT_TOKEN_URL = "https://www.immport.org/auth/token"
ASPERA_TOKEN_URL = "https://www.immport.org/data/download/token"

ASPERA_BIN_DIR = "/workspaces/2025_syed_qadri/data_download/immport-data-download-tool/aspera/cli/bin"
ASPERA_PRIVATE_KEY_FILE = "/workspaces/2025_syed_qadri/data_download/immport-data-download-tool/aspera/cli/etc/asperaweb_id_dsa.openssh"
ASPERA_USERNAME = "databrowser"
ASPERA_SERVER = "aspera-immport.niaid.nih.gov"

# ----------------------------
# GOOGLE DRIVE HANDLING
# ----------------------------
def download_and_extract_drive_data():
    marker_file = OUTPUT_BASE_DIR / ".drive_data_done"

    if marker_file.exists():
        print("⏭️ Drive datasets already prepared, skipping...")
        return

    # Download
    if not ZIP_PATH.exists():
        print("⬇️ Downloading datasets from Google Drive...")
        url = f"https://drive.google.com/uc?id={DRIVE_FILE_ID}"
        gdown.download(url, str(ZIP_PATH), quiet=False)

    # Extract
    if not EXTRACT_DIR.exists():
        print("📦 Extracting zip...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(EXTRACT_DIR)

    # Detect correct root (handles nested zip)
    subdirs = [d for d in EXTRACT_DIR.iterdir() if d.is_dir()]
    actual_root = subdirs[0] if len(subdirs) == 1 else EXTRACT_DIR

    print("📁 Copying datasets...")

    for dataset in DRIVE_DATASETS:
        src = actual_root / dataset
        dst = OUTPUT_BASE_DIR / dataset

        if not src.exists():
            print(f"⚠️ Missing in zip: {dataset}")
            continue

        if dst.exists():
            print(f"⏭️ Already exists: {dataset}")
            continue

        shutil.copytree(src, dst)
        print(f"✅ Copied: {dataset}")

    # mark completion
    marker_file.touch()


# ----------------------------
# TOKEN HELPERS
# ----------------------------
def request_immport_token():
    r = requests.post(IMMPORT_TOKEN_URL, data={'username': USERNAME, 'password': PASSWORD})
    return r.json().get('access_token') if r.status_code == 200 else None


def request_aspera_token(file_path, token):
    headers = {'Authorization': f"bearer {token}", 'Content-Type': "application/json"}
    payload = json.dumps({"paths": [file_path]})
    r = requests.post(ASPERA_TOKEN_URL, headers=headers, data=payload)
    return r.json().get('token') if r.status_code == 200 else None


# ----------------------------
# DOWNLOAD FCS
# ----------------------------
def download_fcs(file_path, token):
    aspera_token = request_aspera_token(file_path, token)
    if not aspera_token:
        print(f"⚠️ Skipping unavailable file: {file_path}")
        return None

    ascp_path = ASPERA_BIN_DIR + "/linux/ascp"

    remote_path = f'{ASPERA_SERVER}:"{file_path}"'
    local_path = f'"{TEMP_FCS_DIR}"'

    command = f'{ascp_path} -q -T -l 300m -i {ASPERA_PRIVATE_KEY_FILE} -P33001 -W {aspera_token} --user={ASPERA_USERNAME} {remote_path} {local_path}'
    
    subprocess.call(command, shell=True)

    return TEMP_FCS_DIR / os.path.basename(file_path)


# ----------------------------
# PROCESS FCS → AnnData
# ----------------------------
def process_fcs(fcs_path, output_dir):
    try:
        adata = read(str(fcs_path), ignore_offset_error=True)

        if SUBSAMPLE_RATIO:
            n = adata.n_obs
            k = int(n * SUBSAMPLE_RATIO)

            if k == 0:
                return False

            idx = np.random.choice(n, k, replace=False)
            adata = adata[idx].copy()

        out_file = output_dir / f"{fcs_path.stem}.h5ad"
        adata.write_h5ad(out_file)

        print(f"✅ Saved: {out_file.name}")
        return True

    except Exception as e:
        print(f"❌ Failed: {fcs_path.name} | {e}")
        return False


# ----------------------------
# MAIN PIPELINE
# ----------------------------
def run_pipeline():
    # Step 1: handle Drive datasets
    download_and_extract_drive_data()

    # Step 2: ImmPort processing
    token = request_immport_token()
    if not token:
        print("❌ ImmPort authentication failed")
        return

    for dataset_dir in BASE_MANIFEST_DIR.iterdir():
        if not dataset_dir.is_dir():
            continue

        name = dataset_dir.name

        if name in DRIVE_DATASETS:
            print(f"⏭️ Skipping (Drive): {name}")
            continue

        print(f"\n📁 Processing: {name}")

        out_dir = OUTPUT_BASE_DIR / name
        out_dir.mkdir(parents=True, exist_ok=True)

        for manifest in dataset_dir.glob("*.txt"):
            with open(manifest) as f:
                paths = [line.strip() for line in f if line.strip()]

            for p in paths:
                fcs = download_fcs(p, token)
                if not fcs or not fcs.exists():
                    continue

                ok = process_fcs(fcs, out_dir)

                if ok and DELETE_FCS_AFTER:
                    fcs.unlink()


# ----------------------------
# RUN
# ----------------------------
if __name__ == "__main__":
    run_pipeline()