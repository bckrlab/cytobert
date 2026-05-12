import os
import argparse
import subprocess
import requests
import json
import numpy as np
from pathlib import Path
from readfcs import read


# ----------------------------
# ARGUMENTS
# ----------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Download CyTOF datasets from ImmPort and save them as AnnData .h5ad files."
    )

    parser.add_argument(
        "--base_manifest_dir",
        type=Path,
        default=Path("/workspaces/2025_syed_qadri/data_download/data_paths"),
        help="Directory containing dataset subfolders with ImmPort manifest .txt files.",
    )

    parser.add_argument(
        "--output_base_dir",
        type=Path,
        required=True,
        help="Output directory where all dataset subfolders will be saved.",
    )

    parser.add_argument(
        "--temp_fcs_dir",
        type=Path,
        required=True,
        help="Temporary directory where FCS files will be downloaded before conversion.",
    )

    parser.add_argument(
        "--subsample_ratio",
        type=float,
        default=0.1,
        help="Fraction of cells to sample from each ImmPort FCS file.",
    )

    parser.add_argument(
        "--delete_fcs_after",
        action="store_true",
        help="Delete temporary FCS files after successful conversion.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for cell subsampling.",
    )

    parser.add_argument(
        "--immport_username",
        type=str,
        required=True,
        help="ImmPort username.",
    )

    parser.add_argument(
        "--immport_password",
        type=str,
        required=True,
        help="ImmPort password.",
    )

    parser.add_argument(
        "--immport_download_tool_dir",
        type=Path,
        required=True,
        help="Base directory of immport-data-download-tool.",
    )

    return parser.parse_args()


# ----------------------------
# CONSTANTS
# ----------------------------
IMMPORT_TOKEN_URL = "https://www.immport.org/auth/token"
ASPERA_TOKEN_URL = "https://www.immport.org/data/download/token"

ASPERA_USERNAME = "databrowser"
ASPERA_SERVER = "aspera-immport.niaid.nih.gov"


# ----------------------------
# TOKEN HELPERS
# ----------------------------
def request_immport_token(username, password):
    r = requests.post(
        IMMPORT_TOKEN_URL,
        data={"username": username, "password": password},
    )

    return r.json().get("access_token") if r.status_code == 200 else None


def request_aspera_token(file_path, token):
    headers = {
        "Authorization": f"bearer {token}",
        "Content-Type": "application/json",
    }

    payload = json.dumps({"paths": [file_path]})

    r = requests.post(
        ASPERA_TOKEN_URL,
        headers=headers,
        data=payload,
    )

    return r.json().get("token") if r.status_code == 200 else None


# ----------------------------
# DOWNLOAD FCS
# ----------------------------
def download_fcs(
    file_path,
    token,
    temp_fcs_dir,
    aspera_bin_dir,
    aspera_private_key_file,
):
    aspera_token = request_aspera_token(file_path, token)

    if not aspera_token:
        print(f"⚠️ Skipping unavailable file: {file_path}")
        return None

    ascp_path = str(aspera_bin_dir) + "/linux/ascp"

    remote_path = f'{ASPERA_SERVER}:"{file_path}"'
    local_path = f'"{temp_fcs_dir}"'

    command = (
        f"{ascp_path} "
        f"-q -T -l 300m "
        f"-i {aspera_private_key_file} "
        f"-P33001 "
        f"-W {aspera_token} "
        f"--user={ASPERA_USERNAME} "
        f"{remote_path} "
        f"{local_path}"
    )

    subprocess.call(command, shell=True)

    return temp_fcs_dir / os.path.basename(file_path)


# ----------------------------
# PROCESS FCS → AnnData
# ----------------------------
def process_fcs(fcs_path, output_dir, subsample_ratio):
    try:
        adata = read(str(fcs_path), ignore_offset_error=True)

        if subsample_ratio:
            n = adata.n_obs
            k = int(n * subsample_ratio)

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
def run_pipeline(args):
    np.random.seed(args.seed)

    args.output_base_dir.mkdir(parents=True, exist_ok=True)
    args.temp_fcs_dir.mkdir(parents=True, exist_ok=True)

    aspera_bin_dir = args.immport_download_tool_dir / "aspera" / "cli" / "bin"

    aspera_private_key_file = (
        args.immport_download_tool_dir
        / "aspera"
        / "cli"
        / "etc"
        / "asperaweb_id_dsa.openssh"
    )

    token = request_immport_token(
        args.immport_username,
        args.immport_password,
    )

    if not token:
        print("❌ ImmPort authentication failed")
        return

    for dataset_dir in args.base_manifest_dir.iterdir():
        if not dataset_dir.is_dir():
            continue

        name = dataset_dir.name

        print(f"\n📁 Processing: {name}")

        out_dir = args.output_base_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)

        manifest_files = list(dataset_dir.glob("*.txt"))

        if not manifest_files:
            print(f"⚠️ No manifest .txt files found for {name}")
            continue

        for manifest in manifest_files:
            with open(manifest) as f:
                paths = [line.strip() for line in f if line.strip()]

            for p in paths:
                fcs = download_fcs(
                    file_path=p,
                    token=token,
                    temp_fcs_dir=args.temp_fcs_dir,
                    aspera_bin_dir=aspera_bin_dir,
                    aspera_private_key_file=aspera_private_key_file,
                )

                if not fcs or not fcs.exists():
                    continue

                ok = process_fcs(
                    fcs_path=fcs,
                    output_dir=out_dir,
                    subsample_ratio=args.subsample_ratio,
                )

                if ok and args.delete_fcs_after:
                    fcs.unlink()


# ----------------------------
# RUN
# ----------------------------
if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)