import sys
import os
import shutil
import subprocess
import requests
import json
import platform
import pandas as pd
from io import StringIO

# Add your tool path if needed
sys.path.append("/workspaces/2025_syed_qadri/data_download/immport-data-download-tool")

# ImmPort config
API_ENDPOINT_BASE_URL = "https://www.immport.org"
DATA_QUERY_URL = API_ENDPOINT_BASE_URL + "/data/query"
IMMPORT_TOKEN_URL = API_ENDPOINT_BASE_URL + "/auth/token"
ASPERA_TOKEN_URL = API_ENDPOINT_BASE_URL + "/data/download/token"

ASPERA_BIN_DIR = "/workspaces/2025_syed_qadri/data_download/immport-data-download-tool/aspera/cli/bin"
ASPERA_PRIVATE_KEY_FILE = "/workspaces/2025_syed_qadri/data_download/immport-data-download-tool/aspera/cli/etc/asperaweb_id_dsa.openssh"
ASPERA_USERNAME = "databrowser"
ASPERA_SERVER = "aspera-immport.niaid.nih.gov"

# ----------------------------
# Token helpers
# ----------------------------
def request_immport_token(username, password):
    r = requests.post(IMMPORT_TOKEN_URL, data={'username': username, 'password': password})
    return r.json().get('access_token') if r.status_code == 200 else None

def request_aspera_token(file_path, immport_token):
    headers = {'Authorization': f"bearer {immport_token}", 'Content-Type': "application/json"}
    payload = json.dumps({ "paths": [file_path] })
    r = requests.post(ASPERA_TOKEN_URL, headers=headers, data=payload)
    return r.json().get('token') if r.status_code == 200 else None

# ----------------------------
# Downloader
# ----------------------------
def api_file_download(username, password, file_path, output_directory):
    immport_token = request_immport_token(username, password)
    if not immport_token:
        print(f"❌ Failed auth for: {file_path}")
        return
    aspera_token = request_aspera_token(file_path, immport_token)
    if not aspera_token:
        print(f"❌ Failed Aspera token for: {file_path}")
        return

    # Pick OS executable
    os_name = platform.system()
    if os_name == "Linux":
        hardware = platform.machine()
        ascp_path = ASPERA_BIN_DIR + ("/linux/ascp" if hardware == "x86_64" else "/linux32/ascp")
    elif os_name == "Darwin":
        ascp_path = ASPERA_BIN_DIR + "/osx/ascp"
    else:
        raise RuntimeError("Unsupported OS: " + os_name)

    # Quote paths with spaces
    remote_path = f'{ASPERA_SERVER}:"{file_path}"'
    local_path = f'"{output_directory}"'

    # Build and run command
    command = f'{ascp_path} -v -L {local_path} -i {ASPERA_PRIVATE_KEY_FILE} -O33001 -P33001 -W {aspera_token} --user={ASPERA_USERNAME} -p {remote_path} {local_path}'
    print("Downloading:", file_path)
    subprocess.call(command, shell=True)

# ----------------------------
# MAIN USAGE
# ----------------------------
if __name__ == "__main__":
    username = "haseeb"
    password = "Karachi@1999"

    manifest_file = "/workspaces/2025_syed_qadri/data_download/data/SDY1733/SDY1733-DR58_manifest_paths_cleaned.txt"  # your .txt file path
    out_dir = "/mnt/scratch/gn2301/FlowRepo/anndata4/SDY1733_testing"  # your output directory
    os.makedirs(out_dir, exist_ok=True)

    with open(manifest_file, "r") as f:
        file_paths = [line.strip() for line in f if line.strip()]

    for file_path in file_paths:
        try:
            api_file_download(username, password, file_path, out_dir)
        except Exception as e:
            print(f"❌ Error downloading {file_path}: {e}")