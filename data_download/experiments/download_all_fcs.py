import os
from pathlib import Path
import subprocess
import shutil

# === CONFIG ===
TOOL_DIR = Path("/workspaces/2025_syed_qadri/data_download/immport-data-download-tool")
DOWNLOAD_SCRIPT = TOOL_DIR / "bin" / "downloadImmportData.sh"

# Source manifest from ImmPort (adjust name if needed)
MANIFEST_SRC = Path("/workspaces/2025_syed_qadri/data_download/paths/SDY207-DR58_manifest.txt")

# Clean manifest with only paths (one per line)
MANIFEST_CLEAN = Path("/workspaces/2025_syed_qadri/data_download/paths/SDY207_manifest_paths.txt")

# Final destination for all FCS files
OUT_DIR = Path("/mnt/scratch/gn2301/Immport/SDY207")

USERNAME = "haseeb"
PASSWORD = "Karachi@1999"

if USERNAME is None or PASSWORD is None:
    raise RuntimeError("Please set IMMPORT_USERNAME and IMMPORT_PASSWORD as environment variables.")

def build_clean_manifest():
    """
    Extract the PATH column (3rd column) from SDY3008-DR58_manifest.txt.
    Lines begin with:
        STUDY_ASSESSION   FILE_NAME   PATH   MD5...
    So PATH is column index 2 (0-based).
    """
    paths = []

    with MANIFEST_SRC.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("STUDY_ASSESSION"):
                continue

            parts = line.split("\t")  # TAB-SEPARATED FILE
            if len(parts) < 3:
                continue

            path = parts[2].strip()
            if path.lower().endswith(".fcs"):
                paths.append(path)

    if not paths:
        raise RuntimeError("No .fcs paths found in manifest source — check PATH column.")

    MANIFEST_CLEAN.write_text("\n".join(paths) + "\n")
    print(f"Clean manifest written to: {MANIFEST_CLEAN}")
    print(f"Number of FCS files listed: {len(paths)}")


def run_download_tool():
    """
    Call the ImmPort download shell script using the clean manifest.
    This will download all FCS files into the tool's default locations.
    """
    cmd = [
        str(DOWNLOAD_SCRIPT),
        USERNAME,
        PASSWORD,
        f"--manifest-file={str(MANIFEST_CLEAN)}",
        "--verbose",
    ]

    print("Running download command:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=False)  # don't crash on partial failures


def collect_downloaded_files():
    """
    Find all .fcs files under the tool directory and move them into OUT_DIR.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    search_root = TOOL_DIR  # files usually end up under bin/ or data/
    found = list(search_root.rglob("*.fcs"))

    if not found:
        print("No .fcs files found under tool directory. "
              "Check that the download actually succeeded.")
        return

    print(f"Found {len(found)} .fcs files, moving to {OUT_DIR} ...")

    for p in found:
        dest = OUT_DIR / p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  Moving {p} -> {dest}")
        shutil.move(str(p), str(dest))

    print("Done moving files.")


if __name__ == "__main__":
    print("=== Building clean manifest ===")
    build_clean_manifest()

    print("\n=== Running ImmPort bulk downloader ===")
    run_download_tool()

    print("\n=== Collecting downloaded .fcs files into final folder ===")
    collect_downloaded_files()

    print("\nAll done. Check:", OUT_DIR)
