import os
import json
import re
import numpy as np
import pandas as pd
from fcsparser import parse

# -----------------------------
# Config
# -----------------------------
COFACTOR = 5.0
CELL_SAMPLE_RATIO = 0.1

STUDY_DIR = "/mnt/scratch/gn2301/Immport/SDY2011"
RUN_DIR = "/workspaces/2025_syed_qadri/src/immune/runs/full"
OUT_DIR = os.path.join(RUN_DIR, "parquet")

VOCAB_JSON = os.path.join(RUN_DIR, "vocab.json")

os.makedirs(OUT_DIR, exist_ok=True)
assert 0 < CELL_SAMPLE_RATIO <= 1.0


# -----------------------------
# Utils
# -----------------------------
def arcsinh_transform(x):
    return np.arcsinh(x / COFACTOR)


def normalize_marker(pns: str):
    """
    Extract biological marker from PnS string.
    Examples:
      158Gd_CCR7      -> CCR7
      176Yb_HLA_DR    -> HLA_DR
      153Eu_PD_L1     -> PDL1
      162Dy_FoxP3     -> FOXP3
    """
    if "_" not in pns:
        return None

    marker = pns.split("_", 1)[1]

    marker = marker.upper()
    marker = marker.replace("-", "")
    marker = marker.replace("_", "")
    marker = marker.replace("PDL1", "PDL1")
    marker = marker.replace("PD1", "PD1")

    return marker


def get_pns(meta, idx):
    ch = meta["_channels_"]

    if "$PnS" in ch.columns:
        val = ch.loc[idx]["$PnS"]
        if pd.notna(val):
            return str(val)

    key = f"$P{idx}S"
    return str(meta[key]) if key in meta else None


# -----------------------------
# Main
# -----------------------------
def main():
    with open(VOCAB_JSON) as f:
        vocab = json.load(f)

    fcs_files = sorted(
        f for f in os.listdir(STUDY_DIR) if f.endswith(".fcs")
    )

    print(f"[INFO] Found {len(fcs_files)} FCS files")

    for fname in fcs_files:
        print(f"\n[INFO] Processing {fname}")

        meta, data = parse(
            os.path.join(STUDY_DIR, fname),
            reformat_meta=True,
            channel_naming="$PnN"
        )

        ch = meta["_channels_"]

        marker_entries = []

        for idx in ch.index:
            pnn = str(ch.loc[idx]["$PnN"])
            pns = get_pns(meta, idx)

            if pns is None or pnn not in data.columns:
                continue

            marker = normalize_marker(pns)
            if marker is None or marker not in vocab:
                continue

            marker_entries.append((vocab[marker], pnn))

        if not marker_entries:
            print("[WARN] No valid markers found — skipping")
            continue

        marker_entries.sort(key=lambda x: x[0])
        marker_ids = [m[0] for m in marker_entries]
        pnns = [m[1] for m in marker_entries]

        expr = data[pnns].to_numpy(dtype=np.float32)
        expr = arcsinh_transform(expr)

        n_total = expr.shape[0]
        n_sample = max(1, int(n_total * CELL_SAMPLE_RATIO))
        idx = np.random.choice(n_total, n_sample, replace=False)
        expr = expr[idx]

        df = pd.DataFrame({
            "cell_id": np.arange(expr.shape[0], dtype=np.int64),
            "marker_ids": [marker_ids] * expr.shape[0],
            "expr_values": expr.tolist()
        })

        out_path = os.path.join(
            OUT_DIR, fname.replace(".fcs", ".parquet")
        )
        df.to_parquet(out_path, index=False)

        print(
            f"[OK] {fname} → {expr.shape[0]} cells | "
            f"{len(marker_ids)} markers"
        )

    print("\n[DONE] All files processed")


if __name__ == "__main__":
    main()
