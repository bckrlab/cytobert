import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm

# -----------------------------
# Config
# -----------------------------
RUN_DIR = "/workspaces/2025_syed_qadri/src/immune/pretrain_data"
PARQUET_DIR = os.path.join(RUN_DIR, "parquet")
OUTPUT_DIR = os.path.join(RUN_DIR, "scaler_quantile_true")

N_BINS = 10
SAMPLING_RATIO = 1.0
MAX_CELLS_PER_FILE = None

os.makedirs(OUTPUT_DIR, exist_ok=True)


# -----------------------------
# TRUE QUANTILE BINNING
# -----------------------------
def compute_rank_bins(values, n_bins):
    values = np.asarray(values, dtype=np.float32)
    n = len(values)

    order = np.argsort(values)
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n)

    bin_ids = (ranks * n_bins) // n
    return np.clip(bin_ids, 0, n_bins - 1)


# -----------------------------
# Main
# -----------------------------
def main():

    parquet_files = sorted([
        os.path.join(PARQUET_DIR, f)
        for f in os.listdir(PARQUET_DIR)
        if f.endswith(".parquet")
    ])

    print(f"[INFO] Found {len(parquet_files)} parquet files")

    marker_values = defaultdict(list)

    # ---------------------------------
    # Collect values per marker
    # ---------------------------------
    for pf in tqdm(parquet_files, desc="Collecting data"):

        df = pd.read_parquet(pf, columns=["marker", "expressions"])

        n_cells = len(df)
        n_sample = max(1, int(n_cells * SAMPLING_RATIO))

        if MAX_CELLS_PER_FILE is not None:
            n_sample = min(n_sample, MAX_CELLS_PER_FILE)

        df = df.sample(n=n_sample, random_state=0)

        for row in df.itertuples(index=False):

            mids = row.marker
            vals = row.expressions

            for mid, val in zip(mids, vals):
                marker_values[int(mid)].append(float(val))

    marker_ids = sorted(marker_values.keys())
    print(f"[INFO] Total markers: {len(marker_ids)}")

    # ---------------------------------
    # Compute bins per marker
    # ---------------------------------
    marker_bin_maps = {}

    for mid in tqdm(marker_ids, desc="Computing bins"):

        vals = np.array(marker_values[mid], dtype=np.float32)

        # 🔥 TRUE equal-count bins
        bin_ids = compute_rank_bins(vals, N_BINS)

        # sort values (needed for lookup later)
        order = np.argsort(vals)
        sorted_vals = vals[order]
        sorted_bins = bin_ids[order]

        marker_bin_maps[mid] = {
            "values": sorted_vals,
            "bins": sorted_bins
        }

    # ---------------------------------
    # Save compact representation
    # ---------------------------------
    save_dict = {}

    for mid, data in marker_bin_maps.items():
        save_dict[int(mid)] = {
            "values": data["values"].tolist(),
            "bins": data["bins"].tolist()
        }

    with open(os.path.join(OUTPUT_DIR, "quantile_lookup.json"), "w") as f:
        json.dump(save_dict, f)

    config = {
        "method": "true_quantile_equal_count",
        "n_bins": N_BINS
    }

    with open(os.path.join(OUTPUT_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("\n[DONE] True quantile scaler saved")


if __name__ == "__main__":
    main()