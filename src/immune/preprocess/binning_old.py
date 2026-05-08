import os
import numpy as np
import pandas as pd
import json
from collections import defaultdict
from tqdm import tqdm

# -----------------------------
# CONFIG
# -----------------------------
RUN_DIR = "/workspaces/2025_syed_qadri/src/immune/pretrain_data2"  # 🔹 change this
PARQUET_DIR = os.path.join(RUN_DIR, "parquet")

SAMPLING_RATIO = 1.0
N_BINS = 10

LOW_PERCENTILE = 1
HIGH_PERCENTILE = 99
EPS = 1e-6

# Only these two
EXPERIMENTS = [
    ("robust", "uniform"),
    ("robust", "quantile"),
]


def make_strictly_increasing(arr):
    """Ensure strictly increasing edges"""
    for i in range(1, len(arr)):
        if arr[i] <= arr[i-1]:
            arr[i] = arr[i-1] + EPS
    return arr


def main():

    parquet_files = sorted([
        os.path.join(PARQUET_DIR, f)
        for f in os.listdir(PARQUET_DIR)
        if f.endswith(".parquet")
    ])

    print(f"[INFO] Found {len(parquet_files)} parquet files")

    for SCALING_MODE, BINNING_STYLE in EXPERIMENTS:

        print("\n" + "="*60)
        print(f"[RUN] Scaling: {SCALING_MODE} | Binning: {BINNING_STYLE}")
        print("="*60)

        EXP_NAME = f"scaler_{SCALING_MODE}__{BINNING_STYLE}"
        SCALER_DIR = os.path.join(RUN_DIR, EXP_NAME)
        os.makedirs(SCALER_DIR, exist_ok=True)

        # storage
        marker_values = defaultdict(list)

        # -----------------------------
        # LOAD DATA
        # -----------------------------
        for pf in tqdm(parquet_files):

            df = pd.read_parquet(pf, columns=["marker", "expressions"])

            n = len(df)
            n_sample = max(1, int(n * SAMPLING_RATIO))
            df = df.sample(n=n_sample, random_state=0)

            for row in df.itertuples(index=False):
                for mid, val in zip(row.marker, row.expressions):
                    marker_values[int(mid)].append(float(val))

        marker_ids_sorted = sorted(marker_values.keys())
        n_markers = len(marker_ids_sorted)

        min_arr = np.zeros(n_markers, dtype=np.float32)
        max_arr = np.zeros(n_markers, dtype=np.float32)
        bin_edges = np.zeros((n_markers, N_BINS + 1), dtype=np.float32)

        # -----------------------------
        # PROCESS EACH MARKER
        # -----------------------------
        for i, mid in enumerate(marker_ids_sorted):

            vals = np.asarray(marker_values[mid], dtype=np.float32)

            # -----------------------------
            # ROBUST SCALING
            # -----------------------------
            low = np.percentile(vals, LOW_PERCENTILE)
            high = np.percentile(vals, HIGH_PERCENTILE)

            if high - low < EPS:
                high = low + EPS

            min_arr[i] = low
            max_arr[i] = high

            # scale values
            vals_scaled = (vals - low) / (high - low)
            vals_scaled = np.clip(vals_scaled, 0.0, 1.0)

            # -----------------------------
            # BINNING
            # -----------------------------
            if BINNING_STYLE == "uniform":

                edges = np.linspace(0.0, 1.0, N_BINS + 1)

            elif BINNING_STYLE == "quantile":

                q = np.linspace(0.0, 1.0, N_BINS + 1)
                edges = np.quantile(vals_scaled, q)

                # 🔥 FIX: ensure strictly increasing
                edges = make_strictly_increasing(edges)

                # clip safety
                edges = np.clip(edges, 0.0, 1.0)

            else:
                raise ValueError("Invalid binning style")

            bin_edges[i] = edges

        # -----------------------------
        # SAVE
        # -----------------------------
        np.save(os.path.join(SCALER_DIR, "marker_ids.npy"),
                np.array(marker_ids_sorted, dtype=np.int64))

        np.save(os.path.join(SCALER_DIR, "min_per_marker.npy"), min_arr)
        np.save(os.path.join(SCALER_DIR, "max_per_marker.npy"), max_arr)
        np.save(os.path.join(SCALER_DIR, "bin_edges.npy"), bin_edges)

        config = {
            "scaling_mode": SCALING_MODE,
            "binning_style": BINNING_STYLE,
            "n_bins": N_BINS,
            "low_percentile": LOW_PERCENTILE,
            "high_percentile": HIGH_PERCENTILE
        }

        with open(os.path.join(SCALER_DIR, "scaler_config.json"), "w") as f:
            json.dump(config, f, indent=2)

        print(f"[DONE] Saved to: {SCALER_DIR}")


if __name__ == "__main__":
    main()