import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict
import itertools

# -----------------------------
# Config
# -----------------------------
RUN_DIR = "/workspaces/2025_syed_qadri/src/immune/pretrain_data"
PARQUET_DIR = os.path.join(RUN_DIR, "parquet")

SAMPLING_RATIO = 1.0
MAX_CELLS_PER_FILE = None

N_BINS = 10

# -----------------------------
# OPTIONS LISTS
# -----------------------------
SCALING_MODES = [
    "minmax",
    "robust",
    "clip",
    "robust_clip"
]

BINNING_STYLES = [
    "uniform",
    "uniform_robust",
    "quantile"
]

LOW_PERCENTILE = 1
HIGH_PERCENTILE = 99

EPS = 1e-6


def main():

    parquet_files = sorted(
        os.path.join(PARQUET_DIR, f)
        for f in os.listdir(PARQUET_DIR)
        if f.endswith(".parquet")
    )

    assert len(parquet_files) > 0, "No parquet files found"

    print(f"[INFO] Found {len(parquet_files)} parquet files")

    # --------------------------------------------------
    # LOOP OVER ALL COMBINATIONS
    # --------------------------------------------------
    for SCALING_MODE, BINNING_STYLE in itertools.product(SCALING_MODES, BINNING_STYLES):

        print("\n" + "="*60)
        print(f"[RUN] Scaling: {SCALING_MODE} | Binning: {BINNING_STYLE}")
        print("="*60)

        # unique directory per combination
        EXP_NAME = f"scaler_{SCALING_MODE}__{BINNING_STYLE}"
        SCALER_DIR = os.path.join(RUN_DIR, EXP_NAME)
        os.makedirs(SCALER_DIR, exist_ok=True)

        # ---------------------------------
        # storage (RESET PER EXPERIMENT)
        # ---------------------------------
        min_per_marker = {}
        max_per_marker = {}
        marker_values = defaultdict(list)

        # ---------------------------------
        # scan parquet files
        # ---------------------------------
        for pf in parquet_files:

            df = pd.read_parquet(pf, columns=["marker", "expressions"])

            n_cells = len(df)
            n_sample = max(1, int(n_cells * SAMPLING_RATIO))

            if MAX_CELLS_PER_FILE is not None:
                n_sample = min(n_sample, MAX_CELLS_PER_FILE)

            sampled_df = df.sample(n=n_sample, random_state=0)

            for row in sampled_df.itertuples(index=False):

                marker_ids = row.marker
                expr_values = row.expressions

                for mid, val in zip(marker_ids, expr_values):

                    mid = int(mid)
                    val = float(val)

                    # global min/max
                    if mid not in min_per_marker:
                        min_per_marker[mid] = val
                        max_per_marker[mid] = val
                    else:
                        min_per_marker[mid] = min(min_per_marker[mid], val)
                        max_per_marker[mid] = max(max_per_marker[mid], val)

                    # store values if needed
                    if SCALING_MODE in ["robust", "robust_clip"] or \
                       BINNING_STYLE in ["quantile", "uniform_robust"]:
                        marker_values[mid].append(val)

            print(f"[OK] {os.path.basename(pf)}")

        # ---------------------------------
        # prepare arrays
        # ---------------------------------
        marker_ids_sorted = sorted(min_per_marker.keys())
        n_markers = len(marker_ids_sorted)

        min_arr = np.zeros(n_markers, dtype=np.float32)
        max_arr = np.zeros(n_markers, dtype=np.float32)
        bin_edges = np.zeros((n_markers, N_BINS + 1), dtype=np.float32)

        # ---------------------------------
        # compute scaling + binning
        # ---------------------------------
        for i, mid in enumerate(marker_ids_sorted):

            mn_raw = min_per_marker[mid]
            mx_raw = max_per_marker[mid]

            vals = None
            if mid in marker_values:
                vals = np.asarray(marker_values[mid], dtype=np.float32)

            # -----------------------------
            # SCALING
            # -----------------------------
            if SCALING_MODE == "minmax":
                mn, mx = mn_raw, mx_raw

            elif SCALING_MODE == "robust":
                low = np.percentile(vals, LOW_PERCENTILE)
                high = np.percentile(vals, HIGH_PERCENTILE)
                mn, mx = low, high

            elif SCALING_MODE == "clip":
                mn, mx = mn_raw, mx_raw

            elif SCALING_MODE == "robust_clip":
                low = np.percentile(vals, LOW_PERCENTILE)
                high = np.percentile(vals, HIGH_PERCENTILE)
                mn, mx = low, high

            else:
                raise ValueError("Invalid SCALING_MODE")

            if mx - mn < EPS:
                mx = mn + EPS

            min_arr[i] = mn
            max_arr[i] = mx

            # -----------------------------
            # BINNING
            # -----------------------------
            if BINNING_STYLE == "uniform":
                edges = np.linspace(0.0, 1.0, N_BINS + 1)

            elif BINNING_STYLE == "uniform_robust":
                low = np.percentile(vals, LOW_PERCENTILE)
                high = np.percentile(vals, HIGH_PERCENTILE)

                low_scaled = (low - mn) / (mx - mn)
                high_scaled = (high - mn) / (mx - mn)

                if high_scaled - low_scaled < EPS:
                    high_scaled = low_scaled + EPS

                edges = np.linspace(low_scaled, high_scaled, N_BINS + 1)

            elif BINNING_STYLE == "quantile":
                q = np.linspace(0.0, 1.0, N_BINS + 1)
                raw_edges = np.quantile(vals, q)

                edges = (raw_edges - mn) / (mx - mn)
                edges = np.maximum.accumulate(edges)

                if edges[-1] - edges[0] < EPS:
                    edges[-1] = edges[0] + EPS

            else:
                raise ValueError("Invalid BINNING_STYLE")

            bin_edges[i] = edges

        # ---------------------------------
        # save outputs
        # ---------------------------------
        np.save(os.path.join(SCALER_DIR, "marker_ids.npy"),
                np.array(marker_ids_sorted, dtype=np.int64))

        np.save(os.path.join(SCALER_DIR, "min_per_marker.npy"), min_arr)
        np.save(os.path.join(SCALER_DIR, "max_per_marker.npy"), max_arr)
        np.save(os.path.join(SCALER_DIR, "bin_edges.npy"), bin_edges)

        config = {
            "scaling_mode": SCALING_MODE,
            "binning_style": BINNING_STYLE,
            "sampling_ratio": SAMPLING_RATIO,
            "n_bins": N_BINS,
            "low_percentile": LOW_PERCENTILE,
            "high_percentile": HIGH_PERCENTILE
        }

        with open(os.path.join(SCALER_DIR, "scaler_config.json"), "w") as f:
            json.dump(config, f, indent=2)

        print(f"[DONE] Saved to: {SCALER_DIR}")


if __name__ == "__main__":
    main()