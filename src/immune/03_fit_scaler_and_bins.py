import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict

# -----------------------------
# Config
# -----------------------------
RUN_DIR = "/workspaces/2025_syed_qadri/src/immune/runs/global"
PARQUET_DIR = os.path.join(RUN_DIR, "parquet")
SCALER_DIR = os.path.join(RUN_DIR, "scaler")

SAMPLING_RATIO = 0.01
N_BINS = 10
EPS = 1e-6

os.makedirs(SCALER_DIR, exist_ok=True)


def main():
    parquet_files = sorted(
        os.path.join(PARQUET_DIR, f)
        for f in os.listdir(PARQUET_DIR)
        if f.endswith(".parquet")
    )
    assert len(parquet_files) > 0, "No parquet files found"

    print(f"[INFO] Found {len(parquet_files)} parquet files")
    print(f"[INFO] Sampling {SAMPLING_RATIO * 100:.2f}% cells per file")

    # --------------------------------------------------
    # Collect expression values per marker_id
    # --------------------------------------------------
    marker_values = defaultdict(list)

    for pf in parquet_files:
        df = pd.read_parquet(pf, columns=["marker", "expressions"])
        n_cells = len(df)
        n_sample = max(1, int(n_cells * SAMPLING_RATIO))

        sampled_df = df.sample(n=n_sample, random_state=0)

        for _, row in sampled_df.iterrows():
            marker_ids = row["marker"]
            expr_values = row["expressions"]

            # sanity check
            if len(marker_ids) != len(expr_values):
                raise RuntimeError(
                    f"Length mismatch in {pf}: "
                    f"{len(marker_ids)} marker_ids vs {len(expr_values)} expr_values"
                )

            for mid, val in zip(marker_ids, expr_values):
                marker_values[int(mid)].append(float(val))

        print(f"[OK] {os.path.basename(pf)}: sampled {n_sample}/{n_cells} cells")

    marker_ids_sorted = sorted(marker_values.keys())
    n_markers = len(marker_ids_sorted)

    print(f"[INFO] Total unique markers: {n_markers}")

    # --------------------------------------------------
    # Compute min / max / bin edges per marker
    # --------------------------------------------------
    min_per_marker = np.zeros(n_markers, dtype=np.float32)
    max_per_marker = np.zeros(n_markers, dtype=np.float32)
    bin_edges = np.zeros((n_markers, N_BINS + 1), dtype=np.float32)

    for i, mid in enumerate(marker_ids_sorted):
        vals = np.asarray(marker_values[mid], dtype=np.float32)

        mn = vals.min()
        mx = vals.max()

        if mx - mn < EPS:
            mx = mn + EPS

        min_per_marker[i] = mn
        max_per_marker[i] = mx
        bin_edges[i] = np.linspace(mn, mx, N_BINS + 1)

    # --------------------------------------------------
    # Save scaler artifacts (marker-aware)
    # --------------------------------------------------
    np.save(
        os.path.join(SCALER_DIR, "marker_ids.npy"),
        np.array(marker_ids_sorted, dtype=np.int64)
    )
    np.save(
        os.path.join(SCALER_DIR, "min_per_marker.npy"),
        min_per_marker
    )
    np.save(
        os.path.join(SCALER_DIR, "max_per_marker.npy"),
        max_per_marker
    )
    np.save(
        os.path.join(SCALER_DIR, "bin_edges.npy"),
        bin_edges
    )

    config = {
        "sampling_ratio": SAMPLING_RATIO,
        "n_bins": N_BINS,
        "n_markers": int(n_markers),
        "note": (
            "Per-marker min/max and bin edges computed from sampled cells. "
            "Scalers are keyed by marker_id (variable-length panels supported)."
        )
    }

    with open(os.path.join(SCALER_DIR, "scaler_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("\n[DONE] Scaler parameters saved to:")
    print(" ", SCALER_DIR)


if __name__ == "__main__":
    main()
