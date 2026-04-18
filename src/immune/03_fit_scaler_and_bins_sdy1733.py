import os
import json
import numpy as np
import pandas as pd

# -----------------------------
# Config
# -----------------------------
RUN_DIR = "/workspaces/2025_syed_qadri/src/immune/runs/SDY1733_test"
PARQUET_DIR = os.path.join(RUN_DIR, "parquet")
SCALER_DIR = os.path.join(RUN_DIR, "scaler")

SAMPLING_RATIO = 0.01
N_BINS = 10
EPS = 1e-6

os.makedirs(SCALER_DIR, exist_ok=True)


def main():
    parquet_files = sorted(
        [os.path.join(PARQUET_DIR, f) for f in os.listdir(PARQUET_DIR) if f.endswith(".parquet")]
    )
    assert len(parquet_files) > 0, "No parquet files found"

    sampled_expr = []

    print(f"[INFO] Sampling {SAMPLING_RATIO*100:.1f}% cells per file")

    for pf in parquet_files:
        df = pd.read_parquet(pf, columns=["expr_values"])
        n_cells = len(df)
        n_sample = max(1, int(n_cells * SAMPLING_RATIO))

        sampled_df = df.sample(n=n_sample, random_state=0)
        expr = np.vstack(sampled_df["expr_values"].values)  # (n_sample, 46)

        sampled_expr.append(expr)
        print(f"[OK] {os.path.basename(pf)}: {n_sample}/{n_cells} cells")

    X = np.vstack(sampled_expr)  # (total_sampled_cells, 46)
    print(f"[INFO] Total sampled cells: {X.shape[0]}")
    print(f"[INFO] Marker count: {X.shape[1]}")

    # -----------------------------
    # Per-marker Min-Max
    # -----------------------------
    min_per_marker = X.min(axis=0)
    max_per_marker = X.max(axis=0)

    # Guard against zero range
    max_per_marker = np.maximum(max_per_marker, min_per_marker + EPS)

    # -----------------------------
    # Bin edges (per marker)
    # -----------------------------
    bin_edges = np.zeros((X.shape[1], N_BINS + 1), dtype=np.float32)

    for m in range(X.shape[1]):
        bin_edges[m] = np.linspace(
            min_per_marker[m],
            max_per_marker[m],
            N_BINS + 1
        )

    # -----------------------------
    # Save artifacts
    # -----------------------------
    np.save(os.path.join(SCALER_DIR, "min_per_marker.npy"), min_per_marker)
    np.save(os.path.join(SCALER_DIR, "max_per_marker.npy"), max_per_marker)
    np.save(os.path.join(SCALER_DIR, "bin_edges.npy"), bin_edges)

    config = {
        "sampling_ratio": SAMPLING_RATIO,
        "n_bins": N_BINS,
        "marker_count": int(X.shape[1]),
        "note": "Min-Max + bin edges fitted on sampled arcsinh-normalized cells"
    }

    with open(os.path.join(SCALER_DIR, "scaler_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("[DONE] Scaler and bin parameters saved")
    print("[INFO] Files written to:", SCALER_DIR)


if __name__ == "__main__":
    main()
