import os
import numpy as np
import pandas as pd
import json
from collections import defaultdict
from tqdm import tqdm

EPS = 1e-6

def make_strictly_increasing(arr):
    """Ensure strictly increasing edges."""
    for i in range(1, len(arr)):
        if arr[i] <= arr[i - 1]:
            arr[i] = arr[i - 1] + EPS
    return arr


def compute_binning(
    run_dir: str,
    sampling_ratio: float = 1.0,
    n_bins: int = 10,
    low_percentile: float = 1.0,
    high_percentile: float = 99.0,
    experiments: list = None,
) -> None:
    """
    Compute robust scaling statistics and bin edges for marker expression values.

    This function reads all parquet files stored under ``run_dir/parquet`` to
    accumulate expression values for each marker across the entire dataset. It
    then computes robust minimum/maximum values and corresponding bin edges for
    each marker according to the specified scaling and binning strategies. The
    results are saved to ``run_dir/scaler_{scaling_mode}__{binning_style}`` for
    each requested experiment.

    Parameters
    ----------
    run_dir : str
        Base directory containing a ``parquet`` subdirectory with parquet files
        produced by the data building step. The resulting scaler directories
        will be created within this directory.
    sampling_ratio : float, optional
        Fraction of rows to sample from each parquet file when computing
        statistics. A value of 1.0 uses all rows. Defaults to 1.0.
    n_bins : int, optional
        Number of bins for each marker. Defaults to 10.
    low_percentile : float, optional
        Percentile for the lower bound of robust scaling. Defaults to 1.0.
    high_percentile : float, optional
        Percentile for the upper bound of robust scaling. Defaults to 99.0.
    experiments : list of tuple, optional
        List of (scaling_mode, binning_style) pairs to compute. If None, a
        single experiment ``('robust', 'uniform')`` will be computed.
    """
    if experiments is None:
        experiments = [("robust", "uniform")]

    run_dir = os.path.abspath(run_dir)
    parquet_dir = os.path.join(run_dir, "parquet")

    if not os.path.isdir(parquet_dir):
        raise FileNotFoundError(f"Parquet directory not found: {parquet_dir}")

    # Gather parquet files
    parquet_files = sorted(
        [os.path.join(parquet_dir, f) for f in os.listdir(parquet_dir) if f.endswith(".parquet")]
    )
    print(f"[INFO] Found {len(parquet_files)} parquet files for binning computation")

    # Preload all marker values once to reuse across experiments
    marker_values = defaultdict(list)
    for pf in tqdm(parquet_files, desc="Loading parquet files"):
        df = pd.read_parquet(pf, columns=["marker", "expressions"])
        n = len(df)
        n_sample = max(1, int(n * sampling_ratio))
        df = df.sample(n=n_sample, random_state=0)
        for row in df.itertuples(index=False):
            for mid, val in zip(row.marker, row.expressions):
                marker_values[int(mid)].append(float(val))

    marker_ids_sorted = sorted(marker_values.keys())
    n_markers = len(marker_ids_sorted)

    for scaling_mode, binning_style in experiments:
        print("\n" + "=" * 60)
        print(f"[RUN] Scaling: {scaling_mode} | Binning: {binning_style}")
        print("=" * 60)
        scaler_dir = os.path.join(run_dir, f"scaler_{scaling_mode}__{binning_style}")
        os.makedirs(scaler_dir, exist_ok=True)
        min_arr = np.zeros(n_markers, dtype=np.float32)
        max_arr = np.zeros(n_markers, dtype=np.float32)
        bin_edges = np.zeros((n_markers, n_bins + 1), dtype=np.float32)
        for i, mid in enumerate(marker_ids_sorted):
            vals = np.asarray(marker_values[mid], dtype=np.float32)
            # Robust scaling using specified percentiles
            low = np.percentile(vals, low_percentile)
            high = np.percentile(vals, high_percentile)
            if high - low < EPS:
                high = low + EPS
            min_arr[i] = low
            max_arr[i] = high
            vals_scaled = (vals - low) / (high - low)
            vals_scaled = np.clip(vals_scaled, 0.0, 1.0)
            # Determine bin edges
            if binning_style == "uniform":
                edges = np.linspace(0.0, 1.0, n_bins + 1)
            elif binning_style == "quantile":
                q = np.linspace(0.0, 1.0, n_bins + 1)
                edges = np.quantile(vals_scaled, q)
                edges = make_strictly_increasing(edges)
                edges = np.clip(edges, 0.0, 1.0)
            else:
                raise ValueError(f"Invalid binning style: {binning_style}")
            bin_edges[i] = edges
        # Persist results
        np.save(os.path.join(scaler_dir, "marker_ids.npy"), np.array(marker_ids_sorted, dtype=np.int64))
        np.save(os.path.join(scaler_dir, "min_per_marker.npy"), min_arr)
        np.save(os.path.join(scaler_dir, "max_per_marker.npy"), max_arr)
        np.save(os.path.join(scaler_dir, "bin_edges.npy"), bin_edges)
        config = {
            "scaling_mode": scaling_mode,
            "binning_style": binning_style,
            "n_bins": n_bins,
            "low_percentile": low_percentile,
            "high_percentile": high_percentile,
        }
        with open(os.path.join(scaler_dir, "scaler_config.json"), "w") as f:
            json.dump(config, f, indent=2)
        print(f"[DONE] Saved to: {scaler_dir}")


def main():
    """Legacy entry point matching the original behaviour."""
    # Hard-coded configuration retained for backwards compatibility
    RUN_DIR = "/workspaces/2025_syed_qadri/src/immune/pretrain_data2"
    SAMPLING_RATIO = 1.0
    N_BINS = 10
    LOW_PERCENTILE = 1.0
    HIGH_PERCENTILE = 99.0
    EXPERIMENTS = [
        ("robust", "uniform"),
        ("robust", "quantile"),
    ]
    compute_binning(
        run_dir=RUN_DIR,
        sampling_ratio=SAMPLING_RATIO,
        n_bins=N_BINS,
        low_percentile=LOW_PERCENTILE,
        high_percentile=HIGH_PERCENTILE,
        experiments=EXPERIMENTS,
    )


if __name__ == "__main__":
    main()