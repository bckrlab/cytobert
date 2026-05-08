import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Config
# -----------------------------
RUN_DIR = "/workspaces/2025_syed_qadri/src/immune/pretrain_data"
PARQUET_DIR = os.path.join(RUN_DIR, "parquet")
HIST_DIR = os.path.join(RUN_DIR, "histograms")
os.makedirs(HIST_DIR, exist_ok=True)

PLOT_MODE = "grid"  # "line" or "grid"

# -----------------------------
# DATA USAGE MODE
# -----------------------------
USE_FULL_DATA = False  # 🔥 switch here
RECOMPUTE = False   # 🔥 set True only when needed

SAMPLE_FILES = 2844
SAMPLE_CELLS = 5000

EPS = 1e-6
SAVE_PDF = True


# -----------------------------
# Collect scalers
# -----------------------------
SCALER_DIRS = sorted([
    d for d in os.listdir(RUN_DIR)
    if d.startswith("scaler_")
])

# -----------------------------
# Select parquet files
# -----------------------------
all_parquet_files = sorted([
    os.path.join(PARQUET_DIR, f)
    for f in os.listdir(PARQUET_DIR)
    if f.endswith(".parquet")
])

if USE_FULL_DATA:
    parquet_files = all_parquet_files
else:
    parquet_files = all_parquet_files[:SAMPLE_FILES]


# -----------------------------
# Vectorized computation
# -----------------------------
def compute_bins_for_scaler(scaler_path):

    marker_ids = np.load(os.path.join(scaler_path, "marker_ids.npy"))
    min_arr = np.load(os.path.join(scaler_path, "min_per_marker.npy"))
    max_arr = np.load(os.path.join(scaler_path, "max_per_marker.npy"))
    bin_edges = np.load(os.path.join(scaler_path, "bin_edges.npy"))

    marker_to_index = {m: i for i, m in enumerate(marker_ids)}

    all_bins = []

    for pf in parquet_files:

        print(f"[FILE] {os.path.basename(pf)}")

        df = pd.read_parquet(pf, columns=["marker", "expressions"])

        # sampling control
        if not USE_FULL_DATA:
            df = df.sample(n=min(SAMPLE_CELLS, len(df)), random_state=0)

        # -----------------------------
        # VECTORIZE PER CELL
        # -----------------------------
        for row in df.itertuples(index=False):

            mids = np.array(row.marker, dtype=np.int64)
            vals = np.array(row.expressions, dtype=np.float32)

            # map markers → indices
            valid_mask = np.isin(mids, marker_ids)
            mids = mids[valid_mask]
            vals = vals[valid_mask]

            if len(mids) == 0:
                continue

            idx = np.array([marker_to_index[m] for m in mids])

            mn = min_arr[idx]
            mx = max_arr[idx]

            # scaling (vectorized)
            scaled = (vals - mn) / (mx - mn + EPS)
            scaled = np.clip(scaled, 0.0, 1.0)

            # binning (vectorized per marker)
            edges = bin_edges[idx]

            bin_ids = [
                np.searchsorted(edges[j], scaled[j], side="right") - 1
                for j in range(len(idx))
            ]

            bin_ids = np.clip(bin_ids, 0, bin_edges.shape[1] - 2)

            all_bins.extend(bin_ids)

    return np.array(all_bins)


# -----------------------------
# Compute histograms
# -----------------------------
results = {}

for scaler_name in SCALER_DIRS:

    hist_path = os.path.join(HIST_DIR, f"{scaler_name}.npy")

    # -----------------------------
    # LOAD if exists
    # -----------------------------
    if (not RECOMPUTE) and os.path.exists(hist_path):
        print(f"[LOAD] {scaler_name}")
        hist = np.load(hist_path)
        results[scaler_name] = hist
        continue

    # -----------------------------
    # COMPUTE otherwise
    # -----------------------------
    print(f"[COMPUTE] {scaler_name}")
    scaler_path = os.path.join(RUN_DIR, scaler_name)

    bins = compute_bins_for_scaler(scaler_path)

    hist, _ = np.histogram(bins, bins=np.arange(0, bins.max() + 2))
    hist = hist / hist.sum()

    results[scaler_name] = hist

    # -----------------------------
    # SAVE
    # -----------------------------
    np.save(hist_path, hist)


# -----------------------------
# Plotting (improved)
# -----------------------------
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10
})

if PLOT_MODE == "line":

    plt.figure(figsize=(12, 8))

    for name, hist in results.items():
        plt.plot(hist, linewidth=2, label=name)

    plt.xlabel("Bin index")
    plt.ylabel("Frequency")
    plt.title("Bin Distribution Comparison")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)

    if SAVE_PDF:
        plt.savefig(os.path.join(RUN_DIR, "bin_distribution_line.pdf"), bbox_inches="tight")

    plt.show()


elif PLOT_MODE == "grid":

    n_rows, n_cols = 4, 3
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 18))
    axes = axes.flatten()

    for i, (name, hist) in enumerate(results.items()):

        ax = axes[i]
        ax.bar(range(len(hist)), hist)

        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Bin")
        ax.set_ylabel("Freq")
        ax.set_ylim(0, max(hist) * 1.1)

    for j in range(len(results), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Bin Distribution per Scaler", fontsize=16)

    explanation = (
        "Scaling:\n"
        "  minmax = full range (sensitive to outliers)\n"
        "  robust = uses percentiles (1–99%) to ignore extremes\n"
        "  robust_clip = robust + clips values to [0,1]\n\n"
        "Binning:\n"
        "  uniform = equal-width bins\n"
        "  uniform_robust = bins focus on central range\n"
        "  quantile = equal number of samples per bin\n\n"
        "Interpretation: good methods spread values evenly across bins."
    )

    fig.text(
        0.5, 0.05,
        explanation,
        ha="center",
        va="bottom",
        fontsize=10
    )

    plt.subplots_adjust(
        top=0.93,
        bottom=0.18,
        hspace=0.4,
        wspace=0.3
    )

    if SAVE_PDF:
        plt.savefig(os.path.join(RUN_DIR, "bin_distribution_grid.pdf"), bbox_inches="tight")

    # plt.show()