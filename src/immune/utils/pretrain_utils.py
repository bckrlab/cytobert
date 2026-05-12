import os
import argparse
import glob
import csv
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# Global variable that holds the selected binning/scaling scheme. It will be
# assigned within ``main()`` based on command-line arguments. Other parts
# of the script reference this variable when constructing directory names.
scheme = None

# ------------------------------------------------------------
# Split helpers
# ------------------------------------------------------------
def extract_subject_from_filename(path):

    name = os.path.basename(path)

    base = name.split(".datatable")[0]

    parts = base.split("__")

    if len(parts) >= 2:
        return parts[1]

    return base


def make_file_group_split(files, val_frac, seed):

    rng = np.random.default_rng(seed)

    files = list(files)

    rng.shuffle(files)

    n_val = max(1, int(len(files) * val_frac))

    val = files[:n_val]

    train = files[n_val:]

    return train, val


def make_subject_split(files, val_frac, seed):

    rng = np.random.default_rng(seed)

    subject_groups = defaultdict(list)

    for f in files:

        sid = extract_subject_from_filename(f)

        subject_groups[sid].append(f)

    subjects = list(subject_groups.keys())

    rng.shuffle(subjects)

    n_val = max(1, int(len(subjects) * val_frac))

    val_subjects = set(subjects[:n_val])

    train = []
    val = []

    for sid, flist in subject_groups.items():

        if sid in val_subjects:
            val.extend(flist)
        else:
            train.extend(flist)

    return train, val


def _read_subject_label(path, col):

    try:

        df = pd.read_parquet(path, columns=[col])

        if len(df) == 0:
            return "__MISSING__"

        v = df[col].iloc[0]

        if pd.isna(v):
            return "__MISSING__"

        return str(v)

    except Exception:

        return "__MISSING__"


def make_stratified_subject_split(files, val_frac, seed, label_col, min_subjects):

    rng = np.random.default_rng(seed)

    label_groups = defaultdict(list)

    for f in files:

        lab = _read_subject_label(f, label_col)

        label_groups[lab].append(f)

    train = []
    val = []

    for lab, flist in label_groups.items():

        flist = list(flist)

        rng.shuffle(flist)

        n = len(flist)

        if n < min_subjects:

            train.extend(flist)

            continue

        n_val = max(1, int(val_frac * n))

        n_val = min(n_val, n - 1)

        val.extend(flist[:n_val])

        train.extend(flist[n_val:])

    return train, val, label_groups


# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------

def plot_bin_confusion(preds, targets, epoch, viz_dir):

    from sklearn.metrics import confusion_matrix
    import numpy as np

    n_bins = int(max(np.max(preds), np.max(targets))) + 1

    cm = confusion_matrix(targets, preds, labels=list(range(n_bins)))

    # normalize rows
    cm = cm.astype(float)
    cm = cm / (cm.sum(axis=1, keepdims=True) + 1e-8)

    # ✅ SAVE RAW VALUES
    np.savez(
        os.path.join(viz_dir, f"confusion_epoch_{epoch}.npz"),
        confusion_matrix=cm
    )

    plt.figure(figsize=(6,5))

    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="viridis",
        xticklabels=range(n_bins),
        yticklabels=range(n_bins)
    )

    plt.xlabel("Predicted Bin")
    plt.ylabel("True Bin")
    plt.title(f"Normalized Bin Confusion (Epoch {epoch})")

    plt.tight_layout()

    plt.savefig(os.path.join(viz_dir, f"confusion_epoch_{epoch}.png"))
    plt.close()

def plot_marker_accuracy(markers, preds, targets, epoch, viz_dir, id_to_marker, top_k=20):

    marker_stats = defaultdict(lambda: [0,0])

    for m,p,t in zip(markers, preds, targets):
        marker_stats[m][0] += (p == t)
        marker_stats[m][1] += 1

    marker_ids = []
    accs = []

    for m,(correct,total) in marker_stats.items():
        marker_ids.append(m)
        accs.append(correct / total)

    marker_ids = np.array(marker_ids)
    accs = np.array(accs)

    # ✅ SAVE FULL DATA
    marker_names_full = [id_to_marker.get(int(m), str(m)) for m in marker_ids]

    df = pd.DataFrame({
        "marker_id": marker_ids,
        "marker_name": marker_names_full,
        "accuracy": accs
    })

    df.to_csv(os.path.join(viz_dir, f"marker_accuracy_epoch_{epoch}.csv"), index=False)

    # select top markers
    top_idx = np.argsort(accs)[-top_k:]

    marker_ids = marker_ids[top_idx]
    accs = accs[top_idx]

    marker_names = [id_to_marker.get(int(m), str(m)) for m in marker_ids]

    order = np.argsort(accs)

    accs = accs[order]
    marker_names = np.array(marker_names)[order]

    plt.figure(figsize=(8,5))
    plt.barh(marker_names, accs)

    plt.xlabel("Accuracy")
    plt.title(f"Top {top_k} Marker Prediction Accuracy (Epoch {epoch})")

    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, f"marker_accuracy_epoch_{epoch}.png"))
    plt.close()

def plot_reconstruction(example_batch, epoch, viz_dir):

    preds = example_batch["preds"].numpy()
    targets = example_batch["targets"].numpy()
    mask = example_batch["mask"].numpy()

    marker_ids = np.arange(len(preds))

    plt.figure(figsize=(14,4))

    plt.plot(marker_ids, targets, label="True bins", linewidth=2)
    plt.plot(marker_ids, preds, label="Predicted bins", linewidth=2)

    masked_idx = np.where(mask)[0]

    plt.scatter(
        masked_idx,
        targets[masked_idx],
        color="red",
        label="Masked markers",
        s=40
    )

    plt.xlabel("Marker index")
    plt.ylabel("Bin value")

    plt.title(f"Cell Reconstruction Example (Epoch {epoch})")

    plt.legend()

    plt.tight_layout()

    plt.savefig(os.path.join(viz_dir, f"reconstruction_epoch_{epoch}.png"))

    plt.close()

def plot_marker_frequency_error(markers, preds, targets, epoch, viz_dir):

    marker_stats = defaultdict(lambda: {"error":0, "total":0})

    for m,p,t in zip(markers, preds, targets):
        marker_stats[m]["error"] += abs(int(p) - int(t))
        marker_stats[m]["total"] += 1

    freqs = []
    errors = []

    for stats in marker_stats.values():
        freq = stats["total"]
        mean_error = stats["error"] / freq

        freqs.append(freq)
        errors.append(mean_error)

    freqs = np.array(freqs)
    errors = np.array(errors)

    log_freq = np.log10(freqs)

    bins = np.linspace(log_freq.min(), log_freq.max(), 8)

    bin_centers = []
    bin_errors = []

    for i in range(len(bins)-1):
        mask = (log_freq >= bins[i]) & (log_freq < bins[i+1])

        if mask.sum() == 0:
            continue

        bin_centers.append(log_freq[mask].mean())
        bin_errors.append(errors[mask].mean())

    # ✅ SAVE DATA
    np.savez(
        os.path.join(viz_dir, f"marker_freq_error_epoch_{epoch}.npz"),
        log_freq=log_freq,
        errors=errors,
        bin_centers=np.array(bin_centers),
        bin_errors=np.array(bin_errors)
    )

    plt.figure(figsize=(6,5))
    plt.scatter(log_freq, errors, alpha=0.25)
    plt.plot(bin_centers, bin_errors, linewidth=3)

    plt.xlabel("log10(marker frequency)")
    plt.ylabel("Mean absolute bin error")
    plt.title(f"Marker Frequency vs Prediction Error (Epoch {epoch})")

    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, f"marker_freq_error_epoch_{epoch}.png"))
    plt.close()

def plot_marker_bin_distribution(markers, preds, targets, epoch, viz_dir, id_to_marker, n_markers_show=30):

    import numpy as np
    import random

    n_bins = int(max(max(preds), max(targets))) + 1

    unique_markers = list(set(markers))
    selected_markers = random.sample(unique_markers, min(n_markers_show, len(unique_markers)))
    selected_markers = sorted(selected_markers)

    marker_to_col = {m:i for i,m in enumerate(selected_markers)}

    true_matrix = np.zeros((n_bins, len(selected_markers)))
    pred_matrix = np.zeros((n_bins, len(selected_markers)))

    for m, t, p in zip(markers, targets, preds):

        if m not in marker_to_col:
            continue

        col = marker_to_col[m]

        true_matrix[t, col] += 1
        pred_matrix[p, col] += 1

    true_matrix = true_matrix / (true_matrix.sum(axis=0, keepdims=True) + 1e-8)
    pred_matrix = pred_matrix / (pred_matrix.sum(axis=0, keepdims=True) + 1e-8)

    diff_matrix = pred_matrix - true_matrix

    # ✅ SAVE
    np.savez(
        os.path.join(viz_dir, f"marker_bin_distribution_epoch_{epoch}.npz"),
        true_matrix=true_matrix,
        pred_matrix=pred_matrix,
        diff_matrix=diff_matrix,
        selected_markers=np.array(selected_markers)
    )

    marker_names = [id_to_marker.get(m, str(m)) for m in selected_markers]

    fig, ax = plt.subplots(1, 3, figsize=(18,6))

    sns.heatmap(true_matrix, ax=ax[0], cmap="viridis",
                xticklabels=marker_names, yticklabels=range(n_bins))
    ax[0].set_title("Ground Truth (Masked)")

    sns.heatmap(pred_matrix, ax=ax[1], cmap="viridis",
                xticklabels=marker_names, yticklabels=range(n_bins))
    ax[1].set_title("Predicted")

    sns.heatmap(diff_matrix, ax=ax[2], cmap="coolwarm", center=0,
                xticklabels=marker_names, yticklabels=range(n_bins))
    ax[2].set_title("Difference (Pred − True)")

    for axis in ax:
        axis.tick_params(axis="x", rotation=90)

    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, f"marker_bin_distribution_epoch_{epoch}.png"))
    plt.close()
