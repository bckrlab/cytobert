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

# Import local modules rather than package-based modules.  The original
# code assumed a ``datasets`` and ``models`` package, which are not
# present in this repository.  Instead, import from the local
# ``masked_cell_dataset`` and ``immunefm`` modules.
from datasets.masked_cell_dataset import MaskedCellDataset
from models.immunefm import ImmuneFM
from tqdm import tqdm

# Global variable that holds the selected binning/scaling scheme. It will be
# assigned within ``main()`` based on command-line arguments. Other parts
# of the script reference this variable when constructing directory names.
scheme = None

# Import build and binning utilities from local modules. These functions
# enable ``pretrain.py`` to perform the full preprocessing pipeline
# (parquet building and binning) when provided with an anndata directory.
from immune.preprocess.build_data import build_data
from immune.preprocess.binning import compute_binning

# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------
def parse_args():
    """
    Parse command line arguments for the pretraining script.

    In addition to the original training-related arguments, this parser also
    exposes options for performing the data preparation steps (building
    parquet files and computing binning/scaling parameters). These
    preprocessing options allow you to supply an anndata directory and
    vocabulary file directly to ``pretrain.py``, eliminating the need to
    invoke separate scripts beforehand.
    """
    parser = argparse.ArgumentParser("ImmuneFM pretraining")

    # Core training arguments
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mask_ratio", type=float, default=0.25)
    parser.add_argument("--val_frac", type=float, default=0.05)
    parser.add_argument(
        "--split_by",
        type=str,
        default="cell",
        choices=["file", "subject", "subject_label", "cell"],
        help="Split strategy: file, subject, subject_label, or cell.",
    )
    parser.add_argument("--label_col", type=str, default="subject_label")
    parser.add_argument("--min_subjects_per_label_for_val", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cell_sampling_ratio", type=float, default=1.0)
    parser.add_argument("--parquet_dirs", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)

    # Data building arguments
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help=(
            "Path to a directory containing subdirectories with .h5ad files. "
            "If provided, the script will automatically build parquet files "
            "under run_dir/parquet and generate a reduced vocabulary."
        ),
    )
    parser.add_argument(
        "--vocab_file",
        type=str,
        default=None,
        help="Path to the full marker vocabulary JSON file used during data building.",
    )
    parser.add_argument(
        "--marker_col",
        type=str,
        default="marker_name",
        help="Column name in anndata.var that contains marker names.",
    )
    parser.add_argument(
        "--cofactor",
        type=float,
        default=5.0,
        help="Cofactor used for arcsinh transformation during data building.",
    )
    parser.add_argument(
        "--min_markers",
        type=int,
        default=5,
        help="Minimum number of markers required to process a cell.",
    )
    parser.add_argument(
        "--sample_ratio",
        type=float,
        default=1.0,
        help="Fraction of cells to sample from each .h5ad file during data building.",
    )
    parser.add_argument(
        "--no_arcsinh",
        action="store_false",
        dest="arcsinh",
        help="Disable arcsinh transformation during data building (enabled by default).",
    )
    parser.set_defaults(arcsinh=True)

    # Binning arguments
    parser.add_argument(
        "--bin_sampling_ratio",
        type=float,
        default=1.0,
        help="Fraction of rows to sample from each parquet file when computing binning.",
    )
    parser.add_argument(
        "--n_bins",
        type=int,
        default=10,
        help="Number of bins for each marker during binning.",
    )
    parser.add_argument(
        "--low_percentile",
        type=float,
        default=1.0,
        help="Lower percentile used for robust scaling during binning.",
    )
    parser.add_argument(
        "--high_percentile",
        type=float,
        default=99.0,
        help="Upper percentile used for robust scaling during binning.",
    )
    parser.add_argument(
        "--scaling_mode",
        type=str,
        default="robust",
        help="Scaling mode for binning (e.g., robust).",
    )
    parser.add_argument(
        "--binning_style",
        type=str,
        default="uniform",
        help="Binning style (e.g., uniform or quantile).",
    )
    parser.add_argument(
        "--skip_preprocess",
        action="store_true",
        help="Skip data building and binning steps. Use existing outputs in run_dir.",
    )

    return parser.parse_args()


# ------------------------------------------------------------
# Training helpers
# ------------------------------------------------------------
def masked_ce_loss(logits, targets, loss_mask):

    if loss_mask.sum() == 0:
        return torch.tensor(0.0, device=logits.device)
    
    # print("\nLogits shape:", logits.shape)
    # print("Targets shape:", targets.shape)
    # print("Loss mask shape:", loss_mask.shape)
    logits = logits[loss_mask]
    targets = targets[loss_mask]

    return nn.functional.cross_entropy(logits, targets)


@torch.no_grad()
def masked_accuracy(logits, targets, loss_mask):

    if loss_mask.sum() == 0:
        return torch.tensor(0.0, device=logits.device)

    preds = logits.argmax(dim=-1)

    correct = (preds[loss_mask] == targets[loss_mask]).float().mean()

    return correct


# ------------------------------------------------------------
# Epoch loops
# ------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, device):

    model.train()

    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for batch in tqdm(loader, desc="Train", leave=False):

        marker_ids = batch["marker_ids"].to(device, non_blocking=True)
        input_bins = batch["input_bins"].to(device, non_blocking=True)
        target_bins = batch["target_bins"].to(device, non_blocking=True)
        attn_mask = batch["attn_mask"].to(device, non_blocking=True)
        loss_mask = batch["loss_mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(marker_ids, input_bins, attn_mask)

        # cell_idx = 0  # choose first cell in batch

        # print("\nCell logits:")
        # print(logits[cell_idx])

        # print("\nCell target bins:")
        # print(target_bins[cell_idx])

        # print("\nCell loss mask:")
        # print(loss_mask[cell_idx])

        # preds = logits[cell_idx].argmax(dim=-1)

        # print("\nPredicted bins:")
        # print(preds)

        # masked_positions = loss_mask[cell_idx]

        # print("\nMasked positions:")
        # print(masked_positions)

        # print("\nPredictions on masked markers:")
        # print(preds[masked_positions])

        # print("\nTrue bins on masked markers:")
        # print(target_bins[cell_idx][masked_positions])
        loss = masked_ce_loss(logits, target_bins, loss_mask)

        loss.backward()

        optimizer.step()

        acc = masked_accuracy(logits, target_bins, loss_mask)

        total_loss += loss.item()
        total_acc += acc.item()

        n_batches += 1

    return total_loss / max(1, n_batches), total_acc / max(1, n_batches)


@torch.no_grad()
def evaluate(model, loader, device, collect_predictions=False):
    all_preds = []
    all_targets = []
    all_markers = []
    all_errors = []
    example_batch = None
    model.eval()

    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for batch in tqdm(loader, desc="Val", leave=False):

        marker_ids = batch["marker_ids"].to(device)
        input_bins = batch["input_bins"].to(device)
        target_bins = batch["target_bins"].to(device)
        attn_mask = batch["attn_mask"].to(device)
        loss_mask = batch["loss_mask"].to(device)

        logits = model(marker_ids, input_bins, attn_mask)
        preds = logits.argmax(dim=-1)
        if collect_predictions:

            masked = loss_mask

            all_preds.append(preds[masked].cpu())
            all_targets.append(target_bins[masked].cpu())

            marker_ids_masked = marker_ids[masked]
            all_markers.append(marker_ids_masked.cpu())

            errors = torch.abs(preds - target_bins)
            all_errors.append(errors[masked].cpu())

            if example_batch is None:
                example_batch = {
                    "preds": preds[0].cpu(),
                    "targets": target_bins[0].cpu(),
                    "mask": loss_mask[0].cpu(),
                    "markers": marker_ids[0].cpu()
                }

        loss = masked_ce_loss(logits, target_bins, loss_mask)

        acc = masked_accuracy(logits, target_bins, loss_mask)

        total_loss += loss.item()
        total_acc += acc.item()

        n_batches += 1

    if collect_predictions:

        preds = torch.cat(all_preds).numpy()
        targets = torch.cat(all_targets).numpy()
        markers = torch.cat(all_markers).numpy()
        errors = torch.cat(all_errors).numpy()

        return (
            total_loss / max(1, n_batches),
            total_acc / max(1, n_batches),
            preds,
            targets,
            markers,
            errors,
            example_batch
        )

    else:

        return total_loss / max(1, n_batches), total_acc / max(1, n_batches)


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

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    import json
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ------------------------------------------------------------------
    # Data preprocessing
    # If ``--data_dir`` is provided and preprocessing is not skipped, build the
    # parquet files and compute binning/scaling parameters. These steps
    # replicate the behaviour of ``build_data3.py`` and ``binning.py``.
    if not args.skip_preprocess and args.data_dir is not None:
        if args.vocab_file is None:
            raise ValueError(
                "You must provide --vocab_file when specifying --data_dir so the reduced "
                "vocabulary can be generated."
            )
        # Build data into parquet and create reduced vocabulary
        build_data(
            data_root=args.data_dir,
            run_dir=args.run_dir,
            vocab_file=args.vocab_file,
            marker_col=args.marker_col,
            arcsinh=args.arcsinh,
            cofactor=args.cofactor,
            min_markers=args.min_markers,
            sample_ratio=args.sample_ratio,
        )
        # Compute binning/scaling parameters for the requested scheme
        compute_binning(
            run_dir=args.run_dir,
            sampling_ratio=args.bin_sampling_ratio,
            n_bins=args.n_bins,
            low_percentile=args.low_percentile,
            high_percentile=args.high_percentile,
            experiments=[(args.scaling_mode, args.binning_style)],
        )

    # Determine the naming scheme for this run.  This must be a global
    # variable because other parts of the script reference ``scheme`` when
    # constructing directory names (e.g., checkpoints and visualizations).
    global scheme
    scheme = f"{args.scaling_mode}__{args.binning_style}"

    # Device selection
    device = torch.device(args.device)

    if args.parquet_dirs:

        parquet_dirs = [d.strip() for d in args.parquet_dirs.split(",")]

    else:

        parquet_dirs = [os.path.join(args.run_dir, "parquet")]

    scaler_dir = os.path.join(args.run_dir, f"scaler_{scheme}")

    ckpt_dir = os.path.join(args.run_dir, f"checkpoints_{scheme}")
    vocab_path = os.path.join(args.run_dir, "vocab.json")
    
    with open(vocab_path) as f:
        vocab = json.load(f)

    id_to_marker = {v:k for k,v in vocab.items()}

    os.makedirs(ckpt_dir, exist_ok=True)

    parquet_files = []

    for d in parquet_dirs:

        parquet_files.extend(glob.glob(os.path.join(d, "*.parquet")))

    print(f"[INFO] Found {len(parquet_files)} parquet files")

    # ------------------------------------------------
    # CELL SPLIT (global random cell split)
    # ------------------------------------------------
    if args.split_by == "cell":

        print("[INFO] Split by CELL")

        full_dataset = MaskedCellDataset(
            parquet_files=parquet_files,
            scaler_dir=scaler_dir,
            mask_ratio=args.mask_ratio,
            cell_sampling_ratio=args.cell_sampling_ratio,
            seed=args.seed,
        )

        n_total = len(full_dataset)

        indices = np.arange(n_total)

        rng = np.random.default_rng(args.seed)

        rng.shuffle(indices)

        n_val = int(args.val_frac * n_total)

        val_idx = indices[:n_val]
        train_idx = indices[n_val:]

        train_dataset = Subset(full_dataset, train_idx)
        val_dataset = Subset(full_dataset, val_idx)

        print(f"[INFO] Train cells: {len(train_dataset)}")
        print(f"[INFO] Val cells: {len(val_dataset)}")

    else:

        # FILE / SUBJECT / LABEL SPLITS
        if args.split_by == "file":

            train_files, val_files = make_file_group_split(
                parquet_files, args.val_frac, args.seed
            )

            print("[INFO] Split by FILE")

        elif args.split_by == "subject":

            train_files, val_files = make_subject_split(
                parquet_files, args.val_frac, args.seed
            )

            print("[INFO] Split by SUBJECT")

        else:

            train_files, val_files, label_groups = make_stratified_subject_split(
                parquet_files,
                args.val_frac,
                args.seed,
                args.label_col,
                args.min_subjects_per_label_for_val,
            )

            print("[INFO] Split by SUBJECT LABEL")

            for lab, flist in label_groups.items():

                print(f" label={lab}: {len(flist)} subjects")

        print(f"[INFO] Train files: {len(train_files)} | Val files: {len(val_files)}")

        train_dataset = MaskedCellDataset(
            parquet_files=train_files,
            scaler_dir=scaler_dir,
            mask_ratio=args.mask_ratio,
            cell_sampling_ratio=args.cell_sampling_ratio,
            seed=args.seed,
        )

        val_dataset = MaskedCellDataset(
            parquet_files=val_files,
            scaler_dir=scaler_dir,
            mask_ratio=args.mask_ratio,
            cell_sampling_ratio=args.cell_sampling_ratio,
            seed=args.seed + 999,
        )

        print(f"[INFO] Train cells: {len(train_dataset)}")
        print(f"[INFO] Val cells: {len(val_dataset)}")

    # ------------------------------------------------
    # Collate
    # ------------------------------------------------
    def collate_fn(batch):

        B = len(batch)

        max_len = max(len(x["marker_ids"]) for x in batch)

        marker_ids = torch.zeros(B, max_len, dtype=torch.long)

        input_bins = torch.full(
            (B, max_len),
            -1,
            dtype=torch.long,
        )

        target_bins = torch.zeros(B, max_len, dtype=torch.long)

        attn_mask = torch.zeros(B, max_len, dtype=torch.long)

        loss_mask = torch.zeros(B, max_len, dtype=torch.bool)

        for i, item in enumerate(batch):

            L = len(item["marker_ids"])

            marker_ids[i, :L] = item["marker_ids"]

            input_bins[i, :L] = item["input_bins"]

            target_bins[i, :L] = item["target_bins"]

            attn_mask[i, :L] = item["attn_mask"]

            loss_mask[i, :L] = item["loss_mask"]

        return {
            "marker_ids": marker_ids,
            "input_bins": input_bins,
            "target_bins": target_bins,
            "attn_mask": attn_mask,
            "loss_mask": loss_mask,
        }

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # ------------------------------------------------
    # MODEL
    # ------------------------------------------------
    n_markers = train_dataset.dataset.n_markers if isinstance(train_dataset, Subset) else train_dataset.n_markers
    n_bins = train_dataset.dataset.n_bins if isinstance(train_dataset, Subset) else train_dataset.n_bins

    model = ImmuneFM(
        n_markers=n_markers,
        n_bins=n_bins,
        mask_bin_id=n_bins,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # ------------------------------------------------
    # TRAIN LOOP
    # ------------------------------------------------
    log_dir = os.path.join(args.run_dir, "logs")
    viz_dir = os.path.join(args.run_dir, f"viz_{scheme}")
    os.makedirs(viz_dir, exist_ok=True)

    os.makedirs(log_dir, exist_ok=True)

    log_file = os.path.join(log_dir, f"pretrain_metrics_{scheme}.csv")

    with open(log_file, "w") as f:

        writer = csv.writer(f)

        writer.writerow(
            ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
        )

    epoch_errors = []
    for epoch in range(1, args.epochs + 1):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, device
        )

        # val_loss, val_acc = evaluate(
        #     model, val_loader, device
        # )
        val_loss, val_acc, preds, targets, markers, errors, example_batch = evaluate(
            model,
            val_loader,
            device,
            collect_predictions=True
        )

        mean_error = errors.mean()
        epoch_errors.append(mean_error)

        plot_bin_confusion(preds, targets, epoch, viz_dir)

        # plot_marker_accuracy(markers, preds, targets, epoch, viz_dir)
        plot_marker_accuracy(markers, preds, targets, epoch, viz_dir, id_to_marker)

        plot_marker_frequency_error(
            markers,
            preds,
            targets,
            epoch,
            viz_dir
        )

        plot_marker_bin_distribution(
            markers,
            preds,
            targets,
            epoch,
            viz_dir,
            id_to_marker
        )

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if epoch % args.save_every == 0:

            path = os.path.join(
                ckpt_dir,
                f"immunefm_epoch_{epoch}.pt",
            )

            torch.save(model.state_dict(), path)

            print(f"[INFO] Saved {path}")

        with open(log_file, "a") as f:

            writer = csv.writer(f)

            writer.writerow(
                [epoch, train_loss, train_acc, val_loss, val_acc]
            )

    print("[DONE] Training finished")
    # ✅ SAVE RAW ERROR CURVE
    np.savez(
        os.path.join(viz_dir, "error_vs_epoch.npz"),
        epoch_errors=np.array(epoch_errors)
    )

    plt.figure()
    plt.plot(range(1, len(epoch_errors)+1), epoch_errors)
    plt.xlabel("Epoch")
    plt.ylabel("Mean Bin Error")
    plt.title("Prediction Error vs Epoch")
    plt.savefig(os.path.join(viz_dir, "error_vs_epoch.png"))
    plt.close()


if __name__ == "__main__":
    main()