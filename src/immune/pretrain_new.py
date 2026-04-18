import os
import argparse
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import csv
import os


"""
This script trains the ImmuneFM model on one or more datasets of variable‑length
marker panels.  It reads Parquet files produced by the preprocessing pipeline
(`process_h5ad_to_parquet.py`), loads per‑marker scaling and binning
parameters from the `scaler` directory, and trains a Transformer model to
predict masked expression bins.  The script has been updated to support
variable‑length panels by padding sequences within each batch and to load
multiple data directories at once.

Imports are now relative to this directory; both the dataset and model live
alongside this script rather than inside a `datasets` or `models` package.
"""

from datasets.masked_cell_dataset import MaskedCellDataset
from models.immunefm import ImmuneFM


def parse_args():
    parser = argparse.ArgumentParser("ImmuneFM pretraining")

    # Directory under which training artifacts will be stored.  This should
    # contain a `scaler` subdirectory with min/max/bin edges and, if
    # `--parquet_dirs` is not specified, a `parquet` subdirectory with
    # Parquet files.  Logs and checkpoints will be saved beneath `run_dir`.
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mask_ratio", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cell_sampling_ratio", type=float, default=1.0)

    # Optional comma‑separated list of directories containing Parquet files.
    # If not provided, defaults to `<run_dir>/parquet`.  When multiple
    # directories are specified, Parquet files from all directories will be
    # combined into a single training set.  This allows training on
    # multiple datasets simultaneously.
    parser.add_argument(
        "--parquet_dirs",
        type=str,
        default=None,
        help="Comma‑separated list of directories containing Parquet files."
        " Defaults to '<run_dir>/parquet'.",
    )


    return parser.parse_args()


def masked_ce_loss(logits, targets, loss_mask):
    """
    Cross-entropy loss ONLY on masked positions
    logits: (B, M, n_bins)
    targets: (B, M)
    loss_mask: (B, M) bool
    """
    if loss_mask.sum() == 0:
        return torch.tensor(0.0, device=logits.device)

    logits = logits[loss_mask]       # (N_masked, n_bins)
    targets = targets[loss_mask]     # (N_masked,)

    return nn.functional.cross_entropy(logits, targets)


@torch.no_grad()
def masked_accuracy(logits, targets, loss_mask):
    if loss_mask.sum() == 0:
        return torch.tensor(0.0, device=logits.device)

    preds = logits.argmax(dim=-1)
    correct = (preds[loss_mask] == targets[loss_mask]).float().mean()
    return correct


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for batch in loader:
        marker_ids = batch["marker_ids"].to(device)
        input_bins = batch["input_bins"].to(device)
        target_bins = batch["target_bins"].to(device)
        attn_mask = batch["attn_mask"].to(device)
        loss_mask = batch["loss_mask"].to(device)

        optimizer.zero_grad()

        logits = model(marker_ids, input_bins, attn_mask)
        # print(logits.shape)
        loss = masked_ce_loss(logits, target_bins, loss_mask)
        loss.backward()
        optimizer.step()

        acc = masked_accuracy(logits, target_bins, loss_mask)

        total_loss += loss.item()
        total_acc += acc.item()
        n_batches += 1

    return total_loss / n_batches, total_acc / n_batches


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for batch in loader:
        marker_ids = batch["marker_ids"].to(device)
        input_bins = batch["input_bins"].to(device)
        target_bins = batch["target_bins"].to(device)
        attn_mask = batch["attn_mask"].to(device)
        loss_mask = batch["loss_mask"].to(device)

        logits = model(marker_ids, input_bins, attn_mask)
        loss = masked_ce_loss(logits, target_bins, loss_mask)
        acc = masked_accuracy(logits, target_bins, loss_mask)

        total_loss += loss.item()
        total_acc += acc.item()
        n_batches += 1

    return total_loss / n_batches, total_acc / n_batches


def main():
    args = parse_args()
    device = torch.device(args.device)

    # Determine directories for Parquet files.  If `parquet_dirs` is
    # provided, split it on commas; otherwise fall back to `<run_dir>/parquet`.
    if args.parquet_dirs:
        parquet_dirs = [d.strip() for d in args.parquet_dirs.split(",") if d.strip()]
    else:
        parquet_dirs = [os.path.join(args.run_dir, "parquet")]

    scaler_dir = os.path.join(args.run_dir, "scaler")
    ckpt_dir = os.path.join(args.run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # Collect Parquet files from all specified directories
    parquet_files = []
    for pdir in parquet_dirs:
        files = glob.glob(os.path.join(pdir, "*.parquet"))
        parquet_files.extend(files)

    assert len(parquet_files) > 0, f"No parquet files found in {parquet_dirs}"
    print(f"[INFO] Found {len(parquet_files)} parquet files in {len(parquet_dirs)} directories")

    # -----------------------------
    # Dataset
    # -----------------------------
    dataset = MaskedCellDataset(
        parquet_files=parquet_files,
        scaler_dir=scaler_dir,
        mask_ratio=args.mask_ratio,
        cell_sampling_ratio=args.cell_sampling_ratio,
    )

    n_total = len(dataset)
    n_train = int(0.95 * n_total)
    n_val = n_total - n_train

    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    print(f"[INFO] Train cells: {len(train_ds)}, Val cells: {len(val_ds)}")

    # ---------------------------------------------
    # Collate function for variable-length panels
    # ---------------------------------------------
    def collate_fn(batch):
        """
        Pad variable-length sequences in the batch.

        Each batch item contains:
            - marker_ids: (L,)
            - input_bins: (L,)
            - target_bins: (L,)
            - attn_mask: (L,)
            - loss_mask: (L,)
        where L may differ between items.  This function pads
        sequences to the maximum length in the batch.
        """
        batch_size = len(batch)
        max_len = max(item["marker_ids"].shape[0] for item in batch)

        # Initialize padded tensors
        marker_ids = torch.zeros(batch_size, max_len, dtype=torch.long)
        # Use dataset.mask_value for masked positions in input_bins
        pad_input = dataset.mask_value
        input_bins = torch.full((batch_size, max_len), pad_input, dtype=torch.long)
        # Targets padded with zeros; they will be ignored via attn_mask
        target_bins = torch.zeros(batch_size, max_len, dtype=torch.long)
        attn_mask = torch.zeros(batch_size, max_len, dtype=torch.long)
        loss_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

        for i, item in enumerate(batch):
            L = item["marker_ids"].shape[0]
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
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # -----------------------------
    # Model
    # -----------------------------
    n_markers = dataset.n_markers
    model = ImmuneFM(n_markers=n_markers)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # -----------------------------
    # Training loop
    # -----------------------------
    log_dir = os.path.join(args.run_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "pretrain_metrics.csv")

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, device
        )
        val_loss, val_acc = evaluate(
            model, val_loader, device
        )

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )

        if epoch % args.save_every == 0:
            ckpt_path = os.path.join(
                ckpt_dir, f"immunefm_epoch_{epoch}.pt"
            )
            torch.save(model.state_dict(), ckpt_path)
            print(f"[INFO] Saved checkpoint: {ckpt_path}")

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                train_loss,
                train_acc,
                val_loss,
                val_acc
            ])

    print("[DONE] Pretraining finished")


if __name__ == "__main__":
    main()
