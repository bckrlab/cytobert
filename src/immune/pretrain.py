import os
import argparse
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import csv
import os


from datasets.masked_cell_dataset import MaskedCellDataset
from models.immunefm import ImmuneFM


def parse_args():
    parser = argparse.ArgumentParser("ImmuneFM pretraining")

    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mask_ratio", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cell_sampling_ratio", type=float, default=1.0)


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

    parquet_dir = os.path.join(args.run_dir, "parquet")
    scaler_dir = os.path.join(args.run_dir, "scaler")
    ckpt_dir = os.path.join(args.run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    parquet_files = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    assert len(parquet_files) > 0, "No parquet files found"

    print(f"[INFO] Found {len(parquet_files)} parquet files")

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

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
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
