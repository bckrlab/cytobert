import argparse
import os
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

# Ensure that the directory containing this script is on the Python path so
# that local modules (e.g., sample_dataset2.py) can be imported when the
# script is executed from a different working directory.
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Local imports of datasets and models
from datasets.sample_dataset3 import SampleDataset, SampleDatasetH5AD
from models.immunefm import ImmuneFM
from models.immunefm_finetune3 import ImmuneFMSampleClassifier

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt


def pad_cells(cell_marker_ids, cell_bins):
    """
    Pad a list of variable‑length marker and bin arrays for a single sample.

    Parameters
    ----------
    cell_marker_ids : list of np.ndarray
        Each array contains marker indices for one cell.
    cell_bins : list of np.ndarray
        Each array contains binned expression values corresponding to the
        marker indices for one cell.

    Returns
    -------
    marker_ids_padded : torch.Tensor
        Tensor of shape (K, Mmax) with padded marker indices.  K is the
        number of cells and Mmax is the maximum number of markers across
        cells in the sample.
    bins_padded : torch.Tensor
        Tensor of shape (K, Mmax) with padded bin indices.
    attn_mask : torch.Tensor
        Tensor of shape (K, Mmax) with 1 at valid positions and 0 at
        padding positions.
    """
    K = len(cell_marker_ids)
    # Determine maximum marker length
    max_len = max(len(m) for m in cell_marker_ids)

    marker_ids_padded = torch.zeros(K, max_len, dtype=torch.long)
    bins_padded = torch.zeros(K, max_len, dtype=torch.long)
    attn_mask = torch.zeros(K, max_len, dtype=torch.long)

    for i, (m_ids, b_vals) in enumerate(zip(cell_marker_ids, cell_bins)):
        # Ensure marker and bin arrays are 1D tensors.  Some upstream code
        # may provide nested lists or arrays with an extra dimension
        # (e.g., shape (1, L)), which will cause broadcasting errors when
        # assigning into the padded tensor.  Flatten to handle these cases
        # robustly.
        m_ids_tensor = torch.as_tensor(m_ids, dtype=torch.long).flatten()
        b_vals_tensor = torch.as_tensor(b_vals, dtype=torch.long).flatten()
        L = len(m_ids_tensor)
        marker_ids_padded[i, :L] = m_ids_tensor
        bins_padded[i, :L] = b_vals_tensor
        attn_mask[i, :L] = 1

    return marker_ids_padded, bins_padded, attn_mask

def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch on the provided data loader.

    Returns
    -------
    avg_loss : float
        Average loss over the epoch.
    accuracy : float
        Proportion of correctly classified samples over the epoch.
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for sample in loader:
        # Unwrap batch if collate_fn returns list
        if isinstance(sample, list):
            sample = sample[0]
        cell_marker_ids = sample["cell_marker_ids"]
        cell_bins = sample["cell_bins"]
        label = sample["label"]

        marker_ids_padded, bins_padded, attn_mask = pad_cells(cell_marker_ids, cell_bins)
        marker_ids_padded = marker_ids_padded.unsqueeze(0).to(device)
        bins_padded = bins_padded.unsqueeze(0).to(device)
        attn_mask = attn_mask.unsqueeze(0).to(device)
        label_tensor = torch.tensor([label], dtype=torch.long).to(device)

        optimizer.zero_grad()
        logits = model(marker_ids_padded, bins_padded, attn_mask)
        loss = criterion(logits, label_tensor)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = logits.argmax(dim=1).cpu().item()
        correct += (pred == label)
        total += 1
    avg_loss = total_loss / max(1, total)
    accuracy = correct / max(1, total)
    return avg_loss, accuracy


def validate_epoch(model, loader, criterion, device):
    """Evaluate the model on the validation set.

    Returns
    -------
    avg_loss : float
        Average validation loss.
    accuracy : float
        Proportion of correctly classified validation samples.
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for sample in loader:
            if isinstance(sample, list):
                sample = sample[0]
            cell_marker_ids = sample["cell_marker_ids"]
            cell_bins = sample["cell_bins"]
            label = sample["label"]

            marker_ids_padded, bins_padded, attn_mask = pad_cells(cell_marker_ids, cell_bins)
            marker_ids_padded = marker_ids_padded.unsqueeze(0).to(device)
            bins_padded = bins_padded.unsqueeze(0).to(device)
            attn_mask = attn_mask.unsqueeze(0).to(device)
            label_tensor = torch.tensor([label], dtype=torch.long).to(device)

            logits = model(marker_ids_padded, bins_padded, attn_mask)
            loss = criterion(logits, label_tensor)
            total_loss += loss.item()
            pred = logits.argmax(dim=1).cpu().item()
            correct += (pred == label)
            total += 1
    avg_loss = total_loss / max(1, total)
    accuracy = correct / max(1, total)
    return avg_loss, accuracy


def evaluate_fold(model, test_loader, device, n_classes, fold, log_dir, label_names):
    """
    Evaluate the classifier on the test set for a single fold.

    Computes accuracy, confusion matrix, and ROC curves (one vs rest) and
    saves plots to ``log_dir``.

    Parameters
    ----------
    model : ImmuneFMSampleClassifier
        Trained classifier to evaluate.
    test_loader : DataLoader
        DataLoader yielding test samples.
    device : torch.device
        Device to run evaluation on.
    n_classes : int
        Number of classes.
    fold : int
        Index of the current fold (for naming outputs).
    log_dir : str
        Directory where plots will be saved.
    label_names : list of str
        Original label names used for axis labels.

    Returns
    -------
    acc : float
        Overall accuracy on the test set.
    roc_auc : dict
        Dictionary mapping class index to AUC value.  Only includes
        classes with at least one positive and negative instance in the
        test set; otherwise the AUC is set to NaN.
    """
    model.eval()
    y_true = []
    y_prob = []
    # Evaluate sample by sample
    with torch.no_grad():
        for sample in test_loader:
            if isinstance(sample, list):
                sample = sample[0]
            cell_marker_ids = sample["cell_marker_ids"]
            cell_bins = sample["cell_bins"]
            label = sample["label"]

            marker_ids_padded, bins_padded, attn_mask = pad_cells(cell_marker_ids, cell_bins)
            marker_ids_padded = marker_ids_padded.unsqueeze(0).to(device)
            bins_padded = bins_padded.unsqueeze(0).to(device)
            attn_mask = attn_mask.unsqueeze(0).to(device)
            logits = model(marker_ids_padded, bins_padded, attn_mask)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            y_true.append(label)
            y_prob.append(probs)

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = y_prob.argmax(axis=1)
    acc = accuracy_score(y_true, y_pred)

    # Confusion matrix plot
    conf = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    plt.figure(figsize=(6, 5))
    im = plt.imshow(conf, interpolation='nearest', cmap='Blues')
    plt.title(f"Confusion Matrix (Fold {fold})")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(n_classes)
    plt.xticks(tick_marks, label_names, rotation=45, ha="right")
    plt.yticks(tick_marks, label_names)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    conf_path = os.path.join(log_dir, f"confusion_matrix_fold_{fold}.png")
    plt.savefig(conf_path)
    plt.close()

    # ROC curves
    roc_auc = {}
    for c in range(n_classes):
        # Check if both positive and negative instances exist for this class
        y_true_binary = (y_true == c).astype(int)
        if np.sum(y_true_binary) == 0 or np.sum(1 - y_true_binary) == 0:
            roc_auc[c] = float('nan')
            continue
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob[:, c])
        roc_auc[c] = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{label_names[c]} (AUC={roc_auc[c]:.2f})")

    if any(np.isfinite(list(roc_auc.values()))):
        plt.plot([0, 1], [0, 1], 'k--', lw=0.8)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f"ROC Curves (Fold {fold})")
        plt.legend(loc="lower right", fontsize=8)
        roc_path = os.path.join(log_dir, f"roc_curves_fold_{fold}.png")
        plt.tight_layout()
        plt.savefig(roc_path)
        plt.close()

    return acc, roc_auc


def main():
    parser = argparse.ArgumentParser("ImmuneFM sample‑wise fine‑tuning")
    # Common arguments
    parser.add_argument("--label_csv", required=True, help="CSV file with columns subject, file_name, label/labels")
    parser.add_argument("--checkpoint", required=True, help="Path to the pre‑trained ImmuneFM checkpoint (.pt)")
    parser.add_argument("--epochs", type=int, default=20, help="Number of fine‑tuning epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate for fine‑tuning")
    parser.add_argument("--cells_per_sample", type=int, default=512, help="Number of cells to sample per sample file")
    parser.add_argument("--n_subsamples", type=int, default=1, help="Number of subsamples to draw per sample file")
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze the pre‑trained backbone during fine‑tuning")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout probability before the classification head")
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "max", "attention"], help="Pooling strategy (mean, max, or attention)")
    parser.add_argument("--lora_rank", type=int, default=0, help="Rank for LoRA adaptation on the classification head (0 disables LoRA)")
    parser.add_argument("--patience", type=int, default=3, help="Number of epochs without improvement before early stopping")
    parser.add_argument("--scheduler", type=str, default="plateau", choices=["plateau", "cosine", "none"], help="Learning rate scheduler type")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save fine‑tuning checkpoints and logs")
    parser.add_argument("--k_folds", type=int, default=5, help="Number of stratified group k‑folds for evaluation")
    parser.add_argument("--device", default="cuda", help="Device for training (cpu or cuda)")
    # Arguments specific to Parquet-based datasets
    parser.add_argument("--run_dir", type=str, default=None, help="Run directory containing parquet and scaler subdirectories")
    # Arguments specific to H5AD-based datasets
    parser.add_argument("--data_dir", type=str, default=None, help="Directory containing .h5ad files for fine‑tuning")
    parser.add_argument("--vocab_json", type=str, default=None, help="Path to vocabulary JSON mapping marker names to IDs (required for .h5ad data)")
    parser.add_argument("--n_bins", type=int, default=64, help="Number of bins for expression discretisation (used if pretraining run_dir is not provided)")
    parser.add_argument("--arcsinh_cofactor", type=float, default=5.0, help="Cofactor for arcsinh transformation of expression values")
    parser.add_argument("--sample_ratio", type=float, default=0.01, help="Fraction of cells to sample per file when computing scaler for .h5ad data")
    parser.add_argument("--pretrain_run_dir", type=str, default=None, help="Path to pretraining run directory to derive number of bins from bin_edges.npy")
    args = parser.parse_args()

    device = torch.device(args.device)

    # -----------------------------
    # Prepare dataset
    # -----------------------------
    # Determine dataset type based on provided directories
    if args.data_dir is not None:
        # H5AD dataset: requires vocab_json
        if args.vocab_json is None:
            raise ValueError("--vocab_json must be provided when using --data_dir for .h5ad files")
        dataset = SampleDatasetH5AD(
            data_dir=args.data_dir,
            vocab_json=args.vocab_json,
            label_csv=args.label_csv,
            cells_per_sample=args.cells_per_sample,
            n_subsamples=args.n_subsamples,
            n_bins=args.n_bins,
            arcsinh_cofactor=args.arcsinh_cofactor,
            sample_ratio=args.sample_ratio,
            seed=0,
            pretrain_run_dir=args.pretrain_run_dir,
        )
        n_classes = len(dataset.labels)
        # Use full vocabulary length as n_markers (embedding size).  This must
        # match the pre‑trained model's vocabulary size.
        # Note: dataset.vocab contains all markers from vocab_json.
        n_markers = max(dataset.vocab.values()) + 1
    else:
        # Parquet dataset: requires run_dir
        if args.run_dir is None:
            raise ValueError("--run_dir must be provided when --data_dir is not specified")
        parquet_dir = os.path.join(args.run_dir, "parquet")
        scaler_dir = os.path.join(args.run_dir, "scaler")
        dataset = SampleDataset(
            parquet_dir=parquet_dir,
            scaler_dir=scaler_dir,
            label_csv=args.label_csv,
            cells_per_sample=args.cells_per_sample,
            n_subsamples=args.n_subsamples,
        )
        n_classes = len(dataset.labels)
        # The number of markers is inferred from the bin_edges array; this
        # matches the pre‑training vocabulary size.
        n_markers = dataset.bin_edges.shape[0]
        # Set n_bins from dataset
        args.n_bins = dataset.n_bins

    # Determine number of bins from dataset if not provided (for .h5ad)
    n_bins = getattr(dataset, "n_bins", args.n_bins)

    # Prepare stratification labels and grouping by subject
    labels = [s["label_id"] for s in dataset.samples]
    subjects = [s.get("subject", None) or s["file_name"] for s in dataset.samples]

    # Determine output directory
    if args.output_dir is None:
        log_dir = os.path.join(args.run_dir, "finetune_logs")
    else:
        log_dir = args.output_dir
    os.makedirs(log_dir, exist_ok=True)

    # Log CSV for test metrics
    metrics_path = os.path.join(log_dir, "finetune_metrics.csv")
    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)
        # Write header
        header = ["fold", "test_accuracy"] + [f"test_auc_class_{i}" for i in range(n_classes)]
        writer.writerow(header)

    # Stratified Group K‑Fold split for test splits
    sgkf = StratifiedGroupKFold(n_splits=args.k_folds, shuffle=True, random_state=42)

    for fold, (train_val_idx, test_idx) in enumerate(sgkf.split(np.zeros(len(labels)), labels, groups=subjects)):
        print(f"[FOLD {fold+1}/{args.k_folds}] Train+Val samples: {len(train_val_idx)}, Test samples: {len(test_idx)}")
        # Build train+val and test subsets
        train_val_ds = Subset(dataset, train_val_idx)
        test_ds = Subset(dataset, test_idx)

        # Prepare labels and groups for train+val subset for splitting
        train_val_labels = [dataset.samples[i]["label_id"] for i in train_val_idx]
        train_val_subjects = [subjects[i] for i in train_val_idx]

        # Split train_val into train and val using GroupShuffleSplit to ensure
        # that the same subject does not appear in both sets.  We reserve
        # 20% of the train_val data for validation.  Stratification is
        # approximated by grouping on subjects and labels simultaneously.
        from sklearn.model_selection import GroupShuffleSplit
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=fold + 42)
        for train_sub_idx, val_sub_idx in gss.split(np.zeros(len(train_val_idx)), train_val_labels, groups=train_val_subjects):
            pass
        # Map local indices to global indices
        global_train_idx = [train_val_idx[i] for i in train_sub_idx]
        global_val_idx = [train_val_idx[i] for i in val_sub_idx]

        train_ds = Subset(dataset, global_train_idx)
        val_ds = Subset(dataset, global_val_idx)

        # Collate function that returns the single sample unchanged
        collate = lambda batch: batch[0]
        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=collate)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate)
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=collate)

        # Initialize backbone and classifier per fold
        backbone = ImmuneFM(n_markers=n_markers, n_bins=n_bins)
        # Load pre‑trained weights
        state_dict = torch.load(args.checkpoint, map_location=device)
        backbone.load_state_dict(state_dict)
        if args.freeze_backbone:
            for p in backbone.parameters():
                p.requires_grad = False

        model = ImmuneFMSampleClassifier(
            backbone,
            n_classes=n_classes,
            pooling=args.pooling,
            dropout=args.dropout,
            lora_rank=args.lora_rank,
        ).to(device)

        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr
        )
        criterion = torch.nn.CrossEntropyLoss()

        # Configure scheduler
        if args.scheduler == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=max(1, args.patience // 2), min_lr=1e-6
            )
        elif args.scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs), eta_min=1e-6
            )
        else:
            scheduler = None

        # Training with early stopping
        best_val_loss = float("inf")
        patience_counter = 0
        train_losses, val_losses = [], []
        train_accs, val_accs = [], []
        best_model_path = os.path.join(log_dir, f"fold_{fold+1}_best_model.pt")
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_accs.append(train_acc)
            val_accs.append(val_acc)
            # Step scheduler
            if scheduler is not None:
                if args.scheduler == "plateau":
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            print(f"    [Epoch {epoch}] train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")
            # Check for improvement
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(model.state_dict(), best_model_path)
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print("    Early stopping triggered.")
                    break

        # Load best model for evaluation
        model.load_state_dict(torch.load(best_model_path, map_location=device))

        # Save training/validation logs for this fold
        log_csv_path = os.path.join(log_dir, f"fold_{fold+1}_train_val_logs.csv")
        with open(log_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])
            for i in range(len(train_losses)):
                writer.writerow([i + 1, train_losses[i], val_losses[i], train_accs[i], val_accs[i]])

        # Plot training/validation loss and accuracy
        try:
            import matplotlib.pyplot as plt
            epochs_range = range(1, len(train_losses) + 1)
            # Loss plot
            plt.figure()
            plt.plot(epochs_range, train_losses, label="Train Loss")
            plt.plot(epochs_range, val_losses, label="Validation Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title(f"Loss vs Epochs (Fold {fold+1})")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(log_dir, f"loss_fold_{fold+1}.png"))
            plt.close()
            # Accuracy plot
            plt.figure()
            plt.plot(epochs_range, train_accs, label="Train Accuracy")
            plt.plot(epochs_range, val_accs, label="Validation Accuracy")
            plt.xlabel("Epoch")
            plt.ylabel("Accuracy")
            plt.title(f"Accuracy vs Epochs (Fold {fold+1})")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(log_dir, f"accuracy_fold_{fold+1}.png"))
            plt.close()
        except Exception as e:
            print("Warning: Could not plot metrics due to", e)

        # Evaluate on test set
        test_acc, auc_dict = evaluate_fold(
            model, test_loader, device, n_classes, fold + 1, log_dir, dataset.labels
        )
        # Record test metrics
        row = [fold + 1, test_acc] + [auc_dict.get(i, float('nan')) for i in range(n_classes)]
        with open(metrics_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(row)
        print(
            f"[FOLD {fold+1}] test_accuracy={test_acc:.4f} | Test AUCs: " + ", ".join(
                f"{dataset.labels[i]}: {auc_dict.get(i, float('nan')):.3f}"
                for i in range(n_classes)
            )
        )

    print("[DONE] Fine‑tuning complete. Metrics, checkpoints, and plots saved to", log_dir)


if __name__ == "__main__":
    main()