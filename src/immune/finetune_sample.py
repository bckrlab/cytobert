import argparse
import os
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from datasets.sample_dataset import SampleDataset
from models.immunefm import ImmuneFM
from models.immunefm_finetune import ImmuneFMSampleClassifier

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


def train_one_fold(model, train_loader, optimizer, criterion, device, epochs):
    """
    Train the classifier for a single fold.

    Parameters
    ----------
    model : ImmuneFMSampleClassifier
        The model to train.
    train_loader : DataLoader
        DataLoader yielding samples for training.  Each element in the
        loader should be a dict with keys 'cell_marker_ids', 'cell_bins',
        and 'label'.
    optimizer : torch.optim.Optimizer
        Optimizer for model parameters.
    criterion : torch.nn.Module
        Loss function (CrossEntropyLoss).
    device : torch.device
        Device to run training on.
    epochs : int
        Number of epochs to train.

    Returns
    -------
    model : ImmuneFMSampleClassifier
        Trained model.
    """
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_samples = 0
        for sample in train_loader:
            # DataLoader returns a list of samples when batch_size > 1;
            # since we use batch_size=1, unwrap
            if isinstance(sample, list):
                sample = sample[0]
            cell_marker_ids = sample["cell_marker_ids"]
            cell_bins = sample["cell_bins"]
            label = sample["label"]

            # Pad variable‑length panels for this sample
            marker_ids_padded, bins_padded, attn_mask = pad_cells(cell_marker_ids, cell_bins)

            # Add batch dimension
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
            n_samples += 1

        avg_loss = total_loss / max(1, n_samples)
        print(f"    [Epoch {epoch}] train_loss={avg_loss:.4f}")
    return model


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
    parser.add_argument("--run_dir", required=True, help="Run directory containing parquet and scaler subdirectories")
    parser.add_argument("--label_csv", required=True, help="CSV file with columns subject, file_name, label/labels")
    parser.add_argument("--checkpoint", required=True, help="Path to the pre‑trained ImmuneFM checkpoint (.pt)")
    parser.add_argument("--epochs", type=int, default=20, help="Number of fine‑tuning epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for fine‑tuning")
    parser.add_argument("--cells_per_sample", type=int, default=512, help="Number of cells to sample per sample file")
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze the pre‑trained backbone during fine‑tuning")
    parser.add_argument("--k_folds", type=int, default=5, help="Number of stratified group k‑folds for evaluation")
    parser.add_argument("--device", default="cuda", help="Device for training (cpu or cuda)")
    args = parser.parse_args()

    device = torch.device(args.device)

    # -----------------------------
    # Prepare dataset
    # -----------------------------
    parquet_dir = os.path.join(args.run_dir, "parquet")
    scaler_dir = os.path.join(args.run_dir, "scaler")
    dataset = SampleDataset(
        parquet_dir=parquet_dir,
        scaler_dir=scaler_dir,
        label_csv=args.label_csv,
        cells_per_sample=args.cells_per_sample,
    )

    n_classes = len(dataset.labels)
    n_markers = dataset.bin_edges.shape[0]

    # Prepare stratification labels and grouping by subject
    labels = [s["label_id"] for s in dataset.samples]
    subjects = [s.get("subject", None) or s["file_name"] for s in dataset.samples]

    # Create output directory for fine‑tune logs
    log_dir = os.path.join(args.run_dir, "finetune_logs")
    os.makedirs(log_dir, exist_ok=True)

    # Log CSV
    metrics_path = os.path.join(log_dir, "finetune_metrics.csv")
    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)
        # Write header
        header = ["fold", "accuracy"] + [f"auc_class_{i}" for i in range(n_classes)]
        writer.writerow(header)

    # Stratified Group K‑Fold split
    sgkf = StratifiedGroupKFold(n_splits=args.k_folds, shuffle=True, random_state=42)

    for fold, (train_idx, test_idx) in enumerate(sgkf.split(np.zeros(len(labels)), labels, groups=subjects)):
        print(f"[FOLD {fold+1}/{args.k_folds}] Train samples: {len(train_idx)}, Test samples: {len(test_idx)}")
        # Build subsets
        train_ds = Subset(dataset, train_idx)
        test_ds = Subset(dataset, test_idx)

        # Use a simple collate_fn that returns the single sample unchanged.  This
        # avoids PyTorch’s default collate behavior, which attempts to stack
        # variable‑length lists and can introduce unwanted dimensions.
        collate = lambda batch: batch[0]
        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=collate)
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=collate)

        # Initialize backbone and classifier per fold
        backbone = ImmuneFM(n_markers=n_markers, n_bins=dataset.n_bins)
        # Load pre‑trained weights
        state_dict = torch.load(args.checkpoint, map_location=device)
        backbone.load_state_dict(state_dict)
        if args.freeze_backbone:
            for p in backbone.parameters():
                p.requires_grad = False

        model = ImmuneFMSampleClassifier(backbone, n_classes=n_classes).to(device)
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr
        )
        criterion = torch.nn.CrossEntropyLoss()

        # Train the model on this fold
        model = train_one_fold(
            model, train_loader, optimizer, criterion, device, args.epochs
        )

        # Evaluate on test set
        acc, auc_dict = evaluate_fold(
            model, test_loader, device, n_classes, fold + 1, log_dir, dataset.labels
        )
        # Record metrics
        row = [fold + 1, acc] + [auc_dict.get(i, float('nan')) for i in range(n_classes)]
        with open(metrics_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(row)
        print(
            f"[FOLD {fold+1}] accuracy={acc:.4f} | AUCs: " + ", ".join(
                f"{dataset.labels[i]}: {auc_dict.get(i, float('nan')):.3f}"
                for i in range(n_classes)
            )
        )

    print("[DONE] Fine‑tuning complete. Metrics and plots saved to", log_dir)


if __name__ == "__main__":
    main()