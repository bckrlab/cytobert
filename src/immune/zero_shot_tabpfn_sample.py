"""
zero_shot_tabpfn_sample.py
=================================

This script performs zero‑shot sample‑wise classification using a pre‑trained
ImmuneFM backbone and the TabPFN classifier.  It reads single‑sample
expression profiles from .h5ad files, computes per‑marker bins using an
arcsinh transform and dynamically derived bin edges, then embeds each
sample into a fixed‑dimensional vector using a frozen transformer backbone.
The resulting sample embeddings are used as input features for a TabPFN
classifier, which learns to separate samples based on their labels with no
additional fine‑tuning on the backbone.  The script supports k‑fold
cross‑validation with stratification by class labels and grouping by
subject IDs to prevent leakage.

Key features:

- Accepts a CSV file with sample labels and file names, an .h5ad data
  directory, and a marker vocabulary JSON mapping marker names to integer
  IDs.
- Computes arcsinh‑scaled expression values and per‑marker min/max/bin
  edges on the fly from the fine‑tuning data (controlled by a sampling
  ratio).  Bins expression values into ``n_bins`` discrete levels.
- Loads a pre‑trained ImmuneFM checkpoint to obtain marker and expression
  embeddings.  Only the backbone is used; classification heads are
  ignored.  The backbone is never updated during zero‑shot classification.
- Supports mean or max pooling of cell embeddings to obtain a
  single sample embedding.  Attention pooling is available but uses
  randomly initialised weights, as no supervised signal is provided to
  learn them.
- Performs stratified group k‑fold cross‑validation and reports
  accuracy, per‑class ROC curves, confusion matrices, and writes logs
  and plots to the output directory.

Example usage:

```
python zero_shot_tabpfn_sample.py \
  --data_dir /path/to/h5ad_dir \
  --vocab_json /path/to/vocab.json \
  --label_csv /path/to/labels.csv \
  --checkpoint /path/to/pretrained/checkpoint.pt \
  --n_bins 10 \
  --cells_per_sample 512 \
  --n_subsamples 1 \
  --pooling mean \
  --k_folds 3 \
  --output_dir ./zero_shot_results
```

Note that this script requires the `tabpfn` package to be installed.
If it is not available in your environment, please install it via
``pip install tabpfn`` before running.
"""

import argparse
import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt

import csv

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve, auc

# Attempt to import TabPFN.  If unavailable, instruct the user to install it.
try:
    from tabpfn import TabPFNClassifier
except ImportError as e:
    raise ImportError(
        "The 'tabpfn' package is required for zero‑shot classification."
        " Please install it with `pip install tabpfn` and ensure it is"
        " available in your Python environment."
    ) from e

# Local imports
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from datasets.sample_dataset4 import SampleDatasetH5AD
from models.immunefm import ImmuneFM


def pad_cells(cell_marker_ids, cell_bins):
    """Pad a list of variable‑length marker and bin arrays for a single sample.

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
    if K == 0:
        raise ValueError("cell_marker_ids must contain at least one cell")
    max_len = max(len(m) for m in cell_marker_ids)
    marker_ids_padded = torch.zeros(K, max_len, dtype=torch.long)
    bins_padded = torch.zeros(K, max_len, dtype=torch.long)
    attn_mask = torch.zeros(K, max_len, dtype=torch.long)
    for i, (m_ids, b_vals) in enumerate(zip(cell_marker_ids, cell_bins)):
        m_ids_tensor = torch.as_tensor(m_ids, dtype=torch.long).flatten()
        b_vals_tensor = torch.as_tensor(b_vals, dtype=torch.long).flatten()
        L = len(m_ids_tensor)
        marker_ids_padded[i, :L] = m_ids_tensor
        bins_padded[i, :L] = b_vals_tensor
        attn_mask[i, :L] = 1
    return marker_ids_padded, bins_padded, attn_mask


def compute_sample_embedding(
    backbone: ImmuneFM,
    cell_marker_ids: list,
    cell_bins: list,
    device: torch.device,
    pooling: str = "mean",
    attn_fc: torch.nn.Module = None,
) -> torch.Tensor:
    """Compute a sample‑level embedding from variable‑length cell data.

    This function runs the ImmuneFM backbone on each cell in the sample,
    aggregates marker embeddings into a cell embedding, then pools across
    cells to obtain a single embedding per sample.

    Parameters
    ----------
    backbone : ImmuneFM
        Pre‑trained transformer backbone used to embed markers.
    cell_marker_ids : list of np.ndarray
        Marker ID arrays for each cell in the sample.
    cell_bins : list of np.ndarray
        Binned expression arrays corresponding to ``cell_marker_ids``.
    device : torch.device
        Device on which to run the model.
    pooling : str, optional
        Pooling strategy to aggregate cell embeddings.  One of
        ``"mean"``, ``"max"``, or ``"attention"``.  Default ``"mean"``.
    attn_fc : torch.nn.Module, optional
        Attention scoring layer used when ``pooling='attention'``.
        If ``None``, a new linear layer will be created on the fly.

    Returns
    -------
    sample_emb : torch.Tensor
        A 1D tensor of length equal to the embedding dimension (e.g., 128)
        representing the pooled sample embedding.
    """
    # Pad cells to a uniform length
    marker_ids_padded, bins_padded, attn_mask = pad_cells(cell_marker_ids, cell_bins)
    # Flatten across cells for processing through the backbone (K, M)
    marker_ids_flat = marker_ids_padded.to(device)
    bins_flat = bins_padded.to(device)
    attn_mask_flat = attn_mask.to(device)
    # Obtain hidden representations (K, M, D)
    hidden = backbone(marker_ids_flat, bins_flat, attn_mask_flat, return_hidden=True)
    # Compute mean embedding per cell, ignoring padding positions
    mask = attn_mask_flat.unsqueeze(-1).float()
    hidden_sum = (hidden * mask).sum(dim=1)
    lengths = mask.sum(dim=1).clamp(min=1e-8)
    cell_emb = hidden_sum / lengths  # (K, D)
    # Pool across cells
    pooling = pooling.lower()
    if pooling == "mean":
        sample_emb = cell_emb.mean(dim=0)
    elif pooling == "max":
        sample_emb, _ = cell_emb.max(dim=0)
    elif pooling == "attention":
        # Use provided attention layer or create a new one
        if attn_fc is None:
            attn_fc = torch.nn.Linear(cell_emb.size(1), 1, bias=True).to(device)
        attn_scores = attn_fc(cell_emb).squeeze(-1)  # (K)
        attn_weights = torch.softmax(attn_scores, dim=0).unsqueeze(-1)  # (K, 1)
        sample_emb = (cell_emb * attn_weights).sum(dim=0)
    else:
        raise ValueError(f"Unknown pooling strategy: {pooling}")
    return sample_emb.detach().cpu()


def save_confusion_matrix(cm, classes, out_path):
    """Plot and save a confusion matrix figure.

    Parameters
    ----------
    cm : np.ndarray
        Confusion matrix (n_classes x n_classes).
    classes : list of str
        Class names corresponding to the labels.
    out_path : str
        Path where the PNG image will be saved.
    """
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion matrix')
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha='right')
    plt.yticks(tick_marks, classes)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def save_roc_curves(y_true, y_prob, classes, out_path):
    """Plot ROC curves for multi‑class classification and save to file.

    Parameters
    ----------
    y_true : np.ndarray
        True labels (integers) of shape (N,).
    y_prob : np.ndarray
        Predicted probabilities of shape (N, n_classes).
    classes : list of str
        Class names corresponding to the labels.
    out_path : str
        Path to save the ROC figure.
    """
    n_classes = len(classes)
    # Binarize labels for ROC computation
    # For multi‑class, compute one‑vs‑rest ROC
    plt.figure(figsize=(8, 6))
    roc_auc_dict = {}
    for i in range(n_classes):
        # Select samples belonging to class i (positive) and others (negative)
        y_true_binary = (y_true == i).astype(int)
        # Ensure both positive and negative instances are present
        if y_true_binary.sum() == 0 or y_true_binary.sum() == len(y_true_binary):
            roc_auc_dict[classes[i]] = float('nan')
            continue
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        roc_auc_dict[classes[i]] = roc_auc
        plt.plot(fpr, tpr, label=f"{classes[i]} (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return roc_auc_dict


def main():
    parser = argparse.ArgumentParser(description="Zero‑shot sample classification using TabPFN")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing .h5ad files")
    parser.add_argument("--vocab_json", type=str, required=True, help="Path to vocabulary JSON mapping marker names to IDs")
    parser.add_argument("--label_csv", type=str, required=True, help="CSV file with columns subject, file_name, label/labels")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to pre‑trained ImmuneFM checkpoint (.pt)")
    parser.add_argument("--n_bins", type=int, default=64, help="Number of expression bins to discretise values")
    parser.add_argument("--cells_per_sample", type=int, default=512, help="Number of cells to sample per file")
    parser.add_argument("--n_subsamples", type=int, default=1, help="Number of independent subsamples per file")
    parser.add_argument("--arcsinh_cofactor", type=float, default=5.0, help="Cofactor for arcsinh transformation")
    parser.add_argument("--sample_ratio", type=float, default=0.01, help="Fraction of cells to sample for computing scaler")
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "max", "attention"], help="Pooling strategy for cell embeddings")
    parser.add_argument("--k_folds", type=int, default=3, help="Number of cross‑validation folds")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save results (will be created if missing)")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run inference on (e.g. 'cuda' or 'cpu')")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--pretrain_run_dir", type=str, default=None, help="Path to pretraining run directory to derive n_bins (optional)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Set numpy and torch random seeds for reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ------------------------------------------------------------------
    # Construct dataset
    # ------------------------------------------------------------------
    dataset = SampleDatasetH5AD(
        data_dir=args.data_dir,
        vocab_json=args.vocab_json,
        label_csv=args.label_csv,
        cells_per_sample=args.cells_per_sample,
        n_subsamples=args.n_subsamples,
        n_bins=args.n_bins,
        arcsinh_cofactor=args.arcsinh_cofactor,
        sample_ratio=args.sample_ratio,
        seed=args.seed,
        pretrain_run_dir=args.pretrain_run_dir,
    )
    n_classes = len(dataset.labels)
    print(f"Loaded {len(dataset.samples)} samples (after subsampling) from {args.data_dir}")
    print(f"Number of classes: {n_classes}, labels: {dataset.labels}")
    print(f"Number of markers: {dataset.n_markers}, number of bins: {dataset.n_bins}")

    # ------------------------------------------------------------------
    # Load backbone from checkpoint
    # ------------------------------------------------------------------
    backbone = ImmuneFM(n_markers=dataset.n_markers, n_bins=dataset.n_bins)
    # Load checkpoint
    state_dict = torch.load(args.checkpoint, map_location="cpu")
    # Filter out keys not present in backbone
    filtered_state_dict = {}
    for k, v in state_dict.items():
        if k in backbone.state_dict() and backbone.state_dict()[k].shape == v.shape:
            filtered_state_dict[k] = v
    backbone.load_state_dict(filtered_state_dict, strict=False)
    backbone = backbone.to(device)
    backbone.eval()  # freeze backbone
    for param in backbone.parameters():
        param.requires_grad = False

    # ------------------------------------------------------------------
    # Precompute sample embeddings and metadata
    # ------------------------------------------------------------------
    sample_embeddings = []
    labels = []
    groups = []
    file_names = []
    # If attention pooling, create a random attention layer outside loop to share across samples
    attn_fc = None
    if args.pooling == "attention":
        attn_fc = torch.nn.Linear(128, 1, bias=True).to(device)
    for idx in range(len(dataset)):
        sample = dataset[idx]
        cell_marker_ids = sample["cell_marker_ids"]
        cell_bins = sample["cell_bins"]
        label_id = sample["label"]
        subject = sample.get("subject", None)
        # Compute embedding
        emb = compute_sample_embedding(
            backbone=backbone,
            cell_marker_ids=cell_marker_ids,
            cell_bins=cell_bins,
            device=device,
            pooling=args.pooling,
            attn_fc=attn_fc,
        )
        sample_embeddings.append(emb.numpy())
        labels.append(label_id)
        # Use subject as group; fall back to file name if subject is missing
        group = subject if subject is not None else sample["file_name"]
        groups.append(group)
        file_names.append(sample["file_name"])
    X = np.vstack(sample_embeddings)
    y = np.array(labels, dtype=int)
    groups_array = np.array(groups)

    # ------------------------------------------------------------------
    # Stratified group k‑fold cross‑validation
    # ------------------------------------------------------------------
    cv = StratifiedGroupKFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)
    fold_accuracies = []
    fold_auc_scores = []
    fold_results = []

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y, groups=groups_array)):
        print(f"[FOLD {fold_idx + 1}/{args.k_folds}] Train samples: {len(train_idx)}, Test samples: {len(test_idx)}")
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        # Train TabPFN classifier
        clf = TabPFNClassifier()
        clf.fit(X_train, y_train)
        # Predict probabilities and labels on test set
        y_prob = clf.predict_proba(X_test)
        y_pred = clf.predict(X_test)
        # Compute metrics
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, labels=list(range(n_classes)))
        roc_auc_dict = save_roc_curves(y_test, y_prob, dataset.labels, os.path.join(args.output_dir, f"fold{fold_idx}_roc.png"))
        # Save confusion matrix plot
        save_confusion_matrix(cm, dataset.labels, os.path.join(args.output_dir, f"fold{fold_idx}_confusion.png"))
        # Save metrics to CSV
        fold_metrics_path = os.path.join(args.output_dir, f"fold{fold_idx}_metrics.csv")
        with open(fold_metrics_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["metric", "value"])
            writer.writerow(["accuracy", acc])
            for cls_name, auc_val in roc_auc_dict.items():
                writer.writerow([f"roc_auc_{cls_name}", auc_val])
        print(f"FOLD {fold_idx}: Accuracy = {acc:.4f}")
        fold_accuracies.append(acc)
        # Average AUC across classes (ignoring NaNs)
        valid_aucs = [v for v in roc_auc_dict.values() if not np.isnan(v)]
        fold_auc_scores.append(np.mean(valid_aucs) if valid_aucs else float('nan'))
        fold_results.append({
            "accuracy": acc,
            "roc_auc": roc_auc_dict,
            "confusion_matrix": cm,
        })

    # ------------------------------------------------------------------
    # Save overall summary
    # ------------------------------------------------------------------
    summary_path = os.path.join(args.output_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Zero‑shot TabPFN classification summary\n")
        f.write(f"Number of folds: {args.k_folds}\n")
        f.write(f"Class labels: {dataset.labels}\n")
        f.write("\nFold results:\n")
        for i, acc in enumerate(fold_accuracies):
            auc_score = fold_auc_scores[i]
            f.write(f" Fold {i}: Accuracy = {acc:.4f}, Mean AUC = {auc_score:.4f}\n")
        f.write("\nAverage accuracy across folds: {:.4f}\n".format(np.mean(fold_accuracies)))
        valid_auc_vals = [v for v in fold_auc_scores if not np.isnan(v)]
        if valid_auc_vals:
            f.write("Average AUC across folds: {:.4f}\n".format(np.mean(valid_auc_vals)))
        else:
            f.write("Average AUC across folds: NaN (insufficient positive/negative samples)\n")


if __name__ == "__main__":
    main()