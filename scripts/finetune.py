"""
Example usage:

python finetune.py \
  --label_csv /path/labels/ungrouped/SDY997.csv \
  --checkpoint /save/checkpoints__uniform/cytobert_epoch_50.pt \
  --data_dir /datasets/SDY997 \
  --vocab_json /save/pretrain_run_dir/vocab.json \
  --pretrain_run_dir /save/pretrain_run_dir/ \
  --scaler_name scaler__uniform \
  --output_dir /save/output \
  --epochs 30 \
  --cells_per_sample 512 \
  --n_subsamples 2 \save/save/pretrain_run_dir/scaler__uniform
  --pooling mean \
  --dropout 0.1 \
  --k_folds 3 \
  --device cuda \
  --models cytobert \
  --oversample_minority \
  --n_bins 10

"""


import os
import sys
import csv
import json
from typing import List, Dict, Any, Tuple
import argparse

import numpy as np
import pandas as pd
import copy

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset

from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_curve,
    auc,
    balanced_accuracy_score,
)

import matplotlib.pyplot as plt

try:
    import anndata
except ImportError:
    anndata = None

from tabpfn import TabPFNClassifier


from cytobert.models.cytobert import CytoBERT
from cytobert.models.cytobert_finetune import CytoBERTSampleClassifier
from cytobert.models.cytoset_model import CytoSetModel
from cytobert.dataset.sample_dataset import SampleDatasetH5AD, ContinuousSampleDatasetH5AD
from cytobert.utils.main_utils import compute_metrics, build_file_and_subject_tables, split_subjects_stratified, make_subject_file_split_datasets, summarize_dataset_table, show_all_split_summaries


def extract_pretrained_cytobert_embeddings(
    loader,
    n_markers,
    n_bins,
    checkpoint,
    device,
    pooling="mean",
):
    """
    Extract sample embeddings from pretrained CytoBERT without fine-tuning.
    """

    backbone = CytoBERT(n_markers=n_markers, n_bins=n_bins)

    state_dict = torch.load(checkpoint, map_location=device)
    backbone.load_state_dict(state_dict)

    backbone.to(device)
    backbone.eval()

    embeddings = []
    labels = []

    def pad_cells(cell_marker_ids, cell_bins):
        K = len(cell_marker_ids)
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

    with torch.no_grad():
        for sample in loader:
            if isinstance(sample, list):
                sample = sample[0]

            cell_marker_ids = sample["cell_marker_ids"]
            cell_bins = sample["cell_bins"]
            label = sample["label"]

            marker_ids_padded, bins_padded, attn_mask = pad_cells(
                cell_marker_ids,
                cell_bins,
            )

            marker_ids_padded = marker_ids_padded.to(device)
            bins_padded = bins_padded.to(device)
            attn_mask = attn_mask.to(device)

            K, M = bins_padded.shape
            hidden_dim = backbone.marker_emb.embedding_dim

            hidden = backbone(
                marker_ids_padded,
                bins_padded,
                attn_mask,
                return_hidden=True,
            )

            # Remove CLS token and pool over markers per cell
            hidden_markers = hidden[:, 1:, :]
            marker_mask = attn_mask.unsqueeze(-1).float()

            cell_emb = (hidden_markers * marker_mask).sum(dim=1)
            lengths = marker_mask.sum(dim=1).clamp(min=1e-8)
            cell_emb = cell_emb / lengths

            # Pool cells into sample embedding
            if pooling == "mean":
                sample_emb = cell_emb.mean(dim=0)
            elif pooling == "max":
                sample_emb, _ = cell_emb.max(dim=0)
            else:
                sample_emb = cell_emb.mean(dim=0)

            sample_emb = torch.nn.functional.normalize(
                sample_emb,
                p=2,
                dim=-1,
            )

            embeddings.append(sample_emb.cpu().numpy())
            labels.append(label)

    return np.vstack(embeddings), np.array(labels)


def train_logistic(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
    max_iter: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:

    class_counts = np.bincount(y_train, minlength=n_classes)

    class_weights = {
        i: len(y_train) / (n_classes * max(1, class_counts[i]))
        for i in range(n_classes)
    }

    clf = LogisticRegression(
        multi_class="multinomial",
        solver="lbfgs",
        max_iter=max_iter,
        class_weight=class_weights,
    )

    clf.fit(X_train, y_train)

    prob_val = clf.predict_proba(X_val)
    prob_test = clf.predict_proba(X_test)

    return prob_val, prob_test


def train_tabpfn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> np.ndarray:

    clf = TabPFNClassifier(
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    clf.fit(X_train, y_train)

    return clf.predict_proba(X_test)


def pool_continuous_features(features: np.ndarray, pooling: str) -> np.ndarray:
    pooling = pooling.lower()

    if pooling == "mean":
        return features.mean(axis=0)

    if pooling == "max":
        return features.max(axis=0)

    return features.mean(axis=0)


def train_cytoset(
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    n_markers: int,
    n_classes: int,
    device: torch.device,
    epochs: int,
    lr: float,
    patience: int,
    pooling: str,
    h_dim: int = 256,
    nblock: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train a CytoSet model with early stopping.

    Parameters
    ----------
    train_loader, val_loader, test_loader : DataLoader
        Data loaders yielding samples with continuous cell features and labels.
        Each batch should be of size 1 and contain a dict with keys
        ``features`` (Tensor of shape (cells, n_markers)) and ``label`` (int).
    n_markers : int
        Number of markers (feature dimension).
    n_classes : int
        Number of output classes.
    device : torch.device
        Torch device to run on.
    epochs : int
        Maximum number of training epochs.
    lr : float
        Learning rate.
    patience : int
        Number of epochs without improvement before early stopping.
    pooling : str
        Pooling method: 'mean' or 'max'.  This sets both the internal
        blocks and the final pooling.
    h_dim, nblock : int
        Hidden dimension and number of permutation equivariant blocks.

    Returns
    -------
    prob_val, prob_test : np.ndarray
        Predicted probabilities on validation and test sets.
    """
    model = CytoSetModel(N=n_markers, num_classes=n_classes, h_dim=h_dim, nblock=nblock, pool=pooling, out_pool=pooling)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    # Learning rate scheduler: reduce LR on plateau of val loss
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(1, patience // 2), verbose=False
    )
    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    # Storage for probabilities
    prob_val = np.zeros((len(val_loader.dataset), n_classes))
    prob_test = np.zeros((len(test_loader.dataset), n_classes))

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for sample in train_loader:
            feats = sample["features"].to(device)  # shape (cells, n_markers)
            label = sample["label"]
            label_tensor = torch.tensor([label], dtype=torch.long, device=device)
            # Add batch dimension (1, cells, n_markers)
            x = feats.unsqueeze(0)
            optimizer.zero_grad()
            logits = model(x)

            # print("logits shape:", logits.shape)
            # print("label shape:", label_tensor.shape)

            loss = criterion(logits, label_tensor)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for i, sample in enumerate(val_loader):
                feats = sample["features"].to(device)
                label = sample["label"]
                label_tensor = torch.tensor([label], dtype=torch.long, device=device)
                logits = model(feats.unsqueeze(0))
                loss = criterion(logits, label_tensor)
                val_losses.append(loss.item())
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                prob_val[i] = probs
        avg_val_loss = float(np.mean(val_losses)) if val_losses else 0.0
        scheduler.step(avg_val_loss)
        print(
            f"Epoch {epoch + 1:03d} | "
            f"train loss={np.mean(train_losses):.4f} | "
            f"val loss={avg_val_loss:.4f}"
        )
        # Check improvement
        import copy

        if avg_val_loss < best_val_loss - 1e-4:
            best_val_loss = avg_val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch + 1}. Best val loss: {best_val_loss:.4f}")
            break
    # Load best state
    if best_state is not None:
        model.load_state_dict(best_state)
    # Evaluate on validation set (already computed) and test set
    model.eval()
    with torch.no_grad():
        for i, sample in enumerate(test_loader):
            feats = sample["features"].to(device)
            logits = model(feats.unsqueeze(0))
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            prob_test[i] = probs
    return prob_val, prob_test


def train_cytobert(
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    n_markers: int,
    n_bins: int,
    n_classes: int,
    checkpoint: str,
    device: torch.device,
    epochs: int,
    lr: float,
    freeze_backbone: bool,
    pooling: str,
    dropout: float,
    lora_rank: int,
    patience: int,
    scheduler_type: str,
):

    backbone = CytoBERT(n_markers=n_markers, n_bins=n_bins)

    if checkpoint is not None:
        state_dict = torch.load(checkpoint, map_location=device)
        backbone.load_state_dict(state_dict)
        print("Loaded pretrained CytoBERT checkpoint.")
    else:
        print("Training CytoBERT from scratch.")

    if freeze_backbone:
        for p in backbone.parameters():
            p.requires_grad = False

    model = CytoBERTSampleClassifier(
        backbone,
        n_classes=n_classes,
        pooling=pooling,
        dropout=dropout,
        lora_rank=lora_rank,
        lora_alpha=1.0,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    if scheduler_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=max(1, patience // 2),
        )
    elif scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs),
            eta_min=1e-6,
        )
    else:
        scheduler = None

    def pad_cells(cell_marker_ids, cell_bins):
        K = len(cell_marker_ids)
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

    def collect_probs_and_embeddings(loader):
        probs_all = np.zeros((len(loader.dataset), n_classes))
        embeddings = []
        labels = []

        model.eval()

        with torch.no_grad():
            for i, sample in enumerate(loader):
                if isinstance(sample, list):
                    sample = sample[0]

                cell_marker_ids = sample["cell_marker_ids"]
                cell_bins = sample["cell_bins"]
                label = sample["label"]

                marker_ids_padded, bins_padded, attn_mask = pad_cells(
                    cell_marker_ids,
                    cell_bins,
                )

                marker_ids_padded = marker_ids_padded.unsqueeze(0).to(device)
                bins_padded = bins_padded.unsqueeze(0).to(device)
                attn_mask = attn_mask.unsqueeze(0).to(device)

                logits, emb = model(marker_ids_padded, bins_padded, attn_mask)

                probs_all[i] = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                embeddings.append(emb.cpu().numpy()[0])
                labels.append(label)

        return probs_all, np.vstack(embeddings), np.array(labels)

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        train_losses = []

        for sample in train_loader:
            if isinstance(sample, list):
                sample = sample[0]

            marker_ids_padded, bins_padded, attn_mask = pad_cells(
                sample["cell_marker_ids"],
                sample["cell_bins"],
            )

            marker_ids_padded = marker_ids_padded.unsqueeze(0).to(device)
            bins_padded = bins_padded.unsqueeze(0).to(device)
            attn_mask = attn_mask.unsqueeze(0).to(device)

            label_tensor = torch.tensor(
                [sample["label"]],
                dtype=torch.long,
                device=device,
            )

            optimizer.zero_grad()

            logits, emb = model(marker_ids_padded, bins_padded, attn_mask)
            loss = criterion(logits, label_tensor)

            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        model.eval()
        val_losses = []

        with torch.no_grad():
            for sample in val_loader:
                if isinstance(sample, list):
                    sample = sample[0]

                marker_ids_padded, bins_padded, attn_mask = pad_cells(
                    sample["cell_marker_ids"],
                    sample["cell_bins"],
                )

                marker_ids_padded = marker_ids_padded.unsqueeze(0).to(device)
                bins_padded = bins_padded.unsqueeze(0).to(device)
                attn_mask = attn_mask.unsqueeze(0).to(device)

                label_tensor = torch.tensor(
                    [sample["label"]],
                    dtype=torch.long,
                    device=device,
                )

                logits, emb = model(marker_ids_padded, bins_padded, attn_mask)
                loss = criterion(logits, label_tensor)

                val_losses.append(loss.item())

        avg_val_loss = float(np.mean(val_losses)) if val_losses else 0.0

        if scheduler is not None:
            if scheduler_type == "plateau":
                scheduler.step(avg_val_loss)
            else:
                scheduler.step()

        if avg_val_loss < best_val_loss - 1e-4:
            best_val_loss = avg_val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        print(
            f"Epoch {epoch + 1:03d} | "
            f"train loss={np.mean(train_losses):.4f} | "
            f"val loss={avg_val_loss:.4f}"
        )

        if epochs_no_improve >= patience:
            print(
                f"Early stopping at epoch {epoch + 1}. "
                f"Best val loss: {best_val_loss:.4f}"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    prob_train, X_train_emb, y_train_emb = collect_probs_and_embeddings(train_loader)
    prob_val, X_val_emb, y_val_emb = collect_probs_and_embeddings(val_loader)
    prob_test, X_test_emb, y_test_emb = collect_probs_and_embeddings(test_loader)

    return prob_val, prob_test, X_train_emb, y_train_emb, X_test_emb, y_test_emb


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sample-wise cytometry classification benchmark"
    )

    parser.add_argument("--label_csv", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--vocab_json", type=str, required=True)

    parser.add_argument("--pretrain_run_dir", type=str, default=None)
    parser.add_argument("--scaler_name", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)

    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument(
        "--models",
        type=str,
        default="cytobert",
        help="Comma-separated models: cytobert,cytobert_scratch,cytoset,logistic,tabpfn,logistic_cytobert,tabpfn_cytobert",
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--cells_per_sample", type=int, default=512)
    parser.add_argument("--n_subsamples", type=int, default=2)

    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--pooling",
        type=str,
        default="mean",
        choices=["mean", "max", "attention"],
    )

    parser.add_argument("--lora_rank", type=int, default=0)
    parser.add_argument("--patience", type=int, default=3)

    parser.add_argument(
        "--scheduler",
        type=str,
        default="plateau",
        choices=["plateau", "cosine", "none"],
    )

    parser.add_argument("--k_folds", type=int, default=3)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    parser.add_argument("--n_bins", type=int, default=10)
    parser.add_argument("--arcsinh_cofactor", type=float, default=5.0)
    parser.add_argument("--sample_ratio", type=float, default=1)
    parser.add_argument("--oversample_minority", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    CONFIG = vars(args)

    CONFIG["models"] = [
        m.strip().lower()
        for m in CONFIG["models"].split(",")
        if m.strip()
    ]

    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    with open(os.path.join(CONFIG["output_dir"], "config.json"), "w") as f:
        json.dump(CONFIG, f, indent=4)

    device = torch.device(CONFIG["device"])
    print("Using device:", device)
    continuous_ds = ContinuousSampleDatasetH5AD(
        data_dir=CONFIG["data_dir"],
        vocab_json=CONFIG["vocab_json"],
        label_csv=CONFIG["label_csv"],
        cells_per_sample=CONFIG["cells_per_sample"],
        n_subsamples=CONFIG["n_subsamples"],
        arcsinh_cofactor=CONFIG["arcsinh_cofactor"],
        sample_ratio=CONFIG["sample_ratio"],
        seed=0,
    )

    discrete_ds = SampleDatasetH5AD(
        data_dir=CONFIG["data_dir"],
        vocab_json=CONFIG["vocab_json"],
        label_csv=CONFIG["label_csv"],
        cells_per_sample=CONFIG["cells_per_sample"],
        n_subsamples=CONFIG["n_subsamples"],
        arcsinh_cofactor=CONFIG["arcsinh_cofactor"],
        sample_ratio=CONFIG["sample_ratio"],
        seed=0,
        pretrain_run_dir=CONFIG["pretrain_run_dir"],
        scaler_name=CONFIG["scaler_name"],
    )

    n_classes = len(discrete_ds.labels)
    label_names = discrete_ds.labels
    n_bins = discrete_ds.n_bins

    with open(CONFIG["vocab_json"], "r") as f:
        vocab = json.load(f)

    n_cytobert_markers = max(vocab.values()) + 1
    n_continuous_markers = continuous_ds.n_markers

    file_df, subject_df = build_file_and_subject_tables(discrete_ds)

    print("Unique subjects:", len(subject_df))
    print("Unique files:", len(file_df))

    valid_models = {
        "cytobert",
        "cytobert_scratch",
        "cytoset",
        "logistic",
        "tabpfn",
        "logistic_cytobert",
        "tabpfn_cytobert",
    }

    model_names = [m.lower() for m in CONFIG["models"]]

    for model_name in model_names:
        if model_name not in valid_models:
            raise ValueError(f"Unknown model: {model_name}")

    metrics_files = {}

    for model_name in model_names:
        metrics_path = os.path.join(CONFIG["output_dir"], f"{model_name}_metrics.csv")

        f = open(metrics_path, "w", newline="")
        writer = csv.writer(f)

        header = ["fold", "test_balanced_accuracy"] + [
            f"test_auc_class_{i}" for i in range(n_classes)
        ]

        writer.writerow(header)
        metrics_files[model_name] = (f, writer)

    print("Metric files prepared.")
    def collate_discrete(batch): return batch[0]
    def collate_cont(batch): return batch[0]

    for fold in range(CONFIG["k_folds"]):

        print("=" * 80)
        print(f"Fold {fold + 1}/{CONFIG['k_folds']}")

        train_subjects, val_subjects, test_subjects = split_subjects_stratified(
            subject_df=subject_df,
            fold=fold,
            n_splits=CONFIG["k_folds"],
            val_frac=0.2,
            seed=42,
        )

        (
            train_ds_before_over_discrete,
            _,
            _,
            _,
            _,
            _,
            _,
        ) = make_subject_file_split_datasets(
            discrete_ds=discrete_ds,
            continuous_ds=continuous_ds,
            file_df=file_df,
            subject_df=subject_df,
            train_subjects=train_subjects,
            val_subjects=val_subjects,
            test_subjects=test_subjects,
            n_subsamples=CONFIG["n_subsamples"],
            oversample_minority=False,
            # files_per_subject=None,
            seed=fold + 123,
        )

        (
            train_ds_discrete,
            val_ds_discrete,
            test_ds_discrete,
            train_ds_cont,
            val_ds_cont,
            test_ds_cont,
            train_ds_before_over_discrete,
        ) = make_subject_file_split_datasets(
            discrete_ds=discrete_ds,
            continuous_ds=continuous_ds,
            file_df=file_df,
            subject_df=subject_df,
            train_subjects=train_subjects,
            val_subjects=val_subjects,
            test_subjects=test_subjects,
            n_subsamples=CONFIG["n_subsamples"],
            oversample_minority=CONFIG["oversample_minority"],
            seed=fold + 123,
        )

        # print(f"Files sampled per selected subject occurrence: {used_files_per_subject}")

        split_summary_df = show_all_split_summaries(
            full_ds=discrete_ds,
            train_ds_before_oversampling=train_ds_before_over_discrete,
            train_ds_after_oversampling=train_ds_discrete,
            val_ds=val_ds_discrete,
            test_ds=test_ds_discrete,
            label_names=label_names,
        )
        train_loader_discrete = DataLoader(
            train_ds_discrete,
            batch_size=1,
            shuffle=True,
            collate_fn=collate_discrete,
        )

        val_loader_discrete = DataLoader(
            val_ds_discrete,
            batch_size=1,
            shuffle=False,
            collate_fn=collate_discrete,
        )

        test_loader_discrete = DataLoader(
            test_ds_discrete,
            batch_size=1,
            shuffle=False,
            collate_fn=collate_discrete,
        )

        train_loader_cont = DataLoader(
            train_ds_cont,
            batch_size=1,
            shuffle=True,
            collate_fn=collate_cont,
        )

        val_loader_cont = DataLoader(
            val_ds_cont,
            batch_size=1,
            shuffle=False,
            collate_fn=collate_cont,
        )

        test_loader_cont = DataLoader(
            test_ds_cont,
            batch_size=1,
            shuffle=False,
            collate_fn=collate_cont,
        )

        X_train_emb = None
        y_train_emb = None
        X_test_emb = None
        y_test_emb = None

        for model_name in model_names:
            print("-" * 80)
            print(f"Running model: {model_name}")

            if model_name in ["logistic_cytobert", "tabpfn_cytobert"] and X_train_emb is None:
                print("Extracting pretrained CytoBERT embeddings without fine-tuning...")

                X_train_emb, y_train_emb = extract_pretrained_cytobert_embeddings(
                    loader=train_loader_discrete,
                    n_markers=n_cytobert_markers,
                    n_bins=n_bins,
                    checkpoint=CONFIG["checkpoint"],
                    device=device,
                    pooling=CONFIG["pooling"],
                )

                X_test_emb, y_test_emb = extract_pretrained_cytobert_embeddings(
                    loader=test_loader_discrete,
                    n_markers=n_cytobert_markers,
                    n_bins=n_bins,
                    checkpoint=CONFIG["checkpoint"],
                    device=device,
                    pooling=CONFIG["pooling"],
                )

            if model_name in ["cytobert", "cytobert_scratch"]:
                if model_name == "cytobert_scratch":
                    checkpoint_to_use = None
                    variant_name = "cytobert_scratch"
                else:
                    checkpoint_to_use = CONFIG["checkpoint"]

                    if CONFIG["freeze_backbone"]:
                        variant_name = "cytobert_linear_probe"
                    else:
                        variant_name = "cytobert_finetune"

                prob_val, prob_test, X_train_emb, y_train_emb, X_test_emb, y_test_emb = train_cytobert(
                    train_loader=train_loader_discrete,
                    val_loader=val_loader_discrete,
                    test_loader=test_loader_discrete,
                    n_markers=n_cytobert_markers,
                    n_bins=n_bins,
                    n_classes=n_classes,
                    checkpoint=checkpoint_to_use,
                    device=device,
                    epochs=CONFIG["epochs"],
                    lr=CONFIG["lr"],
                    freeze_backbone=CONFIG["freeze_backbone"],
                    pooling=CONFIG["pooling"],
                    dropout=CONFIG["dropout"],
                    lora_rank=CONFIG["lora_rank"],
                    patience=CONFIG["patience"],
                    scheduler_type=CONFIG["scheduler"],
                )

                test_labels = np.array([
                    s["label_id"]
                    for s in test_ds_discrete.samples
                ])

                bal_acc, roc_auc = compute_metrics(
                    y_true=np.array(test_labels),
                    y_prob=prob_test,
                    n_classes=n_classes,
                    fold=fold + 1,
                    log_dir=CONFIG["output_dir"],
                    label_names=label_names,
                    model_name=variant_name,
                )

                if variant_name not in metrics_files:
                    metrics_path = os.path.join(CONFIG["output_dir"], f"{variant_name}_metrics.csv")
                    f = open(metrics_path, "w", newline="")
                    writer = csv.writer(f)
                    writer.writerow(
                        ["fold", "test_balanced_accuracy"]
                        + [f"test_auc_class_{i}" for i in range(n_classes)]
                    )
                    metrics_files[variant_name] = (f, writer)

                row = [fold + 1, bal_acc] + [
                    roc_auc.get(i, float("nan")) for i in range(n_classes)
                ]

                metrics_files[variant_name][1].writerow(row)

            elif model_name == "cytoset":
                train_items = [
                    {
                        "features": torch.tensor(sample["features"], dtype=torch.float32),
                        "label": torch.tensor([sample["label"]], dtype=torch.long),
                    }
                    for sample in train_loader_cont.dataset
                ]

                val_items = [
                    {
                        "features": torch.tensor(sample["features"], dtype=torch.float32),
                        "label": torch.tensor([sample["label"]], dtype=torch.long),
                    }
                    for sample in val_loader_cont.dataset
                ]

                test_items = [
                    {
                        "features": torch.tensor(sample["features"], dtype=torch.float32),
                        "label": torch.tensor([sample["label"]], dtype=torch.long),
                    }
                    for sample in test_loader_cont.dataset
                ]

                train_loader = DataLoader(train_items, batch_size=1, shuffle=True)
                val_loader = DataLoader(val_items, batch_size=1, shuffle=False)
                test_loader = DataLoader(test_items, batch_size=1, shuffle=False)

                cytoset_pooling = CONFIG["pooling"]
                if cytoset_pooling == "attention":
                    cytoset_pooling = "mean"

                prob_val, prob_test = train_cytoset(
                    train_loader=train_loader,
                    val_loader=val_loader,
                    test_loader=test_loader,
                    n_markers=n_continuous_markers,
                    n_classes=n_classes,
                    device=device,
                    epochs=CONFIG["epochs"],
                    lr=CONFIG["lr"],
                    patience=CONFIG["patience"],
                    pooling=cytoset_pooling,
                )

                test_labels = np.array([sample["label"] for sample in test_loader_cont.dataset])

                bal_acc, roc_auc = compute_metrics(
                    y_true=test_labels,
                    y_prob=prob_test,
                    n_classes=n_classes,
                    fold=fold + 1,
                    log_dir=CONFIG["output_dir"],
                    label_names=label_names,
                    model_name="cytoset",
                )

                row = [fold + 1, bal_acc] + [
                    roc_auc.get(i, float("nan")) for i in range(n_classes)
                ]

                metrics_files["cytoset"][1].writerow(row)

            elif model_name == "logistic":
                X_train = np.vstack([
                    pool_continuous_features(sample["features"], CONFIG["pooling"])
                    for sample in train_loader_cont.dataset
                ])

                y_train = np.array([
                    sample["label"]
                    for sample in train_loader_cont.dataset
                ])

                X_val = np.vstack([
                    pool_continuous_features(sample["features"], CONFIG["pooling"])
                    for sample in val_loader_cont.dataset
                ])

                y_val = np.array([
                    sample["label"]
                    for sample in val_loader_cont.dataset
                ])

                X_test = np.vstack([
                    pool_continuous_features(sample["features"], CONFIG["pooling"])
                    for sample in test_loader_cont.dataset
                ])

                y_test = np.array([
                    sample["label"]
                    for sample in test_loader_cont.dataset
                ])

                _, prob_test = train_logistic(
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    X_test=X_test,
                    n_classes=n_classes,
                    max_iter=max(200, CONFIG["epochs"] * 20),
                )

                bal_acc, roc_auc = compute_metrics(
                    y_true=y_test,
                    y_prob=prob_test,
                    n_classes=n_classes,
                    fold=fold + 1,
                    log_dir=CONFIG["output_dir"],
                    label_names=label_names,
                    model_name="logistic",
                )

                row = [fold + 1, bal_acc] + [
                    roc_auc.get(i, float("nan")) for i in range(n_classes)
                ]

                metrics_files["logistic"][1].writerow(row)

            elif model_name == "tabpfn":
                X_train = np.vstack([
                    pool_continuous_features(sample["features"], CONFIG["pooling"])
                    for sample in train_loader_cont.dataset
                ])

                y_train = np.array([
                    sample["label"]
                    for sample in train_loader_cont.dataset
                ])

                X_test = np.vstack([
                    pool_continuous_features(sample["features"], CONFIG["pooling"])
                    for sample in test_loader_cont.dataset
                ])

                y_test = np.array([
                    sample["label"]
                    for sample in test_loader_cont.dataset
                ])

                prob_test = train_tabpfn(
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                )

                bal_acc, roc_auc = compute_metrics(
                    y_true=y_test,
                    y_prob=prob_test,
                    n_classes=n_classes,
                    fold=fold + 1,
                    log_dir=CONFIG["output_dir"],
                    label_names=label_names,
                    model_name="tabpfn",
                )

                row = [fold + 1, bal_acc] + [
                    roc_auc.get(i, float("nan")) for i in range(n_classes)
                ]

                metrics_files["tabpfn"][1].writerow(row)

            elif model_name == "logistic_cytobert":
                _, prob_test = train_logistic(
                    X_train=X_train_emb,
                    y_train=y_train_emb,
                    X_val=X_train_emb,
                    y_val=y_train_emb,
                    X_test=X_test_emb,
                    n_classes=n_classes,
                )

                bal_acc, roc_auc = compute_metrics(
                    y_true=y_test_emb,
                    y_prob=prob_test,
                    n_classes=n_classes,
                    fold=fold + 1,
                    log_dir=CONFIG["output_dir"],
                    label_names=label_names,
                    model_name="logistic_cytobert",
                )

                row = [fold + 1, bal_acc] + [
                    roc_auc.get(i, float("nan")) for i in range(n_classes)
                ]

                metrics_files["logistic_cytobert"][1].writerow(row)

            elif model_name == "tabpfn_cytobert":
                clf = TabPFNClassifier(
                    device="cuda" if torch.cuda.is_available() else "cpu"
                )

                clf.fit(X_train_emb, y_train_emb)
                prob_test = clf.predict_proba(X_test_emb)

                bal_acc, roc_auc = compute_metrics(
                    y_true=y_test_emb,
                    y_prob=prob_test,
                    n_classes=n_classes,
                    fold=fold + 1,
                    log_dir=CONFIG["output_dir"],
                    label_names=label_names,
                    model_name="tabpfn_cytobert",
                )

                row = [fold + 1, bal_acc] + [
                    roc_auc.get(i, float("nan")) for i in range(n_classes)
                ]

                metrics_files["tabpfn_cytobert"][1].writerow(row)

    print("Cross-validation finished.")

    for f, _ in metrics_files.values():
        f.close()

    print("All metric files closed.")

    # metric_tables = {}

    # for file_name in os.listdir(CONFIG["output_dir"]):
    #     if file_name.endswith("_metrics.csv"):
    #         path = os.path.join(CONFIG["output_dir"], file_name)
    #         metric_tables[file_name] = pd.read_csv(path)

    # metric_tables.keys()
    # # Change the key if you want to inspect another model
    # metric_tables[list(metric_tables.keys())[0]]


if __name__ == "__main__":
    main()
