"""
main.py
========

This script provides a unified interface for benchmarking multiple models
for sample‑wise classification on flow and mass cytometry data.  It
supports the following models:

* **ImmuneFM** – A transformer‑based model originally trained via
  masked marker prediction.  During fine‑tuning, a classification head
  is learned to map pooled cell embeddings to sample labels.  The
  underlying code for ImmuneFM lives in `immunefm.py` and
  `immunefm_finetune3.py`.

* **CytoSet** – A permutation‑equivariant network that operates on
  unordered sets of cells.  The implementation is provided in
  `cytoset_model.py`.  This script wraps CytoSet in a training loop
  similar to ImmuneFM, including early stopping and configurable
  pooling.

* **Logistic Regression** – A simple linear classifier trained on
  sample‑level feature vectors.  Features are derived from the mean or
  max of continuous marker expressions across sampled cells.  The
  implementation uses scikit‑learn.

The script accepts the same command‑line arguments as
``finetune_sample3.py`` with an additional ``--models`` argument to
specify which model(s) to run.  All models share the same data
preprocessing: cells are randomly sampled from each sample file,
expression values are arcsinh‑transformed and min–max scaled on a
per‑marker basis, and marker names are mapped to integer IDs via a
user‑provided vocabulary JSON.  For ImmuneFM the scaled expressions
are discretised into bins; CytoSet and Logistic Regression operate on
the continuous scaled values.

Example usage::

    python main.py \
      --data_dir /path/to/h5ad/files \
      --vocab_json /path/to/vocab.json \
      --label_csv /path/to/labels.csv \
      --checkpoint /path/to/pretrained_immunefm.pt \
      --models immunefm,cytoset,logistic \
      --cells_per_sample 512 \
      --n_subsamples 2 \
      --k_folds 3 \
      --output_dir /path/to/output

This will run three models on the same cross‑validation splits and
write one ``finetune_metrics.csv`` per model along with confusion
matrices and ROC curves for each fold.
"""

import argparse
from cProfile import label
import os
import csv
import json
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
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

# Ensure local modules can be imported regardless of working directory
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Local modules
from models.immunefm import ImmuneFM
from models.immunefm_finetune3 import ImmuneFMSampleClassifier
from models.cytoset_model import CytoSetModel
from tabpfn import TabPFNClassifier

try:
    import anndata
except ImportError:
    anndata = None


# class ContinuousSampleDatasetH5AD(Dataset):
#     """Dataset for generating continuous features from .h5ad files.

#     Each sample corresponds to one .h5ad file.  Expression values are
#     arcsinh‑transformed and min–max scaled per marker.  The dataset
#     returns a list of cell feature vectors (one per sampled cell) along
#     with the sample label and subject.  Unknown markers (those not
#     present in the provided vocabulary) are ignored.
#     """

#     def __init__(
#         self,
#         data_dir: str,
#         vocab_json: str,
#         label_csv: str,
#         cells_per_sample: int = 512,
#         n_subsamples: int = 1,
#         arcsinh_cofactor: float = 5.0,
#         sample_ratio: float = 0.01,
#         seed: int = 0,
#     ) -> None:
#         if anndata is None:
#             raise ImportError(
#                 "anndata is required to use ContinuousSampleDatasetH5AD but is not installed."
#             )
#         self.data_dir = data_dir
#         self.cells_per_sample = cells_per_sample
#         self.n_subsamples = max(1, n_subsamples)
#         self.arcsinh_cofactor = arcsinh_cofactor
#         self.sample_ratio = sample_ratio
#         self.rng = np.random.RandomState(seed)

#         # Load vocabulary mapping marker names to integer IDs
#         with open(vocab_json, "r") as f:
#             vocab = json.load(f)
#         # Normalise keys to strings and values to ints
#         self.vocab: Dict[str, int] = {str(k): int(v) for k, v in vocab.items()}
#         # Determine number of markers = max ID + 1
#         self.n_markers: int = max(self.vocab.values()) + 1

#         # Load label file (CSV with columns subject, file_name, label/labels)
#         label_df = pd.read_csv(label_csv)
#         if "label" in label_df.columns:
#             label_col = "label"
#         elif "labels" in label_df.columns:
#             label_col = "labels"
#         else:
#             raise ValueError("label_csv must contain a 'label' or 'labels' column")
#         self.labels: List[str] = sorted(label_df[label_col].unique().tolist())
#         self.label_to_id: Dict[str, int] = {l: i for i, l in enumerate(self.labels)}

#         # Build list of base samples (file paths, subjects, label IDs)
#         base_samples: List[Dict[str, Any]] = []
#         for _, row in label_df.iterrows():
#             file_name = row["file_name"]
#             subject = row.get("subject", None)
#             label_name = row[label_col]
#             label_id = self.label_to_id[label_name]
#             base_name = os.path.splitext(file_name)[0]
#             # Candidate file names (exact and with .h5ad suffix)
#             candidates = []
#             if file_name.lower().endswith(".h5ad"):
#                 candidates.append(file_name)
#             candidates.append(f"{base_name}.h5ad")
#             found_path = None
#             for cand in candidates:
#                 cand_path = os.path.join(self.data_dir, cand)
#                 if os.path.isfile(cand_path):
#                     found_path = cand_path
#                     break
#             if found_path is None:
#                 raise FileNotFoundError(
#                     f"Could not find an h5ad file for '{file_name}' in {self.data_dir}. "
#                     f"Tried candidates: {candidates}"
#                 )
#             base_samples.append(
#                 {
#                     "file_name": file_name,
#                     "subject": subject,
#                     "label_id": label_id,
#                     "path": found_path,
#                 }
#             )

#         # Replicate samples n_subsamples times for multiple subsamplings
#         self.samples: List[Dict[str, Any]] = []
#         for base in base_samples:
#             for j in range(self.n_subsamples):
#                 sample_copy = base.copy()
#                 sample_copy["subsample_id"] = j
#                 self.samples.append(sample_copy)

#         # Compute per‑marker min and max values for scaling on this dataset
#         # Initialise min and max arrays for each marker ID; use NaN to mark missing
#         self.min_vals = np.full(self.n_markers, np.inf, dtype=np.float32)
#         self.max_vals = np.full(self.n_markers, -np.inf, dtype=np.float32)
#         # Temporary dictionary to accumulate values for computing min/max
#         marker_values: Dict[int, List[float]] = {i: [] for i in range(self.n_markers)}

#         # Iterate over all base samples and collect values for scaler
#         for sample in base_samples:
#             file_path = sample["path"]
#             # Load AnnData file
#             ad = anndata.read_h5ad(file_path)
#             # Ensure marker_name field exists
#             if "marker_name" not in ad.var:
#                 raise ValueError(
#                     f"AnnData file {file_path} does not contain 'marker_name' in adata.var"
#                 )
#             marker_names = ad.var["marker_name"].astype(str).tolist()
#             marker_ids = [self.vocab.get(name) for name in marker_names]
#             n_cells = ad.n_obs
#             n_sample = max(1, int(n_cells * self.sample_ratio))
#             # Randomly sample cells for scaler computation
#             cell_indices = self.rng.choice(n_cells, size=n_sample, replace=False)
#             for idx in cell_indices:
#                 # Extract expression values for one cell as dense array
#                 if hasattr(ad.X, "toarray"):
#                     expr = ad.X[idx, :].toarray().flatten()
#                 else:
#                     expr = np.asarray(ad.X[idx, :]).flatten()
#                 # Apply arcsinh transformation
#                 expr = np.arcsinh(expr / self.arcsinh_cofactor)
#                 # Accumulate per‑marker values
#                 for m_idx, mid in enumerate(marker_ids):
#                     if mid is None:
#                         continue
#                     val = float(expr[m_idx])
#                     marker_values[mid].append(val)
#         # Convert lists to min/max values
#         for mid, values in marker_values.items():
#             if len(values) == 0:
#                 # No values collected; set min=0,max=0 to avoid NaNs
#                 self.min_vals[mid] = 0.0
#                 self.max_vals[mid] = 0.0
#             else:
#                 self.min_vals[mid] = np.min(values)
#                 self.max_vals[mid] = np.max(values)
#         # Replace inf/-inf with zeros in case no data
#         self.min_vals[np.isinf(self.min_vals)] = 0.0
#         self.max_vals[np.isinf(self.max_vals)] = 0.0

#     def __len__(self) -> int:
#         return len(self.samples)

#     def __getitem__(self, idx: int) -> Dict[str, Any]:
#         """Return a single sample as a dict with keys:
#         ``features`` (np.ndarray of shape (cells, n_markers)),
#         ``label`` (int), and ``subject`` (str or None).  Missing
#         markers are filled with zeros.
#         """
#         sample = self.samples[idx]
#         file_path = sample["path"]
#         label_id = sample["label_id"]
#         subject = sample["subject"]
#         # Load AnnData file
#         ad = anndata.read_h5ad(file_path)
#         marker_names = ad.var["marker_name"].astype(str).tolist()
#         marker_ids = [self.vocab.get(name) for name in marker_names]
#         # Determine number of cells and sample indices
#         n_cells = ad.n_obs
#         k = min(self.cells_per_sample, n_cells)
#         # Seed the RNG based on idx to ensure reproducibility of subsamples
#         rng = np.random.RandomState(idx)
#         # If k > n_cells, sample with replacement
#         replace = k > n_cells
#         cell_indices = rng.choice(n_cells, size=k, replace=replace)
#         # Create array for cell features
#         features = np.zeros((k, self.n_markers), dtype=np.float32)
#         for i, cell_idx in enumerate(cell_indices):
#             # Extract expression values for one cell as dense array
#             if hasattr(ad.X, "toarray"):
#                 expr = ad.X[cell_idx, :].toarray().flatten()
#             else:
#                 expr = np.asarray(ad.X[cell_idx, :]).flatten()
#             # Apply arcsinh
#             expr = np.arcsinh(expr / self.arcsinh_cofactor)
#             for m_idx, mid in enumerate(marker_ids):
#                 if mid is None:
#                     continue
#                 # Skip markers with zero range (min == max)
#                 min_val = self.min_vals[mid]
#                 max_val = self.max_vals[mid]
#                 if max_val > min_val:
#                     scaled = (expr[m_idx] - min_val) / (max_val - min_val)
#                     # Clip to [0,1] to avoid numerical issues
#                     scaled = max(0.0, min(1.0, scaled))
#                     features[i, mid] = scaled
#         return {"features": features, "label": label_id, "subject": subject}


class ContinuousSampleDatasetH5AD(Dataset):
    """Dataset for generating continuous features from .h5ad files.

    Each sample corresponds to one .h5ad file. Expression values are
    arcsinh-transformed and min-max scaled per marker. Only markers
    common to all files in the dataset are retained, so that baseline
    models such as CytoSet and Logistic Regression receive a fixed
    feature dimension based on the shared marker panel.
    """

    def __init__(
        self,
        data_dir: str,
        vocab_json: str,
        label_csv: str,
        cells_per_sample: int = 512,
        n_subsamples: int = 1,
        arcsinh_cofactor: float = 5.0,
        sample_ratio: float = 0.01,
        seed: int = 0,
    ) -> None:
        if anndata is None:
            raise ImportError(
                "anndata is required to use ContinuousSampleDatasetH5AD but is not installed."
            )

        self.data_dir = data_dir
        self.cells_per_sample = cells_per_sample
        self.n_subsamples = max(1, n_subsamples)
        self.arcsinh_cofactor = arcsinh_cofactor
        self.sample_ratio = sample_ratio
        self.rng = np.random.RandomState(seed)

        # Load vocabulary mapping marker names to integer IDs
        with open(vocab_json, "r") as f:
            vocab = json.load(f)
        self.vocab: Dict[str, int] = {str(k): int(v) for k, v in vocab.items()}

        # Load label CSV
        label_df = pd.read_csv(label_csv)
        if "label" in label_df.columns:
            label_col = "label"
        elif "labels" in label_df.columns:
            label_col = "labels"
        else:
            raise ValueError("label_csv must contain a 'label' or 'labels' column")

        self.labels: List[str] = sorted(label_df[label_col].unique().tolist())
        self.label_to_id: Dict[str, int] = {l: i for i, l in enumerate(self.labels)}

        # Build list of base samples
        base_samples: List[Dict[str, Any]] = []
        for _, row in label_df.iterrows():
            file_name = row["file_name"]
            subject = row.get("subject", None)
            label_name = row[label_col]
            label_id = self.label_to_id[label_name]
            base_name = os.path.splitext(file_name)[0]

            candidates = []
            if file_name.lower().endswith(".h5ad"):
                candidates.append(file_name)
            candidates.append(f"{base_name}.h5ad")

            found_path = None
            for cand in candidates:
                cand_path = os.path.join(self.data_dir, cand)
                if os.path.isfile(cand_path):
                    found_path = cand_path
                    break

            if found_path is None:
                raise FileNotFoundError(
                    f"Could not find an h5ad file for '{file_name}' in {self.data_dir}. "
                    f"Tried candidates: {candidates}"
                )

            base_samples.append(
                {
                    "file_name": file_name,
                    "subject": subject,
                    "label_id": label_id,
                    "path": found_path,
                }
            )

        # ------------------------------------------------
        # Compute common markers across all files
        # ------------------------------------------------
        marker_sets: List[set] = []
        for sample in base_samples:
            ad = anndata.read_h5ad(sample["path"])
            if "marker_name" not in ad.var:
                raise ValueError(
                    f"AnnData file {sample['path']} does not contain 'marker_name' in adata.var"
                )
            marker_names = set(ad.var["marker_name"].astype(str).tolist())
            marker_sets.append(marker_names)

        if len(marker_sets) == 0:
            raise ValueError("No samples were found to compute common markers.")

        common_marker_names = set.intersection(*marker_sets)

        # Keep only markers that are also present in vocab.json
        self.common_markers: List[str] = sorted(
            [m for m in common_marker_names if m in self.vocab]
        )

        if len(self.common_markers) == 0:
            raise ValueError(
                "No common markers were found across all files after intersecting with vocab.json."
            )

        self.common_marker_to_idx: Dict[str, int] = {
            m: i for i, m in enumerate(self.common_markers)
        }
        self.n_markers: int = len(self.common_markers)

        print(f"[INFO] Continuous baseline common markers: {self.n_markers}")

        # Replicate samples n_subsamples times
        self.samples: List[Dict[str, Any]] = []
        for base in base_samples:
            for j in range(self.n_subsamples):
                sample_copy = base.copy()
                sample_copy["subsample_id"] = j
                self.samples.append(sample_copy)

        # ------------------------------------------------
        # Compute per-common-marker min/max for scaling
        # ------------------------------------------------
        self.min_vals = np.full(self.n_markers, np.inf, dtype=np.float32)
        self.max_vals = np.full(self.n_markers, -np.inf, dtype=np.float32)

        marker_values: Dict[int, List[float]] = {
            i: [] for i in range(self.n_markers)
        }

        for sample in base_samples:
            file_path = sample["path"]
            ad = anndata.read_h5ad(file_path)

            if "marker_name" not in ad.var:
                raise ValueError(
                    f"AnnData file {file_path} does not contain 'marker_name' in adata.var"
                )

            marker_names = ad.var["marker_name"].astype(str).tolist()

            # Map only common markers in this file to local positions
            file_marker_positions = []
            for m_idx, name in enumerate(marker_names):
                if name in self.common_marker_to_idx:
                    file_marker_positions.append((m_idx, self.common_marker_to_idx[name]))

            n_cells = ad.n_obs
            n_sample = max(1, int(n_cells * self.sample_ratio))
            n_sample = min(n_sample, n_cells)

            cell_indices = self.rng.choice(n_cells, size=n_sample, replace=False)

            for idx in cell_indices:
                if hasattr(ad.X, "toarray"):
                    expr = ad.X[idx, :].toarray().flatten()
                else:
                    expr = np.asarray(ad.X[idx, :]).flatten()

                expr = np.arcsinh(expr / self.arcsinh_cofactor)

                for local_idx, common_idx in file_marker_positions:
                    val = float(expr[local_idx])
                    marker_values[common_idx].append(val)

        for mid, values in marker_values.items():
            if len(values) == 0:
                self.min_vals[mid] = 0.0
                self.max_vals[mid] = 0.0
            else:
                self.min_vals[mid] = np.min(values)
                self.max_vals[mid] = np.max(values)

        self.min_vals[np.isinf(self.min_vals)] = 0.0
        self.max_vals[np.isinf(self.max_vals)] = 0.0

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Return a single sample as a dict with keys:
        ``features`` (np.ndarray of shape (cells, n_common_markers)),
        ``label`` (int), and ``subject`` (str or None).
        """

        sample = self.samples[idx]
        file_path = sample["path"]
        label_id = sample["label_id"]
        subject = sample["subject"]

        ad = anndata.read_h5ad(file_path)

        if "marker_name" not in ad.var:
            raise ValueError(
                f"AnnData file {file_path} does not contain 'marker_name' in adata.var"
            )

        marker_names = ad.var["marker_name"].astype(str).tolist()

        # Map file marker positions to common-marker positions
        file_marker_positions = []
        for m_idx, name in enumerate(marker_names):
            if name in self.common_marker_to_idx:
                file_marker_positions.append((m_idx, self.common_marker_to_idx[name]))

        n_cells = ad.n_obs
        k = min(self.cells_per_sample, n_cells)

        rng = np.random.RandomState(idx)
        replace = k > n_cells
        cell_indices = rng.choice(n_cells, size=k, replace=replace)

        features = np.zeros((k, self.n_markers), dtype=np.float32)

        for i, cell_idx in enumerate(cell_indices):
            if hasattr(ad.X, "toarray"):
                expr = ad.X[cell_idx, :].toarray().flatten()
            else:
                expr = np.asarray(ad.X[cell_idx, :]).flatten()

            expr = np.arcsinh(expr / self.arcsinh_cofactor)

            for local_idx, common_idx in file_marker_positions:
                min_val = self.min_vals[common_idx]
                max_val = self.max_vals[common_idx]

                if max_val > min_val:
                    scaled = (expr[local_idx] - min_val) / (max_val - min_val)
                    scaled = max(0.0, min(1.0, scaled))
                    features[i, common_idx] = scaled

        return {
            "features": features,
            "label": label_id,
            "subject": subject,
        }
    
def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_classes: int,
    fold: int,
    log_dir: str,
    label_names: List[str],
    model_name: str,
) -> Tuple[float, Dict[int, float]]:
    """Compute accuracy, balanced accuracy, per‑class AUCs, and save plots.

    Parameters
    ----------
    y_true : np.ndarray
        Array of integer class labels.
    y_prob : np.ndarray
        Array of shape (N, n_classes) with predicted probabilities.
    n_classes : int
        Number of classes.
    fold : int
        Current fold index (1‑based).
    log_dir : str
        Directory where plots should be saved.
    label_names : list of str
        Class names for plotting.
    model_name : str
        Name of the model (used in file names).

    Returns
    -------
    accuracy : float
        Balanced accuracy on the test set.
    roc_auc : dict
        Dictionary mapping class index to ROC AUC (NaN if not computable).
    """
    y_pred = y_prob.argmax(axis=1)
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    # Confusion matrix
    conf = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    plt.figure(figsize=(6, 5))
    im = plt.imshow(conf, interpolation="nearest", cmap="Blues")
    plt.title(f"{model_name} Confusion Matrix (Fold {fold})")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(n_classes)
    plt.xticks(tick_marks, label_names, rotation=45, ha="right")
    plt.yticks(tick_marks, label_names)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    conf_path = os.path.join(log_dir, f"{model_name}_confusion_matrix_fold_{fold}.png")
    plt.savefig(conf_path)
    plt.close()

    # ROC curves
    roc_auc: Dict[int, float] = {}
    for c in range(n_classes):
        y_true_binary = (y_true == c).astype(int)
        if np.sum(y_true_binary) == 0 or np.sum(1 - y_true_binary) == 0:
            roc_auc[c] = float("nan")
            continue
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob[:, c])
        roc_auc[c] = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{label_names[c]} (AUC={roc_auc[c]:.2f})")
    if any(np.isfinite(list(roc_auc.values()))):
        plt.plot([0, 1], [0, 1], "k--", lw=0.8)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{model_name} ROC Curves (Fold {fold})")
        plt.legend(loc="lower right", fontsize=8)
        roc_path = os.path.join(log_dir, f"{model_name}_roc_curves_fold_{fold}.png")
        plt.tight_layout()
        plt.savefig(roc_path)
        plt.close()
    return bal_acc, roc_auc


def train_tabpfn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """
    Train TabPFN and return test probabilities.
    """

    clf = TabPFNClassifier(
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    clf.fit(X_train, y_train)

    prob_test = clf.predict_proba(X_test)

    return prob_test

def train_logistic(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
    max_iter: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train a multinomial logistic regression and return probabilities on validation and test sets.

    Uses class weighting to handle class imbalance.  Returns the predicted
    probabilities for the validation and test sets.
    """
    # Compute class weights (inverse of class frequency)
    class_counts = np.bincount(y_train, minlength=n_classes)
    class_weights = {
        i: (len(y_train) / (n_classes * max(1, class_counts[i]))) for i in range(n_classes)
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
        # Check improvement
        if avg_val_loss < best_val_loss - 1e-4:
            best_val_loss = avg_val_loss
            best_state = model.state_dict()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        # Early stopping
        if epochs_no_improve >= patience:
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

def extract_immunefm_embeddings(
    loader,
    n_markers,
    n_bins,
    checkpoint,
    device,
    pooling="mean"
):
    """
    Extract sample embeddings using a frozen ImmuneFM backbone.
    """

    backbone = ImmuneFM(n_markers=n_markers, n_bins=n_bins)
    state_dict = torch.load(checkpoint, map_location=device)
    backbone.load_state_dict(state_dict)
    backbone.to(device)
    backbone.eval()

    embeddings = []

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

            marker_ids_padded, bins_padded, attn_mask = pad_cells(
                cell_marker_ids, cell_bins
            )

            marker_ids_padded = marker_ids_padded.unsqueeze(0).to(device)
            bins_padded = bins_padded.unsqueeze(0).to(device)
            attn_mask = attn_mask.unsqueeze(0).to(device)

            B, K, M = bins_padded.shape
            hidden_dim = backbone.marker_emb.embedding_dim

            marker_ids_flat = marker_ids_padded.reshape(B * K, M)
            bins_flat = bins_padded.reshape(B * K, M)
            attn_mask_flat = attn_mask.reshape(B * K, M)

            hidden = backbone(
                marker_ids_flat,
                bins_flat,
                attn_mask_flat,
                return_hidden=True
            )

            # mean pooling over markers (same as your classifier)
            hidden_markers = hidden[:, 1:, :]
            mask = attn_mask_flat.unsqueeze(-1).float()

            hidden_sum = (hidden_markers * mask).sum(dim=1)
            lengths = mask.sum(dim=1).clamp(min=1e-8)

            cell_emb = hidden_sum / lengths
            cell_emb = cell_emb.view(B, K, hidden_dim)

            if pooling == "mean":
                sample_emb = cell_emb.mean(dim=1)
            elif pooling == "max":
                sample_emb, _ = cell_emb.max(dim=1)

            sample_emb = torch.nn.functional.normalize(sample_emb, p=2, dim=-1)

            embeddings.append(sample_emb.cpu().numpy()[0])

    return np.vstack(embeddings)

def train_immune_fm(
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
) -> Tuple[np.ndarray, np.ndarray]:
    """Fine‑tune ImmuneFM and return predicted probabilities on val and test.

    Follows the training logic from finetune_sample3.py but operates on
    DataLoaders with single samples.  Early stopping and optional LR
    scheduling are used.
    """
    # Initialise backbone and classifier
    backbone = ImmuneFM(n_markers=n_markers, n_bins=n_bins)

    if checkpoint is not None:
        state_dict = torch.load(checkpoint, map_location=device)
        backbone.load_state_dict(state_dict)
        print("Loaded pretrained ImmuneFM checkpoint")
    else:
        print("Training ImmuneFM from scratch")
    if freeze_backbone:
        for p in backbone.parameters():
            p.requires_grad = False
    model = ImmuneFMSampleClassifier(
        backbone,
        n_classes=n_classes,
        pooling=pooling,
        dropout=dropout,
        lora_rank=lora_rank,
        lora_alpha=1.0,
    )
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    # Scheduler
    if scheduler_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=max(1, patience // 2), verbose=False
        )
    elif scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=1e-6
        )
    else:
        scheduler = None
    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    # Pad helper from finetune_sample3
    def pad_cells(cell_marker_ids, cell_bins):
        # Determine max markers across cells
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

                marker_ids_padded, bins_padded, attn_mask = pad_cells(cell_marker_ids, cell_bins)
                marker_ids_padded = marker_ids_padded.unsqueeze(0).to(device)
                bins_padded = bins_padded.unsqueeze(0).to(device)
                attn_mask = attn_mask.unsqueeze(0).to(device)

                logits, emb = model(marker_ids_padded, bins_padded, attn_mask)

                probs_all[i] = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                embeddings.append(emb.cpu().numpy()[0])
                labels.append(label)

        X_emb = np.vstack(embeddings)
        y_emb = np.array(labels)

        return probs_all, X_emb, y_emb
    # Storage for probabilities
    prob_val = np.zeros((len(val_loader.dataset), n_classes))
    prob_test = np.zeros((len(test_loader.dataset), n_classes))
    # Training loop
    for epoch in range(epochs):
        model.train()
        train_losses = []
        for sample in train_loader:
            if isinstance(sample, list):
                sample = sample[0]
            cell_marker_ids = sample["cell_marker_ids"]
            cell_bins = sample["cell_bins"]
            label = sample["label"]
            # Pad cells
            marker_ids_padded, bins_padded, attn_mask = pad_cells(cell_marker_ids, cell_bins)
            marker_ids_padded = marker_ids_padded.unsqueeze(0).to(device)
            bins_padded = bins_padded.unsqueeze(0).to(device)
            attn_mask = attn_mask.unsqueeze(0).to(device)
            label_tensor = torch.tensor([label], dtype=torch.long, device=device)
            optimizer.zero_grad()
            logits, emb = model(marker_ids_padded, bins_padded, attn_mask)
            loss = criterion(logits, label_tensor)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for i, sample in enumerate(val_loader):
                if isinstance(sample, list):
                    sample = sample[0]
                cell_marker_ids = sample["cell_marker_ids"]
                cell_bins = sample["cell_bins"]
                label = sample["label"]
                marker_ids_padded, bins_padded, attn_mask = pad_cells(cell_marker_ids, cell_bins)
                marker_ids_padded = marker_ids_padded.unsqueeze(0).to(device)
                bins_padded = bins_padded.unsqueeze(0).to(device)
                attn_mask = attn_mask.unsqueeze(0).to(device)
                label_tensor = torch.tensor([label], dtype=torch.long, device=device)
                logits, emb = model(marker_ids_padded, bins_padded, attn_mask)

                loss = criterion(logits, label_tensor)
                val_losses.append(loss.item())
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                prob_val[i] = probs
        avg_val_loss = float(np.mean(val_losses)) if val_losses else 0.0
        # Step scheduler
        if scheduler is not None:
            if scheduler_type == "plateau":
                scheduler.step(avg_val_loss)
            else:
                scheduler.step()
        # Check for improvement
        if avg_val_loss < best_val_loss - 1e-4:
            best_val_loss = avg_val_loss
            best_state = model.state_dict()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= patience:
            break
    # Load best state
    if best_state is not None:
        model.load_state_dict(best_state)

    # Recompute everything from the best model
    prob_train, X_train_emb, y_train_emb = collect_probs_and_embeddings(train_loader)
    prob_val, X_val_emb, y_val_emb = collect_probs_and_embeddings(val_loader)
    prob_test, X_test_emb, y_test_emb = collect_probs_and_embeddings(test_loader)

    return prob_val, prob_test, X_train_emb, y_train_emb, X_test_emb, y_test_emb


def main():
    parser = argparse.ArgumentParser("Benchmark ImmuneFM, CytoSet, and Logistic Regression")
    # Common arguments
    parser.add_argument(
        "--label_csv",
        required=True,
        help="CSV file with columns subject, file_name, label/labels",
    )
    parser.add_argument(
        "--checkpoint",
        required=False,
        help="Path to the pre‑trained ImmuneFM checkpoint (.pt). Required for ImmuneFM.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate")
    parser.add_argument("--cells_per_sample", type=int, default=512, help="Number of cells to sample per sample file")
    parser.add_argument("--n_subsamples", type=int, default=1, help="Number of subsamples to draw per sample file")
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze the pre‑trained backbone during fine‑tuning (ImmuneFM only)")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout probability before the classification head (ImmuneFM only)")
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "max", "attention"], help="Pooling strategy for ImmuneFM and CytoSet (mean, max, or attention for ImmuneFM; mean or max for CytoSet)")
    parser.add_argument("--lora_rank", type=int, default=0, help="Rank for LoRA adaptation on the classification head (ImmuneFM only)")
    parser.add_argument("--patience", type=int, default=3, help="Number of epochs without improvement before early stopping")
    parser.add_argument("--scheduler", type=str, default="plateau", choices=["plateau", "cosine", "none"], help="Learning rate scheduler type (ImmuneFM only)")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save checkpoints, logs, and metrics")
    parser.add_argument("--k_folds", type=int, default=5, help="Number of stratified group k‑folds for evaluation")
    parser.add_argument("--device", default="cuda", help="Device for training (cpu or cuda)")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing .h5ad files for fine‑tuning and benchmarking")
    parser.add_argument("--vocab_json", type=str, required=True, help="Path to vocabulary JSON mapping marker names to IDs")
    parser.add_argument("--n_bins", type=int, default=64, help="Number of bins for expression discretisation (ImmuneFM only)")
    parser.add_argument("--arcsinh_cofactor", type=float, default=5.0, help="Cofactor for arcsinh transformation of expression values")
    parser.add_argument("--sample_ratio", type=float, default=0.01, help="Fraction of cells to sample per file when computing scaler for .h5ad data")
    parser.add_argument("--models", type=str, default="immunefm,cytoset,logistic", help="Comma‑separated list of models to run: immunefm, cytoset, logistic")
    parser.add_argument("--oversample_minority", action="store_true", help="Oversample minority subjects in the training split (ImmuneFM only)")
    parser.add_argument("--pretrain_run_dir", type=str, help="Path to Pretraining directory consisting of subdirectories: parquet, scaler_robust__uniform")
    parser.add_argument("--scaler_name", type=str, help="name of the scaler folder inside pretrain_run_dir")
    args = parser.parse_args()
    import json

    # Create output directory early (so config can be saved immediately)
    os.makedirs(args.output_dir, exist_ok=True)

    # Convert argparse Namespace → dict
    config_dict = vars(args)

    # Convert non-JSON-serializable objects if needed (e.g., Path)
    for k, v in config_dict.items():
        if isinstance(v, torch.device):
            config_dict[k] = str(v)

    # Save config.json
    config_path = os.path.join(args.output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=4)

    print(f"Saved config to {config_path}")

    # Determine which models to run
    model_names = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    valid_models = {"immunefm", "cytoset", "logistic", "tabpfn", "logistic_immunefm", "tabpfn_immunefm"}
    for m in model_names:
        if m not in valid_models:
            raise ValueError(f"Unknown model '{m}'. Valid options are {sorted(valid_models)}.")

    device = torch.device(args.device)

    # Load continuous dataset (for cytoset and logistic)
    continuous_ds = ContinuousSampleDatasetH5AD(
        data_dir=args.data_dir,
        vocab_json=args.vocab_json,
        label_csv=args.label_csv,
        cells_per_sample=args.cells_per_sample,
        n_subsamples=args.n_subsamples,
        arcsinh_cofactor=args.arcsinh_cofactor,
        sample_ratio=args.sample_ratio,
        seed=0,
    )
    # Load discretised dataset (for ImmuneFM) using SampleDatasetH5AD from sample_dataset4
    from datasets.sample_dataset4 import SampleDatasetH5AD
    discrete_ds = SampleDatasetH5AD(
        data_dir=args.data_dir,
        vocab_json=args.vocab_json,
        label_csv=args.label_csv,
        cells_per_sample=args.cells_per_sample,
        n_subsamples=args.n_subsamples,
        arcsinh_cofactor=args.arcsinh_cofactor,
        sample_ratio=args.sample_ratio,
        seed=0,
        pretrain_run_dir=args.pretrain_run_dir,      # 🔥 NEW
        scaler_name=args.scaler_name,                # 🔥 NEW
    )

    # Determine number of classes and labels
    n_classes = len(discrete_ds.labels)
    label_names = discrete_ds.labels
    # Number of markers (embedding size) from vocabulary
    # ImmuneFM must use full vocabulary size from vocab.json
    with open(args.vocab_json, "r") as f:
        vocab = json.load(f)
    n_markers = continuous_ds.n_markers
    n_bins = discrete_ds.n_bins

    # Prepare stratification labels and groups from continuous dataset
    labels_full = [s["label_id"] for s in discrete_ds.samples]
    subjects_full = [s.get("subject", None) or s["file_name"] for s in discrete_ds.samples]

    # Create output directory per model
    os.makedirs(args.output_dir, exist_ok=True)

    # Set up cross‑validation
    sgkf = StratifiedGroupKFold(n_splits=args.k_folds, shuffle=True, random_state=42)

    # For each model, create a metrics CSV file
    metrics_files: Dict[str, Any] = {}
    for model_name in model_names:
        metrics_path = os.path.join(args.output_dir, f"{model_name}_metrics.csv")
        f = open(metrics_path, "w", newline="")
        writer = csv.writer(f)
        header = ["fold", "test_balanced_accuracy"] + [f"test_auc_class_{i}" for i in range(n_classes)]
        writer.writerow(header)
        metrics_files[model_name] = (f, writer)

    # Perform k‑fold cross‑validation
    for fold, (train_val_idx, test_idx) in enumerate(sgkf.split(np.zeros(len(labels_full)), labels_full, groups=subjects_full)):
        print(f"[FOLD {fold+1}/{args.k_folds}] Train+Val samples: {len(train_val_idx)}, Test samples: {len(test_idx)}")
        # Build train+val and test subsets for discrete and continuous datasets
        train_val_ds_discrete = Subset(discrete_ds, train_val_idx)
        test_ds_discrete = Subset(discrete_ds, test_idx)
        train_val_ds_cont = Subset(continuous_ds, train_val_idx)
        test_ds_cont = Subset(continuous_ds, test_idx)
        # Create labels and subjects for train+val to perform split into train and validation
        train_val_labels = [labels_full[i] for i in train_val_idx]
        train_val_subjects = [subjects_full[i] for i in train_val_idx]
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=fold + 42)
        for train_sub_idx, val_sub_idx in gss.split(np.zeros(len(train_val_idx)), train_val_labels, groups=train_val_subjects):
            pass
        global_train_idx = [train_val_idx[i] for i in train_sub_idx]
        global_val_idx = [train_val_idx[i] for i in val_sub_idx]
                # -----------------------------
        # Oversample minority subjects
        # -----------------------------
        if args.oversample_minority:
            subject_to_label = {}
            for idx in global_train_idx:
                subj = subjects_full[idx]
                lbl = labels_full[idx]
                if subj not in subject_to_label:
                    subject_to_label[subj] = lbl

            label_to_subjects = {}
            for subj, lbl in subject_to_label.items():
                label_to_subjects.setdefault(lbl, []).append(subj)

            max_subjects = max(len(v) for v in label_to_subjects.values())

            oversampled_train_indices = list(global_train_idx)

            rng = np.random.RandomState(fold + 123)

            for lbl, subjs in label_to_subjects.items():
                num_needed = max_subjects - len(subjs)
                for _ in range(num_needed):
                    chosen_subj = rng.choice(subjs)
                    for idx in global_train_idx:
                        if subjects_full[idx] == chosen_subj:
                            oversampled_train_indices.append(idx)

            train_ds_discrete = Subset(discrete_ds, oversampled_train_indices)

        else:
            train_ds_discrete = Subset(discrete_ds, global_train_idx)
        val_ds_discrete = Subset(discrete_ds, global_val_idx)
        train_ds_cont = Subset(continuous_ds, global_train_idx)
        val_ds_cont = Subset(continuous_ds, global_val_idx)
        # Collate functions
        collate_discrete = lambda batch: batch[0]
        collate_cont = lambda batch: batch[0]
        # DataLoaders for ImmuneFM
        train_loader_discrete = DataLoader(train_ds_discrete, batch_size=1, shuffle=True, collate_fn=collate_discrete)
        val_loader_discrete = DataLoader(val_ds_discrete, batch_size=1, shuffle=False, collate_fn=collate_discrete)
        test_loader_discrete = DataLoader(test_ds_discrete, batch_size=1, shuffle=False, collate_fn=collate_discrete)
        # DataLoaders for cytoset and logistic
        train_loader_cont = DataLoader(train_ds_cont, batch_size=1, shuffle=True, collate_fn=collate_cont)
        val_loader_cont = DataLoader(val_ds_cont, batch_size=1, shuffle=False, collate_fn=collate_cont)
        test_loader_cont = DataLoader(test_ds_cont, batch_size=1, shuffle=False, collate_fn=collate_cont)
        # Run each model
        X_train_emb = None
        y_train_emb = None
        X_test_emb = None
        y_test_emb = None
        for model_name in model_names:
            if model_name in ["logistic_immunefm", "tabpfn_immunefm"]:
                if X_train_emb is None:
                    # print(X_train_emb.shape)
                    # print(y_train_emb.shape)
                    _, _, X_train_emb, y_train_emb, X_test_emb, y_test_emb = train_immune_fm(
                        train_loader=train_loader_discrete,
                        val_loader=val_loader_discrete,
                        test_loader=test_loader_discrete,
                        n_markers=max(vocab.values()) + 1,
                        n_bins=n_bins,
                        n_classes=n_classes,
                        checkpoint=args.checkpoint,
                        device=device,
                        epochs=args.epochs,
                        lr=args.lr,
                        freeze_backbone=args.freeze_backbone,
                        pooling=args.pooling,
                        dropout=args.dropout,
                        lora_rank=args.lora_rank,
                        patience=args.patience,
                        scheduler_type=args.scheduler,
                    )

            if model_name == "immunefm":
                # Require checkpoint
                # Determine ImmuneFM variant
                if args.checkpoint is None:
                    variant_name = "immunefm_scratch"
                elif args.freeze_backbone:
                    variant_name = "immunefm_linear_probe"
                else:
                    variant_name = "immunefm_finetune"
                # Train ImmuneFM model
                prob_val, prob_test, X_train_emb, y_train_emb, X_test_emb, y_test_emb = train_immune_fm(
                    train_loader=train_loader_discrete,
                    val_loader=val_loader_discrete,
                    test_loader=test_loader_discrete,
                    n_markers=max(vocab.values()) + 1,
                    n_bins=n_bins,
                    n_classes=n_classes,
                    checkpoint=args.checkpoint,
                    device=device,
                    epochs=args.epochs,
                    lr=args.lr,
                    freeze_backbone=args.freeze_backbone,
                    pooling=args.pooling,
                    dropout=args.dropout,
                    lora_rank=args.lora_rank,
                    patience=args.patience,
                    scheduler_type=args.scheduler,
                )
                # Extract true labels for val and test
                val_labels = [discrete_ds.samples[i]["label_id"] for i in global_val_idx]
                test_labels = [discrete_ds.samples[i]["label_id"] for i in test_idx]
                # Compute metrics on test set
                bal_acc, roc_auc = compute_metrics(
                    y_true=np.array(test_labels),
                    y_prob=prob_test,
                    n_classes=n_classes,
                    fold=fold + 1,
                    log_dir=args.output_dir,
                    label_names=label_names,
                    model_name=variant_name,
                )
                if variant_name not in metrics_files:
                    metrics_path = os.path.join(args.output_dir, f"{variant_name}_metrics.csv")
                    f = open(metrics_path, "w", newline="")
                    writer = csv.writer(f)

                    header = ["fold", "test_balanced_accuracy"] + [
                        f"test_auc_class_{i}" for i in range(n_classes)
                    ]
                    writer.writerow(header)

                    metrics_files[variant_name] = (f, writer)
                # Write metrics row
                row = [fold + 1, bal_acc] + [roc_auc.get(i, float("nan")) for i in range(n_classes)]
                metrics_files[variant_name][1].writerow(row)
                
            elif model_name == "cytoset":
                # Build continuous feature matrices for train/val/test
                train_feats = [sample["features"] for sample in train_loader_cont.dataset]
                train_labels = [sample["label"] for sample in train_loader_cont.dataset]
                val_feats = [sample["features"] for sample in val_loader_cont.dataset]
                val_labels = [sample["label"] for sample in val_loader_cont.dataset]
                test_feats = [sample["features"] for sample in test_loader_cont.dataset]
                test_labels = [sample["label"] for sample in test_loader_cont.dataset]
                # Convert features and labels to DataLoaders for training
                # Each entry in cytoset loader is a dict with "features" and "label"
                train_loader = DataLoader([
                    {"features": torch.tensor(f, dtype=torch.float32), "label": lbl}
                    for f, lbl in zip(train_feats, train_labels)
                ], batch_size=1, shuffle=True)
                val_loader = DataLoader([
                    {"features": torch.tensor(f, dtype=torch.float32), "label": lbl}
                    for f, lbl in zip(val_feats, val_labels)
                ], batch_size=1, shuffle=False)
                test_loader = DataLoader([
                    {"features": torch.tensor(f, dtype=torch.float32), "label": lbl}
                    for f, lbl in zip(test_feats, test_labels)
                ], batch_size=1, shuffle=False)
                # Train CytoSet model
                prob_val, prob_test = train_cytoset(
                    train_loader=train_loader,
                    val_loader=val_loader,
                    test_loader=test_loader,
                    n_markers=n_markers,
                    n_classes=n_classes,
                    device=device,
                    epochs=args.epochs,
                    lr=args.lr,
                    patience=args.patience,
                    pooling=args.pooling if args.pooling != "attention" else "mean",
                )
                # Compute metrics
                bal_acc, roc_auc = compute_metrics(
                    y_true=np.array(test_labels),
                    y_prob=prob_test,
                    n_classes=n_classes,
                    fold=fold + 1,
                    log_dir=args.output_dir,
                    label_names=label_names,
                    model_name="cytoset",
                )
                row = [fold + 1, bal_acc] + [roc_auc.get(i, float("nan")) for i in range(n_classes)]
                metrics_files["cytoset"][1].writerow(row)
            elif model_name == "logistic":
                # Build sample‑level feature vectors by pooling across cells
                pooling = args.pooling.lower()
                # Convert cell features to sample vectors
                def pool_features(features: np.ndarray) -> np.ndarray:
                    if pooling == "mean":
                        return features.mean(axis=0)
                    elif pooling == "max":
                        return features.max(axis=0)
                    else:
                        # Default to mean for attention pooling
                        return features.mean(axis=0)
                X_train = np.vstack([pool_features(sample["features"]) for sample in train_loader_cont.dataset])
                y_train = np.array([sample["label"] for sample in train_loader_cont.dataset])
                X_val = np.vstack([pool_features(sample["features"]) for sample in val_loader_cont.dataset])
                y_val = np.array([sample["label"] for sample in val_loader_cont.dataset])
                X_test = np.vstack([pool_features(sample["features"]) for sample in test_loader_cont.dataset])
                y_test = np.array([sample["label"] for sample in test_loader_cont.dataset])
                # Train logistic regression
                # print(X_train.shape)
                # print(X_val.shape)
                # print(X_test.shape)
                _, prob_test = train_logistic(
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    X_test=X_test,
                    n_classes=n_classes,
                    max_iter=max(200, args.epochs * 20),
                )
                # Compute metrics
                bal_acc, roc_auc = compute_metrics(
                    y_true=y_test,
                    y_prob=prob_test,
                    n_classes=n_classes,
                    fold=fold + 1,
                    log_dir=args.output_dir,
                    label_names=label_names,
                    model_name="logistic",
                )
                row = [fold + 1, bal_acc] + [roc_auc.get(i, float("nan")) for i in range(n_classes)]
                metrics_files["logistic"][1].writerow(row)
            elif model_name == "tabpfn":

                pooling = args.pooling.lower()

                def pool_features(features: np.ndarray) -> np.ndarray:
                    if pooling == "mean":
                        return features.mean(axis=0)
                    elif pooling == "max":
                        return features.max(axis=0)
                    else:
                        return features.mean(axis=0)

                X_train = np.vstack([pool_features(sample["features"]) for sample in train_loader_cont.dataset])
                y_train = np.array([sample["label"] for sample in train_loader_cont.dataset])

                X_test = np.vstack([pool_features(sample["features"]) for sample in test_loader_cont.dataset])
                y_test = np.array([sample["label"] for sample in test_loader_cont.dataset])

                prob_test = train_tabpfn(
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                    n_classes=n_classes,
                )

                bal_acc, roc_auc = compute_metrics(
                    y_true=y_test,
                    y_prob=prob_test,
                    n_classes=n_classes,
                    fold=fold + 1,
                    log_dir=args.output_dir,
                    label_names=label_names,
                    model_name="tabpfn",
                )

                row = [fold + 1, bal_acc] + [roc_auc.get(i, float("nan")) for i in range(n_classes)]
                metrics_files["tabpfn"][1].writerow(row)
                
            elif model_name == "logistic_immunefm":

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
                    log_dir=args.output_dir,
                    label_names=label_names,
                    model_name="logistic_immunefm",
                )

                row = [fold + 1, bal_acc] + [roc_auc.get(i, float("nan")) for i in range(n_classes)]
                metrics_files["logistic_immunefm"][1].writerow(row)

            elif model_name == "tabpfn_immunefm":

                clf = TabPFNClassifier()
                clf.fit(X_train_emb, y_train_emb)

                prob_test = clf.predict_proba(X_test_emb)

                bal_acc, roc_auc = compute_metrics(
                    y_true=y_test_emb,
                    y_prob=prob_test,
                    n_classes=n_classes,
                    fold=fold + 1,
                    log_dir=args.output_dir,
                    label_names=label_names,
                    model_name="tabpfn_immunefm",
                )

                row = [fold + 1, bal_acc] + [roc_auc.get(i, float("nan")) for i in range(n_classes)]
                metrics_files["tabpfn_immunefm"][1].writerow(row)


        # End model loop
    # Close metrics files
    for f, _ in metrics_files.values():
        f.close()

if __name__ == "__main__":
    main()